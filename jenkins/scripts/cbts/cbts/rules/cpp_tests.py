# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CppTestsRule under `cpp/tests/`; wrapper-only controls require verified wrapper-only consumers."""

from __future__ import annotations

import ast
import contextlib
import functools
import os
import posixpath
import re
from pathlib import Path
from typing import Any, Optional

from cbts import blocks as _b
from cbts.blocks import Stage, YAMLIndex, normalize_test_id

from ._helpers import resolve_affected_stages, stages_by_yaml_stem
from .base import PRInputs, Rule, RuleResult
from .docs import is_docs_path
from .out_of_scope import is_out_of_scope

CPP_TESTS_PREFIX = "cpp/tests/"
CPP_RESOURCES_PREFIX = "cpp/tests/resources/"
_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[5]
_TU_SUFFIXES = (".cpp", ".cc", ".cxx", ".cu", ".c")
_TEST_FILE_EXTS = (*_TU_SUFFIXES, "/CMakeLists.txt") + tuple(
    f".{e}" for e in "h hh hpp hxx cuh inl inc tpp ipp cmake cmake.in".split()
)
_IO_MARKERS = (
    "read_text",
    "read_bytes",
    "open(",
    "glob(",
    "rglob(",
    "iterdir(",
    "os.walk(",
    "grep",
)
_RE_FLAGS = {
    "I": re.IGNORECASE,
    "IGNORECASE": re.IGNORECASE,
    "M": re.MULTILINE,
    "MULTILINE": re.MULTILINE,
    "S": re.DOTALL,
    "DOTALL": re.DOTALL,
}
_CPU_POLICY_ENTRIES = (
    "unittest/scripts",
    "unittest/_torch/modeling_v2/test_modeling_v2_package_location.py",
)


def _extract_complete_deleted_text(diff_txt: str) -> Optional[str]:
    hunks = list(
        re.finditer(r"(?m)^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@[^\n]*\n?", diff_txt or "")
    )
    if len(hunks) != 1:
        return None
    old_s = int(hunks[0].group(1))
    old_n = int(hunks[0].group(2) or "1")
    new_s = int(hunks[0].group(3))
    new_n = int(hunks[0].group(4) or "0")
    if old_s != 1 or old_n < 1 or new_s != 0 or new_n != 0:
        return None
    body = [ln for ln in diff_txt[hunks[0].end() :].splitlines() if not ln.startswith("\\")]
    if len(body) != old_n or any(not ln.startswith("-") or ln.startswith("---") for ln in body):
        return None
    return "\n".join(ln[1:] for ln in body) + "\n"


def _compile_literal_regex(call_node: ast.Call) -> Optional[re.Pattern[str]]:
    if not (
        isinstance(call_node.func, ast.Attribute)
        and call_node.func.attr == "compile"
        and call_node.args
        and isinstance(call_node.args[0], ast.Constant)
        and isinstance(call_node.args[0].value, str)
    ):
        return None
    flags_val = 0
    flag_nodes = [
        *call_node.args[1:2],
        *(kw.value for kw in call_node.keywords if kw.arg == "flags"),
    ]
    for fl_node in flag_nodes:
        for sub in ast.walk(fl_node):
            if isinstance(sub, ast.Attribute):
                flags_val |= _RE_FLAGS.get(sub.attr, 0)
            elif isinstance(sub, ast.Name):
                flags_val |= _RE_FLAGS.get(sub.id, 0)
    pat_str = re.sub(r'(#\\s\*include\\s\*)"', r'\1[<"]', call_node.args[0].value)
    with contextlib.suppress(re.error):
        return re.compile(pat_str, flags_val)
    return None


@functools.lru_cache(maxsize=8)
def _discover_cpp_test_readers_cached(
    repo_root_s: str,
) -> tuple[tuple[str, ...], tuple[re.Pattern[str], ...]]:
    """Scan `tests/unittest/` for literal `cpp/tests` path readers and `cpp/` policy regexes."""
    repo_root = Path(repo_root_s)
    ut_root = repo_root / "tests" / "unittest"
    if not ut_root.is_dir():
        return (), ()
    sub_pats: set[str] = set()
    lint_res: dict[tuple[str, int], re.Pattern[str]] = {}
    for dp, dirs, files in os.walk(str(ut_root)):
        dirs[:] = [d for d in dirs if d != "cbts" and not d.startswith(".")]
        for fn in sorted(files):
            if not (fn.startswith("test_") and fn.endswith(".py")):
                continue
            try:
                raw = (Path(dp) / fn).read_text(encoding="utf-8", errors="ignore")
                if not any(k in raw for k in _IO_MARKERS):
                    continue
                tree = ast.parse(raw)
            except (OSError, SyntaxError):
                continue
            mod_rxs: dict[str, re.Pattern[str]] = {}
            mod_lits: dict[str, set[str]] = {}
            fn_bodies: list[list[ast.stmt]] = []
            for st in tree.body:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    fn_bodies.append(st.body)
                elif isinstance(st, ast.ClassDef):
                    for m_st in st.body:
                        if isinstance(m_st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            fn_bodies.append(m_st.body)
                elif (
                    isinstance(st, ast.Assign)
                    and len(st.targets) == 1
                    and isinstance(st.targets[0], ast.Name)
                ):
                    vname = st.targets[0].id
                    if isinstance(st.value, ast.Call) and (
                        rx_m := _compile_literal_regex(st.value)
                    ):
                        mod_rxs[vname] = rx_m
                    lset = {
                        sub.value.replace("\\", "/")
                        for sub in ast.walk(st.value)
                        if isinstance(sub, ast.Constant) and isinstance(sub.value, str)
                    }
                    if lset:
                        mod_lits[vname] = lset
            for sc_stmts in fn_bodies:
                sc_lits: set[str] = set()
                sc_rxs: list[re.Pattern[str]] = []
                for node in (n for s in sc_stmts for n in ast.walk(s)):
                    if isinstance(node, ast.Constant) and isinstance(node.value, str):
                        sc_lits.add(node.value.replace("\\", "/"))
                    elif isinstance(node, ast.Name):
                        if node.id in mod_rxs:
                            sc_rxs.append(mod_rxs[node.id])
                        if node.id in mod_lits:
                            sc_lits |= mod_lits[node.id]
                    elif isinstance(node, ast.Call):
                        if rx_c := _compile_literal_regex(node):
                            sc_rxs.append(rx_c)
                narrow_hits = False
                touches_cpp = "parents[" in raw and (
                    "os.walk(" in raw or any(s in sc_lits for s in ("git", "ls-files"))
                )
                for lit in sc_lits:
                    s_trim = lit.strip()
                    if not s_trim or s_trim in (".", "./"):
                        continue
                    clean = posixpath.normpath(s_trim).removeprefix("./")
                    if clean in ("cpp", "cpp/", "cpp/tests", "cpp/tests/"):
                        touches_cpp = True
                    if clean.startswith("cpp/tests/"):
                        narrow_hits = True
                        base = posixpath.basename(clean)
                        if "." in base and "*" not in base:
                            sub_pats.add(clean)
                        else:
                            sub_pats.add(f"{clean.rstrip('*').rstrip('/')}/")
                if sc_rxs and touches_cpp:
                    for rx_item in sc_rxs:
                        lint_res.setdefault((rx_item.pattern, rx_item.flags), rx_item)
                elif (
                    not sc_rxs
                    and not narrow_hits
                    and any(s.strip("/") == "cpp/tests" for s in sc_lits)
                ):
                    sub_pats.add(CPP_TESTS_PREFIX)
    return tuple(sorted(sub_pats)), tuple(lint_res.values())


class CppTestsRule(Rule):
    """Map `cpp/tests/` changes to C++ wrappers; wrapper-only controls require verified wrapper-only consumers."""

    name = "cpp_tests"
    needs_diff_for: tuple[str, ...] = ("cpp/tests/**/*",)

    def __init__(
        self,
        yaml_index: YAMLIndex,
        stages: dict[str, Stage],
        repo_root: Path | None = None,
    ) -> None:
        self.yaml_index = yaml_index
        self._stages_by_yaml = stages_by_yaml_stem(stages)
        self.repo_root = Path(repo_root) if repo_root is not None else _DEFAULT_REPO_ROOT
        self._cpp_test_readers: tuple[tuple[str, ...], tuple[re.Pattern[str], ...]] | None = None

    def apply(self, pr: PRInputs) -> Optional[RuleResult]:
        cands = [
            p
            for p in pr.changed_files
            if p.startswith(CPP_TESTS_PREFIX) and not (is_out_of_scope(p) or is_docs_path(p))
        ]
        if not cands:
            return None
        handled = set(cands)
        if self._cpp_test_readers is None:
            self._cpp_test_readers = _discover_cpp_test_readers_cached(
                str(self.repo_root.resolve())
            )
        reader_pats, lint_regexes = self._cpp_test_readers

        def _matches_reader_pat(norm_p: str) -> bool:
            for rp in reader_pats:
                if rp.endswith("/") and norm_p.startswith(rp):
                    return True
                if "*" in rp and posixpath.dirname(norm_p) == posixpath.dirname(rp):
                    return True
                if norm_p == rp:
                    return True
            return False

        def _needs_python_consumer(path: str) -> bool:
            norm_p = posixpath.normpath(path.replace("\\", "/"))
            if norm_p.startswith(CPP_RESOURCES_PREFIX.rstrip("/")) or not norm_p.endswith(
                _TEST_FILE_EXTS
            ):
                return True
            if _matches_reader_pat(norm_p):
                return True
            diff_txt = (pr.raw_diffs or pr.diffs).get(path) or ""
            if any(rx.search(diff_txt) for rx in lint_regexes):
                return True
            try:
                src_txt = (self.repo_root / norm_p).read_text(encoding="utf-8", errors="ignore")
            except FileNotFoundError:
                del_txt = _extract_complete_deleted_text(diff_txt)
                return del_txt is None or any(rx.search(del_txt) for rx in lint_regexes)
            except OSError:
                return True
            return any(rx.search(src_txt) for rx in lint_regexes)

        bad = [p for p in cands if _needs_python_consumer(p)]
        if bad:
            msg = (
                f"cpp_tests: {len(bad)} shared/unmapped test resource(s) "
                f"require non-wrapper consumers ({bad[0]})"
            )
            return RuleResult(handled_files=handled, affected_stages=set(), scope=None, reason=msg)

        filters: dict[tuple[str, int], dict[str, set[str]]] = {}
        has_non_pm = False
        for block in self.yaml_index.blocks:
            bkey = (block.yaml_stem, block.block_index)
            for raw in block.tests:
                is_cpp_wrapper = _b._entry_in_filter_subtree(raw, "cpp")
                is_cpu_policy = block.yaml_stem == "l0_cpu" and raw in _CPU_POLICY_ENTRIES
                if is_cpp_wrapper or is_cpu_policy:
                    norm_id = _b._strip_pytest_options(normalize_test_id(raw))
                    filters.setdefault(bkey, {}).setdefault(norm_id, set()).add(raw)
            if bkey in filters:
                st_term = (block.condition or {}).get("terms", {}).get("stage")
                has_non_pm = has_non_pm or st_term != "post_merge"

        kw: dict[str, Any] = {"sanity_relevant": False, "perfsanity_relevant": False}
        n_h, n_f = len(handled), len(filters)
        if not filters:
            msg = f"cpp_tests: {n_h} path(s) → no covering L0 YAML entry"
            return RuleResult(handled, set(), "noop", msg, **kw)
        stages = resolve_affected_stages(filters, self.yaml_index, self._stages_by_yaml)
        if not stages and not has_non_pm:
            msg = f"cpp_tests: {n_h} path(s) → {n_f} post-merge-only block(s); compiled in build stage"
            return RuleResult(handled, set(), "noop", msg, block_filters=filters, **kw)
        msg = f"cpp_tests: {n_h} path(s) → {n_f} blocks, {len(stages)} stages"
        return RuleResult(handled, stages, "cpptestsonly", msg, block_filters=filters, **kw)
