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
"""Step 4: Python bridge from C++ `BindingEntry`s to Python consumer sites and test files."""

from __future__ import annotations

import ast
import contextlib
import posixpath
import re
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

from cbts.coverage.collection.pystart import read_source_config
from cbts.coverage.selection.native_boxes import BoundClass, Fallbacks, ToolFile
from cbts.coverage.selection.native_change_analysis import (
    EXTERN_C,
    MODULE_WIDE,
    NANOBIND,
    PYTHON_JIT,
    TORCH_CLASS,
    TORCH_OP,
    WORD_RUN_RE,
    BindingEntry,
    DeclinesOnce,
    word_pattern,
)
from cbts.coverage.selection.native_checkout import git_paths
from cbts.coverage.selection.native_modeling_v2 import (
    MV2_LOADERS,
    MV2_ROOT,
    MV2_ROOTS,
    Mv2Owner,
    loader_namespace,
    module_name,
    python_owner,
)
from cbts.coverage.selection.native_reference_index import Deadline
from cbts.coverage.selection.python_receivers import HOLE, Module, ReceiverIndex, dotted_parts
from cbts.rules.out_of_scope import OUT_OF_SCOPE_PREFIXES

OP_LISTING_APIS: frozenset[str] = frozenset(
    {"_jit_get_all_schemas", "_jit_get_schemas_for_operator"}
)

_READONLY_OP_REGISTRY_UNITS: frozenset[tuple[str, str]] = frozenset(
    {("tensorrt_llm/_torch/compilation/utils.py", "inplace_info")}
)

_PYTEST_ROOT_PREFIXES = (
    "tests/unittest/",
    "tests/integration/defs/",
    "tests/",
)

PYTHON_NAME_STOPLIST: frozenset[str] = frozenset(
    (
        "add append begin clear close copy count create data default delete dump empty enabled end "
        "finish forward free from_pretrained generate get handle index info init input items keys "
        "load name next open output pop put read release remove reset resize run save send set "
        "shape size split start step stop stream to type update value values wait write"
    ).split()
)

_IGNORED_PREFIXES = (
    "jenkins/",
    "docs/",
    "3rdparty/",
    "cpp/",
    ".github/",
    "agent-flow/",
    "triton_backend/all_models/tests/",
    "triton_kernels/",
)
_TRITON_TEST_DIR = "tests/integration/defs/triton_server"
_REGISTRATION_CALLS = frozenset(
    {
        "register_fake",
        "impl_abstract",
        "_register_fake",
        "register_autograd",
        "register_kernel",
        "register_op",
    }
)


def recorded_product_trees() -> tuple[str, ...]:
    """Non-test product/script directory prefixes recorded in `coveragerc.template`."""
    raw = read_source_config().get("run", "include", fallback="")
    prefixes: list[str] = []
    for pat in raw.splitlines():
        p = pat.strip()
        if p and "/" in p and not p.startswith("tests/"):
            prefix = p.partition("*")[0]
            if prefix.endswith("/") and prefix not in prefixes:
                prefixes.append(prefix)
    return tuple(prefixes) or ("tensorrt_llm/", "examples/", "scripts/")


def _hole_matches(pattern: str, candidate: str) -> bool:
    """Whether `pattern` (where `HOLE` stands for any substring) can produce `candidate`."""
    if HOLE not in pattern:
        return pattern == candidate
    parts = [re.escape(part) for part in pattern.split(HOLE)]
    return re.fullmatch(".*".join(parts), candidate) is not None


def _reads_registrations_only(module: Module, node: ast.AST) -> bool:
    """Return True if the op/member listing at `node` only inspects schema/name metadata."""
    scope = module.lookup_scope(node)
    for child in ast.walk(scope):
        if isinstance(child, ast.Call):
            cparts = dotted_parts(child.func)
            fname = (
                cparts[-1]
                if cparts and (len(cparts) == 1 or cparts[0] in ("builtins", "__builtin__"))
                else ""
            )
            if fname in {"eval", "exec", "lookup_op"}:
                return False
            if fname == "getattr" and not module.only_tested(child):
                return False
    return True


@dataclass(frozen=True, order=True)
class PythonRef:
    path: str
    line: int
    entry: BindingEntry
    kind: str = "call"

    def __str__(self) -> str:
        return f"{self.path}:{self.line} ({self.entry.key()}, {self.kind})"


@dataclass
class BridgeResult(DeclinesOnce):
    consumers: list[PythonRef] = field(default_factory=list)
    excluded: list[tuple[PythonRef, str]] = field(default_factory=list)
    test_refs: list[PythonRef] = field(default_factory=list)
    test_paths: set[str] = field(default_factory=set)
    listing_test_paths: dict[BindingEntry, set[str]] = field(default_factory=dict)
    test_rows: set[str] = field(default_factory=set)
    listing_test_rows: dict[BindingEntry, set[str]] = field(default_factory=dict)
    unreferenced: set[BindingEntry] = field(default_factory=set)
    fallbacks: Fallbacks = field(default_factory=Fallbacks)
    limitation: str = ""
    category: str = ""


class PythonBridge:
    """Resolves C++ `BindingEntry`s to product `PythonRef`s and test-tree targets."""

    def __init__(
        self,
        repo_root: Path,
        *,
        read_source: Callable[[str], str | None] | None = None,
        recorded_tests: Callable[[str, int], set[str] | None] | None = None,
        exclude_untyped: bool = False,
        members_by_class: bool = False,
    ) -> None:
        self.repo_root = Path(repo_root)
        self._custom_read = read_source
        self.recorded_tests = recorded_tests
        self.exclude_untyped = exclude_untyped
        self.members_by_class = members_by_class
        self._source_cache: dict[str, str | None] = {}
        self._grep_cache: dict[str, set[str]] = {}
        self._entry_cache: dict[BindingEntry, tuple[BridgeResult, bool]] = {}
        self._callers_cache: dict[
            tuple[str, frozenset[str]], list[tuple[str, set[int], set[str]]]
        ] = {}
        self.receivers = ReceiverIndex(self.read)
        self._deadline: Deadline | None = None
        self._script_prefixes = recorded_product_trees()

    @contextlib.contextmanager
    def within(self, deadline: Deadline | None) -> Iterator[None]:
        prev = self._deadline
        self._deadline = deadline
        try:
            yield
        finally:
            self._deadline = prev

    def _check_deadline(self, res: BridgeResult, step: str) -> bool:
        if self._deadline is not None and self._deadline.passed():
            res.decline(
                "native_too_broad",
                f"native_too_broad:time:{int(self._deadline.seconds)}s at {step}",
            )
            return True
        return False

    def read(self, path: str) -> str | None:
        if path in self._source_cache:
            return self._source_cache[path]
        if self._custom_read is not None:
            src = self._custom_read(path)
        else:
            full = self.repo_root / path
            try:
                src = full.read_text(encoding="utf-8", errors="replace") if full.is_file() else None
            except OSError:
                src = None
        self._source_cache[path] = src
        return src

    def module(self, path: str) -> Module | None:
        src = self.read(path)
        if src is None:
            return None
        return Module.parse(path, src)

    @cached_property
    def tracked_python_files(self) -> tuple[str, ...]:
        if self._custom_read is None and (self.repo_root / ".git").exists():
            try:
                paths = git_paths(["ls-files", "*.py"], self.repo_root)
                if paths:
                    return tuple(sorted(paths))
            except Exception:
                pass
        return tuple(
            sorted(
                str(p.relative_to(self.repo_root))
                for p in self.repo_root.rglob("*.py")
                if p.is_file() and ".git" not in p.parts
            )
        )

    def _path_scope(self, path: str) -> str:
        if path.startswith("tensorrt_llm/") or any(
            path.startswith(p) for p in self._script_prefixes
        ):
            return "product"
        if path.startswith("tests/"):
            return "test"
        if path.startswith("triton_backend/") and not path.startswith(
            "triton_backend/all_models/tests/"
        ):
            return "triton"
        if any(path.startswith(p) for p in _IGNORED_PREFIXES) or any(
            path.startswith(p) for p in OUT_OF_SCOPE_PREFIXES
        ):
            return "ignored"
        return "external"

    @cached_property
    def _python_grep_roots(self) -> tuple[str, ...]:
        roots = [
            p
            for p in (
                "tensorrt_llm",
                "tests",
                "examples",
                "scripts",
                "triton_backend",
                "conftest.py",
            )
            if (self.repo_root / p).exists()
        ]
        for item in self.repo_root.iterdir() if self.repo_root.is_dir() else ():
            if item.is_file() and item.suffix == ".py" and item.name not in roots:
                roots.append(item.name)
        return tuple(roots) or ("*.py",)

    @cached_property
    def _dynamic_torch_op_files(self) -> frozenset[str]:
        """Python files using `getattr`/`hasattr` alongside `torch.ops` or `MV2_LOADERS`."""
        loader_pat = "|".join((r"torch\.ops", *sorted(MV2_LOADERS)))
        if self._custom_read is None and (self.repo_root / ".git").exists():
            try:
                roots = self._python_grep_roots
                hits = git_paths(
                    [
                        "grep",
                        "-Il",
                        "-E",
                        "-e",
                        r"\b(getattr|hasattr)\b",
                        "--and",
                        "-e",
                        loader_pat,
                        "--",
                        *roots,
                    ],
                    self.repo_root,
                    allow_exit_1=True,
                )
                return frozenset(
                    p for p in hits if p.endswith(".py") and self._path_scope(p) != "ignored"
                )
            except Exception:
                pass
        rx = re.compile(loader_pat)
        out: set[str] = set()
        for p in self.tracked_python_files:
            if self._path_scope(p) == "ignored":
                continue
            src = self.read(p) or ""
            if ("getattr" in src or "hasattr" in src) and rx.search(src):
                out.add(p)
        return frozenset(out)

    def _grep_python(self, words: Iterable[str]) -> dict[str, set[str]]:
        word_list = sorted({w for w in words if w})
        out: dict[str, set[str]] = {w: set(self._grep_cache.get(w, ())) for w in word_list}
        uncached = [w for w in word_list if w not in self._grep_cache]
        if not uncached:
            return out
        by_w: dict[str, set[str]] = {w: set() for w in uncached}
        if self._custom_read is None and (self.repo_root / ".git").exists():
            pat = word_pattern(uncached)
            matched = [
                p
                for p in git_paths(
                    ["grep", "-Ilw", "-E", pat, "--", *self._python_grep_roots],
                    self.repo_root,
                    allow_exit_1=True,
                )
                if p.endswith(".py") and self._path_scope(p) != "ignored"
            ]
        else:
            matched = [p for p in self.tracked_python_files if self._path_scope(p) != "ignored"]
        uncached_set = set(uncached)
        for p in matched:
            fwords = set(WORD_RUN_RE.findall(self.read(p) or ""))
            for w in uncached_set & fwords:
                by_w[w].add(p)
        for w, hits in by_w.items():
            self._grep_cache[w] = hits
            out[w] = set(hits)
        return out

    def resolve(
        self,
        entries: Iterable[BindingEntry],
        class_members: Mapping[tuple[str, str, str], set[str]] | None = None,
        *,
        deadline: Deadline | None = None,
    ) -> BridgeResult:
        """Resolve `entries` to product `consumers`, `test_paths`, `test_rows`, and `fallbacks`."""
        self._deadline = deadline
        res = BridgeResult()
        entry_list = sorted(set(entries))
        if not entry_list:
            return res

        expanded: list[BindingEntry] = list(entry_list)
        if class_members and len(entry_list) <= 8:
            for e in entry_list:
                if e.kind in (TORCH_CLASS, NANOBIND) and e.owner and not e.name:
                    for mname in sorted(class_members.get((e.kind, e.namespace, e.owner), ())):
                        if (
                            mname.startswith("__") and mname.endswith("__")
                        ) or mname in PYTHON_NAME_STOPLIST:
                            continue
                        me = BindingEntry(e.kind, e.namespace, e.owner, mname)
                        if me not in expanded:
                            expanded.append(me)

        search_words: set[str] = set()
        for e in expanded:
            if e.kind == PYTHON_JIT or e in self._entry_cache:
                continue
            if e.name and e.name not in (MODULE_WIDE, "__init__"):
                if e.name not in PYTHON_NAME_STOPLIST and not (
                    e.owner and e.name.startswith("__") and e.name.endswith("__")
                ):
                    search_words.add(e.name)
            if e.owner and e.owner != MODULE_WIDE:
                search_words.add(e.owner)
            if e.kind == NANOBIND and not e.owner and e.namespace not in ("", "bindings"):
                search_words.add(e.namespace)
        if any(e.kind == TORCH_OP for e in expanded):
            search_words.update(OP_LISTING_APIS)

        hits_by_word = self._grep_python(search_words)
        referenced: set[BindingEntry] = set()

        idx_e = 0
        while idx_e < len(expanded):
            e = expanded[idx_e]
            idx_e += 1
            if self._check_deadline(res, f"bridging {e.key()}"):
                return res
            if e.kind == PYTHON_JIT:
                referenced.add(e)
                self._record_hit(e.namespace, int(e.name), e, "compile_caller", res)
                continue

            if e.kind in (TORCH_CLASS, NANOBIND, EXTERN_C) and e.name and e.name != MODULE_WIDE:
                is_dunder = bool(
                    e.owner
                    and e.name.startswith("__")
                    and e.name.endswith("__")
                    and e.name != "__init__"
                )
                is_generic = (
                    e.name.strip() in PYTHON_NAME_STOPLIST or len(hits_by_word.get(e.name, ())) > 80
                )
                if is_dunder or is_generic:
                    cls_entry = BindingEntry(e.kind, e.namespace, e.owner, "")
                    if (
                        (is_dunder or self.members_by_class or cls_entry in entry_list)
                        and e.owner
                        and e.owner != MODULE_WIDE
                    ):
                        res.fallbacks.add(
                            BoundClass(f"{e.namespace}.{e.owner}"),
                            f"member {e.name} matched by class {e.owner}",
                        )
                        if cls_entry not in expanded:
                            expanded.append(cls_entry)
                            if cls_entry.owner not in hits_by_word:
                                hits_by_word.update(self._grep_python([cls_entry.owner]))
                        referenced.add(e)
                        continue
                    if is_dunder or e.name.strip() in PYTHON_NAME_STOPLIST:
                        cat = "native_member_protocol" if is_dunder else "native_member_too_generic"
                        res.decline(
                            cat,
                            f"{e.key()}: member name {e.name} cannot be bounded by name search",
                        )
                        return res

            if e in self._entry_cache:
                sub_res, is_ref = self._entry_cache[e]
                if sub_res.limitation:
                    res.decline(sub_res.category, sub_res.limitation)
                    return res
                res.consumers.extend(sub_res.consumers)
                res.excluded.extend(sub_res.excluded)
                res.test_refs.extend(sub_res.test_refs)
                res.test_paths.update(sub_res.test_paths)
                res.fallbacks.merge(sub_res.fallbacks)
                if is_ref:
                    referenced.add(e)
                continue

            sub_res = BridgeResult()
            sub_ref: set[BindingEntry] = set()
            cand_files: set[str] = set()
            if e.name and e.name not in (MODULE_WIDE, "__init__"):
                cand_files |= hits_by_word.get(e.name, set())
            elif e.owner and e.owner != MODULE_WIDE:
                cand_files |= hits_by_word.get(e.owner, set())
            if e.kind == NANOBIND and not e.owner and e.namespace not in ("", "bindings"):
                cand_files &= hits_by_word.get(e.namespace, set())
            if e.kind == TORCH_OP:
                for api in OP_LISTING_APIS:
                    cand_files |= hits_by_word.get(api, set())
                cand_files |= self._dynamic_torch_op_files

            for path in sorted(cand_files):
                if self._check_deadline(res, f"scanning {path}"):
                    return res
                if (
                    e.owner
                    and e.name not in ("", MODULE_WIDE, "__init__")
                    and f".{e.name}" not in (self.read(path) or "")
                ):
                    continue
                mod = self.module(path)
                if mod is None:
                    res.decline("native_python_unparsable", f"unparsable Python file: {path}")
                    return res
                self._scan_module_for_entry(mod, e, sub_ref, sub_res)
                if sub_res.limitation:
                    self._entry_cache[e] = (sub_res, False)
                    res.decline(sub_res.category, sub_res.limitation)
                    return res
            self._entry_cache[e] = (sub_res, e in sub_ref)
            res.consumers.extend(sub_res.consumers)
            res.excluded.extend(sub_res.excluded)
            res.test_refs.extend(sub_res.test_refs)
            res.test_paths.update(sub_res.test_paths)
            res.fallbacks.merge(sub_res.fallbacks)
            referenced |= sub_ref

        for e in entry_list:
            if e not in referenced:
                if (
                    e.owner
                    and not e.name
                    and any(
                        sub.kind == e.kind
                        and sub.namespace == e.namespace
                        and sub.owner == e.owner
                        and sub in referenced
                        for sub in expanded
                    )
                ):
                    continue
                res.unreferenced.add(e)

        self._resolve_test_paths(res)
        return res

    def _scan_module_for_entry(
        self,
        mod: Module,
        entry: BindingEntry,
        referenced: set[BindingEntry],
        res: BridgeResult,
    ) -> None:
        path = mod.path
        if entry.kind == TORCH_OP:
            op = entry.name
            ns = entry.namespace
            for node in ast.walk(mod.tree):
                ln = getattr(node, "lineno", 1)
                if isinstance(node, ast.Attribute) and node.attr == op:
                    parts = dotted_parts(node)
                    if parts and len(parts) >= 4 and parts[-4:-1] == ("torch", "ops", ns):
                        referenced.add(entry)
                        if self._in_fake_registration(mod, node):
                            continue
                        kind = "registration" if self._is_registration_site(mod, node) else "call"
                        self._record_hit(path, ln, entry, kind, res)
                    elif parts and len(parts) == 2 and parts[1] == op:
                        base_expr = mod.single_binding(node, parts[0])
                        if base_expr is not None and self._matches_torch_ops_ns(mod, base_expr, ns):
                            referenced.add(entry)
                            if self._in_fake_registration(mod, node):
                                continue
                            kind = (
                                "registration" if self._is_registration_site(mod, node) else "call"
                            )
                            self._record_hit(path, ln, entry, kind, res)
                elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                    if node.value in (f"{ns}::{op}", f"torch.ops.{ns}.{op}") or (
                        node.value.startswith(f"{ns}::{op}.")
                    ):
                        referenced.add(entry)
                        if self._in_fake_registration(mod, node):
                            continue
                        kind = "registration" if self._is_registration_site(mod, node) else "call"
                        self._record_hit(path, ln, entry, kind, res)
                elif isinstance(node, ast.Call):
                    cparts = dotted_parts(node.func)
                    cname = (
                        cparts[-1]
                        if cparts and (len(cparts) == 1 or cparts[0] in ("builtins", "__builtin__"))
                        else ""
                    )
                    if cname in ("getattr", "hasattr") and len(node.args) >= 2:
                        if self._matches_torch_ops_ns(mod, node.args[0], ns):
                            pats = mod.possible_strings(node.args[1])
                            is_test_scope = self._path_scope(path) == "test"
                            mv2_owner = python_owner(path, lambda _: set())
                            if pats is None:
                                if not mod.only_tested(node):
                                    if is_test_scope:
                                        referenced.add(entry)
                                        self._record_hit(path, ln, entry, "call", res)
                                    elif mv2_owner is not None:
                                        referenced.add(entry)
                                        res.fallbacks.add(
                                            mv2_owner,
                                            f"dynamic op lookup in {path}:{ln}",
                                        )
                                    else:
                                        res.decline(
                                            "native_dynamic_lookup",
                                            f"unresolved dynamic op lookup in {path}:{ln}",
                                        )
                                        return
                            else:
                                for pat in pats:
                                    if _hole_matches(pat, op):
                                        if (
                                            HOLE in pat
                                            and cname == "getattr"
                                            and not mod.only_tested(node)
                                            and not is_test_scope
                                        ):
                                            if mv2_owner is not None:
                                                referenced.add(entry)
                                                res.fallbacks.add(
                                                    mv2_owner,
                                                    f"dynamic op pattern {pat!r} in {path}:{ln}",
                                                )
                                                continue
                                            res.decline(
                                                "native_dynamic_lookup",
                                                f"dynamic op pattern {pat!r} matches {entry.key()} at {path}:{ln}",
                                            )
                                            return
                                        referenced.add(entry)
                                        kind = (
                                            "registration"
                                            if self._is_registration_site(mod, node)
                                            else "call"
                                        )
                                        self._record_hit(path, ln, entry, kind, res)
                    parts = dotted_parts(node.func)
                    tail = parts[-1] if parts else ""
                    if tail in OP_LISTING_APIS or (
                        tail in ("dir", "vars")
                        and node.args
                        and self._matches_torch_ops_ns(mod, node.args[0], ns)
                    ):
                        referenced.add(entry)
                        kind = "listing" if _reads_registrations_only(mod, node) else "call"
                        self._record_hit(path, ln, entry, kind, res)
            return

        if entry.kind == TORCH_CLASS:
            target_cls = f"torch:{entry.namespace}.{entry.owner}"
            for node in ast.walk(mod.tree):
                ln = getattr(node, "lineno", 1)
                if not entry.name or entry.name == "__init__":
                    if isinstance(node, ast.Attribute) and node.attr == entry.owner:
                        parts = dotted_parts(node)
                        if parts and parts[-3:] == (
                            "classes",
                            entry.namespace,
                            entry.owner,
                        ):
                            referenced.add(entry)
                            self._record_hit(path, ln, entry, "call", res)
                    elif (
                        isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Attribute)
                        and node.func.attr == "load_class"
                        and len(node.args) >= 2
                    ):
                        ns_txt = mod.expression_text(node.args[0])
                        cls_txt = mod.expression_text(node.args[1])
                        if ns_txt == entry.namespace and cls_txt == entry.owner:
                            referenced.add(entry)
                            self._record_hit(path, ln, entry, "call", res)
                else:
                    if isinstance(node, ast.Attribute) and node.attr == entry.name:
                        ref = PythonRef(path, ln, entry, "call")
                        rtypes = self.receivers.classify(path, node.value)
                        if rtypes is not None and target_cls not in rtypes:
                            res.excluded.append((ref, f"receiver is {sorted(rtypes)[0]}"))
                            continue
                        if (
                            rtypes is None
                            and self.exclude_untyped
                            and self._path_scope(path) == "product"
                            and not self._direct_holder_match(
                                mod, node.value, entry.namespace, entry.owner
                            )
                        ):
                            res.excluded.append((ref, "untyped receiver outside holder convention"))
                            continue
                        referenced.add(entry)
                        self._record_hit(path, ln, entry, "call", res)
            return

        # NANOBIND or EXTERN_C
        has_member = bool(entry.name and entry.name not in (MODULE_WIDE, "__init__"))
        target_name = entry.name if has_member else entry.owner
        if not target_name or target_name == MODULE_WIDE:
            return
        is_member = bool(entry.owner and entry.owner != MODULE_WIDE and has_member)
        submod = (
            entry.namespace
            if (
                entry.kind == NANOBIND
                and not entry.owner
                and entry.namespace not in ("", "bindings")
            )
            else ""
        )
        is_py_cls = not is_member and (
            target_name in mod.classes
            or (
                (imp := mod.import_bindings.get(target_name, "")).startswith("tensorrt_llm.")
                and "bindings" not in imp.split(".")
                and "kv_cache_manager_v2" not in imp.split(".")
            )
        )
        names_to_match = {target_name} if (is_member or not is_py_cls) else set()
        alias_names: set[str] = set()
        alias_stmt_ids: set[int] = set()
        if submod:
            for local, full in mod.import_bindings.items():
                if full.endswith(f".{submod}.{target_name}"):
                    alias_names.add(local)
                    names_to_match.add(local)
        for stmt in mod.tree.body:
            if (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
            ):
                rhs_parts = dotted_parts(stmt.value)
                if (
                    rhs_parts
                    and rhs_parts[-1] == target_name
                    and (not submod or submod in rhs_parts)
                ):
                    names_to_match.add(stmt.targets[0].id)
                    alias_names.add(stmt.targets[0].id)
                    alias_stmt_ids.add(id(stmt))
                    referenced.add(entry)
        cand_nodes: list[ast.AST] = []
        for nm in alias_names if is_member else names_to_match:
            cand_nodes.extend(mod.load_names.get(nm, ()))
        for nm in names_to_match:
            cand_nodes.extend(mod.load_attrs.get(nm, ()))
        for node in cand_nodes:
            ln = getattr(node, "lineno", 1)
            if (
                isinstance(node, ast.Name)
                and isinstance(node.ctx, ast.Load)
                and (node.id in alias_names if (is_member or submod) else node.id in names_to_match)
            ) or (
                isinstance(node, ast.Attribute)
                and isinstance(node.ctx, ast.Load)
                and node.attr in names_to_match
                and (not submod or (dotted_parts(node.value) or ("",))[-1] == submod)
                and (is_member or (dotted_parts(node.value) or ("",))[0] != "torch")
            ):
                if (
                    self._in_type_annotation(mod, node)
                    or self._in_fake_registration(mod, node)
                    or self._in_nodes(mod, node, alias_stmt_ids)
                ):
                    continue
                if is_member and isinstance(node, ast.Attribute):
                    rtypes = self.receivers.classify(path, node.value)
                    if (
                        rtypes is not None
                        and f"nanobind:{entry.namespace}.{entry.owner}" not in rtypes
                    ):
                        res.excluded.append(
                            (
                                PythonRef(path, ln, entry, "call"),
                                f"receiver is {sorted(rtypes)[0]}",
                            )
                        )
                        continue
                referenced.add(entry)
                self._record_hit(path, ln, entry, "call", res)

    def _direct_holder_match(self, mod: Module, expr: ast.AST, ns: str, cls_name: str) -> bool:
        """Direct `torch.classes.<ns>.<Cls>` holder check for `enhanced` mode (`exclude_untyped`)."""
        holder_attrs: set[str] = set()
        holder_vars: set[str] = set()
        found_ctor = False
        for stmt in ast.walk(mod.tree):
            if not isinstance(stmt, ast.Assign) or not isinstance(stmt.value, ast.Call):
                continue
            cparts = dotted_parts(stmt.value.func)
            is_ctor = bool(cparts and cparts[-3:] == ("classes", ns, cls_name))
            if not is_ctor and isinstance(stmt.value.func, ast.Call):
                lparts = dotted_parts(stmt.value.func.func)
                if lparts and lparts[-1] == "load_class" and len(stmt.value.func.args) >= 2:
                    is_ctor = (
                        mod.expression_text(stmt.value.func.args[0]) == ns
                        and mod.expression_text(stmt.value.func.args[1]) == cls_name
                    )
            if is_ctor:
                found_ctor = True
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Attribute):
                        holder_attrs.add(tgt.attr)
                    elif isinstance(tgt, ast.Name):
                        holder_vars.add(tgt.id)
        if found_ctor:
            if isinstance(expr, ast.Attribute):
                return expr.attr in holder_attrs
            if isinstance(expr, ast.Name):
                return expr.id in holder_vars
            return True
        return self.receivers.held(mod.path, expr, f"torch:{ns}.{cls_name}")

    def _matches_torch_ops_ns(self, mod: Module, expr: ast.AST, ns: str) -> bool:
        parts = dotted_parts(expr)
        if parts and parts[-3:] == ("torch", "ops", ns):
            return True
        if isinstance(expr, ast.Call):
            cparts = dotted_parts(expr.func)
            tail = cparts[-1] if cparts else ""
            if tail in MV2_LOADERS:
                loaded_ns = loader_namespace(tail, module_name(mod.path))
                return loaded_ns == ns
        if isinstance(expr, ast.Name):
            bound = mod.single_binding(expr, expr.id)
            if bound is not None and bound is not expr:
                return self._matches_torch_ops_ns(mod, bound, ns)
        return False

    def _in_type_annotation(self, mod: Module, node: ast.AST) -> bool:
        """Whether `node` is inside a parameter/return/variable type annotation or `TYPE_CHECKING` block."""
        cur: ast.AST | None = node
        while cur is not None:
            parent = mod.parents.get(id(cur))
            if isinstance(parent, ast.arg) and parent.annotation is cur:
                return True
            if (
                isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef))
                and parent.returns is cur
            ):
                return True
            if isinstance(parent, ast.AnnAssign) and parent.annotation is cur:
                return True
            if isinstance(parent, ast.If) and cur in parent.body:
                test = parent.test
                if (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
                    isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
                ):
                    return True
            cur = parent
        return False

    def _in_nodes(self, mod: Module, node: ast.AST, target_ids: set[int]) -> bool:
        if not target_ids:
            return False
        cur: ast.AST | None = node
        while cur is not None:
            if id(cur) in target_ids:
                return True
            cur = mod.parents.get(id(cur))
        return False

    def _in_fake_registration(self, mod: Module, node: ast.AST) -> bool:
        """Whether `node` is inside a `@register_fake` / `impl_abstract` registration."""
        cur: ast.AST | None = node
        while cur is not None:
            if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in cur.decorator_list:
                    dparts = dotted_parts(dec.func if isinstance(dec, ast.Call) else dec)
                    if dparts and dparts[-1] in _REGISTRATION_CALLS:
                        return True
                break
            if isinstance(cur, ast.Call):
                cparts = dotted_parts(cur.func)
                if cparts and cparts[-1] in _REGISTRATION_CALLS:
                    return True
            cur = mod.parents.get(id(cur))
        return False

    def _is_registration_site(self, mod: Module, node: ast.AST) -> bool:
        """Whether `node` only registers or compares an op handle without invoking it."""
        top: ast.AST = node
        while isinstance(mod.parents.get(id(top)), ast.Attribute):
            top = mod.parents[id(top)]
        parent_top = mod.parents.get(id(top))
        if mod.only_tested(top) or (
            isinstance(parent_top, ast.Compare)
            and all(isinstance(o, (ast.Is, ast.IsNot, ast.Eq, ast.NotEq)) for o in parent_top.ops)
        ):
            return True
        in_dict_key = False
        cur: ast.AST | None = node
        while cur is not None:
            parent = mod.parents.get(id(cur))
            if isinstance(parent, ast.Dict) and any(k is cur for k in parent.keys):
                in_dict_key = True
                break
            cur = parent
        if not in_dict_key:
            return False
        if (mod.path, mod.code_unit(node)) in _READONLY_OP_REGISTRY_UNITS:
            return True
        return self.exclude_untyped

    def _record_hit(
        self,
        path: str,
        line: int,
        entry: BindingEntry,
        kind: str,
        res: BridgeResult,
    ) -> None:
        scope = self._path_scope(path)
        ref = PythonRef(path, line, entry, kind)
        if scope == "product":
            if ref not in res.consumers:
                res.consumers.append(ref)
        elif scope == "test":
            if ref not in res.test_refs:
                res.test_refs.append(ref)
        elif scope == "triton":
            res.test_paths.add(_TRITON_TEST_DIR)
        elif scope == "external":
            owner = python_owner(path, lambda _: set())
            if owner is not None:
                res.fallbacks.add(owner, f"external reference in {path}:{line}")
            else:
                res.decline(
                    "native_external_reference",
                    f"reference in external file {path}:{line}",
                )

    def _resolve_test_paths(self, res: BridgeResult) -> None:
        """Map `res.test_refs` to `TouchDB` function rows (`recorded_tests`), pytest files, or `ToolFile` boxes."""
        for ref in res.test_refs:
            path, line, entry = ref.path, ref.line, ref.entry
            if self.recorded_tests is not None:
                rows = self.recorded_tests(path, line)
                if rows is not None:
                    if ref.kind == "listing":
                        res.listing_test_rows.setdefault(entry, set()).update(rows)
                    else:
                        res.test_rows.update(rows)
                    continue
            target = self._direct_test_target(path)
            if target is not None:
                if ref.kind == "listing":
                    res.listing_test_paths.setdefault(entry, set()).add(target)
                else:
                    res.test_paths.add(target)
            else:
                res.fallbacks.add(ToolFile(path), f"test helper {path}:{line}")

    def _direct_test_target(self, path: str) -> str | None:
        base = posixpath.basename(path)
        if base == "conftest.py":
            return posixpath.dirname(path) or "tests"
        if (base.startswith("test_") or base.endswith("_test.py")) and base.endswith(".py"):
            return path
        return None

    def _module_candidates_for_test_file(self, path: str) -> set[str]:
        full_mod = module_name(path)
        cands = {full_mod}
        for prefix in _PYTEST_ROOT_PREFIXES:
            if path.startswith(prefix):
                cands.add(module_name(path[len(prefix) :]))
        return {c for c in cands if c}

    def _imports_helper(self, importer_path: str, helper_path: str, stem: str) -> bool:
        mod = self.module(importer_path)
        if mod is None:
            return True
        cand_mods = self._module_candidates_for_test_file(helper_path)
        for full in mod.import_bindings.values():
            if full in cand_mods or any(full.startswith(f"{cm}.") for cm in cand_mods):
                return True
        src = self.read(importer_path) or ""
        return bool(
            any(
                k in src
                for k in ("import_module", "__import__", "run_path", "spec_from_file_location")
            )
            and stem in src
        )

    def tool_tests(self, box: ToolFile, res: BridgeResult) -> set[str]:
        """Resolve a `ToolFile` box transitively to pytest files or conftest directories that import it."""
        _ = res
        direct = self._direct_test_target(box.path)
        if direct is not None:
            return {direct}
        queue: deque[str] = deque([box.path])
        seen_helpers: set[str] = {box.path}
        out: set[str] = set()
        while queue:
            cur = queue.popleft()
            stem = posixpath.splitext(posixpath.basename(cur))[0]
            if not stem or stem == "__init__":
                stem = posixpath.basename(posixpath.dirname(cur))
            if not stem:
                continue
            for imp in sorted(self._grep_python([stem]).get(stem, set())):
                if imp == cur or not imp.startswith("tests/"):
                    continue
                if not self._imports_helper(imp, cur, stem):
                    continue
                target = self._direct_test_target(imp)
                if target is not None:
                    out.add(target)
                elif imp not in seen_helpers:
                    seen_helpers.add(imp)
                    queue.append(imp)
        return out

    def owner_files(self, owner: Mv2Owner) -> set[str]:
        rel = owner.scope[len(MV2_ROOT) :]
        prefixes = tuple(f"{r}{rel}" for r in MV2_ROOTS)
        return {p for p in self.tracked_python_files if p.startswith(prefixes)}

    def cross_file_callers_of(
        self, target_path: str, qualnames: set[str]
    ) -> list[tuple[str, set[int], set[str]]]:
        """Find product modules importing and calling top-level `qualnames` from `target_path`."""
        cache_key = (target_path, frozenset(qualnames))
        if cache_key in self._callers_cache:
            return self._callers_cache[cache_key]
        top_names = {q.partition(".")[0] for q in qualnames if q and q != "<module>"}
        if not top_names:
            return []
        hits = self._grep_python(top_names)
        cand_files: set[str] = set()
        for w in top_names:
            cand_files |= hits.get(w, set())
        target_mod = module_name(target_path)
        out: list[tuple[str, set[int], set[str]]] = []
        for path in sorted(cand_files - {target_path}):
            if self._path_scope(path) != "product":
                continue
            mod = self.module(path)
            if mod is None:
                continue
            local_aliases = {
                local
                for local, full in mod.import_bindings.items()
                if full in {f"{target_mod}.{n}" for n in top_names}
            }
            mod_aliases = {
                local for local, full in mod.import_bindings.items() if full == target_mod
            }
            if not local_aliases and not mod_aliases:
                continue
            lines: set[int] = set()
            quals: set[str] = set()
            for alias in local_aliases:
                for node in mod.load_names.get(alias, ()):
                    if not self._in_type_annotation(mod, node):
                        ln = getattr(node, "lineno", 0)
                        if ln:
                            lines.add(ln)
                            quals.add(mod.code_unit(node))
            for n in top_names if mod_aliases else ():
                for attr_node in mod.load_attrs.get(n, ()):
                    if (
                        isinstance(attr_node.value, ast.Name)
                        and attr_node.value.id in mod_aliases
                        and not self._in_type_annotation(mod, attr_node)
                    ):
                        ln = getattr(attr_node, "lineno", 0)
                        if ln:
                            lines.add(ln)
                            quals.add(mod.code_unit(attr_node))
            if lines:
                out.append((path, lines, quals))
        self._callers_cache[cache_key] = out
        return out
