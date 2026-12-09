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
"""Step 2 facade: repository files, static include graph, JIT, and generator facts."""

from __future__ import annotations

import ast
import contextlib
import posixpath
import re
import subprocess
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

from cbts.coverage.selection.native_change_analysis import (
    INCLUDE_RE,
    NATIVE_SOURCE_SUFFIXES,
    WORD_RUN_RE,
    CppFile,
    CppRegion,
    NativePathClass,
    Seed,
    classify_native_path,
    is_lfs_pointer_text,
    is_translation_unit,
    mask_cpp,
    native_owner,
    parse_cpp,
    std_header,
)
from cbts.coverage.selection.native_generators import (
    GeneratorSite,
    python_string_words,
    written_includes,
)
from cbts.coverage.selection.native_jit import JitSystem, build_jit_systems
from cbts.coverage.selection.native_modeling_v2 import MV2_MODELS
from cbts.coverage.selection.native_python_jit import PythonCompileSite, find_python_compile_sites
from cbts.coverage.selection.native_scopes import EXTERNAL_NAMESPACES
from cbts.rules.modeling_v2_source import routed_targets

GIT_TIMEOUT = 120.0
_MAX_INCLUDE_CLOSURE = 1500
_CURRENT_DEADLINE: float | None = None
_FORCED_INCLUDE_RE = re.compile(
    r"(?:^|[\s\"])(?:-include|-imacros|--pre-include|/FI)(?:$|[\s\"=])|\btarget_precompile_headers\s*\("
)
_CONFIGURE_FILE_RE = re.compile(
    r"\bconfigure_file\s*\(\s*([^\s)#\"]+|\"[^\"]+\")\s+([^\s)#\"]+|\"[^\"]+\")",
    re.IGNORECASE,
)
_PY_SCRIPT_TOKEN_RE = re.compile(r"([A-Za-z0-9_./${}-]+\.py)\b")


class GitError(RuntimeError):
    """Raised when a git command fails or cannot be executed."""


class GitTimeout(GitError):
    """Raised when a git command exceeds `GIT_TIMEOUT` or the active `git_deadline`."""

    def __init__(self, message: str, *, at_deadline: bool = False) -> None:
        super().__init__(message)
        self.at_deadline = at_deadline


@contextlib.contextmanager
def git_deadline(deadline_at: float | None) -> Iterator[None]:
    """Bound all `run_git` / `git_result` calls within this block to `deadline_at`."""
    global _CURRENT_DEADLINE
    prev = _CURRENT_DEADLINE
    _CURRENT_DEADLINE = deadline_at
    try:
        yield
    finally:
        _CURRENT_DEADLINE = prev


def git_result(
    args: Sequence[str],
    repo_root: Path,
    *,
    allow_exit_1: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Run `git <args>` in `repo_root`, enforcing `GIT_TIMEOUT` and `_CURRENT_DEADLINE`."""
    now = time.monotonic()
    timeout = GIT_TIMEOUT
    at_deadline = False
    if _CURRENT_DEADLINE is not None:
        rem = _CURRENT_DEADLINE - now
        if rem <= 0:
            raise GitTimeout(
                f"git {args[0] if args else ''} deadline exceeded before start",
                at_deadline=True,
            )
        if rem < timeout:
            timeout = rem
            at_deadline = True
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=repo_root,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise GitTimeout(
            f"git {' '.join(args[:3])} timed out after {timeout:.1f}s",
            at_deadline=at_deadline,
        ) from exc
    except OSError as exc:
        raise GitError(f"failed to run git: {exc}") from exc
    if proc.returncode != 0 and not (allow_exit_1 and proc.returncode == 1):
        raise GitError(
            f"git {' '.join(args[:3])} failed (rc={proc.returncode}): {proc.stderr.strip()}"
        )
    return proc


def run_git(args: Sequence[str], repo_root: Path, *, allow_exit_1: bool = False) -> str:
    return git_result(args, repo_root, allow_exit_1=allow_exit_1).stdout


def git_paths(args: Sequence[str], repo_root: Path, *, allow_exit_1: bool = False) -> list[str]:
    out = run_git(args, repo_root, allow_exit_1=allow_exit_1)
    return [line for line in out.splitlines() if line]


def include_outside_checkout(quote: str, target: str) -> bool:
    """Whether `#include <target>` or `#include "target"` names a system, third-party, or generated leaf header."""
    if std_header(target):
        return True
    first = target.split("/")[0]
    if quote == "<" and first not in ("tensorrt_llm", "trtllm"):
        return True
    if first.startswith(
        (
            "cuda",
            "nvrtc",
            "3rdparty",
            "ucxx",
            "nixl",
            "transfer_engine",
            "63_hopper",
            "flashinfer",
            "cutlass",
            "cute",
            "cub",
            "thrust",
            "torch",
            "ATen",
            "c10",
            "nanobind",
            "pybind11",
            "nccl",
            "nvtx",
            "NvInfer",
            "gtest",
            "nlohmann",
            "trtllm",
        )
    ):
        return True
    return target.endswith((".inc", "fmha_cubin.h", "xqa_sources.h"))


def _strip_cmake_comments(source: str) -> str:
    source = re.sub(r"#\[(=*)\[.*?\]\1\]", "", source, flags=re.DOTALL)
    out_lines: list[str] = []
    for raw in source.splitlines():
        in_q = esc = False
        chars: list[str] = []
        for ch in raw:
            if esc:
                chars.append(ch)
                esc = False
            elif ch == "\\":
                chars.append(ch)
                esc = True
            elif ch == '"':
                in_q = not in_q
                chars.append(ch)
            elif ch == "#" and not in_q:
                break
            else:
                chars.append(ch)
        out_lines.append("".join(chars))
    return "\n".join(out_lines)


def _norm_cmake_rel(directory: str, raw: str) -> str:
    val = raw.strip('"')
    val = val.replace("${CMAKE_CURRENT_SOURCE_DIR}", directory or ".")
    val = val.replace("${CMAKE_CURRENT_LIST_DIR}", directory or ".")
    val = val.replace("${PROJECT_SOURCE_DIR}", "cpp")
    val = val.replace("${CMAKE_SOURCE_DIR}", "cpp")
    val = val.replace("${TRTLLM_REPO_ROOT_DIR}/", "")
    val = val.replace("${TRTLLM_REPO_ROOT_DIR}", ".")
    val = re.sub(r"\$\{[^}]+\}", "", val).strip("/")
    if not val:
        return ""
    if val.startswith(("cpp/", "tensorrt_llm/", "scripts/", "jenkins/")):
        return posixpath.normpath(val)
    return (
        posixpath.normpath(posixpath.join(directory, val)) if directory else posixpath.normpath(val)
    )


@dataclass
class GeneratedModel:
    scripts: dict[str, tuple[str, ...]] = field(default_factory=dict)
    configured: dict[str, str] = field(default_factory=dict)
    forced_includes: bool = False


class NativeCheckout:
    """Cached repository and Slot B include-graph facade for CBTS Native."""

    def __init__(
        self,
        repo_root: Path,
        *,
        read_source: Callable[[str], str | None] | None = None,
        enhanced: bool = False,
    ) -> None:
        self.repo_root = Path(repo_root)
        self._custom_read = read_source
        self.enhanced = enhanced
        self._source_cache: dict[str, str | None] = {}
        self._words_cache: dict[str, frozenset[str]] = {}
        self._closure_cache: dict[str, frozenset[str] | None] = {}
        self._gen_view_cache: dict[str, frozenset[str] | None] = {}
        self._cpp_grep_cache: dict[str, set[str]] = {}

    def read(self, path: str) -> str | None:
        if path in self._source_cache:
            return self._source_cache[path]
        if self._custom_read is not None:
            res = self._custom_read(path)
        else:
            full = self.repo_root / path
            try:
                res = full.read_text(encoding="utf-8", errors="replace") if full.is_file() else None
            except OSError:
                res = None
        self._source_cache[path] = res
        return res

    def parsed(self, path: str) -> CppFile | None:
        src = self.read(path)
        if src is None:
            return None
        return parse_cpp(src, path=path, owner=native_owner(path))

    @cached_property
    def tracked_files(self) -> frozenset[str]:
        try:
            paths = [p for p in run_git(["ls-files", "-z"], self.repo_root).split("\0") if p]
            if paths:
                return frozenset(paths)
        except GitTimeout:
            raise
        except Exception:
            pass
        return frozenset(
            str(p.relative_to(self.repo_root))
            for p in self.repo_root.rglob("*")
            if p.is_file() and ".git" not in p.parts
        )

    @cached_property
    def _headers_by_basename(self) -> dict[str, list[str]]:
        by_name: dict[str, list[str]] = {}
        for path in sorted(self.tracked_files):
            if not path.startswith("3rdparty/") and path.endswith(NATIVE_SOURCE_SUFFIXES):
                by_name.setdefault(posixpath.basename(path), []).append(path)
        return by_name

    @cached_property
    def generated(self) -> GeneratedModel:
        model = GeneratedModel()
        tracked = self.tracked_files
        for path in sorted(tracked):
            if (
                path.startswith("cpp/tensorrt_llm/")
                and path.endswith(".py")
                and not path.startswith(
                    (
                        "cpp/tensorrt_llm/deep_ep/",
                        "cpp/tensorrt_llm/deep_gemm/",
                        "cpp/tensorrt_llm/flash_mla/",
                    )
                )
            ):
                model.scripts.setdefault(path, ())
            if not (path.endswith("CMakeLists.txt") or path.endswith(".cmake")):
                continue
            if path.startswith(
                (
                    "3rdparty/",
                    "cpp/tests/",
                    "cpp/micro_benchmarks/",
                    "cpp/tensorrt_llm/deep_ep/",
                    "cpp/tensorrt_llm/deep_gemm/",
                    "cpp/tensorrt_llm/flash_mla/",
                )
            ):
                continue
            src = self.read(path)
            if not src:
                continue
            cleaned = _strip_cmake_comments(src)
            if _FORCED_INCLUDE_RE.search(cleaned):
                model.forced_includes = True
            directory = posixpath.dirname(path)
            for cm in _CONFIGURE_FILE_RE.finditer(cleaned):
                inp = _norm_cmake_rel(directory, cm.group(1))
                out_base = posixpath.basename(cm.group(2).strip('"'))
                if inp in tracked and out_base:
                    model.configured[out_base] = inp
            for pm in _PY_SCRIPT_TOKEN_RE.finditer(cleaned):
                raw_py = pm.group(1)
                cand = _norm_cmake_rel(directory, raw_py)
                if cand in tracked and cand.startswith(("cpp/tensorrt_llm/", "scripts/")):
                    if posixpath.basename(cand) not in ("build_wheel.py", "version.py", "setup.py"):
                        model.scripts.setdefault(cand, ())
                else:
                    base_py = posixpath.basename(raw_py)
                    if base_py not in (
                        "build_wheel.py",
                        "version.py",
                        "setup.py",
                        "setup_library.py",
                    ):
                        for hit in tracked:
                            if hit.startswith(f"{directory}/") and hit.endswith(f"/{base_py}"):
                                model.scripts.setdefault(hit, ())
        return model

    @property
    def forced_includes(self) -> bool:
        return self.generated.forced_includes

    def path_class(self, path: str) -> NativePathClass:
        return classify_native_path(path)

    def resolve_include(self, including_path: str, target: str) -> list[str]:
        """Resolve `#include <target>` or `#include "target"` from `including_path` to tracked files."""
        norm_target = posixpath.normpath(target)
        candidates: list[str] = []
        if including_path:
            rel = posixpath.normpath(posixpath.join(posixpath.dirname(including_path), norm_target))
            if rel in self.tracked_files:
                candidates.append(rel)
        for prefix in ("cpp/include", "cpp", "cpp/tensorrt_llm"):
            cand = posixpath.normpath(posixpath.join(prefix, norm_target))
            if cand in self.tracked_files and cand not in candidates:
                candidates.append(cand)
        if norm_target in self.tracked_files and norm_target not in candidates:
            candidates.append(norm_target)
        if not candidates:
            base = posixpath.basename(norm_target)
            if base in self.generated.configured:
                tmpl = self.generated.configured[base]
                if tmpl in self.tracked_files:
                    return [tmpl]
            for hit in self._headers_by_basename.get(base, ()):
                if (
                    hit.endswith(f"/{norm_target}")
                    or hit == norm_target
                    or ("/" not in norm_target)
                ):
                    candidates.append(hit)
        return candidates

    @cached_property
    def _include_graph(
        self,
    ) -> tuple[dict[str, set[str]], dict[str, dict[str, int]], set[str]]:
        """Build `(forward_includes, reverse_including_lines, unknown_includers)` across C/C++ files."""
        forward: dict[str, set[str]] = {}
        reverse_lines: dict[str, dict[str, int]] = {}
        unknown: set[str] = set()
        cpp_set = {
            p
            for p in self.tracked_files
            if not p.startswith(
                ("3rdparty/", "cpp/kernels/", "cpp/tests/", "cpp/micro_benchmarks/")
            )
            and p.endswith(NATIVE_SOURCE_SUFFIXES)
        }
        raw_inc_by_file: dict[str, list[tuple[int, str]]] | None = None
        needs_full_mask: set[str] = set()
        if self._custom_read is None and (self.repo_root / ".git").exists():
            try:
                raw_inc_by_file = {}
                out = run_git(
                    [
                        "grep",
                        "-In",
                        "-E",
                        r"^\s*(?:/\*.*\*/\s*)?#\s*(?:include\b|\\$)",
                        "--",
                        "cpp/include/",
                        "cpp/tensorrt_llm/",
                        "cpp/cmake/",
                        "tensorrt_llm/",
                    ],
                    self.repo_root,
                    allow_exit_1=True,
                )
                for rec in out.splitlines():
                    p1, sep1, rest = rec.partition(":")
                    if not sep1 or p1 not in cpp_set:
                        continue
                    ln_s, sep2, txt = rest.partition(":")
                    if not sep2 or not ln_s.isdigit():
                        continue
                    if "/*" in txt or txt.endswith("\\"):
                        needs_full_mask.add(p1)
                    elif "#" in txt:
                        raw_inc_by_file.setdefault(p1, []).append(
                            (int(ln_s), txt.partition("//")[0].lstrip())
                        )
            except GitTimeout:
                raise
            except Exception:
                raw_inc_by_file = None

        iter_paths = (
            sorted(set(raw_inc_by_file) | needs_full_mask)
            if raw_inc_by_file is not None
            else sorted(cpp_set)
        )
        for path in iter_paths:
            if raw_inc_by_file is not None and path not in needs_full_mask:
                directives = raw_inc_by_file.get(path, ())
            else:
                src = self.read(path)
                if not src or is_lfs_pointer_text(src) or "#" not in src:
                    continue
                directives = (
                    [(s_ln, d_text) for s_ln, _e_ln, d_text in mask_cpp(src).directives]
                    if ("\\\n" in src or "/*" in src)
                    else [
                        (ln, raw.partition("//")[0].lstrip())
                        for ln, raw in enumerate(src.splitlines(), start=1)
                        if "#" in raw
                    ]
                )
            for s_ln, d_text in directives:
                if not d_text.startswith("#"):
                    continue
                m = INCLUDE_RE.match(d_text)
                if not m:
                    continue
                quote, target = m.group(1), m.group(2).strip()
                resolved = self.resolve_include(path, target)
                if resolved:
                    forward.setdefault(path, set()).update(resolved)
                    for r in resolved:
                        rev = reverse_lines.setdefault(r, {})
                        if path not in rev:
                            rev[path] = s_ln
                elif not include_outside_checkout(quote, target):
                    unknown.add(path)
        return forward, reverse_lines, unknown

    def include_closure(self, path: str) -> frozenset[str] | None:
        """Transitive `#include` closure starting from `path`, or None if exceeding `_MAX_INCLUDE_CLOSURE`."""
        if path in self._closure_cache:
            return self._closure_cache[path]
        forward, _, _ = self._include_graph
        visited: set[str] = {path}
        queue = [path]
        while queue:
            cur = queue.pop()
            for nxt in forward.get(cur, ()):
                if nxt not in visited:
                    visited.add(nxt)
                    if len(visited) > _MAX_INCLUDE_CLOSURE:
                        self._closure_cache[path] = None
                        return None
                    queue.append(nxt)
        res = frozenset(visited)
        self._closure_cache[path] = res
        return res

    def including_lines(self, path: str) -> dict[str, int]:
        """Direct includers of `path` mapped to their `#include` line number."""
        _, reverse_lines, _ = self._include_graph
        return dict(reverse_lines.get(path, {}))

    def includers(self, path: str) -> set[str]:
        """All files that directly or transitively `#include` `path` (including `path` itself)."""
        _, reverse_lines, _ = self._include_graph
        visited: set[str] = {path}
        queue = [path]
        while queue:
            cur = queue.pop()
            for inc in reverse_lines.get(cur, ()):
                if inc not in visited:
                    visited.add(inc)
                    queue.append(inc)
        return visited

    def includers_of(self, paths: Iterable[str]) -> set[str]:
        """Slot B facade: union of transitive includers for `paths`."""
        out: set[str] = set()
        for path in paths:
            out |= self.includers(path)
        return out

    def visible_from(self, declaring_files: Iterable[str]) -> set[str] | None:
        """Slot B facade: files that transitively include `declaring_files`, plus `unknown_includers`."""
        _, _, unknown = self._include_graph
        out: set[str] = set()
        for path in (*declaring_files, *unknown):
            out |= self.includers(path)
            if len(out) > _MAX_INCLUDE_CLOSURE:
                return None
        return out

    def private_source(self, path: str) -> bool:
        """True iff `path` is a translation unit (`.cpp`/`.cu`/etc.) included by no other file."""
        if not is_translation_unit(path):
            return False
        _, reverse_lines, _ = self._include_graph
        return not bool(reverse_lines.get(path))

    def own_regions(self, seed: Seed) -> tuple[CppFile, list[CppRegion]] | None:
        if not seed.origin:
            return None
        cf = self.parsed(seed.origin)
        if cf is None or cf.limitation:
            return None
        matched = [
            r
            for r in cf.regions
            if r.name == seed.name
            and (
                not seed.class_name or r.class_name == seed.class_name or r.name == seed.class_name
            )
        ]
        if not matched:
            matched = [r for r in cf.regions if r.name == seed.name]
        return (cf, matched) if matched else (cf, [])

    def words_of(self, path: str) -> frozenset[str]:
        if path in self._words_cache:
            return self._words_cache[path]
        src = self.read(path) or ""
        words = frozenset(WORD_RUN_RE.findall(src))
        self._words_cache[path] = words
        return words

    def generated_view(self, generator: str) -> frozenset[str] | None:
        """Transitive `#include` closure of all headers written by `generator`, or None if unbounded."""
        if generator in self._gen_view_cache:
            return self._gen_view_cache[generator]
        src = self.read(generator)
        if src is None:
            self._gen_view_cache[generator] = None
            return None
        incs = written_includes(src, drop_statements=self.enhanced)
        if incs is None:
            self._gen_view_cache[generator] = None
            return None
        gen_dir = posixpath.dirname(generator)
        visible: set[str] = set()
        for quote, target in incs:
            resolved = self.resolve_include(generator, target) or self.resolve_include("", target)
            if not resolved and gen_dir:
                resolved = self.resolve_include(posixpath.join(gen_dir, "dummy.cpp"), target)
            if not resolved:
                if not include_outside_checkout(quote, target):
                    self._gen_view_cache[generator] = None
                    return None
                continue
            for r in resolved:
                closure = self.include_closure(r)
                if closure is None:
                    self._gen_view_cache[generator] = None
                    return None
                visible |= closure
        res = frozenset(visible)
        self._gen_view_cache[generator] = res
        return res

    @cached_property
    def template_files(self) -> tuple[str, ...]:
        return tuple(
            p
            for p in sorted(self.tracked_files)
            if p.startswith("cpp/")
            and not p.startswith("cpp/tests/")
            and p.endswith((".in", ".tmpl", ".template"))
            and not p.endswith(".cmake.in")
        )

    @cached_property
    def _generator_words(self) -> tuple[dict[str, frozenset[str]], str | None]:
        by_script: dict[str, frozenset[str]] = {}
        for script in sorted(self.generated.scripts):
            src = self.read(script)
            if src is None:
                return {}, f"unreadable generator script {script}"
            words = python_string_words(src, drop_statements=self.enhanced)
            if words is None:
                return {}, f"unparsable generator script {script}"
            by_script[script] = words
        return by_script, None

    def generators_naming(
        self, name: str, origin: str = ""
    ) -> tuple[list[GeneratorSite], str | None]:
        """Return `(generator_sites, unmodelled_reason)` whose output may spell `name`."""
        by_script, err = self._generator_words
        if err is not None:
            return [], err
        sites: list[GeneratorSite] = []
        for script, words in by_script.items():
            if name in words:
                sites.append(
                    GeneratorSite(
                        generator=script,
                        words=words,
                        reason=f"the build runs {script}, whose output strings name {name}",
                    )
                )
        return sites, None

    @cached_property
    def jit_systems(self) -> tuple[JitSystem, ...]:
        return build_jit_systems(self.tracked_files, self.include_closure)

    def jit_system(self, path: str) -> JitSystem | None:
        for sys in self.jit_systems:
            if (
                path in sys.sources
                or path in sys.hosts
                or path in sys.generators
                or path.startswith(sys.root)
            ):
                return sys
        return None

    def jit_host(self, path: str) -> bool:
        return any(path in sys.hosts for sys in self.jit_systems)

    def _routed_targets(self, family: str) -> set[str]:
        src = self.read(f"{MV2_MODELS}{family}/routing.py")
        found: set[str] = set()
        if src:
            with contextlib.suppress(SyntaxError):
                rt = routed_targets(ast.parse(src))
                if rt:
                    found.update(rt)
        prefix = f"{MV2_MODELS}{family}/"
        for p in self.tracked_files:
            if p.startswith(prefix):
                parts = p[len(prefix) :].split("/")
                if len(parts) >= 3 and parts[1] == "csrc":
                    found.add(parts[0])
        return found

    @cached_property
    def python_compile_sites(self) -> tuple[PythonCompileSite, ...]:
        if self._custom_read is None and (self.repo_root / ".git").exists():
            py_roots = [
                d
                for d in ("tensorrt_llm", "tests", "examples", "scripts")
                if (self.repo_root / d).exists()
            ]
            try:
                py_files = (
                    [
                        p
                        for p in git_paths(
                            [
                                "grep",
                                "-Il",
                                "-E",
                                "cpp_extension|load_inline|RawKernel|RawModule|nvrtc",
                                "--",
                                *(f"{d}/*.py" if False else d for d in py_roots),
                            ],
                            self.repo_root,
                            allow_exit_1=True,
                        )
                        if p.endswith(".py")
                    ]
                    if py_roots
                    else []
                )
            except GitTimeout:
                raise
            except Exception:
                py_files = [
                    p
                    for p in self.tracked_files
                    if p.endswith(".py") and not p.startswith("3rdparty/")
                ]
        else:
            py_files = [
                p for p in self.tracked_files if p.endswith(".py") and not p.startswith("3rdparty/")
            ]
        return find_python_compile_sites(
            py_files,
            self.read,
            routed=self._routed_targets,
            resolve_include=self.resolve_include,
        )

    def python_compilers_of(self, path: str) -> list[PythonCompileSite]:
        includers = self.includers(path)
        p_owner = native_owner(path)
        out: list[PythonCompileSite] = []
        for site in self.python_compile_sites:
            if site.owner != p_owner and (site.owner is not None or p_owner is not None):
                continue
            if site.unresolved or not includers.isdisjoint(site.sources):
                out.append(site)
        return out

    def third_party_note(self, root: str, path: str) -> str | None:
        """Return `""` if `root` is a known third-party root namespace outside `cutlass_*`, else None."""
        if not root or root in ("tensorrt_llm", "trtllm") or "cutlass_" in path:
            return None
        return "" if root in EXTERNAL_NAMESPACES else None

    @cached_property
    def _unindexed_lfs_sources(self) -> frozenset[str]:
        if self._custom_read is None and (self.repo_root / ".git").exists():
            try:
                cands = git_paths(
                    [
                        "grep",
                        "-Il",
                        r"^version https://git-lfs\.github\.com/spec/v1",
                        "--",
                        "cpp/",
                    ],
                    self.repo_root,
                    allow_exit_1=True,
                )
                return frozenset(
                    p
                    for p in cands
                    if p.endswith(NATIVE_SOURCE_SUFFIXES)
                    and classify_native_path(p).kind not in ("test_only", "unsupported")
                )
            except GitTimeout:
                raise
            except Exception:
                pass
        out: set[str] = set()
        for p in self.tracked_files:
            if (
                p.startswith("cpp/")
                and p.endswith(NATIVE_SOURCE_SUFFIXES)
                and classify_native_path(p).kind not in ("test_only", "unsupported")
                and is_lfs_pointer_text(self.read(p) or "")
            ):
                out.add(p)
        return frozenset(out)

    @cached_property
    def _word_index(self) -> dict[str, set[str]]:
        idx: dict[str, set[str]] = {}
        for p in sorted(self.tracked_files):
            if (
                p.startswith("3rdparty/")
                or not p.endswith(NATIVE_SOURCE_SUFFIXES)
                or classify_native_path(p).kind in ("test_only", "unsupported")
                or p in self._unindexed_lfs_sources
            ):
                continue
            for w in self.words_of(p):
                idx.setdefault(w, set()).add(p)
        return idx

    def git_grep(
        self, words: Iterable[str], paths: Sequence[str] | None = None
    ) -> dict[str, set[str]]:
        """Return `word -> {matching_file_paths}` across C/C++ sources (or `paths`)."""
        word_list = sorted({w for w in words if w})
        if not word_list:
            return {}
        allowed = set(paths) if paths is not None else None
        unindexed_lfs = self._unindexed_lfs_sources
        if allowed is not None and len(allowed) <= 64:
            out: dict[str, set[str]] = {w: set() for w in word_list}
            for p in allowed:
                if (
                    p.startswith("3rdparty/")
                    or not p.endswith(NATIVE_SOURCE_SUFFIXES)
                    or classify_native_path(p).kind in ("test_only", "unsupported")
                ):
                    continue
                if p in unindexed_lfs:
                    for w in word_list:
                        out[w].add(p)
                    continue
                fwords = self.words_of(p)
                for w in word_list:
                    if w in fwords:
                        out[w].add(p)
            return out
        index = self._word_index
        return {
            w: (
                (index.get(w, set()) | unindexed_lfs) & allowed
                if allowed is not None
                else set(index.get(w, set()) | unindexed_lfs)
            )
            for w in word_list
        }
