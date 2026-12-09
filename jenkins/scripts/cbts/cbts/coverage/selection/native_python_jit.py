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
"""Python runtime C++/CUDA compilation site discovery (`cpp_extension`, NVRTC, CuPy)."""

from __future__ import annotations

import ast
import contextlib
import posixpath
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from cbts.coverage.selection.native_change_analysis import (
    INCLUDE_RE,
    MODULE_WIDE,
    PYTHON_JIT,
    BindingEntry,
    std_header,
)
from cbts.coverage.selection.native_modeling_v2 import MV2_MODELS, Mv2Owner, python_owner
from cbts.coverage.selection.python_receivers import HOLE, Module, dotted_parts
from cbts.rules.modeling_v2_source import routed_targets

_COMPILE_CALL_TAILS = frozenset({"load", "load_inline", "RawKernel", "RawModule", "nvrtcProgram"})


def _inline_external_include(quote: str, target: str) -> bool:
    if std_header(target):
        return True
    first = target.split("/")[0]
    return quote == "<" and first not in ("tensorrt_llm", "trtllm")


@dataclass(frozen=True)
class PythonCompileSite:
    path: str
    line: int
    sources: frozenset[str] = frozenset()
    unresolved: str = ""
    bounded: bool = True
    owner: Mv2Owner | None = None

    def entry(self) -> BindingEntry:
        owner = "" if self.bounded else MODULE_WIDE
        return BindingEntry(PYTHON_JIT, self.path, owner, str(self.line))


def find_python_compile_sites(
    python_paths: Iterable[str],
    read_source: Callable[[str], str | None],
    *,
    routed: Callable[[str], set[str]] | None = None,
    resolve_include: Callable[[str, str], list[str]] | None = None,
) -> tuple[PythonCompileSite, ...]:
    """Scan `python_paths` for runtime C++/CUDA compilation calls."""
    routed_cache: dict[str, set[str]] = {}

    def default_routed(family: str) -> set[str]:
        if family not in routed_cache:
            rsrc = read_source(f"{MV2_MODELS}{family}/routing.py")
            targets: set[str] = set()
            if rsrc:
                with contextlib.suppress(SyntaxError):
                    rt = routed_targets(ast.parse(rsrc))
                    if rt:
                        targets.update(rt)
            routed_cache[family] = targets
        return routed_cache[family]

    def default_resolve(including_path: str, target: str) -> list[str]:
        norm = posixpath.normpath(target)
        cands = []
        if including_path:
            cands.append(
                posixpath.normpath(posixpath.join(posixpath.dirname(including_path), norm))
            )
        cands.extend(
            (
                posixpath.normpath(posixpath.join("cpp/include", norm)),
                posixpath.normpath(posixpath.join("cpp", norm)),
                norm,
            )
        )
        return [c for c in dict.fromkeys(cands) if read_source(c) is not None]

    route_fn = routed or default_routed
    inc_fn = resolve_include or default_resolve
    sites: list[PythonCompileSite] = []
    for path in sorted(python_paths):
        src = read_source(path)
        if src is None or not any(
            kw in src
            for kw in (
                "cpp_extension",
                "load_inline",
                "RawKernel",
                "RawModule",
                "nvrtc",
            )
        ):
            continue
        mod = Module.parse(path, src)
        if mod is None:
            continue
        owner = python_owner(path, route_fn)
        for node in ast.walk(mod.tree):
            if not isinstance(node, ast.Call):
                continue
            raw_parts = dotted_parts(node.func)
            if not raw_parts:
                continue
            if raw_parts[0] in mod.import_bindings:
                resolved_parts = (*mod.import_bindings[raw_parts[0]].split("."), *raw_parts[1:])
            else:
                resolved_parts = raw_parts
            tail = resolved_parts[-1]
            if tail not in _COMPILE_CALL_TAILS:
                continue
            dotted = ".".join(resolved_parts)
            if tail in ("load", "load_inline") and "cpp_extension" not in dotted:
                continue
            src_files: set[str] = set()
            unresolved = ""
            arg_exprs: list[tuple[str, ast.AST]] = []
            if tail == "load" and len(node.args) >= 2:
                arg_exprs.append(("sources", node.args[1]))
            elif tail == "load_inline":
                if len(node.args) >= 2:
                    arg_exprs.append(("cpp_sources", node.args[1]))
                if len(node.args) >= 3:
                    arg_exprs.append(("cuda_sources", node.args[2]))
            for kw in node.keywords:
                if kw.arg in ("sources", "cuda_sources", "cpp_sources"):
                    arg_exprs.append((kw.arg, kw.value))
            if tail in ("load", "load_inline") and (
                not arg_exprs
                or any(isinstance(a, ast.Starred) for a in node.args)
                or any(kw.arg is None for kw in node.keywords)
            ):
                unresolved = f"missing or dynamic sources at {path}:{node.lineno}"
            for arg_name, val_node in arg_exprs:
                vals = _extract_strings(mod, val_node)
                if vals is None:
                    unresolved = f"dynamic {arg_name} at {path}:{node.lineno}"
                elif tail == "load_inline" or arg_name in ("cpp_sources", "cuda_sources"):
                    for inline_text in vals:
                        for line in inline_text.splitlines():
                            inc_m = INCLUDE_RE.match(line)
                            if inc_m:
                                quote, inc_target = inc_m.group(1), inc_m.group(2).strip()
                                mapped = inc_fn(path, inc_target) or inc_fn("", inc_target)
                                if mapped:
                                    src_files.update(mapped)
                                elif not _inline_external_include(quote, inc_target):
                                    unresolved = (
                                        f"unresolved inline include {inc_target!r} "
                                        f"at {path}:{node.lineno}"
                                    )
                else:
                    for v in vals:
                        src_files.update(inc_fn(path, v) or [posixpath.normpath(v)])
            sites.append(
                PythonCompileSite(
                    path=path,
                    line=getattr(node, "lineno", 1),
                    sources=frozenset(src_files),
                    unresolved=unresolved,
                    bounded=not unresolved,
                    owner=owner,
                )
            )
    return tuple(sites)


def _extract_strings(mod: Module, expr: ast.AST) -> list[str] | None:
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return [expr.value]
    if isinstance(expr, ast.Name):
        bound = mod.single_binding(expr, expr.id)
        if bound is not None and bound is not expr:
            return _extract_strings(mod, bound)
        return None
    if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
        out: list[str] = []
        for elt in expr.elts:
            sub = _extract_strings(mod, elt)
            if sub is None:
                return None
            out.extend(sub)
        return out
    if isinstance(expr, ast.Call):
        tail = (
            expr.func.attr
            if isinstance(expr.func, ast.Attribute)
            else (expr.func.id if isinstance(expr.func, ast.Name) else "")
        )
        if tail == "str" and len(expr.args) == 1:
            return _extract_strings(mod, expr.args[0])
        if tail == "with_name" and len(expr.args) == 1:
            arg_s = _extract_strings(mod, expr.args[0])
            if arg_s and len(arg_s) == 1:
                return [posixpath.normpath(posixpath.join(posixpath.dirname(mod.path), arg_s[0]))]
    if isinstance(expr, ast.Subscript) and isinstance(expr.value, ast.Name):
        scope = mod.lookup_scope(expr)
        vals = mod.bindings(scope).get(expr.value.id) or mod.bindings(mod.tree).get(expr.value.id)
        if not vals or any(v is None for v in vals):
            return None
        out = []
        for v in vals:
            if isinstance(v, ast.Dict):
                for dval in v.values:
                    if dval is None:
                        return None
                    sub = _extract_strings(mod, dval)
                    if sub is None:
                        return None
                    out.extend(sub)
            else:
                return None
        return out
    txt = mod.expression_text(expr)
    if txt is not None and HOLE not in txt:
        return [txt]
    return None
