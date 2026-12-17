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
import functools
import posixpath
import re
from collections.abc import Iterable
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
_CMAKE_VAR_RE = re.compile(r"\$\{([A-Za-z0-9_]+)\}")
_CMAKE_TOK_RE = re.compile(
    r'(?s)#\[(=*)\[.*?\]\1\]|#[^\n]*|\[(=*)\[(.*?)\]\2\]|"(?:\\.|[^"\\])*"|[()]|[^\s()#"]+'
)
_LIB_EXE_KWS = frozenset(
    "STATIC SHARED MODULE OBJECT INTERFACE UNKNOWN IMPORTED EXCLUDE_FROM_ALL GLOBAL WIN32 MACOSX_BUNDLE".split()
)
_CUSTOM_TARGET_KWS = frozenset(
    "ALL COMMAND WORKING_DIRECTORY COMMENT VERBATIM USES_TERMINAL COMMAND_EXPAND_LISTS "
    "JOB_POOL JOB_SERVER_AWARE BYPRODUCTS SOURCES DEPENDS".split()
)
_VIS_KWS = frozenset("PRIVATE PUBLIC INTERFACE LINK_PRIVATE LINK_PUBLIC".split())
_SKIP_DEPS = _VIS_KWS | frozenset(
    "LINK_LIBRARY WHOLE_ARCHIVE BUILD_INTERFACE INSTALL_INTERFACE".split()
)
_STD_ADDS = frozenset(
    "add_executable add_library add_subdirectory add_dependencies add_custom_target "
    "add_custom_command add_definitions add_compile_options add_compile_definitions "
    "add_link_options add_test".split()
)


def _reachable(roots: Iterable[str], edges: dict[str, set[str]]) -> set[str]:
    seen: set[str] = set()
    pending = list(roots)
    while pending:
        current = pending.pop()
        if current not in seen:
            seen.add(current)
            pending.extend(edges.get(current, ()))
    return seen


def _parse_cmake_tree(repo_root: Path) -> tuple[bool, dict, dict, dict]:
    tests_root = repo_root / "cpp" / "tests"
    if not (tests_root / "CMakeLists.txt").is_file():
        return False, {}, {}, {}

    targets: dict[str, list[Any]] = {}
    aliases: dict[str, str] = {}
    src_to_tgts: dict[str, set[str]] = {}
    dir_children: dict[str, set[str]] = {}
    visited: set[str] = set()
    complete = True

    def _tokenize(text: str) -> list[tuple[str, list[str]]]:
        toks = []
        for m in _CMAKE_TOK_RE.finditer(text):
            if not (raw := m.group(0)).startswith("#"):
                tok = m.group(3) if m.group(3) is not None else raw
                toks.append(re.sub(r"(?s)\\(.)", r"\1", raw[1:-1]) if raw.startswith('"') else tok)
        cmds, k, total = [], 0, len(toks)
        while k < total:
            if k + 1 < total and toks[k + 1] == "(":
                cmd, k, depth, args = toks[k].lower(), k + 2, 1, []
                while k < total and depth > 0:
                    t = toks[k]
                    depth += 1 if t == "(" else (-1 if t == ")" else 0)
                    if depth > 0:
                        args.append(t)
                    k += 1
                cmds.append((cmd, args))
            else:
                k += 1
        return cmds

    def _expand(raw_args: list[str], env_vars: dict[str, list[str]]) -> list[str]:
        out: list[str] = []
        for item in raw_args:
            if m := _CMAKE_VAR_RE.fullmatch(item):
                out.extend(env_vars.get(m.group(1), ()))
            else:
                exp = _CMAKE_VAR_RE.sub(lambda v: ";".join(env_vars.get(v.group(1), ())), item)
                if ";" in exp and not exp.startswith("$<"):
                    out.extend(p for p in exp.split(";") if p)
                elif exp:
                    out.append(exp)
        return out

    def _deps(items: Iterable[str]) -> set[str]:
        toks = (
            t.strip()
            for r in items
            if r not in _VIS_KWS
            for t in re.split(r"[$<>,;]|(?<!:):(?!:)", r)
        )
        return {t for t in toks if t and t not in _SKIP_DEPS}

    def _parse_cmake_args(raw_args: list[str], lvars: dict[str, list[str]]) -> bool:
        if raw_args and raw_args[0] == "PARSE_ARGV":
            if len(raw_args) < 6:
                return False
            sk, px = _expand([raw_args[1]], lvars), _expand([raw_args[2]], lvars)
            if not (sk and sk[0].isdigit() and px):
                return False
            pfx, items = px[0], lvars.get("ARGV", [])[int(sk[0]) :]
            opt_k, one_k, mul_k = (set(_expand([raw_args[j]], lvars)) for j in (3, 4, 5))
        else:
            if len(raw_args) < 4 or not (px := _expand([raw_args[0]], lvars)):
                return False
            pfx, items = px[0], _expand(raw_args[4:], lvars)
            opt_k, one_k, mul_k = (set(_expand([raw_args[j]], lvars)) for j in (1, 2, 3))
        all_k = opt_k | one_k | mul_k
        for k in opt_k:
            lvars[f"{pfx}_{k}"] = ["FALSE"]
        for k in one_k | mul_k:
            lvars[f"{pfx}_{k}"] = []
        unp, i, n = [], 0, len(items)
        while i < n:
            tok = items[i]
            if tok in opt_k:
                lvars[f"{pfx}_{tok}"] = ["TRUE"]
                i += 1
            elif tok in one_k:
                lvars[f"{pfx}_{tok}"] = [items[i + 1]] if i + 1 < n else []
                i += 2
            elif tok in mul_k:
                j = i + 1
                while j < n and items[j] not in all_k:
                    j += 1
                lvars[f"{pfx}_{tok}"], i = items[i + 1 : j], j
            else:
                unp.append(tok)
                i += 1
        lvars[f"{pfx}_UNPARSED_ARGUMENTS"] = unp
        return True

    def _reg(name: str, is_exe: bool, u_dir: Any, rel_dir: str, srcs: Iterable[str]) -> set[str]:
        t = targets.setdefault(name, [is_exe, u_dir, set(), False])
        t[0] = t[0] or is_exe
        if t[1] is None and u_dir is not None:
            t[1] = u_dir
        for s in srcs:
            norm = s.replace("\\", "/") if s and not s.startswith("-") else ""
            if norm:
                t[3] = True
            in_tree = "/tensorrt_llm/" not in norm or norm.startswith(("cpp/tests/", "unit_tests"))
            if norm and in_tree:
                rj = norm if norm.startswith("cpp/tests/") else f"cpp/tests/{rel_dir}/{norm}"
                if (joined := posixpath.normpath(rj)).startswith("cpp/tests/"):
                    src_to_tgts.setdefault(joined, set()).add(name)
        return t[2]

    def _exec(
        cmds: Any, rel_dir: str, u_dir: Any, lvars: dict, lhelpers: dict, active: tuple = ()
    ) -> None:
        nonlocal complete
        idx = 0
        while idx < len(cmds):
            cmd, raw_args = cmds[idx]
            idx += 1
            if cmd in ("function", "macro"):
                end_kw, depth, body = f"end{cmd}", 1, []
                while idx < len(cmds) and depth > 0:
                    bc, ba = cmds[idx]
                    idx += 1
                    depth += 1 if bc == cmd else (-1 if bc == end_kw else 0)
                    if depth == 1 and bc != cmd:
                        body.append((bc, ba))
                if raw_args:
                    lhelpers[raw_args[0].lower()] = (raw_args[1:], body, cmd == "macro")
                continue
            if cmd in ("foreach", "while"):
                end_loop, depth, lbody = f"end{cmd}", 1, []
                while idx < len(cmds) and depth > 0:
                    bc, ba = cmds[idx]
                    idx += 1
                    depth += 1 if bc == cmd else (-1 if bc == end_loop else 0)
                    if depth > 0:
                        lbody.append((bc, ba))
                fargs = _expand(raw_args, lvars) if cmd == "foreach" else []
                rest = fargs[1:] if fargs else []
                if not fargs or (
                    rest
                    and (
                        rest[0] == "RANGE"
                        or "ZIP_LISTS" in rest
                        or ("IN" in rest and rest[0] != "IN")
                    )
                ):
                    complete = False
                    continue
                if rest and rest[0] == "IN":
                    vals, mode, bad = [], "", len(rest) < 2
                    for rt in rest[1:]:
                        if rt in ("LISTS", "ITEMS"):
                            mode = rt
                        elif mode == "LISTS":
                            vals.extend(lvars.get(rt, ()))
                        elif mode == "ITEMS":
                            vals.append(rt)
                        else:
                            bad = True
                    if bad or not mode:
                        complete = False
                        continue
                else:
                    vals = rest
                for lv in vals:
                    lvars[fargs[0]] = [lv]
                    _exec(lbody, rel_dir, u_dir, lvars, lhelpers, active)
                continue
            if cmd == "cmake_parse_arguments":
                complete = _parse_cmake_args(raw_args, lvars) and complete
                continue
            args = _expand(raw_args, lvars)
            if cmd == "unset" and args:
                lvars.pop(args[0], None)
                continue
            if cmd == "set" and raw_args:
                if ks := _expand([raw_args[0]], lvars):
                    exp_v = _expand(raw_args[1:], lvars)
                    if "CACHE" in exp_v:
                        exp_v = exp_v[: exp_v.index("CACHE")]
                    lvars[ks[0]] = [v for v in exp_v if v not in ("PARENT_SCOPE", "FORCE")]
                continue
            if not args:
                continue
            t0 = args[0]
            if cmd == "list" and len(args) >= 3 and t0 == "APPEND":
                lvars.setdefault(args[1], []).extend(args[2:])
            elif cmd == "include":
                inc_p = t0.replace("\\", "/")
                if inc_p.endswith(".cmake") or "/" in inc_p:
                    inc_rel = posixpath.normpath(
                        inc_p[10:] if inc_p.startswith("cpp/tests/") else posixpath.join(rel_dir, inc_p)
                    )
                    inc_key = f"inc:{inc_rel}"
                    inc_file = tests_root / inc_rel
                    if (
                        not posixpath.isabs(inc_p)
                        and not inc_rel.startswith(("..", "/"))
                        and inc_key not in active
                        and inc_file.is_file()
                    ):
                        try:
                            _exec(
                                _tokenize(inc_file.read_text(encoding="utf-8")),
                                rel_dir,
                                u_dir,
                                lvars,
                                lhelpers,
                                (*active, inc_key),
                            )
                        except (OSError, UnicodeDecodeError):
                            complete = False
                    else:
                        complete = False
            elif cmd == "add_subdirectory":
                sub = t0.replace("\\", "/").strip("/")
                rc = sub[10:] if sub.startswith("cpp/tests/") else posixpath.join(rel_dir, sub)
                if not (child := posixpath.normpath(rc)).startswith(".."):
                    dir_children.setdefault(rel_dir, set()).add(child)
                    _walk(child, lvars, lhelpers)
            elif hspec := lhelpers.get(cmd):
                if len(args) >= len(hspec[0]) and cmd not in active:
                    is_macro = bool(hspec[2])
                    fvars = lvars if is_macro else {k: list(v) for k, v in lvars.items()}
                    saved_m = {k: fvars.get(k) for k in (*hspec[0], "ARGV", "ARGN", "ARGC", *(f"ARGV{i}" for i in range(len(args))))} if is_macro else None
                    fvars.update((p, [a]) for p, a in zip(hspec[0], args))
                    fvars.update(
                        ARGV=list(args), ARGN=list(args[len(hspec[0]) :]), ARGC=[str(len(args))]
                    )
                    fvars.update((f"ARGV{ai}", [av]) for ai, av in enumerate(args))
                    _exec(hspec[1], rel_dir, u_dir, fvars, lhelpers if is_macro else dict(lhelpers), (*active, cmd))
                    if saved_m is not None:
                        for sk, sv in saved_m.items():
                            if sv is None:
                                fvars.pop(sk, None)
                            else:
                                fvars[sk] = sv
                else:
                    complete = False
            elif cmd in ("add_executable", "add_library"):
                if "ALIAS" in args and len(args) >= 3:
                    aliases[t0] = args[-1]
                elif "IMPORTED" not in args:
                    _reg(
                        t0,
                        cmd == "add_executable",
                        u_dir,
                        rel_dir,
                        [a for a in args[1:] if a not in _LIB_EXE_KWS],
                    )
            elif cmd == "add_custom_target":
                dep_toks: list[str] = []
                src_toks: list[str] = []
                section = ""
                for tok in args[1:]:
                    if tok in _CUSTOM_TARGET_KWS:
                        section = tok
                    elif section == "DEPENDS":
                        dep_toks.append(tok)
                    elif section == "SOURCES":
                        src_toks.append(tok)
                t_deps = _reg(t0, False, u_dir, rel_dir, src_toks)
                t_deps.update(_deps(dep_toks))
            elif cmd == "target_sources" and (rt := aliases.get(t0, t0)) in targets:
                _reg(rt, False, None, rel_dir, [a for a in args[1:] if a not in _VIS_KWS])
            elif cmd in ("target_link_libraries", "add_dependencies") and (rt := aliases.get(t0, t0)) in targets:
                targets[rt][2].update(_deps(args[1:]))
            elif cmd.startswith("add_") and cmd not in _STD_ADDS:
                complete = False

    def _walk(rel_dir: str, p_vars: dict[str, list[str]], p_helpers: dict[str, Any]) -> None:
        nonlocal complete
        if rel_dir in visited:
            return
        visited.add(rel_dir)
        cm_file = tests_root / (f"{rel_dir}/CMakeLists.txt" if rel_dir else "CMakeLists.txt")
        try:
            cmds = _tokenize(cm_file.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError):
            complete = False
            return
        cur_src = f"cpp/tests/{rel_dir}".rstrip("/")
        lvars = {k: list(v) for k, v in p_vars.items()}
        lvars.update(CMAKE_CURRENT_SOURCE_DIR=[cur_src], PROJECT_SOURCE_DIR=["cpp"])
        u_dir = rel_dir[10:].lstrip("/") if f"{rel_dir}/".startswith("unit_tests/") else None
        _exec(cmds, rel_dir, u_dir, lvars, dict(p_helpers))

    _walk("", {}, {})
    if any(info[0] and not info[3] for info in targets.values()):
        complete = False
    rev: dict[str, set[str]] = {}
    for consumer, (_, _, deps, _) in targets.items():
        for dep in deps:
            rev.setdefault(aliases.get(dep, dep), set()).add(consumer)
    exec_unit = {n: info[1] for n, info in targets.items() if info[0]}
    src_to_execs = {
        src: _reachable((aliases.get(s, s) for s in seeds), rev) & exec_unit.keys()
        for src, seeds in src_to_tgts.items()
    }
    return complete, exec_unit, src_to_execs, dir_children


def _ast_eval(path: Optional[Path] = None, node: Optional[ast.AST] = None) -> Any:
    try:
        if path is not None:
            return ast.parse(path.read_text(encoding="utf-8")) if path.is_file() else None
        return ast.literal_eval(node)  # type: ignore[arg-type]
    except (OSError, UnicodeDecodeError, SyntaxError, ValueError, TypeError):
        return None


def _build_source_map(repo_root: Path, yaml_index: YAMLIndex) -> dict[str, set[str]]:
    """Join CMake executable consumers to the actual YAML entries that run them."""
    cm_ok, exec_unit, src_to_execs, dir_children = _parse_cmake_tree(repo_root)
    if not cm_ok or not exec_unit:
        return {}
    exec_names = set(exec_unit)
    defs_dir = repo_root / "tests" / "integration" / "defs" / "cpp"

    def _str_dict(tree: Optional[ast.Module], name: str) -> Optional[dict[str, str]]:
        for n in tree.body if tree else ():
            lhs = n.targets if isinstance(n, ast.Assign) else [getattr(n, "target", None)]
            if any(getattr(t, "id", "") == name for t in lhs):
                v = _ast_eval(node=getattr(n, "value", None))
                is_sdict = isinstance(v, dict) and all(
                    isinstance(s, str) for kv in v.items() for s in kv
                )
                return v if is_sdict else None
        return None

    mgpu_map = _str_dict(_ast_eval(defs_dir / "build_targets.py"), "_MULTI_GPU_TARGETS")

    cf_tree = _ast_eval(defs_dir / "conftest.py")
    cf_fns = {
        n.name: n for n in (cf_tree.body if cf_tree else ()) if isinstance(n, ast.FunctionDef)
    }

    def _find_tgts(fn_node: ast.FunctionDef, env: dict[str, str], seen: set[str]) -> set[str]:
        found: set[str] = set()
        for sub in ast.walk(fn_node):
            if isinstance(sub, ast.List):
                els = [
                    env.get(e.id) if isinstance(e, ast.Name) else _ast_eval(node=e)
                    for e in sub.elts
                ]
                if "--target" in els:
                    k = els.index("--target") + 1
                    while k < len(els) and isinstance(els[k], str) and not els[k].startswith("-"):
                        found.add(els[k])
                        k += 1
            elif isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name):
                if (cal := cf_fns.get(sub.func.id)) is not None and cal.name not in seen:
                    c_env = {
                        pn: v
                        for pn, av in zip((a.arg for a in cal.args.args), sub.args)
                        if isinstance(
                            v := (
                                env.get(av.id) if isinstance(av, ast.Name) else _ast_eval(node=av)
                            ),
                            str,
                        )
                    }
                    c_env.update(
                        (kw.arg, v)
                        for kw in sub.keywords
                        if kw.arg
                        and isinstance(
                            v := (
                                env.get(kw.value.id)
                                if isinstance(kw.value, ast.Name)
                                else _ast_eval(node=kw.value)
                            ),
                            str,
                        )
                    )
                    found |= _find_tgts(cal, c_env, seen | {cal.name})
        return found

    fixtures = {
        n: t for n, f in cf_fns.items() if not n.startswith("_") and (t := _find_tgts(f, {}, {n}))
    }

    wrappers: dict[str, set[tuple[str, str]]] = {}
    unresolved: set[str] = set()
    group_wrappers = False
    functions = (ast.FunctionDef, ast.AsyncFunctionDef)

    def _tests(scope: ast.Module | ast.ClassDef, prefix: str):
        for node in scope.body:
            if isinstance(node, functions) and node.name.startswith("test"):
                yield f"{prefix}::{node.name}", node
            elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
                child = f"{prefix}::{node.name}"
                if node.bases:
                    unresolved.add(child)
                yield from _tests(node, child)

    for path in sorted(defs_dir.rglob("*.py")):
        if not (path.name.startswith("test_") or path.stem.endswith("_test")):
            continue
        tree = _ast_eval(path)
        if tree is None:
            return {}
        w_rel = path.relative_to(defs_dir.parent).as_posix()
        overrides = _str_dict(tree, "_TEST_GROUP_DIRS") or {}
        helpers = {n.name: n for n in tree.body if isinstance(n, functions)}
        for pref, node in _tests(tree, w_rel):
            arg_names = {
                a.arg for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
            }
            if "test_group" in arg_names:
                groups: Optional[list[str]] = None
                for dec in node.decorator_list:
                    d_args = dec.args if isinstance(dec, ast.Call) else ()
                    if len(d_args) >= 2 and _ast_eval(node=d_args[0]) == "test_group":
                        vals = _ast_eval(node=d_args[1])
                        if isinstance(vals, (list, tuple)) and all(
                            isinstance(x, str) for x in vals
                        ):
                            groups = list(vals)
                if not groups:
                    return {}
                group_wrappers = True
                for group in groups:
                    root = posixpath.join("unit_tests", overrides.get(group, group)).rstrip("/")
                    dirs = _reachable([root], dir_children)
                    for name, directory in exec_unit.items():
                        if directory is not None and f"unit_tests/{directory}".rstrip("/") in dirs:
                            wrappers.setdefault(name, set()).add((pref, group))
                continue
            mapped = {t for a in arg_names for t in fixtures.get(a, ())}
            if mgpu_map and node.name in mgpu_map:
                mapped.add(mgpu_map[node.name])
            q, seen_f = [node], {node.name}
            while q:
                for sub in ast.walk(q.pop()):
                    callee = getattr(sub.func, "id", "") if isinstance(sub, ast.Call) else ""
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                        toks = re.split(r"[/\s:=]+", sub.value)
                        mapped.update(p for t in toks if (p := t.lstrip(".")) in exec_names)
                    elif callee in helpers and callee not in seen_f:
                        seen_f.add(callee)
                        q.append(helpers[callee])
            if mapped and mapped <= exec_names:
                for name in mapped:
                    wrappers.setdefault(name, set()).add((pref, ""))
            else:
                unresolved.add(pref)

    if not group_wrappers:
        return {}
    entries = {
        raw: _b._strip_pytest_options(normalize_test_id(raw)).rstrip("/")
        for block in yaml_index.blocks
        for raw in block.tests
        if _b._target_in_filter_subtree(_b._entry_target(raw), "cpp")
    }
    matches: dict[tuple[str, str], set[str]] = {}
    for prefix, group in set().union(*wrappers.values()):
        matches[prefix, group] = {
            raw
            for raw, entry in entries.items()
            if _b._target_in_filter_subtree(prefix, entry)
            or (not group and _b._target_in_filter_subtree(entry, prefix))
            or (group and (entry.startswith(f"{prefix}[{group}-") or entry == f"{prefix}[{group}]"))
        }

    # A coarse YAML entry can serve both a known executable and a dynamic consumer.
    unlisted = set(entries).difference(*matches.values())
    unlisted.update(
        raw
        for raw, entry in entries.items()
        if any(_b._target_in_filter_subtree(prefix, entry) for prefix in unresolved)
    )
    result: dict[str, set[str]] = {}
    for src, execs in src_to_execs.items():
        if not execs:
            continue
        selected = unlisted.copy()
        for name in execs:
            consumers = wrappers.get(name, set())
            if (not consumers and unlisted) or any(not matches[key] for key in consumers):
                break
            for key in consumers:
                selected.update(matches[key])
        else:
            result[src] = selected
    return result


def _extract_cpp_tests_refs(tree: ast.Module) -> set[str]:
    """Extract normalized `cpp/tests` path references from literals, `/` Path chains, and `join()`."""
    refs: set[str] = set()

    def _parts_from_expr(node: ast.AST) -> list[str]:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return [node.value]
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            return _parts_from_expr(node.left) + _parts_from_expr(node.right)
        if isinstance(node, ast.Call):
            fn = node.func
            fn_name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
            if fn_name in ("Path", "PurePosixPath", "join", "joinpath"):
                out: list[str] = []
                if isinstance(fn, ast.Attribute) and fn_name == "joinpath":
                    out.extend(_parts_from_expr(fn.value))
                for arg in node.args:
                    out.extend(_parts_from_expr(arg))
                return out
        return []

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            norm = node.value.replace("\\", "/").strip("/")
            if norm == "cpp/tests" or norm.startswith("cpp/tests/"):
                refs.add(posixpath.normpath(norm))
        elif isinstance(node, (ast.BinOp, ast.Call)):
            parts = [p.replace("\\", "/").strip("/") for p in _parts_from_expr(node) if p]
            for i, p in enumerate(parts):
                joined = posixpath.normpath("/".join(parts[i:]))
                if joined == "cpp/tests" or joined.startswith("cpp/tests/"):
                    refs.add(joined)
                    break
    return refs


def _scan_python_test_cpp_refs(repo_root: Path) -> tuple[list[tuple[str, frozenset[str]]], bool]:
    """Scan non-wrapper Python test files under `tests/` for AST references to `cpp/tests`."""
    results: list[tuple[str, frozenset[str]]] = []
    scan_error = False
    scan_roots = [
        (repo_root / "tests" / "unittest", "unittest"),
        (repo_root / "tests" / "integration" / "defs", ""),
    ]
    for root_dir, db_prefix in scan_roots:
        if not root_dir.is_dir():
            continue
        for py_path in sorted(root_dir.rglob("*.py")):
            rel_under = py_path.relative_to(root_dir).as_posix()
            if db_prefix == "" and (rel_under == "cpp" or rel_under.startswith("cpp/")):
                continue
            if db_prefix == "unittest" and rel_under.startswith("scripts/cbts/"):
                continue
            try:
                raw_txt = py_path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                scan_error = True
                continue
            if "cpp" not in raw_txt or "tests" not in raw_txt:
                continue
            tree = _ast_eval(py_path)
            if tree is None:
                scan_error = True
                continue
            refs = _extract_cpp_tests_refs(tree)
            if refs:
                db_rel = f"{db_prefix}/{rel_under}" if db_prefix else rel_under
                results.append((db_rel, frozenset(refs)))
    return results, scan_error


@functools.lru_cache(maxsize=4)
def _cached_default_repo_python_refs(
    repo_root_str: str,
) -> tuple[tuple[tuple[str, frozenset[str]], ...], bool]:
    items, err = _scan_python_test_cpp_refs(Path(repo_root_str))
    return tuple(items), err


def _discover_python_readers(
    repo_root: Path, yaml_index: YAMLIndex
) -> tuple[set[str], set[str], bool]:
    """Discover non-wrapper Python tests reading `cpp/tests/`.

    Returns `(policy_yaml_entries, restricted_cpp_prefixes, fallback_all)`:
    - Whole-tree `cpp/tests` readers (e.g. CPU source-policy tests) contribute their covering
      YAML entries so build-target narrowing never drops them;
    - Specific-file/subtree readers under `cpp/tests/...` (or any reader lacking a covering
      YAML entry) force `scope=None` fallback on matching paths so non-wrapper consumers run.
    """
    policy_entries: set[str] = set()
    restricted_prefixes: set[str] = set()
    resolved = repo_root.resolve()
    if resolved == _DEFAULT_REPO_ROOT.resolve():
        ref_rows, fallback_all = _cached_default_repo_python_refs(str(resolved))
    else:
        ref_rows, fallback_all = _scan_python_test_cpp_refs(repo_root)

    all_yaml_entries: list[tuple[str, str]] = [
        (raw, _b._strip_pytest_options(normalize_test_id(raw)).rstrip("/"))
        for block in yaml_index.blocks
        for raw in block.tests
    ]

    for db_rel, refs in ref_rows:
        covering = {
            raw
            for raw, entry in all_yaml_entries
            if _b._target_in_filter_subtree(db_rel, entry)
            or _b._target_in_filter_subtree(entry, db_rel)
        }
        for ref in refs:
            if ref == "cpp/tests":
                if covering:
                    policy_entries.update(covering)
                else:
                    fallback_all = True
            else:
                restricted_prefixes.add(ref)
    return policy_entries, restricted_prefixes, fallback_all


class CppTestsRule(Rule):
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
        self._source_map: dict[str, set[str]] | None = None
        self._python_readers: tuple[set[str], set[str], bool] | None = None

    def apply(self, pr: PRInputs) -> Optional[RuleResult]:
        cands = [p for p in pr.changed_files if p.startswith(CPP_TESTS_PREFIX)]
        cands = [p for p in cands if not (is_out_of_scope(p) or is_docs_path(p))]
        if not cands:
            return None
        handled = set(cands)

        if self._python_readers is None:
            self._python_readers = _discover_python_readers(self.repo_root, self.yaml_index)
        policy_entries, restricted_prefixes, reader_fallback_all = self._python_readers

        def _needs_python_consumer(path: str) -> bool:
            if reader_fallback_all:
                return True
            if path.startswith(CPP_RESOURCES_PREFIX) or not path.endswith(_TEST_FILE_EXTS):
                return True
            norm_p = posixpath.normpath(path.replace("\\", "/"))
            return any(
                norm_p == pref or norm_p.startswith(f"{pref}/") for pref in restricted_prefixes
            )

        bad = [p for p in cands if _needs_python_consumer(p)]
        if bad:
            msg = (
                f"cpp_tests: {len(bad)} shared/unmapped test resource(s) "
                f"require non-wrapper consumers ({bad[0]})"
            )
            return RuleResult(handled_files=handled, affected_stages=set(), scope=None, reason=msg)

        if self._source_map is None:
            self._source_map = _build_source_map(self.repo_root, self.yaml_index)
        selected: set[str] = set()
        all_wrappers = False
        for path in cands:
            norm_p = posixpath.normpath(path.replace("\\", "/"))
            if not norm_p.endswith(_TU_SUFFIXES) or norm_p not in self._source_map:
                all_wrappers = True
                break
            selected.update(self._source_map[norm_p])
        selected.update(policy_entries)

        filters: dict[tuple[str, int], dict[str, set[str]]] = {}
        has_non_pm = False
        for block in self.yaml_index.blocks:
            bkey = (block.yaml_stem, block.block_index)
            for raw in block.tests:
                if raw in selected or (all_wrappers and _b._entry_in_filter_subtree(raw, "cpp")):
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
