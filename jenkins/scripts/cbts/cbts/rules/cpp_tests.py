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
_FALLBACK_CPP_POLICY_RE = re.compile(r'#\s*include\s*"tensorrt_llm/(?:modeling_v2|_experimental)/')
_POLICY_CACHE: dict[Path, tuple[bool, tuple[re.Pattern[str], ...]]] = {}


def _is_deleted_file_diff(diff_txt: str) -> bool:
    """Return True only when *diff_txt* proves the file was completely deleted."""
    if not diff_txt:
        return False
    has_del_marker = False
    for ln in diff_txt.splitlines():
        if ln == "+++ /dev/null" or ln.startswith("deleted file mode "):
            has_del_marker = True
        elif ln.startswith("+") and not ln.startswith("+++"):
            return False
    return has_del_marker


def _discover_cpp_tests_policy_patterns(
    repo_root: Path,
) -> tuple[bool, tuple[re.Pattern[str], ...]]:
    """Self-contained AST scan for CPU policy tests under `tests/unittest/` reading `cpp/tests/`."""
    root = repo_root.resolve()
    if root in _POLICY_CACHE:
        return _POLICY_CACHE[root]
    unit_dir = root / "tests" / "unittest"
    if not unit_dir.is_dir():
        res = (False, (_FALLBACK_CPP_POLICY_RE,))
        _POLICY_CACHE[root] = res
        return res
    pats: list[re.Pattern[str]] = []
    unconditional = False
    for p in sorted(unit_dir.rglob("test_*.py")):
        if p.is_relative_to(unit_dir / "scripts" / "cbts"):
            continue
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if '"cpp/tests"' not in txt and "'cpp/tests'" not in txt:
            continue
        try:
            tree = ast.parse(txt)
        except SyntaxError:
            unconditional = True
            continue
        def _eval_re_flags(fnode: ast.AST) -> Optional[int]:
            if isinstance(fnode, ast.Constant) and isinstance(fnode.value, int):
                return fnode.value
            if isinstance(fnode, ast.Attribute) and isinstance(fnode.value, ast.Name) and fnode.value.id == "re":
                fv = getattr(re, fnode.attr, None)
                return int(fv) if isinstance(fv, int) else None
            if isinstance(fnode, ast.BinOp) and isinstance(fnode.op, ast.BitOr):
                lv, rv = _eval_re_flags(fnode.left), _eval_re_flags(fnode.right)
                return (lv | rv) if (lv is not None and rv is not None) else None
            return None

        def _parse_re_compile_call(call: ast.Call) -> Optional[re.Pattern[str]]:
            if (
                any(kw.arg is None for kw in call.keywords)
                or any(isinstance(a, ast.Starred) for a in call.args)
                or len(call.args) > 2
            ):
                return None
            if (
                call.args
                and isinstance(call.args[0], ast.Constant)
                and isinstance(call.args[0].value, str)
            ):
                fl_node = (
                    call.args[1]
                    if len(call.args) >= 2
                    else next((kw.value for kw in call.keywords if kw.arg == "flags"), None)
                )
                flags_val = 0 if fl_node is None else _eval_re_flags(fl_node)
                if flags_val is not None:
                    try:
                        return re.compile(call.args[0].value, flags_val)
                    except re.error:
                        return None
            return None

        def _is_re_compile_call(node: ast.AST) -> bool:
            return (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "compile"
            )

        # Strict closed-world policy extractor:
        # Fail closed (`unconditional = True`) on ANY star-import, `from re import`, `match/case`,
        # dynamic/unparseable `re.compile(...)`, `"cpp/tests"` outside top-level function bodies,
        # nested scopes/`global`/`nonlocal`, or ANY `.search`/`.match`/`.fullmatch`/`.findall`/`.finditer`
        # call whose receiver is not a unique top-level static `re.compile(...)` constant.
        _RE_METHODS = frozenset(("search", "match", "fullmatch", "findall", "finditer"))
        bind_counts: dict[str, int] = {}
        top_static_res: dict[str, re.Pattern[str]] = {}
        file_unsafe = False
        top_fn_ids: set[int] = set()
        for st in tree.body:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                top_fn_ids.add(id(st))
            elif isinstance(st, ast.Assign) and _is_re_compile_call(st.value):
                assert isinstance(st.value, ast.Call)
                if (cp := _parse_re_compile_call(st.value)) is not None:
                    for tgt in st.targets:
                        if isinstance(tgt, ast.Name):
                            top_static_res[tgt.id] = cp
            elif (
                isinstance(st, ast.AnnAssign)
                and st.value is not None
                and _is_re_compile_call(st.value)
                and isinstance(st.target, ast.Name)
            ):
                assert isinstance(st.value, ast.Call)
                if (cp := _parse_re_compile_call(st.value)) is not None:
                    top_static_res[st.target.id] = cp
        for nd in ast.walk(tree):
            if isinstance(nd, ast.Match):
                file_unsafe = True
            elif isinstance(nd, ast.ImportFrom):
                if nd.module == "re" or any(al.name == "*" for al in nd.names):
                    file_unsafe = True
                for al in nd.names:
                    if al.name != "*":
                        bname = al.asname or al.name
                        bind_counts[bname] = bind_counts.get(bname, 0) + 1
            elif isinstance(nd, ast.Import):
                for al in nd.names:
                    bname = al.asname or al.name.split(".", 1)[0]
                    bind_counts[bname] = bind_counts.get(bname, 0) + 1
            elif _is_re_compile_call(nd):
                assert isinstance(nd, ast.Call)
                if _parse_re_compile_call(nd) is None:
                    file_unsafe = True
            elif isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                bind_counts[nd.name] = bind_counts.get(nd.name, 0) + 1
                if isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for a in (*nd.args.posonlyargs, *nd.args.args, *nd.args.kwonlyargs):
                        bind_counts[a.arg] = bind_counts.get(a.arg, 0) + 1
                    if nd.args.vararg:
                        bind_counts[nd.args.vararg.arg] = bind_counts.get(nd.args.vararg.arg, 0) + 1
                    if nd.args.kwarg:
                        bind_counts[nd.args.kwarg.arg] = bind_counts.get(nd.args.kwarg.arg, 0) + 1
            elif isinstance(nd, ast.Lambda):
                for a in (*nd.args.posonlyargs, *nd.args.args, *nd.args.kwonlyargs):
                    bind_counts[a.arg] = bind_counts.get(a.arg, 0) + 1
                if nd.args.vararg:
                    bind_counts[nd.args.vararg.arg] = bind_counts.get(nd.args.vararg.arg, 0) + 1
                if nd.args.kwarg:
                    bind_counts[nd.args.kwarg.arg] = bind_counts.get(nd.args.kwarg.arg, 0) + 1
            elif isinstance(nd, ast.ExceptHandler) and nd.name:
                bind_counts[nd.name] = bind_counts.get(nd.name, 0) + 1
            elif isinstance(nd, ast.Name) and isinstance(nd.ctx, ast.Store):
                bind_counts[nd.id] = bind_counts.get(nd.id, 0) + 1

        # Verify every non-docstring `"cpp/tests"` string literal is inside a top-level function body
        fn_cpp_hits = 0
        total_cpp_lits = sum(
            1
            for nd in ast.walk(tree)
            if isinstance(nd, ast.Constant) and isinstance(nd.value, str) and nd.value == "cpp/tests"
        )
        if total_cpp_lits == 0:
            continue
        if file_unsafe:
            unconditional = True
            continue
        unique_res = {k: v for k, v in top_static_res.items() if bind_counts.get(k, 0) == 1}
        for st in tree.body:
            if id(st) not in top_fn_ids:
                continue
            assert isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef))
            body = st.body
            start = (
                1
                if (
                    body
                    and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)
                )
                else 0
            )
            this_cpp = sum(
                1
                for sm in body[start:]
                for sub in ast.walk(sm)
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and sub.value == "cpp/tests"
            )
            if not this_cpp:
                continue
            fn_cpp_hits += this_cpp
            fn_unsafe = False
            fn_matched: list[re.Pattern[str]] = []
            for sm in body[start:]:
                for sub in ast.walk(sm):
                    if isinstance(
                        sub,
                        (
                            ast.FunctionDef,
                            ast.AsyncFunctionDef,
                            ast.ClassDef,
                            ast.Lambda,
                            ast.Global,
                            ast.Nonlocal,
                        ),
                    ):
                        fn_unsafe = True
                    elif isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                        if sub.func.attr in _RE_METHODS:
                            recv = sub.func.value
                            if isinstance(recv, ast.Name) and recv.id in unique_res:
                                fn_matched.append(unique_res[recv.id])
                            elif (
                                isinstance(recv, ast.Name)
                                and recv.id == "re"
                                and sub.args
                                and isinstance(sub.args[0], ast.Constant)
                                and isinstance(sub.args[0].value, str)
                                and not any(kw.arg is None for kw in sub.keywords)
                            ):
                                cp_d = _parse_re_compile_call(
                                    ast.Call(func=sub.func, args=[sub.args[0], *sub.args[2:3]], keywords=sub.keywords)
                                )
                                if cp_d is not None:
                                    fn_matched.append(cp_d)
                                else:
                                    fn_unsafe = True
                            else:
                                fn_unsafe = True
            if fn_unsafe or not fn_matched:
                unconditional = True
            else:
                pats.extend(fn_matched)
        if fn_cpp_hits < total_cpp_lits:
            unconditional = True
    res = (unconditional, tuple(pats) or (_FALLBACK_CPP_POLICY_RE,))
    _POLICY_CACHE[root] = res
    return res
_CMAKE_VAR_RE = re.compile(r"\$\{([A-Za-z0-9_]+)\}")
_CMAKE_TOK_RE = re.compile(
    r'(?s)#\[(=*)\[.*?\]\1\]|#[^\n]*|\[(=*)\[(.*?)\]\2\]|"(?:\\.|[^"\\])*"|[()]|[^\s()#"]+'
)
_LIB_EXE_KWS = frozenset(
    "STATIC SHARED MODULE OBJECT INTERFACE UNKNOWN IMPORTED EXCLUDE_FROM_ALL GLOBAL WIN32 MACOSX_BUNDLE".split()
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
                    lhelpers[raw_args[0].lower()] = (raw_args[1:], body)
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
                    _build_muts = (
                        "add_executable",
                        "add_library",
                        "add_subdirectory",
                        "target_sources",
                        "target_link_libraries",
                    )
                    def _cmds_mutate(bcmds: Any, seen_h: frozenset[str] = frozenset()) -> bool:
                        for bc, _ in bcmds:
                            if bc in _build_muts:
                                return True
                            if bc in lhelpers and bc not in seen_h:
                                if _cmds_mutate(lhelpers[bc][1], seen_h | {bc}):
                                    return True
                        return False

                    body_mutates = _cmds_mutate(lbody)
                    for rt in rest[1:]:
                        if rt in ("LISTS", "ITEMS"):
                            mode = rt
                        elif mode == "LISTS":
                            if rt not in lvars:
                                if body_mutates:
                                    bad = True
                            else:
                                vals.extend(lvars[rt])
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
                    lvars[ks[0]] = [
                        v
                        for v in _expand(raw_args[1:], lvars)
                        if v not in ("PARENT_SCOPE", "CACHE", "FORCE")
                    ]
                continue
            if not args:
                continue
            t0 = args[0]
            if cmd == "list" and len(args) >= 3 and t0 == "APPEND":
                lvars.setdefault(args[1], []).extend(args[2:])
            elif cmd == "add_subdirectory":
                sub = t0.replace("\\", "/").strip("/")
                rc = sub[10:] if sub.startswith("cpp/tests/") else posixpath.join(rel_dir, sub)
                if not (child := posixpath.normpath(rc)).startswith(".."):
                    dir_children.setdefault(rel_dir, set()).add(child)
                    _walk(child, lvars, lhelpers)
            elif hspec := lhelpers.get(cmd):
                if len(args) >= len(hspec[0]) and cmd not in active:
                    fvars = {k: list(v) for k, v in lvars.items()}
                    fvars.update((p, [a]) for p, a in zip(hspec[0], args))
                    fvars.update(
                        ARGV=list(args), ARGN=list(args[len(hspec[0]) :]), ARGC=[str(len(args))]
                    )
                    fvars.update((f"ARGV{ai}", [av]) for ai, av in enumerate(args))
                    _exec(hspec[1], rel_dir, u_dir, fvars, dict(lhelpers), (*active, cmd))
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
            elif cmd == "target_sources" and t0 in targets:
                _reg(t0, False, None, rel_dir, [a for a in args[1:] if a not in _VIS_KWS])
            elif cmd in ("target_link_libraries", "add_dependencies") and t0 in targets:
                targets[t0][2].update(_deps(args[1:]))
            elif cmd == "add_custom_target":
                _reg(t0, False, None, rel_dir, ())
                if "DEPENDS" in args:
                    dep_idx = args.index("DEPENDS") + 1
                    targets[t0][2].update(_deps(args[dep_idx:]))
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

    def apply(self, pr: PRInputs) -> Optional[RuleResult]:
        cands = [p for p in pr.changed_files if p.startswith(CPP_TESTS_PREFIX)]
        cands = [p for p in cands if not (is_out_of_scope(p) or is_docs_path(p))]
        if not cands:
            return None
        handled = set(cands)

        uncond_policy, policy_pats = _discover_cpp_tests_policy_patterns(self.repo_root)

        def _needs_python_consumer(path: str) -> bool:
            if path.startswith(CPP_RESOURCES_PREFIX) or not path.endswith(_TEST_FILE_EXTS):
                return True
            if uncond_policy:
                return True
            diff_txt = (pr.raw_diffs or pr.diffs).get(path) or ""
            if any(pat.search(diff_txt) for pat in policy_pats):
                return True
            try:
                src_txt = (self.repo_root / path).read_text(encoding="utf-8", errors="ignore")
            except FileNotFoundError:
                return not _is_deleted_file_diff(diff_txt)
            except OSError:
                return True
            return any(pat.search(src_txt) for pat in policy_pats)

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
        if (
            stages
            and all("_GPUs-" in s for s in stages)
            and any(not p.startswith("cpp/tests/unit_tests/multi_gpu/") for p in cands)
        ):
            msg = (
                f"cpp_tests: {n_h} non-multi_gpu path(s) resolve only to multi-GPU stage(s); "
                "fall back to full baseline without opening multi-GPU gate"
            )
            return RuleResult(handled_files=handled, affected_stages=set(), scope=None, reason=msg)
        msg = f"cpp_tests: {n_h} path(s) → {n_f} blocks, {len(stages)} stages"
        return RuleResult(handled, stages, "cpptestsonly", msg, block_filters=filters, **kw)
