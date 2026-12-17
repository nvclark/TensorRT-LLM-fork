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
"""Pre-merge (`Build`-before) mechanical native file selector (`file-v2`)."""

from __future__ import annotations

import bisect
import re
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import NamedTuple, Optional

from cbts.coverage.selection.touch_db import TouchDB, canon, is_harmless_native_drift_path
from cbts.rules._helpers import _FULL_HUNK_HEADER_RE

NATIVE_MODES: tuple[str, ...] = ("off", "enabled")
DEFAULT_NATIVE_MODE = "off"
_TU_EXTS = (".c", ".cc", ".cpp", ".cxx", ".cu")
_NATIVE_EXTS = _TU_EXTS + (
    ".h",
    ".hh",
    ".hpp",
    ".hxx",
    ".cuh",
    ".inl",
    ".inc",
    ".tpp",
    ".ipp",
)
NATIVE_NEEDS_DIFF_FOR: tuple[str, ...] = tuple(f"**/*{ext}" for ext in _NATIVE_EXTS)


_MV2_CSRC_RE = re.compile(
    r"^tensorrt_llm/_torch/(?:_experimental/)?modeling_v2/models/([^/]+)/csrc/"
)
_RAW_STR_PREFIX_RE = re.compile(r"(?:u8|u|U|L)?R\"([^\s()\\]{0,16})\(")
_UNSAFE_PRAGMA_RE = re.compile(r"\b(?:pack|visibility|weak|init_seg|section)\b")
_COND_DIRECTIVES = frozenset(
    {"if", "ifdef", "ifndef", "elif", "elifdef", "elifndef", "else", "endif"}
)
_CLOSED_TYPE_KINDS = ("type", "typedef_type", "enum", "typedef_enum")
_REGISTRATION_OR_CTOR_RE = re.compile(
    r"\b(?:TORCH_LIBRARY(?:_FRAGMENT|_IMPL|_init_\w+)?|TRTLLM_MV2_LIBRARY(?:_FRAGMENT|_IMPL)?|"
    r"NB_MODULE|PYBIND11_MODULE|PYBIND11_EMBEDDED_MODULE|RegisterOperators|initBindings|"
    r"__attribute__|__declspec|_Pragma)\b"
    r"|(?:(?:\.\s*|->\s*)(?:def|impl|def_\w+)\s*\()"
    r"|\[\[\s*(?:[^\]]*,\s*)?(?:(?:__)?(?:gnu|clang)(?:__)?\s*::\s*)?"
    r"(?:__)?(?:constructor|destructor|weak|alias|ifunc|section|init_priority)(?:__)?\b"
)
_ASM_ELF_DIRECTIVE_RE = re.compile(
    r"\b(?:__)?asm(?:__)?\b[\s\S]{0,400}(?:"
    r"(?<![A-Za-z0-9_.])\.(?:section|pushsection|init_array|ctors|weak|globl|symver)\b"
    r"|(?<![A-Za-z0-9_.])\.global\s+[A-Za-z_])",
    re.S,
)
_STATE_OR_PICKLE_HOOK_RE = re.compile(
    r"\b(?:__getstate__|__setstate__|__reduce__|__reduce_ex__|def_pickle|tp_hash|tp_richcompare)\b"
    r"|\b(?:py|pybind11|nb|nanobind)\s*::\s*pickle\b"
)
_FUNC_QUAL_TAIL_RE = re.compile(
    r"^(?:const\b|volatile\b|noexcept\b|\([^)]*\)|override\b|final\b|mutable\b|"
    r"constexpr\b|consteval\b|__host__\b|__device__\b|__global__\b|__forceinline__\b|"
    r"&&?|->\s*[^;{]+|requires\b[^;{]+|\s)*$"
)
_NOEXCEPT_PAREN_RE = re.compile(r"\bnoexcept\s*\(")
_NAMESPACE_OR_EXTERN_RE = re.compile(
    r"(?:^|[;{}])\s*(?:(?:inline\s+)?namespace(?:\s+(?:inline\s+)?[A-Za-z_][A-Za-z0-9_]*"
    r'(?:\s*::\s*(?:inline\s+)?[A-Za-z_][A-Za-z0-9_]*)*)?|extern\s+"[ C+]*")\s*$'
)
_EXTERN_BLOCK_RE = re.compile(r'(?:^|[;{}])\s*extern\s+"[ C+]*"\s*$')
_ENUM_HEADER_RE = re.compile(
    r"(?:^|[;{}])\s*(?:typedef\s+)?enum(?:\s+(?:class|struct))?"
    r"(?:\s+[A-Za-z_][A-Za-z0-9_]*)?(?:\s*:[^;{}()]*)?$"
)
_TYPE_BODY_HEADER_RE = re.compile(r"^\s*(?:typedef\s+)?(?:class|struct|union)\b([^;{}()]*)$")
_TRTLLM_NS_MACRO_RE = re.compile(r"\bTRTLLM_(?:[A-Z0-9]+_)?NAMESPACE_(?:BEGIN|END)\b")
_SPEC_PAREN_KW_RE = re.compile(
    r"\b(?:__launch_bounds__|__cluster_dims__|__maxnreg__|alignas|decltype)\s*\("
)
_ALIGNAS_KW_RE = re.compile(r"\balignas\s*\(")
_DEFINE_HEAD_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)(\(?)(.*)$")
_IDENT_TOKEN_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
_OPERATOR_EQ_RE = re.compile(r"\boperator\s*(?:<<=|>>=|[+\-*/%^&|]=|=(?!=))")
_OPERATOR_CALL_RE = re.compile(r"\boperator\s*\(\s*\)")
_OPERATOR_ANGLE_RE = re.compile(r"\boperator\s*(?:<<=|>>=|<=>|<<|>>|<=|>=|<|>)")
_ARRAY_RET_DECL_RE = re.compile(
    r"\(\s*[*&]+\s*([A-Za-z_][A-Za-z0-9_:]*\s*\([^()]*\))\s*\)\s*(?:\[[^\]]*\]\s*)+"
)
_ACCESS_PREFIX_RE = re.compile(r"^\s*(?:(?:public|private|protected)\s*:\s*)+")
_CTOR_SPEC_RE = re.compile(
    r"\b(?:explicit|inline|constexpr|consteval|virtual|friend|__host__|__device__|__global__|"
    r"__forceinline__|__inline__|__noinline__|CUTLASS_HOST_DEVICE|CUTLASS_DEVICE|CUTLASS_HOST|"
    r"CUTE_HOST_DEVICE|HOST_DEVICE_FUNC|TLLM_HOST_DEVICE)\b"
)
_SPECIAL_MEMBER_EQ_RE = re.compile(r"=\s*(?:default|delete|0)\s*$")
_CONSTEXPR_HEAD_RE = re.compile(r"\b(?:constexpr|consteval)\b")
_SAFE_NS_STMT_RE = re.compile(
    r"^\s*(?:static_assert\b|using\b|typedef\b|friend\b|"
    r"(?:template\s*<[^;{}]*>\s*)?(?:class|struct|union|enum)\s+[A-Za-z_][A-Za-z0-9_:<>]*\s*$)"
)
_CPP_LEX_TOKEN_RE = re.compile(
    r"(?:u8|u|U|L)?R\"([^\s()\\]{0,16})\(.*?\)\1\"|(?:u8|u|U|L)?\"(?:\\.|[^\"\\\n])*\""
    r"|(?:u8|u|U|L)?'(?:\\.|[^'\\\n])*'|[0-9][0-9A-Za-z_'.]*|[A-Za-z_][A-Za-z0-9_]*"
    r"|::|<<=|>>=|<=>|->\*|->|==|!=|<=|>=|&&|\|\||<<|>>|\+\+|--|[^\s]"
)


def extract_raw_diff_changed_lines(
    post_source: str, diff: str
) -> tuple[str, set[int], set[int], bool] | None:
    """Verify unified diff coordinates against `post_source` and recover raw changed line sets."""
    hunks: list[tuple[int, int, int, int, list[str], list[str], set[int], set[int]]] = []
    cur: tuple[int, int, int, int, list[str], list[str], set[int], set[int]] | None = None
    null_old = null_new = False
    for line in (*diff.splitlines(), "@@END@@"):
        if cur is not None and line.startswith("\\ No newline at end of file"):
            continue
        if cur is not None and line != "@@END@@" and line and line[0] in (" ", "+", "-"):
            if line[0] in ("-", " "):
                if line[0] == "-":
                    cur[6].add(len(cur[4]))
                cur[4].append(line[1:])
            if line[0] in ("+", " "):
                if line[0] == "+":
                    cur[7].add(len(cur[5]))
                cur[5].append(line[1:])
            continue
        if cur is not None:
            if len(cur[4]) != cur[1] or len(cur[5]) != cur[3]:
                return None
            hunks.append(cur)
            cur = None
        if line == "@@END@@":
            break
        if line.startswith("@@"):
            if (m := _FULL_HUNK_HEADER_RE.match(line)) is None:
                return None
            os_, oc = int(m.group(1)), int(m.group(2) or 1)
            ns, nc = int(m.group(3)), int(m.group(4) or 1)
            if (oc > 0 and os_ < 1) or (nc > 0 and ns < 1):
                return None
            cur = (os_, oc, ns, nc, [], [], set(), set())
        elif line.startswith("--- /dev/null"):
            null_old = True
        elif line.startswith("+++ /dev/null"):
            null_new = True
        elif line.startswith(("+", "-")) and not line.startswith(("+++", "---")):
            return None

    if not hunks or null_new:
        return None
    post_lines = post_source.splitlines()
    pre_lines: list[str] = []
    pre_del: set[int] = set()
    post_add: set[int] = set()
    cursor = 0
    need_nonempty = False
    for os_, oc, ns, nc, h_pre, h_post, del_off, add_off in hunks:
        start = ns if nc == 0 else ns - 1
        if (
            start < cursor
            or start + nc > len(post_lines)
            or post_lines[start : start + nc] != h_post
        ):
            return None
        pre_lines.extend(post_lines[cursor:start])
        if oc == 0:
            if start == 0 and os_ in (0, 1):
                need_nonempty = need_nonempty or (os_ == 1)
            elif os_ != len(pre_lines):
                return None
        elif os_ != len(pre_lines) + 1:
            return None
        pre_del.update(len(pre_lines) + 1 + off for off in del_off)
        post_add.update(start + 1 + off for off in add_off)
        pre_lines.extend(h_pre)
        cursor = start + nc

    pre_lines.extend(post_lines[cursor:])
    if (need_nonempty and not pre_lines) or (null_old and pre_lines):
        return None
    nl = "\n" if pre_lines and post_source.endswith(("\n", "\r")) else ""
    pre_empty = null_old or (not pre_lines and bool(post_lines))
    return "\n".join(pre_lines) + nl, pre_del, post_add, pre_empty


def mv2_family_for_native_path(path: str) -> Optional[str]:
    m = _MV2_CSRC_RE.match(canon(path))
    return m.group(1) if m else None


def is_supported_native_source_path(path: str) -> bool:
    return canon(path).endswith(_NATIVE_EXTS)


def check_native_file_auditable(
    path: str, raw_diff: str, read_source: Callable[[str], str | None] | None = None
) -> Optional[str]:
    cf = canon(path)
    if not is_supported_native_source_path(cf):
        return f"native_untracked_or_build_file: {path}"
    if not (raw_diff or "").strip():
        return f"native_no_diff: {path}"
    is_mv2 = mv2_family_for_native_path(cf) is not None
    n_hunks = 0
    fh = (0, 0, 0, 0)
    for line in raw_diff.splitlines():
        if line.startswith(("+++ /dev/null", "deleted file mode")):
            return f"native_no_diff: {path}"
        if not is_mv2 and line.startswith(("--- /dev/null", "new file mode")):
            return f"native_untracked_or_build_file: {path}"
        if line.startswith("@@"):
            if (m := _FULL_HUNK_HEADER_RE.match(line)) is None:
                return f"native_no_diff: {path}"
            if n_hunks == 0:
                os_, oc = int(m.group(1)), int(m.group(2) or 1)
                fh = (os_, oc, int(m.group(3)), int(m.group(4) or 1))
            n_hunks += 1
    if n_hunks == 0 or (n_hunks == 1 and fh[2:] == (0, 0)):
        return f"native_no_diff: {path}"
    if not is_mv2 and n_hunks == 1 and fh[:2] == (0, 0):
        return f"native_untracked_or_build_file: {path}"
    if read_source is not None:
        src = read_source(path)
        parsed = extract_raw_diff_changed_lines(src, raw_diff) if src is not None else None
        if parsed is None:
            return f"native_no_diff: {path}"
        if not is_mv2 and parsed[3]:
            return f"native_untracked_or_build_file: {path}"
    return None


class _DirectiveInfo(NamedTuple):
    kw: str
    norm_body: str
    cond_sig: tuple[tuple[int, int], ...]
    cid: int
    start_raw: int
    end_raw: int
    start_line: int
    end_line: int


class _SourceAnalysis(NamedTuple):
    masked_code: str
    lit_preserved_code: str
    last_include_end_raw: int
    directives: tuple[_DirectiveInfo, ...]


def _is_digit_separator(text: str, q: int) -> bool:
    if q <= 0 or q + 1 >= len(text) or not (text[q - 1].isalnum() and text[q + 1].isalnum()):
        return False
    k = q - 1
    while k >= 0 and (text[k].isalnum() or text[k] in "_'."):
        k -= 1
    return text[k + 1].isdigit() or (text[k + 1] == "." and k + 2 <= q and text[k + 2].isdigit())


def _scan_cpp_literal(
    spliced: str, i: int, *, ident_floor: int = 0, allow_raw_nl: bool = True
) -> tuple[int, str] | None:
    ch, m = spliced[i], len(spliced)
    if ch in "RuUL" and (rm := _RAW_STR_PREFIX_RE.match(spliced, i)):
        if i <= ident_floor or not (spliced[i - 1].isalnum() or spliced[i - 1] == "_"):
            end_seq = f'){rm.group(1)}"'
            end_idx = spliced.find(end_seq, rm.end())
            end_sp = end_idx + len(end_seq)
            bad = end_idx < 0 or (not allow_raw_nl and "\n" in spliced[i:end_sp])
            return (-1, "err") if bad else (end_sp, "raw")
    if ch in ('"', "'"):
        if ch == "'" and _is_digit_separator(spliced, i):
            return i + 1, "sep"
        k = i + 1
        while k < m and spliced[k] != "\n":
            if spliced[k] == "\\":
                if k + 1 >= m or spliced[k + 1] == "\n":
                    return -1, "err"
                k += 2
            elif spliced[k] == ch:
                return k + 1, "quote"
            else:
                k += 1
        return -1, "err"
    return None


def _skip_comment(spliced: str, i: int) -> tuple[int, bool] | None:
    m = len(spliced)
    if i + 1 >= m or spliced[i] != "/" or spliced[i + 1] not in "/*":
        return None
    if spliced[i + 1] == "/":
        nl = spliced.find("\n", i + 2)
        return (m if nl < 0 else nl), False
    end_c = spliced.find("*/", i + 2)
    return (-1, False) if end_c < 0 else (end_c + 2, "\n" in spliced[i + 2 : end_c])


def _scan_directive_tokens(spliced: str, hash_sp: int) -> tuple[str, str, int] | None:
    m, j = len(spliced), hash_sp + 1
    tokens: list[str] = []
    kw: Optional[str] = None
    seen_after_kw = False
    while j < m and spliced[j] != "\n":
        c = spliced[j]
        if c in " \t\r\f\v":
            tokens.append(" ")
            j += 1
        elif (cmt := _skip_comment(spliced, j)) is not None:
            if cmt[0] < 0:
                return None
            if spliced[j + 1] == "/":
                j = cmt[0]
                break
            tokens.append(" ")
            j = cmt[0]
        elif kw is None:
            id_m = re.match(r"[A-Za-z_][A-Za-z0-9_]*", spliced[j:])
            kw = id_m.group(0) if id_m else "<non_ident>"
            j += len(kw) if id_m else 0
        else:
            seen_after_kw = True
            if kw in ("include", "include_next") and c == "<" and not "".join(tokens).strip():
                end_ang, nl_pos = spliced.find(">", j + 1), spliced.find("\n", j + 1)
                if end_ang < 0 or (0 <= nl_pos < end_ang):
                    return None
                tokens.append(spliced[j : end_ang + 1])
                j = end_ang + 1
            elif (
                lit := _scan_cpp_literal(spliced, j, ident_floor=hash_sp + 1, allow_raw_nl=False)
            ) is not None:
                if lit[1] == "err":
                    return None
                tokens.append(spliced[j : lit[0]])
                j = lit[0]
            else:
                tokens.append(c)
                j += 1
    if kw is None:
        kw = "" if not seen_after_kw else "<non_ident>"
    norm_parts: list[str] = []
    for tk in tokens:
        if len(tk) >= 2 and tk[-1] in ('"', "'"):
            norm_parts.append(tk)
        else:
            norm_parts.append(re.sub(r"\s+", " ", tk))
    return kw, "".join(norm_parts).strip(), j


def _analyze_cpp_source(source: str) -> Optional[_SourceAnalysis]:
    if source.endswith("\\") or re.search(r"\\[ \t]+(?=\r?\n|$)", source):
        return None
    n_raw = len(source)
    masked_raw, lit_raw = list(source), list(source)
    sp_parts: list[str] = []
    sp_raw: list[int] = []
    last = 0
    for sm in re.finditer(r"\\\r?\n", source):
        s, e = sm.span()
        sp_parts.append(source[last:s])
        sp_raw.extend(range(last, s))
        masked_raw[s] = lit_raw[s] = " "
        last = e
    sp_parts.append(source[last:])
    sp_raw.extend(range(last, n_raw))
    spliced = "".join(sp_parts)
    m = len(spliced)

    def _blank(lo: int, hi: int, *, blank_lit: bool) -> None:
        if lo < hi and lo < m:
            for p in range(sp_raw[lo], sp_raw[min(hi, m) - 1] + 1):
                if masked_raw[p] != "\n":
                    masked_raw[p] = " "
                    if blank_lit:
                        lit_raw[p] = " "

    directives: list[_DirectiveInfo] = []
    last_inc_end = 0
    cond_stack: list[tuple[int, int]] = []
    next_cid = 1
    bstack: list[tuple[str, tuple[tuple[int, int], ...]]] = []
    matching = {"}": "{", ")": "(", "]": "["}
    at_bol = True
    ml_cmt = False
    bol_sp = i = 0

    while i < m:
        ch = spliced[i]
        if ch == "\n":
            at_bol, ml_cmt, bol_sp, i = True, False, i + 1, i + 1
        elif ch in " \t\r\f\v":
            i += 1
        elif (cmt := _skip_comment(spliced, i)) is not None:
            if cmt[0] < 0:
                return None
            ml_cmt = ml_cmt or (cmt[1] and at_bol)
            _blank(i, cmt[0], blank_lit=True)
            i = cmt[0]
        elif at_bol and (
            (ch == "%" and i + 1 < m and spliced[i + 1] == ":")
            or (ch == "?" and i + 2 < m and spliced[i : i + 3] == "??=")
        ):
            # Fail closed on C++ preprocessor digraph (`%:`) or trigraph (`??=`) directives
            return None
        elif at_bol and ch == "#":
            if ml_cmt or (pd := _scan_directive_tokens(spliced, i)) is None:
                return None
            kw, body, j = pd
            if kw in ("if", "ifdef", "ifndef"):
                csig = tuple(cond_stack)
                my_cid = next_cid
                cond_stack.append((my_cid, 0))
                next_cid += 1
            elif kw in ("elif", "elifdef", "elifndef"):
                if not cond_stack or cond_stack[-1][1] < 0:
                    return None
                my_cid = cond_stack[-1][0]
                cond_stack[-1] = (my_cid, cond_stack[-1][1] + 1)
                csig = tuple(cond_stack[:-1])
            elif kw == "else":
                if not cond_stack or cond_stack[-1][1] < 0 or body:
                    return None
                my_cid = cond_stack[-1][0]
                cond_stack[-1] = (my_cid, -1)
                csig = tuple(cond_stack[:-1])
            elif kw == "endif":
                if not cond_stack or body:
                    return None
                my_cid = cond_stack.pop()[0]
                csig = tuple(cond_stack)
            else:
                my_cid = 0
                csig = tuple(cond_stack)
            end_raw = (sp_raw[j] + 1) if (j < m and spliced[j] == "\n") else n_raw
            _blank(i, j, blank_lit=True)
            s_ln = source.count("\n", 0, sp_raw[i]) + 1
            e_ln = source.count("\n", 0, sp_raw[max(i, j - 1)]) + 1
            directives.append(
                _DirectiveInfo(kw, body, csig, my_cid, sp_raw[bol_sp], end_raw, s_ln, e_ln)
            )
            if kw in ("include", "include_next"):
                if not body:
                    return None
                last_inc_end = end_raw
            nxt = (j + 1) if (j < m and spliced[j] == "\n") else j
            at_bol, ml_cmt, bol_sp, i = True, False, nxt, nxt
        else:
            at_bol = False
            if (lit := _scan_cpp_literal(spliced, i)) is not None:
                end_l, kind = lit
                if kind == "err":
                    return None
                if kind == "raw":
                    _blank(i, end_l, blank_lit=False)
                    masked_raw[sp_raw[i]] = masked_raw[sp_raw[end_l - 1]] = '"'
                elif kind == "quote" and end_l - i > 2:
                    _blank(i + 1, end_l - 1, blank_lit=False)
                i = end_l
            else:
                if ch in "{([":
                    bstack.append((ch, tuple(cond_stack)))
                elif ch in "})]":
                    if not bstack or bstack[-1] != (matching[ch], tuple(cond_stack)):
                        return None
                    bstack.pop()
                i += 1

    if bstack or cond_stack:
        return None
    return _SourceAnalysis(
        "".join(masked_raw),
        "".join(lit_raw),
        last_inc_end,
        tuple(directives),
    )


def _stmt_shape_key(s: _ScannedStmt) -> tuple:
    if s.unsafe_reason is None and _is_ce(s.stmt):
        lhs_parts = tuple(
            re.sub(
                r"\s+",
                " ",
                p[:eq_i] if (eq_i := _find_top_level_assign(p)) >= 0 else p.split("{", 1)[0],
            ).strip()
            for p in _split_top_level_commas(s.stmt)
        )
        return (s.scope_kind, s.enclosing_type, s.scope_path, "ce", lhs_parts)
    return s[2:7]


def _check_preprocessor_gates(
    pre_raw: str,
    pre_ana: _SourceAnalysis,
    post_raw: str,
    post_ana: _SourceAnalysis,
    pre_del: set[int],
    post_add: set[int],
    is_tu_file: bool,
    outside_idents: frozenset[str],
    *,
    pre_scan: _StructureResult,
    post_scan: _StructureResult,
    weak_hooks: frozenset[str],
) -> Optional[str]:
    inc_kw = ("include", "include_next")
    pre_c = [d for d in pre_ana.directives if d.kw in _COND_DIRECTIVES]
    post_c = [d for d in post_ana.directives if d.kw in _COND_DIRECTIVES]

    def _remap_cond_seq(
        dirs: list[_DirectiveInfo],
    ) -> list[tuple[str, str, tuple[tuple[int, int], ...], int]]:
        cmap: dict[int, int] = {}

        def _mc(c: int) -> int:
            if c <= 0:
                return 0
            if c not in cmap:
                cmap[c] = len(cmap) + 1
            return cmap[c]

        return [
            (d.kw, d.norm_body, tuple((_mc(c), br) for c, br in d.cond_sig), _mc(d.cid))
            for d in dirs
        ]

    if _remap_cond_seq([d for d in pre_ana.directives if d.kw in inc_kw]) != _remap_cond_seq(
        [d for d in post_ana.directives if d.kw in inc_kw]
    ):
        return "native_include_topology_changed"
    if (pre_ana.last_include_end_raw or post_ana.last_include_end_raw) and (
        pre_raw[: pre_ana.last_include_end_raw] != post_raw[: post_ana.last_include_end_raw]
    ):
        return "native_include_topology_changed"

    if (
        _remap_cond_seq(pre_c) != _remap_cond_seq(post_c)
        or any(any(d.start_line <= ln <= d.end_line for ln in pre_del) for d in pre_c)
        or any(any(d.start_line <= ln <= d.end_line for ln in post_add) for d in post_c)
    ):
        return "native_preprocessor_changed"
    if (pre_c or post_c) and pre_scan is not None and post_scan is not None:
        pre_b = [d.start_line for d in pre_c]
        post_b = [d.start_line for d in post_c]
        common_fhdrs = {fhdr for _, _, _, fhdr in pre_scan.func_spans} & {
            fhdr for _, _, _, fhdr in post_scan.func_spans
        }
        common_skeys = {_stmt_shape_key(s) for s in pre_scan.stmts} & {
            _stmt_shape_key(s) for s in post_scan.stmts
        }
        pre_reg = Counter(
            (bisect.bisect_right(pre_b, flo), fhdr)
            for flo, _, _, fhdr in pre_scan.func_spans
            if fhdr in common_fhdrs
        )
        post_reg = Counter(
            (bisect.bisect_right(post_b, flo), fhdr)
            for flo, _, _, fhdr in post_scan.func_spans
            if fhdr in common_fhdrs
        )
        pre_sreg = Counter(
            (bisect.bisect_right(pre_b, s.start_line), sk)
            for s in pre_scan.stmts
            if (sk := _stmt_shape_key(s)) in common_skeys
        )
        post_sreg = Counter(
            (bisect.bisect_right(post_b, s.start_line), sk)
            for s in post_scan.stmts
            if (sk := _stmt_shape_key(s)) in common_skeys
        )
        if pre_reg != post_reg or pre_sreg != post_sreg:
            return "native_preprocessor_changed"
        for sc, lns, bs in ((pre_scan, pre_del, pre_b), (post_scan, post_add, post_b)):
            for flo, _fbo, fhi, _ in sc.func_spans:
                inner_b = [b for b in bs if flo <= b <= fhi]
                if inner_b:
                    fn_lns = [ln for ln in lns if flo <= ln <= fhi]
                    if fn_lns and len({bisect.bisect_right(inner_b, ln) for ln in fn_lns}) > 1:
                        return "native_preprocessor_changed"
        if pre_del and post_add:
            for flo1, _b1, fhi1, h1 in pre_scan.func_spans:
                ib1 = [b for b in pre_b if flo1 <= b <= fhi1]
                if not ib1:
                    continue
                d_regs = {bisect.bisect_right(ib1, ln) for ln in pre_del if flo1 <= ln <= fhi1}
                if not d_regs:
                    continue
                for flo2, _b2, fhi2, h2 in post_scan.func_spans:
                    if h2 == h1:
                        ib2 = [b for b in post_b if flo2 <= b <= fhi2]
                        a_regs = {bisect.bisect_right(ib2, ln) for ln in post_add if flo2 <= ln <= fhi2}
                        if a_regs and a_regs != d_regs:
                            return "native_preprocessor_changed"

    def _abi_fp(
        ana: _SourceAnalysis,
    ) -> tuple[list[str], dict[str, list[str]], list[str], bool]:
        abi, defs, undefs, has_cond = [], {}, [], False
        cmap: dict[int, int] = {}

        def _csig(d: _DirectiveInfo) -> str:
            pts = []
            for c, br in d.cond_sig:
                if c not in cmap:
                    cmap[c] = len(cmap) + 1
                pts.append(f"{cmap[c]}:{br}")
            return ",".join(pts)

        for d in ana.directives:
            if d.end_raw <= ana.last_include_end_raw:
                continue
            if d.kw in _COND_DIRECTIVES:
                has_cond = True
            elif d.kw in ("line", "error", "warning", "<non_ident>"):
                abi.append(f"{d.kw}:{d.norm_body}")
            elif d.kw == "pragma":
                if _UNSAFE_PRAGMA_RE.search(d.norm_body):
                    abi.append(f"pragma:{d.norm_body}")
            elif d.kw == "undef":
                undefs.append(f"{_csig(d)}|{d.norm_body}")
            elif d.kw == "define":
                if dm := _DEFINE_HEAD_RE.match(d.norm_body):
                    defs.setdefault(dm.group(1), []).append(
                        f"{_csig(d)}|{dm.group(2)}{dm.group(3).strip()}"
                    )
                else:
                    abi.append(f"define:{d.norm_body}")
            elif d.kw:
                abi.append(f"other:{d.kw}:{d.norm_body}")
        return abi, defs, undefs, has_cond

    pre_abi, pre_defs, pre_undefs, pre_hc = _abi_fp(pre_ana)
    post_abi, post_defs, post_undefs, post_hc = _abi_fp(post_ana)
    if pre_abi != post_abi:
        return "native_preprocessor_changed"
    if not is_tu_file:
        return (
            "native_preprocessor_changed"
            if (pre_defs != post_defs or pre_undefs != post_undefs)
            else None
        )
    if pre_hc or post_hc:
        bad = pre_defs != post_defs or pre_undefs != post_undefs
        return "native_preprocessor_changed" if bad else None
    changed = {k for k in (set(pre_defs) | set(post_defs)) if pre_defs.get(k) != post_defs.get(k)}
    for u in (set(pre_undefs) ^ set(post_undefs)) if pre_undefs != post_undefs else ():
        changed.update(_IDENT_TOKEN_RE.findall(u.split("|", 1)[-1]))
    if changed:
        all_defs = {**pre_defs, **post_defs}
        grow = True
        while grow:
            grow = False
            for mname, mvals in all_defs.items():
                if mname not in changed and any(
                    (set(_IDENT_TOKEN_RE.findall(mv.split("|", 1)[-1])) & changed) for mv in mvals
                ):
                    changed.add(mname)
                    grow = True
    return "native_preprocessor_changed" if (changed & outside_idents) else None


def _find_balanced(
    text: str, pos: int, open_c: str, close_c: str, *, guard_parens: bool = False
) -> int:
    depth = in_paren = 0
    for k in range(pos, len(text)):
        c = text[k]
        if guard_parens and c in "()":
            in_paren = max(0, in_paren + (1 if c == "(" else -1))
        elif not in_paren and c == open_c:
            depth += 1
        elif not in_paren and c == close_c:
            depth -= 1
            if depth == 0:
                return k + 1
    return -1


def _iter_depth0(text: str) -> Iterator[tuple[int, str]]:
    p = b = k = a = 0
    for i, ch in enumerate(text):
        if b == 0 and p == 0 and k == 0 and a == 0 and ch not in "({[<":
            yield i, ch
        if ch in "{}":
            b = max(0, b + (1 if ch == "{" else -1))
        elif b == 0:
            if ch in "()":
                p = max(0, p + (1 if ch == "(" else -1))
            elif ch in "[]":
                k = max(0, k + (1 if ch == "[" else -1))
            elif p == 0 and k == 0 and ch in "<>":
                a = max(0, a + (1 if ch == "<" else -1))


def _strip_paren_keywords(text: str, pattern: re.Pattern[str]) -> str:
    cur = text
    while m := pattern.search(cur):
        end_p = _find_balanced(cur, m.end() - 1, "(", ")")
        if end_p < 0:
            break
        repl = "decltype_t" if cur[m.start() :].startswith("decltype") else " "
        cur = cur[: m.start()] + repl + cur[end_p:]
    return cur


def _strip_leading_templates(text: str) -> str:
    cur = text.lstrip()
    while m := re.match(r"^template\s*<", cur):
        end_idx = _find_balanced(cur, m.end() - 1, "<", ">", guard_parens=True)
        if end_idx < 0:
            break
        cur = cur[end_idx:].lstrip()
    return cur


def _find_top_level_assign(text: str) -> int:
    norm = _OPERATOR_EQ_RE.sub(lambda m: "x" * len(m.group(0)), text)
    for i, ch in _iter_depth0(norm):
        if ch == "=" and not (
            (i > 0 and norm[i - 1] in "=!<>"[:4]) or (i + 1 < len(norm) and norm[i + 1] == "=")
        ):
            return i
    return -1


def _is_ce(stmt: str) -> bool:
    return bool(_CONSTEXPR_HEAD_RE.search(re.split(r"[=({]", stmt, maxsplit=1)[0]))


def _mask_braced_inits(text: str) -> str:
    out = list(text)
    paren = brace = 0
    seen_rparen = after_colon = False
    for i, ch in enumerate(text):
        if brace > 0:
            if ch in "{}":
                brace += 1 if ch == "{" else -1
                out[i] = "(" if ch == "{" else ")"
        elif ch == "(":
            paren += 1
        elif ch == ")" and paren > 0:
            paren -= 1
            seen_rparen = seen_rparen or (paren == 0)
        elif ch == ":" and paren == 0 and seen_rparen:
            if (i == 0 or text[i - 1] != ":") and (i + 1 >= len(text) or text[i + 1] != ":"):
                after_colon = True
        elif ch == "{" and (paren > 0 or after_colon):
            brace, out[i] = 1, "("
    return "".join(out)


def _match_type_header(header: str) -> Optional[tuple[str, bool]]:
    s = _strip_paren_keywords(
        _strip_leading_templates(_ACCESS_PREFIX_RE.sub("", header.strip())),
        _ALIGNAS_KW_RE,
    )
    if (m := _TYPE_BODY_HEADER_RE.match(s)) is None:
        return None
    head = re.sub(r"\bfinal\b", " ", re.split(r"(?<!:):(?!:)", m.group(1), maxsplit=1)[0])
    while (nxt := re.sub(r"<[^<>]*>", "", head)) != head:
        head = nxt
    if "<" in head or ">" in head:
        return None
    ids = _IDENT_TOKEN_RE.findall(head)
    return (ids[0] if ids else "", bool(re.match(r"^typedef\b", s))) if len(ids) <= 1 else None


def _split_top_level_paren(text: str) -> Optional[tuple[str, str, str]]:
    angle = 0
    for i, ch in enumerate(text):
        if ch in "<>":
            angle = max(0, angle + (1 if ch == "<" else -1))
        elif ch == "(" and angle == 0:
            end_p = _find_balanced(text, i, "(", ")")
            if end_p < 0:
                return None
            return (
                text[:i].strip(),
                text[i + 1 : end_p - 1].strip(),
                text[end_p:].strip(),
            )
    return None


def _split_top_level_commas(text: str) -> list[str]:
    cuts = [-1, *(i for i, ch in _iter_depth0(text) if ch == ","), len(text)]
    return [text[cuts[k] + 1 : cuts[k + 1]].strip() for k in range(len(cuts) - 1)]


def _is_strict_function_signature(
    raw_decl: str, scope_kind: str, enclosing_type: str, is_definition: bool
) -> tuple[bool, bool]:
    if _REGISTRATION_OR_CTOR_RE.search(raw_decl):
        return False, False
    decl = _ACCESS_PREFIX_RE.sub("", _mask_braced_inits(raw_decl).strip())
    if re.search(r'\bextern\s*"', decl):
        if not is_definition:
            return False, False
        decl = re.sub(r'^\s*extern\s*"[^"]*"\s*', "", decl).strip()
    if not is_definition and scope_kind == "type":
        decl = _SPECIAL_MEMBER_EQ_RE.sub("", decl).rstrip()
    is_inst = bool(re.match(r"^(?:extern\s+)?template\s+(?!<)", decl))
    decl = (
        re.sub(r"^(?:extern\s+)?template\s+", "", decl, count=1).strip()
        if is_inst
        else _strip_leading_templates(decl)
    )
    if "{" in decl or "}" in decl or _find_top_level_assign(decl) >= 0:
        return False, False
    decl = _strip_paren_keywords(decl, _SPEC_PAREN_KW_RE)
    decl = re.sub(
        r"\[\[\s*(?:nodiscard|maybe_unused|deprecated(?:\s*\([^)]*\))?|noreturn)\s*\]\]",
        " ",
        decl,
    )
    decl = _ARRAY_RET_DECL_RE.sub(
        r"\1", _OPERATOR_ANGLE_RE.sub("op_c", _OPERATOR_CALL_RE.sub("op_f", decl))
    )
    if (parts := _split_top_level_paren(decl)) is None:
        return False, False
    pre_p, inner_p, post_p = parts
    pre_flat = _strip_balanced_angles(pre_p)
    if not pre_p or "(" in pre_flat or ")" in pre_flat or post_p.startswith("("):
        return False, False

    bare = _CTOR_SPEC_RE.sub(" ", pre_p).strip()
    is_cdtor = bool(
        scope_kind == "type" and enclosing_type and bare in (enclosing_type, f"~{enclosing_type}")
    )
    if not is_cdtor and "::" in bare:
        segs = [s.strip() for s in bare.split("::") if s.strip()]
        cls_b = segs[-2].split("<", 1)[0].strip() if len(segs) >= 2 else ""
        is_cdtor = bool(cls_b and segs[-1] in (cls_b, f"~{cls_b}"))

    if is_definition and is_cdtor and ":" in post_p:
        qp, ip = post_p.split(":", 1)
        qp_s = _strip_paren_keywords(qp.strip(), _NOEXCEPT_PAREN_RE).strip()
        if (qp_s and not _FUNC_QUAL_TAIL_RE.match(qp_s)) or not ip.rstrip().endswith(")"):
            return False, False
    elif not _FUNC_QUAL_TAIL_RE.match(
        _strip_paren_keywords(post_p, _NOEXCEPT_PAREN_RE).strip()
    ):
        return False, False

    if not is_cdtor and "::" not in bare and not re.search(r"\boperator\b", bare):
        toks = _IDENT_TOKEN_RE.findall(bare)
        if len(toks) < 2 and not (toks and ("*" in bare or "&" in bare)):
            return False, False

    if not is_definition:
        if scope_kind == "ns" and re.match(r"^\s*(?:static|inline)\b", decl):
            return False, False
        for rp in _split_top_level_commas(inner_p) if (inner_p and inner_p != "void") else ():
            if rp != "...":
                lhs = rp.split("=", 1)[0].strip()
                if (
                    not lhs
                    or "=" in rp
                    or any(op in lhs for op in ("<<", "&&", "||", '"', "'", "^"))
                    or re.search(
                        r"\b(?:and|or|xor|bitand|bitor|not|compl|and_eq|or_eq|xor_eq|not_eq|throw)\b",
                        lhs,
                    )
                ):
                    return False, False
                nt = lhs
                while (
                    new_nt := re.sub(r"(?<=[A-Za-z0-9_])<[A-Za-z0-9_:, *&\t\n]*>", "", nt)
                ) != nt:
                    nt = new_nt
                if (
                    re.match(r"^[0-9\"'+\-*&!~\[\{]", lhs)
                    or re.search(r"\b(?:sizeof|alignof|new|delete)\b", lhs)
                    or any(c in nt for c in ("(", ".", "->", "[", '"', "'", "^", "<", ">", "&&", "||"))
                    or re.search(r"[+\-/%?!~|]", nt)
                    or re.search(r"(?<![A-Za-z0-9_])[0-9]", nt)
                    or (not is_inst and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_:]*", lhs))
                ):
                    return False, False
    return True, is_cdtor


def _classify_nonstatic_data_member(
    clean_member: str, *, after_inline_type: bool = False
) -> Optional[bool]:
    body = _ACCESS_PREFIX_RE.sub("", clean_member).strip()
    if not body or (
        re.search(r"\b(?:class|struct|union|enum)\b", body)
        and ("{" in body or "}" in body or after_inline_type)
    ):
        return None
    no_spec = _strip_paren_keywords(body, _SPEC_PAREN_KW_RE)
    if ";" in no_spec:
        return None
    decls = _split_top_level_commas(no_spec)
    if not decls or any(not d for d in decls):
        return None
    has_def = False
    for idx_d, item in enumerate(decls):
        eq_pos = _find_top_level_assign(item)
        has_brace = "{" in item
        has_def = has_def or (eq_pos >= 0) or has_brace
        if eq_pos >= 0:
            head = item[:eq_pos].strip()
        elif has_brace:
            if "}" not in item or item[item.rfind("}") + 1 :].strip():
                return None
            head = item[: item.find("{")].strip()
        else:
            head = item
        no_bit = re.split(r"(?<!:):(?!:)", head, maxsplit=1)[0].strip()
        hnorm = re.sub(r"\(\s*\*\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)\s*\([^()]*\)", r"\1", no_bit)
        ids = _IDENT_TOKEN_RE.findall(hnorm)
        need2 = idx_d == 0 and not after_inline_type and ":" not in item
        if any(c in hnorm for c in "(){}") or len(ids) < (2 if need2 else 1):
            return None
    return has_def


def _classify_stmt(
    scope_kind: str, enclosing_type: str, stmt: str
) -> tuple[Optional[str], Optional[bool]]:
    if stmt.startswith("__unrecognized_block__ "):
        return "unrecognized_or_registration_block", None
    if _REGISTRATION_OR_CTOR_RE.search(stmt):
        return "registration_or_attribute", None
    if re.search(r"\bthread_local\b", stmt):
        return "thread_local_state", None
    if stmt.startswith(("__type_instance__ ", "__constexpr_type_instance__ ")):
        is_ce_tag = stmt.startswith("__constexpr_type_instance__ ")
        tail = stmt.split(" ", 1)[1]
        ce_ok = (is_ce_tag or _is_ce(tail)) and '"' not in tail and not re.search(r"\bextern\b", tail)
        if scope_kind == "ns":
            return (None if ce_ok else "top_level_variable_definition"), None
        if re.search(r"\bstatic\b", tail):
            return (None if ce_ok else "in_class_static_initializer"), None
        res = _classify_nonstatic_data_member(tail, after_inline_type=True)
        return (None if res is not None else "in_class_macro_or_ambiguous_decl"), res

    cm = _ACCESS_PREFIX_RE.sub("", stmt).strip() if scope_kind == "type" else stmt
    if not cm:
        return None, None
    has_eq_or_brace = _find_top_level_assign(cm) >= 0 or "{" in cm
    if re.match(r"^friend\b", cm):
        return ("in_class_macro_or_ambiguous_decl" if has_eq_or_brace else None), None
    if scope_kind == "ns" and re.search(r'\bextern\s*"', cm):
        return "extern_linkage_changed", None
    is_fn, _ = _is_strict_function_signature(cm, scope_kind, enclosing_type, False)
    if (
        (_SAFE_NS_STMT_RE.match(cm) and "{" not in cm)
        or (
            scope_kind == "ns"
            and re.match(r"^\s*extern\b", cm)
            and not has_eq_or_brace
            and "(" not in cm
            and not _is_ce(cm)
        )
        or is_fn
    ):
        return None, None
    if _is_ce(cm):
        bad = (
            '"' in cm
            or bool(re.search(r"\bextern\b", cm))
            or bool(re.search(r"\b(?:class|struct|union|enum)\b", cm) and "{" in cm)
        )
        return ("unclassified_nested_type" if bad else None), None
    if scope_kind == "type":
        if re.search(r"\bstatic\b", cm):
            bad = has_eq_or_brace or "(" in cm or bool(re.search(r"\binline\b", cm))
            return ("in_class_static_initializer" if bad else None), None
        res = _classify_nonstatic_data_member(cm)
        return (None if res is not None else "in_class_macro_or_ambiguous_decl"), res
    return (
        "top_level_dynamic_initializer" if has_eq_or_brace else "top_level_variable_or_macro"
    ), None


class _ScannedStmt(NamedTuple):
    start_line: int
    end_line: int
    scope_kind: str
    enclosing_type: str
    scope_path: tuple[str, ...]
    stmt: str
    lit_tokens: tuple[str, ...]
    unsafe_reason: Optional[str]


class _StructureResult(NamedTuple):
    in_func_body: list[bool]
    unsafe_block_lines: set[int]
    extern_lines: set[int]
    extern_func_sigs: list[tuple[str, ...]]
    stmts: list[_ScannedStmt]
    func_spans: list[tuple[int, int, int, str]]
    type_members: dict[tuple[str, ...], list[tuple[tuple[str, ...], bool]]]
    type_cdtors: dict[tuple[str, ...], list[tuple[str, ...]]]
    uncertain_types: set[tuple[str, ...]]
    outside_func_idents: frozenset[str]


def _scan_cpp_structure(masked_source: str, lit_src: str) -> _StructureResult:
    """Single-pass structural scanner over masked source with raw-aligned literal spans."""
    lines = masked_source.splitlines(keepends=True)
    in_func = [False] * (len(lines) + 2)
    unsafe_lns: set[int] = set()
    ext_lns: set[int] = set()
    ext_fsigs: list[tuple[str, ...]] = []
    stmts: list[_ScannedStmt] = []
    fspans: list[tuple[int, int, int, str]] = []
    tmembers: dict[tuple[str, ...], list[tuple[tuple[str, ...], bool]]] = {}
    tcdtors: dict[tuple[str, ...], list[tuple[str, ...]]] = {}
    uncertain_t: set[tuple[str, ...]] = set()
    loc = [ln_i for ln_i, txt in enumerate(lines, start=1) for _ in txt]
    if not loc:
        return _StructureResult(
            in_func,
            unsafe_lns,
            ext_lns,
            ext_fsigs,
            stmts,
            fspans,
            tmembers,
            tcdtors,
            uncertain_t,
            frozenset(),
        )

    clean = _TRTLLM_NS_MACRO_RE.sub(lambda m: " " * len(m.group(0)), masked_source)
    n_clean = len(clean)
    stack: list[tuple[str, str, int, str, int]] = []
    anon_n = ns_n = st = pdepth = 0
    ck = ""
    cce = False
    ctk: Optional[tuple[str, ...]] = None

    def _nonws(lo: int, hi: int) -> int:
        k, lim = lo, min(hi, n_clean)
        while k < lim and clean[k].isspace():
            k += 1
        return k

    def _ends_in_named_scope_header(end: int) -> bool:
        k = end - 1
        while k >= st and clean[k] not in ";{}()":
            k -= 1
        if k < st or clean[k] not in ";{}":
            return False
        tail = clean[k:end].rstrip()
        return bool(_NAMESPACE_OR_EXTERN_RE.search(tail) or _ENUM_HEADER_RE.search(tail))

    def _scope() -> tuple[str, str]:
        return (stack[-1][0], stack[-1][1]) if stack else ("ns", "")

    def _spath() -> tuple[str, ...]:
        return tuple(e[3] for e in stack if e[3])

    def _mark_uncertain(sp: tuple[str, ...]) -> None:
        for k in range(1, len(sp) + 1):
            if sp[k - 1].startswith("type:"):
                uncertain_t.add(sp[:k])

    def _strip_access_toks(toks: tuple[str, ...]) -> tuple[str, ...]:
        while toks[1:2] == (":",) and toks[0] in ("public", "private", "protected"):
            toks = toks[2:]
        return toks

    def _reset(pos: int) -> None:
        nonlocal st, ck, cce, ctk
        st, ck, cce, ctk = pos, "", False, None

    def _emit(
        lo: int, hi: int, sk: str, stn: str, txt: str, sln: Optional[int] = None
    ) -> tuple[tuple[str, ...], Optional[bool]]:
        nw = _nonws(lo, hi + 1)
        s_l = sln if sln is not None else loc[min(nw, n_clean - 1)]
        span = re.sub(r"\\\r?\n", "", lit_src[nw : hi + 1])
        toks = tuple(m.group(0) for m in _CPP_LEX_TOKEN_RE.finditer(span))
        u_tag, m_def = _classify_stmt(sk, stn, txt)
        e_l = loc[min(hi, n_clean - 1)]
        sp = _spath()
        if sk == "type" and u_tag is not None:
            _mark_uncertain(sp)
        stmts.append(_ScannedStmt(s_l, e_l, sk, stn, sp, txt, toks, u_tag))
        return toks, m_def

    for idx, ch in enumerate(clean):
        if ch == "(":
            pdepth += 1
        elif ch == ")":
            pdepth = max(0, pdepth - 1)
            if pdepth == 0 and _scope()[0] in ("ns", "type"):
                cand, pk = clean[st : idx + 1].strip(), _nonws(idx + 1, n_clean)
                if (
                    re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*\s*\([^;{}]*\)", cand)
                    and "\n" in clean[idx + 1 : pk]
                    and (pk >= n_clean or clean[pk] not in "{;(,:.")
                ):
                    _emit(st, idx, *_scope(), cand)
                    _reset(idx + 1)
        elif pdepth > 0:
            continue
        elif ch == "{":
            ln = loc[idx]
            pk, ptn = _scope()
            if pk in ("func", "enum", "expr_brace", "inner"):
                stack.append(("func" if pk == "func" else "inner", "", ln, "", 0))
                continue
            hdr_nw = _nonws(st, idx + 1)
            hdr_ln = loc[min(hdr_nw, n_clean - 1)]
            if hdr_nw < idx and clean[hdr_nw] == "{" and not _ends_in_named_scope_header(idx):
                stack.append(("expr_brace", "", hdr_ln, "", 0))
                continue
            hdr = clean[st:idx].strip()
            if pk == "ns" and _NAMESPACE_OR_EXTERN_RE.search(hdr):
                is_ext = bool(_EXTERN_BLOCK_RE.search(hdr))
                if is_ext:
                    ext_lns.update(range(hdr_ln, ln + 1))
                    lbl = 'extern:"C"'
                else:
                    nids = [
                        t for t in _IDENT_TOKEN_RE.findall(hdr) if t not in ("inline", "namespace")
                    ]
                    ns_n += 0 if nids else 1
                    lbl = f"ns:{'::'.join(nids)}" if nids else f"ns:<anon#{ns_n}>"
                stack.append(("ns", "", ln, lbl, int(is_ext)))
                _reset(idx + 1)
            elif _ENUM_HEADER_RE.search(hdr):
                ek = "typedef_enum" if re.search(r"\btypedef\b", hdr) else "enum"
                stack.append((ek, "", ln, "", int(_is_ce(hdr))))
                _reset(idx + 1)
            elif (th := _match_type_header(hdr)) is not None:
                tn, has_td = th
                anon_n += 0 if tn else 1
                lbl = f"type:{tn}" if tn else f"type:<anon#{anon_n}>"
                tk_new = (*_spath(), lbl)
                tmembers.setdefault(tk_new, [])
                tcdtors.setdefault(tk_new, [])
                if ":" in re.sub(r"::", "", hdr):
                    uncertain_t.add(tk_new)
                stack.append(("type", tn, ln, lbl, int(has_td or _is_ce(hdr))))
                _reset(idx + 1)
            elif (fn_chk := _is_strict_function_signature(hdr, pk, ptn, True))[0]:
                nw_h = _nonws(st, idx)
                htoks = tuple(
                    m.group(0)
                    for m in _CPP_LEX_TOKEN_RE.finditer(re.sub(r"\\\r?\n", "", lit_src[nw_h:idx]))
                )
                if re.search(r'\bextern\s*"', hdr):
                    ext_fsigs.append((*_spath(), *_strip_access_toks(htoks)))
                if pk == "type" and fn_chk[1]:
                    # Record constructor signature before `:` member-init list
                    sig_toks = _strip_access_toks(htoks)
                    p_d = 0
                    cut_i = len(sig_toks)
                    for ti, tk_s in enumerate(sig_toks):
                        if tk_s == "(":
                            p_d += 1
                        elif tk_s == ")" and p_d > 0:
                            p_d -= 1
                        elif tk_s == ":" and p_d == 0:
                            cut_i = ti
                            break
                    tcdtors.setdefault(_spath(), []).append(sig_toks[:cut_i])
                sp = _spath()
                norm_hdr = re.sub(r"\s+", " ", hdr).strip()
                if sp:
                    norm_hdr = f"[{'::'.join(sp)}] {norm_hdr}"
                if any("<anon#" in s for s in sp):
                    norm_hdr = f"__anon_ns__ {norm_hdr}"
                if fn_chk[1]:
                    norm_hdr = f"__cdtor_def__ {norm_hdr}"
                if pk == "type" and "__anon_ns__ " not in norm_hdr:
                    norm_hdr = f"__in_class_method__ {norm_hdr}"
                stack.append(("func", norm_hdr, ln, "", hdr_ln))
                _reset(idx + 1)
            else:
                stack.append(("expr_brace", "", hdr_ln, "", 0))
        elif ch == "}":
            end_ln = loc[idx]
            sk, stn = _scope()
            if sk in ("ns", "type") and ck not in _CLOSED_TYPE_KINDS:
                rem = clean[st:idx].strip()
                if rem and not _ACCESS_PREFIX_RE.fullmatch(rem + " "):
                    _emit(st, idx - 1, sk, stn, rem)
            c_k, c_hdr, o_ln, c_lbl, c_flg = stack.pop() if stack else ("ns", "", end_ln, "", 0)
            ok, otn = _scope()
            if ok not in ("ns", "type"):
                continue
            if c_k == "func":
                for fln in range(o_ln + 1, end_ln):
                    in_func[fln] = True
                fspans.append((c_flg or o_ln, o_ln, end_ln, c_hdr))
                _reset(idx + 1)
            elif c_k == "ns":
                if c_flg:
                    ext_lns.add(end_ln)
                _reset(idx + 1)
            elif c_k in ("type", "enum", "typedef_enum"):
                ctk = (*_spath(), c_lbl) if c_k == "type" else None
                ck = ("typedef_type" if c_flg else "type") if c_k == "type" else c_k
                if c_k in ("enum", "typedef_enum"):
                    _emit(st, idx, ok, otn, f"__enum_body__ {clean[st:idx].strip()}", o_ln)
                cce, st = bool(c_flg), idx + 1
            elif c_k == "expr_brace":
                pk = _nonws(idx + 1, n_clean)
                if pk < n_clean and clean[pk] in ";(,.{+-*/%&|^<>!?:=":
                    if ck not in _CLOSED_TYPE_KINDS:
                        ck = "expr_brace"
                else:
                    unsafe_lns.update(range(o_ln, end_ln + 1))
                    blk = f"__unrecognized_block__ {clean[st : idx + 1].strip()}"
                    _emit(st, idx, ok, otn, blk, o_ln)
                    _reset(idx + 1)
        elif ch == ";":
            sk, stn = _scope()
            if sk not in ("ns", "type"):
                continue
            raw = clean[st:idx].strip()
            if ck in _CLOSED_TYPE_KINDS:
                pure_td = (
                    ck in ("typedef_type", "typedef_enum")
                    and _find_top_level_assign(raw) < 0
                    and "{" not in raw
                )
                if raw and not pure_td:
                    tag = "__constexpr_type_instance__ " if cce else "__type_instance__ "
                    dtoks, mdef = _emit(st, idx - 1, sk, stn, f"{tag}{raw}")
                    if ctk in uncertain_t and sk == "type":
                        _mark_uncertain(_spath())
                    if mdef is not None:
                        pm = tmembers.get(ctk or (), ())
                        nt = tuple(t for mt, _ in pm for t in (*mt, ";"))
                        has_d = mdef or any(hd for _, hd in pm)
                        tmembers.setdefault(_spath(), []).append(
                            (("__inline_type__", *nt, *dtoks), has_d)
                        )
                elif ctk is not None and not tmembers.get(ctk):
                    _emit(idx, idx, sk, stn, f"__empty_type__ {'::'.join(ctk)}")
            elif raw:
                mtoks, mdef = _emit(st, idx - 1, sk, stn, raw)
                if sk == "type":
                    cm_raw = _ACCESS_PREFIX_RE.sub("", raw).strip()
                    fn_d, is_cd = _is_strict_function_signature(cm_raw, "type", stn, False)
                    if fn_d and is_cd:
                        tcdtors.setdefault(_spath(), []).append(_strip_access_toks(mtoks))
                if mdef is not None:
                    tmembers.setdefault(_spath(), []).append((_strip_access_toks(mtoks), mdef))
            _reset(idx + 1)

    sk, stn = _scope()
    if sk in ("ns", "type") and st < n_clean:
        rem = clean[st:].strip()
        if rem and not _ACCESS_PREFIX_RE.fullmatch(rem + " "):
            _emit(st, n_clean - 1, sk, stn, rem)

    ce_func_spans = [
        (flo, fhi)
        for flo, _fbo, fhi, fhdr in fspans
        if re.search(r"\b(?:constexpr|consteval)\b", fhdr)
    ]
    out_txt = "".join(
        t
        for i, t in enumerate(lit_src.splitlines(keepends=True), start=1)
        if i >= len(in_func)
        or not in_func[i]
        or any(flo <= i <= fhi for flo, fhi in ce_func_spans)
    )
    out_ids = frozenset(_IDENT_TOKEN_RE.findall(out_txt))
    return _StructureResult(
        in_func,
        unsafe_lns,
        ext_lns,
        ext_fsigs,
        stmts,
        fspans,
        tmembers,
        tcdtors,
        uncertain_t,
        out_ids,
    )


_TU_HOST_INLINE_RE = re.compile(
    r"\b(?:inline|constexpr|consteval|__in_class_method__)\b|\btemplate\s*<"
)
_CUDA_DEVICE_SPEC_RE = re.compile(r"\b__(?:device|global)__\b")


def _has_unsafe_top_level_or_binding_change(
    pre_scan: _StructureResult,
    post_scan: _StructureResult,
    raw_diff: str,
    pre_del: set[int],
    post_add: set[int],
    *,
    weak_hooks: frozenset[str],
    is_tu_file: bool = False,
    pre_masked: str = "",
    post_masked: str = "",
    pre_lit: str = "",
    post_lit: str = "",
    outside_idents: frozenset[str] = frozenset(),
    defined_macros: frozenset[str] = frozenset(),
) -> Optional[str]:
    for line in raw_diff.splitlines():
        if line.startswith(("+", "-")) and not line.startswith(("+++", "---")):
            body = line[1:]
            if _REGISTRATION_OR_CTOR_RE.search(body) or _ASM_ELF_DIRECTIVE_RE.search(body):
                return "registration_or_attribute"
            for tok in _IDENT_TOKEN_RE.findall(body) if weak_hooks else ():
                if tok in weak_hooks:
                    return f"weak_symbol_override:{tok}"
    # Also scan full changed function bodies (with preserved string literals) so multiline
    # `__asm__(\n ".section .init_array"\n)` or cross-line `.def\n(` / `[[gnu::\nconstructor]]`
    # cannot bypass line-by-line diff matching.
    for sc_b, lns_b, lit_b in ((pre_scan, pre_del, pre_lit), (post_scan, post_add, post_lit)):
        if not lit_b or not lns_b:
            continue
        lit_lines = lit_b.splitlines()
        for f_hs, _f_bo, f_bc, _fhdr in sc_b.func_spans:
            if any(f_hs <= ln <= f_bc for ln in lns_b):
                chunk = "\n".join(lit_lines[max(0, f_hs - 1) : f_bc])
                if _REGISTRATION_OR_CTOR_RE.search(chunk) or _ASM_ELF_DIRECTIVE_RE.search(chunk):
                    return "registration_or_attribute"

    pre_fhdrs = [fhdr for _, _, _, fhdr in pre_scan.func_spans]
    post_fhdrs = [fhdr for _, _, _, fhdr in post_scan.func_spans]
    if not is_tu_file:
        if pre_fhdrs != post_fhdrs or [_stmt_shape_key(s) for s in pre_scan.stmts] != [
            _stmt_shape_key(s) for s in post_scan.stmts
        ]:
            return "header_non_body_or_signature_changed"
        if (
            pre_scan.type_members != post_scan.type_members
            or pre_scan.type_cdtors != post_scan.type_cdtors
            or pre_scan.uncertain_types
            or post_scan.uncertain_types
        ):
            return "non_static_member_or_default_changed"
    elif Counter(pre_fhdrs) != Counter(post_fhdrs):
        diff_hdrs = set((Counter(pre_fhdrs) - Counter(post_fhdrs)).elements()) | set(
            (Counter(post_fhdrs) - Counter(pre_fhdrs)).elements()
        )
        for dh in diff_hdrs:
            if not (
                "__anon_ns__ " in dh
                or re.search(r"\bstatic\b", dh)
                or _CUDA_DEVICE_SPEC_RE.search(dh)
            ):
                return "top_level_function_signature_changed"

    if (
        pre_scan.unsafe_block_lines
        or post_scan.unsafe_block_lines
        or any(
            s.unsafe_reason == "registration_or_attribute"
            for s in (*pre_scan.stmts, *post_scan.stmts)
        )
    ):
        for scan_r, lns_r in ((pre_scan, pre_del), (post_scan, post_add)):
            for f_hs, _f_bo, f_bc, fhdr in scan_r.func_spans:
                if ("__anon_ns__ " in fhdr or re.search(r"\bstatic\b", fhdr)) and any(
                    f_hs <= ln <= f_bc for ln in lns_r
                ):
                    return "static_helper_in_registration_tu"

    for scan, lns, m_src in (
        (pre_scan, pre_del, pre_masked),
        (post_scan, post_add, post_masked),
    ):
        m_lines = m_src.splitlines() if m_src else []
        if not is_tu_file and m_lines:
            nsdmi_toks = {
                tok
                for sc in (pre_scan, post_scan)
                for st_it in sc.stmts
                if st_it.scope_kind == "type" and ("=" in st_it.stmt or "{" in st_it.stmt)
                for tok in st_it.lit_tokens
            }
            ce_stmts = [
                st_it
                for sc in (pre_scan, post_scan)
                for st_it in sc.stmts
                if st_it.unsafe_reason is None and _is_ce(st_it.stmt)
            ]
            grow_ce = True
            while grow_ce:
                grow_ce = False
                for st_it in ce_stmts:
                    st_t = set(st_it.lit_tokens)
                    if (st_t & nsdmi_toks) and not (st_t <= nsdmi_toks):
                        nsdmi_toks |= st_t
                        grow_ce = True
                for sc, m_text in ((pre_scan, pre_masked), (post_scan, post_masked)):
                    sc_lines = m_text.splitlines() if m_text else []
                    for flo, _fbo, fhi, fhdr in sc.func_spans:
                        fn_t = _IDENT_TOKEN_RE.findall(fhdr.split("(", 1)[0])
                        if fn_t and fn_t[-1] in nsdmi_toks and sc_lines:
                            body_ids = set(_IDENT_TOKEN_RE.findall("\n".join(sc_lines[flo - 1 : fhi])))
                            if not (body_ids <= nsdmi_toks):
                                nsdmi_toks |= body_ids
                                grow_ce = True
            safe_ce_spans = [
                (s.start_line, s.end_line)
                for s in scan.stmts
                if s.unsafe_reason is None
                and _is_ce(s.stmt)
                and not (set(s.lit_tokens) & nsdmi_toks)
            ]
            for ln in lns:
                if 1 <= ln <= len(m_lines) and m_lines[ln - 1].strip():
                    if not (
                        any(flo <= ln <= fhi for flo, _fbo, fhi, _ in scan.func_spans)
                        or any(slo <= ln <= shi for slo, shi in safe_ce_spans)
                    ):
                        return "header_outside_function_body"
        for flo, fbo, fhi, fhdr in scan.func_spans:
            if any(flo <= ln <= fhi for ln in lns):
                if "__cdtor_def__ " in fhdr or re.search(r"\boperator\b", fhdr):
                    return "ctor_or_dtor_changed"
                if (
                    is_tu_file
                    and _TU_HOST_INLINE_RE.search(fhdr)
                    and (not _CUDA_DEVICE_SPEC_RE.search(fhdr) or "__host__" in fhdr)
                ):
                    return "tu_host_inline_function"
                hdr_pre = fhdr.split("(", 1)[0]
                fn_toks = _IDENT_TOKEN_RE.findall(hdr_pre)
                fn_leaf = fn_toks[-1] if fn_toks else ""
                if not is_tu_file:
                    if fn_leaf and fn_leaf in nsdmi_toks:
                        return "header_nsdmi_callee_changed"
                    if m_lines and re.search(
                        r"\b(?:class|struct|union)\b\s*[A-Za-z0-9_:]*\s*\{",
                        "\n".join(m_lines[max(0, fbo - 1) : fhi]),
                    ):
                        return "header_local_type_changed"
                elif defined_macros and fn_leaf in defined_macros:
                    return "macro_spelled_function"
                for tok in _IDENT_TOKEN_RE.findall(fhdr) if weak_hooks else ():
                    if tok in weak_hooks:
                        return f"weak_symbol_override:{tok}"

    if (
        (pre_scan.extern_lines & pre_del)
        or (post_scan.extern_lines & post_add)
        or Counter(pre_scan.extern_func_sigs) != Counter(post_scan.extern_func_sigs)
    ):
        return "extern_linkage_changed"
    if (
        (pre_scan.unsafe_block_lines & pre_del)
        or (post_scan.unsafe_block_lines & post_add)
        or len(pre_scan.unsafe_block_lines) != len(post_scan.unsafe_block_lines)
    ):
        return "registration_block"

    pre_cnt = Counter(s[2:7] for s in pre_scan.stmts)
    post_cnt = Counter(s[2:7] for s in post_scan.stmts)
    for scan, lns, own_c, other_c, is_pre in (
        (pre_scan, pre_del, pre_cnt, post_cnt, True),
        (post_scan, post_add, post_cnt, pre_cnt, False),
    ):
        out_lns = {
            ln for ln in lns if 0 < ln < len(scan.in_func_body) and not scan.in_func_body[ln]
        }
        for s in scan.stmts:
            delta = own_c[s[2:7]] > other_c[s[2:7]]
            if delta or any(s.start_line <= ln <= s.end_line for ln in out_lns):
                for tok in s.lit_tokens if weak_hooks else ():
                    if tok in weak_hooks:
                        return f"weak_symbol_override:{tok}"
                if (
                    is_tu_file
                    and defined_macros
                    and re.search(r"\b(?:extern|inline)\b", s.stmt)
                    and (set(_IDENT_TOKEN_RE.findall(s.stmt)) & defined_macros)
                ):
                    return "macro_spelled_extern_decl"
                if s.stmt.startswith("__enum_body__"):
                    return "top_level_enum_changed"
                if s.unsafe_reason is not None:
                    is_del = is_pre and (not post_add or delta)
                    return (
                        "deleted_top_level_initializer_or_registration"
                        if is_del
                        else s.unsafe_reason
                    )

    if is_tu_file:
        _SCALAR_TYPE_TOKS = frozenset(
            "void bool char short int long float double signed unsigned const volatile mutable "
            "static constexpr alignas alignof sizeof thread_local wchar_t char8_t char16_t char32_t "
            "size_t ssize_t ptrdiff_t int8_t int16_t int32_t int64_t "
            "uint8_t uint16_t uint32_t uint64_t uintptr_t intptr_t __half __nv_bfloat16 "
            "__nv_fp8_e4m3 __nv_fp8_e5m2 half float2 float4 int2 int4 dim3 cudaStream_t".split()
        )

        def _transitive_default_types(sc: _StructureResult) -> set[tuple[str, ...]]:
            by_leaf: dict[str, list[tuple[str, ...]]] = {}
            for tk in sc.type_members:
                if tk and tk[-1].startswith("type:"):
                    by_leaf.setdefault(tk[-1][5:], []).append(tk)

            def _member_has_external_val_type(mtoks: tuple[str, ...]) -> bool:
                # Strip balanced `<...>` template argument lists before splitting declarators or checking `*`.
                flat: list[str] = []
                ang = 0
                for tok in mtoks:
                    if tok == "<":
                        ang += 1
                    elif set(tok) == {">"} and ang > 0:
                        ang = max(0, ang - len(tok))
                    elif ang == 0:
                        flat.append(tok)
                ft = tuple(flat)
                if "," in ft:
                    first_c = ft.index(",")
                    head = ft[:first_c]
                    head_pre = head[: head.index("[")] if "[" in head else head
                    id_toks = [x for x in head_pre if x.isidentifier()]
                    base_ids = id_toks[:-1] if len(id_toks) >= 2 else id_toks
                    if not any(t not in _SCALAR_TYPE_TOKS and t not in by_leaf for t in base_ids):
                        return False
                    decls = [head]
                    cur: list[str] = []
                    for tok in ft[first_c + 1 :]:
                        if tok == ",":
                            decls.append(tuple(cur))
                            cur = []
                        else:
                            cur.append(tok)
                    decls.append(tuple(cur))
                    return any("*" not in d for d in decls)
                pre_arr = ft[: ft.index("[")] if "[" in ft else ft
                if "*" in pre_arr:
                    return False
                return any(
                    t not in _SCALAR_TYPE_TOKS and t not in by_leaf
                    for t in [x for x in pre_arr if x.isidentifier()][:-1]
                )

            has_d = {
                tk
                for tk, ms in sc.type_members.items()
                if tk in sc.uncertain_types
                or any(hd for _, hd in ms)
                or any(_member_has_external_val_type(mtoks) for mtoks, _ in ms)
            }
            grow = True
            while grow:
                grow = False
                for tk, ms in sc.type_members.items():
                    if tk in has_d:
                        continue
                    if any(
                        ref_tk in has_d
                        for mtoks, _ in ms
                        for t in mtoks
                        for ref_tk in by_leaf.get(t, ())
                    ):
                        has_d.add(tk)
                        grow = True
            return has_d

        pre_hd_types = _transitive_default_types(pre_scan)
        post_hd_types = _transitive_default_types(post_scan)
        for tk in sorted(set(pre_scan.type_members) | set(post_scan.type_members)):
            in_pre, in_post = tk in pre_scan.type_members, tk in post_scan.type_members
            uncertain = tk in pre_scan.uncertain_types or tk in post_scan.uncertain_types
            if in_pre and in_post:
                if pre_scan.type_cdtors.get(tk) != post_scan.type_cdtors.get(tk):
                    return "ctor_or_dtor_changed"
                pre_m, post_m = pre_scan.type_members[tk], post_scan.type_members[tk]
                if pre_m != post_m and (
                    uncertain or tk in pre_hd_types or tk in post_hd_types
                ):
                    return "non_static_member_or_default_changed"
            elif uncertain or tk in (post_hd_types if in_post else pre_hd_types):
                return "non_static_member_default_changed"
    return None


def select_native_files_with_meta(
    native_files: list[str],
    diffs: dict[str, str],
    *,
    db: TouchDB,
    read_source: Callable[[str], str | None],
    drift_files: Optional[Iterable[str]] = None,
) -> tuple[set[str], set[str], Optional[str]]:
    """Audit changed native files and return `(impacted_stage_tests, matched_files, decline_reason)`."""
    if not db.has_native_file_v1():
        return (
            set(),
            set(),
            "native_db_unavailable: TouchDB has no file-v2 native records",
        )
    if drift_files is None or isinstance(drift_files, (str, bytes, bytearray, memoryview, Mapping)):
        return set(), set(), "native_db_drift_conflict: unverified drift"
    for raw_g in drift_files:
        if not isinstance(raw_g, str) or not raw_g.strip():
            return set(), set(), "native_db_drift_conflict: malformed drift path"
        if not is_harmless_native_drift_path(raw_g):
            return set(), set(), f"native_db_drift_conflict: {raw_g}"

    known_files = db.known_native_files()
    dlopen_files = db.native_dlopen_initializer_files()
    weak_hooks = db.native_weak_hook_symbols()
    impacted: set[str] = set()
    matched_files: set[str] = set()

    for path in native_files:
        cf = canon(path)
        if cf in dlopen_files:
            return set(), set(), f"native_dlopen_initializer: {path}"
        if (mv2_family := mv2_family_for_native_path(cf)) is not None:
            if (
                err := check_native_file_auditable(path, diffs.get(path) or "", read_source)
            ) is not None:
                return set(), set(), err
            if ftests := db.tests_touching_mv2_family(mv2_family):
                matched_files |= {cf, *map(canon, db.mv2_family_files(mv2_family))}
                impacted |= ftests
                continue
            if cf not in known_files:
                return (
                    set(),
                    set(),
                    f"native_zero_recorded_tests: modeling_v2/{mv2_family}",
                )

        if cf not in known_files:
            return set(), set(), f"native_untracked_or_build_file: {path}"

        raw_diff = diffs.get(path) or ""
        post_src = read_source(path)
        if not raw_diff.strip() or post_src is None:
            return set(), set(), f"native_no_diff: {path}"
        parsed = extract_raw_diff_changed_lines(post_src, raw_diff)
        if parsed is None:
            return set(), set(), f"native_no_diff: {path}"
        pre_src, pre_del, post_add, pre_empty = parsed
        if pre_empty:
            return set(), set(), f"native_untracked_or_build_file: {path}"

        pre_ana, post_ana = _analyze_cpp_source(pre_src), _analyze_cpp_source(post_src)
        if pre_ana is None or post_ana is None:
            return set(), set(), f"native_unparsable: {path}"
        if _STATE_OR_PICKLE_HOOK_RE.search(pre_ana.lit_preserved_code) or _STATE_OR_PICKLE_HOOK_RE.search(
            post_ana.lit_preserved_code
        ):
            return set(), set(), f"native_binding_or_ctor_changed: {path} (c_state_or_pickle_hook)"

        pre_s = _scan_cpp_structure(pre_ana.masked_code, pre_ana.lit_preserved_code)
        post_s = _scan_cpp_structure(post_ana.masked_code, post_ana.lit_preserved_code)
        out_ids = pre_s.outside_func_idents | post_s.outside_func_idents
        pp_err = _check_preprocessor_gates(
            pre_src,
            pre_ana,
            post_src,
            post_ana,
            pre_del,
            post_add,
            cf.endswith(_TU_EXTS),
            out_ids,
            pre_scan=pre_s,
            post_scan=post_s,
            weak_hooks=weak_hooks,
        )
        if pp_err is not None:
            return set(), set(), f"{pp_err}: {path}"
        def_macros = frozenset(
            dm.group(1)
            for d in (*pre_ana.directives, *post_ana.directives)
            if d.kw == "define" and (dm := _DEFINE_HEAD_RE.match(d.norm_body))
        )
        unsafe = _has_unsafe_top_level_or_binding_change(
            pre_s,
            post_s,
            raw_diff,
            pre_del,
            post_add,
            weak_hooks=weak_hooks,
            is_tu_file=cf.endswith(_TU_EXTS),
            pre_masked=pre_ana.masked_code,
            post_masked=post_ana.masked_code,
            pre_lit=pre_ana.lit_preserved_code,
            post_lit=post_ana.lit_preserved_code,
            outside_idents=out_ids,
            defined_macros=def_macros,
        )
        if unsafe is not None:
            return set(), set(), f"native_binding_or_ctor_changed: {path} ({unsafe})"
        if not (ftests := db.tests_touching_file(cf)):
            return set(), set(), f"native_zero_recorded_tests: {path}"
        matched_files.add(cf)
        impacted |= ftests

    return impacted, matched_files, None


def select_native_files(
    native_files: list[str],
    diffs: dict[str, str],
    *,
    db: TouchDB,
    read_source: Callable[[str], str | None],
    drift_files: Optional[Iterable[str]] = None,
) -> tuple[set[str], Optional[str]]:
    impacted, _matched, decline_reason = select_native_files_with_meta(
        native_files, diffs, db=db, read_source=read_source, drift_files=drift_files
    )
    return impacted, decline_reason
def _strip_balanced_angles(text: str) -> str:
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        if text[i] == "<":
            end = _find_balanced(text, i, "<", ">", guard_parens=False)
            if end > i:
                out.append(" ")
                i = end
                continue
        out.append(text[i])
        i += 1
    return "".join(out)
