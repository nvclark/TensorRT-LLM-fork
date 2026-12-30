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
"""Pre-merge (`Build`-before) mechanical native file selector (`file-v3`)."""

from __future__ import annotations

import bisect
import posixpath
import re
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import Any, NamedTuple, Optional

from cbts.coverage.selection.touch_db import NATIVE_SCHEMA_VERSION, TouchDB, canon
from cbts.rules._helpers import _FULL_HUNK_HEADER_RE

NATIVE_MODES: tuple[str, ...] = ("off", "enabled")
DEFAULT_NATIVE_MODE = "off"
_TU_EXTS = (".c", ".cc", ".cpp", ".cxx", ".cu")
_NATIVE_EXTS = _TU_EXTS + (".h", ".hh", ".hpp", ".hxx", ".cuh", ".inl", ".inc", ".tpp", ".ipp")
NATIVE_NEEDS_DIFF_FOR: tuple[str, ...] = tuple(f"**/*{ext}" for ext in _NATIVE_EXTS)
_ANY_HUNK_LINE_RE = re.compile(r"(?m)^@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@")


def has_unified_hunk(patch_text: str) -> bool:
    return bool(patch_text and _ANY_HUNK_LINE_RE.search(patch_text))


def _expand_id_closure(
    seeds: Iterable[str], adj: dict[str, set[str]], allow: Optional[set[str]] = None
) -> set[str]:
    vis = set(seeds)
    q = list(vis & allow if allow is not None else vis)
    while q:
        for nx in adj.get(q.pop(), ()):
            if nx not in vis and (allow is None or nx in allow):
                vis.add(nx)
                q.append(nx)
    return vis


def snapshot_drift_files(drift_files: object) -> tuple[Optional[frozenset[str]], str]:
    """Materialize `drift_files` once; reject unsupported or failing containers."""
    if (
        drift_files is None
        or isinstance(drift_files, (Mapping, str, bytes, bytearray, memoryview))
        or not isinstance(drift_files, Iterable)
    ):
        return None, "native_db_drift_conflict: unverified drift"
    if isinstance(drift_files, frozenset) and all(
        isinstance(p, str) and bool(p.strip()) for p in drift_files
    ):
        return drift_files, ""
    try:
        items = list(drift_files)
    except Exception:  # noqa: BLE001
        return None, "native_db_drift_conflict: unverified drift"
    if not all(isinstance(raw_g, str) and bool(raw_g.strip()) for raw_g in items):
        return None, "native_db_drift_conflict: malformed drift path"
    return frozenset(items), ""


_MV2_CSRC_RE = re.compile(
    r"^tensorrt_llm/_torch/(?:_experimental/)?modeling_v2/models/([^/]+)/csrc/"
)
_RAW_STR_PREFIX_RE = re.compile(r"(?:u8|u|U|L)?R\"([^\s()\\]{0,16})\(")
_TRIGRAPH_SEQ_RE = re.compile(r"\?\?[=<>()/'\"!-]")
_COND_DIRECTIVES = frozenset(
    {"if", "ifdef", "ifndef", "elif", "elifdef", "elifndef", "else", "endif"}
)
_CLOSED_TYPE_KINDS = ("type", "typedef_type", "enum", "typedef_enum")
_REGISTRATION_OR_CTOR_RE = re.compile(
    r"\b(?:TORCH_LIBRARY(?:_FRAGMENT|_IMPL|_init_\w+)?|TRTLLM_MV2_LIBRARY(?:_FRAGMENT|_IMPL)?|"
    r"NB_MODULE|PYBIND11_MODULE|PYBIND11_EMBEDDED_MODULE|RegisterOperators|initBindings|"
    r"__attribute__|__declspec|_Pragma)\b"
    r"|(?:(?:\.\s*|->\s*)(?:def|impl|def_\w+)\s*\()"
    r"|\[\[[^\]]*\b(?:__)?(?:constructor|destructor|weak|alias|ifunc|section|init_priority)(?:__)?\b"
)
_ASM_ELF_DIRECTIVE_RE = re.compile(
    r"\b(?:__)?asm(?:__)?\b[^\n]*(?:"
    r"(?<![A-Za-z0-9_.])\.(?:section|pushsection|init_array|ctors|weak|globl|symver)\b"
    r"|(?<![A-Za-z0-9_.])\.global\s+[A-Za-z_])"
)
_FUNC_QUAL_TAIL_RE = re.compile(
    r"^(?:const\b|volatile\b|noexcept\b|\([^)]*\)|override\b|final\b|mutable\b|"
    r"constexpr\b|consteval\b|__host__\b|__device__\b|__global__\b|__forceinline__\b|"
    r"->\s*[^;{]+|requires\b[^;{]+|\s)*$"
)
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
_OPERATOR_EQ_RE = re.compile(r"\boperator\s*=(?!=)")
_OPERATOR_CALL_RE = re.compile(r"\boperator\s*\(\s*\)")
_OPERATOR_ANGLE_RE = re.compile(r"\boperator\s*(?:<<=|>>=|<=>|<<|>>|<=|>=|<|>)")
_ARRAY_RET_DECL_RE = re.compile(
    r"\(\s*[*&]+\s*([A-Za-z_][A-Za-z0-9_:]*\s*\([^()]*\))\s*\)\s*(?:\[[^\]]*\]\s*)+"
)
_ACCESS_PREFIX_RE = re.compile(r"^\s*(?:(?:public|private|protected)\s*:\s*)+")
_CTOR_SPEC_RE = re.compile(
    r"\b(?:explicit|inline|constexpr|consteval|virtual|friend|__host__|__device__|__forceinline__)\b"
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
    null_old = null_new = old_no_eof_nl = new_no_eof_nl = False
    last_op = ""
    raw_diff_lines = [r[:-1] if r.endswith("\n") else r for r in diff.splitlines(keepends=True)]
    for line in (*raw_diff_lines, "@@END@@"):
        if cur is not None and line.startswith("\\ No newline at end of file"):
            if last_op in ("-", " "):
                old_no_eof_nl = True
            if last_op in ("+", " "):
                new_no_eof_nl = True
            continue
        if cur is not None and line != "@@END@@" and line and line[0] in (" ", "+", "-"):
            last_op = line[0]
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
        hdr_ln = line.rstrip("\r")
        if hdr_ln.startswith("@@"):
            if (m := _FULL_HUNK_HEADER_RE.match(hdr_ln)) is None:
                return None
            os_, oc = int(m.group(1)), int(m.group(2) or 1)
            ns, nc = int(m.group(3)), int(m.group(4) or 1)
            if (oc > 0 and os_ < 1) or (nc > 0 and ns < 1):
                return None
            old_no_eof_nl = new_no_eof_nl = False
            last_op = ""
            cur = (os_, oc, ns, nc, [], [], set(), set())
        elif hdr_ln.startswith("--- /dev/null"):
            null_old = True
        elif hdr_ln.startswith("+++ /dev/null"):
            null_new = True
        elif hdr_ln.startswith(("+", "-")) and not hdr_ln.startswith(("+++", "---")):
            return None

    if not hunks or null_new:
        return None
    post_lines = [p[:-1] if p.endswith("\n") else p for p in post_source.splitlines(keepends=True)]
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
    post_has_nl = post_source.endswith(("\n", "\r"))
    if cursor == len(post_lines) and (old_no_eof_nl or new_no_eof_nl):
        if new_no_eof_nl and post_has_nl:
            return None
        nl = "" if (not pre_lines or old_no_eof_nl) else "\n"
    else:
        nl = "\n" if (pre_lines and post_has_nl) else ""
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
    return kw, re.sub(r"\s+", " ", "".join(tokens)).strip(), j


def _analyze_cpp_source(source: str) -> Optional[_SourceAnalysis]:
    if source.endswith("\\") or re.search(r"\\[ \t]+(?=\r?\n|$)", source):
        return None
    n_raw = len(source)
    masked_raw, lit_raw = list(source), list(source)
    sp_parts: list[str] = []
    sp_raw: list[int] = []
    if _TRIGRAPH_SEQ_RE.search(source):
        return None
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
    i = 0

    while i < m:
        ch = spliced[i]
        if ch == "\n":
            at_bol, ml_cmt, i = True, False, i + 1
        elif ch in " \t\r\f\v":
            i += 1
        elif (cmt := _skip_comment(spliced, i)) is not None:
            if cmt[0] < 0:
                return None
            ml_cmt = ml_cmt or (cmt[1] and at_bol)
            _blank(i, cmt[0], blank_lit=True)
            i = cmt[0]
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
            directives.append(_DirectiveInfo(kw, body, csig, my_cid, end_raw, s_ln, e_ln))
            if kw in ("include", "include_next"):
                if not body:
                    return None
                last_inc_end = end_raw
            nxt = (j + 1) if (j < m and spliced[j] == "\n") else j
            at_bol, ml_cmt, i = True, False, nxt
        else:
            at_bol = False
            if (lit := _scan_cpp_literal(spliced, i)) is not None:
                end_l, kind = lit
                if kind == "err":
                    return None
                if kind == "raw":
                    raw_seg = source[sp_raw[i] : sp_raw[end_l - 1] + 1]
                    if "\\\n" in raw_seg or "\\\r\n" in raw_seg:
                        return None
                    _blank(i, end_l, blank_lit=False)
                    masked_raw[sp_raw[i]] = masked_raw[sp_raw[end_l - 1]] = '"'
                elif kind == "quote" and end_l - i > 2:
                    _blank(i + 1, end_l - 1, blank_lit=False)
                i = end_l
            else:
                two = spliced[i : i + 2]
                if (
                    two in ("%:", "<%", "%>", ":>")
                    or (
                        two == "<:"
                        and not (
                            spliced[i : i + 3] == "<::" and spliced[i + 3 : i + 4] not in (":", ">")
                        )
                    )
                    or (two == "??" and i + 2 < m and spliced[i + 2] in "=<>()/!'\"-")
                ):
                    return None
                if ch in "{([":
                    bstack.append((ch, tuple(cond_stack)))
                elif ch in "})]":
                    if not bstack or bstack[-1] != (matching[ch], tuple(cond_stack)):
                        return None
                    bstack.pop()
                i += 1

    if bstack or cond_stack:
        return None
    return _SourceAnalysis("".join(masked_raw), "".join(lit_raw), last_inc_end, tuple(directives))


def _check_preprocessor_gates(
    pre_raw: str,
    pre_ana: _SourceAnalysis,
    post_raw: str,
    post_ana: _SourceAnalysis,
    pre_del: set[int],
    post_add: set[int],
    *,
    pre_scan: _StructureResult,
    post_scan: _StructureResult,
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

    def _post_inc_pp(ana: _SourceAnalysis) -> list[_DirectiveInfo]:
        return [
            d
            for d in ana.directives
            if d.kw and d.end_raw > ana.last_include_end_raw and d.kw not in _COND_DIRECTIVES
        ]

    pre_pp = _post_inc_pp(pre_ana)
    post_pp = _post_inc_pp(post_ana)
    if (
        [(d.kw, d.norm_body) for d in pre_pp] != [(d.kw, d.norm_body) for d in post_pp]
        or any(any(d.start_line <= ln <= d.end_line for ln in pre_del) for d in pre_pp)
        or any(any(d.start_line <= ln <= d.end_line for ln in post_add) for d in post_pp)
    ):
        return "native_preprocessor_changed"

    pre_all_b = sorted(d.start_line for d in (*pre_c, *pre_pp))
    post_all_b = sorted(d.start_line for d in (*post_c, *post_pp))
    if (pre_all_b or post_all_b) and pre_scan is not None and post_scan is not None:
        common_fhdrs = {fhdr for _, _, _, fhdr in pre_scan.func_spans} & {
            fhdr for _, _, _, fhdr in post_scan.func_spans
        }
        common_skeys = {s[2:7] for s in pre_scan.stmts} & {s[2:7] for s in post_scan.stmts}
        common_tks = set(pre_scan.type_members) & set(post_scan.type_members)

        def _reg_sig(b: list[int], sc: _StructureResult) -> tuple[object, ...]:
            return (
                Counter(
                    (bisect.bisect_right(b, flo), fh)
                    for flo, _, _, fh in sc.func_spans
                    if fh in common_fhdrs
                ),
                Counter(
                    (bisect.bisect_right(b, s.start_line), s[2:7])
                    for s in sc.stmts
                    if s[2:7] in common_skeys
                ),
                {
                    tk: Counter(
                        bisect.bisect_right(b, int(mt[1]))
                        for mt, _ in sc.type_members[tk]
                        if mt and mt[0] == "__type_span_line__"
                    )
                    for tk in common_tks
                },
            )

        if _reg_sig(pre_all_b, pre_scan) != _reg_sig(post_all_b, post_scan):
            return "native_preprocessor_changed"
        pre_cond_b = [d.start_line for d in pre_c]
        post_cond_b = [d.start_line for d in post_c]
        if pre_cond_b or post_cond_b:
            pre_ml = pre_ana.masked_code.splitlines()
            post_ml = post_ana.masked_code.splitlines()
            pre_del_regs = {
                bisect.bisect_right(pre_cond_b, ln)
                for ln in pre_del
                if 1 <= ln <= len(pre_ml) and pre_ml[ln - 1].strip()
            }
            post_add_regs = {
                bisect.bisect_right(post_cond_b, ln)
                for ln in post_add
                if 1 <= ln <= len(post_ml) and post_ml[ln - 1].strip()
            }
            if pre_del_regs and post_add_regs and pre_del_regs != post_add_regs:
                return "native_preprocessor_changed"
            pre_del_by_txt: dict[str, set[int]] = {}
            for ln in pre_del:
                if 1 <= ln <= len(pre_ml) and len(st_s := pre_ml[ln - 1].strip()) > 2:
                    pre_del_by_txt.setdefault(st_s, set()).add(bisect.bisect_right(pre_cond_b, ln))
            for ln in post_add:
                if 1 <= ln <= len(post_ml) and (st_p := post_ml[ln - 1].strip()) in pre_del_by_txt:
                    if bisect.bisect_right(post_cond_b, ln) not in pre_del_by_txt[st_p]:
                        return "native_preprocessor_changed"
            if len(pre_del_regs | post_add_regs) >= 2:
                reg_tok_re = re.compile(r"[A-Za-z_]\w*|[+*%/&|^~<>!=]+")
                pre_reg_ids: dict[int, Counter[str]] = {}
                post_reg_ids: dict[int, Counter[str]] = {}
                for idx_l, ltxt in enumerate(pre_ml, start=1):
                    r_i = bisect.bisect_right(pre_cond_b, idx_l)
                    pre_reg_ids.setdefault(r_i, Counter()).update(reg_tok_re.findall(ltxt))
                for idx_l, ltxt in enumerate(post_ml, start=1):
                    r_i = bisect.bisect_right(post_cond_b, idx_l)
                    post_reg_ids.setdefault(r_i, Counter()).update(reg_tok_re.findall(ltxt))
                all_r = sorted(set(pre_reg_ids) | set(post_reg_ids))
                lost_by_r = {
                    r: set(pre_reg_ids.get(r, Counter()) - post_reg_ids.get(r, Counter()))
                    for r in all_r
                }
                gained_by_r = {
                    r: set(post_reg_ids.get(r, Counter()) - pre_reg_ids.get(r, Counter()))
                    for r in all_r
                }
                if any(
                    (lost_by_r[r1] & gained_by_r[r2]) for r1 in all_r for r2 in all_r if r1 != r2
                ):
                    return "native_preprocessor_changed"
                fn_chg_regs: dict[str, set[int]] = {}
                for sc_p, chg_p, c_bounds, ml_p in (
                    (pre_scan, pre_del, pre_cond_b, pre_ml),
                    (post_scan, post_add, post_cond_b, post_ml),
                ):
                    for flo_p, _fbo_p, fhi_p, fhdr_p in sc_p.func_spans:
                        f_key = fhdr_p.split(" @@ ", 1)[0]
                        f_regs = {
                            bisect.bisect_right(c_bounds, ln_p)
                            for ln_p in chg_p
                            if flo_p <= ln_p <= fhi_p
                            and 1 <= ln_p <= len(ml_p)
                            and ml_p[ln_p - 1].strip()
                        }
                        if f_regs:
                            fn_chg_regs.setdefault(f_key, set()).update(f_regs)
                if any(len(rs_f) >= 2 for rs_f in fn_chg_regs.values()):
                    return "native_preprocessor_changed"
    return None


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


def _match_type_header(header: str) -> Optional[tuple[str, bool, str]]:
    s = _strip_paren_keywords(
        _strip_leading_templates(_ACCESS_PREFIX_RE.sub("", header.strip())), _ALIGNAS_KW_RE
    )
    if (m := _TYPE_BODY_HEADER_RE.match(s)) is None:
        return None
    raw_h = re.sub(r"\bfinal\b", " ", re.split(r"(?<!:):(?!:)", m.group(1), maxsplit=1)[0]).strip()
    head = raw_h
    while (nxt := re.sub(r"<[^<>]*>", "", head)) != head:
        head = nxt
    if "<" in head or ">" in head:
        return None
    ids = _IDENT_TOKEN_RE.findall(head)
    if len(ids) > 1:
        return None
    tbase = ids[0] if ids else ""
    tkey = re.sub(r"\s+", "", raw_h) if tbase else ""
    return tbase, bool(re.match(r"^typedef\b", s)), tkey


def _split_top_level_paren(text: str) -> Optional[tuple[str, str, str]]:
    angle = 0
    for i, ch in enumerate(text):
        if ch in "<>":
            angle = max(0, angle + (1 if ch == "<" else -1))
        elif ch == "(" and angle == 0:
            end_p = _find_balanced(text, i, "(", ")")
            if end_p < 0:
                return None
            return (text[:i].strip(), text[i + 1 : end_p - 1].strip(), text[end_p:].strip())
    return None


def _split_top_level_commas(text: str) -> list[str]:
    cuts = [-1, *(i for i, ch in _iter_depth0(text) if ch == ","), len(text)]
    return [text[cuts[k] + 1 : cuts[k + 1]].strip() for k in range(len(cuts) - 1)]


_CVR_QUAL_TOKS = frozenset(
    "const __const __const__ volatile __volatile __volatile__ restrict __restrict "
    "__restrict__ _Nullable _Nonnull _Null_unspecified __nullable __nonnull".split()
)


_SAFE_EXT_PARAM_HEAD_KWS = frozenset(
    "void bool char short int long float double signed unsigned "
    "struct class union enum typename wchar_t char8_t char16_t char32_t".split()
)
_DECL_PURE_TYPE_KWS = _SAFE_EXT_PARAM_HEAD_KWS | frozenset(
    "auto const volatile constexpr consteval constinit static extern inline virtual explicit friend".split()
)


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
    if re.match(r"^(?:extern\s+)?template\s+(?!<)", decl):
        return False, False
    decl = _strip_leading_templates(decl)
    if (
        decl.startswith("<")
        or (decl.startswith("[") and not decl.startswith("[["))
        or "{" in decl
        or "}" in decl
        or _find_top_level_assign(decl) >= 0
    ):
        return False, False
    decl = _strip_paren_keywords(decl, _SPEC_PAREN_KW_RE)
    decl = _ARRAY_RET_DECL_RE.sub(
        r"\1", _OPERATOR_ANGLE_RE.sub("op_c", _OPERATOR_CALL_RE.sub("op_f", decl))
    )
    if (parts := _split_top_level_paren(decl)) is None:
        return False, False
    pre_p, inner_p, post_p = parts
    if not pre_p or "(" in pre_p or ")" in pre_p or post_p.startswith("("):
        return False, False
    pre_chk = re.sub(
        r"\[\[[^\]]*\]\]",
        " ",
        re.sub(
            r"\boperator\s*(?:new\s*\[\s*\]|delete\s*\[\s*\]|new|delete|\(\s*\)|\[\s*\]|[^\w\s]+)",
            " op_fn ",
            pre_p,
        ),
    )
    if re.search(r"[\[\]+\-/%|^!?.,;]", pre_chk):
        return False, False
    if "namespace" in _IDENT_TOKEN_RE.findall(pre_p):
        return False, False

    bare = _CTOR_SPEC_RE.sub(" ", pre_p).strip()
    is_cdtor = bool(
        scope_kind == "type"
        and enclosing_type
        and bare in (enclosing_type, f"~{enclosing_type}", f"compl {enclosing_type}")
    )
    if not is_cdtor and "::" in bare:
        bare_nt = bare
        while "<" in bare_nt:
            nxt = re.sub(r"<[^<>]*>", "", bare_nt)
            if nxt == bare_nt:
                break
            bare_nt = nxt
        segs = [s.strip() for s in bare_nt.split("::") if s.strip()]
        cls_b = segs[-2].split("<", 1)[0].strip() if len(segs) >= 2 else ""
        is_cdtor = bool(cls_b and segs[-1] in (cls_b, f"~{cls_b}", f"compl {cls_b}"))

    if is_definition and is_cdtor and ":" in post_p:
        qp, ip = post_p.split(":", 1)
        if (qp.strip() and not _FUNC_QUAL_TAIL_RE.match(qp.strip())) or not ip.rstrip().endswith(
            ")"
        ):
            return False, False
    elif not _FUNC_QUAL_TAIL_RE.match(post_p):
        return False, False

    if scope_kind == "type" and ("[" in decl or "]" in decl):
        return False, False
    if scope_kind == "type" and not is_cdtor and not re.search(r"\boperator\b", bare):
        bare_no_t = bare
        while "<" in bare_no_t:
            nxt_b = re.sub(r"<[^<>]*>", "", bare_no_t)
            if nxt_b == bare_no_t:
                break
            bare_no_t = nxt_b
        bare_ws = re.sub(
            r"\b(?:const|volatile|constexpr|consteval|static|inline|class|struct|union|enum|typename)\b",
            " ",
            bare_no_t,
        )
        bare_ws = _CUDA_DEVICE_SPEC_RE.sub(" ", bare_ws)
        entities = [e for e in bare_ws.replace("*", " * ").replace("&", " & ").split() if e]
        non_ptr = [e for e in entities if e not in ("*", "&")]
        if len(non_ptr) < 2 and not (len(non_ptr) == 1 and len(entities) >= 2):
            return False, False
        if all(t in _DECL_PURE_TYPE_KWS for t in _IDENT_TOKEN_RE.findall(bare_ws)):
            return False, False

    if not is_cdtor and "::" not in bare and not re.search(r"\boperator\b", bare):
        toks = _IDENT_TOKEN_RE.findall(bare)
        if len(toks) < 2 and not (toks and ("*" in bare or "&" in bare)):
            return False, False

    if not is_definition:
        if scope_kind == "ns":
            return inner_p.strip() in ("", "void") and not re.match(
                r"^\s*(?:static|inline)\b", decl
            ), False
        for rp in _split_top_level_commas(inner_p) if (inner_p and inner_p != "void") else ():
            if rp != "...":
                lhs = rp.split("=", 1)[0].strip()
                if not lhs or "=" in rp or any(c in lhs for c in ("(", "{", '"', "'")):
                    return False, False
                if scope_kind == "type":
                    if (
                        lhs.startswith("*")
                        or lhs.startswith("&")
                        or "::*" in re.sub(r"\s+", "", lhs)
                    ):
                        return False, False
                    ptoks = [t for t in _IDENT_TOKEN_RE.findall(lhs) if t not in _CVR_QUAL_TOKS]
                    if not ptoks or (len(ptoks) == 1 and ptoks[0] not in _DECL_PURE_TYPE_KWS):
                        return False, False
    return True, is_cdtor


def _classify_stmt(
    scope_kind: str, enclosing_type: str, stmt: str
) -> tuple[Optional[str], Optional[bool]]:
    if stmt.startswith("__unrecognized_block__ "):
        return "unrecognized_or_registration_block", None
    if stmt.startswith("__enum_def__ "):
        return "enum_enumerator_changed", None
    if _REGISTRATION_OR_CTOR_RE.search(stmt):
        return "registration_or_attribute", None
    if re.search(r"\bthread_local\b", stmt):
        return "thread_local_state", None
    if stmt.startswith(("__type_instance__ ", "__constexpr_type_instance__ ")):
        is_ce_tag = stmt.startswith("__constexpr_type_instance__ ")
        tail = stmt.split(" ", 1)[1]
        if scope_kind == "ns":
            return (None if (is_ce_tag or _is_ce(tail)) else "top_level_variable_definition"), None
        if re.search(r"\bstatic\b", tail):
            return (None if (is_ce_tag or _is_ce(tail)) else "in_class_static_initializer"), None
        return None, bool(_find_top_level_assign(tail) >= 0 or "{" in tail)

    cm = _ACCESS_PREFIX_RE.sub("", stmt).strip() if scope_kind == "type" else stmt
    if not cm:
        return None, None
    has_eq_or_brace = _find_top_level_assign(cm) >= 0 or "{" in cm
    if re.match(r"^friend\b", cm):
        return ("in_class_macro_or_ambiguous_decl" if has_eq_or_brace else None), None
    if scope_kind == "ns" and re.search(r'\bextern\s*"', cm):
        return "extern_linkage_changed", None
    if scope_kind == "type" and re.search(r"\bstatic\b", cm) and re.search(r"\binline\b", cm):
        if not _is_ce(cm):
            return "in_class_static_initializer", None
    is_fn, _ = _is_strict_function_signature(cm, scope_kind, enclosing_type, False)
    is_ext_decl = False
    if scope_kind == "ns" and re.match(r"^\s*extern\b", cm) and not has_eq_or_brace:
        if "(" not in cm:
            is_ext_decl = True
        elif cm.endswith(")") and cm.count("(") == 1:
            ext_in = cm[cm.find("(") + 1 : -1].strip()
            is_ext_decl = ext_in in ("", "void", "...") or all(
                p.strip() == "..."
                or (
                    bool(re.fullmatch(r"[\w\s:*&]+", p))
                    and bool(
                        pt := [t for t in _IDENT_TOKEN_RE.findall(p) if t not in _CVR_QUAL_TOKS]
                    )
                    and pt[0] in _SAFE_EXT_PARAM_HEAD_KWS
                )
                for p in _split_top_level_commas(ext_in)
            )
    if (_SAFE_NS_STMT_RE.match(cm) and "{" not in cm) or is_ext_decl or is_fn:
        return None, None
    if _is_ce(cm):
        return None, None
    if scope_kind == "type":
        if re.search(r"\bstatic\b", cm):
            bad = has_eq_or_brace or "(" in cm or bool(re.search(r"\binline\b", cm))
            return ("in_class_static_initializer" if bad else None), None
        return None, has_eq_or_brace
    return (
        "top_level_dynamic_initializer"
        if (has_eq_or_brace or "(" in cm)
        else "top_level_variable_or_macro"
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
    unsafe_block_lines: set[int]
    extern_lines: set[int]
    extern_func_sigs: list[tuple[str, ...]]
    stmts: list[_ScannedStmt]
    func_spans: list[tuple[int, int, int, str]]
    type_members: dict[tuple[str, ...], list[tuple[tuple[str, ...], bool]]]
    func_body_raw_spans: list[tuple[int, int]] = []
    type_body_spans: list[tuple[tuple[str, ...], str, int, int, int, int]] = []


_FORBIDDEN_POD_MEMBER_TOKS = frozenset(
    "= { } ( ) : ; static friend virtual explicit inline constexpr consteval constinit extern "
    "typedef using template operator mutable thread_local __attribute__ __declspec asm __asm __asm__ [[ ]]".split()
)


def _pod_member_type_sig(
    raw_toks: tuple[str, ...],
    defined_macros: set[str],
    weak_hooks: set[str],
    allowed_dim_ids: set[str] | None = None,
) -> Optional[tuple[tuple[str, ...], str]]:
    toks = raw_toks
    while toks[1:2] == (":",) and toks[0] in ("public", "private", "protected"):
        toks = toks[2:]
    while toks[:2] == ("alignas", "("):
        dp, end_a = 0, -1
        for k_a in range(1, len(toks)):
            if toks[k_a] in ("{", "}", ";", "="):
                return None
            dp += (toks[k_a] == "(") - (toks[k_a] == ")")
            if dp == 0:
                end_a = k_a
                break
        if end_a <= 2 or not all(re.fullmatch(r"\d+", t_a) for t_a in toks[2:end_a]):
            return None
        toks = toks[end_a + 1 :]
    if (
        len(toks) < 2
        or (set(toks) & _FORBIDDEN_POD_MEMBER_TOKS)
        or (defined_macros and (set(toks) & defined_macros))
        or (weak_hooks and (set(toks) & weak_hooks))
    ):
        return None
    sq, ang, first_br = 0, 0, len(toks)
    for idx_m, tk_m in enumerate(toks):
        if tk_m == "[":
            first_br = min(first_br, idx_m) if sq == 0 else first_br
            sq += 1
        elif tk_m == "]":
            sq -= 1
            if sq < 0:
                return None
        elif sq == 0 and tk_m in ("<", ">"):
            ang = (ang + 1) if tk_m == "<" else max(0, ang - 1)
    if (
        sq != 0
        or ang != 0
        or not (
            toks[-1] == "]"
            or (_IDENT_TOKEN_RE.fullmatch(toks[-1]) and toks[-1] not in _DECL_PURE_TYPE_KWS)
        )
    ):
        return None
    for dim_t in toks[first_br:]:
        if dim_t not in (
            "[",
            "]",
            "+",
            "-",
            "*",
            "/",
            "%",
            "<<",
            ">>",
            "&",
            "|",
            "^",
            "(",
            ")",
        ) and not re.fullmatch(r"\d+[uUlL]*", dim_t):
            if not (
                _IDENT_TOKEN_RE.fullmatch(dim_t)
                and (allowed_dim_ids is None or dim_t in allowed_dim_ids)
            ):
                return None
    head = toks[:first_br]
    if len(head) < 2 or not _IDENT_TOKEN_RE.fullmatch(head[-1]):
        return None
    bt = tuple(t for t in head[:-1] if t not in _CVR_QUAL_TOKS)
    return (bt, head[-1]) if bt else None


def _scan_cpp_structure(
    masked_source: str,
    lit_src: str,
    cond_dir_lines: frozenset[int] = frozenset(),
    cond_intervals: tuple[tuple[int, int], ...] = (),
) -> _StructureResult:
    """Single-pass structural scanner over masked source with raw-aligned literal spans."""
    lines = masked_source.splitlines(keepends=True)
    unsafe_lns: set[int] = set()
    ext_lns: set[int] = set()
    ext_fsigs: list[tuple[str, ...]] = []
    stmts: list[_ScannedStmt] = []
    fspans: list[tuple[int, int, int, str]] = []
    fbody_raw: list[tuple[int, int]] = []
    tbody_spans: list[tuple[tuple[str, ...], str, int, int, int, int]] = []
    tmembers: dict[tuple[str, ...], list[tuple[tuple[str, ...], bool]]] = {}
    loc = [ln_i for ln_i, txt in enumerate(lines, start=1) for _ in txt]
    if not loc:
        return _StructureResult(
            unsafe_lns, ext_lns, ext_fsigs, stmts, fspans, tmembers, fbody_raw, tbody_spans
        )

    clean = _TRTLLM_NS_MACRO_RE.sub(lambda m: " " * len(m.group(0)), masked_source)
    n_clean = len(clean)
    stack: list[tuple[str, str, int, str, int]] = []
    func_open_idx: list[int] = []
    type_open_idx: list[tuple[int, str]] = []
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

    def _strip_access_toks(toks: tuple[str, ...]) -> tuple[str, ...]:
        while toks[1:2] == (":",) and toks[0] in ("public", "private", "protected"):
            toks = toks[2:]
        return toks

    def _reset(pos: int) -> None:
        nonlocal st, ck, cce, ctk
        if cond_intervals and st < pos:
            nw_r = _nonws(st, pos)
            if nw_r < pos:
                st_ln, cur_ln = loc[min(nw_r, n_clean - 1)], loc[min(max(0, pos - 1), n_clean - 1)]
                if any(lo_i <= cur_ln < hi_i and st_ln < lo_i for lo_i, hi_i in cond_intervals):
                    return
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
            if pk in ("func", "enum", "expr_brace", "cond_hdr_brace", "inner"):
                stack.append(("func" if pk == "func" else "inner", "", ln, "", 0))
                continue
            hdr_nw = _nonws(st, idx + 1)
            hdr_ln = loc[min(hdr_nw, n_clean - 1)]
            if cond_dir_lines and any(dl in cond_dir_lines for dl in range(hdr_ln, ln + 1)):
                stack.append(("cond_hdr_brace", "", hdr_ln, "", 0))
                continue
            if hdr_nw < idx and clean[hdr_nw] == "{" and not _ends_in_named_scope_header(idx):
                stack.append(("expr_brace", "", hdr_ln, "", 0))
                continue
            hdr = clean[st:idx].strip()
            if pk == "ns" and "(" not in hdr and _NAMESPACE_OR_EXTERN_RE.search(hdr):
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
                stack.append((ek, hdr, ln, f"{st}:{idx}", int(_is_ce(hdr))))
                _reset(idx + 1)
            elif (th := _match_type_header(hdr)) is not None:
                tn, has_td, tkey = th
                anon_n += 0 if tn else 1
                lbl = f"type:{tkey}" if tkey else f"type:<anon#{anon_n}>"
                tmembers.setdefault((*_spath(), lbl), [])
                if tn and ":" in hdr:
                    base_part = re.split(r"(?<!:):(?!:)", hdr, maxsplit=1)
                    if len(base_part) == 2:
                        base_ids = tuple(
                            b_id
                            for b_id in _IDENT_TOKEN_RE.findall(base_part[1])
                            if b_id
                            not in (
                                "public",
                                "protected",
                                "private",
                                "virtual",
                                "typename",
                                "class",
                                "struct",
                            )
                        )
                        if base_ids:
                            stmts.append(
                                _ScannedStmt(
                                    hdr_ln,
                                    ln,
                                    pk,
                                    ptn,
                                    _spath(),
                                    f"using __cbts_base_of_{tn} = void",
                                    (tn, *base_ids),
                                    None,
                                )
                            )
                stack.append(("type", tn, ln, lbl, int(has_td or _is_ce(hdr))))
                type_open_idx.append((idx, re.sub(r"\s+", " ", hdr).strip()))
                _reset(idx + 1)
            elif (fn_chk := _is_strict_function_signature(hdr, pk, ptn, True))[0]:
                nw_h = _nonws(st, idx)
                htoks = tuple(
                    m.group(0)
                    for m in _CPP_LEX_TOKEN_RE.finditer(re.sub(r"\\\r?\n", "", lit_src[nw_h:idx]))
                )
                if re.search(r'\bextern\s*"', hdr) or 'extern:"C"' in _spath():
                    ext_fsigs.append((*_spath(), *_strip_access_toks(htoks)))
                norm_hdr = re.sub(r"\s+", " ", hdr).strip()
                sig_lit = " ".join(_strip_access_toks(htoks))
                sp_tag = "/".join(_spath())
                if any("<anon#" in s for s in _spath()):
                    norm_hdr = f"__anon_ns__ {norm_hdr}"
                if fn_chk[1]:
                    norm_hdr = f"__cdtor_def__ {norm_hdr}"
                if pk == "type" and "__anon_ns__ " not in norm_hdr:
                    norm_hdr = f"__in_class_method__ {norm_hdr}"
                norm_hdr = f"{norm_hdr} @@ {sp_tag} @@ {sig_lit}"
                stack.append(("func", norm_hdr, ln, "", hdr_ln))
                func_open_idx.append(idx)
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
                pk_f = _nonws(idx + 1, n_clean)
                if pk_f < n_clean and clean[pk_f] in "(.->,[=":
                    func_open_idx.pop() if func_open_idx else None
                    unsafe_lns.update(range(c_flg or o_ln, end_ln + 1))
                    if ck not in _CLOSED_TYPE_KINDS:
                        ck = "expr_brace"
                else:
                    fspans.append((c_flg or o_ln, o_ln, end_ln, c_hdr))
                    fbody_raw.append((func_open_idx.pop() if func_open_idx else 0, idx))
                    _reset(idx + 1)
            elif c_k == "ns":
                if c_flg:
                    ext_lns.add(end_ln)
                _reset(idx + 1)
            elif c_k in ("type", "enum", "typedef_enum"):
                if c_k == "type":
                    t_oi, t_nh = type_open_idx.pop() if type_open_idx else (0, "")
                    tmembers.setdefault((*_spath(), c_lbl), []).append(
                        (("__type_span_line__", str(o_ln)), False)
                    )
                    tbody_spans.append(((*_spath(), c_lbl), t_nh, t_oi, idx, o_ln, end_ln))
                else:
                    eb_lo = int(c_lbl.split(":", 1)[1]) + 1 if ":" in c_lbl else st
                    _emit(
                        int(c_lbl.split(":", 1)[0]) if ":" in c_lbl else st,
                        idx,
                        ok,
                        otn,
                        f"__enum_def__ {c_hdr} {{ {clean[eb_lo:idx].strip()} }}",
                        o_ln,
                    )
                ctk = (*_spath(), c_lbl) if c_k == "type" else None
                ck = ("typedef_type" if c_flg else "type") if c_k == "type" else c_k
                cce, st = bool(c_flg), idx + 1
            elif c_k == "cond_hdr_brace":
                unsafe_lns.update(range(o_ln, end_ln + 1))
                blk = f"__unrecognized_block__ {clean[st : idx + 1].strip()}"
                stmts.append(
                    _ScannedStmt(
                        o_ln,
                        end_ln,
                        ok,
                        otn,
                        _spath(),
                        blk,
                        tuple(_IDENT_TOKEN_RE.findall(clean[st : idx + 1])),
                        "cond_split_stmt",
                    )
                )
                _reset(idx + 1)
            elif c_k == "expr_brace":
                pk = _nonws(idx + 1, n_clean)
                if pk < n_clean and clean[pk] in ";(,.{":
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
            s_nw = _nonws(st, idx + 1)
            s_lo, s_hi = loc[min(s_nw, n_clean - 1)], loc[idx]
            if cond_dir_lines and any(dl in cond_dir_lines for dl in range(s_lo, s_hi + 1)):
                unsafe_lns.update(range(s_lo, s_hi + 1))
                c_ids = tuple(_IDENT_TOKEN_RE.findall(clean[st : idx + 1]))
                stmts.append(
                    _ScannedStmt(
                        s_lo,
                        s_hi,
                        sk,
                        stn,
                        _spath(),
                        f"__unrecognized_stmt__ {clean[st:idx].strip()}",
                        c_ids,
                        "cond_split_stmt",
                    )
                )
                _reset(idx + 1)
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
                    if mdef is not None:
                        pm = tmembers.get(ctk or (), ())
                        nt = tuple(t for mt, _ in pm for t in (*mt, ";"))
                        has_d = mdef or any(hd for _, hd in pm)
                        tmembers.setdefault(_spath(), []).append(
                            (("__inline_type__", *nt, *dtoks), has_d)
                        )
                elif raw and pure_td and ctk is not None and ctk[-1]:
                    base_tn = ctk[-1].removeprefix("type:")
                    pm_td = [
                        t
                        for mt, _ in tmembers.get(ctk, ())
                        if not (mt and mt[0] == "__type_span_line__")
                        for t in mt
                        if _IDENT_TOKEN_RE.fullmatch(t)
                    ]
                    for al_t in _IDENT_TOKEN_RE.findall(raw):
                        stmts.append(
                            _ScannedStmt(
                                loc[st],
                                loc[idx],
                                sk,
                                stn,
                                _spath(),
                                f"using __cbts_base_of_{al_t} = void",
                                (al_t, base_tn, *pm_td),
                                None,
                            )
                        )
                elif not raw and sk == "type" and ctk is not None and "<anon#" in ctk[-1]:
                    pm_a = [
                        (mt, hd)
                        for mt, hd in tmembers.get(ctk, ())
                        if not (mt and mt[0] == "__type_span_line__")
                    ]
                    nt_a = tuple(t for mt, _ in pm_a for t in (*mt, ";"))
                    has_da = any(hd for _, hd in pm_a)
                    tmembers.setdefault(_spath(), []).append(
                        (("__anon_inline_type__", *nt_a), has_da)
                    )
            elif raw:
                mtoks, mdef = _emit(st, idx - 1, sk, stn, raw)
                if mdef is not None:
                    tmembers.setdefault(_spath(), []).append((_strip_access_toks(mtoks), mdef))
            _reset(idx + 1)

    sk, stn = _scope()
    if sk in ("ns", "type") and st < n_clean:
        rem = clean[st:].strip()
        if rem and not _ACCESS_PREFIX_RE.fullmatch(rem + " "):
            _emit(st, n_clean - 1, sk, stn, rem)

    return _StructureResult(
        unsafe_lns, ext_lns, ext_fsigs, stmts, fspans, tmembers, fbody_raw, tbody_spans
    )


_TU_HOST_INLINE_RE = re.compile(
    r"\b(?:inline|__forceinline__|__inline__|__inline|constexpr|consteval|__in_class_method__)\b|^\s*(?:__\w+__\s+)*template\s*<"
)
_CUDA_DEVICE_SPEC_RE = re.compile(r"\b__(?:device|global)__\b")
_TRUSTED_SYS_INC_RE = re.compile(
    r"^(?:(?:experimental/|bits/)?[a-z][a-z0-9_]*|"
    r"(?:assert|complex|ctype|errno|fenv|float|inttypes|iso646|limits|locale|math|setjmp|signal|"
    r"stdalign|stdarg|stdatomic|stdbool|stddef|stdint|stdio|stdlib|stdnoreturn|string|tgmath|"
    r"threads|time|uchar|wchar|wctype|unistd|dlfcn|pthread|fcntl|dirent|poll|sched|semaphore|"
    r"strings|endian|byteswap|alloca|malloc|link|elf|execinfo|omp|mpi|nccl|Python|"
    r"[A-Za-z0-9_]*intrin|arm_(?:neon|fp16|bf16|sve)|cpuid|cxxabi|mma|cuComplex|library_types|"
    r"vector_types|driver_types|host_defines|device_launch_parameters|math_constants)\.h|"
    r"(?:cuda|cudnn|cublas|curand|cusolver|cusparse|cufft|cooperative_groups|nv|NvInfer)[A-Za-z0-9_./-]*|"
    r"(?:cub|thrust|cutlass|cute|torch|ATen|c10|pybind11|nanobind|gtest|gmock|sys|linux|arpa|netinet)/.+)$"
)


def _is_potentially_host_fn(fhdr: str, defined_macros: frozenset[str] = frozenset()) -> bool:
    fhdr_head = fhdr.split(" @@ ", 1)[0]
    if not _CUDA_DEVICE_SPEC_RE.search(fhdr) or re.search(r"\b__host__\b", fhdr_head):
        return True
    if re.search(r"\b__global__\b", fhdr_head):
        return False
    raw_h = re.sub(r"^(?:__\w+__\s+)*", "", fhdr_head.lstrip())
    post_t = _strip_leading_templates(raw_h)
    tmpl_ids = set(_IDENT_TOKEN_RE.findall(raw_h[: len(raw_h) - len(post_t)]))
    spec_h = _strip_paren_keywords(post_t, _SPEC_PAREN_KW_RE).split("(", 1)[0]
    while (nxt_h := re.sub(r"<[^<>]*>", " ", spec_h)) != spec_h:
        spec_h = nxt_h
    return any(
        t in defined_macros or (t.isupper() and t not in tmpl_ids)
        for t in _IDENT_TOKEN_RE.findall(spec_h)[:-1]
    )


_PRIM_DECL_TOKENS = frozenset(
    {
        "auto",
        "bool",
        "char",
        "class",
        "const",
        "double",
        "float",
        "inline",
        "int",
        "int16_t",
        "int32_t",
        "int64_t",
        "int8_t",
        "long",
        "namespace",
        "noexcept",
        "nullptr",
        "short",
        "signed",
        "size_t",
        "ssize_t",
        "static",
        "std",
        "struct",
        "typename",
        "uint16_t",
        "uint32_t",
        "uint64_t",
        "uint8_t",
        "uintptr_t",
        "unsigned",
        "void",
        "volatile",
    }
)


_HDR_REG_BLOCK_RE = re.compile(
    r"\b(?:TORCH_LIBRARY(?:_IMPL|_FRAGMENT)?|TRTLLM_MV2_LIBRARY(?:_IMPL|_FRAGMENT)?|TorchLibraryInit|"
    r"PYBIND11_(?:EMBEDDED_)?MODULE|NB_MODULE|REGISTER_[A-Z0-9_]*)\b"
    r"|(?:__attribute__\s*\(\([^)]*|\[\[[^\]]*)\b(?:__)?(?:constructor|destructor|init_priority)(?:__)?\b"
)


def _collect_scan_couplings(
    sc: _StructureResult,
    masked_code: str,
    directives: Sequence[_DirectiveInfo] = (),
    *,
    filter_prim: bool = False,
) -> tuple[set[str], dict[str, set[str]], list[tuple[str, str]], bool]:
    seeds: set[str] = set()
    edges: dict[str, set[str]] = {}
    mdefs: list[tuple[str, str]] = []
    has_reg = bool(
        (not filter_prim and sc.unsafe_block_lines) or _HDR_REG_BLOCK_RE.search(masked_code)
    )
    mls = masked_code.splitlines() if masked_code else []
    if not filter_prim:
        for uln in sc.unsafe_block_lines:
            if 1 <= uln <= len(mls):
                seeds.update(
                    m.group(1) for m in re.finditer(r"(?<!\.)\b([A-Za-z_]\w*)\s*\(", mls[uln - 1])
                )
                seeds.update(
                    m.group(1)
                    for m in re.finditer(
                        r"\bTorchLibraryInit\s*\([^)]*&\s*([A-Za-z_]\w*)", mls[uln - 1]
                    )
                )
    if has_reg and masked_code:
        if filter_prim or not sc.unsafe_block_lines:
            seeds.update(
                m.group(1) for m in re.finditer(r"(?<!\.)\b([A-Za-z_]\w*)\s*\(", masked_code)
            )
        seeds.update(
            m.group(1)
            for m in re.finditer(r"\bTorchLibraryInit\s*\([^)]*&\s*([A-Za-z_]\w*)", masked_code)
        )
    for s in sc.stmts:
        if s.unsafe_reason == "cond_split_stmt":
            seeds.update(
                t
                for t in s.lit_tokens
                if not filter_prim or (_IDENT_TOKEN_RE.fullmatch(t) and t not in _PRIM_DECL_TOKENS)
            )
        elif s.stmt.startswith("using __cbts_base_of_") and len(s.lit_tokens) >= 2:
            edges.setdefault(s.lit_tokens[0], set()).update(s.lit_tokens[1:])
        elif re.match(r"^\s*typedef\b", s.stmt) and len(s.lit_tokens) >= 3:
            edges.setdefault(s.lit_tokens[-1], set()).update(s.lit_tokens[1:-1])
        elif re.match(r"^\s*using\s+[A-Za-z_]\w*\s*=", s.stmt) and len(s.lit_tokens) >= 3:
            edges.setdefault(s.lit_tokens[1], set()).update(s.lit_tokens[2:])
        elif (
            not s.stmt.startswith(("__unrecognized_block__ ", "__enum_def__ "))
            and not re.match(r"^\s*(?:typedef\b|using\s+[A-Za-z_]\w*\s*=)", s.stmt)
            and not re.search(r"\b(?:constexpr|consteval)\b|=\s*(?:default|delete)\s*$", s.stmt)
        ):
            if (
                s.scope_kind == "type"
                and s.enclosing_type
                and (_find_top_level_assign(s.stmt) >= 0 or "{" in s.stmt)
            ):
                edges.setdefault(s.enclosing_type, set()).update(s.lit_tokens)
            if (
                not filter_prim
                and s.unsafe_reason is not None
                and not re.match(r"^\s*(?:extern\s+)?template\b", s.stmt)
            ) or (
                s.scope_kind == "ns"
                and not re.match(r"^\s*(?:extern|template|using)\b", s.stmt)
                and not re.match(r"^\s*(?:class|struct|union|enum)\s+[A-Za-z_][\w:]*\s*$", s.stmt)
                and (
                    _find_top_level_assign(s.stmt) >= 0
                    or "{" in s.stmt
                    or (
                        "(" not in s.stmt
                        and (not filter_prim or len(_IDENT_TOKEN_RE.findall(s.stmt)) >= 2)
                    )
                    or (filter_prim and s.unsafe_reason == "top_level_variable_or_macro")
                )
            ):
                if (
                    filter_prim
                    and s.unsafe_reason == "top_level_variable_or_macro"
                    and (
                        re.match(r"^\s*[A-Z][A-Z0-9_]*\s*\(", s.stmt)
                        or "->" in s.stmt
                        or re.search(
                            r"\(\s*(?:void\s*\)|\.\.\.|[A-Za-z_:][\w:<>]*\s*(?:const\b|[&*]+|\s+[A-Za-z_]\w*))",
                            s.stmt,
                        )
                    )
                ):
                    continue
                seeds.update(
                    t
                    for t in s.lit_tokens
                    if not filter_prim
                    or (_IDENT_TOKEN_RE.fullmatch(t) and t not in _PRIM_DECL_TOKENS)
                )
    for flo, _fbo, fhi, fhdr in sc.func_spans:
        if ft := _IDENT_TOKEN_RE.findall(fhdr.split("(", 1)[0]):
            edges.setdefault(ft[-1], set()).update(
                _IDENT_TOKEN_RE.findall("\n".join(mls[max(0, flo - 1) : fhi]))
            )
    for kd in directives:
        if kd.kw == "define" and (kdm := _DEFINE_HEAD_RE.match(kd.norm_body)):
            mnm, mbody = kdm.group(1), kdm.group(3)
            mdefs.append((mnm, mbody))
            edges.setdefault(mnm, set()).update(_IDENT_TOKEN_RE.findall(mbody))
    return seeds, edges, mdefs, has_reg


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
    pre_raw: str = "",
    post_raw: str = "",
    pre_directives: Sequence[_DirectiveInfo] = (),
    post_directives: Sequence[_DirectiveInfo] = (),
    defined_macros: frozenset[str] = frozenset(),
    extra_has_reg_block: bool = False,
    extra_reg_callees: frozenset[str] = frozenset(),
    extra_fn_body_map: Optional[Mapping[str, set[str]]] = None,
    has_unverified_inc: bool = False,
) -> Optional[str]:
    for line in raw_diff.splitlines():
        if line.startswith(("+", "-")) and not line.startswith(("+++", "---")):
            body = line[1:]
            if _REGISTRATION_OR_CTOR_RE.search(body) or _ASM_ELF_DIRECTIVE_RE.search(body):
                return "registration_or_attribute"
            for tok in _IDENT_TOKEN_RE.findall(body) if weak_hooks else ():
                if tok in weak_hooks:
                    return f"weak_symbol_override:{tok}"
    asm_or_attr_seeds: set[str] = set()
    for m_txt, l_txt, r_txt, chg_lns in (
        (pre_masked, pre_lit, pre_raw, pre_del),
        (post_masked, post_lit, post_raw, post_add),
    ):
        sp_chars: list[str] = []
        sp_map: list[int] = []
        k_m, n_m = 0, len(m_txt)
        while k_m < n_m:
            if r_txt and r_txt[k_m : k_m + 3] == "\\\r\n":
                k_m += 3
            elif r_txt and r_txt[k_m : k_m + 2] == "\\\n":
                k_m += 2
            else:
                sp_chars.append(m_txt[k_m])
                sp_map.append(k_m)
                k_m += 1
        sp_m = "".join(sp_chars)
        if _REGISTRATION_OR_CTOR_RE.search(sp_m) and not _REGISTRATION_OR_CTOR_RE.search(m_txt):
            return "registration_or_attribute"
        for m_at in re.finditer(r"\[\s*\[", sp_m):
            idx_s = m_at.start()
            end_s = _find_balanced(sp_m, idx_s, "[", "]")
            if end_s < 0 or idx_s >= len(sp_map):
                continue
            if re.search(
                r"\b(?:__)?(?:constructor|destructor|weak|alias|ifunc|section|init_priority)(?:__)?\b",
                sp_m[idx_s:end_s],
            ):
                idx_a = sp_map[idx_s]
                end_a = (
                    (sp_map[end_s - 1] + 1) if end_s > 0 and end_s - 1 < len(sp_map) else len(m_txt)
                )
                lo_a = m_txt.count("\n", 0, idx_a) + 1
                hi_end = max(0, end_a - 1)
                b_open = m_txt.find("{", end_a)
                if b_open >= 0 and ";" not in m_txt[end_a:b_open]:
                    b_close = _find_balanced(m_txt, b_open, "{", "}")
                    if b_close > b_open:
                        hi_end = b_close - 1
                    asm_or_attr_seeds.update(
                        _IDENT_TOKEN_RE.findall(
                            sp_m[
                                end_s : sp_m.find("{", end_s) if "{" in sp_m[end_s:] else len(sp_m)
                            ]
                        )
                    )
                hi_a = m_txt.count("\n", 0, hi_end) + 1
                if chg_lns and any(ln_c in chg_lns for ln_c in range(lo_a, hi_a + 1)):
                    return "registration_or_attribute"
        if l_txt:
            for m_ak in re.finditer(
                r"\b(?:__)?asm(?:__)?(?:\s+(?:volatile|inline|goto|__volatile__|__inline__))*\s*\(",
                sp_m,
            ):
                p_open_s = m_ak.end() - 1
                p_close_s = _find_balanced(sp_m, p_open_s, "(", ")")
                if p_close_s <= p_open_s or p_close_s - 1 >= len(sp_map):
                    continue
                p_open = sp_map[p_open_s]
                p_close = sp_map[p_close_s - 1] + 1
                if p_close > len(l_txt):
                    continue
                raw_asm = "".join(
                    "\\"
                    if r_txt and r_txt[p_open + k_r : p_open + k_r + 2] in ("\\\r", "\\\n")
                    else ch_l
                    for k_r, ch_l in enumerate(l_txt[p_open:p_close])
                )
                spliced_asm = re.sub(r"\\\r?\n", "", raw_asm)
                asm_parts: list[str] = []
                i_as, n_as = 0, len(spliced_asm)
                while i_as < n_as:
                    lit_as = _scan_cpp_literal(spliced_asm, i_as)
                    if lit_as is not None and lit_as[1] in ("raw", "quote"):
                        end_as, kind_as = lit_as
                        seg_as = spliced_asm[i_as:end_as]
                        if kind_as == "raw":
                            lp_i = seg_as.find("(")
                            rp_i = seg_as.rfind(")")
                            if 0 <= lp_i < rp_i:
                                asm_parts.append(seg_as[lp_i + 1 : rp_i])
                        elif seg_as.endswith('"'):
                            q_i = seg_as.find('"')
                            body_q = seg_as[q_i + 1 : -1]
                            dec_q = re.sub(
                                r"\\(?:x\{([0-9A-Fa-f]+)\}|x([0-9A-Fa-f]+)|o\{([0-7]+)\}|([0-7]{1,3})|(.))",
                                lambda m_e: (
                                    chr(min(0x10FFFF, int(m_e.group(1) or m_e.group(2), 16)))
                                    if (m_e.group(1) or m_e.group(2))
                                    else (
                                        chr(min(0x10FFFF, int(m_e.group(3) or m_e.group(4), 8)))
                                        if (m_e.group(3) or m_e.group(4))
                                        else {"n": "\n", "t": "\t", "r": "\r"}.get(
                                            m_e.group(5), m_e.group(5)
                                        )
                                    )
                                ),
                                body_q,
                            )
                            asm_parts.append(dec_q)
                        i_as = end_as
                    else:
                        i_as += 1
                asm_probe = spliced_asm + "\n" + "".join(asm_parts)
                if re.search(
                    r"(?:(?<![A-Za-z0-9_.])\.(?:section|pushsection|init_array|ctors|weak|globl|symver)\b|(?<![A-Za-z0-9_.])\.global\s+[A-Za-z_])",
                    asm_probe,
                    re.S,
                ):
                    asm_or_attr_seeds.update(_IDENT_TOKEN_RE.findall(asm_probe))
                    lo_s = m_txt.count("\n", 0, m_ak.start()) + 1
                    hi_s = m_txt.count("\n", 0, max(0, p_close - 1)) + 1
                    if chg_lns and any(ln_c in chg_lns for ln_c in range(lo_s, hi_s + 1)):
                        return "registration_or_attribute"

    pre_fhdrs = [fhdr for _, _, _, fhdr in pre_scan.func_spans]
    post_fhdrs = [fhdr for _, _, _, fhdr in post_scan.func_spans]
    has_reg_block = bool(
        extra_has_reg_block or pre_scan.unsafe_block_lines or post_scan.unsafe_block_lines
    )
    out_tag = "header_outside_function_body" if not is_tu_file else "outside_function_body"
    if (
        (pre_scan.extern_lines & pre_del)
        or (post_scan.extern_lines & post_add)
        or pre_scan.extern_func_sigs != post_scan.extern_func_sigs
    ):
        return "extern_linkage_changed"
    if (
        (pre_scan.unsafe_block_lines & pre_del)
        or (post_scan.unsafe_block_lines & post_add)
        or len(pre_scan.unsafe_block_lines) != len(post_scan.unsafe_block_lines)
    ):
        return "registration_block"

    def _strip_ts(tm: dict[str, list[Any]]) -> dict[str, list[Any]]:
        return {
            tk: [x for x in mv if not (x[0] and x[0][0] == "__type_span_line__")]
            for tk, mv in tm.items()
        }

    pre_tm_clean, post_tm_clean = (
        _strip_ts(pre_scan.type_members),
        _strip_ts(post_scan.type_members),
    )
    pod_layout_pairs: dict[
        tuple[str, ...], tuple[tuple[int, int, int, int], tuple[int, int, int, int]]
    ] = {}
    has_unsafe_ns_stmt = any(
        s.unsafe_reason is not None for s in (*pre_scan.stmts, *post_scan.stmts)
    )
    if (
        is_tu_file
        and not has_reg_block
        and not has_unsafe_ns_stmt
        and set(pre_tm_clean) == set(post_tm_clean)
    ):
        pre_all_ids = set(_IDENT_TOKEN_RE.findall(pre_masked))

        def _pod_map(
            sc: _StructureResult,
            tm_c: dict[tuple[str, ...], list[tuple[tuple[str, ...], bool]]],
            allow_ids: set[str] | None,
        ) -> dict[
            tuple[str, ...], tuple[str, int, int, int, int, list[tuple[tuple[str, ...], str]]]
        ]:
            cnt, out_m = Counter(e[0] for e in sc.type_body_spans), {}
            for tk_b, nh_b, oi_b, ci_b, ol_b, cl_b in sc.type_body_spans:
                if (
                    cnt[tk_b] != 1
                    or "<anon#" in tk_b[-1]
                    or not re.search(r"\b(?:struct|class)\b", nh_b)
                    or re.search(r"\bunion\b", nh_b)
                ):
                    continue
                if any(not (fhi < ol_b or flo > cl_b) for flo, _, fhi, _ in sc.func_spans) or any(
                    hd_m for _, hd_m in tm_c.get(tk_b, ())
                ):
                    continue
                if any(
                    other_tk != tk_b and oi_b <= o_oi and o_ci <= ci_b
                    for other_tk, _, o_oi, o_ci, _, _ in sc.type_body_spans
                ):
                    continue
                t_stmts = [st_i for st_i in sc.stmts if st_i.scope_path == tk_b]
                tsigs = [
                    _pod_member_type_sig(st_i.lit_tokens, defined_macros, weak_hooks, allow_ids)
                    if (st_i.scope_kind == "type" and st_i.unsafe_reason is None)
                    else None
                    for st_i in t_stmts
                ]
                if t_stmts and all(tsigs):
                    out_m[tk_b] = (
                        nh_b,
                        oi_b,
                        ci_b,
                        ol_b,
                        cl_b,
                        [ts for ts in tsigs if ts is not None],
                    )
            return out_m

        pre_pods, post_pods = (
            _pod_map(pre_scan, pre_tm_clean, None),
            _pod_map(post_scan, post_tm_clean, pre_all_ids),
        )
        for tk_p, (nh1, oi1, ci1, ol1, cl1, ts1) in pre_pods.items():
            if (p2 := post_pods.get(tk_p)) is not None and p2[0] == nh1 and p2[5] == ts1:
                if pre_raw and post_raw and pre_raw[oi1 + 1 : ci1] != post_raw[p2[1] + 1 : p2[2]]:
                    pod_layout_pairs[tk_p] = ((oi1, ci1, ol1, cl1), (p2[1], p2[2], p2[3], p2[4]))

    pre_skeys = [s[2:7] for s in pre_scan.stmts if s.scope_path not in pod_layout_pairs]
    post_skeys = [s[2:7] for s in post_scan.stmts if s.scope_path not in pod_layout_pairs]
    if pre_skeys != post_skeys:
        pre_c, post_c = Counter(pre_skeys), Counter(post_skeys)
        for sc_d, own_c, oth_c, is_pre in (
            (pre_scan, pre_c, post_c, True),
            (post_scan, post_c, pre_c, False),
        ):
            for s in sc_d.stmts:
                if s.scope_path not in pod_layout_pairs and own_c[s[2:7]] > oth_c[s[2:7]]:
                    for tok in s.lit_tokens if weak_hooks else ():
                        if tok in weak_hooks:
                            return f"weak_symbol_override:{tok}"
                    if is_pre and s.unsafe_reason is not None:
                        return "deleted_top_level_initializer_or_registration"
        return out_tag
    if {k: v for k, v in pre_tm_clean.items() if k not in pod_layout_pairs} != {
        k: v for k, v in post_tm_clean.items() if k not in pod_layout_pairs
    }:
        return "non_static_member_or_default_changed"
    if pre_fhdrs != post_fhdrs:
        return (
            "header_non_body_or_signature_changed"
            if not is_tu_file
            else "top_level_function_signature_changed"
        )
    if pre_raw and post_raw:
        pre_interior = sorted(
            [
                *pre_scan.func_body_raw_spans,
                *((v[0][0], v[0][1]) for v in pod_layout_pairs.values()),
            ]
        )
        post_interior = sorted(
            [
                *post_scan.func_body_raw_spans,
                *((v[1][0], v[1][1]) for v in pod_layout_pairs.values()),
            ]
        )
        if len(pre_interior) != len(post_interior):
            return out_tag
        p_cur = q_cur = 0
        for (po, pc), (qo, qc) in zip(pre_interior, post_interior):
            if pre_raw[p_cur : po + 1] != post_raw[q_cur : qo + 1]:
                return out_tag
            p_cur, q_cur = pc, qc
        if pre_raw[p_cur:] != post_raw[q_cur:]:
            return out_tag

    seed_nsdmi = set(extra_reg_callees) | asm_or_attr_seeds
    fn_body_toks: dict[str, set[str]] = {k: set(v) for k, v in (extra_fn_body_map or {}).items()}
    for sc, ms, ds in (
        (pre_scan, pre_masked, pre_directives),
        (post_scan, post_masked, post_directives),
    ):
        s_loc, e_loc, _, _ = _collect_scan_couplings(sc, ms, ds)
        seed_nsdmi |= s_loc
        for k_e, v_e in e_loc.items():
            fn_body_toks.setdefault(k_e, set()).update(v_e)
    nsdmi_reachable = _expand_id_closure(seed_nsdmi, fn_body_toks)
    changed_fn_idxs = {
        k_i
        for k_i, ((po, pc), (qo, qc)) in enumerate(
            zip(pre_scan.func_body_raw_spans, post_scan.func_body_raw_spans)
        )
        if pre_raw and post_raw and pre_raw[po + 1 : pc] != post_raw[qo + 1 : qc]
    }

    pre_pod_lns = [(v[0][2], v[0][3]) for v in pod_layout_pairs.values()]
    post_pod_lns = [(v[1][2], v[1][3]) for v in pod_layout_pairs.values()]
    for scan, lns, m_src, r_src, pod_lns in (
        (pre_scan, pre_del, pre_masked, pre_raw, pre_pod_lns),
        (post_scan, post_add, post_masked, post_raw, post_pod_lns),
    ):
        m_lines = m_src.splitlines() if m_src else []
        r_lines = r_src.splitlines() if r_src else []
        if any(
            not any(flo <= ln <= fhi for flo, _fbo, fhi, _ in scan.func_spans)
            and not any(plo <= ln <= phi for plo, phi in pod_lns)
            for ln in lns
        ):
            return out_tag
        for f_idx, (flo, fbo, fhi, fhdr) in enumerate(scan.func_spans):
            if f_idx in changed_fn_idxs or any(flo <= ln <= fhi for ln in lns):
                fhdr_head = fhdr.split(" @@ ", 1)[0]
                is_host_fn = _is_potentially_host_fn(fhdr, defined_macros)
                if "__cdtor_def__ " in fhdr or re.search(r"\b(?:operator|compl)\b", fhdr):
                    return "ctor_or_dtor_changed"
                if (
                    is_tu_file
                    and has_reg_block
                    and is_host_fn
                    and ("__anon_ns__ " in fhdr or re.search(r"\bstatic\b", fhdr))
                ):
                    return "registration_helper_changed"
                if re.search(r"\b(?:constexpr|consteval)\b", fhdr_head):
                    return "constexpr_function_changed"
                if is_tu_file and is_host_fn and _TU_HOST_INLINE_RE.search(fhdr):
                    return "tu_host_inline_function"
                hdr_pre = fhdr.split("(", 1)[0]
                fn_toks = _IDENT_TOKEN_RE.findall(hdr_pre)
                fn_leaf = fn_toks[-1] if fn_toks else ""
                if not is_tu_file:
                    if fn_leaf and fn_leaf in nsdmi_reachable:
                        return "header_nsdmi_callee_changed"
                    if m_lines and re.search(
                        r"\b(?:class|struct|union)\b[^;{}]*\{",
                        "\n".join(m_lines[max(0, fbo - 1) : fhi]),
                    ):
                        return "header_local_type_changed"
                else:
                    cls_pre = fn_toks[-2] if "::" in hdr_pre and len(fn_toks) >= 2 else ""
                    if (
                        fn_leaf
                        and is_host_fn
                        and fn_leaf in nsdmi_reachable
                        and (not cls_pre or cls_pre in nsdmi_reachable)
                    ):
                        return "tu_initializer_callee_changed"
                if (defined_macros and fn_leaf in defined_macros) or (
                    weak_hooks and fn_leaf and re.fullmatch(r"[A-Z][A-Z0-9_]{2,}", fn_leaf)
                ):
                    return "macro_spelled_function"
                if weak_hooks:
                    wh_src = fhdr + (
                        " " + re.sub(r"\\\r?\n", "", "\n".join(r_lines[max(0, flo - 1) : fbo]))
                        if r_lines
                        else ""
                    )
                    for tok in _IDENT_TOKEN_RE.findall(wh_src):
                        if tok in weak_hooks:
                            return f"weak_symbol_override:{tok}"
                    if (
                        has_unverified_inc
                        and is_host_fn
                        and "__anon_ns__ " not in fhdr_head
                        and (
                            "__in_class_method__ " in fhdr_head
                            or not re.search(r"\bstatic\b", hdr_pre)
                        )
                    ):
                        return "weak_hook_unverified_header"
    return None


def select_native_files_with_meta(
    native_files: list[str],
    diffs: dict[str, str],
    *,
    db: TouchDB,
    read_source: Callable[[str], str | None],
    drift_files: Optional[Iterable[str]] = None,
    groovy_stages: Optional[object] = None,
) -> tuple[set[str], set[str], Optional[str]]:
    """Audit changed native files and return `(impacted_stage_tests, matched_files, decline_reason)`."""
    if not db.has_native_file_v1():
        return (
            set(),
            set(),
            f"native_db_unavailable: TouchDB has no {NATIVE_SCHEMA_VERSION} native records",
        )
    snap_drift, drift_err = snapshot_drift_files(drift_files)
    if snap_drift is None:
        return set(), set(), drift_err
    if snap_drift:
        return set(), set(), f"native_db_drift_conflict: {min(snap_drift)}"
    known_files = db.known_native_files()
    dlopen_files = db.native_dlopen_initializer_files()

    weak_hooks = db.native_weak_hook_symbols()
    cov_stages_fn = getattr(db, "native_covered_stages", None)
    cov_stages: Optional[frozenset[str]] = None
    if callable(cov_stages_fn):
        try:
            cov_stages = cov_stages_fn(groovy_stages=groovy_stages)
        except TypeError:
            cov_stages = cov_stages_fn()

    def _filter_verified_tests(raw_ts: set[str]) -> set[str]:
        if cov_stages is None:
            return raw_ts
        return {t for t in raw_ts if "/" not in t or t.split("/", 1)[0] in cov_stages}

    kf_cache: Optional[
        tuple[
            dict[str, set[str]],
            dict[str, tuple[set[str], dict[str, set[str]], set[str], bool]],
            set[str],
        ]
    ] = None

    def _res_inc(fdir: str, itail: str, pool: Iterable[str]) -> list[str]:
        return list(
            dict.fromkeys(
                [
                    posixpath.normpath(posixpath.join(fdir, itail)),
                    *(x for x in pool if x.endswith(f"/{itail}") or x == itail),
                ]
            )
        )

    def _cond_meta(ana: _SourceAnalysis) -> tuple[frozenset[int], tuple[tuple[int, int], ...]]:
        stk, ivs = [], []
        for d in ana.directives:
            if d.kw in ("if", "ifdef", "ifndef"):
                stk.append(d.start_line)
            elif d.kw == "endif" and stk:
                ivs.append((stk.pop(), d.end_line))
        return frozenset(
            ln_d
            for d in ana.directives
            if d.kw in _COND_DIRECTIVES
            for ln_d in range(d.start_line, d.end_line + 1)
        ), tuple(ivs)

    def _get_cross_header_couplings(exclude_cf: str) -> tuple[set[str], bool, frozenset[str], bool]:
        nonlocal kf_cache
        if kf_cache is None:
            rev_inc_m: dict[str, set[str]] = {}
            per_kf: dict[str, tuple[set[str], dict[str, set[str]], set[str], bool]] = {}
            inc_seq: dict[str, list[tuple[list[str], bool]]] = {}
            src_by_kf = {kf: s for kf in known_files if (s := read_source(kf))}
            for kf, ktxt in src_by_kf.items():
                kdir, seq_k = posixpath.dirname(kf), []

                def _add_inc(it: str) -> None:
                    rev_inc_m.setdefault(posixpath.basename(it), set()).add(kf)
                    ok_c = [c for c in _res_inc(kdir, it, src_by_kf) if c in src_by_kf]
                    seq_k.append((ok_c, not ok_c and not _TRUSTED_SYS_INC_RE.match(it)))

                k_ana = _analyze_cpp_source(ktxt)
                if k_ana is not None:
                    for kd in k_ana.directives:
                        if kd.kw in ("include", "include_next"):
                            _add_inc(mi.group(1)) if (
                                mi := re.match(r'^[<"]([^>"]+)[>"]', kd.norm_body)
                            ) else seq_k.append(([], True))
                    k_sc = _scan_cpp_structure(
                        k_ana.masked_code, k_ana.lit_preserved_code, *_cond_meta(k_ana)
                    )
                    k_seeds, k_edges, k_mdefs, _ = _collect_scan_couplings(
                        k_sc, k_ana.masked_code, k_ana.directives
                    )
                    k_macros: set[str] = set()
                    for mnm, mbody in k_mdefs:
                        k_macros.add(mnm)
                        if _REGISTRATION_OR_CTOR_RE.search(mbody):
                            k_seeds.add(mnm)
                            k_seeds.update(
                                m.group(1)
                                for m in re.finditer(r"(?<!\.)\b([A-Za-z_]\w*)\s*\(", mbody)
                            )
                            k_seeds.update(
                                m.group(1)
                                for m in re.finditer(
                                    r"\bTorchLibraryInit\s*\([^)]*&\s*([A-Za-z_]\w*)", mbody
                                )
                            )
                    per_kf[kf] = (
                        k_seeds,
                        k_edges,
                        k_macros,
                        bool(_REGISTRATION_OR_CTOR_RE.search(ktxt)),
                    )
                else:
                    spliced_k = re.sub(r"\\\r?\n", "", ktxt)
                    for mi in re.finditer(r'#\s*include(?:_next)?\s*[<"]([^>"]+)[>"]', spliced_k):
                        _add_inc(mi.group(1))
                    per_kf[kf] = (
                        set(),
                        {},
                        set(),
                        bool(_REGISTRATION_OR_CTOR_RE.search(spliced_k)),
                    )
                inc_seq[kf] = seq_k
            rev_adj = {kf: rev_inc_m.get(posixpath.basename(kf), set()) for kf in inc_seq}
            has_unv_f = _expand_id_closure(
                (kf for kf, sq in inc_seq.items() if any(u for _, u in sq)), rev_adj
            )
            fwd_adj = {kf: {c for ok_c, _ in sq for c in ok_c} for kf, sq in inc_seq.items()}
            unv_kfiles: set[str] = set()
            for sq in inc_seq.values():
                seen_u = False
                for ok_c, dir_u in sq:
                    if seen_u:
                        unv_kfiles.update(ok_c)
                    if dir_u or any(c in has_unv_f for c in ok_c):
                        seen_u = True
            kf_cache = (rev_inc_m, per_kf, _expand_id_closure(unv_kfiles, fwd_adj))
        rev_inc, per_kf_map, unv_kfiles = kf_cache
        nsdmi_ids: set[str] = set()
        cross_macro_names: set[str] = set()
        hdr_fn_map: dict[str, set[str]] = {}
        for kf, (k_seeds, k_edges, k_macros, _) in per_kf_map.items():
            if kf == exclude_cf:
                continue
            nsdmi_ids |= k_seeds
            if not kf.endswith(_TU_EXTS):
                cross_macro_names |= k_macros
            for k_e, v_e in k_edges.items():
                hdr_fn_map.setdefault(k_e, set()).update(v_e)
        nsdmi_ids = _expand_id_closure(nsdmi_ids, hdr_fn_map)
        in_reg_tu = False
        vis_inc = {exclude_cf}
        q_inc = [exclude_cf]
        while q_inc:
            cur_f = q_inc.pop()
            for user_f in rev_inc.get(posixpath.basename(cur_f), ()):
                if user_f not in vis_inc:
                    vis_inc.add(user_f)
                    if per_kf_map.get(user_f, (set(), {}, set(), False))[3]:
                        in_reg_tu = True
                    if not user_f.endswith(_TU_EXTS):
                        q_inc.append(user_f)
        for uf in vis_inc:
            if uf != exclude_cf and uf in per_kf_map:
                cross_macro_names |= per_kf_map[uf][2]
        return nsdmi_ids, in_reg_tu, frozenset(cross_macro_names), exclude_cf in unv_kfiles

    impacted: set[str] = set()
    matched_files: set[str] = set()
    ret_fn = getattr(db, "tests_touching_file_for_retention", None)

    def _record_mv2(fam: str, cur_cf: str) -> bool:
        raw_m = db.tests_touching_mv2_family(fam)
        if not (ft_m := _filter_verified_tests(raw_m)):
            return False
        matched_files.update((cur_cf, *map(canon, db.mv2_family_files(fam))))
        impacted.update(
            ft_m,
            (set().union(*(ret_fn(fp) for fp in db.mv2_family_files(fam))) - raw_m)
            if callable(ret_fn)
            else (),
        )
        return True

    for path in native_files:
        cf = canon(path)
        if cf in dlopen_files:
            return set(), set(), f"native_dlopen_initializer: {path}"
        mv2_family = mv2_family_for_native_path(cf)
        if mv2_family is not None:
            if (
                err := check_native_file_auditable(path, diffs.get(path) or "", read_source)
            ) is not None:
                return set(), set(), err
        elif cf not in known_files:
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
            if mv2_family is None or cf in known_files:
                return set(), set(), f"native_untracked_or_build_file: {path}"
            post_ana = _analyze_cpp_source(post_src)
            if post_ana is None:
                return set(), set(), f"native_unparsable: {path}"
            if post_ana.directives:
                return set(), set(), f"native_include_topology_changed: {path}"
            post_s = _scan_cpp_structure(
                post_ana.masked_code, post_ana.lit_preserved_code, *_cond_meta(post_ana)
            )
            if (
                _REGISTRATION_OR_CTOR_RE.search(post_src)
                or _ASM_ELF_DIRECTIVE_RE.search(post_src)
                or post_s.stmts
                or post_s.unsafe_block_lines
                or post_s.extern_lines
                or post_s.type_members
                or not post_s.func_spans
                or any(_is_potentially_host_fn(fh) for _, _, _, fh in post_s.func_spans)
                or (
                    weak_hooks
                    and any(tok in weak_hooks for tok in _IDENT_TOKEN_RE.findall(post_src))
                )
            ):
                return (
                    set(),
                    set(),
                    f"native_binding_or_ctor_changed: {path} (new_mv2_host_or_global)",
                )
            if not _record_mv2(mv2_family, cf):
                return (set(), set(), f"native_zero_recorded_tests: modeling_v2/{mv2_family}")
            continue

        pre_ana, post_ana = _analyze_cpp_source(pre_src), _analyze_cpp_source(post_src)
        if pre_ana is None or post_ana is None:
            return set(), set(), f"native_unparsable: {path}"

        pre_s = _scan_cpp_structure(
            pre_ana.masked_code, pre_ana.lit_preserved_code, *_cond_meta(pre_ana)
        )
        post_s = _scan_cpp_structure(
            post_ana.masked_code, post_ana.lit_preserved_code, *_cond_meta(post_ana)
        )
        for d_inc in (*pre_ana.directives, *post_ana.directives):
            if d_inc.kw in ("include", "include_next") and not re.match(
                r'^[<"][^>"]+[>"]$', d_inc.norm_body
            ):
                return set(), set(), f"native_include_topology_changed: {path}"
        hdr_macros: set[str] = {
            dm.group(1)
            for d in (*pre_ana.directives, *post_ana.directives)
            if d.kw == "define" and (dm := _DEFINE_HEAD_RE.match(d.norm_body))
        }
        tu_inc_reg = False
        hdr_reg_callees: set[str] = set()
        hdr_fn_body_map: dict[str, set[str]] = {}
        hdr_macro_defs: list[tuple[str, str]] = []
        vis_h: set[str] = set()
        ok_h: set[str] = set()
        has_unverified_inc = False
        cdir = posixpath.dirname(cf)
        q_h = [
            (cdir, m_i.group(1))
            for d in post_ana.directives
            if d.kw in ("include", "include_next")
            and (m_i := re.match(r'^[<"]([^>"]+)[>"]', d.norm_body))
        ]
        while q_h:
            idir, itail = q_h.pop()
            resolved_h = False
            for ch in _res_inc(idir, itail, known_files):
                if ch in vis_h:
                    resolved_h = resolved_h or (ch in ok_h)
                    continue
                vis_h.add(ch)
                if htxt := read_source(ch):
                    if ch in known_files:
                        ok_h.add(ch)
                        resolved_h = True
                    h_ana = _analyze_cpp_source(htxt)
                    if h_ana is None:
                        return set(), set(), f"native_unparsable: {ch}"
                    if not ch.endswith(_TU_EXTS):
                        h_sc = _scan_cpp_structure(
                            h_ana.masked_code, h_ana.lit_preserved_code, *_cond_meta(h_ana)
                        )
                        h_seeds, h_edges, h_mdefs, h_reg = _collect_scan_couplings(
                            h_sc, h_ana.masked_code, h_ana.directives, filter_prim=True
                        )
                        hdr_reg_callees |= h_seeds
                        tu_inc_reg = tu_inc_reg or h_reg
                        for k_h, v_h in h_edges.items():
                            hdr_fn_body_map.setdefault(k_h, set()).update(v_h)
                        for m_nm_h, m_body_h in h_mdefs:
                            hdr_macros.add(m_nm_h)
                            hdr_macro_defs.append((m_nm_h, m_body_h))
                    else:
                        for hd in h_ana.directives:
                            if hd.kw == "define" and (hdm := _DEFINE_HEAD_RE.match(hd.norm_body)):
                                m_nm_h, m_body_h = hdm.group(1), hdm.group(3)
                                hdr_macros.add(m_nm_h)
                                hdr_macro_defs.append((m_nm_h, m_body_h))
                                hdr_fn_body_map.setdefault(m_nm_h, set()).update(
                                    _IDENT_TOKEN_RE.findall(m_body_h)
                                )
                    for hd in h_ana.directives:
                        if hd.kw in ("include", "include_next"):
                            if mi_sub := re.match(r'^[<"]([^>"]+)[>"]$', hd.norm_body):
                                q_h.append((posixpath.dirname(ch), mi_sub.group(1)))
                            else:
                                return set(), set(), f"native_include_topology_changed: {path}"
            if not resolved_h and not _TRUSTED_SYS_INC_RE.match(itail):
                has_unverified_inc = True
        if cf.endswith(_TU_EXTS) and hdr_macro_defs:
            for td_m in (*pre_ana.directives, *post_ana.directives):
                if td_m.kw == "define" and (tdm := _DEFINE_HEAD_RE.match(td_m.norm_body)):
                    hdr_fn_body_map.setdefault(tdm.group(1), set()).update(
                        _IDENT_TOKEN_RE.findall(tdm.group(3))
                    )
            tu_reach_m = _expand_id_closure(
                _IDENT_TOKEN_RE.findall(pre_ana.masked_code)
                + _IDENT_TOKEN_RE.findall(post_ana.masked_code),
                hdr_fn_body_map,
                hdr_macros,
            )
            for m_nm_h, m_body_h in hdr_macro_defs:
                if m_nm_h in tu_reach_m and _REGISTRATION_OR_CTOR_RE.search(m_body_h):
                    tu_inc_reg = True
                    hdr_reg_callees.add(m_nm_h)
                    hdr_reg_callees.update(
                        m_mc.group(1)
                        for m_mc in re.finditer(r"(?<!\.)\b([A-Za-z_]\w*)\s*\(", m_body_h)
                    )
                    hdr_reg_callees.update(
                        m_mti.group(1)
                        for m_mti in re.finditer(
                            r"\bTorchLibraryInit\s*\([^)]*&\s*([A-Za-z_]\w*)", m_body_h
                        )
                    )
        if cf.endswith(_TU_EXTS) and hdr_fn_body_map and hdr_reg_callees:
            hdr_reg_callees = _expand_id_closure(hdr_reg_callees, hdr_fn_body_map)
        pp_err = _check_preprocessor_gates(
            pre_src,
            pre_ana,
            post_src,
            post_ana,
            pre_del,
            post_add,
            pre_scan=pre_s,
            post_scan=post_s,
        )
        if pp_err is not None:
            return set(), set(), f"{pp_err}: {path}"
        def_macros = frozenset(hdr_macros)
        if not cf.endswith(_TU_EXTS):
            cross_nsdmi, in_reg_tu, cross_macros, cross_unv = _get_cross_header_couplings(cf)
            has_unverified_inc = has_unverified_inc or cross_unv
            def_macros, hdr_reg_callees = def_macros | cross_macros, hdr_reg_callees | cross_nsdmi
            if in_reg_tu:
                return (
                    set(),
                    set(),
                    f"native_binding_or_ctor_changed: {path} (registration_header_included)",
                )
            for sc_h, lns_h in ((pre_s, pre_del), (post_s, post_add)):
                for flo, _fbo, fhi, fhdr in sc_h.func_spans:
                    if any(flo <= ln <= fhi for ln in lns_h):
                        ft_h = _IDENT_TOKEN_RE.findall(fhdr.split("(", 1)[0])
                        if ft_h and ft_h[-1] in cross_nsdmi:
                            return (
                                set(),
                                set(),
                                f"native_binding_or_ctor_changed: {path} (header_nsdmi_callee_changed)",
                            )
        elif vis_h and len(known_files) <= 2048:
            cross_tu_nsdmi, _, _, _ = _get_cross_header_couplings(cf)
            hdr_reg_callees |= cross_tu_nsdmi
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
            pre_raw=pre_src,
            post_raw=post_src,
            pre_directives=pre_ana.directives,
            post_directives=post_ana.directives,
            defined_macros=def_macros,
            extra_has_reg_block=tu_inc_reg,
            extra_reg_callees=frozenset(hdr_reg_callees),
            extra_fn_body_map=hdr_fn_body_map,
            has_unverified_inc=has_unverified_inc,
        )
        if unsafe is not None:
            return set(), set(), f"native_binding_or_ctor_changed: {path} ({unsafe})"
        if mv2_family is not None:
            if _record_mv2(mv2_family, cf):
                continue
            if cf not in known_files:
                return (set(), set(), f"native_zero_recorded_tests: modeling_v2/{mv2_family}")
        raw_ft = db.tests_touching_file(cf)
        if not (ftests := _filter_verified_tests(raw_ft)):
            return set(), set(), f"native_zero_recorded_tests: {path}"
        matched_files.add(cf)
        impacted |= ftests | ((set(ret_fn(cf)) - raw_ft) if callable(ret_fn) else set())

    if matched_files and callable(up_fn := getattr(db, "native_unresolved_portal_cases", None)):
        impacted |= _filter_verified_tests(set(up_fn()[0]))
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
