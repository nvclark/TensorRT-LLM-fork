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
"""Post-merge C/C++/CUDA build-graph extractor (zero compiler-flag intrusion).

Combines three compiler/linker ground-truth artifacts produced by a standard
CMake + Ninja build:
1. CMake File API (`codemodel-v2`) targets, sources, artifacts, and target link cones;
2. `ninja -C <build_dir> -t deps` exact preprocessor include dependencies per `.o`;
3. ELF `.o` / `.a` / `.so` / `.cubin` symbol tables, Itanium C++ ABI `_ZTI*`
   typeinfo inheritance relocations, `.init_array` static-initializer reachability,
   and registration string literals.
"""

from __future__ import annotations

import gzip
import io
import json
import os
import posixpath
import re
import struct
import subprocess
import tarfile
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

BUILD_GRAPH_SCHEMA = "native-build-graph-v1"

# ELF constants
_ELF_MAGIC = b"\x7fELF"
_ELFCLASS32 = 1
_ELFCLASS64 = 2
_ELFDATA2LSB = 1
_SHN_UNDEF = 0
_SHN_LORESERVE = 0xFF00
_SHN_XINDEX = 0xFFFF
_SHT_PROGBITS = 1
_SHT_SYMTAB = 2
_SHT_STRTAB = 3
_SHT_RELA = 4
_SHT_REL = 9
_SHT_DYNSYM = 11
_SHT_INIT_ARRAY = 14
_SHT_SYMTAB_SHNDX = 18
_SHF_ALLOC = 0x2
_SHF_EXECINSTR = 0x4
_SHF_GROUP = 0x200
_STB_LOCAL = 0
_STB_GLOBAL = 1
_STB_WEAK = 2
_STT_OBJECT = 1
_STT_FUNC = 2
_STT_SECTION = 3
_STT_GNU_IFUNC = 10
_FUNC_SYM_TYPES = (_STT_FUNC, _STT_GNU_IFUNC)
_EM_X86_64 = 62
_EM_AARCH64 = 183
_EM_CUDA = 190
# ELF relocation types representing direct control-transfer instructions (`call`/`jmp`/`bl`/`b`)
# as opposed to address-load relocations (`lea`/`mov` GOT function pointers).
_R_X86_64_PC32 = 2
_R_X86_64_PLT32 = 4
_R_AARCH64_JUMP26 = 282
_R_AARCH64_CALL26 = 283

_NATIVE_PATH_RE = re.compile(
    r"\.(?:c|cc|cpp|cxx|cu|h|hh|hpp|hxx|cuh|inl|inc|tpp|ipp|cubin|ptx|fatbin)$"
    r"|\.cubin\.tar\.zst$"
)

_PRINTABLE_STR_RE = re.compile(rb"[A-Za-z_][A-Za-z0-9_:.\-]{1,127}")
_NUL_CSTR_IDENT_RE = re.compile(rb"(?:^|\x00)([A-Za-z_][A-Za-z0-9_:.\-]{0,127})(?=\x00)")
_IDENT_PREFIX_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)?)")
_MV2_CSRC_RE = re.compile(
    r"^tensorrt_llm/_torch/(?:_experimental/)?modeling_v2/models/([^/]+)/csrc/"
)
_CLONE_SUFFIX_RE = re.compile(
    r"(?:\.(?:part|isra|constprop|cold|lto_priv|localalias|ipcp|omp_fn)(?:\.\d+)?|\$local)+$"
)
_WRAPPER_SEG_RE = re.compile(r"^(__[A-Za-z0-9_]+__)(.+)$")
_COMPILER_SYNTH_INIT_RE = re.compile(
    r"^(?:_GLOBAL__sub_I_|_GLOBAL__I_|__cxx_global_var_init|__sti__|__dtor_|_Z41__static_initialization_and_destruction)"
)


def _norm_rel(path: str | Path, root: Path) -> Optional[str]:
    """Return normalized repository-relative POSIX path if `path` lies inside `root`."""
    try:
        resolved = Path(path).resolve()
        rel = resolved.relative_to(root.resolve()).as_posix()
    except ValueError:
        return None
    if not rel or rel == ".":
        return None
    return posixpath.normpath(rel)


@dataclass(frozen=True)
class SymbolProjections:
    """Self-detected and self-repaired canonical projections of an ELF/CUDA symbol."""

    raw: str
    clone_stripped: str
    repaired_mangled: str
    qualified_name: str
    leaf_name: str
    had_stub_wrapper: bool = False

    def lookup_keys(self) -> tuple[str, ...]:
        keys = [
            self.raw,
            self.clone_stripped,
            self.repaired_mangled,
            self.qualified_name,
            self.leaf_name,
        ]
        return tuple(k for k in dict.fromkeys(keys) if k)


def _decode_and_repair_itanium(sym: str) -> tuple[str, str, str, bool]:
    """Walk Itanium C++ ABI `<len><ident>` segments to self-identify & repair wrappers/ABI tags."""
    prefix = "_Z" if sym.startswith("_Z") else ("__Z" if sym.startswith("__Z") else "")
    if not prefix:
        m_wrap = _WRAPPER_SEG_RE.match(sym)
        if m_wrap:
            inner = m_wrap.group(2)
            if inner.startswith(("_Z", "__Z")):
                rep, qual, leaf, _ = _decode_and_repair_itanium(inner)
                return rep, qual or inner, leaf or inner, True
            return inner, inner, inner, True
        return sym, sym, sym, False

    i = len(prefix)
    n = len(sym)
    nested = False
    repaired_parts = ["_Z"]
    if i < n and sym[i] == "N":
        nested = True
        repaired_parts.append("N")
        i += 1
        while i < n and sym[i] in ("K", "V", "r", "O", "R"):
            repaired_parts.append(sym[i])
            i += 1

    segments: list[str] = []
    had_wrapper = False
    while i < n:
        if nested and sym[i] == "E":
            repaired_parts.append("E")
            i += 1
            break
        # Strip Itanium ABI tags `B<len><tag>` (e.g. `B5cxx11`) to repair cross-ABI skew
        if sym[i] == "B" and i + 1 < n and sym[i + 1].isdigit():
            j = i + 1
            while j < n and sym[j].isdigit():
                j += 1
            tag_len = int(sym[i + 1 : j])
            i = min(n, j + tag_len)
            continue
        if not sym[i].isdigit():
            # Template args `I...E` or standard substitution `St` / `S_`: copy remainder intact
            if sym[i : i + 2] == "St":
                segments.append("std")
                repaired_parts.append("St")
                i += 2
                continue
            break
        j = i
        while j < n and sym[j].isdigit():
            j += 1
        seg_len = int(sym[i:j])
        if seg_len <= 0 or j + seg_len > n:
            return sym, "", "", False
        seg = sym[j : j + seg_len]
        i = j + seg_len

        # Auto-detect and self-repair any `__<compiler_wrapper>__<real_ident>` segment!
        wm = _WRAPPER_SEG_RE.match(seg)
        if wm:
            had_wrapper = True
            seg = wm.group(2)
        if seg != "_GLOBAL__N_1":
            segments.append(seg)
        repaired_parts.append(f"{len(seg)}{seg}")

    repaired_parts.append(sym[i:])
    repaired = "".join(repaired_parts) if segments else sym
    qualified = "::".join(segments)
    leaf = segments[-1] if segments else ""
    return repaired, qualified, leaf, had_wrapper


def restore_symbol(sym: str) -> SymbolProjections:
    """Automatically detect encoding, strip version/clone noise, and repair mangled wrappers."""
    at = sym.find("@")
    no_ver = sym[:at] if at > 0 else sym
    clone_clean = _CLONE_SUFFIX_RE.sub("", no_ver)
    repaired, qual, leaf, had_wrap = _decode_and_repair_itanium(clone_clean)
    return SymbolProjections(
        raw=no_ver,
        clone_stripped=clone_clean,
        repaired_mangled=repaired,
        qualified_name=qual or clone_clean,
        leaf_name=leaf or clone_clean,
        had_stub_wrapper=had_wrap,
    )


def _normalize_kernel_or_sym(sym: str) -> tuple[str, ...]:
    """Return ordered self-repaired lookup keys for a C++/CUDA symbol."""
    return restore_symbol(sym).lookup_keys()


def prepare_cmake_file_api(build_dir: str | Path) -> Path:
    """Create the CMake File API v1 `codemodel-v2` query file prior to configure."""
    query_file = Path(build_dir) / ".cmake" / "api" / "v1" / "query" / "codemodel-v2"
    query_file.parent.mkdir(parents=True, exist_ok=True)
    query_file.write_text("", encoding="utf-8")
    return query_file


@dataclass
class ElfObjectFacts:
    """Toolchain-extracted symbol and relocation facts for one compiled object."""

    object_id: str
    host_arch: str = ""
    defined_symbols: set[str] = field(default_factory=set)
    undefined_symbols: set[str] = field(default_factory=set)
    defined_typeinfos: set[str] = field(default_factory=set)
    # `_ZTI<Derived>` defined in this object references these `_ZTI<Base>` symbols.
    typeinfo_bases: set[str] = field(default_factory=set)
    # Sub-TU function/symbol -> referenced target symbols (from relocations inside symbol range).
    symbol_deps: dict[str, set[str]] = field(default_factory=set)  # type: ignore[assignment]
    # Relocations outside any named symbol range (degrades to whole-`.o` dependency).
    unscoped_deps: set[str] = field(default_factory=set)
    # Symbols invoked via direct CALL instructions reachable from `.init_array` constructors.
    init_called_symbols: set[str] = field(default_factory=set)
    registration_strings: set[str] = field(default_factory=set)
    cuda_kernels: set[str] = field(default_factory=set)
    # Non-COMDAT `STB_WEAK` hook symbols (`__attribute__((weak))` / `#pragma weak`) preemptible across TUs.
    weak_hook_symbols: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        if not isinstance(self.symbol_deps, dict):
            self.symbol_deps = {}


def _read_cstr(buf: memoryview, offset: int) -> str:
    if offset < 0 or offset >= len(buf):
        return ""
    raw = bytes(buf[offset:])
    end = raw.find(b"\x00")
    if end >= 0:
        raw = raw[:end]
    return raw.decode("utf-8", errors="replace")


def parse_elf_bytes(data: bytes | memoryview, object_id: str) -> Optional[ElfObjectFacts]:
    """Parse a 32/64-bit little-endian ELF `.o`, `.so`, or `.cubin` buffer."""
    mv = memoryview(data)
    if len(mv) < 64 or bytes(mv[:4]) != _ELF_MAGIC:
        return None
    ei_class = mv[4]
    ei_data = mv[5]
    if ei_data != _ELFDATA2LSB or ei_class not in (_ELFCLASS32, _ELFCLASS64):
        return None

    is64 = ei_class == _ELFCLASS64
    if is64:
        (
            _ident,
            _etype,
            e_machine,
            _eversion,
            _eentry,
            _ephoff,
            e_shoff,
            _eflags,
            _eehsize,
            _ephentsize,
            _ephnum,
            e_shentsize,
            e_shnum,
            e_shstrndx,
        ) = struct.unpack_from("<16sHHIQQQIHHHHHH", mv, 0)
        shdr_fmt = "<IIQQQQIIQQ"
        sym_fmt = "<IBBHQQ"
        rela_fmt = "<QQq"
        rel_fmt = "<QQ"
    else:
        (
            _ident,
            _etype,
            e_machine,
            _eversion,
            _eentry,
            _ephoff,
            e_shoff,
            _eflags,
            _eehsize,
            _ephentsize,
            _ephnum,
            e_shentsize,
            e_shnum,
            e_shstrndx,
        ) = struct.unpack_from("<16sHHIIIIIHHHHHH", mv, 0)
        shdr_fmt = "<IIIIIIIIII"
        sym_fmt = "<IIIBBH"
        rela_fmt = "<IIi"
        rel_fmt = "<II"

    if e_shoff == 0 or e_shentsize < struct.calcsize(shdr_fmt) or e_shoff + e_shentsize > len(mv):
        return None

    if e_shnum == 0:
        first_sh = struct.unpack_from(shdr_fmt, mv, e_shoff)
        e_shnum = int(first_sh[5])
        if e_shstrndx == _SHN_XINDEX:
            e_shstrndx = int(first_sh[6])

    if e_shnum <= 0 or e_shoff + e_shnum * e_shentsize > len(mv):
        return None

    sections: list[tuple[int, int, int, int, int, int, int, int]] = []
    for idx in range(e_shnum):
        sh = struct.unpack_from(shdr_fmt, mv, e_shoff + idx * e_shentsize)
        # (sh_name, sh_type, sh_flags, sh_offset, sh_size, sh_link, sh_info, sh_entsize)
        sections.append((sh[0], sh[1], sh[2], sh[4], sh[5], sh[6], sh[7], sh[9]))

    shstr = memoryview(b"")
    if 0 <= e_shstrndx < len(sections):
        _n, _t, _f, off, sz, _l, _i, _es = sections[e_shstrndx]
        if off + sz <= len(mv):
            shstr = mv[off : off + sz]

    sec_names = [_read_cstr(shstr, s[0]) if len(shstr) else "" for s in sections]

    # Map symtab section index -> extended shndx table if SHN_XINDEX is present.
    symtab_xindex: dict[int, list[int]] = {}
    for idx, (_n, sh_type, _f, off, sz, sh_link, _i, _es) in enumerate(sections):
        if sh_type == _SHT_SYMTAB_SHNDX and off + sz <= len(mv):
            count = sz // 4
            symtab_xindex[sh_link] = list(struct.unpack_from(f"<{count}I", mv, off))

    host_arch = (
        "x86_64" if e_machine == _EM_X86_64 else ("aarch64" if e_machine == _EM_AARCH64 else "")
    )
    facts = ElfObjectFacts(object_id=object_id, host_arch=host_arch)
    is_cuda_cubin = e_machine == _EM_CUDA

    # Store parsed symbol lists per symbol-table section index for relocation lookup.
    # Each entry: (name, st_bind, st_type, st_shndx, st_value, st_size)
    sym_tables: dict[int, list[tuple[str, int, int, int, int, int]]] = {}
    zti_ranges_by_sec: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
    func_ranges_by_sec: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
    sym_ranges_by_sec: dict[int, list[tuple[int, int, str]]] = defaultdict(list)

    sym_struct_size = struct.calcsize(sym_fmt)
    for sec_idx, (_n, sh_type, _f, off, sz, sh_link, _i, entsz) in enumerate(sections):
        if sh_type not in (_SHT_SYMTAB, _SHT_DYNSYM):
            continue
        step = entsz if entsz >= sym_struct_size else sym_struct_size
        if step <= 0 or off + sz > len(mv) or not (0 <= sh_link < len(sections)):
            continue
        str_off, str_sz = sections[sh_link][3], sections[sh_link][4]
        if str_off + str_sz > len(mv):
            continue
        strtab = mv[str_off : str_off + str_sz]
        xidx = symtab_xindex.get(sec_idx)

        table: list[tuple[str, int, int, int, int, int]] = []
        n_syms = sz // step
        for sym_i in range(n_syms):
            pos = off + sym_i * step
            if is64:
                st_name, st_info, _other, st_shndx, st_value, st_size = struct.unpack_from(
                    sym_fmt, mv, pos
                )
            else:
                st_name, st_value, st_size, st_info, _other, st_shndx = struct.unpack_from(
                    sym_fmt, mv, pos
                )
            if st_shndx == _SHN_XINDEX and xidx and sym_i < len(xidx):
                st_shndx = xidx[sym_i]

            st_bind = st_info >> 4
            st_type = st_info & 0xF
            raw_name = _read_cstr(strtab, st_name)
            proj = restore_symbol(raw_name)
            name = proj.raw
            table.append((name, st_bind, st_type, st_shndx, st_value, st_size))
            if not name:
                continue

            if st_shndx == _SHN_UNDEF:
                if st_bind in (_STB_GLOBAL, _STB_WEAK):
                    facts.undefined_symbols.add(name)
            elif st_shndx < _SHN_LORESERVE or xidx is not None:
                if st_bind in (_STB_GLOBAL, _STB_WEAK):
                    facts.defined_symbols.add(name)
                    if name.startswith("_ZTI"):
                        facts.defined_typeinfos.add(name)
                    if is_cuda_cubin and st_type in _FUNC_SYM_TYPES:
                        facts.cuda_kernels.add(name)
                    elif proj.had_stub_wrapper:
                        for k in proj.lookup_keys():
                            if k != name:
                                facts.cuda_kernels.add(k)
                    if (
                        st_bind == _STB_WEAK
                        and not is_cuda_cubin
                        and st_type in (_STT_FUNC, _STT_GNU_IFUNC, _STT_OBJECT)
                        and 0 <= st_shndx < len(sections)
                        and (sections[st_shndx][2] & _SHF_GROUP) == 0
                        and not sec_names[st_shndx].startswith(".gnu.linkonce.")
                        and not name.startswith(
                            ("_ZTI", "_ZTV", "_ZTS", "_ZGV", "__cxa_", "__gxx_")
                        )
                    ):
                        if proj.leaf_name:
                            facts.weak_hook_symbols.add(proj.leaf_name)
                        facts.weak_hook_symbols.add(name)
                if name.startswith("_ZTI"):
                    zti_ranges_by_sec[st_shndx].append((st_value, st_value + max(st_size, 1), name))
                if st_type in _FUNC_SYM_TYPES:
                    func_ranges_by_sec[st_shndx].append(
                        (st_value, st_value + max(st_size, 1), name)
                    )
                if st_type in (_STT_FUNC, _STT_GNU_IFUNC, _STT_OBJECT) and not name.startswith("."):
                    sym_ranges_by_sec[st_shndx].append((st_value, st_value + max(st_size, 1), name))
        sym_tables[sec_idx] = table

    # Parse relocations (including relocation type for CALL vs address-load distinction):
    # Each entry: `(r_offset, sym_name, st_type, st_shndx, r_addend, is_call_reloc)`
    relocs_by_target_sec: dict[int, list[tuple[int, str, int, int, int, bool]]] = defaultdict(list)
    for _sec_idx, (_n, sh_type, _f, off, sz, sh_link, sh_info, entsz) in enumerate(sections):
        if sh_type not in (_SHT_RELA, _SHT_REL):
            continue
        table = sym_tables.get(sh_link)
        if not table or off + sz > len(mv) or not (0 <= sh_info < len(sections)):
            continue
        t_off, t_sz = sections[sh_info][3], sections[sh_info][4]
        t_bytes = mv[t_off : t_off + t_sz] if t_off + t_sz <= len(mv) else memoryview(b"")
        is_rela = sh_type == _SHT_RELA
        fmt = rela_fmt if is_rela else rel_fmt
        step = entsz if entsz >= struct.calcsize(fmt) else struct.calcsize(fmt)
        count = sz // step
        for i in range(count):
            pos = off + i * step
            if is_rela:
                r_offset, r_info, r_addend = struct.unpack_from(fmt, mv, pos)
            else:
                r_offset, r_info = struct.unpack_from(fmt, mv, pos)
                r_addend = 0
            sym_idx = (r_info >> 32) if is64 else (r_info >> 8)
            r_type = (r_info & 0xFFFFFFFF) if is64 else (r_info & 0xFF)
            if not (0 <= sym_idx < len(table)):
                continue
            sym_name, _bind, st_type, st_shndx, _val, _sz = table[sym_idx]
            is_call = False
            if e_machine == _EM_X86_64:
                if r_type == _R_X86_64_PLT32:
                    is_call = True
                elif r_type == _R_X86_64_PC32 and 1 <= r_offset <= len(t_bytes):
                    # Direct x86 `CALL rel32` (`0xE8`) or `JMP rel32` (`0xE9`) vs `LEA` (`0x8D`)
                    is_call = t_bytes[r_offset - 1] in (0xE8, 0xE9)
            elif e_machine == _EM_AARCH64:
                is_call = r_type in (_R_AARCH64_CALL26, _R_AARCH64_JUMP26)

            eff_addend = (
                r_addend + 4
                if (
                    e_machine == _EM_X86_64
                    and st_type == _STT_SECTION
                    and r_type in (_R_X86_64_PC32, _R_X86_64_PLT32)
                )
                else r_addend
            )
            relocs_by_target_sec[sh_info].append(
                (r_offset, sym_name, st_type, st_shndx, eff_addend, is_call)
            )
            if sym_name and not sym_name.startswith("."):
                facts.undefined_symbols.add(sym_name)

    # Attribute section relocations to enclosing sub-TU function/object symbols (`symbol_deps`),
    # falling back to `unscoped_deps` when a relocation sits outside named symbol ranges.
    for target_sec, relocs in relocs_by_target_sec.items():
        sec_name = sec_names[target_sec] if 0 <= target_sec < len(sec_names) else ""
        if sec_name.startswith((".init_array", ".ctors", ".debug", ".eh_frame")):
            continue
        comdat_owner = ""
        for pfx in (".text.", ".data.rel.ro.", ".rodata."):
            if sec_name.startswith(pfx):
                cand = sec_name[len(pfx) :]
                if cand and not cand.startswith(("startup", "unlikely", "hot", "cold", "str1")):
                    comdat_owner = cand
                break
        sranges = sym_ranges_by_sec.get(target_sec, ())
        for r_offset, sym_name, st_type, st_shndx, addend, _is_call in relocs:
            callee = sym_name
            if st_type == _STT_SECTION and 0 <= st_shndx < len(sections):
                callee = ""
                for f_start, f_end, f_name in sym_ranges_by_sec.get(st_shndx, ()):
                    if f_start <= addend < f_end:
                        callee = f_name
                        break
            if not callee or callee.startswith("."):
                continue
            owner = ""
            for s_start, s_end, s_name in sranges:
                if s_start <= r_offset < s_end:
                    owner = s_name
                    break
            if not owner:
                owner = comdat_owner
            if owner and owner != callee:
                facts.symbol_deps.setdefault(owner, set()).add(callee)
            elif not owner:
                facts.unscoped_deps.add(callee)

    # Resolve intra-object local helper chains inside `symbol_deps` so defined global symbols
    # carry transitive dependencies through `static` internal helpers in the same `.o`.
    for gsym in list(facts.defined_symbols):
        if gsym not in facts.symbol_deps:
            continue
        expanded: set[str] = set()
        dq = deque(facts.symbol_deps[gsym])
        while dq:
            cur = dq.popleft()
            if cur in expanded:
                continue
            expanded.add(cur)
            if cur not in facts.defined_symbols and cur in facts.symbol_deps:
                for nxt in facts.symbol_deps[cur]:
                    if nxt not in expanded:
                        dq.append(nxt)
        facts.symbol_deps[gsym] = expanded

    # 1) `_ZTI` inheritance extraction
    for target_sec, relocs in relocs_by_target_sec.items():
        sec_name = sec_names[target_sec] if 0 <= target_sec < len(sec_names) else ""
        zti_ranges = zti_ranges_by_sec.get(target_sec, ())
        sec_zti: Optional[str] = None
        if ".data.rel.ro._ZTI" in sec_name:
            sec_zti = sec_name.split(".data.rel.ro.", 1)[1]
        for r_offset, sym_name, _st_type, _st_shndx, _addend, _is_call in relocs:
            if not sym_name.startswith("_ZTI") or sym_name.startswith("_ZTIN10__cxxabiv1"):
                continue
            owner_zti = sec_zti
            if owner_zti is None:
                for start, end, cand in zti_ranges:
                    if start <= r_offset < end:
                        owner_zti = cand
                        break
            if owner_zti and owner_zti != sym_name:
                facts.defined_typeinfos.add(owner_zti)
                facts.typeinfo_bases.add(sym_name)

    # 2) Zero-hardcoded `.init_array` / `.ctors` inspection via CALL vs address-load relocations:
    #    Records symbols actually INVOKED (`is_call == True`) during static initialization,
    #    traversing into local callbacks/helpers while ignoring address-taken operator function
    #    pointers (`&op_a` passed via GOT/LEA to external registration APIs).
    init_funcs: list[tuple[int, Optional[tuple[int, int]]]] = []
    for sec_idx, (_sh_name_i, sh_type, _f, _off, sz, _l, _i, _es) in enumerate(sections):
        sec_name = sec_names[sec_idx]
        if sh_type != _SHT_INIT_ARRAY and not sec_name.startswith((".init_array", ".ctors")):
            continue
        if sz == 0:
            continue
        for _roff, sym_name, st_type, st_shndx, addend, _is_call in relocs_by_target_sec.get(
            sec_idx, ()
        ):
            if st_type == _STT_SECTION and 0 <= st_shndx < len(sections):
                matched_range: Optional[tuple[int, int]] = None
                for f_start, f_end, _f_name in func_ranges_by_sec.get(st_shndx, ()):
                    if f_start <= addend < f_end:
                        matched_range = (f_start, f_end)
                        break
                init_funcs.append((st_shndx, matched_range))
            elif 0 <= st_shndx < len(sections) and st_shndx != _SHN_UNDEF:
                matched_range = None
                for f_start, f_end, f_name in func_ranges_by_sec.get(st_shndx, ()):
                    if f_name == sym_name:
                        matched_range = (f_start, f_end)
                        break
                init_funcs.append((st_shndx, matched_range))
            elif sym_name:
                facts.init_called_symbols.add(sym_name)

    visited_init_funcs: set[tuple[int, Optional[tuple[int, int]]]] = set()
    queue = deque(init_funcs)
    while queue:
        item = queue.popleft()
        if item in visited_init_funcs:
            continue
        visited_init_funcs.add(item)
        c_sec, c_range = item
        c_is_exec = (sections[c_sec][2] & _SHF_EXECINSTR) != 0
        for r_offset, sym_name, st_type, st_shndx, addend, is_call in relocs_by_target_sec.get(
            c_sec, ()
        ):
            if c_range is not None and not (c_range[0] <= r_offset < c_range[1]):
                continue
            # If `c_sec` is a non-executable `.data` / `.data.rel.ro` object read by an init routine
            # (e.g. `static FnPtr g_fp = &evil_boot; g_fp();`), any function pointer stored in it is
            # indirectly callable during `dlopen` static initialization!
            if not c_is_exec:
                if st_type == _STT_SECTION and 0 <= st_shndx < len(sections):
                    if (sections[st_shndx][2] & _SHF_EXECINSTR) != 0:
                        for f_start, f_end, f_name in func_ranges_by_sec.get(st_shndx, ()):
                            if (
                                f_start <= addend < f_end
                                and f_name
                                and not _COMPILER_SYNTH_INIT_RE.match(f_name)
                            ):
                                facts.init_called_symbols.add(f_name)
                                queue.append((st_shndx, (f_start, f_end)))
                                break
                    elif not sec_names[st_shndx].startswith((".rodata.str", ".debug", ".eh_frame")):
                        queue.append((st_shndx, None))
                elif sym_name and not sym_name.startswith((".L", "_ZGV", "_ZTI", "_ZTS")):
                    if not sym_name.startswith("_ZTV") and not _COMPILER_SYNTH_INIT_RE.match(
                        sym_name
                    ):
                        facts.init_called_symbols.add(sym_name)
                    if 0 <= st_shndx < len(sections) and st_shndx != _SHN_UNDEF:
                        if (sections[st_shndx][2] & _SHF_EXECINSTR) != 0:
                            sub_r = None
                            for f_start, f_end, f_name in func_ranges_by_sec.get(st_shndx, ()):
                                if f_name == sym_name:
                                    sub_r = (f_start, f_end)
                                    break
                            queue.append((st_shndx, sub_r))
                        elif not sec_names[st_shndx].startswith(
                            (".rodata.str", ".debug", ".eh_frame")
                        ):
                            queue.append((st_shndx, None))
                continue

            # Traverse into local functions and `.data` / vtable objects read by init code
            if st_type == _STT_SECTION and 0 <= st_shndx < len(sections):
                if (sections[st_shndx][2] & _SHF_EXECINSTR) != 0:
                    sub_range = None
                    for f_start, f_end, f_name in func_ranges_by_sec.get(st_shndx, ()):
                        if f_start <= addend < f_end:
                            sub_range = (f_start, f_end)
                            if is_call and f_name and not _COMPILER_SYNTH_INIT_RE.match(f_name):
                                facts.init_called_symbols.add(f_name)
                            break
                    queue.append((st_shndx, sub_range))
                elif not sec_names[st_shndx].startswith((".rodata.str", ".debug", ".eh_frame")):
                    d_range = None
                    for d_start, d_end, _d_name in sym_ranges_by_sec.get(st_shndx, ()):
                        if d_start <= addend < d_end:
                            d_range = (d_start, d_end)
                            break
                    queue.append((st_shndx, d_range))
                continue
            if not sym_name or sym_name.startswith((".L", "_ZGV", "_ZTI", "_ZTS")):
                continue
            if 0 <= st_shndx < len(sections) and st_shndx != _SHN_UNDEF:
                if (sections[st_shndx][2] & _SHF_EXECINSTR) == 0:
                    if not sec_names[st_shndx].startswith((".rodata.str", ".debug", ".eh_frame")):
                        d_range = None
                        for d_start, d_end, d_name in sym_ranges_by_sec.get(st_shndx, ()):
                            if d_name == sym_name:
                                d_range = (d_start, d_end)
                                break
                        queue.append((st_shndx, d_range))
                    continue
                sub_range = None
                for f_start, f_end, f_name in func_ranges_by_sec.get(st_shndx, ()):
                    if f_name == sym_name:
                        sub_range = (f_start, f_end)
                        break
                if is_call:
                    if not _COMPILER_SYNTH_INIT_RE.match(sym_name):
                        facts.init_called_symbols.add(sym_name)
                    queue.append((st_shndx, sub_range))
                elif sym_name not in facts.defined_symbols:
                    # Local registration callback (`STB_LOCAL`) whose address was passed to an
                    # external registrar: inspect its body without flagging `&op_a` global targets!
                    queue.append((st_shndx, sub_range))
                continue
            # Undefined external symbol: record ONLY if directly CALLED (`is_call`), never when
            # its address `&op_a` is merely loaded as a callback pointer!
            if is_call:
                facts.init_called_symbols.add(sym_name)

    # 3) Extract registration strings from `.rodata*` sections (including 1-char NUL-bounded C strings).
    for sec_idx, (_n, sh_type, sh_flags, off, sz, _l, _i, _es) in enumerate(sections):
        if (
            sh_type != _SHT_PROGBITS
            or (sh_flags & _SHF_ALLOC) == 0
            or (sh_flags & _SHF_EXECINSTR) != 0
            or off + sz > len(mv)
        ):
            continue
        sec_name = sec_names[sec_idx]
        if not sec_name.startswith(".rodata"):
            continue
        raw_ro = bytes(mv[off : off + sz])
        for nm in _NUL_CSTR_IDENT_RE.finditer(raw_ro):
            ns_s = nm.group(1).decode("ascii", errors="ignore")
            if ns_s:
                facts.registration_strings.add(ns_s)
        for m in _PRINTABLE_STR_RE.finditer(raw_ro):
            s = m.group(0).decode("ascii", errors="ignore")
            facts.registration_strings.add(s)
            ident_m = _IDENT_PREFIX_RE.match(s)
            if ident_m:
                ident = ident_m.group(1)
                facts.registration_strings.add(ident)
                if "::" in ident:
                    facts.registration_strings.add(ident.split("::", 1)[1])

    facts.undefined_symbols -= facts.defined_symbols
    return facts


def iter_ar_members(data: bytes | memoryview) -> Iterable[tuple[str, memoryview]]:
    r"""Yield `(member_name, member_bytes)` from a Unix `!<arch>\n` static `.a` archive."""
    mv = memoryview(data)
    if len(mv) < 8 or bytes(mv[:8]) != b"!<arch>\n":
        return
    pos = 8
    gnu_names = b""
    while pos + 60 <= len(mv):
        hdr = bytes(mv[pos : pos + 60])
        if hdr[58:60] != b"`\n":
            break
        raw_name = hdr[0:16].decode("latin1").rstrip(" ")
        try:
            size = int(hdr[48:58].decode("ascii").strip() or "0")
        except ValueError:
            break
        body_start = pos + 60
        body_end = body_start + size
        if body_end > len(mv):
            break
        body = mv[body_start:body_end]
        pos = body_end + (body_end & 1)

        if raw_name == "//":
            gnu_names = bytes(body)
            continue
        if raw_name in ("/", "/SYM64/"):
            continue
        if raw_name.startswith("#1/"):
            try:
                ext_len = int(raw_name[3:])
            except ValueError:
                ext_len = 0
            name = bytes(body[:ext_len]).rstrip(b"\x00").decode("utf-8", errors="replace")
            body = body[ext_len:]
        elif raw_name.startswith("/") and raw_name[1:].isdigit() and gnu_names:
            off = int(raw_name[1:])
            end = gnu_names.find(b"/\n", off)
            if end < 0:
                end = gnu_names.find(b"\n", off)
            name = (
                gnu_names[off : (end if end >= 0 else len(gnu_names))]
                .rstrip(b"/")
                .decode("utf-8", errors="replace")
            )
        else:
            name = raw_name.rstrip("/")
        yield name, body


def extract_cubin_tar_zst_kernels(archive_path: Path) -> set[str]:
    """Extract GPU kernel entry symbols from a `.cubin.tar.zst` or `.cubin` file."""
    if not archive_path.is_file():
        return set()
    if archive_path.suffix == ".cubin":
        facts = parse_elf_bytes(archive_path.read_bytes(), archive_path.name)
        return set(facts.cuda_kernels | facts.defined_symbols) if facts else set()

    raw_tar: Optional[bytes] = None
    try:
        proc = subprocess.run(
            ["zstd", "-dc", str(archive_path)],
            check=True,
            capture_output=True,
        )
        raw_tar = proc.stdout
    except (OSError, subprocess.CalledProcessError):
        return set()

    kernels: set[str] = set()
    with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:") as tf:
        for member in tf.getmembers():
            if not member.isfile() or not member.name.endswith(".cubin"):
                continue
            extracted = tf.extractfile(member)
            if extracted is None:
                continue
            facts = parse_elf_bytes(extracted.read(), member.name)
            if facts:
                kernels |= facts.cuda_kernels | facts.defined_symbols
    return kernels


def parse_ninja_deps_text(
    deps_text: str,
    build_dir: Path,
    repo_root: Path,
    generated_to_sources: Optional[dict[str, set[str]]] = None,
) -> dict[str, set[str]]:
    """Parse `ninja -t deps` text into `object_rel_to_build -> set[repo_rel_files]`."""
    gen_map = generated_to_sources or {}
    obj_to_files: dict[str, set[str]] = defaultdict(set)
    current_obj: Optional[str] = None

    for raw_line in deps_text.splitlines():
        if not raw_line or not raw_line[0].isspace():
            if ": #deps " in raw_line:
                obj_raw = raw_line.split(": #deps ", 1)[0].strip()
                current_obj = posixpath.normpath(obj_raw)
            else:
                current_obj = None
            continue
        if current_obj is None:
            continue
        dep_raw = raw_line.strip()
        if not dep_raw:
            continue
        dep_path = Path(dep_raw) if os.path.isabs(dep_raw) else (build_dir / dep_raw)
        rel_repo = _norm_rel(dep_path, repo_root)
        if rel_repo and not rel_repo.startswith("build/"):
            obj_to_files[current_obj].add(rel_repo)
            continue
        rel_build = _norm_rel(dep_path, build_dir)
        if rel_build and rel_build in gen_map:
            obj_to_files[current_obj].update(gen_map[rel_build])
    return dict(obj_to_files)


def run_ninja_deps(
    build_dir: Path,
    repo_root: Path,
    generated_to_sources: Optional[dict[str, set[str]]] = None,
) -> dict[str, set[str]]:
    """Invoke `ninja -C <build_dir> -t deps` and map objects to repo-relative files."""
    proc = subprocess.run(
        ["ninja", "-C", str(build_dir), "-t", "deps"],
        check=True,
        capture_output=True,
        text=True,
    )
    return parse_ninja_deps_text(proc.stdout, build_dir, repo_root, generated_to_sources)


@dataclass
class CMakeTargetInfo:
    target_id: str
    name: str
    target_type: str
    sources: set[str] = field(default_factory=set)
    objects: set[str] = field(default_factory=set)
    artifacts: set[str] = field(default_factory=set)
    dependencies: set[str] = field(default_factory=set)
    build_scripts: set[str] = field(default_factory=set)


def _resolve_codemodel_repo_path(
    raw_path: str, cm_source_dir: Path, repo_root: Path
) -> Optional[str]:
    """Resolve a CMake File API source/backtrace path against `cm_source_dir` or `repo_root`."""
    if not raw_path:
        return None
    if os.path.isabs(raw_path):
        return _norm_rel(raw_path, repo_root)
    cand_cm = cm_source_dir / raw_path
    cand_repo = repo_root / raw_path
    if cand_cm.exists() or cm_source_dir != repo_root:
        rel_cm = _norm_rel(cand_cm, repo_root)
        if rel_cm and (cand_cm.exists() or not cand_repo.exists()):
            return rel_cm
    return _norm_rel(cand_repo, repo_root)


def parse_codemodel_v2(
    build_dir: Path,
    repo_root: Path,
) -> tuple[dict[str, CMakeTargetInfo], dict[str, set[str]]]:
    """Parse CMake File API `codemodel-v2` reply JSONs in `<build_dir>/.cmake/api/v1/reply`."""
    reply_dir = build_dir / ".cmake" / "api" / "v1" / "reply"
    codemodels = sorted(reply_dir.glob("codemodel-v2-*.json"))
    if not codemodels:
        return {}, {}

    cm_data = json.loads(codemodels[-1].read_text(encoding="utf-8"))
    cm_src_raw = str((cm_data.get("paths") or {}).get("source") or "")
    cm_source_dir = (
        (Path(cm_src_raw) if os.path.isabs(cm_src_raw) else (repo_root / cm_src_raw)).resolve()
        if cm_src_raw
        else repo_root.resolve()
    )
    targets: dict[str, CMakeTargetInfo] = {}
    generated_to_sources: dict[str, set[str]] = defaultdict(set)

    for cfg in cm_data.get("configurations", ()):
        for tgt_ref in cfg.get("targets", ()):
            json_file = tgt_ref.get("jsonFile")
            if not json_file:
                continue
            tgt_path = reply_dir / json_file
            if not tgt_path.is_file():
                continue
            tdata = json.loads(tgt_path.read_text(encoding="utf-8"))
            tid = str(tdata.get("id") or tdata.get("name") or "")
            if not tid:
                continue
            info = CMakeTargetInfo(
                target_id=tid,
                name=str(tdata.get("name", tid)),
                target_type=str(tdata.get("type", "")),
            )
            tgt_src_dir = str((tdata.get("paths") or {}).get("source") or "")
            if tgt_src_dir:
                owner_cm = (
                    f"{tgt_src_dir.rstrip('/')}/CMakeLists.txt"
                    if tgt_src_dir != "."
                    else "CMakeLists.txt"
                )
                rel_owner_cm = _resolve_codemodel_repo_path(owner_cm, cm_source_dir, repo_root)
                if rel_owner_cm:
                    info.build_scripts.add(rel_owner_cm)

            bt_files = (tdata.get("backtraceGraph") or {}).get("files") or ()
            for bt_raw in bt_files:
                rel_bt = _resolve_codemodel_repo_path(str(bt_raw), cm_source_dir, repo_root)
                if rel_bt and rel_bt.endswith(("CMakeLists.txt", ".cmake")):
                    info.build_scripts.add(rel_bt)

            src_paths = tdata.get("sources", ())
            repo_srcs_in_target: set[str] = set()
            gen_build_rels: list[str] = []
            for s_entry in src_paths:
                sp_raw = s_entry.get("path", "")
                if not sp_raw:
                    continue
                rel_repo = _resolve_codemodel_repo_path(sp_raw, cm_source_dir, repo_root)
                if (
                    rel_repo
                    and not s_entry.get("isGenerated", False)
                    and not rel_repo.startswith("build/")
                ):
                    info.sources.add(rel_repo)
                    repo_srcs_in_target.add(rel_repo)
                else:
                    sp_b = Path(sp_raw) if os.path.isabs(sp_raw) else (build_dir / sp_raw)
                    rel_b = _norm_rel(sp_b, build_dir)
                    if rel_b:
                        gen_build_rels.append(rel_b)

            for rel_b in gen_build_rels:
                if repo_srcs_in_target:
                    generated_to_sources[rel_b].update(repo_srcs_in_target)

            for art in tdata.get("artifacts", ()):
                ap_raw = art.get("path", "")
                if ap_raw:
                    ap = Path(ap_raw) if os.path.isabs(ap_raw) else (build_dir / ap_raw)
                    rel_b = _norm_rel(ap, build_dir)
                    if rel_b:
                        info.artifacts.add(rel_b)
                        if rel_b.endswith((".o", ".obj")):
                            info.objects.add(rel_b)

            for dep in tdata.get("dependencies", ()):
                dep_id = str(dep.get("id", ""))
                if dep_id:
                    info.dependencies.add(dep_id)

            targets[tid] = info

    return targets, dict(generated_to_sources)


@dataclass
class NativeBuildGraph:
    """Serialized Post-Merge native build dependency graph and query index."""

    known_files: set[str] = field(default_factory=set)
    # Host CPU architectures represented in this graph (`"x86_64"`, `"aarch64"`).
    host_archs: set[str] = field(default_factory=set)
    # object_id -> repo-relative source & header files compiled/included into that object
    object_files: dict[str, set[str]] = field(default_factory=dict)
    # object_id -> callee/polymorphic object_ids that this object depends on at runtime
    object_forward_deps: dict[str, set[str]] = field(default_factory=dict)
    # portal_key -> entry object_ids
    portal_to_objects: dict[str, set[str]] = field(default_factory=dict)
    # Direct and reverse CMake target dependency cones per file:
    # file -> (sorted direct_target_ids, sorted reverse_cone_target_ids)
    file_target_cones: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = field(
        default_factory=dict
    )
    # Files reachable from non-registration `.init_array` static constructors at `dlopen`
    dlopen_initializer_files: set[str] = field(default_factory=set)
    # Modeling V2 family key -> repo-relative native files compiled into its isolated `.so`
    mv2_family_files: dict[str, set[str]] = field(default_factory=dict)
    # Non-COMDAT `STB_WEAK` hook symbols (`__attribute__((weak))` / `#pragma weak`)
    weak_hook_symbols: set[str] = field(default_factory=set)

    @classmethod
    def merge(cls, graphs: Iterable[NativeBuildGraph]) -> NativeBuildGraph:
        """Fuse per-CPU-arch build graphs (`x86_64` + `aarch64`) while keeping per-arch `.o` subgraphs."""
        items = list(graphs)
        if not items:
            return cls()
        if len(items) == 1:
            return items[0]

        merged = cls()
        cone_direct: dict[str, set[str]] = defaultdict(set)
        cone_rev: dict[str, set[str]] = defaultdict(set)

        for g in items:
            merged.known_files.update(g.known_files)
            merged.host_archs.update(g.host_archs)
            merged.dlopen_initializer_files.update(g.dlopen_initializer_files)
            merged.weak_hook_symbols.update(g.weak_hook_symbols)
            for fam, fset in g.mv2_family_files.items():
                merged.mv2_family_files.setdefault(fam, set()).update(fset)
            for fpath, (d_ids, r_ids) in g.file_target_cones.items():
                cone_direct[fpath].update(d_ids)
                cone_rev[fpath].update(r_ids)

            arch_tag = next(iter(g.host_archs)) if len(g.host_archs) == 1 else ""

            def _tag(oid: str) -> str:
                if not arch_tag or "@" in oid or oid.startswith("cubin:"):
                    return oid
                return f"{arch_tag}@{oid}"

            for oid, fset in g.object_files.items():
                merged.object_files.setdefault(_tag(oid), set()).update(fset)
            for oid, deps in g.object_forward_deps.items():
                merged.object_forward_deps.setdefault(_tag(oid), set()).update(
                    _tag(d) for d in deps
                )
            for pkey, oids in g.portal_to_objects.items():
                merged.portal_to_objects.setdefault(pkey, set()).update(_tag(o) for o in oids)

        for fpath in cone_direct:
            merged.file_target_cones[fpath] = (
                tuple(sorted(cone_direct[fpath])),
                tuple(sorted(cone_rev[fpath])),
            )
        return merged

    def reachable_objects(self, seed_objects: Iterable[str]) -> set[str]:
        """Return forward runtime dependency closure `Reach(seed_objects)`."""
        visited: set[str] = set()
        queue = deque(seed_objects)
        while queue:
            obj = queue.popleft()
            if obj in visited:
                continue
            visited.add(obj)
            for nxt in self.object_forward_deps.get(obj, ()):
                if nxt not in visited:
                    queue.append(nxt)
        return visited

    def files_for_portal(self, portal_key: str, *, host_arch: Optional[str] = None) -> set[str]:
        """Resolve a runtime portal/kernel hit to its closed set of native repo files.

        When `host_arch` (`"x86_64"` or `"aarch64"`) is supplied on a multi-arch merged
        graph, prefers `<host_arch>@*` objects for that stage while falling back to the
        fused union when a portal has no architecture-specific object split.
        """
        seeds = set(self.portal_to_objects.get(portal_key, ()))
        if not seeds and portal_key.startswith("torch_op:"):
            op_full = portal_key[len("torch_op:") :]
            seeds |= set(self.portal_to_objects.get(f"op_name:{op_full}", ()))
            if "::" in op_full:
                seeds |= set(self.portal_to_objects.get(f"op_name:{op_full.split('::', 1)[1]}", ()))
        elif not seeds and portal_key.startswith("portal:"):
            rest = portal_key[len("portal:") :]
            so_part, _, qual = rest.partition(":")
            so_base = posixpath.basename(so_part)
            if qual == "<dlopen>":
                seeds |= set(self.portal_to_objects.get(f"so:{so_base}", ()))
            else:
                parts = [p for p in qual.split(".") if p]
                leaf = parts[-1] if parts else qual
                tail2 = ".".join(parts[-2:]) if len(parts) >= 2 else qual
                owner_cls = parts[-2] if len(parts) >= 2 else ""
                # Tier A: exact qualified match (`Class.method`)
                for exact_cand in (
                    f"so_sym:{so_base}:{qual}",
                    f"so_sym:{so_base}:{tail2}",
                    f"op_name:{qual}",
                    f"op_name:{tail2}",
                ):
                    seeds |= set(self.portal_to_objects.get(exact_cand, ()))
                    if seeds:
                        break
                # Tier B: when qualified lookup misses (e.g. Python-renamed class or inlined method),
                # ALWAYS union `owner_cls` together with `leaf` so an unrelated `leaf` never masks `owner_cls`!
                if not seeds:
                    if owner_cls:
                        seeds |= set(
                            self.portal_to_objects.get(f"so_sym:{so_base}:{owner_cls}", ())
                        ) or set(self.portal_to_objects.get(f"op_name:{owner_cls}", ()))
                    leaf_seeds = (
                        set(self.portal_to_objects.get(f"so_sym:{so_base}:{leaf}", ()))
                        or set(self.portal_to_objects.get(f"sym:{leaf}", ()))
                        or set(self.portal_to_objects.get(f"op_name:{leaf}", ()))
                    )
                    if leaf != "__init__" or not seeds:
                        seeds |= leaf_seeds
                # Tier C: monotonic degradation to outer shared-library black box `so:<so_base>`
                if not seeds:
                    seeds |= set(self.portal_to_objects.get(f"so:{so_base}", ()))
        elif not seeds and portal_key.startswith("cuda_kernel:"):
            kern = portal_key[len("cuda_kernel:") :]
            for k in _normalize_kernel_or_sym(kern):
                seeds |= set(self.portal_to_objects.get(f"cuda_kernel:{k}", ()))
                seeds |= set(self.portal_to_objects.get(f"sym:{k}", ()))

        if not seeds:
            return set()
        if host_arch:
            arch_prefix = f"{host_arch}@"
            arch_seeds = {s for s in seeds if s.startswith(arch_prefix) or "@" not in s}
            if arch_seeds:
                seeds = arch_seeds
        objs = self.reachable_objects(seeds)
        files: set[str] = set()
        for obj in objs:
            base_obj = obj.split("#", 1)[0]
            files.update(self.object_files.get(obj) or self.object_files.get(base_obj, ()))
        return files

    def has_target_cone_conflict(self, path: str, drift_files: Iterable[str]) -> bool:
        """Return True if any `drift_files` shares a directed CMake target cone or parent CMake scope with `path`."""
        entry = self.file_target_cones.get(path)
        drift_list = list(drift_files)
        if entry is None:
            return bool(drift_list)
        f_direct = set(entry[0])
        f_rev = set(entry[1])
        for g in drift_list:
            if g == path:
                return True
            if g.startswith(("docs/", "docker/", "enroot/", "cpp/micro_benchmarks/")):
                continue
            if g.endswith("CMakeLists.txt"):
                cm_dir = posixpath.dirname(g)
                if cm_dir in ("", ".") or path.startswith(f"{cm_dir}/"):
                    return True
            g_entry = self.file_target_cones.get(g)
            if g_entry is None:
                if g.endswith(("CMakeLists.txt", ".cmake", "Makefile")) or _NATIVE_PATH_RE.search(
                    g
                ):
                    return True
                continue
            g_direct = set(g_entry[0])
            g_rev = set(g_entry[1])
            if (g_direct & f_rev) or (f_direct & g_rev):
                return True
        return False

    def to_dict(self) -> dict:
        return {
            "schema": BUILD_GRAPH_SCHEMA,
            "host_archs": sorted(self.host_archs),
            "known_files": sorted(self.known_files),
            "object_files": {k: sorted(v) for k, v in sorted(self.object_files.items())},
            "object_forward_deps": {
                k: sorted(v) for k, v in sorted(self.object_forward_deps.items()) if v
            },
            "portal_to_objects": {
                k: sorted(v) for k, v in sorted(self.portal_to_objects.items()) if v
            },
            "file_target_cones": {
                k: [list(v[0]), list(v[1])] for k, v in sorted(self.file_target_cones.items())
            },
            "dlopen_initializer_files": sorted(self.dlopen_initializer_files),
            "mv2_family_files": {
                k: sorted(v) for k, v in sorted(self.mv2_family_files.items()) if v
            },
            "weak_hook_symbols": sorted(self.weak_hook_symbols),
        }

    @classmethod
    def from_dict(cls, data: dict) -> NativeBuildGraph:
        if data.get("schema") != BUILD_GRAPH_SCHEMA:
            raise ValueError(f"Unsupported build graph schema: {data.get('schema')!r}")
        return cls(
            known_files=set(data.get("known_files", ())),
            host_archs=set(data.get("host_archs", ())),
            object_files={k: set(v) for k, v in data.get("object_files", {}).items()},
            object_forward_deps={k: set(v) for k, v in data.get("object_forward_deps", {}).items()},
            portal_to_objects={k: set(v) for k, v in data.get("portal_to_objects", {}).items()},
            file_target_cones={
                k: (tuple(v[0]), tuple(v[1])) for k, v in data.get("file_target_cones", {}).items()
            },
            dlopen_initializer_files=set(data.get("dlopen_initializer_files", ())),
            mv2_family_files={k: set(v) for k, v in data.get("mv2_family_files", {}).items()},
            weak_hook_symbols=set(data.get("weak_hook_symbols", ())),
        )

    def save_json_gz(self, out_path: str | Path) -> None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        with gzip.open(out, "wb", compresslevel=6) as fh:
            fh.write(payload)

    @classmethod
    def load_json_gz(cls, path: str | Path) -> NativeBuildGraph:
        p = Path(path)
        raw = gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_bytes()
        return cls.from_dict(json.loads(raw.decode("utf-8")))


def build_native_graph(
    build_dir: str | Path,
    repo_root: str | Path,
    *,
    ninja_deps_text: Optional[str] = None,
    host_arch: Optional[str] = None,
) -> NativeBuildGraph:
    """Extract a complete `NativeBuildGraph` from `<build_dir>` and `<repo_root>`."""
    bdir = Path(build_dir).resolve()
    rroot = Path(repo_root).resolve()

    targets, gen_to_srcs = parse_codemodel_v2(bdir, rroot)
    if ninja_deps_text is not None:
        obj_deps = parse_ninja_deps_text(ninja_deps_text, bdir, rroot, gen_to_srcs)
    elif (bdir / ".ninja_deps").is_file() or (bdir / "build.ninja").is_file():
        obj_deps = run_ninja_deps(bdir, rroot, gen_to_srcs)
    else:
        obj_deps = {}

    graph = NativeBuildGraph()
    if host_arch:
        graph.host_archs.add(host_arch)

    # 1) Map CMake targets -> reverse target dependency cones
    rev_adj: dict[str, set[str]] = defaultdict(set)
    for tid, tinfo in targets.items():
        for dep_id in tinfo.dependencies:
            rev_adj[dep_id].add(tid)

    target_rev_cone: dict[str, set[str]] = {}
    for tid in targets:
        cone: set[str] = set()
        q = deque([tid])
        while q:
            cur = q.popleft()
            if cur in cone:
                continue
            cone.add(cur)
            for parent in rev_adj.get(cur, ()):
                if parent not in cone:
                    q.append(parent)
        target_rev_cone[tid] = cone

    # Associate `.o` paths with CMake targets via CMake object naming conventions
    # (`CMakeFiles/<target>.dir/...`) or explicit target object artifacts.
    target_by_name = {t.name: tid for tid, t in targets.items()}
    obj_to_target: dict[str, str] = {}
    for tid, tinfo in targets.items():
        for obj_rel in tinfo.objects:
            obj_to_target[obj_rel] = tid

    # Discover all `.o`, `.a`, `.so` files in `build_dir` and `.cubin.tar.zst` in `repo_root`.
    elf_facts_by_obj: dict[str, ElfObjectFacts] = {}
    so_to_member_objs: dict[str, set[str]] = defaultdict(set)

    for dirpath, _dirs, filenames in os.walk(bdir):
        for fname in filenames:
            fpath = Path(dirpath) / fname
            rel_b = _norm_rel(fpath, bdir)
            if not rel_b:
                continue
            if fname.endswith((".o", ".obj")):
                facts = parse_elf_bytes(fpath.read_bytes(), rel_b)
                if facts is None:
                    continue
                if facts.host_arch and not host_arch:
                    graph.host_archs.add(facts.host_arch)
                elf_facts_by_obj[rel_b] = facts
                files = set(obj_deps.get(rel_b, ()))
                # Match `CMakeFiles/<name>.dir/<src>.o` to target and fallback source if needed
                parts = rel_b.split("/")
                for idx, part in enumerate(parts):
                    if part.endswith(".dir"):
                        tname = part[:-4]
                        if tname in target_by_name and rel_b not in obj_to_target:
                            obj_to_target[rel_b] = target_by_name[tname]
                        if not files and idx + 1 < len(parts):
                            cand_tail = "/".join(parts[idx + 1 :])
                            for ext in (".o", ".obj"):
                                if cand_tail.endswith(ext):
                                    cand_tail = cand_tail[: -len(ext)]
                                    break
                            for s in targets.get(
                                obj_to_target.get(rel_b, ""), CMakeTargetInfo("", "", "")
                            ).sources:
                                if s.endswith(cand_tail):
                                    files.add(s)
                        break
                graph.object_files[rel_b] = files
                graph.known_files.update(files)
            elif fname.endswith(".a"):
                raw_a = fpath.read_bytes()
                rel_repo_a = _norm_rel(fpath, rroot)
                for m_idx, (m_name, m_bytes) in enumerate(iter_ar_members(raw_a)):
                    obj_id = f"{rel_b}({m_idx}:{m_name})"
                    facts = parse_elf_bytes(m_bytes, obj_id)
                    if facts is None:
                        continue
                    elf_facts_by_obj[obj_id] = facts
                    if rel_repo_a:
                        graph.object_files.setdefault(obj_id, set()).add(rel_repo_a)
                        graph.known_files.add(rel_repo_a)

    # Map CMake target sources, `backtraceGraph` build scripts, and object include sets into `file_target_cones`
    file_direct_targets: dict[str, set[str]] = defaultdict(set)
    for tid, tinfo in targets.items():
        for src in tinfo.sources:
            if not src.startswith("cpp/tests/") and not src.startswith("cpp/micro_benchmarks/"):
                graph.known_files.add(src)
                file_direct_targets[src].add(tid)
        for bscript in tinfo.build_scripts:
            if not bscript.startswith("cpp/micro_benchmarks/"):
                file_direct_targets[bscript].add(tid)
    for obj_rel, files in graph.object_files.items():
        tid = obj_to_target.get(obj_rel)
        if tid:
            for f in files:
                file_direct_targets[f].add(tid)

    for f, direct_ids in file_direct_targets.items():
        rev_ids: set[str] = set()
        for tid in direct_ids:
            rev_ids.update(target_rev_cone.get(tid, {tid}))
        graph.file_target_cones[f] = (tuple(sorted(direct_ids)), tuple(sorted(rev_ids)))

    # Map `.so` targets from `codemodel-v2` to their transitive target `.o` members
    target_direct_objs: dict[str, set[str]] = defaultdict(set)
    for obj_rel, tid in obj_to_target.items():
        target_direct_objs[tid].add(obj_rel)
    for tid, tinfo in targets.items():
        if tinfo.target_type not in ("SHARED_LIBRARY", "MODULE_LIBRARY"):
            continue
        so_bases = [
            posixpath.basename(a) for a in tinfo.artifacts if ".so" in posixpath.basename(a)
        ]
        if not so_bases:
            continue
        # Collect objects from `tid` and all static/object library dependencies
        dep_targets: set[str] = set()
        dq = deque([tid])
        while dq:
            cur = dq.popleft()
            if cur in dep_targets:
                continue
            dep_targets.add(cur)
            for d in targets.get(cur, CMakeTargetInfo("", "", "")).dependencies:
                if d not in dep_targets:
                    dq.append(d)
        member_objs: set[str] = set()
        for dt in dep_targets:
            member_objs.update(target_direct_objs.get(dt, ()))
        for sb in so_bases:
            so_to_member_objs[sb].update(member_objs)

    # Scan `.cubin.tar.zst` and `.cubin` archives inside `cpp/tensorrt_llm/`
    kernels_root = rroot / "cpp" / "tensorrt_llm"
    if kernels_root.is_dir():
        for dirpath, _dirs, filenames in os.walk(kernels_root):
            for fname in filenames:
                if not (fname.endswith(".cubin.tar.zst") or fname.endswith(".cubin")):
                    continue
                fpath = Path(dirpath) / fname
                rel_repo = _norm_rel(fpath, rroot)
                if not rel_repo:
                    continue
                cubin_kernels = extract_cubin_tar_zst_kernels(fpath)
                if cubin_kernels:
                    obj_id = f"cubin:{rel_repo}"
                    graph.object_files[obj_id] = {rel_repo}
                    graph.known_files.add(rel_repo)
                    for ksym in cubin_kernels:
                        for norm_k in _normalize_kernel_or_sym(ksym):
                            graph.portal_to_objects.setdefault(f"cuda_kernel:{norm_k}", set()).add(
                                obj_id
                            )
                            graph.portal_to_objects.setdefault(f"sym:{norm_k}", set()).add(obj_id)

    # 2) Build multi-projection self-repair symbol index + sub-TU `obj#sym` dependency graph:
    #    - Exact raw match -> clone/ABI/wrapper-repaired mangled -> qualified demangled -> unique leaf;
    #    - Sub-TU function/symbol units `f"{obj_id}#{sym}"` eliminate false transitive fan-out across
    #      unrelated functions in the same `.o`, while unscoped relocations degrade to whole-`.o` box.
    exact_sym_units: dict[str, set[str]] = defaultdict(set)
    repaired_sym_units: dict[str, set[str]] = defaultdict(set)
    qual_sym_units: dict[str, set[str]] = defaultdict(set)
    leaf_sym_units: dict[str, set[str]] = defaultdict(set)
    sym_definers: dict[str, set[str]] = defaultdict(set)
    base_zti_to_derived_objs: dict[str, set[str]] = defaultdict(set)

    for obj_id, facts in elf_facts_by_obj.items():
        for sym in facts.defined_symbols:
            sym_definers[sym].add(obj_id)
            unit_id = f"{obj_id}#{sym}" if sym in facts.symbol_deps else obj_id
            proj = restore_symbol(sym)
            exact_sym_units[proj.raw].add(unit_id)
            repaired_sym_units[proj.clone_stripped].add(unit_id)
            repaired_sym_units[proj.repaired_mangled].add(unit_id)
            if "::" in proj.qualified_name:
                qual_sym_units[proj.qualified_name].add(unit_id)
            if proj.leaf_name:
                leaf_sym_units[proj.leaf_name].add(unit_id)
        for base_zti in facts.typeinfo_bases:
            base_zti_to_derived_objs[base_zti].add(obj_id)

    def _resolve_symbol_units(usym: str) -> set[str]:
        proj = restore_symbol(usym)
        hits = exact_sym_units.get(proj.raw)
        if hits:
            return set(hits)
        hits = repaired_sym_units.get(proj.clone_stripped) or repaired_sym_units.get(
            proj.repaired_mangled
        )
        if hits:
            return set(hits)
        if "::" in proj.qualified_name and qual_sym_units.get(proj.qualified_name):
            return set(qual_sym_units[proj.qualified_name])
        leaf_hits = leaf_sym_units.get(proj.leaf_name)
        if leaf_hits and (proj.had_stub_wrapper or len(leaf_hits) == 1):
            return set(leaf_hits)
        return set()

    # Transitive `_ZTI` inheritance: `GrandDerived -> Derived -> Base`
    zti_obj_definers: dict[str, set[str]] = defaultdict(set)
    for obj_id, facts in elf_facts_by_obj.items():
        for zti in facts.defined_typeinfos:
            zti_obj_definers[zti].add(obj_id)

    header_to_polymorphic_derived: dict[str, set[str]] = defaultdict(set)
    for base_zti, derived_objs in base_zti_to_derived_objs.items():
        all_derived: set[str] = set()
        dq = deque(derived_objs)
        while dq:
            d_obj = dq.popleft()
            if d_obj in all_derived:
                continue
            all_derived.add(d_obj)
            for child_zti in elf_facts_by_obj[d_obj].defined_typeinfos:
                for grandchild_obj in base_zti_to_derived_objs.get(child_zti, ()):
                    if grandchild_obj not in all_derived:
                        dq.append(grandchild_obj)
        base_definers = zti_obj_definers.get(base_zti, set())
        anchor_objs = base_definers or all_derived
        common_hdrs: Optional[set[str]] = None
        for a_obj in anchor_objs:
            hdrs = {
                f
                for f in graph.object_files.get(a_obj, ())
                if f.endswith((".h", ".hh", ".hpp", ".hxx", ".cuh"))
            }
            if hdrs:
                common_hdrs = hdrs if common_hdrs is None else (common_hdrs & hdrs)
        for d_obj in all_derived:
            for b_obj in base_definers:
                if b_obj != d_obj:
                    graph.object_forward_deps.setdefault(b_obj, set()).add(d_obj)
        if common_hdrs:
            for hdr in common_hdrs:
                header_to_polymorphic_derived[hdr].update(all_derived)

    for obj_id, facts in elf_facts_by_obj.items():
        poly_and_unscoped: set[str] = set()
        for inc_file in graph.object_files.get(obj_id, ()):
            for d_obj in header_to_polymorphic_derived.get(inc_file, ()):
                if d_obj != obj_id:
                    poly_and_unscoped.add(d_obj)
        for usym in facts.unscoped_deps:
            for target_u in _resolve_symbol_units(usym):
                if target_u.split("#", 1)[0] != obj_id:
                    poly_and_unscoped.add(target_u)
            if usym in base_zti_to_derived_objs:
                poly_and_unscoped.update(d for d in base_zti_to_derived_objs[usym] if d != obj_id)

        # Sub-TU edges for each defined symbol `sym` with scoped relocations
        for sym in facts.defined_symbols:
            if sym not in facts.symbol_deps:
                continue
            unit_id = f"{obj_id}#{sym}"
            ufwd = graph.object_forward_deps.setdefault(unit_id, set())
            ufwd.update(poly_and_unscoped)
            for callee_sym in facts.symbol_deps[sym]:
                for target_u in _resolve_symbol_units(callee_sym):
                    if target_u != unit_id:
                        ufwd.add(target_u)
                if callee_sym in base_zti_to_derived_objs:
                    ufwd.update(d for d in base_zti_to_derived_objs[callee_sym] if d != obj_id)

        # Whole-`.o` fallback edges (used when a portal resolves via `.rodata` string or `.so` box)
        fwd = graph.object_forward_deps.setdefault(obj_id, set())
        fwd.update(poly_and_unscoped)
        for usym in facts.undefined_symbols:
            for target_u in _resolve_symbol_units(usym):
                if target_u.split("#", 1)[0] != obj_id:
                    fwd.add(target_u)
            if usym in base_zti_to_derived_objs:
                fwd.update(d for d in base_zti_to_derived_objs[usym] if d != obj_id)

    # 3) Populate portal/kernel index and zero-hardcoded `.init_array` `dlopen` initializer closure:
    #    An `.init_array` constructor is a user `dlopen` initializer iff its CALL relocations invoke
    #    a symbol defined inside repository objects (or a local non-synthesized helper in this `.o`).
    dlopen_seed_units: set[str] = set()
    for obj_id, facts in elf_facts_by_obj.items():
        graph.weak_hook_symbols.update(facts.weak_hook_symbols)
        for sym in facts.defined_symbols:
            unit_id = f"{obj_id}#{sym}" if sym in facts.symbol_deps else obj_id
            for norm_s in _normalize_kernel_or_sym(sym):
                graph.portal_to_objects.setdefault(f"sym:{norm_s}", set()).add(unit_id)
        for ksym in facts.cuda_kernels:
            for norm_k in _normalize_kernel_or_sym(ksym):
                graph.portal_to_objects.setdefault(f"cuda_kernel:{norm_k}", set()).add(obj_id)
        for rstr in facts.registration_strings:
            graph.portal_to_objects.setdefault(f"op_name:{rstr}", set()).add(obj_id)

        for called_sym in facts.init_called_symbols:
            resolved_units = _resolve_symbol_units(called_sym)
            if resolved_units:
                # Directly calls a repository-defined function at `dlopen` time!
                dlopen_seed_units.add(obj_id)
                dlopen_seed_units.update(resolved_units)

    for so_base, member_objs in so_to_member_objs.items():
        graph.portal_to_objects.setdefault(f"so:{so_base}", set()).update(member_objs)
        for m_obj in member_objs:
            mfacts = elf_facts_by_obj.get(m_obj)
            if mfacts is None:
                continue
            for sym in mfacts.defined_symbols:
                unit_id = f"{m_obj}#{sym}" if sym in mfacts.symbol_deps else m_obj
                for norm_s in _normalize_kernel_or_sym(sym):
                    graph.portal_to_objects.setdefault(f"so_sym:{so_base}:{norm_s}", set()).add(
                        unit_id
                    )
            for rstr in mfacts.registration_strings:
                graph.portal_to_objects.setdefault(f"so_sym:{so_base}:{rstr}", set()).add(m_obj)

    for dl_unit in graph.reachable_objects(dlopen_seed_units):
        base_obj = dl_unit.split("#", 1)[0]
        graph.dlopen_initializer_files.update(graph.object_files.get(base_obj, ()))

    # 4) Group `modeling_v2` isolated family `.so` files
    for f in graph.known_files:
        m = _MV2_CSRC_RE.match(f)
        if m:
            graph.mv2_family_files.setdefault(m.group(1), set()).add(f)

    # Filter `known_files` to repository native paths outside `cpp/tests/` and `cpp/micro_benchmarks/`
    graph.known_files = {
        f
        for f in graph.known_files
        if _NATIVE_PATH_RE.search(f) and not f.startswith(("cpp/tests/", "cpp/micro_benchmarks/"))
    }
    return graph
