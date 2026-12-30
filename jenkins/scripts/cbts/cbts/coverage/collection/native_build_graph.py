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
"""Post-merge C/C++/CUDA build-graph extractor combining CMake File API, Ninja deps, and ELF."""

from __future__ import annotations

import ast
import bisect
import contextlib
import ctypes
import ctypes.util
import functools
import gzip
import hashlib
import io
import json
import multiprocessing
import os
import posixpath
import re
import secrets
import shutil
import struct
import subprocess
import tarfile
import tempfile
import threading
import zlib
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Optional, Sequence

from cbts.coverage.collection.toolchain_probe import (
    ToolchainFacts,
    compile_clone_suffix_re,
    expand_py_generator_imports,
    iter_elf_symbols,
    iter_symtab_entries,
    merge_toolchain_facts,
    parse_elf_layout,
    probe_toolchain_facts,
    read_cstr,
)

BUILD_GRAPH_SCHEMA = "native-build-graph-v3"

_DEFAULT_FACTS = ToolchainFacts()

# ELF binary format constants
_ELF_MAGIC = b"\x7fELF"
_SHN_UNDEF, _SHN_LORESERVE = 0, 0xFF00
_SHT_PROGBITS, _SHT_SYMTAB, _SHT_RELA, _SHT_NOBITS, _SHT_REL = 1, 2, 4, 8, 9
_SHT_DYNSYM, _SHT_INIT_ARRAY, _SHT_FINI_ARRAY, _SHT_SYMTAB_SHNDX = 11, 14, 15, 18
_SHF_WRITE, _SHF_ALLOC, _SHF_EXECINSTR, _SHF_GROUP = 0x1, 0x2, 0x4, 0x200
_STB_LOCAL, _STB_GLOBAL, _STB_WEAK = 0, 1, 2
_STT_NOTYPE, _STT_OBJECT, _STT_FUNC, _STT_SECTION, _STT_GNU_IFUNC = 0, 1, 2, 3, 10
_STO_CUDA_ENTRY = 0x10
_FUNC_SYM_TYPES = (_STT_FUNC, _STT_GNU_IFUNC)
_EM_X86_64, _EM_AARCH64, _EM_CUDA = 62, 183, 190
_R_X86_64_PC32, _R_X86_64_PLT32 = 2, 4
_X86_64_BRANCH_TYPES = (_R_X86_64_PLT32, 41)
_X86_64_GOT_ADDR_TYPES = (9, 42)
_X86_64_GOTPCREL_TYPES = (9, 41, 42)
_AARCH64_BRANCH_TYPES = (280, 282, 283)
_AARCH64_GOT_TYPES = (311, 312, 313)

_NATIVE_PATH_RE = re.compile(
    r"\.(?:c|cc|cpp|cxx|cu|h|hh|hpp|hxx|cuh|inl|inc|tpp|ipp|cubin|ptx|fatbin)(?:\.in)?$|\.cubin\.tar\.zst$"
)
_TU_SOURCE_RE = re.compile(r"\.(?:c|cc|cpp|cxx|cu)$")
_LINK_ARTIFACT_RE = re.compile(r"\.(?:o|obj|a)$|\.so(?:\.\d+)*$")
_STATIC_LINK_RE = re.compile(r"\.(?:o|obj|a)$")
_PRINTABLE_STR_RE = re.compile(
    rb"(?:^|\x00)([A-Za-z_](?:[A-Za-z0-9_:.\-]{0,4095}"
    rb"|[A-Za-z0-9_:.\- ]*\([A-Za-z0-9_:.\- ,*&<>=\[\]]*\)"
    rb"(?:\s*->\s*[A-Za-z0-9_:.\- ,*&<>=\[\]()]*)?))(?=\x00)"
)
_NUL_CSTR_IDENT_RE = re.compile(rb"(?:^|\x00)([A-Za-z_][A-Za-z0-9_:.\-]{0,4095})(?=\x00)")
_NUL_MANGLED_CSTR_RE = re.compile(rb"(?:^|\x00)(_Z[A-Za-z0-9_.$]{1,4095})(?=\x00)")
_EXPORT_IDENT_CSTR_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.$]{1,4095}$")
_IDENT_PREFIX_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)?)")
_MV2_CSRC_RE = re.compile(
    r"^tensorrt_llm/_torch/(?:_experimental/)?modeling_v2/models/([^/]+)/csrc/"
)
_WRAPPER_SEG_RE = re.compile(r"^(__[A-Za-z0-9_]+?__)(.+)$")
_LOCAL_STATIC_SYM_RE = re.compile(r"^(?:_ZGV)?_ZZL(\d+)(.+)$")
_PY_MOD_INIT_SYM_RE = re.compile(
    r"^(?:PyInit_[A-Za-z0-9_]+|Py_mod_create[A-Za-z0-9_]*|Py_mod_exec[A-Za-z0-9_]*)$"
)
_C_INVOKED_CLASS_SLOT_DUNDERS = frozenset(
    "__hash__ __eq__ __ne__ __lt__ __le__ __gt__ __ge__ __len__ __bool__ __contains__ "
    "__getitem__ __setitem__ __delitem__ __iter__ __next__ __reversed__ "
    "__getstate__ __setstate__ __reduce__ __reduce_ex__ __copy__ __deepcopy__ "
    "__buffer__ __release_buffer__ __int__ __float__ __index__".split()
)
_DLSYM_LOADER_SYMS = frozenset(
    {"dlsym", "dlvsym", "uv_dlsym", "lt_dlsym", "g_module_symbol", "GetProcAddress"}
)


_PURE_SCALAR_LIBC_SYMS = frozenset(
    {
        "getenv",
        "secure_getenv",
        "sysconf",
        "getpagesize",
        "getpid",
        "getppid",
        "getuid",
        "geteuid",
        "strlen",
        "strcmp",
        "strncmp",
        "strchr",
        "strrchr",
        "strstr",
        "strpbrk",
        "strspn",
        "strcspn",
        "strtok",
        "strtok_r",
        "strdup",
        "strndup",
        "memcmp",
        "memchr",
        "memrchr",
        "atoi",
        "atol",
        "atoll",
        "atof",
        "abs",
        "labs",
        "llabs",
        "strtol",
        "strtoll",
        "strtoul",
        "strtoull",
        "strtof",
        "strtod",
        "strtold",
        "sscanf",
        "vsscanf",
        "__isoc99_sscanf",
        "__isoc23_sscanf",
        "qsort",
        "bsearch",
        "fopen",
        "fopen64",
        "fdopen",
        "freopen",
        "fclose",
        "fread",
        "fgets",
        "fgetc",
        "getc",
        "ungetc",
        "fseek",
        "ftell",
        "rewind",
        "feof",
        "ferror",
        "clearerr",
        "fileno",
        "puts",
        "printf",
        "fprintf",
        "fputs",
        "fputc",
        "putc",
        "putchar",
        "_IO_putc",
        "fwrite",
        "fflush",
        "perror",
        "abort",
        "exit",
        "_exit",
        "stderr",
        "stdout",
        "stdin",
        "malloc",
        "calloc",
        "realloc",
        "free",
        "posix_memalign",
        "aligned_alloc",
        "memcpy",
        "memset",
        "memmove",
        "pthread_once",
        "pthread_mutex_lock",
        "pthread_mutex_unlock",
        "pthread_key_create",
        "__pthread_key_create",
        "__cxa_atexit",
        "__aeabi_atexit",
        "__cxa_thread_atexit",
        "__cxa_thread_atexit_impl",
        "__cxa_guard_acquire",
        "__cxa_guard_release",
        "__cxa_guard_abort",
        "__tls_get_addr",
        "__tlsdesc_resolver",
        "__once_proxy",
        "__dynamic_cast",
        "__assert_fail",
        "__assert_perror_fail",
    }
)


def _is_host_c_runtime_sym(sym: str) -> bool:
    return sym.split("@", 1)[0] in _PURE_SCALAR_LIBC_SYMS


_PY_EXT_LIB_C_RE = re.compile(
    r"^(?:Py|_Py|_ZTH|_ZTW|THP|TH[A-Z]|_Z\d+THP|ParameterClass|cuda|cu[A-Z]|cublas|cudnn|cufft|curand|cusparse|cusolver|nccl|nvml|nvtx|nvrtc|nvshmem|nvinfer|createInfer|ucp_|uct_|ucs_|numa_|ibv_|rdma_|MPI_|OMPI_|PMPI_|ompi_mpi_|zmq_|nixl|gloo)"
)

_NB_PB_INT_PFX = (
    "_ZN8nanobind",
    "_ZZN8nanobind",
    "_ZNK8nanobind",
    "_ZZNK8nanobind",
    "_ZN8pybind11",
    "_ZZN8pybind11",
    "_ZNK8pybind11",
    "_ZZNK8pybind11",
)
_PASTE_FRAG_RE = re.compile(rb"([A-Za-z_][A-Za-z0-9_]+)\s*##|##\s*([A-Za-z_][A-Za-z0-9_]+)")


def _norm_rel(path: str | Path, root: Path) -> Optional[str]:
    """Return normalized repository-relative POSIX path if `path` lies inside `root`."""
    try:
        rel = Path(path).resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return None
    return posixpath.normpath(rel) if rel and rel != "." else None


def _is_build_artifact_rel(rel_repo: str, bdir_rel: Optional[str]) -> bool:
    if rel_repo.startswith("build/") or "/_deps/" in f"/{rel_repo}/":
        return True
    return bool(bdir_rel and (rel_repo == bdir_rel or rel_repo.startswith(f"{bdir_rel}/")))


def _norm_build_key(raw_path: str, base_res: Path, key_root: Path) -> str:
    p = Path(raw_path) if os.path.isabs(raw_path) else (base_res / raw_path)
    return _norm_rel(p, key_root) or posixpath.normpath(raw_path.replace(os.sep, "/"))


def _is_excluded_rel_obj(rel_b: str, *, strict_nested_tests: bool = True) -> bool:
    if rel_b.startswith(("_deps/", "tests/", "micro_benchmarks/")):
        return True
    if "/_deps/" in rel_b or "/CompilerId" in rel_b:
        return True
    return strict_nested_tests and ("/tests/" in f"/{rel_b}" or "/micro_benchmarks/" in f"/{rel_b}")


def _is_test_repo_path(rel_repo: str) -> bool:
    return rel_repo.startswith(("cpp/tests/", "cpp/micro_benchmarks/"))


def _bfs_closure(seeds: Iterable[Any], adj: Callable[[Any], Iterable[Any]]) -> set[Any]:
    visited = set(seeds)
    dq = deque(visited)
    while dq:
        for nxt in adj(dq.popleft()):
            if nxt not in visited:
                visited.add(nxt)
                dq.append(nxt)
    return visited


_PURE_C_ABI_INTRINSICS: frozenset[str] = frozenset(
    "__stack_chk_fail memcpy memmove memset memcmp memchr strlen strcmp strncmp strchr "
    "__memcpy_chk __memmove_chk __memset_chk pthread_mutex_lock pthread_mutex_unlock".split()
)


_ITANIUM_OP_CALL_RE = re.compile(r"E[KVRO]*cl(?:I|E|$)")
_ITANIUM_CALLABLE_TARG_RE = re.compile(r"I.*(?:F|M[0-9A-Za-z_]+F|Ul|_GLOBAL__N_)")


def _has_user_template_arg(proj: SymbolProjections, tc: ToolchainFacts) -> bool:
    """True when an external/std template instantiation carries a user-defined template arg."""
    cs = proj.clone_stripped
    has_op_call = bool(_ITANIUM_OP_CALL_RE.search(cs))
    ext_ns = set(tc.external_namespaces) | {"std", "__gnu_cxx", "__cxxabiv1", "__cxx11"}
    lead_ns = proj.qualified_name.split("::", 1)[0] if "::" in proj.qualified_name else ""
    root_in_ext = lead_ns in ext_ns
    pos = 0
    n_cs = len(cs)
    while pos < n_cs:
        if cs[pos].isdigit():
            j = pos
            while j < n_cs and cs[j].isdigit():
                j += 1
            pos = j + int(cs[pos:j])
        elif cs[pos] == "I":
            end_i, has_u = _scan_itanium_template_args(cs, pos, ext_ns, root_in_ext=root_in_ext)
            t_seg = cs[pos:end_i]
            if t_seg.startswith(("IN5torch3jit", "IN5torch6detail", "IN3c10")):
                return False
            if has_u or has_op_call or _ITANIUM_CALLABLE_TARG_RE.search(t_seg):
                return True
            pos = max(pos + 1, end_i)
        else:
            pos += 1
    return False


_FRAMEWORK_INTERNAL_PREFIXES: tuple[str, ...] = tuple(
    "c10::intrusive_ptr:: c10::detail:: c10::impl:: c10::IValue:: c10::ivalue:: "
    "c10::KernelFunction:: c10::getTypePtrCopy c10::getFakeTypePtrCopy c10::getCustomClassType "
    "torch::Library:: torch::CppFunction:: torch::jit:: torch::class_:: "
    "torch::detail:: std::_Function_base:: std::_Function_handler:: std::_Sp_counted_base:: "
    "std::shared_ptr:: std::unique_ptr:: std::make_unique std::make_shared std::allocate_shared".split()
)


def _is_framework_or_abi_sym(sym: str, tc: ToolchainFacts) -> bool:
    base = sym.split("@", 1)[0]
    if base in _PURE_C_ABI_INTRINSICS:
        return True
    proj = restore_symbol(sym, tc)
    qn = proj.qualified_name
    if qn.startswith(_FRAMEWORK_INTERNAL_PREFIXES) or f"{qn}::" in _FRAMEWORK_INTERNAL_PREFIXES:
        return True
    ext_pfxs = ("std::", "__gnu_cxx::", *(f"{ns}::" for ns in tc.external_namespaces))
    if qn.startswith(ext_pfxs) and _has_user_template_arg(proj, tc):
        return False
    if sym.startswith(tc.cxx_abi_prefixes) or sym.startswith(tc.std_or_framework_mangled_prefixes):
        return True
    if any(qn == ns or qn.startswith(f"{ns}::") for ns in tc.external_namespaces):
        return True
    return False


def _is_opaque_external_body_sym(sym: str, tc: ToolchainFacts) -> bool:
    """True only for external framework/value-container clones (never user-instantiated templates)."""
    probe_s = ("_ZN" + sym[5:]) if sym.startswith(("_ZTVN", "_ZTIN", "_ZTSN")) else sym
    proj = restore_symbol(probe_s, tc)
    qn = proj.qualified_name
    if "::" not in qn:
        return False
    if qn.startswith(_FRAMEWORK_INTERNAL_PREFIXES):
        return True
    ext_pfxs = ("std::", "__gnu_cxx::", *(f"{ns}::" for ns in tc.external_namespaces))
    if qn.startswith(ext_pfxs):
        return not _has_user_template_arg(proj, tc)
    return False


@dataclass(frozen=True)
class SymbolProjections:
    """Self-detected and self-repaired canonical projections of an ELF/CUDA symbol."""

    raw: str
    clone_stripped: str
    repaired_mangled: str
    qualified_name: str
    leaf_name: str
    had_stub_wrapper: bool = False
    has_internal_linkage: bool = False
    _keys: tuple[str, ...] = ()

    def lookup_keys(self) -> tuple[str, ...]:
        if self._keys:
            return self._keys
        raw_ks = (self.raw, self.clone_stripped, self.repaired_mangled)
        return tuple(k for k in dict.fromkeys((*raw_ks, self.qualified_name, self.leaf_name)) if k)

    def scoped_keys(self) -> tuple[str, ...]:
        ks = self.lookup_keys()
        if "::" not in self.qualified_name:
            return ks
        return tuple(k for k in ks if k != self.leaf_name)


def _strip_wrapper_prefix(seg: str, stub_markers: tuple[str, ...]) -> tuple[str, bool]:
    for m in stub_markers:
        if m and seg.startswith(m):
            rest = seg[len(m) :]
            if rest.startswith("_") and not rest.startswith(("_Z", "__Z")):
                rest = rest[1:]
            if rest:
                return rest, True
    mw = _WRAPPER_SEG_RE.match(seg)
    return (mw.group(2), True) if mw else (seg, False)


def _scan_itanium_template_args(
    sym: str, start: int, ext_ns: Optional[set[str]] = None, *, root_in_ext: bool = False
) -> tuple[int, bool]:
    """Scan an Itanium `<template-args>` `I...E` block, returning `(end_idx, has_user_type)`."""
    n, k, has_user = len(sym), start + 1, False
    frames: list[tuple[str, bool]] = [("I", False)]
    while k < n and frames:
        (top, in_ext), ch = frames[-1], sym[k]
        if ch == "E":
            frames.pop()
            k += 1
            if top == "U":
                while k < n and sym[k].isdigit():
                    k += 1
                if k < n and sym[k] == "_":
                    k += 1
        elif ch == "L":
            if top == "N" and k + 1 < n and sym[k + 1].isdigit():
                k += 1
            elif sym[k : k + 3] == "L_Z":
                ep = sym.find("E", k + 3)
                inner_p = restore_symbol(sym[k + 1 : ep] if ep > k + 1 else sym[k + 1 :])
                if not any(
                    inner_p.qualified_name.startswith(f"{ns}::")
                    for ns in (ext_ns or {"std", "__gnu_cxx"})
                ):
                    has_user = True
                k = (ep + 1) if ep >= 0 else n
            else:
                if k + 1 < n and sym[k + 1].isdigit():
                    has_user = True
                ep = sym.find("E", k + 1)
                k = (ep + 1) if ep >= 0 else n
        elif ch == "B" and k + 1 < n and sym[k + 1].isdigit():
            j = k + 1
            while j < n and sym[j].isdigit():
                j += 1
            k = min(n, j + int(sym[k + 1 : j]))
        elif ch == "N":
            k += 1
            while k < n and sym[k] in "KVrOR":
                k += 1
            if sym[k : k + 2] == "St" or (sym[k : k + 2] == "S_" and root_in_ext):
                frames.append(("N", True))
                k += 2
            elif ch_s := (
                re.match(r"^S[0-9A-Z]+_", sym[k:]) if root_in_ext and not has_user else None
            ):
                frames.append(("N", True))
                k += ch_s.end()
            elif k < n and (
                sym[k].isdigit() or (sym[k] == "L" and k + 1 < n and sym[k + 1].isdigit())
            ):
                if sym[k] == "L":
                    k += 1
                j = k
                while j < n and sym[j].isdigit():
                    j += 1
                slen = int(sym[k:j])
                seg = sym[j : j + slen]
                is_e = ext_ns is not None and seg in ext_ns
                if ext_ns is not None and not is_e:
                    has_user = True
                frames.append(("N", is_e))
                k = min(n, j + slen)
            else:
                frames.append(("N", False))
        elif sym[k : k + 2] == "St":
            k += 2
            if k < n and sym[k].isdigit():
                j = k
                while j < n and sym[j].isdigit():
                    j += 1
                k = min(n, j + int(sym[k:j]))
        elif m_it_dim := re.match(r"^(?:A\d*_|Dv\d*_|DF\d+[_bx]?|S[0-9A-Z]*_|T[0-9]*_)", sym[k:]):
            k += m_it_dim.end()
        elif ch.isdigit():
            j = k
            while j < n and sym[j].isdigit():
                j += 1
            slen = int(sym[k:j])
            seg = sym[j : j + slen]
            if (
                ext_ns is not None
                and not in_ext
                and seg not in ext_ns
                and not seg.startswith(("__half", "__nv_"))
            ):
                has_user = True
            k = min(n, j + slen)
        elif sym[k : k + 2] in ("tl", "il", "cl", "sP", "sr", "DO", "Dt", "DT"):
            frames.append(("X", in_ext))
            k += 2
        elif sym[k : k + 2] == "Ul":
            if not in_ext:
                has_user = True
            frames.append(("U", False))
            k += 2
        elif ch in "IJXFZ":
            frames.append((ch, False))
            k += 1
        else:
            k += 1
    return k, has_user


def _skip_itanium_template_args(sym: str, start: int) -> int:
    end_i = _scan_itanium_template_args(sym, start)[0]
    if end_i >= len(sym) - 2 and sym.startswith(("_ZN", "__ZN")):
        for m_fb in re.finditer(r"E(\d+)([A-Za-z_]\w*)", sym[start + 1 :]):
            ln_d = int(m_fb.group(1))
            id_s = m_fb.group(2)
            if (
                len(id_s) >= ln_d
                and sym[start + 1 + m_fb.start(2) + ln_d : start + 1 + m_fb.start(2) + ln_d + 1]
                == "E"
            ):
                return start + 1 + m_fb.start() + 1
    return end_i


def _decode_and_repair_itanium(
    sym: str, stub_markers: tuple[str, ...]
) -> tuple[str, str, str, bool, bool]:
    pfx = "_Z" if sym.startswith("_Z") else ("__Z" if sym.startswith("__Z") else "")
    if not pfx:
        inner, had_w = _strip_wrapper_prefix(sym, stub_markers)
        if had_w and inner.startswith(("_Z", "__Z")):
            rep, qual, leaf, _, il = _decode_and_repair_itanium(inner, stub_markers)
            return rep, qual or inner, leaf or inner, True, il
        return (inner, inner, inner, True, False) if had_w else (sym, sym, sym, False, False)

    i, n = len(pfx), len(sym)
    if i < n and sym[i] == "Z":
        _, enc_qual, enc_leaf, enc_hw, enc_il = _decode_and_repair_itanium(
            "_" + sym[i:], stub_markers
        )
        if enc_leaf:
            return sym, enc_qual or sym, enc_leaf, enc_hw, (enc_il or "_GLOBAL__N_" in sym)
    if sym[i : i + 2] in ("TI", "TS", "TV", "TT") and i + 2 < n:
        _, ti_qual, ti_leaf, ti_hw, ti_il = _decode_and_repair_itanium(
            "_Z" + sym[i + 2 :], stub_markers
        )
        if ti_leaf:
            return sym, ti_qual or sym, ti_leaf, ti_hw, ti_il
    nested = i < n and sym[i] == "N"
    rparts = ["_Z"]
    if nested:
        rparts.append("N")
        i += 1
        while i < n and sym[i] in "KVrOR":
            rparts.append(sym[i])
            i += 1
    segs: list[str] = []
    had_w = False
    has_il = "_GLOBAL__N_" in sym
    while i < n:
        if nested and sym[i] == "E":
            rparts.append("E")
            i += 1
            break
        if sym[i] == "B" and i + 1 < n and sym[i + 1].isdigit():
            j = i + 1
            while j < n and sym[j].isdigit():
                j += 1
            i = min(n, j + int(sym[i + 1 : j]))
            continue
        if sym[i] == "I" and segs:
            end_i = _skip_itanium_template_args(sym, i)
            rparts.append(sym[i:end_i])
            i = end_i
            if not nested:
                break
            continue
        if sym[i] == "L" and i + 1 < n and sym[i + 1].isdigit():
            has_il = True
            i += 1
        if not sym[i].isdigit():
            if sym[i] == "S" and i + 1 < n and sym[i + 1] in "tabsiod":
                segs.append("std")
                rparts.append(sym[i : i + 2])
                i += 2
                continue
            if sym[i : i + 2] == "cl":
                segs.append("__call__")
                rparts.append("cl")
                i += 2
                continue
            break
        j = i
        while j < n and sym[j].isdigit():
            j += 1
        slen = int(sym[i:j])
        if slen <= 0 or j + slen > n:
            return sym, "", "", False, has_il
        seg, sw = _strip_wrapper_prefix(sym[j : j + slen], stub_markers)
        if sw and seg.startswith(("_Z", "__Z")):
            tail_s = (
                ""
                if (
                    (seg.startswith(("_ZN", "__ZN")) and "E" in seg)
                    or bool(
                        (m_z := re.match(r"^(__?ZL?(\d+))[A-Za-z_]\w*.+$", seg))
                        and len(seg) > len(m_z.group(1)) + int(m_z.group(2))
                    )
                )
                else (sym[j + slen :].removeprefix("E") if nested else sym[j + slen :])
            )
            rep, qual, leaf, _, il2 = _decode_and_repair_itanium(seg + tail_s, stub_markers)
            return rep, qual or seg, leaf or seg, True, (has_il or il2)
        i, had_w = j + slen, (had_w or sw)
        if seg.startswith("_GLOBAL__N_"):
            has_il = True
        else:
            segs.append(seg)
        rparts.append(f"{len(seg)}{seg}")

    rparts.append(sym[i:])
    return (
        ("".join(rparts) if segs else sym),
        "::".join(segs),
        (segs[-1] if segs else ""),
        had_w,
        has_il,
    )


_EMPTY_SYMBOL_PROJECTIONS = SymbolProjections("", "", "", "", "", False, False)


@functools.lru_cache(maxsize=262144)
def _restore_symbol_cached(
    sym: str, clone_suffixes: tuple[str, ...], stub_markers: tuple[str, ...]
) -> SymbolProjections:
    at = sym.find("@")
    no_ver = sym[:at] if at > 0 else sym
    cclean = compile_clone_suffix_re(clone_suffixes).sub("", no_ver)
    rep, qual, leaf, hw, il = _decode_and_repair_itanium(cclean, stub_markers)
    qn, ln = qual or cclean, leaf or cclean
    ks = tuple(k for k in dict.fromkeys((no_ver, cclean, rep, qn, ln)) if k)
    return SymbolProjections(no_ver, cclean, rep, qn, ln, hw, il, ks)


def restore_symbol(sym: str, toolchain_facts: Optional[ToolchainFacts] = None) -> SymbolProjections:
    """Automatically detect encoding, strip version/clone noise, and repair mangled wrappers."""
    if not sym:
        return _EMPTY_SYMBOL_PROJECTIONS
    tf = toolchain_facts or _DEFAULT_FACTS
    return _restore_symbol_cached(sym, tf.clone_suffixes, tf.cuda_stub_markers)


def prepare_cmake_file_api(build_dir: str | Path) -> Path:
    """Create the CMake File API v1 `codemodel-v2` query file prior to configure."""
    qfile = Path(build_dir) / ".cmake" / "api" / "v1" / "query" / "codemodel-v2"
    qfile.parent.mkdir(parents=True, exist_ok=True)
    qfile.write_text("", encoding="utf-8")
    return qfile


@dataclass
class ElfObjectFacts:
    """Toolchain-extracted symbol and relocation facts for one compiled object."""

    object_id: str
    host_arch: str = ""
    has_symtab: bool = False
    defined_symbols: set[str] = field(default_factory=set)
    undefined_symbols: set[str] = field(default_factory=set)
    defined_typeinfos: set[str] = field(default_factory=set)
    typeinfo_bases: set[str] = field(default_factory=set)
    typeinfo_edges: set[tuple[str, str]] = field(default_factory=set)
    exception_typeinfos: set[str] = field(default_factory=set)
    symbol_deps: dict[str, set[str]] = field(default_factory=dict)
    symbol_call_deps: dict[str, set[str]] = field(default_factory=dict)
    symbol_str_literals: dict[str, set[str]] = field(default_factory=dict)
    unscoped_str_literals: set[str] = field(default_factory=set)
    unscoped_deps: set[str] = field(default_factory=set)
    coalescible_refs: set[str] = field(default_factory=set)
    init_called_symbols: set[str] = field(default_factory=set)
    init_data_symbols: set[str] = field(default_factory=set)
    init_got_undef_symbols: set[str] = field(default_factory=set)
    defined_data_symbols: set[str] = field(default_factory=set)
    init_str_literals: set[str] = field(default_factory=set)
    has_unexempt_init_slot: bool = False
    has_implicit_slot_tu: bool = False
    has_unresolved_init_indirect: bool = False
    unresolved_indirect_syms: set[str] = field(default_factory=set)
    global_indirect_syms: set[str] = field(default_factory=set)
    registration_strings: set[str] = field(default_factory=set)
    cuda_kernels: set[str] = field(default_factory=set)
    embedded_cuda_shas: set[bytes] = field(default_factory=set)
    cuda_stub_aliases: set[str] = field(default_factory=set)
    local_call_deps: dict[str, set[str]] = field(default_factory=dict)
    torchbind_prop_dtor_syms: set[str] = field(default_factory=set)
    weak_hook_symbols: set[str] = field(default_factory=set)
    weak_undefined_symbols: set[str] = field(default_factory=set)
    comdat_symbols: set[str] = field(default_factory=set)
    comdat_tu_local_syms: set[str] = field(default_factory=set)
    comdat_fn_sigs: dict[str, str] = field(default_factory=dict)
    local_defined_symbols: set[str] = field(default_factory=set)
    data_obj_refs: dict[str, set[str]] = field(default_factory=dict)
    py_undef_refs: set[str] = field(default_factory=set)
    py_exempt_undef_fns: set[str] = field(default_factory=set)
    py_called_symbols: set[str] = field(default_factory=set)
    py_registrar_syms: set[str] = field(default_factory=set)
    py_registrar_deps: dict[str, set[str]] = field(default_factory=dict)

    def has_runtime_content(self) -> bool:
        """True if the object defines, references, registers, or initializes anything."""
        return bool(
            self.defined_symbols
            or self.undefined_symbols
            or self.local_defined_symbols
            or self.cuda_kernels
            or self.registration_strings
            or self.has_unexempt_init_slot
        )


class _SectionRangeIndex:
    """Exact O(log S) first-in-table-order interval lookup `[start, end)`."""

    __slots__ = ("_starts", "_snapshots")

    def __init__(self, ranges: Iterable[tuple[int, int, str]]) -> None:
        indexed = sorted(
            ((st, oi, ed, nm) for oi, (st, ed, nm) in enumerate(ranges) if ed > st),
            key=lambda x: x[:2],
        )
        self._starts: list[int] = []
        self._snapshots: list[tuple[tuple[int, int, int, str], ...]] = []
        active: list[tuple[int, int, int, str]] = []
        pos, n = 0, len(indexed)
        while pos < n:
            cst = indexed[pos][0]
            active = [it for it in active if it[0] > cst]
            while pos < n and indexed[pos][0] == cst:
                s_st, oi, s_ed, s_nm = indexed[pos]
                ins = bisect.bisect_left(active, oi, key=lambda x: x[1])
                if ins == 0 or active[ins - 1][0] < s_ed:
                    ep = ins
                    while ep < len(active) and active[ep][0] <= s_ed:
                        ep += 1
                    active[ins:ep] = [(s_ed, oi, s_st, s_nm)]
                pos += 1
            self._starts.append(cst)
            self._snapshots.append(tuple(active))

    def find(self, addr: int) -> Optional[tuple[int, int, str]]:
        si = bisect.bisect_right(self._starts, addr) - 1
        if si < 0 or not (snap := self._snapshots[si]) or snap[-1][0] <= addr:
            return None
        s_ed, _oi, s_st, s_nm = snap[bisect.bisect_right(snap, addr, key=lambda x: x[0])]
        return (s_st, s_ed, s_nm)


def _read_elf_defined_symbol_names(elf_path: Path) -> Optional[set[str]]:
    try:
        with elf_path.open("rb") as fp:

            def _read_at(off: int, sz: int) -> bytes:
                fp.seek(off)
                return fp.read(sz)

            syms = iter_elf_symbols(elf_path.stat().st_size, _read_at, require_symtab=True)
            if syms is None:
                return None
            out = {
                nm
                for nm, b, st_t, sx in syms
                if sx
                and nm
                and not nm.startswith((".", "$"))
                and (b in (_STB_GLOBAL, _STB_WEAK) or st_t in (*_FUNC_SYM_TYPES, _STT_OBJECT))
            }
            return out or None
    except OSError:
        return None


def _read_elf_dt_needed_sonames(elf_path: Path) -> set[str]:
    out: set[str] = set()
    try:
        raw = elf_path.read_bytes()
    except OSError:
        return out
    mv = memoryview(raw)
    if (layout := parse_elf_layout(mv[:64], len(mv), lambda o, s: mv[o : o + s])) is None:
        return out
    is64, _, _, sections = layout
    efmt, esz = ("<qQ", 16) if is64 else ("<iI", 8)
    for _, sh_t, _, off, sz, link, _, _ in sections:
        if sh_t == 6 and 0 <= link < len(sections) and off + sz <= len(mv):
            so_d, ssz_d = sections[link][3], sections[link][4]
            if so_d + ssz_d <= len(mv):
                dstr = bytes(mv[so_d : so_d + ssz_d])
                for pos in range(off, off + sz - esz + 1, esz):
                    d_tag, d_val = struct.unpack_from(efmt, mv, pos)
                    if d_tag == 0:
                        break
                    if d_tag == 1 and 0 <= d_val < len(dstr):
                        if sn := read_cstr(dstr, d_val):
                            out.add(posixpath.basename(sn))
    return out


def _lz4_raw_decompress(src: bytes | memoryview, out_len: int) -> bytes:
    out, i, n = bytearray(), 0, len(src)

    def _ext(base: int) -> int:
        nonlocal i
        while base >= 15 and i < n:
            b = src[i]
            i += 1
            base += b
            if b != 255:
                break
        return base

    while i < n and len(out) < out_len:
        tok = src[i]
        i += 1
        lit_l = _ext(tok >> 4) if (tok >> 4) == 15 else (tok >> 4)
        out.extend(src[i : min(n, i + lit_l)])
        i += lit_l
        if i + 2 > n or len(out) >= out_len:
            break
        off = src[i] | (src[i + 1] << 8)
        i += 2
        if off <= 0 or off > len(out):
            break
        m_l = min(out_len - len(out), (_ext(15) if (tok & 0xF) == 15 else (tok & 0xF)) + 4)
        if off >= m_l:
            out.extend(out[len(out) - off : len(out) - off + m_l])
        else:
            for _ in range(m_l):
                out.append(out[-off])
    return bytes(out)


def _iter_fatbin_elf_payloads(fb: bytes) -> Iterator[bytes | memoryview]:
    n_fb, idx = len(fb), 0
    cov_spans: list[tuple[int, int]] = []
    while 0 <= (at_c := fb.find(b"\x50\xed\x55\xba", idx)) <= n_fb - 16:
        _, ver, hsz, fsz = struct.unpack_from("<IHHQ", fb, at_c)
        if ver != 1 or hsz < 16 or fsz <= 0 or at_c + hsz > n_fb:
            idx = at_c + 4
            continue
        p, end_c = at_c + hsz, min(n_fb, at_c + hsz + fsz)
        cov_spans.append((at_c, end_c))
        while p + 64 <= end_c:
            kind, _, ehsz, psize = struct.unpack_from("<HHIQ", fb, p)
            if ehsz < 64 or psize == 0 or p + ehsz + psize > end_c:
                break
            if kind == 2:
                csize, flags, usize = (
                    struct.unpack_from("<I", fb, p + 16)[0],
                    struct.unpack_from("<Q", fb, p + 40)[0],
                    struct.unpack_from("<Q", fb, p + 56)[0],
                )
                pay = memoryview(fb)[p + ehsz : p + ehsz + (csize if 0 < csize <= psize else psize)]
                if (
                    len(pay) >= 64
                    and bytes(pay[:4]) == _ELF_MAGIC
                    and int.from_bytes(pay[18:20], "little") == _EM_CUDA
                ):
                    yield pay
                elif 64 < usize <= (1 << 27) and len(pay) >= 4:
                    dec = b""
                    if (
                        bytes(pay[:4]) == b"\x28\xb5\x2f\xfd"
                        and (zlib := _load_libzstd()) is not None
                    ):
                        bz = ctypes.create_string_buffer(usize)
                        rc_z = zlib.ZSTD_decompress(bz, usize, bytes(pay), len(pay))
                        if not zlib.ZSTD_isError(rc_z) and 64 <= rc_z <= usize:
                            dec = bz.raw[:rc_z]
                    elif flags & 0x2000:
                        dec = _lz4_raw_decompress(pay, usize)
                    if (
                        len(dec) >= 64
                        and dec[:4] == _ELF_MAGIC
                        and int.from_bytes(dec[18:20], "little") == _EM_CUDA
                    ):
                        yield dec
            p += ehsz + psize
        idx = max(at_c + 4, end_c)
    pos = 0
    while 0 <= (at := fb.find(_ELF_MAGIC, pos)) <= n_fb - 64:
        hit_end = max((ce for cs, ce in cov_spans if cs <= at < ce), default=-1)
        if hit_end >= 0:
            pos = max(at + 4, hit_end)
            continue
        pos = at + 4
        if int.from_bytes(fb[at + 18 : at + 20], "little") == _EM_CUDA:
            sub_mv = memoryview(fb)[at:]
            if lay_c := parse_elf_layout(sub_mv[:64], len(sub_mv), lambda o, s: sub_mv[o : o + s]):
                is64_c, _, _, secs_c = lay_c
                (ph_o, sh_o), (phes, phn, shes, _) = (
                    struct.unpack_from("<QQ" if is64_c else "<II", sub_mv, 32 if is64_c else 28),
                    struct.unpack_from("<HHHH", sub_mv, 54 if is64_c else 42),
                )
                p_ends: list[int] = []
                if ph_o + phn * phes <= len(sub_mv) and phes >= (40 if is64_c else 20):
                    for pi in range(phn):
                        pb = ph_o + pi * phes
                        p_off_i = struct.unpack_from(
                            "<Q" if is64_c else "<I", sub_mv, pb + (8 if is64_c else 4)
                        )[0]
                        p_fsz_i = struct.unpack_from(
                            "<Q" if is64_c else "<I", sub_mv, pb + (32 if is64_c else 16)
                        )[0]
                        p_ends.append(p_off_i + p_fsz_i)
                elen = max(
                    [
                        64 if is64_c else 52,
                        ph_o + phn * phes,
                        sh_o + len(secs_c) * shes,
                        *(o_c + s_c for _, t_c, _, o_c, s_c, *_ in secs_c if t_c != _SHT_NOBITS),
                        *p_ends,
                    ]
                )
                if elen <= len(sub_mv):
                    pos = at + elen
                    yield sub_mv[:elen]
                    continue
            yield sub_mv


def _scan_elf_embedded_cuda(
    data: bytes | memoryview, object_id: str, tc: ToolchainFacts
) -> tuple[set[bytes], set[str]]:
    mv = memoryview(data)
    if (layout := parse_elf_layout(mv[:64], len(mv), lambda o, s: mv[o : o + s])) is None:
        return set(), set()
    _, _, e_shstrndx, sections = layout
    shstr = b""
    if sections and 0 <= e_shstrndx < len(sections):
        so_sh, ssz_sh = sections[e_shstrndx][3], sections[e_shstrndx][4]
        if 0 <= so_sh and so_sh + ssz_sh <= len(mv):
            shstr = bytes(mv[so_sh : so_sh + ssz_sh])
    shas: set[bytes] = set()
    kerns: set[str] = set()
    for s_tup in sections:
        sh_t, sh_f_e, off, sz = s_tup[1], s_tup[2], s_tup[3], s_tup[4]
        sn = read_cstr(shstr, s_tup[0]) if shstr else ""
        if (
            sh_t == _SHT_PROGBITS
            and sz >= 64
            and 0 <= off
            and off + sz <= len(mv)
            and not (sh_f_e & _SHF_EXECINSTR)
            and not sn.startswith((".debug", ".eh_frame", ".comment", ".rodata.str"))
        ):
            is_fb_s = "fatbin" in sn or "nv_fatb" in sn or sn.startswith(".rodata.tllm_incbin")
            sec_mv = mv[off : off + sz]
            if is_fb_s or bytes(sec_mv).find(_ELF_MAGIC) >= 0:
                for emb_b in _iter_fatbin_elf_payloads(bytes(sec_mv)):
                    shas.add(hashlib.sha256(emb_b).digest())
                    if emb := parse_elf_bytes(emb_b, f"{object_id}@fatbin", tc):
                        kerns |= emb.cuda_kernels
    return shas, kerns


def parse_elf_bytes(
    data: bytes | memoryview, object_id: str, toolchain_facts: Optional[ToolchainFacts] = None
) -> Optional[ElfObjectFacts]:
    """Parse a 32/64-bit little-endian ELF `.o`, `.so`, or `.cubin` buffer."""
    tc, mv = (toolchain_facts or _DEFAULT_FACTS), memoryview(data)
    if (layout := parse_elf_layout(mv[:64], len(mv), lambda o, s: mv[o : o + s])) is None:
        return None
    is64, e_machine, e_shstrndx, sections = layout
    rela_fmt, rel_fmt = ("<QQq", "<QQ") if is64 else ("<IIi", "<II")
    shstr = b""
    if sections:
        if not (0 <= e_shstrndx < len(sections)):
            return None
        so_sh, ssz_sh = sections[e_shstrndx][3], sections[e_shstrndx][4]
        if so_sh < 0 or so_sh + ssz_sh > len(mv):
            return None
        shstr = bytes(mv[so_sh : so_sh + ssz_sh])
    sec_names = [read_cstr(shstr, s[0]) if shstr else "" for s in sections]
    symtab_xindex: dict[int, list[int]] = {}
    for _, sh_t, _, off, sz, sh_link, _, _ in sections:
        if sh_t == _SHT_SYMTAB_SHNDX:
            if off < 0 or off + sz > len(mv) or sz % 4 != 0 or not (0 <= sh_link < len(sections)):
                return None
            symtab_xindex[sh_link] = list(struct.unpack_from(f"<{sz // 4}I", mv, off))

    facts = ElfObjectFacts(object_id, {62: "x86_64", 183: "aarch64"}.get(e_machine, ""))
    is_cubin = e_machine == _EM_CUDA
    sym_tables: dict[int, list[tuple[str, int, int, int, int, int, int]]] = {}
    zti_rngs: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
    func_rngs: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
    sym_rngs: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
    raw_data_rngs: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
    def_by_sec: dict[int, set[str]] = defaultdict(set)
    unbounded_secs: set[int] = set()
    local_all: set[str] = set()
    hidden_fn_syms: set[str] = set()
    wptr_def_syms: set[str] = set()
    py_inits: list[str] = []
    sized_objs: list[str] = []
    meta_pfxs = ("_ZTI", "_ZTV", "_ZTS", "_ZGV", "DW.ref.")
    cd_secs = {
        si
        for si, (_, _, sf, _, _, _, _, _) in enumerate(sections)
        if (sf & _SHF_GROUP) or sec_names[si].startswith(".gnu.linkonce.")
    }

    for sec_i, (_, sh_t, _, off, sz, link, _, entsz) in enumerate(sections):
        if sh_t not in (_SHT_SYMTAB, _SHT_DYNSYM):
            continue
        if off < 0 or off + sz > len(mv) or not (0 <= link < len(sections)):
            return None
        so, ssz = sections[link][3], sections[link][4]
        if so < 0 or so + ssz > len(mv):
            return None
        strtab, xidx = bytes(mv[so : so + ssz]), symtab_xindex.get(sec_i)
        if not strtab:
            return None
        try:
            raw_entries = list(
                iter_symtab_entries(mv[off : off + sz], strtab, is64, entsz, xidx, strict=True)
            )
        except ValueError:
            return None
        table: list[tuple[str, int, int, int, int, int, int]] = []
        for raw_nm, st_b, st_t, shx, val, st_sz, st_o in raw_entries:
            proj = restore_symbol(raw_nm, tc) if raw_nm else _EMPTY_SYMBOL_PROJECTIONS
            nm = proj.raw
            table.append((nm, st_b, st_t, shx, val, st_sz, st_o))
            if not nm:
                continue
            is_glob = st_b in (_STB_GLOBAL, _STB_WEAK, 10)
            is_vt = st_t in (_STT_FUNC, _STT_GNU_IFUNC, _STT_OBJECT, 6)
            if shx == _SHN_UNDEF:
                if is_glob:
                    facts.undefined_symbols.add(nm)
                    sys_w = nm.startswith(tc.sys_weak_undef_prefixes) or nm.startswith(
                        tc.std_or_framework_mangled_prefixes
                    )
                    if st_b == _STB_WEAK and not is_cubin and not sys_w:
                        if is_vt or st_t == _STT_NOTYPE:
                            facts.weak_undefined_symbols.add(nm)
                continue
            if not (shx < _SHN_LORESERVE or xidx is not None):
                continue

            in_b = 0 <= shx < len(sections)
            sf = sections[shx][2] if in_b else 0
            is_ex = bool(sf & _SHF_EXECINSTR)
            is_alloc_d = (
                in_b
                and not is_ex
                and bool(sf & _SHF_ALLOC)
                and st_t in (_STT_OBJECT, _STT_NOTYPE, 6)
                and not sec_names[shx].startswith((".debug", ".eh_frame", ".note", ".comment"))
            )
            is_cd = shx in cd_secs
            if is_cubin:
                if st_t == _STT_FUNC and (st_o & _STO_CUDA_ENTRY):
                    facts.cuda_kernels.add(nm)
                continue
            if "TORCH_LIBRARY" in nm:
                if m_tl := re.search(
                    r"TORCH_LIBRARY(?:_FRAGMENT|_IMPL)?_(?:static_)?init_([A-Za-z_][A-Za-z0-9_]*?)(?:_\d+)?(?:$|E)",
                    nm,
                ):
                    facts.registration_strings.add(m_tl.group(1))
            if is_glob:
                facts.defined_symbols.add(nm)
                def_by_sec[shx].add(nm)
                if is_cd:
                    facts.comdat_symbols.add(nm)
                if nm.startswith("_ZTI"):
                    facts.defined_typeinfos.add(nm)
                if not is_cubin:
                    if is_ex and st_t in _FUNC_SYM_TYPES and (st_o & 3) != 0 and not is_cd:
                        hidden_fn_syms.add(nm)
                    if (
                        is_alloc_d
                        and (sf & _SHF_WRITE)
                        and not (sf & 0x400)
                        and not sec_names[shx].startswith(".data.rel.ro")
                        and (st_sz >= (8 if is64 else 4) or (st_sz == 0 and st_t == _STT_NOTYPE))
                        and not nm.startswith(meta_pfxs)
                        and not _is_framework_or_abi_sym(nm, tc)
                        and not tc.init_ignored_data_re.match(nm)
                    ):
                        wptr_def_syms.add(nm)
                    if proj.had_stub_wrapper:
                        facts.cuda_stub_aliases.update(
                            f"{k}\t{nm}"
                            for k in proj.lookup_keys()
                            if k != nm and ("::" not in proj.qualified_name or k != proj.leaf_name)
                        )
                    if st_b == _STB_WEAK and is_vt and in_b and not is_cd:
                        if not nm.startswith(
                            (
                                *meta_pfxs,
                                *tc.cxx_abi_prefixes,
                                *tc.std_or_framework_mangled_prefixes,
                            )
                        ):
                            facts.weak_hook_symbols.update(
                                s for s in (nm, proj.qualified_name, proj.leaf_name) if s
                            )
                    if is_ex and st_t in _FUNC_SYM_TYPES:
                        if _PY_MOD_INIT_SYM_RE.match(nm) or _PY_MOD_INIT_SYM_RE.match(
                            proj.leaf_name
                        ):
                            py_inits.append(nm)
            else:
                local_all.add(nm)
                if not is_cubin:
                    if (
                        (is_vt or is_alloc_d)
                        and not nm.startswith((".", "$", *meta_pfxs))
                        and not proj.had_stub_wrapper
                    ):
                        if not tc.compiler_synth_init_re.match(nm):
                            facts.local_defined_symbols.add(nm)
                    if any(m in nm for m in tc.cuda_stub_markers) and (
                        ml := _LOCAL_STATIC_SYM_RE.match(nm)
                    ):
                        ss = ml.group(2)[: int(ml.group(1))]
                        ps_l = restore_symbol(ss, tc)
                        facts.cuda_stub_aliases.update(
                            f"{k}\t{ss}"
                            for k in ps_l.lookup_keys()
                            if ("::" not in ps_l.qualified_name or k != ps_l.leaf_name)
                        )
                    elif st_t in _FUNC_SYM_TYPES:
                        if proj.had_stub_wrapper or (
                            proj.repaired_mangled != proj.clone_stripped
                            and not nm.startswith("_ZL")
                        ):
                            facts.cuda_stub_aliases.update(
                                f"{k}\t{nm}"
                                for k in proj.lookup_keys()
                                if k != nm
                                and ("::" not in proj.qualified_name or k != proj.leaf_name)
                            )

            if nm.startswith("_ZTI"):
                zti_rngs[shx].append((val, val + max(st_sz, 1), nm))
            named = not nm.startswith((".", "$"))
            if is_ex:
                if named and st_t in _FUNC_SYM_TYPES and st_sz > 0:
                    func_rngs[shx].append((val, val + st_sz, nm))
                    sym_rngs[shx].append((val, val + st_sz, nm))
                elif named and (st_t in _FUNC_SYM_TYPES or st_t == _STT_NOTYPE):
                    if nm.startswith(("_ZTH", "__tls_init")):
                        end_tls = max(val + 1, sections[shx][4])
                        func_rngs[shx].append((val, end_tls, nm))
                        sym_rngs[shx].append((val, end_tls, nm))
                    else:
                        unbounded_secs.add(shx)
            elif (is_vt or is_alloc_d) and named:
                raw_data_rngs[shx].append((val, st_sz, nm))
                if is_glob and (st_t == _STT_OBJECT or is_alloc_d) and in_b:
                    facts.defined_data_symbols.add(nm)
                    if st_sz > 0:
                        sized_objs.append(nm)
        if len(table) > 1 or any(t_e[0] or t_e[3] for t_e in table):
            facts.has_symtab = True
        sym_tables[sec_i] = table
    for dshx, dentries in raw_data_rngs.items():
        s_starts = sorted({v_s for v_s, _, _ in dentries})
        dsec_sz = sections[dshx][4] if 0 <= dshx < len(sections) else 0
        for v_s, sz_s, nm_s in dentries:
            end_s = (
                (v_s + sz_s)
                if sz_s > 0
                else (
                    s_starts[bi_s]
                    if (bi_s := bisect.bisect_right(s_starts, v_s)) < len(s_starts)
                    else dsec_sz
                )
            )
            sym_rngs[dshx].append((v_s, max(v_s + 1, end_s), nm_s))

    if not is_cubin:
        shoff_e = struct.unpack_from("<Q" if is64 else "<I", mv, 40 if is64 else 32)[0]
        shent_e = struct.unpack_from("<H", mv, 58 if is64 else 46)[0]
        al_off_e, al_fmt_e = (48, "<Q") if is64 else (32, "<I")
        for si, (_, _, sh_f, so, ssz, _, _, _) in enumerate(sections):
            sn = sec_names[si]
            if (
                not (sh_f & _SHF_EXECINSTR)
                or ssz == 0
                or si in unbounded_secs
                or sn in (".init", ".fini")
                or sn.startswith(".plt")
            ):
                continue
            rl_s = sorted(func_rngs.get(si, ()), key=lambda r: r[:2])
            sh_al = (
                struct.unpack_from(al_fmt_e, mv, shoff_e + si * shent_e + al_off_e)[0]
                if shoff_e > 0
                and shent_e >= al_off_e + (8 if is64 else 4)
                and shoff_e + (si + 1) * shent_e <= len(mv)
                else 16
            )
            align_pad = max(0, min(15, int(sh_al or 1) - 1))
            if (
                so + ssz > len(mv)
                or not rl_s
                or rl_s[0][0] > 0
                or any(fst < 0 or fed > ssz for fst, fed, _ in rl_s)
            ):
                unbounded_secs.add(si)
                continue
            cur_end = 0
            for fst, fed, _ in rl_s:
                if fst > cur_end + align_pad:
                    unbounded_secs.add(si)
                    break
                cur_end = max(cur_end, fed)
            if si not in unbounded_secs and ssz > cur_end + align_pad:
                unbounded_secs.add(si)

    rodata: dict[int, memoryview] = {}
    for i, (_, t, f, o, s, _, _, _) in enumerate(sections):
        if (
            t == _SHT_PROGBITS
            and (f & 6) == 2
            and o + s <= len(mv)
            and sec_names[i].startswith(".rodata")
            and not sec_names[i].startswith(".rodata.tllm_incbin")
        ):
            rodata[i] = mv[o : o + s]
    relocs_by_sec: dict[int, list[Any]] = defaultdict(list)
    callee_saved_got_offs: dict[int, set[int]] = defaultdict(set)
    arm_got_br_offs: dict[int, set[int]] = defaultdict(set)
    x86_pcr = (_R_X86_64_PC32, _R_X86_64_PLT32, *_X86_64_GOTPCREL_TYPES)
    for _, sh_t, sh_f_r, off, sz, link, info, entsz in sections:
        if sh_t not in (_SHT_RELA, _SHT_REL):
            continue
        tbl = sym_tables.get(link)
        if not tbl or off < 0 or off + sz > len(mv) or not (0 <= info < len(sections)):
            return None
        if info == 0 and not (sh_f_r & 2):
            return None
        to, tsz = sections[info][3], sections[info][4]
        if sections[info][1] != 8 and (to < 0 or to + tsz > len(mv)):
            return None
        is_rela = sh_t == _SHT_RELA
        fmt = rela_fmt if is_rela else rel_fmt
        min_rsz = struct.calcsize(fmt)
        step = max(entsz, min_rsz)
        if (0 < entsz < min_rsz) or (step > 0 and sz % step != 0):
            return None
        for i in range(sz // step):
            vs = struct.unpack_from(fmt, mv, off + i * step)
            ro, ri, ra = (vs[0], vs[1], vs[2]) if is_rela else (*vs, 0)
            s_i, rt = ((ri >> 32), (ri & 0xFFFFFFFF)) if is64 else ((ri >> 8), (ri & 0xFF))
            if not (0 <= s_i < len(tbl)):
                return None
            snm, _, st_t, shx, sval, _, _ = tbl[s_i]
            ic = ig = False
            if e_machine == _EM_X86_64:
                ic, ig = rt in _X86_64_BRANCH_TYPES, rt in _X86_64_GOT_ADDR_TYPES
                if (
                    rt == _R_X86_64_PC32
                    and 0 < shx < len(sections)
                    and (sections[shx][2] & _SHF_EXECINSTR)
                    and 0 <= info < len(sections)
                    and (sections[info][2] & _SHF_EXECINSTR)
                ):
                    t_so, t_ssz = sections[info][3], sections[info][4]
                    if ro >= 1 and ro <= t_ssz and t_so + ro <= len(mv):
                        if mv[t_so + ro - 1] in (0xE8, 0xE9) or (
                            ro >= 2
                            and mv[t_so + ro - 2] == 0x0F
                            and 0x80 <= mv[t_so + ro - 1] <= 0x8F
                        ):
                            ic = True
                if (
                    rt in (9, 42)
                    or (rt == 2 and ro >= 2 and to + ro <= len(mv) and mv[to + ro - 2] == 0x8D)
                ) and 0 <= info < len(sections):
                    t_so, t_ssz = sections[info][3], sections[info][4]
                    if ro >= 2 and ro <= t_ssz and t_so + ro <= len(mv):
                        modrm_b = mv[t_so + ro - 1]
                        rex_b = (
                            mv[t_so + ro - 3]
                            if ro >= 3 and (mv[t_so + ro - 3] & 0xF0) == 0x40
                            else 0
                        )
                        dst_reg = (((rex_b >> 2) & 1) << 3) | ((modrm_b >> 3) & 7)
                        if dst_reg in (3, 5, 12, 13, 14, 15):
                            callee_saved_got_offs[info].add(ro)
            elif e_machine == _EM_AARCH64:
                ic, ig = rt in _AARCH64_BRANCH_TYPES, rt in _AARCH64_GOT_TYPES
                if (ig or rt in (275, 277)) and 0 <= info < len(sections):
                    t_so, t_ssz = sections[info][3], sections[info][4]
                    if 0 <= ro and ro + 4 <= t_ssz and t_so + ro + 4 <= len(mv):
                        (arm_w,) = struct.unpack_from("<I", mv, t_so + ro)
                        arm_rd = arm_w & 0x1F
                        if 19 <= arm_rd <= 28:
                            callee_saved_got_offs[info].add(ro)
                        if (
                            rt == 312
                            and (sections[info][2] & _SHF_EXECINSTR)
                            and (arm_w & 0xFFC00000) == 0xF9400000
                        ):
                            for step_a in range(4, 20, 4):
                                if ro + step_a + 4 > t_ssz or t_so + ro + step_a + 4 > len(mv):
                                    break
                                (nx_w,) = struct.unpack_from("<I", mv, t_so + ro + step_a)
                                if (nx_w & 0xFFFFFC1F) in (0xD63F0000, 0xD61F0000) and (
                                    (nx_w >> 5) & 0x1F
                                ) == arm_rd:
                                    ic = True
                                    ig = False
                                    arm_got_br_offs[info].add(ro + step_a)
                                    break
                                if (
                                    (nx_w & 0xFC000000) in (0x14000000, 0x94000000)
                                    or (nx_w & 0xFF000000)
                                    in (0x54000000, 0x34000000, 0x35000000, 0xB4000000, 0xB5000000)
                                    or (nx_w & 0xFFFFFC1F) in (0xD63F0000, 0xD61F0000, 0xD65F0000)
                                    or (nx_w & 0x1F) == arm_rd
                                ):
                                    break
            pcr = e_machine == _EM_X86_64 and rt in x86_pcr
            pcr_bias = 4
            if pcr and 0 <= info < len(sections) and (sections[info][2] & _SHF_EXECINSTR):
                t_so_p, t_ssz_p = sections[info][3], sections[info][4]
                if (
                    ro >= 2
                    and ro <= t_ssz_p
                    and t_so_p + ro <= len(mv)
                    and (mv[t_so_p + ro - 1] & 0xC7) == 0x05
                ):
                    op_p = mv[t_so_p + ro - 2]
                    has_66 = ro >= 3 and mv[t_so_p + ro - 3] == 0x66
                    if op_p in (0x80, 0x83, 0xC6, 0x6B):
                        pcr_bias = 5
                    elif op_p in (0x81, 0xC7, 0x69) or (
                        op_p == 0xF7 and ((mv[t_so_p + ro - 1] >> 3) & 7) in (0, 1)
                    ):
                        pcr_bias = 6 if has_66 else 8
                    elif op_p == 0xF6 and ((mv[t_so_p + ro - 1] >> 3) & 7) in (0, 1):
                        pcr_bias = 5
            ea = (ra + pcr_bias) if (st_t == _STT_SECTION and pcr) else ra
            tso = ea if st_t == _STT_SECTION else (sval + ra + (pcr_bias if pcr else 0))
            relocs_by_sec[info].append((ro, snm, st_t, shx, ea, tso, ic, ig))
            if snm and not snm.startswith((".", "$")):
                facts.undefined_symbols.add(snm)
                if snm in facts.comdat_symbols or snm in facts.weak_hook_symbols:
                    facts.coalescible_refs.add(snm)

    sym_idx = {s: _SectionRangeIndex(r) for s, r in sym_rngs.items()}
    func_idx = {s: _SectionRangeIndex(r) for s, r in func_rngs.items()}
    ns_func_idx: dict[int, _SectionRangeIndex] = {}
    for s, r in func_rngs.items():
        ns_func_idx[s] = _SectionRangeIndex(
            (a, b, n) for a, b, n in r if n and not tc.compiler_synth_init_re.match(n)
        )
    zti_idx = {s: _SectionRangeIndex(r) for s, r in zti_rngs.items()}
    fn_rng: dict[tuple[int, str], tuple[int, int]] = {}
    for s, rl in func_rngs.items():
        for a, b, n in rl:
            fn_rng.setdefault((s, n), (a, b))
    sym_rng = {(s, n): (a, b) for s, rl in sym_rngs.items() for a, b, n in reversed(rl)}
    ptr_sz = 8 if is64 else 4
    aarch64_no_plt = e_machine == _EM_AARCH64 and not any(
        r_x[6] and r_x[3] == _SHN_UNDEF
        for si_x, rl_x in relocs_by_sec.items()
        if 0 <= si_x < len(sections) and (sections[si_x][2] & _SHF_EXECINSTR)
        for r_x in rl_x
    )

    rt_data_keys: set[tuple[int, int]] = set()
    rt_data_syms: set[str] = set()
    rt_key_own: dict[tuple[int, int], str] = {}
    data_reloc_fns: set[str] = set()
    pure_loc = local_all - facts.defined_symbols
    z_ns = [
        f"_ZTI{p[2:]}"
        for p in tc.std_or_framework_mangled_prefixes
        if p.startswith("_ZN") and p != "_ZNSt"
    ]
    ext_zti = ("_ZTIN10__cxxabiv1", *z_ns)
    cd_skip = ("startup", "unlikely", "hot", "cold", "str1")

    non_cd_defs = facts.defined_symbols - facts.comdat_symbols

    def _is_tu_local_cal(cal_nm: str) -> bool:
        if cal_nm not in pure_loc:
            return False
        cp = restore_symbol(cal_nm, tc)
        if cp.has_internal_linkage or cp.clone_stripped in non_cd_defs:
            return True
        if cp.clone_stripped in facts.comdat_symbols:
            return False
        if cp.clone_stripped != cp.raw and cp.clone_stripped.startswith("_Z"):
            return False
        if cal_nm.startswith(("_ZZN", "_ZGVZN", "_ZZZ", "_ZGVZZ")):
            return False
        return True

    touches_unbounded: set[str] = set()
    sec_tb_events: dict[int, list[tuple[int, str, str]]] = defaultdict(list)
    for tsec, rels in relocs_by_sec.items():
        sn = sec_names[tsec] if 0 <= tsec < len(sec_names) else ""
        if sn.startswith((".init_array", ".ctors", ".debug", ".eh_frame")):
            continue
        is_ex_t = bool(sections[tsec][2] & _SHF_EXECINSTR)
        cd_own = ""
        if tsec in cd_secs:
            for p in (".text.", ".data.rel.ro.", ".rodata."):
                if sn.startswith(p) and (c := sn[len(p) :]) and not c.startswith(cd_skip):
                    cd_own = c
                    break
        oidx, zidx = sym_idx.get(tsec), zti_idx.get(tsec)
        sec_zti = sn.split(".data.rel.ro.", 1)[1] if ".data.rel.ro._ZTI" in sn else None
        last_ro_str = ""
        pend_prop_cbs: set[str] = set()
        last_def_batch: tuple[str, set[str]] = ("", set())
        prev_def_batch: tuple[str, set[str]] = ("", set())
        pend_tb_cap_q = ""
        for ro, snm, st_t, shx, add, tof, ic, ig in sorted(rels, key=lambda r_it: r_it[0]):
            if snm.startswith("_ZTI"):
                zh = zidx.find(ro) if (sec_zti is None and zidx) else None
                oz = sec_zti or (zh[2] if zh else None)
                if oz and oz != snm:
                    if snm.startswith(("_ZTISt", "_ZTINSt")):
                        facts.exception_typeinfos.add(oz)
                    elif not snm.startswith(ext_zti):
                        facts.defined_typeinfos.add(oz)
                        facts.typeinfo_bases.add(snm)
                        facts.typeinfo_edges.add((oz, snm))
            oh = oidx.find(ro) if oidx else None
            own = oh[2] if oh else cd_own
            if is_ex_t and not own:
                unbounded_secs.add(tsec)
            if (
                not ic
                and snm
                and not snm.startswith(
                    (
                        ".",
                        "$",
                        "_Zdl",
                        "_Znw",
                        "_ZTV",
                        "_ZTI",
                        "_ZTS",
                        "__cxa_",
                        "__gxx_",
                        "__stack_chk",
                        "__tls_",
                        "__aeabi_",
                        "__dso_handle",
                    )
                )
            ):
                if "Ul" in snm or not _is_framework_or_abi_sym(snm, tc):
                    pend_prop_cbs.add(snm)
            elif (
                not ic
                and st_t == _STT_SECTION
                and 0 < shx < len(sections)
                and (sections[shx][2] & _SHF_EXECINSTR)
                and shx in func_idx
            ):
                if (
                    (l_fh := func_idx[shx].find(max(0, add)))
                    and l_fh[2]
                    and not _is_framework_or_abi_sym(l_fh[2], tc)
                ):
                    pend_prop_cbs.add(l_fh[2])
            if m_cap := re.search(r"_ZTIN3c1014tagged_capsuleI(N.+E|\d+[A-Za-z_]\w*)EE", snm):
                if cap_q := restore_symbol(f"_Z{m_cap.group(1)}", tc).qualified_name:
                    facts.torchbind_prop_dtor_syms.add(f"__tb_dtor_cls__:{cap_q}")
                    facts.registration_strings.add(f"__tb_cpp_cls__:{cap_q}")
                    pend_tb_cap_q = cap_q
            if "N5torch7Library6class_I" in snm:
                if m_tbc := re.search(r"N5torch7Library6class_I(N.+?E|\d+[A-Za-z_]\w*)E", snm):
                    if cpp_q := restore_symbol(f"_Z{m_tbc.group(1)}", tc).qualified_name:
                        facts.torchbind_prop_dtor_syms.add(f"__tb_dtor_cls__:{cpp_q}")
                        facts.registration_strings.add(f"__tb_cpp_cls__:{cpp_q}")
                        sec_tb_events[tsec].append((ro, "cls", cpp_q))
                        if last_ro_str and last_ro_str != "class_":
                            facts.registration_strings.add(f"__tb_py2cpp__:{last_ro_str}\t{cpp_q}")
                pend_tb_cap_q = ""
                pend_prop_cbs.clear()
                last_def_batch = ("", set())
                prev_def_batch = ("", set())
            elif pend_tb_cap_q and "N5torch6detail10class_baseC" in snm:
                sec_tb_events[tsec].append((ro, "cls", pend_tb_cap_q))
                facts.registration_strings.add(f"__tb_cpp_cls__:{pend_tb_cap_q}")
                if last_ro_str and last_ro_str != "class_":
                    facts.registration_strings.add(f"__tb_py2cpp__:{last_ro_str}\t{pend_tb_cap_q}")
                pend_tb_cap_q = ""
                pend_prop_cbs.clear()
                last_def_batch = ("", set())
                prev_def_batch = ("", set())
            elif last_ro_str and any(
                k_op in snm
                for k_op in ("Library4_def", "Library5_impl", "parseSchema", "RegisterOperators")
            ):
                op_head = last_ro_str.split("(", 1)[0].strip()
                if "::" in op_head:
                    facts.registration_strings.add(f"__torch_op_qual__:{op_head.split('.', 1)[0]}")
                else:
                    op_leaf_s = op_head.split(".")[0]
                    facts.registration_strings.add(f"__torch_op_leaf__:{op_leaf_s}")
                    own_for_ns = restore_symbol(
                        own
                        or (
                            (func_idx[tsec].find(ro) or ("", "", ""))[2] if tsec in func_idx else ""
                        ),
                        tc,
                    ).leaf_name
                    m_tl_ns = (
                        re.search(
                            r"TORCH_LIBRARY_IMPL_(?:static_)?init_([A-Za-z_][A-Za-z0-9_]*)_[A-Za-z0-9]+_\d+$",
                            own_for_ns,
                        )
                        or re.search(
                            r"TORCH_LIBRARY_FRAGMENT_(?:static_)?init_([A-Za-z_][A-Za-z0-9_]*)_\d+$",
                            own_for_ns,
                        )
                        or re.search(
                            r"TORCH_LIBRARY_(?:static_)?init_([A-Za-z_][A-Za-z0-9_]*)$", own_for_ns
                        )
                    )
                    if m_tl_ns and op_leaf_s:
                        facts.registration_strings.add(
                            f"__torch_op_qual__:{m_tl_ns.group(1)}::{op_leaf_s}"
                        )
                sec_tb_events[tsec].append((ro, "sep", ""))
                pend_prop_cbs.clear()
                last_def_batch = ("", set())
                prev_def_batch = ("", set())
            elif ic and ("addMethod" in snm or ("N5torch6class_" in snm and "3defI" in snm)):
                sec_tb_events[tsec].append((ro, "sep", ""))
                pend_prop_cbs.clear()
                last_def_batch = ("", set())
                prev_def_batch = ("", set())
            elif (ic and "defineMethod" in snm) or (
                (ic or (aarch64_no_plt and ig))
                and any(kn in snm for kn in ("nb_func_new", "nb_method_new", "cpp_function"))
            ):
                sec_tb_events[tsec].append((ro, "sep", ""))
                cur_cbs = set(pend_prop_cbs) | ({snm} if "Ul" in snm else set())
                prev_def_batch = last_def_batch
                last_def_batch = (own, cur_cbs)
                pend_prop_cbs.clear()
            elif (ic or (aarch64_no_plt and ig)) and any(
                kp in snm
                for kp in (
                    "addProperty",
                    "def_property",
                    "def_readonly",
                    "def_readwrite",
                    "def_prop_ro",
                    "def_prop_rw",
                    "def_rw",
                    "def_ro",
                    "property_install",
                )
            ):
                sec_tb_events[tsec].append((ro, "sep", ""))
                facts.torchbind_prop_dtor_syms |= pend_prop_cbs
                if own and last_def_batch[0] == own:
                    facts.torchbind_prop_dtor_syms |= last_def_batch[1]
                    if prev_def_batch[0] == own:
                        facts.torchbind_prop_dtor_syms |= prev_def_batch[1]
                pend_prop_cbs.clear()
                last_def_batch = ("", set())
                prev_def_batch = ("", set())
            if shx in rodata and 0 <= tof <= len(rodata[shx]):
                rb = rodata[shx]
                eff_tof = tof
                if (
                    (eff_tof == len(rb) or rb[eff_tof] == 0)
                    and eff_tof > 0
                    and rb[eff_tof - 1] != 0
                ):
                    k = eff_tof - 1
                    while (
                        k > 0 and rb[k - 1] != 0 and (chr(rb[k - 1]).isalnum() or rb[k - 1] == 95)
                    ):
                        k -= 1
                    if k == 0 or rb[k - 1] == 0:
                        eff_tof = k
                if sec_names[shx].startswith(".rodata.cst"):
                    csz_r = int(sections[shx][7] or 16)
                    if 0 <= eff_tof and eff_tof + csz_r <= len(rb):
                        cchunk = bytes(rb[eff_tof : eff_tof + csz_r]).split(b"\x00", 1)[0]
                        if (
                            len(cchunk) >= 8
                            and (cs_lit := cchunk.decode("ascii", "ignore"))
                            and len(cs_lit) == len(cchunk)
                            and _EXPORT_IDENT_CSTR_RE.match(cs_lit)
                        ):
                            (
                                facts.symbol_str_literals.setdefault(own, set())
                                if own
                                else facts.unscoped_str_literals
                            ).add(f"__ro_pfx__:{cs_lit}")
                elif 0 <= eff_tof < len(rb) and (lit := read_cstr(rb, eff_tof)):
                    if _EXPORT_IDENT_CSTR_RE.match(lit):
                        last_ro_str = lit
                        sec_tb_events[tsec].append((ro, "lit", lit))
                        (
                            facts.symbol_str_literals.setdefault(own, set())
                            if own
                            else facts.unscoped_str_literals
                        ).add(lit)
                    elif "(" in lit and '("' not in lit and (im_l := _IDENT_PREFIX_RE.match(lit)):
                        last_ro_str = im_l.group(1)
                        (
                            facts.symbol_str_literals.setdefault(own, set())
                            if own
                            else facts.unscoped_str_literals
                        ).add(lit)
                    elif "(" in lit and (im_l := _IDENT_PREFIX_RE.match(lit)):
                        last_ro_str = im_l.group(1)
            if 0 < shx < len(sections) and (sections[shx][2] & 5) == 1:
                dh_rt = sym_idx[shx].find(max(0, tof)) if shx in sym_idx else None
                dnm_rt = snm if (snm and not snm.startswith(".")) else (dh_rt[2] if dh_rt else "")
                if own and (
                    rt_key_own.setdefault((shx, max(0, tof)), own) != own
                    or (
                        not tc.compiler_synth_init_re.match(own)
                        and not tc.init_ignored_data_re.match(dnm_rt)
                    )
                ):
                    rt_data_keys.add((shx, max(0, tof)))
                    if dnm_rt:
                        rt_data_syms.add(dnm_rt)
            if (
                own
                and own in facts.comdat_symbols
                and st_t == _STT_SECTION
                and 0 < shx < len(sections)
                and shx not in cd_secs
                and not sec_names[shx].startswith((".rodata.str", ".debug", ".eh_frame"))
            ):
                sh_flags = sections[shx][2]
                if sh_flags & _SHF_WRITE:
                    dh_loc = sym_idx[shx].find(add) if shx in sym_idx else None
                    dnm = dh_loc[2] if dh_loc else ""
                    if not (
                        dnm.startswith(("_ZZN", "_ZGVZN", "_ZZZ", "_ZGVZZ"))
                        and not restore_symbol(dnm, tc).has_internal_linkage
                    ):
                        facts.comdat_tu_local_syms.add(own)
                elif sh_flags & _SHF_EXECINSTR:
                    eh_loc = sym_idx[shx].find(add) if shx in sym_idx else None
                    enm = eh_loc[2] if eh_loc else ""
                    if shx in unbounded_secs or not enm or _is_tu_local_cal(enm):
                        facts.comdat_tu_local_syms.add(own)
            if (
                own
                and 0 < shx < len(sections)
                and (sections[shx][2] & _SHF_EXECINSTR)
                and shx in unbounded_secs
            ):
                touches_unbounded.add(own)
            cal = snm
            if st_t == _STT_SECTION and 0 <= shx < len(sections):
                sh = sym_idx[shx].find(add) if shx in sym_idx else None
                cal = sh[2] if sh else ""
                if (not cal or cal.startswith((".", "$"))) and 0 < shx < len(sections):
                    vis_s: set[int] = set()
                    dq_s = deque([shx])
                    while dq_s:
                        cur_s = dq_s.popleft()
                        if cur_s in vis_s:
                            continue
                        vis_s.add(cur_s)
                        if (
                            own
                            and (sections[cur_s][2] & _SHF_EXECINSTR)
                            and cur_s in unbounded_secs
                        ):
                            touches_unbounded.add(own)
                        for _, sub_snm, sub_t, sub_shx, sub_add, _, sub_ic, _ in relocs_by_sec.get(
                            cur_s, ()
                        ):
                            if (
                                own
                                and 0 < sub_shx < len(sections)
                                and (sections[sub_shx][2] & _SHF_EXECINSTR)
                                and sub_shx in unbounded_secs
                            ):
                                touches_unbounded.add(own)
                            sub_cal = sub_snm
                            if sub_t == _STT_SECTION and 0 < sub_shx < len(sections):
                                sub_h = (
                                    sym_idx[sub_shx].find(sub_add) if sub_shx in sym_idx else None
                                )
                                sub_cal = sub_h[2] if sub_h else ""
                                if not sub_cal or sub_cal.startswith((".", "$")):
                                    dq_s.append(sub_shx)
                                    continue
                            if sub_cal and not sub_cal.startswith((".", "$")):
                                if (
                                    sub_cal in facts.comdat_symbols
                                    or sub_cal in facts.weak_hook_symbols
                                ):
                                    facts.coalescible_refs.add(sub_cal)
                                if own and own != sub_cal:
                                    facts.symbol_deps.setdefault(own, set()).add(sub_cal)
                                    if sub_ic or ic:
                                        facts.symbol_call_deps.setdefault(own, set()).add(sub_cal)
                                elif not own:
                                    facts.unscoped_deps.add(sub_cal)
                    continue
            if not cal or cal.startswith((".", "$")):
                continue
            if not is_ex_t and not sec_names[tsec].startswith(
                (
                    ".eh_frame",
                    ".gcc_except_table",
                    ".debug",
                    ".init_array",
                    ".fini_array",
                    ".ctors",
                    ".dtors",
                )
            ):
                data_reloc_fns.add(cal)
            if cal in facts.comdat_symbols or cal in facts.weak_hook_symbols:
                facts.coalescible_refs.add(cal)
            if own and own != cal:
                facts.symbol_deps.setdefault(own, set()).add(cal)
                if own in facts.comdat_symbols and _is_tu_local_cal(cal):
                    facts.comdat_tu_local_syms.add(own)
                own_is_treg = bool(
                    aarch64_no_plt
                    and tc.framework_reg_re.match(
                        restore_symbol(own.removesuffix(".cold"), tc)
                        .qualified_name.lstrip("_")
                        .rsplit("::", 1)[-1]
                    )
                )
                if ic or (
                    aarch64_no_plt
                    and not own_is_treg
                    and is_ex_t
                    and ig
                    and st_t != _STT_OBJECT
                    and cal not in facts.defined_data_symbols
                ):
                    facts.symbol_call_deps.setdefault(own, set()).add(cal)
            elif not own:
                facts.unscoped_deps.add(cal)

    srel_cache: dict[int, list[tuple[int, str, int, int, int, int, bool, bool]]] = {}

    def _rels_in(si: int, rng: Optional[tuple[int, int]]) -> Iterable[Any]:
        sr = relocs_by_sec.get(si, ())
        if rng is None:
            return sr
        if len(sr) <= 16:
            return [r for r in sr if rng[0] <= r[0] < rng[1]]
        sl = srel_cache.setdefault(si, sorted(sr, key=lambda r: r[0]))
        return sl[
            bisect.bisect_left(sl, rng[0], key=lambda r: r[0]) : bisect.bisect_left(
                sl, rng[1], key=lambda r: r[0]
            )
        ]

    has_py_coarsen_api = False
    pre_merge_fn_deps: dict[str, set[str]] = {}
    pc_rel_lea_by_sec: dict[int, list[tuple[int, str]]] = defaultdict(list)
    hoisted_got_calls_by_sec: dict[int, list[tuple[int, str, int]]] = defaultdict(list)
    if not is_cubin:

        def _skip_mangled_type(s_t: str, pos_t: int) -> int:
            while pos_t < len(s_t) and s_t[pos_t] in "PRKVO":
                pos_t += 1
            if pos_t >= len(s_t):
                return pos_t
            if s_t[pos_t] in "vwbcahstijlmxdfgeDn":
                return pos_t + 1
            if s_t[pos_t] == "S":
                pos_t += 1
                while pos_t < len(s_t) and s_t[pos_t] != "_":
                    pos_t += 1
                pos_t += 1 if pos_t < len(s_t) else 0
            elif s_t[pos_t] == "N":
                dp_n = 1
                pos_t += 1
                while pos_t < len(s_t) and dp_n > 0:
                    if d_n := re.match(r"\d+", s_t[pos_t:]):
                        pos_t += d_n.end() + int(d_n.group(0))
                    else:
                        if s_t[pos_t] in "NI":
                            dp_n += 1
                        elif s_t[pos_t] == "E":
                            dp_n -= 1
                        pos_t += 1
            elif d_s := re.match(r"\d+", s_t[pos_t:]):
                pos_t += d_s.end() + int(d_s.group(0))
            else:
                pos_t += 1
            if pos_t < len(s_t) and s_t[pos_t] == "I":
                dp_i = 1
                pos_t += 1
                while pos_t < len(s_t) and dp_i > 0:
                    if d_i := re.match(r"\d+", s_t[pos_t:]):
                        pos_t += d_i.end() + int(d_i.group(0))
                    else:
                        if s_t[pos_t] in "NI":
                            dp_i += 1
                        elif s_t[pos_t] == "E":
                            dp_i -= 1
                        pos_t += 1
            return pos_t

        def _extract_ptr_cls_mangled(sym_m: str) -> Optional[str]:
            if not sym_m.startswith("_Z"):
                return None
            p_m = 2
            while p_m < len(sym_m) and sym_m[p_m] == "L":
                p_m += 1
            if (
                p_m >= len(sym_m)
                or not sym_m[p_m].isdigit()
                or not (d_fn := re.match(r"\d+", sym_m[p_m:]))
            ):
                return None
            p_m += d_fn.end() + int(d_fn.group(0))
            while p_m < len(sym_m) and sym_m[p_m] == "B":
                if d_b := re.match(r"\d+", sym_m[p_m + 1 :]):
                    p_m += 1 + d_b.end() + int(d_b.group(0))
                else:
                    break
            if p_m < len(sym_m) and sym_m[p_m] == "I":
                return None
            m_arg = re.match(r"[PR](?:K|V)*", sym_m[p_m:])
            if not m_arg:
                return None
            i_p = p_m + m_arg.end()
            if i_p >= len(sym_m):
                return None
            if sym_m[i_p] == "N":
                end_n = _skip_mangled_type(sym_m, i_p)
                if (
                    end_n > i_p
                    and sym_m[end_n - 1] == "E"
                    and all(ch in "vwbcahstijlmxyfde" for ch in sym_m[end_n:])
                ):
                    return sym_m[i_p:end_n]
                return None
            if sym_m[i_p].isdigit() and (d_c := re.match(r"\d+", sym_m[i_p:])):
                end_c = i_p + d_c.end() + int(d_c.group(0))
                if end_c <= len(sym_m) and all(ch in "vwbcahstijlmxyfde" for ch in sym_m[end_c:]):
                    return sym_m[i_p:end_c]
            return None

        _X86_PFX = frozenset({0x26, 0x2E, 0x36, 0x3E, 0x64, 0x65, 0x66, 0x67, 0xF0, 0xF2, 0xF3})
        _X86_1B = frozenset(
            {
                *range(0x50, 0x60),
                *range(0x90, 0x9A),
                0x9B,
                0x9C,
                0x9D,
                0x9E,
                0x9F,
                0xA4,
                0xA5,
                0xA6,
                0xA7,
                0xAA,
                0xAB,
                0xAC,
                0xAD,
                0xAE,
                0xAF,
                0xC3,
                0xC9,
                0xCB,
                0xCC,
                0xCE,
                0xCF,
                0xD7,
                0xF4,
                0xF5,
                *range(0xF8, 0xFE),
            }
        )
        _X86_IMM8_NOMRM = frozenset(
            {
                *range(0x70, 0x80),
                *range(0xB0, 0xB8),
                *range(0xE0, 0xE8),
                0x04,
                0x0C,
                0x14,
                0x1C,
                0x24,
                0x2C,
                0x34,
                0x3C,
                0x6A,
                0xA8,
                0xCD,
                0xEB,
            }
        )
        _X86_IMMZ_NOMRM = frozenset({0x05, 0x0D, 0x15, 0x1D, 0x25, 0x2D, 0x35, 0x3D, 0x68, 0xA9})

        def _x86_mrm_len(pos_m: int, hi_m: int) -> int:
            if pos_m >= hi_m:
                return 1
            mb = mv[pos_m]
            md, rm = mb >> 6, mb & 7
            ln = 1
            if md != 3:
                sib_b = 0
                if rm == 4:
                    if pos_m + 1 >= hi_m:
                        return 2
                    sib_b = mv[pos_m + 1]
                    ln += 1
                if md == 1:
                    ln += 1
                elif md == 2 or (md == 0 and rm == 5) or (md == 0 and rm == 4 and (sib_b & 7) == 5):
                    ln += 4
            return ln

        def _scan_fn_code_facts(
            sec_i: int,
            rng_b: tuple[int, int],
            rels_b: Sequence[Any],
            mut_ro_b: set[int] | None = None,
        ) -> tuple[
            bool,
            bool,
            bool,
            bool,
            bool,
            bool,
            int,
            int,
            bool,
            bool,
            bool,
            set[str],
            list[tuple[int, str]],
            list[tuple[int, str, int]],
        ]:
            if sec_i in unbounded_secs:
                return True, True, True, True, False, False, 2, 0, False, True, True, set(), [], []
            b_so, b_ssz = sections[sec_i][3], sections[sec_i][4]
            b_lo, b_hi = max(0, rng_b[0]), min(b_ssz, rng_b[1])
            if b_hi <= b_lo or b_so + b_hi > len(mv):
                return (
                    False,
                    False,
                    False,
                    False,
                    False,
                    False,
                    0,
                    -1,
                    False,
                    False,
                    False,
                    set(),
                    [],
                    [],
                )
            has_ind = has_reg_ind = has_rmw = has_mem_ld = saw_2nd_deref = saw_cond_br = False
            mut_has_ld = mut_has_lea = False
            ind_cnt = 0
            min_ind_off = -1
            all_ind_mgr = True
            ind_all_vptr = True
            vptr_reg = vfn_reg = -1
            mut_offs = mut_ro_b or set()
            got_fn_ld_b = {
                r_x[0]: r_x[1]
                for r_x in rels_b
                if r_x[7]
                and not r_x[6]
                and r_x[2] != _STT_OBJECT
                and r_x[1]
                and r_x[1].startswith(_NB_PB_INT_PFX)
            }
            got_reg_map: dict[int, tuple[str, int]] = {}
            hoisted_got_calls: list[tuple[int, str, int]] = []
            relfree_calls: set[str] = set()
            relfree_leas: list[tuple[int, str]] = []
            fidx_s = func_idx.get(sec_i)
            if e_machine == _EM_X86_64:
                br_b = {r_x[0] for r_x in rels_b if r_x[6]}
                all_ro_b = {r_x[0] for r_x in rels_b}
                cur = b_so + b_lo
                lim = b_so + b_hi
                while cur < lim:
                    has_66 = has_f0 = rex_w = rex_r = rex_b = False
                    while cur < lim and mv[cur] in _X86_PFX:
                        if mv[cur] == 0x66:
                            has_66 = True
                        elif mv[cur] == 0xF0:
                            has_f0 = True
                        cur += 1
                    if cur < lim and 0x40 <= mv[cur] <= 0x4F:
                        rex_v = mv[cur]
                        rex_w, rex_r, rex_b = bool(rex_v & 8), bool(rex_v & 4), bool(rex_v & 1)
                        cur += 1
                    if cur >= lim:
                        break
                    op_b = mv[cur]
                    cur += 1
                    if op_b in _X86_1B:
                        if 0x58 <= op_b <= 0x5F:
                            got_reg_map.pop((op_b - 0x58) | (8 if rex_b else 0), None)
                        continue
                    if op_b in _X86_IMM8_NOMRM:
                        if 0x70 <= op_b <= 0x7F or op_b == 0xEB:
                            got_reg_map.clear()
                        if 0x70 <= op_b <= 0x7F:
                            saw_cond_br = True
                        if (
                            (op_b == 0xEB or 0x70 <= op_b <= 0x7F)
                            and cur < lim
                            and (cur - b_so) not in all_ro_b
                            and fidx_s is not None
                        ):
                            t_o8 = (cur + 1 - b_so) + struct.unpack_from("<b", mv, cur)[0]
                            if (
                                not (b_lo <= t_o8 < b_hi)
                                and (fh_8 := fidx_s.find(t_o8)) is not None
                                and fh_8[2]
                            ):
                                relfree_calls.add(fh_8[2])
                        cur += 1
                        continue
                    if op_b in (0xC2, 0xCA):
                        cur += 2
                        continue
                    if op_b == 0xC8:
                        cur += 3
                        continue
                    if op_b in (0xE8, 0xE9):
                        if op_b == 0xE9:
                            got_reg_map.clear()
                        else:
                            for cr_x in (0, 1, 2, 6, 7, 8, 9, 10, 11):
                                got_reg_map.pop(cr_x, None)
                        if cur + 4 <= lim and (cur - b_so) not in all_ro_b and fidx_s is not None:
                            t_off = (cur + 4 - b_so) + struct.unpack_from("<i", mv, cur)[0]
                            if (
                                not (b_lo <= t_off < b_hi)
                                and (fh_t := fidx_s.find(t_off)) is not None
                                and fh_t[2]
                            ):
                                relfree_calls.add(fh_t[2])
                        cur += 4
                        continue
                    if op_b in _X86_IMMZ_NOMRM:
                        cur += 2 if (has_66 and not rex_w) else 4
                        continue
                    if 0xB8 <= op_b <= 0xBF:
                        got_reg_map.pop((op_b - 0xB8) | (8 if rex_b else 0), None)
                        if (cur - b_so) in mut_offs:
                            mut_has_lea = True
                        cur += 8 if rex_w else (2 if has_66 else 4)
                        continue
                    if op_b in (0xA0, 0xA1, 0xA2, 0xA3):
                        cur += 8
                        continue
                    if op_b == 0x62 and cur + 3 < lim:
                        ev_mm = mv[cur] & 7
                        ev_op = mv[cur + 3]
                        cur += 4
                        cur += _x86_mrm_len(cur, lim) + (
                            1
                            if ev_mm == 3
                            or (
                                ev_mm == 1
                                and ev_op in (0x70, 0x71, 0x72, 0x73, 0xC2, 0xC4, 0xC5, 0xC6)
                            )
                            else 0
                        )
                        continue
                    if op_b in (0xC4, 0xC5) and cur + (2 if op_b == 0xC4 else 1) < lim:
                        vex_op_i = cur + (2 if op_b == 0xC4 else 1)
                        vex_mm = (mv[cur] & 0x1F) if op_b == 0xC4 else 1
                        cur = vex_op_i + 1
                        if not (vex_mm == 1 and mv[vex_op_i] == 0x77):
                            cur += _x86_mrm_len(cur, lim) + (
                                1
                                if vex_mm == 3
                                or (
                                    vex_mm == 1
                                    and mv[vex_op_i]
                                    in (0x70, 0x71, 0x72, 0x73, 0xC2, 0xC4, 0xC5, 0xC6)
                                )
                                else 0
                            )
                        continue
                    if op_b == 0x0F:
                        if cur >= lim:
                            break
                        op2 = mv[cur]
                        cur += 1
                        if op2 in (0x05, 0x0B, 0x31, 0x77, 0xA2, *range(0xC8, 0xD0)) or (
                            op2 == 0xAE and cur < lim and mv[cur] >= 0xE8
                        ):
                            if op2 == 0xAE:
                                cur += 1
                            continue
                        if 0x80 <= op2 <= 0x8F:
                            saw_cond_br = True
                            got_reg_map.clear()
                            if (
                                cur + 4 <= lim
                                and (cur - b_so) not in all_ro_b
                                and fidx_s is not None
                            ):
                                t_o32 = (cur + 4 - b_so) + struct.unpack_from("<i", mv, cur)[0]
                                if (
                                    not (b_lo <= t_o32 < b_hi)
                                    and (fh_32 := fidx_s.find(t_o32)) is not None
                                    and fh_32[2]
                                ):
                                    relfree_calls.add(fh_32[2])
                            cur += 4
                            continue
                        if op2 in (0x38, 0x3A):
                            is_3a = op2 == 0x3A
                            cur += 1
                            cur += _x86_mrm_len(cur, lim) + (1 if is_3a else 0)
                            continue
                        if has_f0 and op2 in (0xB0, 0xB1, 0xC0, 0xC1, 0xC7):
                            has_rmw = True
                            got_reg_map.clear()
                        elif cur < lim:
                            got_reg_map.pop(((mv[cur] >> 3) & 7) | (8 if rex_r else 0), None)
                        cur += _x86_mrm_len(cur, lim)
                        if op2 in (
                            0x70,
                            0x71,
                            0x72,
                            0x73,
                            0xA4,
                            0xAC,
                            0xBA,
                            0xC2,
                            0xC4,
                            0xC5,
                            0xC6,
                        ):
                            cur += 1
                        continue
                    if cur >= lim:
                        break
                    m_b = mv[cur]
                    m_ln = _x86_mrm_len(cur, lim)
                    rm_full = (m_b & 7) | (8 if rex_b else 0)
                    reg_full = ((m_b >> 3) & 7) | (8 if rex_r else 0)
                    rel_disp_off = cur + (2 if (m_b & 7) == 4 and (m_b >> 6) != 3 else 1) - b_so
                    if rel_disp_off in mut_offs:
                        if op_b == 0x8D:
                            mut_has_lea = True
                        elif op_b != 0x89:
                            mut_has_ld = True
                    if op_b in (0x86, 0x87):
                        has_rmw = True
                        got_reg_map.clear()
                    if (
                        op_b == 0x8B
                        and (m_b & 0xC7) == 0x05
                        and (cur + 1 - b_so) in got_fn_ld_b
                        and reg_full in (3, 5, 12, 13, 14, 15)
                    ):
                        gs_x = got_fn_ld_b[cur + 1 - b_so]
                        prev_gx = got_reg_map.get(reg_full)
                        got_reg_map[reg_full] = (
                            ("", -1)
                            if (prev_gx is not None and prev_gx[0] != gs_x)
                            else (gs_x, cur + 1 - b_so)
                        )
                    elif op_b != 0xFF and op_b not in (
                        0x38,
                        0x39,
                        0x3A,
                        0x3B,
                        0x84,
                        0x85,
                        0x88,
                        0x89,
                    ):
                        got_reg_map.pop(reg_full, None)
                        if (m_b & 0xC0) == 0xC0:
                            got_reg_map.pop(rm_full, None)
                    elif op_b == 0x89 and (m_b & 0xC0) == 0xC0:
                        got_reg_map.pop(rm_full, None)
                    if op_b == 0x8B and (m_b & 0xC0) != 0xC0 and not ((m_b & 0xC7) == 0x05):
                        if rex_w:
                            has_mem_ld = True
                            if vptr_reg < 0 and (m_b >> 6) == 0 and rm_full == 7:
                                vptr_reg = reg_full
                            elif vptr_reg >= 0 and rm_full == vptr_reg:
                                saw_2nd_deref = True
                                vfn_reg = reg_full
                    if (
                        op_b == 0x8D
                        and (m_b & 0xC7) == 0x05
                        and cur + 5 <= lim
                        and (cur + 1 - b_so) not in all_ro_b
                        and fidx_s is not None
                    ):
                        t_lea = (cur + 5 - b_so) + struct.unpack_from("<i", mv, cur + 1)[0]
                        if (fh_l := fidx_s.find(t_lea)) is not None and fh_l[2]:
                            if reg_full in (3, 5, 12, 13, 14, 15):
                                callee_saved_got_offs[sec_i].add(cur + 1 - b_so)
                            relfree_leas.append((cur + 1 - b_so, fh_l[2]))
                    if op_b == 0xFF and ((m_b >> 3) & 7) in (2, 4):
                        is_icall_x = ((m_b >> 3) & 7) == 2
                        if (m_b & 0xC7) == 0x05:
                            if (cur + 1 - b_so) not in br_b:
                                has_ind = True
                                ind_cnt += 1
                                if min_ind_off < 0:
                                    min_ind_off = cur - b_so
                                ind_all_vptr = all_ind_mgr = False
                        elif (
                            (m_b & 0xC0) == 0xC0
                            and (hg_x := got_reg_map.get(rm_full)) is not None
                            and hg_x[0]
                        ):
                            hoisted_got_calls.append((cur - b_so, hg_x[0], hg_x[1]))
                        else:
                            has_ind = True
                            ind_cnt += 1
                            if min_ind_off < 0:
                                min_ind_off = cur - b_so
                            win_m = bytes(mv[max(b_so + b_lo, cur - 16) : cur])
                            if (
                                b"\xba\x03\x00\x00\x00" not in win_m
                                and b"\xba\x02\x00\x00\x00" not in win_m
                            ):
                                all_ind_mgr = False
                            if (m_b & 0xC0) == 0xC0:
                                has_reg_ind = True
                                if vfn_reg < 0 or rm_full != vfn_reg:
                                    ind_all_vptr = False
                            elif vptr_reg >= 0 and rm_full == vptr_reg:
                                saw_2nd_deref = True
                            else:
                                ind_all_vptr = False
                        if is_icall_x:
                            for cr_x in (0, 1, 2, 6, 7, 8, 9, 10, 11):
                                got_reg_map.pop(cr_x, None)
                    cur += m_ln
                    reg_f = (m_b >> 3) & 7
                    if op_b in (0x80, 0x82, 0x83, 0x6B, 0xC0, 0xC1, 0xC6) or (
                        op_b == 0xF6 and reg_f in (0, 1)
                    ):
                        cur += 1
                    elif op_b in (0x81, 0x69, 0xC7) or (op_b == 0xF7 and reg_f in (0, 1)):
                        cur += 2 if (has_66 and not rex_w) else 4
            elif e_machine == _EM_AARCH64:
                got_br_s = arm_got_br_offs.get(sec_i, ())
                rel_o_s = {r_x[0] for r_x in rels_b}
                for p_b in range(b_lo, b_hi - 3, 4):
                    (w_b,) = struct.unpack_from("<I", mv, b_so + p_b)
                    if p_b in mut_offs and (w_b & 0x9F000000) != 0x90000000:
                        if (w_b & 0x7F800000) == 0x11000000:
                            mut_has_lea = True
                        elif (w_b & 0xFFC00000) != 0xF9000000:
                            mut_has_ld = True
                    if (
                        (w_b & 0xFFC00000) == 0xF9400000
                        and p_b in got_fn_ld_b
                        and 19 <= (w_b & 0x1F) <= 28
                    ):
                        rt_g = w_b & 0x1F
                        gs_a = got_fn_ld_b[p_b]
                        prev_ga = got_reg_map.get(rt_g)
                        got_reg_map[rt_g] = (
                            ("", -1)
                            if (prev_ga is not None and prev_ga[0] != gs_a)
                            else (gs_a, p_b)
                        )
                    elif (w_b & 0xFFC00000) == 0xF9400000 and p_b not in rel_o_s:
                        has_mem_ld = True
                        rt_a, rn_a, imm12_a = w_b & 0x1F, (w_b >> 5) & 0x1F, (w_b >> 10) & 0xFFF
                        got_reg_map.pop(rt_a, None)
                        if vptr_reg < 0 and rn_a == 0 and imm12_a == 0:
                            vptr_reg = rt_a
                        elif vptr_reg >= 0 and rn_a == vptr_reg:
                            saw_2nd_deref = True
                            vfn_reg = rt_a
                    elif (
                        (w_b & 0x1F) in got_reg_map
                        and (w_b & 0xFC000000) != 0x94000000
                        and (w_b & 0xFFFFFC1F) not in (0xD63F0000, 0xD61F0000, 0xD65F0000)
                    ):
                        got_reg_map.pop(w_b & 0x1F, None)
                    if (w_b & 0x7C000000) == 0x14000000:
                        if (w_b & 0xFC000000) == 0x14000000:
                            got_reg_map.clear()
                        if p_b not in rel_o_s and fidx_s is not None:
                            imm26 = w_b & 0x3FFFFFF
                            t_arm = (
                                p_b + ((imm26 - 0x4000000) if (imm26 & 0x2000000) else imm26) * 4
                            )
                            if (
                                not (b_lo <= t_arm < b_hi)
                                and (fh_a := fidx_s.find(t_arm)) is not None
                                and fh_a[2]
                            ):
                                relfree_calls.add(fh_a[2])
                    elif (
                        (w_b & 0x9F000000) == 0x10000000
                        and p_b not in rel_o_s
                        and fidx_s is not None
                    ):
                        imm21 = ((w_b >> 5) & 0x7FFFF) << 2 | ((w_b >> 29) & 3)
                        t_adr = p_b + ((imm21 - 0x200000) if (imm21 & 0x100000) else imm21)
                        if (fh_ad := fidx_s.find(t_adr)) is not None and fh_ad[2]:
                            if 19 <= (w_b & 0x1F) <= 28:
                                callee_saved_got_offs[sec_i].add(p_b)
                            relfree_leas.append((p_b, fh_ad[2]))
                    if (w_b & 0xFF000000) in (
                        0x54000000,
                        0x34000000,
                        0x35000000,
                        0xB4000000,
                        0xB5000000,
                    ):
                        saw_cond_br = True
                        got_reg_map.clear()
                        if p_b not in rel_o_s and fidx_s is not None:
                            imm19 = (w_b >> 5) & 0x7FFFF
                            t_bc = p_b + ((imm19 - 0x80000) if (imm19 & 0x40000) else imm19) * 4
                            if (
                                not (b_lo <= t_bc < b_hi)
                                and (fh_bc := fidx_s.find(t_bc)) is not None
                                and fh_bc[2]
                            ):
                                relfree_calls.add(fh_bc[2])
                    if (w_b & 0xFC000000) == 0x94000000:
                        for cr_a in range(19):
                            got_reg_map.pop(cr_a, None)
                    if (w_b & 0x3F000000) == 0x08000000 or (w_b & 0x3B200C00) == 0x38200000:
                        has_rmw = True
                        got_reg_map.clear()
                    if p_b not in got_br_s and (w_b & 0xFFFFFC1F) in (0xD63F0000, 0xD61F0000):
                        rn_br = (w_b >> 5) & 0x1F
                        if (hg_a := got_reg_map.get(rn_br)) is not None and hg_a[0]:
                            hoisted_got_calls.append((p_b, hg_a[0], hg_a[1]))
                        else:
                            has_ind = has_reg_ind = True
                            ind_cnt += 1
                            if min_ind_off < 0:
                                min_ind_off = p_b
                            if not any(
                                struct.unpack_from("<I", mv, b_so + q_m)[0]
                                in (0x52800062, 0x52800042)
                                for q_m in range(max(b_lo, p_b - 16), p_b, 4)
                            ):
                                all_ind_mgr = False
                            if vfn_reg < 0 or rn_br != vfn_reg:
                                ind_all_vptr = False
                        if (w_b & 0xFFFFFC1F) == 0xD63F0000:
                            for cr_a in range(19):
                                got_reg_map.pop(cr_a, None)
            is_vp_sh = (
                ind_cnt == 1
                and vptr_reg >= 0
                and saw_2nd_deref
                and ind_all_vptr
                and not saw_cond_br
            )
            return (
                has_ind,
                has_reg_ind,
                has_rmw,
                has_mem_ld,
                is_vp_sh,
                (vptr_reg >= 0 and saw_2nd_deref),
                ind_cnt,
                min_ind_off,
                (ind_cnt > 0 and all_ind_mgr),
                mut_has_ld,
                mut_has_lea,
                relfree_calls,
                relfree_leas,
                hoisted_got_calls,
            )

        def _range_has_ind_branch(
            sec_i: int, rng_b: tuple[int, int], rels_b: Sequence[Any]
        ) -> bool:
            return _scan_fn_code_facts(sec_i, rng_b, rels_b)[0]

        cxx_obj_syms: set[str] = set()
        atexit_obj_syms: set[str] = set()
        for si_cx, rl_cx in func_rngs.items():
            if si_cx in unbounded_secs or sections[si_cx][4] == 0:
                continue
            for fst_cx, fed_cx, fn_cx in rl_cx:
                if fn_cx:
                    is_synth_cx = bool(tc.compiler_synth_init_re.match(fn_cx))
                    rin_cx = sorted(
                        _rels_in(si_cx, (max(0, fst_cx), min(sections[si_cx][4], fed_cx))),
                        key=lambda x: x[0],
                    )
                    ax_raw = [
                        r_a[0]
                        for r_a in rin_cx
                        if (r_a[6] or r_a[7])
                        and r_a[1].split("@", 1)[0]
                        in (
                            "__cxa_atexit",
                            "__aeabi_atexit",
                            "__cxa_thread_atexit",
                            "__cxa_thread_atexit_impl",
                        )
                    ]
                    for i_ao, hi_ao in enumerate(ax_raw):
                        lo_ao = -1 if i_ao == 0 else ax_raw[i_ao - 1]
                        if not is_synth_cx:
                            lo_ao = max(
                                [
                                    lo_ao,
                                    *(
                                        r_gq[0]
                                        for r_gq in rin_cx
                                        if lo_ao < r_gq[0] < hi_ao
                                        and r_gq[1].split("@", 1)[0] == "__cxa_guard_acquire"
                                    ),
                                ]
                            )
                        seg_w_ao = [
                            r
                            for r in rin_cx
                            if lo_ao < r[0] < hi_ao
                            and not r[6]
                            and not r[1].startswith("_ZGV")
                            and (
                                (0 < r[3] < len(sections) and (sections[r[3]][2] & _SHF_WRITE))
                                or r[1].startswith("_ZZ")
                            )
                        ]
                        for r_ao in seg_w_ao[-2:]:
                            dh_ao = (
                                sym_idx[r_ao[3]].find(
                                    max(0, r_ao[4] if r_ao[2] == _STT_SECTION else r_ao[5])
                                )
                                if r_ao[3] in sym_idx
                                else None
                            )
                            if r_ao[1] and not r_ao[1].startswith("."):
                                atexit_obj_syms.add(r_ao[1])
                            if dh_ao is not None:
                                atexit_obj_syms.add(dh_ao[2])
                    dt_raw = (
                        [
                            r_d[0] + 1
                            for r_d in rin_cx
                            if not r_d[6] and r_d[1] and ("D1E" in r_d[1] or "D2E" in r_d[1])
                        ]
                        if (ax_raw and is_synth_cx)
                        else []
                    )
                    cand_part_lists = [ax_raw, *([dt_raw] if len(dt_raw) > len(ax_raw) else [])]
                    _ptr_ctr_re = re.compile(r"I(?:[lmxy]|.*P(?:K|V)*(?:v|F|[0-9N]))")
                    for ax_offs in cand_part_lists:
                        for i_ax, hi_ax in enumerate(ax_offs):
                            lo_ax = -1 if i_ax == 0 else ax_offs[i_ax - 1]
                            if not is_synth_cx:
                                lo_ax = max(
                                    [
                                        lo_ax,
                                        *(
                                            r_gq[0]
                                            for r_gq in rin_cx
                                            if lo_ax < r_gq[0] < hi_ax
                                            and r_gq[1].split("@", 1)[0] == "__cxa_guard_acquire"
                                        ),
                                    ]
                                )
                            seg_rels = [r for r in rin_cx if lo_ax < r[0] < hi_ax]
                            if (
                                any(
                                    (
                                        "C1" in r_x[1]
                                        or "C2" in r_x[1]
                                        or "D1" in r_x[1]
                                        or "D2" in r_x[1]
                                    )
                                    and _is_framework_or_abi_sym(r_x[1], tc)
                                    and "_ZNSt8ios_base4Init" not in r_x[1]
                                    for r_x in seg_rels
                                    if r_x[1]
                                )
                                and all(
                                    _is_framework_or_abi_sym(r_x[1], tc)
                                    for r_x in seg_rels
                                    if r_x[1]
                                    and (
                                        "C1" in r_x[1]
                                        or "C2" in r_x[1]
                                        or "D1" in r_x[1]
                                        or "D2" in r_x[1]
                                    )
                                )
                                and not any(
                                    fk in r_x[1]
                                    for r_x in seg_rels
                                    if r_x[1]
                                    for fk in (
                                        "functionI",
                                        "MoveOnlyFunction",
                                        "CopyableFunction",
                                        "FunctionRef",
                                        "unique_ptr",
                                        "shared_ptr",
                                        "weak_ptr",
                                        "St3any",
                                        "St6thread",
                                    )
                                )
                                and not any(
                                    _ptr_ctr_re.search(r_x[1])
                                    for r_x in seg_rels
                                    if r_x[1]
                                    and (
                                        "C1" in r_x[1]
                                        or "C2" in r_x[1]
                                        or "D1" in r_x[1]
                                        or "D2" in r_x[1]
                                    )
                                )
                                and not any(
                                    not r_fn[6]
                                    and 0 < r_fn[3] < len(sections)
                                    and (sections[r_fn[3]][2] & _SHF_EXECINSTR)
                                    and (
                                        t_fn_cx := (
                                            (
                                                func_idx[r_fn[3]].find(max(0, r_fn[5]))
                                                or ("", "", "")
                                            )[2]
                                            if r_fn[2] == _STT_SECTION and r_fn[3] in func_idx
                                            else r_fn[1]
                                        )
                                    )
                                    and not _is_framework_or_abi_sym(t_fn_cx, tc)
                                    and ".cold" not in t_fn_cx
                                    for r_fn in seg_rels
                                )
                                and (
                                    seg_bss := [
                                        r
                                        for r in seg_rels
                                        if not r[6]
                                        and 0 < r[3] < len(sections)
                                        and (sections[r[3]][2] & _SHF_WRITE)
                                        and not r[1].startswith("_ZGV")
                                    ]
                                )
                            ):
                                cand_ms = [
                                    seg_bss[-1],
                                    *(r_q for r_q in seg_bss[:-1] if is_synth_cx),
                                ]
                                for idx_m, r_m in enumerate(cand_ms):
                                    dh_cx = (
                                        sym_idx[r_m[3]].find(
                                            max(0, r_m[4] if r_m[2] == _STT_SECTION else r_m[5])
                                        )
                                        if r_m[3] in sym_idx
                                        else None
                                    )
                                    if idx_m > 0 and not (
                                        dh_cx is not None and (dh_cx[1] - dh_cx[0]) > ptr_sz
                                    ):
                                        continue
                                    if is_synth_cx:
                                        if r_m[1] and not r_m[1].startswith("."):
                                            cxx_obj_syms.add(r_m[1])
                                        if dh_cx is not None:
                                            cxx_obj_syms.add(dh_cx[2])
                                    else:
                                        if r_m[1] and r_m[1].startswith("_ZZ"):
                                            cxx_obj_syms.add(r_m[1])
                                        if dh_cx is not None and dh_cx[2].startswith("_ZZ"):
                                            cxx_obj_syms.add(dh_cx[2])

        _py_coarsen_apis = (
            "PyModuleDef_Init",
            "PyModule_ExecDef",
            "PyModule_FromDefAndSpec2",
            "PyType_Ready",
            "PyType_FromSpec",
            "PyType_FromSpecWithBases",
            "PyType_FromModuleAndSpec",
            "PyType_FromMetaclass",
        )
        _py_tbl_apis = (
            *_py_coarsen_apis,
            "PyModule_Create2",
            "PyModule_Create2TraceRefs",
            "PyModule_AddFunctions",
        )
        has_py_coarsen_api = any(
            s.split("@", 1)[0] in _py_tbl_apis
            for s in (facts.defined_symbols | facts.undefined_symbols)
        )
        py_desc_syms: set[str] = set()
        py_meth_tbl_owners: set[str] = set()
        py_desc_ref_fns: set[str] = set()
        if has_py_coarsen_api or (
            not func_rngs and any(not d_p.startswith("_Z") for d_p in facts.defined_data_symbols)
        ):
            loc_w_ref_fns: dict[str, set[str]] = {}
            loc_any_ref_fns: dict[str, set[str]] = {}
            for si_pd, rl_pd in func_rngs.items():
                if sections[si_pd][4] <= 0:
                    continue
                for fst_pd, fed_pd, fn_pd in rl_pd:
                    rin_pd = sorted(
                        _rels_in(si_pd, (max(0, fst_pd), min(sections[si_pd][4], fed_pd))),
                        key=lambda x: x[0],
                    )
                    for r_w in rin_pd:
                        if (
                            not r_w[6]
                            and 0 < r_w[3] < len(sections)
                            and not (sections[r_w[3]][2] & _SHF_EXECINSTR)
                        ):
                            dh_w = (
                                sym_idx[r_w[3]].find(
                                    max(0, r_w[4] if r_w[2] == _STT_SECTION else r_w[5])
                                )
                                if r_w[3] in sym_idx
                                else None
                            )
                            if dh_w is not None:
                                loc_any_ref_fns.setdefault(dh_w[2], set()).add(
                                    fn_pd or f"@{si_pd}:{fst_pd}"
                                )
                                if sections[r_w[3]][2] & _SHF_WRITE:
                                    loc_w_ref_fns.setdefault(dh_w[2], set()).add(
                                        fn_pd or f"@{si_pd}:{fst_pd}"
                                    )
            for si_pd, rl_pd in func_rngs.items():
                if sections[si_pd][4] <= 0:
                    continue
                for fst_pd, fed_pd, fn_pd2 in rl_pd:
                    rin_pd = sorted(
                        _rels_in(si_pd, (max(0, fst_pd), min(sections[si_pd][4], fed_pd))),
                        key=lambda x: x[0],
                    )
                    pend_desc_cands: set[str] = set()
                    pend_tbl_cands: set[str] = set()
                    for r_d in rin_pd:
                        is_br_d = bool(r_d[6] or (aarch64_no_plt and r_d[7]))
                        if is_br_d and r_d[1] and r_d[1].split("@", 1)[0] in _py_tbl_apis:
                            api_nm_d = r_d[1].split("@", 1)[0]
                            if (
                                api_nm_d
                                in (
                                    "PyModuleDef_Init",
                                    "PyModule_ExecDef",
                                    "PyModule_FromDefAndSpec2",
                                    "PyModule_Create2",
                                    "PyModule_Create2TraceRefs",
                                )
                                and fn_pd2
                                and not fn_pd2.startswith(_NB_PB_INT_PFX)
                                and fn_pd2 not in py_inits
                            ):
                                py_inits.append(fn_pd2)
                            if api_nm_d != "PyModule_AddFunctions" and len(pend_desc_cands) == 1:
                                py_desc_syms |= pend_desc_cands
                                if fn_pd2:
                                    py_desc_ref_fns.add(fn_pd2)
                            if len(pend_tbl_cands) == 1:
                                py_meth_tbl_owners |= pend_tbl_cands
                            pend_desc_cands.clear()
                            pend_tbl_cands.clear()
                        elif is_br_d:
                            pend_desc_cands.clear()
                            pend_tbl_cands.clear()
                        elif (
                            not r_d[6]
                            and 0 < r_d[3] < len(sections)
                            and not (sections[r_d[3]][2] & _SHF_EXECINSTR)
                        ):
                            dh_pd = (
                                sym_idx[r_d[3]].find(
                                    max(0, r_d[4] if r_d[2] == _STT_SECTION else r_d[5])
                                )
                                if r_d[3] in sym_idx
                                else None
                            )
                            if (
                                dh_pd is not None
                                and (dh_pd[1] - dh_pd[0]) > ptr_sz
                                and dh_pd[2] in facts.local_defined_symbols
                                and dh_pd[2] not in facts.defined_data_symbols
                            ):
                                if len(loc_any_ref_fns.get(dh_pd[2], ())) <= 1:
                                    pend_tbl_cands.add(dh_pd[2])
                                if (sections[r_d[3]][2] & _SHF_WRITE) and len(
                                    loc_w_ref_fns.get(dh_pd[2], ())
                                ) <= 1:
                                    pend_desc_cands.add(dh_pd[2])
            for dsi_pd in range(len(sections)):
                sh_t_pd, sh_f_pd = sections[dsi_pd][1], sections[dsi_pd][2]
                if sh_t_pd == _SHT_NOBITS or (sh_f_pd & _SHF_EXECINSTR):
                    continue
                for bs_pd, be_pd, dnm_pd in sym_rngs.get(dsi_pd, ()):
                    if (
                        dnm_pd in py_desc_syms
                        or dnm_pd in py_meth_tbl_owners
                        or (
                            dnm_pd in facts.defined_data_symbols
                            and (
                                any(s_pi in py_inits for s_pi in loc_any_ref_fns.get(dnm_pd, ()))
                                or (not dnm_pd.startswith("_Z") and not func_rngs)
                            )
                        )
                    ):
                        for _, snm_ps, stt_ps, shx_ps, add_ps, _, _, _ in _rels_in(
                            dsi_pd, (bs_pd, be_pd)
                        ):
                            dh_ps = sym_idx[shx_ps].find(add_ps) if shx_ps in sym_idx else None
                            if (
                                dh_ps is not None
                                and (dh_ps[1] - dh_ps[0]) > ptr_sz
                                and dh_ps[2] in facts.local_defined_symbols
                                and dh_ps[2] not in facts.defined_data_symbols
                            ):
                                if not loc_any_ref_fns.get(dh_ps[2]):
                                    py_meth_tbl_owners.add(dh_ps[2])
                                if (
                                    (sh_f_pd & _SHF_WRITE)
                                    and dnm_pd in py_desc_syms
                                    and (sections[shx_ps][2] & _SHF_WRITE)
                                    and not loc_w_ref_fns.get(dh_ps[2])
                                ):
                                    py_desc_syms.add(dh_ps[2])

                for d_k, fns_k in loc_any_ref_fns.items():
                    if (
                        d_k.startswith("_ZZ")
                        and "PyInit_" in d_k
                        and d_k not in facts.defined_data_symbols
                        and len(fns_k) == 1
                        and next(iter(fns_k)).startswith("PyInit_")
                    ):
                        py_desc_syms.add(d_k)

        def _mut_rel_sym_key(r_it: tuple[Any, ...]) -> Optional[tuple[int, int]]:
            if r_it[6]:
                return None
            r_snm, r_stt, r_shx, r_add, r_tof = r_it[1], r_it[2], r_it[3], r_it[4], r_it[5]
            if r_snm and (
                r_snm in cxx_obj_syms
                or r_snm in py_desc_syms
                or _is_framework_or_abi_sym(r_snm, tc)
                or tc.init_ignored_data_re.match(r_snm)
                or tc.cuda_rt_boilerplate_re.match(r_snm)
                or r_snm.startswith(("_ZGV", "_ZTV", "_ZTI", "_ZTS", "DW.ref.", *_NB_PB_INT_PFX))
            ):
                return None
            if r_shx == _SHN_UNDEF:
                return (-1, 0) if r_stt == _STT_OBJECT else None
            if (
                0 < r_shx < len(sections)
                and (sections[r_shx][2] & _SHF_WRITE)
                and not (sections[r_shx][2] & 0x400)
                and not sec_names[r_shx].startswith(".data.rel.ro")
            ):
                dh_m = (
                    sym_idx[r_shx].find(max(0, r_add if r_stt == _STT_SECTION else r_tof))
                    if r_shx in sym_idx
                    else None
                )
                if dh_m is not None:
                    return (
                        None
                        if (
                            dh_m[2] in cxx_obj_syms
                            or dh_m[2] in py_desc_syms
                            or dh_m[2].startswith(
                                ("_ZGV", "_ZTV", "_ZTI", "_ZTS", "DW.ref.", *_NB_PB_INT_PFX)
                            )
                            or tc.init_ignored_data_re.match(dh_m[2])
                        )
                        else ((r_shx, dh_m[0]) if (dh_m[1] - dh_m[0]) >= ptr_sz else None)
                    )
                return (r_shx, 0) if sections[r_shx][4] >= ptr_sz else None
            return None

        _is_mutable_ptr_rel = lambda r_it: _mut_rel_sym_key(r_it) is not None  # noqa: E731
        for obj_nm in sized_objs:
            facts.symbol_deps.setdefault(obj_nm, set())
        for si, rl in func_rngs.items():
            so, ssz = sections[si][3], sections[si][4]
            if si in unbounded_secs or ssz == 0 or so + ssz > len(mv):
                continue
            for fst, fed, fn_o in rl:
                if not fn_o or fn_o.startswith((".", "$")):
                    continue
                facts.symbol_deps.setdefault(fn_o, set())
                lo, hi = max(0, fst), min(ssz, fed)
                r_in = list(_rels_in(si, (lo, hi)))
                if fn_o in facts.comdat_symbols and hi > lo:
                    cbuf = bytearray(mv[so + lo : so + hi])
                    rsig_parts: list[str] = []
                    for r_off, *_ in r_in:
                        m_lo = max(0, r_off - lo)
                        m_hi = min(hi - lo, m_lo + 4)
                        cbuf[m_lo:m_hi] = b"\x00" * (m_hi - m_lo)
                    for r in sorted(r_in):
                        ro_h = 0
                        t_shx = r[3]
                        if 0 < t_shx < len(sections) and not (sections[t_shx][2] & _SHF_EXECINSTR):
                            tso, tssz, tentsz = (
                                sections[t_shx][3],
                                sections[t_shx][4],
                                sections[t_shx][7],
                            )
                            c_lo = max(0, r[5])
                            if tssz > c_lo and tso + tssz <= len(mv):
                                sn_t = sec_names[t_shx]
                                max_len = (
                                    tentsz
                                    if (sn_t.startswith(".rodata.cst") and 0 < tentsz <= 64)
                                    else 4096
                                )
                                s_slice = mv[tso + c_lo : tso + min(tssz, c_lo + max_len)]
                                if sn_t.startswith(".rodata.str"):
                                    cw = (
                                        4
                                        if sn_t.startswith(".rodata.str4")
                                        else (2 if sn_t.startswith(".rodata.str2") else 1)
                                    )
                                    b_sl = bytes(s_slice)
                                    z_tok = b"\x00" * cw
                                    for i_c in range(0, len(b_sl) - cw + 1, cw):
                                        if b_sl[i_c : i_c + cw] == z_tok:
                                            s_slice = s_slice[: i_c + cw]
                                            break
                                ro_h = zlib.crc32(s_slice)
                        if ro_h:
                            lbl_ro = "" if r[1].startswith(".") else r[1]
                            rsig_parts.append(f"{r[0] - lo}:{lbl_ro}:ro:{ro_h:08x}")
                        else:
                            rsig_parts.append(f"{r[0] - lo}:{r[1]}:{r[4]}:0")
                    r_sig = "|".join(rsig_parts)
                    facts.comdat_fn_sigs[fn_o] = f"{hi - lo}:{zlib.crc32(cbuf):08x}:{r_sig}"
                cmap_fn = {r[0]: r[1] for r in r_in if r[6] and r[1]}
                got_fn_syms = {r[1] for r in r_in if r[7] and r[2] != _STT_OBJECT and r[1]}
                callees_fn = (*cmap_fn.values(), *got_fn_syms)
                if any(c.split("@", 1)[0] == "PyCapsule_Import" for c in callees_fn):
                    facts.unresolved_indirect_syms.add(fn_o)
                    facts.global_indirect_syms.add(fn_o)
                mut_keys_fn = [mk_f for r_m in r_in if (mk_f := _mut_rel_sym_key(r_m)) is not None]
                triv_mut_ro: set[int] = set()
                triv_mut_skeys: set[tuple[int, int]] = set()
                triv_mut_in_offs: set[int] = set()
                triv_mut_sizes: set[int] = set()
                for r_m in r_in:
                    if (mk_tm := _mut_rel_sym_key(r_m)) is not None and r_m[
                        1
                    ] not in atexit_obj_syms:
                        eff_off_m = max(0, r_m[4] if r_m[2] == _STT_SECTION else r_m[5])
                        dh_tm = (
                            sym_idx[r_m[3]].find(eff_off_m)
                            if (0 < r_m[3] < len(sections) and r_m[3] in sym_idx)
                            else None
                        )
                        if dh_tm is None or dh_tm[2] not in atexit_obj_syms:
                            triv_mut_ro.add(r_m[0])
                            triv_mut_skeys.add(mk_tm)
                            triv_mut_in_offs.add(
                                (eff_off_m - dh_tm[0])
                                if dh_tm is not None
                                else (0 if r_m[5] == 0 else 1)
                            )
                            triv_mut_sizes.add((dh_tm[1] - dh_tm[0]) if dh_tm is not None else 0)
                (
                    fn_has_ind_br,
                    fn_has_reg_ind,
                    fn_has_rmw,
                    fn_has_mem_ld,
                    fn_is_vptr_shape,
                    fn_has_arg0_vptr,
                    fn_ind_cnt,
                    fn_min_ind_off,
                    fn_all_ind_mgr,
                    fn_mut_has_ld,
                    fn_mut_has_lea,
                    rf_calls_fn,
                    rf_leas_fn,
                    hg_calls_fn,
                ) = _scan_fn_code_facts(si, (fst, fed), r_in, triv_mut_ro)
                has_pmtx = any("pthread_mutex" in c_p for c_p in callees_fn)
                has_prwl = any("pthread_rwlock" in c_p for c_p in callees_fn)
                plock_cnt = sum(
                    1 for c_p in callees_fn if "pthread_mutex" in c_p or "pthread_rwlock" in c_p
                )
                exp_lock_sz = (
                    (48 if e_machine == _EM_AARCH64 else 40)
                    if (has_pmtx and not has_prwl)
                    else (56 if (has_prwl and not has_pmtx) else -1)
                )
                is_pure_plock = (
                    plock_cnt > 0
                    and exp_lock_sz > 0
                    and len(triv_mut_skeys) == 1
                    and triv_mut_in_offs == {0}
                    and triv_mut_sizes == {exp_lock_sz}
                    and len(triv_mut_ro) <= plock_cnt * (2 if e_machine == _EM_AARCH64 else 1)
                    and not fn_mut_has_ld
                )
                triv_mut_fn = bool(triv_mut_ro) and (
                    fn_mut_has_ld or (fn_mut_has_lea and not is_pure_plock)
                )
                if rf_calls_fn:
                    facts.symbol_deps.setdefault(fn_o, set()).update(rf_calls_fn - {fn_o})
                    facts.symbol_call_deps.setdefault(fn_o, set()).update(rf_calls_fn - {fn_o})
                if hg_calls_fn:
                    facts.symbol_call_deps.setdefault(fn_o, set()).update(
                        gs_h for _, gs_h, _ in hg_calls_fn
                    )
                    hoisted_got_calls_by_sec[si].extend(hg_calls_fn)
                for loff_rf, lsym_rf in rf_leas_fn:
                    facts.symbol_deps.setdefault(fn_o, set()).add(lsym_rf)
                    pc_rel_lea_by_sec[si].append((loff_rf, lsym_rf))
                tls_sym_rels = [
                    r_t
                    for r_t in r_in
                    if r_t[1]
                    and r_t[1].split("@", 1)[0] not in ("__tls_get_addr", "__tlsdesc_resolver")
                    and (
                        (0 < r_t[3] < len(sections) and bool(sections[r_t[3]][2] & 0x400))
                        or r_t[1].startswith(
                            ("_ZTH", "_ZTW", "_ZZN8pybind116handle15inc_ref_counter")
                        )
                        or (r_t[3] == _SHN_UNDEF and r_t[2] == 6)
                    )
                ]
                has_tls_rel_fn = any(
                    not r_ts[1].startswith(_NB_PB_INT_PFX)
                    and r_ts[1] not in cxx_obj_syms
                    and not (
                        r_ts[1].startswith(("_ZTH", "_ZTW"))
                        and (r_ts[1][4:] in cxx_obj_syms or r_ts[1][4:].startswith(_NB_PB_INT_PFX))
                    )
                    and not (
                        0 < r_ts[3] < len(sections)
                        and r_ts[3] in sym_idx
                        and (
                            dh_tl := sym_idx[r_ts[3]].find(
                                max(0, r_ts[4] if r_ts[2] == _STT_SECTION else r_ts[5])
                            )
                        )
                        is not None
                        and (
                            dh_tl[2] in cxx_obj_syms
                            or dh_tl[2].startswith(_NB_PB_INT_PFX)
                            or (dh_tl[1] - dh_tl[0]) < ptr_sz
                        )
                    )
                    for r_ts in tls_sym_rels
                ) or (
                    not tls_sym_rels
                    and any(
                        r_t[1].split("@", 1)[0] in ("__tls_get_addr", "__tlsdesc_resolver")
                        for r_t in r_in
                    )
                )
                has_undef_data_fn = any(
                    not r_ud[6]
                    and r_ud[3] == _SHN_UNDEF
                    and r_ud[1]
                    and r_ud[1] not in got_fn_syms
                    and not _is_framework_or_abi_sym(r_ud[1], tc)
                    and not tc.cuda_rt_boilerplate_re.match(r_ud[1])
                    and not _is_host_c_runtime_sym(r_ud[1])
                    and not tc.init_ignored_data_re.match(r_ud[1])
                    for r_ud in r_in
                )
                loc_vt_clses: set[str] = set()
                has_loc_vt_fn = False
                is_ctor_or_dtor_fn = any(ck in fn_o for ck in ("C1", "C2", "D0", "D1", "D2"))
                for r_v in r_in:
                    if not r_v[6]:
                        vt_nm = (
                            r_v[1]
                            if r_v[1].startswith(("_ZTV", "_ZTC", "_ZTT"))
                            else (
                                dh_v[2]
                                if (
                                    r_v[3] in sym_idx
                                    and (
                                        dh_v := sym_idx[r_v[3]].find(
                                            max(0, r_v[4] if r_v[2] == _STT_SECTION else r_v[5])
                                        )
                                    )
                                    is not None
                                    and dh_v[2].startswith(("_ZTV", "_ZTC", "_ZTT"))
                                )
                                else ""
                            )
                        )
                        if vt_nm:
                            vt_c = vt_nm[4:] if vt_nm.startswith("_ZTV") else ""
                            if (
                                vt_c
                                and not is_ctor_or_dtor_fn
                                and fn_o.startswith((f"_ZN{vt_c}", f"_ZNK{vt_c}"))
                            ):
                                continue
                            if fn_ind_cnt <= 1:
                                has_loc_vt_fn = True
                            if vt_c:
                                loc_vt_clses.add(vt_c)
                non_abi_callees_fn = [
                    c_u
                    for c_u in (
                        *cmap_fn.values(),
                        *(
                            c_s
                            for c_s in (facts.symbol_call_deps.get(fn_o, set()) - got_fn_syms)
                            if ".cold" not in c_s
                        ),
                    )
                    if not _is_framework_or_abi_sym(c_u, tc)
                    and not _is_host_c_runtime_sym(c_u)
                    and not _PY_EXT_LIB_C_RE.match(c_u)
                    and not c_u.startswith(
                        (
                            *_NB_PB_INT_PFX,
                            "_ZN5torch",
                            "_ZNK5torch",
                            "_ZN3c10",
                            "_ZNK3c10",
                            "_ZN2at",
                            "_ZNK2at",
                        )
                    )
                ]
                has_non_ctor_call_fn = any(
                    not (
                        any(ck in c_u for ck in ("C1", "C2", "D0", "D1", "D2"))
                        and any(vc in c_u for vc in loc_vt_clses)
                    )
                    for c_u in non_abi_callees_fn
                )
                has_stdfn_inv_fn = "_ZSt25__throw_bad_function_callv" in callees_fn or any(
                    fk in c_f and "clE" in c_f
                    for c_f in (fn_o, *callees_fn)
                    for fk in ("functionI", "MoveOnlyFunction", "CopyableFunction", "FunctionRef")
                )
                is_std_fn_store_only = (
                    not triv_mut_fn
                    and not has_stdfn_inv_fn
                    and (
                        any(
                            "_Function_handler" in r_fh[1] or "_Base_manager" in r_fh[1]
                            for r_fh in r_in
                        )
                        or (
                            fn_all_ind_mgr
                            and (
                                "St8functionI" in fn_o
                                or ".cold" in fn_o
                                or bool(tc.compiler_synth_init_re.match(fn_o))
                            )
                        )
                        or (
                            any(dk in fn_o for dk in ("D0Ev", "D1Ev", "D2Ev"))
                            and not non_abi_callees_fn
                        )
                    )
                )
                cxa_catch_offs = [r_cx[0] for r_cx in r_in if "__cxa_begin_catch" in r_cx[1]]
                is_cold_exc_what = (
                    bool(cxa_catch_offs)
                    and not triv_mut_fn
                    and fn_ind_cnt == 1
                    and fn_min_ind_off > min(cxa_catch_offs)
                    and (not fn_has_reg_ind or (".cold" in fn_o and not non_abi_callees_fn))
                )
                is_pure_got_multi_br = (
                    len(got_fn_syms) >= 2
                    and not fn_has_rmw
                    and not fn_has_mem_ld
                    and not mut_keys_fn
                    and not has_tls_rel_fn
                    and not has_undef_data_fn
                    and not non_abi_callees_fn
                )
                is_std_locale_facet_fn = (
                    not triv_mut_fn
                    and not fn_has_rmw
                    and not has_tls_rel_fn
                    and not has_undef_data_fn
                    and not non_abi_callees_fn
                    and any(
                        lk in r_l[1]
                        for r_l in r_in
                        for lk in (
                            "St5ctypeIcE",
                            "St8time_put",
                            "St7num_put",
                            "St7num_get",
                            "St8messages",
                            "St7collate",
                            "St8moneypunct",
                        )
                    )
                )
                is_std_shptr_dtor = (
                    (
                        (_is_framework_or_abi_sym(fn_o, tc) or fn_o.startswith("_ZNSt"))
                        and not has_stdfn_inv_fn
                        and "unique_ptr" not in fn_o
                    )
                    or fn_o.startswith(
                        (
                            *_NB_PB_INT_PFX,
                            "pybind11_meta_",
                            "pybind11_object_",
                            "pybind11_static_",
                            "pybind11_traverse",
                            "pybind11_clear",
                        )
                    )
                    or is_std_fn_store_only
                    or is_cold_exc_what
                    or is_std_locale_facet_fn
                )
                vptr_cls_nm = (
                    _extract_ptr_cls_mangled(fn_o)
                    if (
                        fn_has_ind_br
                        and fn_is_vptr_shape
                        and not tc.compiler_synth_init_re.match(fn_o)
                        and not mut_keys_fn
                        and not fn_has_rmw
                        and not has_tls_rel_fn
                        and not has_undef_data_fn
                        and not non_abi_callees_fn
                        and not got_fn_syms
                    )
                    else None
                )
                if vptr_cls_nm is not None:
                    facts.unresolved_indirect_syms.add(f"__vptr_cls__:{fn_o}:{vptr_cls_nm}")
                has_pycap_ind_fn = (
                    fn_has_ind_br
                    and not fn_o.startswith(_NB_PB_INT_PFX)
                    and any(c_p.split("@", 1)[0] == "PyCapsule_GetPointer" for c_p in callees_fn)
                )
                is_glob_ind_fn = not is_std_shptr_dtor and (
                    has_pycap_ind_fn
                    or (not tc.compiler_synth_init_re.match(fn_o) and triv_mut_fn)
                    or (
                        fn_has_ind_br
                        and not is_pure_got_multi_br
                        and (
                            mut_keys_fn
                            or (
                                fn_has_rmw
                                and not (
                                    tc.compiler_synth_init_re.match(fn_o)
                                    and not non_abi_callees_fn
                                    and not has_undef_data_fn
                                    and all(
                                        _is_framework_or_abi_sym(g_s, tc)
                                        or _is_host_c_runtime_sym(g_s)
                                        for g_s in got_fn_syms
                                    )
                                )
                            )
                            or has_tls_rel_fn
                            or has_undef_data_fn
                            or has_non_ctor_call_fn
                            or (bool(non_abi_callees_fn) and not has_loc_vt_fn)
                            or (
                                not tc.compiler_synth_init_re.match(fn_o)
                                and (not got_fn_syms or not fn_has_arg0_vptr)
                                and not has_loc_vt_fn
                                and not bool(re.search(r"[PR](?:K|V)*[0-9N]", fn_o))
                                and not (fn_o in pure_loc and fn_has_arg0_vptr)
                            )
                        )
                    )
                )
                is_any_unres_ind_fn = is_glob_ind_fn or (
                    not is_std_shptr_dtor
                    and fn_has_ind_br
                    and not is_pure_got_multi_br
                    and not tc.compiler_synth_init_re.match(fn_o)
                    and "TORCH_LIBRARY_init" not in fn_o
                    and not has_loc_vt_fn
                    and (
                        bool(re.search(r"[PR](?:K|V)*(?:P*F|[0-9N])", fn_o))
                        or (
                            fn_o not in pure_loc
                            and (not fn_o.startswith("_Z") or "Pv" in fn_o or "PKv" in fn_o)
                        )
                    )
                )
                if is_any_unres_ind_fn:
                    facts.unresolved_indirect_syms.add(fn_o)
                if is_glob_ind_fn:
                    facts.global_indirect_syms.add(fn_o)
        for si, rl in func_rngs.items():
            so, ssz = sections[si][3], sections[si][4]
            if si not in unbounded_secs and ssz > 0 and so + ssz <= len(mv):
                by_span_al: dict[tuple[int, int], list[str]] = defaultdict(list)
                for fst, fed, fn_o in rl:
                    if fn_o in facts.defined_symbols:
                        facts.symbol_deps.setdefault(fn_o, set())
                    if fn_o and not fn_o.startswith((".", "$")):
                        by_span_al[(fst, fed)].append(fn_o)
                for alias_fns in by_span_al.values():
                    if len(alias_fns) > 1:
                        m_deps = set().union(*(facts.symbol_deps.get(a, set()) for a in alias_fns))
                        m_cdeps = set().union(
                            *(facts.symbol_call_deps.get(a, set()) for a in alias_fns)
                        )
                        m_lits = set().union(
                            *(facts.symbol_str_literals.get(a, set()) for a in alias_fns)
                        )
                        any_ind = any(a in facts.unresolved_indirect_syms for a in alias_fns)
                        any_gind = any(a in facts.global_indirect_syms for a in alias_fns)
                        any_loc = any(a in facts.comdat_tu_local_syms for a in alias_fns)
                        for a in alias_fns:
                            if m_deps or a in facts.defined_symbols:
                                facts.symbol_deps.setdefault(a, set()).update(m_deps - {a})
                            if m_cdeps:
                                facts.symbol_call_deps.setdefault(a, set()).update(m_cdeps - {a})
                            if m_lits:
                                facts.symbol_str_literals.setdefault(a, set()).update(m_lits)
                            if any_ind:
                                facts.unresolved_indirect_syms.add(a)
                            if any_gind:
                                facts.global_indirect_syms.add(a)
                            if any_loc and a in facts.comdat_symbols:
                                facts.comdat_tu_local_syms.add(a)
        pre_merge_fn_deps = {k_pm: set(v_pm) for k_pm, v_pm in facts.symbol_deps.items()}
        for bsec_i in sorted(unbounded_secs):
            if 0 <= bsec_i < len(sections) and (sections[bsec_i][2] & _SHF_EXECINSTR):
                if any(_is_mutable_ptr_rel(r_b) for r_b in _rels_in(bsec_i, None)):
                    facts.unresolved_indirect_syms.add("__unbounded__")

    for ev_list in sec_tb_events.values():
        if any(ek == "cls" for _, ek, _ in ev_list):
            pend_lits: list[str] = []
            for _, ek, ev in sorted(ev_list, key=lambda x: (x[0], 0 if x[1] == "lit" else 1)):
                if ek == "lit" and ev != "class_":
                    pend_lits.append(ev)
                elif ek == "cls":
                    for pl in pend_lits[-2:]:
                        facts.registration_strings.add(f"__tb_py2cpp__:{pl}\t{ev}")
                    pend_lits.clear()
                elif ek == "sep":
                    pend_lits.clear()

    unb_sec_syms = {
        bsym
        for bsec in unbounded_secs
        for bsym in (*def_by_sec.get(bsec, ()), *(ls for _, _, ls in func_rngs.get(bsec, ())))
    }
    direct_unres_syms = set(facts.unresolved_indirect_syms)
    raw_fn_deps = {k_r: set(v_r) for k_r, v_r in facts.symbol_deps.items()}
    facts.local_call_deps = {k_l: set(v_l) for k_l, v_l in facts.symbol_call_deps.items()}
    for dmap in (facts.symbol_deps, facts.symbol_call_deps):
        for osym in list(dmap):
            rch = _bfs_closure(dmap[osym], lambda c: dmap.get(c, ()) if c in pure_loc else ())
            if rch & (unb_sec_syms | touches_unbounded):
                touches_unbounded.add(osym)
            for ls in rch & pure_loc:
                if osym in facts.comdat_symbols and _is_tu_local_cal(ls):
                    facts.comdat_tu_local_syms.add(osym)
                if ls in facts.unresolved_indirect_syms:
                    facts.unresolved_indirect_syms.add(osym)
                if ls in facts.global_indirect_syms:
                    facts.global_indirect_syms.add(osym)
                if ls in facts.symbol_str_literals:
                    facts.symbol_str_literals.setdefault(osym, set()).update(
                        facts.symbol_str_literals[ls]
                    )
            dmap[osym] = {c for c in rch if c != osym and c not in pure_loc}

    unb_syms = list(unb_sec_syms | touches_unbounded)
    for bsym in unb_syms:
        if bsym in facts.comdat_symbols:
            facts.comdat_tu_local_syms.add(bsym)
        if "__unbounded__" in facts.unresolved_indirect_syms:
            facts.unresolved_indirect_syms.add(bsym)
        facts.unscoped_deps.update(facts.symbol_deps.get(bsym, ()))
    if facts.unscoped_deps:
        rch_u = _bfs_closure(
            facts.unscoped_deps, lambda c: facts.symbol_deps.get(c, ()) if c in pure_loc else ()
        )
        if rch_u & pure_loc & facts.unresolved_indirect_syms:
            facts.unresolved_indirect_syms.add("__unbounded__")
            facts.unresolved_indirect_syms.update(touches_unbounded)
        facts.unscoped_deps = {
            d
            for d in rch_u
            if d not in pure_loc and (d not in local_all or d in facts.defined_symbols)
        }
    for bsym in unb_syms:
        facts.symbol_deps.pop(bsym, None)
        facts.symbol_call_deps.pop(bsym, None)

    def _is_reg_cb_nm(nm: str) -> bool:
        return bool(
            nm
            and tc.framework_reg_re.match(
                restore_symbol(nm.removesuffix(".cold"), tc)
                .qualified_name.lstrip("_")
                .rsplit("::", 1)[-1]
            )
        )

    def _is_def_cb(nm: str) -> bool:
        if not nm or _is_reg_cb_nm(nm):
            return False
        if nm in facts.defined_symbols or nm in facts.local_defined_symbols:
            return True
        if any(m in nm for m in tc.cuda_stub_markers):
            return True
        return restore_symbol(nm, tc).had_stub_wrapper

    def _trav_data(shx: int, snm: str = "") -> bool:
        if sec_names[shx].startswith((".rodata.str", ".debug", ".eh_frame")):
            return False
        return not tc.framework_vtable_re.match(sec_names[shx]) and (
            not snm or not tc.framework_vtable_re.match(snm)
        )

    def _shared_st(shx: int, snm: str, tof: int) -> bool:
        if not (sections[shx][2] & _SHF_WRITE) or (snm and tc.init_ignored_data_re.match(snm)):
            return False
        if (shx, max(0, tof)) in rt_data_keys:
            return True
        return bool(snm and (snm in facts.defined_symbols or snm in rt_data_syms))

    def _inspect_slot(
        init_sym: str, init_t: int, init_shx: int, init_add: int, is_fini: bool = False
    ) -> None:
        scalled, sext, slits, sgot_u = set(), set(), set(), set()
        stouched = sunres = False
        sroot, q = init_sym, deque()

        def _enq(shx: int, fnm: str, rng: Optional[tuple[int, int]], add_c: bool = True) -> None:
            if add_c and fnm and not tc.compiler_synth_init_re.match(fnm):
                scalled.add(fnm)
            if fnm and _is_opaque_external_body_sym(fnm, tc):
                return
            q.append((shx, None if shx in unbounded_secs else rng))

        if init_t == _STT_SECTION and 0 <= init_shx < len(sections):
            fh = func_idx[init_shx].find(init_add) if init_shx in func_idx else None
            sroot = fh[2] if fh else init_sym
            _enq(init_shx, fh[2] if fh else "", (fh[0], fh[1]) if fh else None)
        elif 0 < init_shx < len(sections):
            _enq(init_shx, init_sym, fn_rng.get((init_shx, init_sym)))
        elif init_sym:
            scalled.add(init_sym)

        nv_sti = bool(sroot and tc.nvcc_sti_re.match(sroot))
        vis: set[tuple[int, Optional[tuple[int, int]]]] = set()
        slot_reg_addr_fns: list[tuple[int, str, Optional[tuple[int, int]]]] = []
        slot_has_ri = treg_ri = False
        while q:
            csec, crng = it = q.popleft()
            if it in vis:
                continue
            vis.add(it)
            if csec in unbounded_secs:
                crng = None
            cex = bool(sections[csec][2] & _SHF_EXECINSTR)
            cfh = (
                func_idx[csec].find(crng[0])
                if (cex and crng is not None and csec in func_idx)
                else None
            )
            cur_fn_raw = cfh[2] if cfh else ""
            cur_fn = (
                restore_symbol(cur_fn_raw.removesuffix(".cold"), tc).qualified_name.lstrip("_")
                if cur_fn_raw
                else ""
            )
            in_torch_reg = bool(cur_fn and tc.framework_reg_re.match(cur_fn.rsplit("::", 1)[-1]))
            irels, gloads = list(_rels_in(csec, crng)), set()
            has_tl_init_call = any("TorchLibraryInit" in r_tl[1] for r_tl in irels)
            has_ext_mut_slot = any(
                not r_e[6]
                and r_e[3] == _SHN_UNDEF
                and r_e[1]
                and not _is_framework_or_abi_sym(r_e[1], tc)
                and not tc.init_ignored_data_re.match(r_e[1])
                for r_e in irels
            )
            if cex and (
                cur_fn_raw in facts.unresolved_indirect_syms
                or (crng is None and "__unbounded__" in facts.unresolved_indirect_syms)
            ):
                slot_has_ri = sunres = True
            if (
                in_torch_reg
                and cur_fn_raw
                and any(
                    not _is_framework_or_abi_sym(c_tr, tc)
                    and not tc.cuda_rt_boilerplate_re.match(c_tr)
                    for c_tr in facts.symbol_call_deps.get(cur_fn_raw, ())
                )
            ):
                treg_ri = slot_has_ri = sunres = True
            if cex and csec not in unbounded_secs and len(func_rngs.get(csec, ())) > 1:
                for o_st, o_ed, o_fn in func_rngs.get(csec, ()):
                    if (
                        (o_fn in pure_loc or o_fn in hidden_fn_syms)
                        and (not in_torch_reg or o_fn not in data_reloc_fns)
                        and not (
                            ".cold" in o_fn
                            and not tc.compiler_synth_init_re.match(o_fn.split(".cold", 1)[0])
                        )
                        and (has_tl_init_call or not _is_reg_cb_nm(o_fn))
                    ):
                        _enq(csec, o_fn, (o_st, o_ed), not in_torch_reg and not _is_reg_cb_nm(o_fn))
            for _, snm, st_t, shx, add, tof, ic, ig in irels:
                in_s = 0 < shx < len(sections)
                tex = in_s and bool(sections[shx][2] & _SHF_EXECINSTR)
                if cex and shx in rodata and 0 <= tof <= len(rodata[shx]):
                    rb_s = rodata[shx]
                    et_s = tof
                    if (et_s == len(rb_s) or rb_s[et_s] == 0) and et_s > 0 and rb_s[et_s - 1] != 0:
                        ks = et_s - 1
                        while (
                            ks > 0
                            and rb_s[ks - 1] != 0
                            and (chr(rb_s[ks - 1]).isalnum() or rb_s[ks - 1] == 95)
                        ):
                            ks -= 1
                        if ks == 0 or rb_s[ks - 1] == 0:
                            et_s = ks
                    if (
                        0 <= et_s < len(rb_s)
                        and (sl := read_cstr(rb_s, et_s))
                        and _EXPORT_IDENT_CSTR_RE.match(sl)
                    ):
                        slits.add(sl)
                if st_t == _STT_SECTION and 0 <= shx < len(sections):
                    if sections[shx][2] & _SHF_EXECINSTR:
                        fi = func_idx.get(shx) if cex else ns_func_idx.get(shx)
                        fh = (
                            fi.find(max(0, tof) if cex else add)
                            if (fi and (cex or shx not in unbounded_secs))
                            else None
                        )
                        fnm = fh[2] if fh else ""
                        if (
                            not cex
                            and sec_names[csec].startswith((".data.rel.ro", ".rodata"))
                            and not nv_sti
                        ):
                            sunres = True
                        if cex and not ic and in_torch_reg and fh is not None:
                            slot_reg_addr_fns.append((shx, fnm, (fh[0], fh[1])))
                        elif not cex or ic or has_tl_init_call or has_ext_mut_slot or not nv_sti:
                            _enq(
                                shx,
                                fnm,
                                (fh[0], fh[1]) if fh else None,
                                not (fh is not None and _is_reg_cb_nm(fnm)),
                            )
                    elif _trav_data(shx):
                        if shx in cd_secs:
                            sext.update(
                                cd_s0
                                for cd_s0 in def_by_sec.get(shx, ())
                                if cd_s0 in facts.comdat_symbols
                                and not cd_s0.startswith(meta_pfxs)
                                and not tc.init_ignored_data_re.match(cd_s0)
                                and _trav_data(shx, cd_s0)
                            )
                        if cex and (sections[shx][2] & _SHF_WRITE):
                            dh = (
                                sym_idx[shx].find(max(0, tof) if st_t == _STT_SECTION else add)
                                if shx in sym_idx
                                else None
                            )
                            ds = dh[2] if dh else ""
                            if not (ds and tc.framework_vtable_re.match(ds)):
                                stouched |= _shared_st(shx, ds, tof)
                                if (
                                    sec_names[shx].startswith(".data.rel.ro")
                                    and not in_torch_reg
                                    and not nv_sti
                                    and ds
                                    and ds.startswith("_ZTV")
                                ):
                                    for _, v_snm, v_stt, v_shx, _, v_tof, _, _ in _rels_in(
                                        shx, (dh[0], dh[1]) if dh else None
                                    ):
                                        if 0 < v_shx < len(sections) and (
                                            sections[v_shx][2] & _SHF_EXECINSTR
                                        ):
                                            v_fh = (
                                                func_idx[v_shx].find(max(0, v_tof))
                                                if v_stt == _STT_SECTION and v_shx in func_idx
                                                else None
                                            )
                                            v_fn = v_fh[2] if v_fh else v_snm
                                            _enq(
                                                v_shx,
                                                v_fn,
                                                (v_fh[0], v_fh[1])
                                                if v_fh
                                                else fn_rng.get((v_shx, v_fn)),
                                            )
                                        elif (
                                            v_shx == _SHN_UNDEF
                                            and v_snm
                                            and not v_snm.startswith(("_ZTI", "_ZTS", "DW.ref."))
                                            and not _is_framework_or_abi_sym(v_snm, tc)
                                        ):
                                            scalled.add(v_snm)
                                            sext.add(v_snm)
                                elif (
                                    sec_names[shx].startswith(".data.rel.ro")
                                    and not in_torch_reg
                                    and not nv_sti
                                    and not (
                                        ds
                                        and ds.startswith(
                                            ("_ZTV", "_ZTC", "_ZTT", "_ZTI", "DW.ref.")
                                        )
                                    )
                                ):
                                    q.append((shx, (dh[0], dh[1]) if dh else None))
                                elif not sec_names[shx].startswith(".data.rel.ro"):
                                    q.append((shx, (dh[0], dh[1]) if dh else None))
                        elif not cex or not sec_names[shx].startswith(".rodata"):
                            q.append((shx, None))
                elif snm and not snm.startswith((".L", "$", "_ZGV", "_ZTI", "_ZTS")):
                    if (
                        snm.startswith("_ZTV")
                        and not tc.framework_vtable_re.match(snm)
                        and not in_torch_reg
                        and not nv_sti
                    ):
                        sext.add(snm)
                    if not cex:
                        if not snm.startswith("_ZTV") and not tc.compiler_synth_init_re.match(snm):
                            scalled.add(snm)
                        if tex:
                            _enq(shx, "", fn_rng.get((shx, snm)), False)
                        elif in_s and _trav_data(shx, snm):
                            q.append((shx, None))
                    elif in_s:
                        if not tex:
                            stouched |= _shared_st(shx, snm, tof)
                            if (
                                snm
                                and (
                                    snm in facts.comdat_symbols
                                    or snm in (wptr_def_syms - cxx_obj_syms - py_desc_syms)
                                )
                                and not snm.startswith(meta_pfxs)
                                and not tc.init_ignored_data_re.match(snm)
                                and _trav_data(shx, snm)
                            ):
                                sext.add(snm)
                            elif shx in cd_secs:
                                for cd_d in def_by_sec.get(shx, ()):
                                    if (
                                        cd_d in facts.comdat_symbols
                                        and not cd_d.startswith(meta_pfxs)
                                        and not tc.init_ignored_data_re.match(cd_d)
                                        and _trav_data(shx, cd_d)
                                    ):
                                        sext.add(cd_d)
                            if _trav_data(shx, snm):
                                q.append((shx, sym_rng.get((shx, snm))))
                        elif ic:
                            if not _is_framework_or_abi_sym(snm, tc):
                                if in_torch_reg and not tc.cuda_rt_boilerplate_re.match(snm):
                                    treg_ri = slot_has_ri = sunres = True
                                _enq(shx, snm, fn_rng.get((shx, snm)))
                        elif ig:
                            gloads.add(snm)
                            if in_torch_reg:
                                slot_reg_addr_fns.append((shx, snm, fn_rng.get((shx, snm))))
                            elif (
                                not nv_sti
                                and not _is_framework_or_abi_sym(snm, tc)
                                and not tc.cuda_rt_boilerplate_re.match(snm)
                                and not tc.init_ignored_data_re.match(snm)
                                and not _is_reg_cb_nm(snm)
                            ):
                                sgot_u.add(snm)
                        elif has_tl_init_call or (not nv_sti and not _is_def_cb(snm)):
                            loc_r = fn_rng.get((shx, snm))
                            _enq(
                                shx,
                                snm if has_tl_init_call else "",
                                loc_r,
                                has_tl_init_call and not (loc_r is not None and _is_reg_cb_nm(snm)),
                            )
                    elif ic:
                        scalled.add(snm)
                        if (
                            not _is_framework_or_abi_sym(snm, tc)
                            and not tc.cuda_rt_boilerplate_re.match(snm)
                            and not _is_host_c_runtime_sym(snm)
                        ):
                            sext.add(snm)
                            if in_torch_reg:
                                treg_ri = slot_has_ri = sunres = True
                    elif ig:
                        gloads.add(snm)
                        if (
                            aarch64_no_plt
                            and st_t != _STT_OBJECT
                            and _is_framework_or_abi_sym(snm, tc)
                        ):
                            scalled.add(snm)
                        _op_reg_keys = (
                            "_def",
                            "_impl",
                            "defI",
                            "def_",
                            "RegisterOperators",
                            "impl_",
                            "defineMethod",
                            "addProperty",
                        )
                        _cond_call_keys = (
                            "hasCUDA",
                            "is_available",
                            "device_count",
                            "getenv",
                            "secure_getenv",
                            "dlopen",
                            "dlsym",
                            "sysconf",
                        )
                        has_op_reg_i = False
                        if in_torch_reg:

                            def _is_tl_cb_reg(sym_s: str) -> bool:
                                if any(k_op in sym_s for k_op in _op_reg_keys):
                                    return True
                                return "3def" in sym_s and not bool(
                                    re.search(r"3defEPKc$|3defEN3c10", sym_s)
                                )

                            has_cond_call_i = any(
                                (r_q[6] or r_q[7])
                                and r_q[1]
                                and (
                                    any(ck in r_q[1] for ck in _cond_call_keys)
                                    or (
                                        q_qn := restore_symbol(r_q[1], tc).qualified_name
                                    ).startswith("at::")
                                    or "::cuda::" in q_qn
                                )
                                for r_q in irels
                            )
                            all_tl_ptrs = {
                                (
                                    (
                                        "loc",
                                        (func_idx[r_p[3]].find(max(0, r_p[5])) or ("", "", ""))[2]
                                        or str(r_p[5]),
                                    )
                                    if 0 < r_p[3] < len(sections)
                                    and (sections[r_p[3]][2] & _SHF_EXECINSTR)
                                    else ("ext", r_p[1])
                                )
                                for r_p in irels
                                if not r_p[6]
                                and (
                                    (
                                        0 < r_p[3] < len(sections)
                                        and (sections[r_p[3]][2] & _SHF_EXECINSTR)
                                    )
                                    or (
                                        r_p[7]
                                        and r_p[3] == _SHN_UNDEF
                                        and r_p[2] != _STT_OBJECT
                                        and r_p[1]
                                        and not tc.init_ignored_data_re.match(r_p[1])
                                        and not _is_host_c_runtime_sym(r_p[1])
                                        and not (
                                            aarch64_no_plt
                                            and (
                                                _is_tl_cb_reg(r_p[1])
                                                or "TorchLibraryInit" in r_p[1]
                                            )
                                        )
                                    )
                                )
                            }
                            if aarch64_no_plt:
                                has_arm_reg = any(
                                    r_op[7] and _is_tl_cb_reg(r_op[1]) for r_op in irels
                                )
                                n_ro_ops = len(
                                    {
                                        (r_s[3], r_s[5])
                                        for r_s in irels
                                        if not r_s[6] and r_s[3] in rodata
                                    }
                                )
                                has_op_reg_i = bool(
                                    has_arm_reg
                                    and not has_cond_call_i
                                    and n_ro_ops > 0
                                    and len(all_tl_ptrs) <= n_ro_ops
                                )
                            else:
                                pend_all_i: set[tuple[str, str]] = set()
                                n_reg_i = 0
                                win_ok_i = True
                                for r_w in sorted(irels, key=lambda x: x[0]):
                                    if r_w[6] and _is_tl_cb_reg(r_w[1]):
                                        n_reg_i += 1
                                        if len(pend_all_i) <= 1:
                                            pend_all_i.clear()
                                        else:
                                            win_ok_i = False
                                    elif (
                                        not r_w[6]
                                        and 0 < r_w[3] < len(sections)
                                        and (sections[r_w[3]][2] & _SHF_EXECINSTR)
                                    ):
                                        pend_all_i.add(
                                            (
                                                "loc",
                                                (
                                                    func_idx[r_w[3]].find(max(0, r_w[5]))
                                                    or ("", "", "")
                                                )[2]
                                                or str(r_w[5]),
                                            )
                                        )
                                    elif (
                                        r_w[7]
                                        and not r_w[6]
                                        and r_w[3] == _SHN_UNDEF
                                        and r_w[2] != _STT_OBJECT
                                        and r_w[1]
                                        and not tc.init_ignored_data_re.match(r_w[1])
                                        and not _is_host_c_runtime_sym(r_w[1])
                                    ):
                                        pend_all_i.add(("ext", r_w[1]))
                                has_op_reg_i = bool(
                                    n_reg_i > 0
                                    and not has_cond_call_i
                                    and win_ok_i
                                    and not pend_all_i
                                    and len(all_tl_ptrs) <= n_reg_i
                                )
                        if st_t == _STT_OBJECT and not tc.init_ignored_data_re.match(snm):
                            stouched = True
                            sext.add(snm)
                            if in_torch_reg:
                                treg_ri = slot_has_ri = sunres = True
                        elif (
                            in_torch_reg
                            and not has_op_reg_i
                            and not _is_framework_or_abi_sym(snm, tc)
                            and not tc.init_ignored_data_re.match(snm)
                            and not _is_host_c_runtime_sym(snm)
                        ):
                            treg_ri = slot_has_ri = sunres = True
                            if snm.split("@", 1)[0] != "__pthread_key_create" and not (
                                aarch64_no_plt and (_is_tl_cb_reg(snm) or "TorchLibraryInit" in snm)
                            ):
                                sgot_u.add(snm)
                        elif (
                            not in_torch_reg
                            and not _is_framework_or_abi_sym(snm, tc)
                            and not tc.init_ignored_data_re.match(snm)
                            and not _is_host_c_runtime_sym(snm)
                            and snm.split("@", 1)[0] != "__pthread_key_create"
                        ):
                            sgot_u.add(snm)
                    elif not tc.init_ignored_data_re.match(snm) and not _is_host_c_runtime_sym(snm):
                        sext.add(snm)
                        if in_torch_reg and not _is_framework_or_abi_sym(snm, tc):
                            treg_ri = slot_has_ri = sunres = True

            if cex and not in_torch_reg and not nv_sti:
                atexit_nms = ("__cxa_atexit", "atexit", "__aeabi_atexit", "__cxa_thread_atexit")
                has_cb_call = has_tl_init_call or any(
                    (
                        (r_c[6] or csec != r_c[3])
                        and r_c[2] == _STT_SECTION
                        and 0 < r_c[3] < len(sections)
                        and (sections[r_c[3]][2] & _SHF_EXECINSTR)
                        and not (
                            r_c[3] in func_idx
                            and (fh_c := func_idx[r_c[3]].find(max(0, r_c[5]))) is not None
                            and tc.compiler_synth_init_re.match(fh_c[2])
                        )
                    )
                    or (
                        (r_c[6] or r_c[7])
                        and r_c[1]
                        and (
                            r_c[1].split("@", 1)[0] in atexit_nms
                            or (
                                (
                                    restore_symbol(r_c[1], tc).qualified_name.startswith(
                                        ("std::", "__gnu_cxx::")
                                    )
                                    or not _is_framework_or_abi_sym(r_c[1], tc)
                                )
                                and not tc.cuda_rt_boilerplate_re.match(r_c[1])
                            )
                        )
                    )
                    for r_c in irels
                )
                if has_cb_call:
                    addr_fns_i = {
                        (
                            fh_a[2]
                            if r_a[2] == _STT_SECTION
                            and 0 < r_a[3] < len(sections)
                            and (sections[r_a[3]][2] & _SHF_EXECINSTR)
                            and r_a[3] in func_idx
                            and (fh_a := func_idx[r_a[3]].find(max(0, r_a[5])))
                            else (
                                r_a[1]
                                if r_a[1]
                                and not r_a[1].startswith((".", "$"))
                                and (
                                    r_a[3] == _SHN_UNDEF
                                    or (
                                        0 < r_a[3] < len(sections)
                                        and (sections[r_a[3]][2] & _SHF_EXECINSTR)
                                    )
                                )
                                else ""
                            )
                        )
                        for r_a in irels
                        if not r_a[6]
                    }
                    for g_cb in gloads | {s_a for s_a in addr_fns_i if s_a}:
                        is_reg_cb = _is_reg_cb_nm(g_cb)
                        if (
                            is_reg_cb
                            or (
                                not _is_framework_or_abi_sym(g_cb, tc)
                                and not tc.cuda_rt_boilerplate_re.match(g_cb)
                            )
                        ) and not tc.init_ignored_data_re.match(g_cb):
                            found_loc = False
                            for ds_g in range(len(sections)):
                                if gr_g := fn_rng.get((ds_g, g_cb)):
                                    found_loc = True
                                    _enq(ds_g, g_cb, gr_g, not is_reg_cb)
                            if not found_loc or not is_reg_cb:
                                scalled.add(g_cb)
            if treg_ri and (stouched or sext):
                slot_has_ri = sunres = True
            if not q and slot_reg_addr_fns:
                if (
                    slot_has_ri
                    or stouched
                    or sext
                    or sunres
                    or any(
                        not (tc.cuda_rt_boilerplate_re.match(c) or _is_framework_or_abi_sym(c, tc))
                        for c in scalled
                    )
                ):
                    pend = slot_reg_addr_fns.copy()
                    slot_reg_addr_fns.clear()
                    for r_shx, r_fnm, r_rng in pend:
                        _enq(r_shx, r_fnm, r_rng, True)
        if (
            (sroot and sroot in facts.unresolved_indirect_syms)
            or any(
                c in facts.unresolved_indirect_syms
                or c.split("@", 1)[0] in ("PyCapsule_Import", "PyCapsule_GetPointer")
                for c in scalled
            )
            or (
                any(c.split("@", 1)[0] in _DLSYM_LOADER_SYMS for c in scalled)
                and (
                    not slits
                    or any(c.split("@", 1)[0] in ("getenv", "secure_getenv") for c in scalled)
                )
            )
        ):
            sunres = True
        bp_c = sum(
            1
            for c in scalled
            if tc.cuda_rt_boilerplate_re.match(c) or _is_framework_or_abi_sym(c, tc)
        )
        has_reg_call = any(
            tc.cuda_rt_boilerplate_re.match(c)
            or (
                c.split("@", 1)[0] not in _PURE_C_ABI_INTRINSICS
                and not c.startswith(tc.cxx_abi_prefixes)
                and _is_framework_or_abi_sym(c, tc)
            )
            for c in scalled
        )
        if bp_c < len(scalled) or stouched or sext or sunres or not has_reg_call:
            facts.has_unexempt_init_slot = True
            facts.init_called_symbols |= scalled
            facts.init_data_symbols |= sext
            facts.init_got_undef_symbols |= sgot_u
            if scalled and slits:
                facts.init_str_literals |= slits
        if sunres:
            facts.has_unresolved_init_indirect = True

    for si, (_, sh_t, _, _, sz, _, _, _) in enumerate(sections):
        if sz > 0 and (
            sh_t in (_SHT_INIT_ARRAY, _SHT_FINI_ARRAY)
            or sec_names[si].startswith((".init_array", ".ctors", ".fini_array", ".dtors"))
        ):
            is_f_si = sh_t == _SHT_FINI_ARRAY or sec_names[si].startswith((".fini_array", ".dtors"))
            if srels := relocs_by_sec.get(si, ()):
                for _, isym, it, ishx, iadd, _, _, _ in srels:
                    _inspect_slot(isym, it, ishx, iadd, is_f_si)
            else:
                facts.has_unexempt_init_slot = True

    facts.undefined_symbols -= facts.defined_symbols
    facts.weak_undefined_symbols -= facts.defined_symbols
    all_syms = facts.defined_symbols | facts.undefined_symbols
    has_nb_or_pb = any("nanobind" in s or "pybind11" in s for s in all_syms)
    if not is_cubin:
        for ro_mv in rodata.values():
            r_raw = bytes(ro_mv)
            if _ELF_MAGIC in r_raw or b"\x50\xed\x55\xba" in r_raw:
                r_mut = bytearray(r_raw)
                m_idx = 0
                while 0 <= (m_at := r_raw.find(b"\x50\xed\x55\xba", m_idx)) <= len(r_raw) - 16:
                    _, m_v, m_h, m_f = struct.unpack_from("<IHHQ", r_raw, m_at)
                    if m_v == 1 and m_h >= 16 and m_f > 0 and m_at + m_h <= len(r_raw):
                        m_end = min(len(r_raw), m_at + m_h + m_f)
                        r_mut[m_at:m_end] = b"\x00" * (m_end - m_at)
                        m_idx = m_end
                    else:
                        m_idx = m_at + 4
                for emb_p in _iter_fatbin_elf_payloads(bytes(r_mut)):
                    ep_b = bytes(emb_p)
                    if ep_b and (ep_at := r_mut.find(ep_b)) >= 0:
                        r_mut[ep_at : ep_at + len(ep_b)] = b"\x00" * len(ep_b)
                r_b = bytes(r_mut)
            else:
                r_b = r_raw
            facts.registration_strings.update(
                s
                for nm in _NUL_CSTR_IDENT_RE.finditer(r_b)
                if (s := nm.group(1).decode("ascii", "ignore"))
            )
            facts.registration_strings.update(
                ms
                for mm in _NUL_MANGLED_CSTR_RE.finditer(r_b)
                if (ms := mm.group(1).decode("ascii", "ignore")) and not ms.startswith(meta_pfxs)
            )
            for m in _PRINTABLE_STR_RE.finditer(r_b):
                if s := m.group(1).decode("ascii", "ignore").strip():
                    facts.registration_strings.add(s)
                    if (
                        "(" in s
                        and (im := _IDENT_PREFIX_RE.match(s))
                        and "::" in (idn := im.group(1))
                    ):
                        facts.registration_strings.add(idn)
        for si, (_, sh_t, sh_f_e, off, sz, _, _, _) in enumerate(sections):
            sn = sec_names[si]
            if (
                sh_t == _SHT_PROGBITS
                and sz >= 64
                and off + sz <= len(mv)
                and not (sh_f_e & _SHF_EXECINSTR)
                and not sn.startswith((".debug", ".eh_frame", ".comment"))
            ):
                is_fb_s = "fatbin" in sn or "nv_fatb" in sn or sn.startswith(".rodata.tllm_incbin")
                raw_sec_b = (
                    bytes(mv[off : off + sz])
                    if (is_fb_s or mv[off : off + sz].tobytes().find(_ELF_MAGIC) >= 0)
                    else b""
                )
                for emb_b in _iter_fatbin_elf_payloads(raw_sec_b) if raw_sec_b else ():
                    facts.embedded_cuda_shas.add(hashlib.sha256(emb_b).digest())
                    if emb := parse_elf_bytes(emb_b, f"{object_id}@fatbin", tc):
                        facts.cuda_kernels |= emb.cuda_kernels
        py_meth_tbl_fns: set[str] = set()
        verified_py_meth_tbls: set[str] = set()
        for dsi_d in range(len(sections)):
            sh_t_d, sh_f_d, do_d, dsz_d = sections[dsi_d][1:5]
            if (
                sh_t_d == _SHT_NOBITS
                or (sh_f_d & _SHF_EXECINSTR)
                or do_d + dsz_d > len(mv)
                or sec_names[dsi_d].startswith((".rodata.str", ".debug", ".eh_frame"))
            ):
                continue
            drels_d = list(_rels_in(dsi_d, None))
            ro_any_str = {r[0] for r in drels_d if r[3] in rodata and 0 <= r[5] < len(rodata[r[3]])}
            ro_dund = {
                r[0]
                for r in drels_d
                if r[3] in rodata
                and 0 <= r[5] < len(rodata[r[3]])
                and read_cstr(rodata[r[3]], r[5]) in _C_INVOKED_CLASS_SLOT_DUNDERS
            }
            is_vt_sname = any(
                k_vt in sec_names[dsi_d] for k_vt in ("._ZTV", "._ZTC", "._ZTT", "._ZTI")
            )
            tbl_all_str_paired: set[str] = set()
            if not func_rngs and py_meth_tbl_owners:
                for bs_t, be_t, dnm_t in sym_rngs.get(dsi_d, ()):
                    if dnm_t in py_meth_tbl_owners:
                        crels_t = [
                            r_t[0]
                            for r_t in _rels_in(dsi_d, (bs_t, be_t))
                            if (
                                0 < r_t[3] < len(sections)
                                and bool(sections[r_t[3]][2] & _SHF_EXECINSTR)
                            )
                            or (r_t[3] == _SHN_UNDEF and bool(r_t[1]))
                        ]
                        if crels_t and all((ro_t - ptr_sz) in ro_any_str for ro_t in crels_t):
                            tbl_all_str_paired.add(dnm_t)
                            verified_py_meth_tbls.add(dnm_t)
            for ro_p, snm_p, stt_p, shx_p, add_p, _, _, _ in drels_d:
                own_dp = sym_idx[dsi_d].find(ro_p) if dsi_d in sym_idx else None
                is_vtable_rel = is_vt_sname or bool(
                    own_dp and own_dp[2].startswith(("_ZTV", "_ZTC", "_ZTT", "_ZTI"))
                )
                is_code_t = (
                    0 < shx_p < len(sections) and bool(sections[shx_p][2] & _SHF_EXECINSTR)
                ) or (shx_p == _SHN_UNDEF and bool(snm_p))
                tfn_p = (
                    pfh_m[2]
                    if (
                        stt_p == _STT_SECTION
                        and shx_p in func_idx
                        and (pfh_m := func_idx[shx_p].find(add_p))
                    )
                    else snm_p
                )
                if (ro_p - ptr_sz) in ro_dund and is_code_t and tfn_p:
                    if not tfn_p.startswith(_NB_PB_INT_PFX):
                        facts.torchbind_prop_dtor_syms.add(tfn_p)
                elif (
                    (
                        has_py_coarsen_api
                        or py_inits
                        or (own_dp is not None and own_dp[2] in tbl_all_str_paired)
                    )
                    and not is_vtable_rel
                    and (ro_p - ptr_sz) in ro_any_str
                    and is_code_t
                    and tfn_p
                    and own_dp is not None
                    and own_dp[2] in py_meth_tbl_owners
                ):
                    py_meth_tbl_fns.add(tfn_p)
                elif (
                    (has_py_coarsen_api or py_inits)
                    and not is_vtable_rel
                    and (ro_p - ptr_sz) not in ro_any_str
                    and is_code_t
                    and tfn_p
                    and not tfn_p.startswith(
                        (".", "$", "_ZTV", "_ZTI", "_ZTS", "DW.ref.", *_NB_PB_INT_PFX)
                    )
                    and not (own_dp is not None and own_dp[2].startswith(_NB_PB_INT_PFX))
                    and not _is_framework_or_abi_sym(tfn_p, tc)
                ):
                    if shx_p == _SHN_UNDEF:
                        facts.py_called_symbols.add(tfn_p)
                    elif tfn_p not in py_inits:
                        py_inits.append(tfn_p)
            for bs_d, be_d, dnm_d in sym_rngs.get(dsi_d, ()):
                if (
                    dnm_d not in facts.defined_data_symbols
                    and dnm_d not in facts.local_defined_symbols
                ):
                    continue
                for _, snm_s, stt_s, shx_s, add_s, _, _, _ in _rels_in(dsi_d, (bs_d, be_d)):
                    if stt_s == _STT_SECTION:
                        if (
                            0 < shx_s < len(sections)
                            and (sections[shx_s][2] & _SHF_EXECINSTR)
                            and shx_s in func_idx
                        ):
                            fh_s = func_idx[shx_s].find(add_s)
                            ts_s = fh_s[2] if fh_s else ""
                        elif shx_s in sym_idx and (dh_s := sym_idx[shx_s].find(add_s)):
                            ts_s = dh_s[2]
                        else:
                            ts_s = ""
                    else:
                        ts_s = snm_s
                    if ts_s and not ts_s.startswith((".", "$")):
                        facts.data_obj_refs.setdefault(dnm_d, set()).add(ts_s)
                        if (
                            has_py_coarsen_api
                            and shx_s == _SHN_UNDEF
                            and not _is_framework_or_abi_sym(ts_s, tc)
                        ):
                            facts.py_undef_refs.add(ts_s)
        for osym_r in list(facts.defined_symbols | facts.local_defined_symbols):
            if osym_r in raw_fn_deps and osym_r not in unb_syms:
                rch_p = _bfs_closure(
                    raw_fn_deps[osym_r], lambda c: raw_fn_deps.get(c, ()) if c in pure_loc else ()
                )
                facts.symbol_deps.setdefault(osym_r, set()).update(
                    c for c in rch_p if c != osym_r and c not in pure_loc
                )
        for wd_nm in (
            wptr_def_syms
            - cxx_obj_syms
            - py_desc_syms
            - (
                {s_ao for s_ao in atexit_obj_syms if s_ao.startswith("_ZZ")}
                if not facts.has_unresolved_init_indirect
                else set()
            )
        ):
            if not wd_nm.startswith(_NB_PB_INT_PFX):
                facts.unresolved_indirect_syms.add(f"__wptr__:{wd_nm}")
        for vt_m in verified_py_meth_tbls:
            facts.data_obj_refs.pop(vt_m, None)
        if verified_py_meth_tbls and py_meth_tbl_fns:
            for d_m in facts.defined_data_symbols:
                if d_m in facts.symbol_deps:
                    facts.symbol_deps[d_m] -= py_meth_tbl_fns
        loc_dsyms = pure_loc & set(facts.data_obj_refs)
        same_o_fns = pure_loc | facts.defined_symbols
        for fn_k in set(raw_fn_deps) | facts.defined_data_symbols:
            is_d_k = fn_k in facts.defined_data_symbols
            rdeps_k = (
                facts.data_obj_refs.get(fn_k, set())
                if is_d_k
                else _bfs_closure(
                    raw_fn_deps.get(fn_k, ()),
                    lambda c: raw_fn_deps.get(c, ()) if c in same_o_fns else (),
                )
            )
            if fn_k in pure_loc or not (
                ld_seeds := (set(rdeps_k) & loc_dsyms)
                - (verified_py_meth_tbls if is_d_k else set())
            ):
                continue
            for ld in _bfs_closure(
                ld_seeds,
                lambda d: (
                    (set(facts.data_obj_refs.get(d, ())) & loc_dsyms)
                    - (verified_py_meth_tbls if is_d_k else set())
                ),
            ):
                for er in (e for e in facts.data_obj_refs.get(ld, ()) if e not in pure_loc):
                    facts.data_obj_refs.setdefault(fn_k, set()).add(er)
                    if not is_d_k:
                        facts.symbol_deps.setdefault(fn_k, set()).add(er)

    else:
        py_desc_ref_fns = set()
        py_meth_tbl_fns = set()
        pre_merge_fn_deps = {}

    nb_pb_tramp_syms = {
        s_nb for s_nb in (pure_loc | facts.comdat_symbols) if s_nb.startswith(_NB_PB_INT_PFX)
    }

    def _loc_ext_deps(ls_k: str) -> set[str]:
        loc_pool = pure_loc | nb_pb_tramp_syms
        return {
            c_l
            for c_l in _bfs_closure(
                pre_merge_fn_deps.get(ls_k, set()) | set(facts.local_call_deps.get(ls_k, ())),
                lambda x: (
                    (pre_merge_fn_deps.get(x, set()) | set(facts.local_call_deps.get(x, ())))
                    if x in loc_pool
                    else ()
                ),
            )
            if c_l not in loc_pool and not _is_framework_or_abi_sym(c_l, tc)
        }

    def _own_fn_rel_syms(fn_s_q: str) -> set[str]:
        out_r: set[str] = set()
        for psec_o in range(len(sections)):
            if psec_o not in unbounded_secs and (er_o := fn_rng.get((psec_o, fn_s_q))) is not None:
                for r_o in _rels_in(psec_o, er_o):
                    if r_o[1] and not r_o[1].startswith((".", "$")):
                        out_r.add(r_o[1])
        return out_r

    _py_cb_reg_keys = (
        "def_fn",
        "nb_func",
        "nb_method",
        "func_create",
        "method_create",
        "cpp_function",
        "def_static",
    )
    _py_cond_keys = ("hasCUDA", "dlopen", "dlsym")
    _data_mem_ptr_re = re.compile(r"M(?:\d+[A-Za-z_]\w*|N.+?E)(?!F)")
    _void_ptr_cpp_fn_re = re.compile(
        r"E.*P(?:K|V)*v|^_Z\d+[A-Za-z_]\w*(?:B\d+[A-Za-z_]\w*)*.*P(?:K|V)*v"
    )

    def _is_fn_prop_sym(sym_p: str) -> bool:
        if any(
            pk in sym_p
            for pk in (
                "def_property",
                "addProperty",
                "def_prop_ro",
                "def_prop_rw",
                "property_install",
            )
        ):
            return True
        if any(pk in sym_p for pk in ("def_readwrite", "def_readonly", "def_rw", "def_ro")):
            return not bool(_data_mem_ptr_re.search(sym_p))
        return False

    _unreg_cache: dict[str, tuple[set[str], bool]] = {}

    def _unreg_py_fn_ptrs(fn_sym_q: str) -> tuple[set[str], bool]:
        if (cached_u := _unreg_cache.get(fn_sym_q)) is not None:
            return cached_u
        own_pm_deps = set(pre_merge_fn_deps.get(fn_sym_q, ()))
        loc_data_ext_q = {
            er_d
            for ld_q in _bfs_closure(
                own_pm_deps & loc_dsyms,
                lambda d_x: set(facts.data_obj_refs.get(d_x, ())) & loc_dsyms,
            )
            for er_d in facts.data_obj_refs.get(ld_q, ())
            if er_d not in pure_loc
        }
        base_deps_q = (
            (own_pm_deps | loc_data_ext_q)
            if fn_sym_q in pre_merge_fn_deps
            else set(facts.symbol_deps.get(fn_sym_q, ()))
        )
        vt_deps_q = {
            vm_s
            for d_v in list(base_deps_q)
            if d_v.startswith(("_ZTV", "_ZTC", "_ZTT"))
            for vm_s in (*facts.data_obj_refs.get(d_v, ()), *facts.symbol_deps.get(d_v, ()))
        }
        non_ref_def_data = {
            d_s
            for d_s in facts.defined_data_symbols
            if d_s.startswith(("_ZTV", "_ZTC", "_ZTT", "_ZTI", "_ZTS", "DW.ref."))
            or d_s in cxx_obj_syms
            or (not facts.data_obj_refs.get(d_s) and not facts.symbol_deps.get(d_s))
        }
        own_code_refs_q = _own_fn_rel_syms(fn_sym_q)
        cand_got_q = (
            (base_deps_q | vt_deps_q) - (py_meth_tbl_fns - own_code_refs_q) - non_ref_def_data
        )
        if not (has_nb_or_pb or has_py_coarsen_api):
            return cand_got_q, False
        ex_ok_q = True
        consumed_syms: set[str] = set()
        consumed_locs: set[str] = set()
        non_reg_syms: set[str] = set()
        for psec_w in range(len(sections)):
            if (erng_w := fn_rng.get((psec_w, fn_sym_q))) is None:
                continue
            rin_pw_raw = sorted(
                _rels_in(psec_w, None if psec_w in unbounded_secs else erng_w), key=lambda x: x[0]
            )
            if _range_has_ind_branch(psec_w, erng_w, rin_pw_raw):
                ex_ok_q = False
            hg_in_w = [
                (hoff_s, hsym_s, hld_s)
                for hoff_s, hsym_s, hld_s in hoisted_got_calls_by_sec.get(psec_w, ())
                if psec_w in unbounded_secs or (erng_w[0] <= hoff_s < erng_w[1])
            ]
            hoisted_ld_offs = {hld_s for _, _, hld_s in hg_in_w if hld_s >= 0}
            hg_synth = [
                (hoff_s, hsym_s, 0, _SHN_UNDEF, 0, 0, True, False, "")
                for hoff_s, hsym_s, _ in hg_in_w
            ]
            rf_synth = [
                (loff_s, "", _STT_SECTION, psec_w, 0, 0, False, False, lsym_s)
                for loff_s, lsym_s in pc_rel_lea_by_sec.get(psec_w, ())
                if psec_w in unbounded_secs or (erng_w[0] <= loff_s < erng_w[1])
            ]
            rin_pw = sorted(
                [
                    *((*r_o, "") for r_o in rin_pw_raw if r_o[0] not in hoisted_ld_offs),
                    *rf_synth,
                    *hg_synth,
                ],
                key=lambda x: x[0],
            )
            cs_offs_sec = callee_saved_got_offs.get(psec_w, ())
            pend_py_all: list[tuple[str, str]] = []
            last_cons_set: set[str] = set()
            prev_cons_set: set[str] = set()
            for r_pw_ext in rin_pw:
                r_pw, rf_lsym = r_pw_ext[:8], r_pw_ext[8]
                if (r_pw[6] or r_pw[7]) and r_pw[1] and any(ck in r_pw[1] for ck in _py_cond_keys):
                    ex_ok_q = False
                is_prop_w = bool(r_pw[1] and _is_fn_prop_sym(r_pw[1]))
                is_type_reg_w = bool(
                    not is_prop_w
                    and r_pw[1]
                    and r_pw[1].startswith("_Z")
                    and any(
                        nk in r_pw[1]
                        for nk in (
                            "nb_type_new",
                            "nb_enum",
                            "enum_base",
                            "generic_type",
                            "initialize_generic",
                        )
                    )
                )
                is_cb_reg_w = bool(
                    not is_prop_w
                    and not is_type_reg_w
                    and r_pw[1]
                    and r_pw[1].startswith("_Z")
                    and (
                        any(
                            nk in r_pw[1]
                            for nk in (
                                "nb_func_new",
                                "nb_method_new",
                                "func_create",
                                "method_create",
                            )
                        )
                        or (
                            ("nanobind" in r_pw[1] or "pybind11" in r_pw[1])
                            and any(dk in r_pw[1] for dk in ("def_static", "3defI", "3defE"))
                        )
                        or ("PF" in r_pw[1] and any(rk in r_pw[1] for rk in _py_cb_reg_keys))
                    )
                )
                if (r_pw[6] or (aarch64_no_plt and r_pw[7])) and is_prop_w:
                    undo_prop = last_cons_set | (
                        prev_cons_set
                        if any(
                            rw_k in r_pw[1]
                            for rw_k in (
                                "def_property",
                                "addProperty",
                                "def_prop_rw",
                                "property_install",
                            )
                        )
                        else set()
                    )
                    if undo_prop:
                        consumed_syms -= undo_prop
                        consumed_locs -= undo_prop
                        non_reg_syms |= undo_prop
                    last_cons_set, prev_cons_set = set(), set()
                    for pk_nr, sn_nr in pend_py_all:
                        non_reg_syms.add(sn_nr)
                        if pk_nr == "loc":
                            non_reg_syms |= _loc_ext_deps(sn_nr)
                    pend_py_all.clear()
                elif (r_pw[6] or (aarch64_no_plt and r_pw[7])) and (is_cb_reg_w or is_type_reg_w):
                    cand_pend = [
                        pt_u
                        for pt_u in pend_py_all
                        if (
                            (
                                pt_u[1].startswith(_NB_PB_INT_PFX)
                                and not any(dk in pt_u[1] for dk in ("D0Ev", "D1Ev", "D2Ev"))
                            )
                            or not _is_framework_or_abi_sym(pt_u[1], tc)
                        )
                    ]
                    nb_pb_locs = [pt_u for pt_u in cand_pend if pt_u[1].startswith(_NB_PB_INT_PFX)]
                    other_pend = [pt_u for pt_u in cand_pend if pt_u not in nb_pb_locs]
                    if is_type_reg_w:
                        if nb_pb_locs:
                            prev_cons_set = last_cons_set
                            last_cons_set = set()
                            for _, sn_c in nb_pb_locs:
                                consumed_locs.add(sn_c)
                                last_cons_set |= {sn_c} | _loc_ext_deps(sn_c)
                            consumed_syms |= last_cons_set
                        pend_py_all[:] = other_pend
                    elif (len(other_pend) == 1 and len(nb_pb_locs) <= 4) or (
                        len(other_pend) == 0 and len(nb_pb_locs) >= 1
                    ):
                        prev_cons_set = last_cons_set
                        last_cons_set = set()
                        for pk_c, sn_c in (*other_pend, *nb_pb_locs):
                            if pk_c == "loc" or sn_c in nb_pb_tramp_syms:
                                consumed_locs.add(sn_c)
                                last_cons_set |= {sn_c} | _loc_ext_deps(sn_c)
                            else:
                                last_cons_set.add(sn_c)
                        consumed_syms |= last_cons_set
                        pend_py_all.clear()
                    elif cand_pend:
                        ex_ok_q = False
                        last_cons_set = set()
                        pend_py_all.clear()
                    else:
                        pend_py_all.clear()
                elif (r_pw[6] or (aarch64_no_plt and r_pw[7])) and r_pw[1]:
                    last_cons_set, prev_cons_set = set(), set()
                    cs_nm = r_pw[1].split("@", 1)[0]
                    is_cb_consuming_call = (
                        cs_nm in ("pthread_once", "pthread_create", "atexit")
                        or "call_once" in cs_nm
                        or "St6thread" in cs_nm
                        or (
                            not cs_nm.startswith(("_Z", "Py", "_Py"))
                            and not _is_host_c_runtime_sym(cs_nm)
                            and not _PY_EXT_LIB_C_RE.match(cs_nm)
                            and cs_nm not in ("getenv", "secure_getenv")
                            and not tc.cuda_rt_boilerplate_re.match(cs_nm)
                        )
                        or (
                            cs_nm.startswith("_Z")
                            and not _is_framework_or_abi_sym(cs_nm, tc)
                            and not cs_nm.startswith(_NB_PB_INT_PFX)
                            and ("PF" in cs_nm or bool(_void_ptr_cpp_fn_re.search(cs_nm)))
                        )
                    )
                    if consumed_syms and is_cb_consuming_call:
                        non_reg_syms |= consumed_syms
                        consumed_locs.clear()
                    if pend_py_all:
                        nb_idx = (
                            -1
                            if is_cb_consuming_call
                            else next(
                                (
                                    idx_h
                                    for idx_h, (_, sn_h) in enumerate(pend_py_all)
                                    if sn_h.startswith(_NB_PB_INT_PFX)
                                ),
                                -1,
                            )
                        )
                        keep_s = (
                            pend_py_all[max(0, nb_idx - 1) : nb_idx + 1]
                            if (nb_idx >= 0 and len(pend_py_all) <= 4)
                            else []
                        )
                        for pk_nr, sn_nr in pend_py_all:
                            if (pk_nr, sn_nr) not in keep_s:
                                non_reg_syms.add(sn_nr)
                                if pk_nr == "loc" or sn_nr in nb_pb_tramp_syms:
                                    non_reg_syms |= _loc_ext_deps(sn_nr)
                        pend_py_all[:] = keep_s
                elif (
                    not r_pw[6]
                    and 0 < r_pw[3] < len(sections)
                    and (sections[r_pw[3]][2] & _SHF_EXECINSTR)
                ):
                    pt_loc = (
                        "loc",
                        rf_lsym
                        or (func_idx[r_pw[3]].find(max(0, r_pw[5])) or ("", "", ""))[2]
                        or str(r_pw[5]),
                    )
                    if (
                        pt_loc[1].startswith(_NB_PB_INT_PFX)
                        and not any(dk in pt_loc[1] for dk in ("D0Ev", "D1Ev", "D2Ev"))
                    ) or not _is_framework_or_abi_sym(pt_loc[1], tc):
                        if r_pw[0] in cs_offs_sec:
                            non_reg_syms.add(pt_loc[1])
                            non_reg_syms |= _loc_ext_deps(pt_loc[1])
                        if not (e_machine == _EM_AARCH64 and pt_loc in pend_py_all):
                            pend_py_all.append(pt_loc)
                elif (
                    r_pw[7]
                    and not r_pw[6]
                    and r_pw[3] == _SHN_UNDEF
                    and r_pw[2] != _STT_OBJECT
                    and r_pw[1]
                    and r_pw[1] not in facts.defined_data_symbols
                    and not _is_host_c_runtime_sym(r_pw[1])
                    and not r_pw[1].startswith(("Py", "_Py"))
                    and not _is_framework_or_abi_sym(r_pw[1], tc)
                    and not tc.init_ignored_data_re.match(r_pw[1])
                ):
                    if r_pw[0] in cs_offs_sec:
                        non_reg_syms.add(r_pw[1])
                    pt_ext = ("ext", r_pw[1])
                    if not (e_machine == _EM_AARCH64 and pt_ext in pend_py_all):
                        pend_py_all.append(pt_ext)
            if pend_py_all:
                ex_ok_q = False
        if ex_ok_q and consumed_syms:
            eff_clocs = consumed_locs - non_reg_syms
            live_reach = _bfs_closure(
                (pre_merge_fn_deps.get(fn_sym_q, set()) | vt_deps_q) - eff_clocs,
                lambda x: (
                    (
                        (pre_merge_fn_deps.get(x, set()) | facts.data_obj_refs.get(x, set()))
                        - eff_clocs
                    )
                    if x in nb_pb_tramp_syms
                    else ()
                ),
            )
            if (
                fn_sym_q not in direct_unres_syms
                and eff_clocs
                and not (live_reach & direct_unres_syms)
            ):
                facts.unresolved_indirect_syms.discard(fn_sym_q)
            live_ext = (live_reach - nb_pb_tramp_syms) - (
                consumed_syms
                - {d_l for lc_k in eff_clocs for d_l in _loc_ext_deps(lc_k)}
                - non_reg_syms
            )
            eff_cons = consumed_syms - (non_reg_syms | live_ext)
            raw_rem_u = cand_got_q - eff_cons
            direct_lcalls_q = set(facts.local_call_deps.get(fn_sym_q, ()))
            rem_pl_addr = (raw_rem_u & pure_loc) - direct_lcalls_q
            exp_rem_u = (raw_rem_u - rem_pl_addr) | {
                e_l for s_pl in rem_pl_addr for e_l in _loc_ext_deps(s_pl)
            }
            res_u = exp_rem_u, True
            _unreg_cache[fn_sym_q] = res_u
            return res_u
        res_f = cand_got_q, False
        _unreg_cache[fn_sym_q] = res_f
        return res_f

    exempt_slot_ptrs: set[str] = set()
    for ps_chk in _bfs_closure(
        set(py_inits), lambda s_p: set(facts.local_call_deps.get(s_p, ())) & pure_loc
    ):
        if ps_chk in pure_loc:
            rem_q, ok_q = _unreg_py_fn_ptrs(ps_chk)
            if ok_q:
                exempt_slot_ptrs |= (
                    set(pre_merge_fn_deps.get(ps_chk, facts.symbol_deps.get(ps_chk, ())))
                    - rem_q
                    - set(facts.symbol_call_deps.get(ps_chk, ()))
                    - set(facts.local_call_deps.get(ps_chk, ()))
                )
    if has_nb_or_pb:
        for fn_nb in facts.defined_symbols:
            rem_nb, ok_nb = _unreg_py_fn_ptrs(fn_nb)
            if ok_nb and fn_nb not in facts.unresolved_indirect_syms:
                loc_sub_nb = _bfs_closure(
                    (set(facts.local_call_deps.get(fn_nb, ())) & pure_loc) - nb_pb_tramp_syms,
                    lambda s_l: (
                        (set(facts.local_call_deps.get(s_l, ())) & pure_loc) - nb_pb_tramp_syms
                    ),
                )
                if all(s_l not in facts.unresolved_indirect_syms for s_l in loc_sub_nb):
                    all_rem_nb = (rem_nb - pure_loc) | {
                        r_sub
                        for s_l in loc_sub_nb
                        for r_sub in (_unreg_py_fn_ptrs(s_l)[0] - pure_loc)
                    }
                    all_c_nb = set(facts.symbol_call_deps.get(fn_nb, ())) | {
                        c_sub for s_l in loc_sub_nb for c_sub in facts.symbol_call_deps.get(s_l, ())
                    }
                    rem_nb_f = {
                        r_n
                        for r_n in all_rem_nb
                        if not (r_n in facts.comdat_symbols and r_n.startswith(_NB_PB_INT_PFX))
                        and not r_n.startswith(f"{fn_nb}.cold")
                    }
                    cdeps_nb = {
                        c_n
                        for c_n in all_c_nb
                        if not (c_n in facts.comdat_symbols and c_n.startswith(_NB_PB_INT_PFX))
                    }
                    facts.py_registrar_deps[fn_nb] = rem_nb_f | cdeps_nb
                    if not (
                        (rem_nb_f - cdeps_nb)
                        - {"_Py_NoneStruct", "_Py_TrueStruct", "_Py_ZeroStruct"}
                    ):
                        facts.py_registrar_syms.add(fn_nb)
    if has_py_coarsen_api and not py_inits and not has_nb_or_pb:
        facts.has_unexempt_init_slot = True
        for u_pc in facts.undefined_symbols:
            if (
                not _is_framework_or_abi_sym(u_pc, tc)
                and not _is_host_c_runtime_sym(u_pc)
                and not _PY_EXT_LIB_C_RE.match(u_pc)
            ):
                facts.py_called_symbols.add(u_pc)
    for py_sym in py_inits:
        facts.has_unexempt_init_slot = True
        py_exec_syms = _bfs_closure(
            {py_sym},
            lambda s_e: [
                nx_e
                for nx_e in (
                    set(facts.local_call_deps.get(s_e, ()))
                    | set(facts.symbol_call_deps.get(s_e, ()))
                    | (
                        _unreg_py_fn_ptrs(s_e)[0]
                        - (
                            (exempt_slot_ptrs - _own_fn_rel_syms(s_e))
                            if s_e in py_desc_ref_fns
                            else set()
                        )
                    )
                )
                if (nx_e in facts.local_defined_symbols or nx_e in facts.defined_symbols)
                and not _is_framework_or_abi_sym(nx_e, tc)
                and not nx_e.startswith(_NB_PB_INT_PFX)
            ],
        )
        for esym in list(py_exec_syms):
            esym_unreg, esym_ok_u = _unreg_py_fn_ptrs(esym)
            for psec in range(len(sections)):
                if (erng := fn_rng.get((psec, esym))) is None:
                    continue
                if psec in unbounded_secs:
                    if "__unbounded__" in facts.unresolved_indirect_syms:
                        facts.has_unresolved_init_indirect = True
                    facts.py_called_symbols.update(
                        u_c for u_c in facts.unscoped_deps if not _is_framework_or_abi_sym(u_c, tc)
                    )
                for _, dsnm, dst_t, dshx, _, _, d_ic, _ in _rels_in(
                    psec, None if psec in unbounded_secs else erng
                ):
                    if (
                        dshx == _SHN_UNDEF
                        and dsnm
                        and not d_ic
                        and not _is_host_c_runtime_sym(dsnm)
                        and not dsnm.startswith(
                            ("_Py_", "PyExc_", "PyType_Type", "PyBaseObject_Type")
                        )
                        and not _is_framework_or_abi_sym(dsnm, tc)
                        and not tc.init_ignored_data_re.match(dsnm)
                    ):
                        if dst_t == _STT_OBJECT:
                            facts.init_data_symbols.add(dsnm)
                        if esym_ok_u and dst_t != _STT_OBJECT and dsnm not in esym_unreg:
                            facts.py_exempt_undef_fns.add(dsnm)
                        facts.py_undef_refs.add(dsnm)
        for esym in py_exec_syms:
            if esym in facts.unresolved_indirect_syms:
                facts.torchbind_prop_dtor_syms.add("__py_mod_coarsen__")
            rem_es, ok_es = _unreg_py_fn_ptrs(esym)
            cs = (
                {
                    c_s
                    for c_s in facts.symbol_call_deps.get(esym, ())
                    if not (ok_es and c_s.startswith(_NB_PB_INT_PFX))
                }
                | set(facts.local_call_deps.get(esym, ()))
                | (
                    rem_es
                    - (
                        (exempt_slot_ptrs - _own_fn_rel_syms(esym))
                        if esym in py_desc_ref_fns
                        else set()
                    )
                )
            )
            facts.py_called_symbols.update(
                c
                for c in cs
                if c not in facts.local_defined_symbols
                and (c not in facts.defined_symbols or c in facts.comdat_symbols)
                and not _is_framework_or_abi_sym(c, tc)
            )
            if cs and esym in facts.symbol_str_literals:
                facts.init_str_literals |= facts.symbol_str_literals[esym]
            if any(
                c_dl.split("@", 1)[0] in ("PyCapsule_Import", *_DLSYM_LOADER_SYMS) for c_dl in cs
            ):
                facts.py_undef_refs.add("__unresolved_py_dlsym__")
    if not facts.has_implicit_slot_tu and (has_nb_or_pb or has_py_coarsen_api):
        if any("def_buffer" in s for s in all_syms):
            facts.has_implicit_slot_tu = True
        else:
            facts.torchbind_prop_dtor_syms.add("__scan_nb_pb_slots__")
    if any(_is_fn_prop_sym(s) for s in all_syms) and not (
        facts.torchbind_prop_dtor_syms - {"__py_mod_coarsen__", "__scan_nb_pb_slots__"}
    ):
        facts.has_implicit_slot_tu = True
    return facts


def iter_ar_members(data: bytes | memoryview) -> Iterable[tuple[str, memoryview]]:
    r"""Yield `(member_name, member_bytes)` from a Unix `!<arch>\n` static `.a` archive."""
    mv, end = memoryview(data), len(data)
    if end < 8 or bytes(mv[:8]) != b"!<arch>\n":
        raise ValueError("Malformed ar archive: missing !<arch>\\n header")
    pos, gnu_names = 8, None
    while pos < end:
        if pos + 60 > end or bytes(mv[pos + 58 : pos + 60]) != b"`\n":
            raise ValueError(f"Invalid or truncated ar member header at offset {pos}")
        hdr = bytes(mv[pos : pos + 60])
        sf = hdr[48:58].strip(b" ")
        if not sf or not all(48 <= b <= 57 for b in sf):
            raise ValueError(f"Non-decimal ar member size {hdr[48:58]!r} at offset {pos}")
        sz = int(sf)
        b_end = pos + 60 + sz
        npos = b_end + (b_end & 1)
        if b_end > end or npos > end or npos <= pos:
            raise ValueError(f"Out-of-bounds ar member at offset {pos} (size={sz}, end={end})")
        body, hpos, pos = mv[pos + 60 : b_end], pos, npos
        rname = hdr[0:16].decode("latin1").rstrip(" ")
        if rname == "//":
            gnu_names = bytes(body)
            continue
        if rname in ("/", "/SYM64/", "__.SYMDEF", "__.SYMDEF SORTED"):
            continue
        if rname.startswith("#1/"):
            es = rname[3:]
            if not (es and es.isascii() and es.isdigit()) or (elen := int(es)) > sz:
                raise ValueError(f"Invalid BSD #1/ name {rname!r} at offset {hpos}")
            name, body = (
                bytes(body[:elen]).rstrip(b"\x00").decode("utf-8", errors="replace"),
                body[elen:],
            )
        elif rname.startswith("/"):
            os_s = rname[1:]
            if (
                not (os_s and os_s.isascii() and os_s.isdigit())
                or gnu_names is None
                or (off := int(os_s)) >= len(gnu_names)
            ):
                raise ValueError(f"Malformed GNU ar extended name {rname!r} at offset {hpos}")
            terms = [i for sep in (b"\n", b"\x00") if (i := gnu_names.find(sep, off)) >= 0]
            if not terms:
                raise ValueError(f"Unterminated GNU ar extended name at offset {off}")
            name = gnu_names[off : min(terms)].rstrip(b"/\r").decode("utf-8", errors="replace")
        else:
            name = rname.rstrip("/")
        yield name, body


_GIT_LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/"
_ZSTD_OUT_CHUNK_BYTES = 262144


class _ZstdBuf(ctypes.Structure):
    _fields_ = [("ptr", ctypes.c_void_p), ("size", ctypes.c_size_t), ("pos", ctypes.c_size_t)]


@functools.lru_cache(maxsize=1)
def _load_libzstd() -> Optional[ctypes.CDLL]:
    found = ctypes.util.find_library("zstd")
    for soname in dict.fromkeys(["libzstd.so.1", *([found] if found else []), "libzstd.so"]):
        try:
            lib = ctypes.CDLL(soname)
            bp = ctypes.POINTER(_ZstdBuf)
            lib.ZSTD_createDCtx.argtypes, lib.ZSTD_createDCtx.restype = ([], ctypes.c_void_p)
            lib.ZSTD_freeDCtx.argtypes, lib.ZSTD_freeDCtx.restype = (
                [ctypes.c_void_p],
                ctypes.c_size_t,
            )
            lib.ZSTD_decompressStream.argtypes, lib.ZSTD_decompressStream.restype = (
                [ctypes.c_void_p, bp, bp],
                ctypes.c_size_t,
            )
            lib.ZSTD_isError.argtypes, lib.ZSTD_isError.restype = ([ctypes.c_size_t], ctypes.c_uint)
            lib.ZSTD_getErrorName.argtypes, lib.ZSTD_getErrorName.restype = (
                [ctypes.c_size_t],
                ctypes.c_char_p,
            )
            lib.ZSTD_decompress.argtypes, lib.ZSTD_decompress.restype = (
                [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t],
                ctypes.c_size_t,
            )
            return lib
        except (OSError, AttributeError):
            continue
    return None


class _ZstdStreamReader(io.RawIOBase):
    """Streaming Zstandard reader feeding `tarfile.open(..., mode='r|')` in O(1) memory."""

    def __init__(self, source: Any, lib: ctypes.CDLL) -> None:
        self._src, self._lib = source, lib
        self._ctx = lib.ZSTD_createDCtx()
        if not self._ctx:
            raise ValueError("ZSTD_createDCtx returned NULL")
        self._in = _ZstdBuf()
        self._chunk = b""
        self._rem = 1

    def readable(self) -> bool:
        return True

    def close(self) -> None:
        if self._ctx:
            self._lib.ZSTD_freeDCtx(self._ctx)
            self._ctx = None
        super().close()

    def readinto(self, buf: bytearray | memoryview) -> int:  # type: ignore[override]
        if not buf:
            return 0
        dst = (ctypes.c_char * len(buf)).from_buffer(buf)
        out = _ZstdBuf(ctypes.addressof(dst), len(buf), 0)
        while not out.pos:
            if self._in.pos == self._in.size:
                self._chunk = self._src.read(_ZSTD_OUT_CHUNK_BYTES)
                if not self._chunk:
                    if not self._rem:
                        return 0
                    raise ValueError("incomplete or truncated Zstandard frame")
                self._in = _ZstdBuf(ctypes.cast(self._chunk, ctypes.c_void_p), len(self._chunk), 0)
            prev = self._in.pos
            self._rem = int(
                self._lib.ZSTD_decompressStream(
                    self._ctx, ctypes.byref(out), ctypes.byref(self._in)
                )
            )
            if self._lib.ZSTD_isError(self._rem):
                err = self._lib.ZSTD_getErrorName(self._rem)
                raise ValueError(
                    f"libzstd error: {err.decode('utf-8', 'replace') if err else self._rem}"
                )
            if self._in.pos == prev and not out.pos:
                raise ValueError("incomplete or truncated Zstandard frame")
        return int(out.pos)


def _extract_tar_stream_kernels(
    stream: Any,
    tc: Optional[ToolchainFacts],
    allowed_members: Optional[frozenset[str]] = None,
    allowed_shas: Optional[frozenset[bytes]] = None,
    matched_shas_out: Optional[set[bytes]] = None,
) -> set[str]:
    out: set[str] = set()
    with tarfile.open(fileobj=stream, mode="r|", bufsize=_ZSTD_OUT_CHUNK_BYTES) as tf:
        for m in tf:
            if (
                m.isfile()
                and m.name.endswith(".cubin")
                and (not allowed_members or posixpath.basename(m.name) in allowed_members)
                and (ex := tf.extractfile(m)) is not None
            ):
                with ex:
                    raw_cb = ex.read()
                    sh_cb = (
                        hashlib.sha256(raw_cb).digest()
                        if (allowed_shas is not None or matched_shas_out is not None)
                        else b""
                    )
                    if (allowed_shas is None or sh_cb in allowed_shas) and (
                        f := parse_elf_bytes(raw_cb, m.name, tc)
                    ):
                        out |= f.cuda_kernels
                        (matched_shas_out.add(sh_cb) if matched_shas_out is not None else None)
            tf.members.clear()
    while stream.read(_ZSTD_OUT_CHUNK_BYTES):
        pass
    return out


def extract_cubin_tar_zst_kernels(
    archive_path: Path,
    toolchain_facts: Optional[ToolchainFacts] = None,
    allowed_members: Optional[frozenset[str]] = None,
    allowed_shas: Optional[frozenset[bytes]] = None,
    matched_shas_out: Optional[set[bytes]] = None,
) -> set[str]:
    """Stream verified `EM_CUDA` `STO_CUDA_ENTRY` kernel symbols from `.cubin.tar.zst` or `.cubin`."""
    if not archive_path.is_file():
        return set()
    with archive_path.open("rb") as src:
        hdr = src.peek(len(_GIT_LFS_POINTER_PREFIX) + 16)
        if not hdr.strip() or hdr.startswith(_GIT_LFS_POINTER_PREFIX):
            return set()
        if archive_path.suffix == ".cubin":
            raw_s = src.read()
            sh_s = (
                hashlib.sha256(raw_s).digest()
                if (allowed_shas is not None or matched_shas_out is not None)
                else b""
            )
            f = (
                None
                if (allowed_shas is not None and sh_s not in allowed_shas)
                else parse_elf_bytes(raw_s, archive_path.name, toolchain_facts)
            )
            if f and matched_shas_out is not None:
                matched_shas_out.add(sh_s)
            return set(f.cuda_kernels) if f else set()
        if (lib := _load_libzstd()) is None:
            if zb := shutil.which("zstd"):
                with subprocess.Popen(
                    [zb, "-dc", "--", str(archive_path)], stdout=subprocess.PIPE
                ) as pr:
                    assert pr.stdout is not None
                    out = _extract_tar_stream_kernels(
                        pr.stdout, toolchain_facts, allowed_members, allowed_shas, matched_shas_out
                    )
                    if pr.wait() == 0:
                        return out
            if cb := shutil.which("cmake"):
                with tempfile.TemporaryDirectory(prefix="cbts_cubin_") as td:
                    if (
                        subprocess.run(
                            [cb, "-E", "tar", "xf", str(archive_path.resolve())],
                            cwd=td,
                            capture_output=True,
                        ).returncode
                        == 0
                    ):
                        out_c: set[str] = set()
                        for cp in Path(td).rglob("*.cubin"):
                            if (
                                (not allowed_members or cp.name in allowed_members)
                                and (
                                    allowed_shas is None
                                    or (sh_c := hashlib.sha256(raw_c := cp.read_bytes()).digest())
                                    in allowed_shas
                                )
                                and (
                                    fc := parse_elf_bytes(
                                        raw_c
                                        if allowed_shas is not None
                                        else (raw_c := cp.read_bytes()),
                                        cp.name,
                                        toolchain_facts,
                                    )
                                )
                            ):
                                out_c |= fc.cuda_kernels
                                (
                                    matched_shas_out.add(
                                        sh_c
                                        if allowed_shas is not None
                                        else hashlib.sha256(raw_c).digest()
                                    )
                                    if matched_shas_out is not None
                                    else None
                                )
                        return out_c
            raise RuntimeError(
                f"Cannot extract {archive_path}: no Zstandard decompressor available"
            )
        try:
            with _ZstdStreamReader(src, lib) as zr:
                return _extract_tar_stream_kernels(
                    zr, toolchain_facts, allowed_members, allowed_shas, matched_shas_out
                )
        except Exception as exc:
            raise RuntimeError(f"Failed to extract cubin archive {archive_path}: {exc}") from exc


def _unescape_ninja_tokens(text: str) -> list[str]:
    toks, cur, i, n = [], [], 0, len(text)
    while i < n:
        if text[i] == "$" and i + 1 < n and text[i + 1] in (" ", ":", "$"):
            cur.append(text[i + 1])
            i += 2
        elif text[i].isspace():
            if cur:
                toks.append("".join(cur))
                cur = []
            i += 1
        else:
            cur.append(text[i])
            i += 1
    return [*toks, "".join(cur)] if cur else toks


def _iter_link_flag_tokens(text: str) -> Iterable[tuple[str, bool]]:
    in_w = False
    for tok in text.replace('"', " ").replace("'", " ").split():
        parts = tok[4:].split(",") if tok.startswith("-Wl,") else [tok]
        for pt in parts:
            if not pt:
                continue
            if "no-whole-archive" in pt:
                in_w = False
            elif "whole-archive" in pt:
                in_w = True
            else:
                yield pt.lstrip(), in_w


def _read_depfile_tokens(dfp: Path) -> list[str]:
    try:
        j = (
            dfp.read_text(encoding="utf-8", errors="ignore")
            .replace("\\\r\n", " ")
            .replace("\\\n", " ")
        )
    except OSError:
        return []
    return j.split(":", 1)[1].split() if ":" in j else []


_CMAKE_COMMENT_RE = re.compile(r"#\[=*\[.*?\]=*\]|#[^\n]*", re.S)


def _scan_py_script_native_inputs(s_rel: str, repo_root: Path) -> set[str]:
    found: set[str] = set()
    sp = repo_root / s_rel
    if s_rel.endswith(".py") and sp.is_file():
        sdir = posixpath.dirname(s_rel)
        with contextlib.suppress(OSError, SyntaxError, UnicodeDecodeError):
            for node in ast.walk(ast.parse(sp.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    v = node.value.strip().replace("\\", "/")
                    if (
                        _NATIVE_PATH_RE.search(v)
                        and not v.startswith("/")
                        and ".." not in v.split("/")
                    ):
                        if (repo_root / sdir / v).is_file():
                            found.add(posixpath.normpath(f"{sdir}/{v}"))
                        elif (repo_root / v).is_file():
                            found.add(posixpath.normpath(v))
    return found


def _find_cbts_inputs_sidecar(
    bdir: Path, gb: str, *, stop_dir: Optional[Path] = None
) -> Optional[list[str]]:
    out_full = (bdir / gb).resolve()
    per_file = Path(f"{out_full}.cbts_inputs.json")
    cands: list[tuple[Path, str]] = []
    if per_file.is_file():
        cands.append((per_file, posixpath.basename(gb)))
    cur_d = out_full.parent
    bdir_r = bdir.resolve()
    stop_r = (
        stop_dir.resolve()
        if stop_dir is not None
        else (out_full.parent.parent if gb.startswith("..") else None)
    )
    while True:
        cand_d = cur_d / ".cbts_inputs.json"
        if cand_d.is_file():
            rel_g = os.path.relpath(out_full, cur_d).replace("\\", "/")
            cands.append((cand_d, rel_g))
        if cur_d == bdir_r or (stop_r is not None and cur_d == stop_r) or cur_d.parent == cur_d:
            break
        cur_d = cur_d.parent
    for prov_f, rel_out in cands:
        try:
            pdata = json.loads(prov_f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            raise ValueError(f"Invalid .cbts_inputs.json for {gb!r}: {prov_f}") from exc
        if not isinstance(pdata, dict):
            raise ValueError(f"Malformed .cbts_inputs.json for {gb!r}: {prov_f}")
        if "output" in pdata and posixpath.basename(str(pdata["output"])) != posixpath.basename(gb):
            continue
        if "outputs" in pdata:
            outs_l = pdata["outputs"]
            if not isinstance(outs_l, list) or (
                rel_out not in outs_l and posixpath.basename(gb) not in outs_l
            ):
                continue
        raw_ins = pdata.get("inputs")
        if not isinstance(raw_ins, list) or not raw_ins:
            raise ValueError(f"Empty or malformed .cbts_inputs.json for {gb!r}: {prov_f}")
        out_ins: list[str] = []
        for pin in raw_ins:
            if not isinstance(pin, str) or not pin.strip():
                raise ValueError(f"Invalid entry in .cbts_inputs.json for {gb!r}: {prov_f}")
            out_ins.append(pin.strip())
        return out_ins
    return None


def _parse_cubin_aggregator_file(
    agg_p: Path, rroot: Path
) -> tuple[set[Path], dict[Path, set[str]], bool]:
    if not agg_p.is_file():
        return set(), {}, False
    sel_arcs, members, txt = set(), defaultdict(set), agg_p.read_text("utf-8", errors="ignore")
    list_p = (
        agg_p.with_name(agg_p.name[:-15] + "_archives.txt")
        if agg_p.name.endswith("_aggregator.cpp")
        else None
    )
    if list_p is not None and list_p.is_file():
        for ap_s in list_p.read_text("utf-8", errors="ignore").splitlines():
            if ap_s.strip() and (ap := Path(ap_s.strip()).resolve()).is_file():
                sel_arcs.add(ap)
                if ap.name.endswith(".cubin.tar.zst"):
                    members[ap].add(ap.name[:-8])
        return sel_arcs, members, True
    inc_names = {
        posixpath.basename(m.group(1) or m.group(2))
        for m in re.finditer(
            r'\.incbin\s+"([^"]+\.cubin)"|TLLM_INCBIN[A-Za-z0-9_]*\s*\([^)]*"([^"]+\.cubin)"\s*\)',
            txt,
        )
        if (m.group(1) or m.group(2))
    }
    if not inc_names:
        return set(), {}, ("AUTO-GENERATED by tllm_cubin_archive.cmake" in txt)
    hint_dirs = [
        Path(m.group(1).strip())
        for m in re.finditer(r"^//\s*(/\S+)\s*$", txt, re.M)
        if Path(m.group(1).strip()).is_dir()
    ]
    stems = {cb[:-6]: cb for cb in inc_names if cb.endswith(".cubin")}
    for sr in hint_dirs or (
        [rroot / "cpp/tensorrt_llm"] if (rroot / "cpp/tensorrt_llm").is_dir() else [rroot]
    ):
        for dp_s, ds_s, fns_s in os.walk(str(sr)):
            ds_s[:] = [d for d in ds_s if d != "_deps" and not d.startswith("build")]
            for fn_s in fns_s:
                if fn_s in inc_names:
                    sel_arcs.add((Path(dp_s) / fn_s).resolve())
                elif fn_s.endswith(".cubin.tar.zst") and (st := fn_s[:-14]) in stems:
                    ap = (Path(dp_s) / fn_s).resolve()
                    sel_arcs.add(ap)
                    members[ap].add(stems[st])
    return sel_arcs, members, bool(sel_arcs)


def _read_gen_dep_and_sidecar(
    gb: str,
    bdir: Path,
    rroot: Path,
    bdir_rel: Optional[str],
    *,
    stop_rroot: bool = False,
    in_repo_gen_map: Optional[Mapping[str, str]] = None,
) -> tuple[set[str], set[str], set[str], bool]:
    na, sa, sub_b, d_ok, saw_d, bdir_res = set(), set(), set(), True, False, bdir.resolve()

    def _as_in_repo_gen(fp_c: Path, rr_c: str) -> Optional[str]:
        if in_repo_gen_map and rr_c in in_repo_gen_map:
            return in_repo_gen_map[rr_c]
        rel_b = os.path.relpath(fp_c.resolve(), bdir_res).replace("\\", "/")
        if (
            Path(f"{fp_c}.d").is_file()
            or _find_cbts_inputs_sidecar(bdir, rel_b, stop_dir=rroot) is not None
        ):
            return rel_b
        return None

    if (dfp := bdir / f"{gb}.d").is_file():
        for dt in _read_depfile_tokens(dfp):
            dp_t = (Path(dt) if os.path.isabs(dt) else (bdir / dt)).resolve()
            if os.path.relpath(dp_t, bdir_res).replace("\\", "/") == gb:
                continue
            saw_d = True
            if (
                dp_t.is_file()
                and (rr_t := _norm_rel(dp_t, rroot))
                and not _is_build_artifact_rel(rr_t, bdir_rel)
            ):
                if (gb_sub := _as_in_repo_gen(dp_t, rr_t)) is not None:
                    sub_b.add(gb_sub)
                else:
                    (na if _NATIVE_PATH_RE.search(rr_t) else sa).add(rr_t)
            elif dp_t.is_file() and (rb_t := _norm_rel(dp_t, bdir)):
                sub_b.add(rb_t)
            else:
                d_ok = False
    ps_ins = _find_cbts_inputs_sidecar(
        bdir,
        gb,
        stop_dir=(rroot if stop_rroot and _norm_rel(bdir / gb, rroot) is not None else None),
    )
    ps_ok = False
    if ps_ins is not None:
        ps_ok = bool(ps_ins)
        for pin in ps_ins:
            fp_in = rroot / pin
            if (
                fp_in.is_file()
                and (rr_in := _norm_rel(fp_in, rroot))
                and not _is_build_artifact_rel(rr_in, bdir_rel)
            ):
                if (gb_sub_p := _as_in_repo_gen(fp_in, rr_in)) is not None:
                    sub_b.add(gb_sub_p)
                else:
                    (na if _NATIVE_PATH_RE.search(rr_in) else sa).add(rr_in)
            elif fp_in.is_file() and (rb_in := _norm_rel(fp_in, bdir)):
                sub_b.add(rb_in)
            else:
                ps_ok = False
    return na, sa, sub_b, ((saw_d and d_ok) or ps_ok)


def _resolve_depfile_or_cubin_gen_inputs(
    gb: str,
    bdir: Path,
    cm_src_root: Path,
    rroot: Path,
    bdir_rel: Optional[str],
    *,
    in_repo_gen_map: Optional[Mapping[str, str]] = None,
    _seen: Optional[set[str]] = None,
) -> tuple[set[str], set[str], bool]:
    seen_g = set(_seen or ())
    if gb in seen_g:
        return set(), set(), False
    seen_g.add(gb)
    nat_f, scr_f, sub_b, direct_ok = _read_gen_dep_and_sidecar(
        gb, bdir, rroot, bdir_rel, stop_rroot=True, in_repo_gen_map=in_repo_gen_map
    )
    for rb_t in sub_b:
        snat, sscr, sver = _resolve_depfile_or_cubin_gen_inputs(
            rb_t, bdir, cm_src_root, rroot, bdir_rel, in_repo_gen_map=in_repo_gen_map, _seen=seen_g
        )
        nat_f |= snat
        scr_f |= sscr
        direct_ok = direct_ok and sver

    def _add(p: Path) -> None:
        if p.is_file() and (rr := _norm_rel(p, rroot)) and not _is_build_artifact_rel(rr, bdir_rel):
            (nat_f if _NATIVE_PATH_RE.search(rr) else scr_f).add(rr)

    def _finish(ver: bool) -> tuple[set[str], set[str], bool]:
        scr_e = expand_py_generator_imports(scr_f, rroot) if scr_f else scr_f
        for sf in scr_e:
            nat_f.update(_scan_py_script_native_inputs(sf, rroot))
        return nat_f, scr_e, ver

    if direct_ok and (nat_f or scr_f):
        return _finish(True)
    if gb.startswith(".."):
        fmha_setup = rroot / "cpp/kernels/fmha_v2/setup.py"
        if fmha_setup.is_file() and (
            posixpath.basename(gb).startswith("fmha_cubin.") or "/fmha_v2_cu/" in gb
        ):
            scr_f.add("cpp/kernels/fmha_v2/setup.py")
            for sub_d in ("src", "train_ops"):
                if (fmha_d := rroot / "cpp/kernels/fmha_v2" / sub_d).is_dir():
                    for fp_m in fmha_d.rglob("*"):
                        if fp_m.is_file() and _NATIVE_PATH_RE.search(fp_m.name):
                            _add(fp_m)
            return _finish(False)
        return _finish(False)
    if gb.endswith((".pb.h", ".pb.cc")):
        p_stem = (gb[:-5] if gb.endswith(".pb.h") else gb[:-6]).split("generated/", 1)[-1]
        for pv in (rroot / "contracts", cm_src_root, rroot):
            if (cand_pf := pv / f"{p_stem}.proto").is_file():
                _add(cand_pf)
                for pm in re.finditer(
                    r'^\s*import\s+(?:public\s+|weak\s+)?"([^"]+)"',
                    cand_pf.read_text("utf-8", "ignore"),
                    re.M,
                ):
                    if (imp_pf := pv / pm.group(1)).is_file():
                        _add(imp_pf)
                if scr_f:
                    return _finish(True)
    if gb.endswith("_cubin_aggregator.cpp"):
        agg_arcs, _, agg_known = _parse_cubin_aggregator_file(bdir / gb, rroot)
        for c_arc in sorted(agg_arcs) if agg_known else ():
            _add(c_arc)
        mod_cand = cm_src_root / "cmake/modules/tllm_cubin_archive.cmake"
        if mod_cand.is_file():
            _add(mod_cand)
        if agg_known:
            return _finish(True)
    return _finish(False)


@dataclass
class _NinjaBuildManifest:
    has_build_ninja: bool = False
    generated_native_inputs: dict[str, set[str]] = field(default_factory=dict)
    generated_script_inputs: dict[str, set[str]] = field(default_factory=dict)
    verified_generated_outputs: set[str] = field(default_factory=set)
    link_inputs_by_output: dict[str, set[str]] = field(default_factory=dict)
    whole_archive_paths: set[Path] = field(default_factory=set)
    expected_compile_objs: set[str] = field(default_factory=set)
    referenced_prebuilt_paths: set[Path] = field(default_factory=set)
    prebuilt_by_output: dict[str, set[Path]] = field(default_factory=dict)
    whole_archive_by_output: dict[str, set[Path]] = field(default_factory=dict)
    test_referenced_paths: set[Path] = field(default_factory=set)
    in_repo_generated_outputs: dict[str, str] = field(default_factory=dict)
    nested_ninja_dirs: list[Path] = field(default_factory=list)
    record_less_inputs: dict[str, set[str]] = field(default_factory=dict)
    stub_verified_outputs: set[str] = field(default_factory=set)
    extracted_cubin_members: dict[Path, set[str]] = field(default_factory=dict)
    build_dep_graph: dict[str, set[str]] = field(default_factory=dict)
    all_build_outputs: set[str] = field(default_factory=set)


def parse_ninja_build_manifest(
    build_dir: Path,
    repo_root: Path,
    *,
    excluded_configs: set[str] | None = None,
    selected_config: str | None = None,
) -> _NinjaBuildManifest:
    """Stream-parse `build.ninja`, its `include`/`subninja` files, and nested Ninja builds.

    Keys are build-tree paths relative to `build_dir`, also for nested builds. An object output
    needs a Ninja dependency record unless its rule is declared without `deps`/`depfile`, the
    edge binds neither, and its inputs inside the repository or build tree are a nonempty set of
    objects, archives, or shared libraries (a link step, such as a CUDA device link). Ninja then
    rebuilds it only when those inputs change, so it keeps them instead of a record (build-tree
    keys, or `repo:<path>` for repository archives).
    """
    manifest = _NinjaBuildManifest()
    root_n = build_dir / "build.ninja"
    if not root_n.is_file():
        return manifest
    manifest.has_build_ninja = True
    bdir_r, rroot_r = build_dir.resolve(), repo_root.resolve()
    bdir_rel = _norm_rel(bdir_r, rroot_r)
    vis: set[Path] = set()
    b2b: dict[str, set[str]] = defaultdict(set)
    nat_in: dict[str, set[str]] = defaultdict(set)
    scr_in: dict[str, set[str]] = defaultdict(set)
    phony_outs: set[str] = set()
    obj_edges: list[list[Any]] = []

    _nvar_re = re.compile(r"\$(?:(\$|[ :])|\{([A-Za-z0-9_.-]+)\}|([A-Za-z0-9_-]+))")

    def _exp_n(text: str, vmap: dict[str, str]) -> tuple[str, bool]:
        unk = False

        def _sub(m: re.Match[str]) -> str:
            nonlocal unk
            if m.group(1) is not None:
                return m.group(0)
            if (k := m.group(2) or m.group(3)) in vmap:
                return vmap[k]
            unk = True
            return ""

        return _nvar_re.sub(_sub, text), unk

    def _cls_in(raw_in: str, base: Path) -> tuple[Optional[str], Optional[str], Optional[Path]]:
        if not raw_in or raw_in.startswith("$"):
            return None, None, None
        ip = (Path(raw_in) if os.path.isabs(raw_in) else (base / raw_in)).resolve()
        rr = _norm_rel(ip, rroot_r)
        if rr and not _is_build_artifact_rel(rr, bdir_rel):
            return rr, (f"repo:{rr}" if ip.suffix == ".a" else None), ip
        rb_rel = _norm_rel(ip, bdir_r)
        return None, (f"ext:{ip.name}" if (rb_rel is None and ip.suffix == ".a") else rb_rel), ip

    def _rec(ob: str, rr: Optional[str], rb: Optional[str]) -> None:
        if rr:
            (nat_in if _NATIVE_PATH_RE.search(rr) else scr_in)[ob].add(rr)
        elif rb and rb != ob:
            b2b[ob].add(rb)

    def _walk(np: Path, base: Path, rules: dict[str, bool], nvars: dict[str, str]) -> None:
        rnp = np.resolve()
        if rnp in vis or not rnp.is_file():
            return
        vis.add(rnp)
        try:
            raw_ls = rnp.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            return
        llines, buf = [], []
        for ln in raw_ls:
            sr = ln.rstrip("\r")
            if sr.endswith("$") and not sr.endswith("$$"):
                buf.append(sr[:-1])
            elif buf:
                llines.append("".join([*buf, sr]))
                buf = []
            else:
                llines.append(sr)
        if buf:
            llines.append("".join(buf))

        cur_outs, cur_link, cur_rule, cur_edge, edge_vars = [], False, None, None, {}
        for line in llines:
            if not line or line.lstrip().startswith("#"):
                continue
            if line[0].isspace():
                lhs_s, eq_s, rhs_s = line.strip().partition("=")
                lhs_k = lhs_s.strip()
                if eq_s and lhs_k in ("deps", "depfile"):
                    if cur_rule is not None:
                        rules[cur_rule] = True
                    if cur_edge is not None:
                        cur_edge[1] = True
                if cur_outs and eq_s and " " not in lhs_k:
                    val_s, _ = _exp_n(rhs_s.strip(), edge_vars)
                    edge_vars[lhs_k] = val_s
                    if (
                        lhs_k == "DEPFILE"
                        and (
                            dfp := Path(val_s) if os.path.isabs(val_s) else (base / val_s)
                        ).is_file()
                    ):
                        for dt in _read_depfile_tokens(dfp):
                            rr, rb, _ = _cls_in(dt.strip(), base)
                            for ob in cur_outs:
                                _rec(ob, rr, rb)
                    elif lhs_k in ("LINK_LIBRARIES", "LINK_FLAGS", "COMMAND"):
                        is_ex_l = any(_is_excluded_rel_obj(o_e) for o_e in cur_outs)
                        for ct, iw in _iter_link_flag_tokens(val_s):
                            if ct.endswith((".a", ".so", ".o", ".obj", ".cubin", ".cubin.tar.zst")):
                                _, rbt, ipt = _cls_in(ct, base)
                                if ipt is not None:
                                    if is_ex_l:
                                        manifest.test_referenced_paths.add(ipt)
                                    else:
                                        manifest.referenced_prebuilt_paths.add(ipt)
                                        for ob in cur_outs:
                                            manifest.prebuilt_by_output.setdefault(ob, set()).add(
                                                ipt
                                            )
                                        if iw and ct.endswith(".a"):
                                            manifest.whole_archive_paths.add(ipt)
                                            for ob in cur_outs:
                                                manifest.whole_archive_by_output.setdefault(
                                                    ob, set()
                                                ).add(ipt)
                                if rbt and not is_ex_l:
                                    for ob in cur_outs:
                                        manifest.link_inputs_by_output.setdefault(ob, set()).add(
                                            rbt
                                        )
                    if lhs_k == "COMMAND":
                        for clean_t in (ct.strip("\"'") for ct in _unescape_ninja_tokens(val_s)):
                            if clean_t.endswith((".py", ".h", ".hpp", ".cuh", ".inc", ".inl")):
                                rr_c, rb_c, _ = _cls_in(clean_t, base)
                                for ob in cur_outs:
                                    _rec(ob, rr_c, rb_c)
                continue

            cur_outs, cur_link, cur_rule, cur_edge = [], False, None, None
            if line.startswith("rule "):
                cur_rule = line[5:].strip()
                rules[cur_rule] = False
                continue
            if line.startswith(("include ", "subninja ")):
                r_sc, v_sc = (
                    (rules, nvars) if line.startswith("include ") else (dict(rules), dict(nvars))
                )
                for st in _unescape_ninja_tokens(_exp_n(line.split(None, 1)[1].strip(), nvars)[0]):
                    if not (
                        excluded_configs
                        and any(
                            posixpath.basename(st) == f"impl-{ec}.ninja" for ec in excluded_configs
                        )
                    ):
                        _walk(Path(st) if os.path.isabs(st) else (base / st), base, r_sc, v_sc)
                continue
            if not line.startswith("build "):
                if (
                    "=" in line
                    and not line.startswith(("default ", "pool "))
                    and (vkn := line.split("=", 1)[0].strip())
                    and " " not in vkn
                    and ":" not in vkn
                ):
                    nvars[vkn] = _exp_n(line.split("=", 1)[1].strip(), nvars)[0]
                continue
            cidx, idx, nln = -1, 6, len(line)
            while idx < nln:
                if line[idx] == "$" and idx + 1 < nln:
                    idx += 2
                elif line[idx] == ":":
                    cidx = idx
                    break
                else:
                    idx += 1
            if cidx < 0 or not (rhs := line[cidx + 1 :].strip()):
                continue
            explicit_rhs, _, order_only_rhs = rhs.partition("||")
            if not (rparts := explicit_rhs.split(None, 1)):
                continue
            rname = rparts[0]
            exp_in_s, unk_e = _exp_n(rparts[1], nvars) if len(rparts) > 1 else ("", False)
            exp_oo_s, unk_oo = _exp_n(order_only_rhs, nvars) if order_only_rhs else ("", False)
            exp_out_s, unk_o = _exp_n(line[6:cidx], nvars)
            rtoks, ootoks, nouts = (
                [rname, *_unescape_ninja_tokens(exp_in_s)],
                (_unescape_ninja_tokens(exp_oo_s) if exp_oo_s else []),
                [],
            )
            for ot in (t for t in _unescape_ninja_tokens(exp_out_s) if t != "|"):
                orr, orb, oip = _cls_in(ot, base)
                if orb:
                    nouts.append(orb)
                elif orr and oip is not None and _NATIVE_PATH_RE.search(orr):
                    rel_b_gen = os.path.relpath(oip, bdir_r).replace("\\", "/")
                    manifest.in_repo_generated_outputs[orr] = rel_b_gen
                    nouts.append(rel_b_gen)
            if not nouts:
                continue
            cur_outs, edge_vars = nouts, dict(nvars)
            if unk_o or unk_e or unk_oo:
                for ob_u in nouts:
                    b2b[ob_u].add("__unres_ninja_var__")
            if rname == "phony":
                phony_outs.update(nouts)
            else:
                manifest.all_build_outputs.update(nouts)
            is_excl_out = all(_is_excluded_rel_obj(o) for o in nouts)
            cur_link = ("_LINKER" in rname or "_ARCHIVE_LINKER" in rname) or any(
                ".so" in posixpath.basename(o) or o.endswith(".a") for o in nouts
            )
            ins = [(itok, *_cls_in(itok, base)) for itok in rtoks[1:] if itok != "|"]
            if obj_outs := [o for o in nouts if o.endswith((".o", ".obj"))]:
                cur_edge = [obj_outs, rules.get(rname, True), ins]
                obj_edges.append(cur_edge)
            cb_nouts = [posixpath.basename(o) for o in nouts if o.endswith(".cubin")]
            arc_ins = [
                ip.resolve()
                for itok, _, _, ip in ins
                if ip is not None and itok.endswith(".cubin.tar.zst")
            ]
            for ap_c in arc_ins:
                st_c = f"{ap_c.name[: -len('.cubin.tar.zst')]}.cubin"
                if mm_c := ({st_c} if st_c in cb_nouts else set(cb_nouts)):
                    manifest.extracted_cubin_members.setdefault(ap_c, set()).update(mm_c)
            for itok, rr, rb, ip in ins:
                if ip is not None and itok.endswith((".a", ".cubin", ".cubin.tar.zst", ".so")):
                    if is_excl_out:
                        manifest.test_referenced_paths.add(ip)
                    else:
                        manifest.referenced_prebuilt_paths.add(ip)
                        ip_r = ip.resolve()
                        st_m = (
                            f"{ip_r.name[: -len('.cubin.tar.zst')]}.cubin"
                            if itok.endswith(".cubin.tar.zst")
                            else ""
                        )
                        for ob in nouts:
                            if not (
                                st_m
                                and ob.endswith(".cubin")
                                and len(arc_ins) > 1
                                and st_m in cb_nouts
                                and posixpath.basename(ob) != st_m
                            ):
                                manifest.prebuilt_by_output.setdefault(ob, set()).add(ip)
                for ob in nouts:
                    if cur_link and rb and not is_excl_out:
                        manifest.link_inputs_by_output.setdefault(ob, set()).add(rb)
                    if rname != "phony" or not (rb and _LINK_ARTIFACT_RE.search(rb)):
                        _rec(ob, rr, rb)
            for otok in ootoks:
                orr_o, orb_o, _ = _cls_in(otok, base)
                if (orr_o and _NATIVE_PATH_RE.search(orr_o)) or (
                    orb_o and not _LINK_ARTIFACT_RE.search(orb_o)
                ):
                    for ob in nouts:
                        _rec(ob, orr_o, orb_o)

    _walk(root_n, bdir_r, {"phony": False}, {"cmake_ninja_workdir": ""})
    if selected_config:
        for alt_n in (
            bdir_r / f"build-{selected_config}.ninja",
            bdir_r / "CMakeFiles" / f"impl-{selected_config}.ninja",
        ):
            if alt_n.is_file() and alt_n.resolve() not in vis:
                _walk(alt_n, bdir_r, {"phony": False}, {"cmake_ninja_workdir": ""})
    for dp, dirs, fns in os.walk(bdir_r):
        dirs[:] = sorted(d for d in dirs if d != "_deps")
        if "build.ninja" in fns and (nb := Path(dp) / "build.ninja").resolve() not in vis:
            manifest.nested_ninja_dirs.append(Path(dp))
            _walk(nb, Path(dp), {"phony": False}, {"cmake_ninja_workdir": ""})
    for obj_outs, needs_rec, ins in obj_edges:
        rl_rb, rl_rr = {rb for _, _, rb, _ in ins if rb}, {rr for _, rr, _, _ in ins if rr}
        rl_all = (*rl_rb, *rl_rr)
        if needs_rec or not rl_all or not all(_LINK_ARTIFACT_RE.search(p) for p in rl_all):
            manifest.expected_compile_objs.update(
                o for o in obj_outs if not _is_excluded_rel_obj(o)
            )
        else:
            for ob in obj_outs:
                manifest.record_less_inputs[ob] = rl_rb | {f"repo:{r}" for r in rl_rr}
    _py_hdr_cache: dict[str, set[str]] = {}

    def _script_sibling_headers(s_rel: str) -> set[str]:
        if s_rel not in _py_hdr_cache:
            _py_hdr_cache[s_rel] = _scan_py_script_native_inputs(s_rel, repo_root)
        return _py_hdr_cache[s_rel]

    cm_src_m = (rroot_r / "cpp") if (rroot_r / "cpp" / "CMakeLists.txt").is_file() else rroot_r
    in_repo_gen_all = dict(manifest.in_repo_generated_outputs)
    for in_map_m in (nat_in, scr_in):
        for ob_m, rr_set_m in list(in_map_m.items()):
            for rr_hit in list(rr_set_m):
                fp_hit = rroot_r / rr_hit
                rel_hit_b = in_repo_gen_all.get(rr_hit) or (
                    os.path.relpath(fp_hit.resolve(), bdir_r).replace("\\", "/")
                    if fp_hit.is_file()
                    and (
                        Path(f"{fp_hit}.d").is_file()
                        or _find_cbts_inputs_sidecar(
                            bdir_r,
                            os.path.relpath(fp_hit.resolve(), bdir_r).replace("\\", "/"),
                            stop_dir=rroot_r,
                        )
                        is not None
                    )
                    else None
                )
                if rel_hit_b and rel_hit_b != ob_m:
                    rr_set_m.discard(rr_hit)
                    b2b[ob_m].add(rel_hit_b)
    cfg_bdir_outs = set(in_repo_gen_all.values())
    direct_na: dict[str, set[str]] = defaultdict(set)
    direct_sa: dict[str, set[str]] = defaultdict(set)
    direct_prov: dict[str, bool] = {}
    cand_q = deque(set(nat_in) | set(scr_in) | set(b2b))
    seen_cand: set[str] = set()
    while cand_q:
        ck = cand_q.popleft()
        if ck in seen_cand:
            continue
        seen_cand.add(ck)
        cand_q.extend(nx_b for nx_b in b2b.get(ck, ()) if nx_b not in seen_cand)
        if ck == "__unres_ninja_var__":
            direct_prov[ck] = False
            continue
        if ck in phony_outs or (
            (ck.startswith("CMakeFiles/") or "/CMakeFiles/" in ck)
            and not _NATIVE_PATH_RE.search(ck)
            and ck not in nat_in
            and ck not in scr_in
            and not b2b.get(ck)
            and ck not in cfg_bdir_outs
        ):
            direct_prov[ck] = True
            continue
        try:
            dna, dsa, dsub, dok = _read_gen_dep_and_sidecar(
                ck, bdir_r, rroot_r, bdir_rel, stop_rroot=True, in_repo_gen_map=in_repo_gen_all
            )
        except ValueError:
            direct_prov[ck] = False
            continue
        direct_na[ck] |= dna
        direct_sa[ck] |= dsa
        b2b[ck] |= dsub
        cand_q.extend(rb_m for rb_m in dsub if rb_m not in seen_cand)
        if dok:
            direct_prov[ck] = True
        elif ck not in nat_in and ck not in scr_in and not b2b.get(ck):
            cnat, cscr, cver = _resolve_depfile_or_cubin_gen_inputs(
                ck, bdir_r, cm_src_m, rroot_r, bdir_rel, in_repo_gen_map=in_repo_gen_all
            )
            direct_na[ck] |= cnat
            direct_sa[ck] |= cscr
            direct_prov[ck] = cver
        else:
            csa, cna = scr_in.get(ck, set()) | direct_sa[ck], nat_in.get(ck, set()) | direct_na[ck]
            direct_prov[ck] = (
                bool(csa)
                and not cna
                and all(s_rel.endswith(".proto") and (rroot_r / s_rel).is_file() for s_rel in csa)
            )

    manifest.build_dep_graph = {k_b: set(v_b) for k_b, v_b in b2b.items() if v_b}
    for gk in (
        c for c in seen_cand if c != "__unres_ninja_var__" and not _LINK_ARTIFACT_RE.search(c)
    ):
        g_cl = _bfs_closure((gk,), lambda c: b2b.get(c, ()))
        sa = expand_py_generator_imports(
            {f for c in g_cl for f in (scr_in.get(c, set()) | direct_sa.get(c, set()))}, rroot_r
        )
        na = {f for c in g_cl for f in (nat_in.get(c, set()) | direct_na.get(c, set()))} | {
            h for s in sa for h in _script_sibling_headers(s)
        }
        if na:
            manifest.generated_native_inputs[gk] = na
        if sa:
            manifest.generated_script_inputs[gk] = sa
        if g_cl and all(direct_prov.get(c, False) for c in g_cl):
            manifest.verified_generated_outputs.add(gk)
    return manifest


_NINJA_DEPS_HDR_RE = re.compile(
    r"^(.*?):\s*#deps\s+(\d+),\s*deps\s+mtime\s+\S+\s+\((VALID|STALE)\)\s*$"
)


@dataclass
class _ParsedNinjaDeps:
    obj_to_repo_files: dict[str, set[str]] = field(default_factory=dict)
    obj_to_gen_build_files: dict[str, set[str]] = field(default_factory=dict)
    obj_primary_source: dict[str, str] = field(default_factory=dict)
    valid_objs: set[str] = field(default_factory=set)


def _parse_ninja_deps_detailed(
    deps_text: str, build_dir: Path, repo_root: Path, base_dir: Optional[Path] = None
) -> _ParsedNinjaDeps:
    """Parse `ninja -t deps` output of the Ninja build in `base_dir`, keyed relative to `build_dir`."""
    bdir_r, rroot_r = build_dir.resolve(), repo_root.resolve()
    base_r = base_dir.resolve() if base_dir is not None else bdir_r
    bdir_rel, res = _norm_rel(bdir_r, rroot_r), _ParsedNinjaDeps()
    dcache: dict[str, tuple[Optional[str], Optional[str]]] = {}
    cobj, cdecl, cstat, cnt, cprim = None, 0, "", 0, ""
    crf, cgf = set(), set()

    def _flush() -> None:
        if cobj is None:
            return
        if cstat == "VALID" and cdecl >= 1 and cnt == cdecl:
            res.valid_objs.add(cobj)
            res.obj_to_repo_files[cobj] = crf
            if cgf:
                res.obj_to_gen_build_files[cobj] = set(cgf)
            if cprim:
                res.obj_primary_source[cobj] = cprim

    oot_gen_dirs: list[Path] = []
    if (cmc_d := bdir_r / "CMakeCache.txt").is_file():
        with contextlib.suppress(OSError):
            for cln_d in cmc_d.read_text("utf-8", errors="ignore").splitlines():
                if (m_gd := re.match(r"^[A-Za-z0-9_]*GEN_DIR:PATH=(.+)$", cln_d)) and m_gd.group(
                    1
                ).strip():
                    oot_gen_dirs.append(Path(m_gd.group(1).strip()).resolve())

    for ln in deps_text.splitlines():
        if not ln:
            continue
        if not ln[0].isspace():
            _flush()
            cnt, crf, cgf, cprim = 0, set(), set(), ""
            if m := _NINJA_DEPS_HDR_RE.match(ln):
                cobj = _norm_build_key(m.group(1).strip(), base_r, bdir_r)
                cdecl, cstat = int(m.group(2)), m.group(3)
            elif ": #deps " in ln:
                cobj = _norm_build_key(ln.split(": #deps ", 1)[0].strip(), base_r, bdir_r)
                cdecl, cstat = -1, "INVALID"
            else:
                cobj = None
        elif cobj is not None and (dr := ln.strip()):
            cnt += 1
            if (rr_rb := dcache.get(dr)) is None:
                dp = Path(dr) if os.path.isabs(dr) else (base_r / dr)
                rr = _norm_rel(dp, rroot_r)
                is_r = bool(rr and not _is_build_artifact_rel(rr, bdir_rel))
                rr_rb = dcache[dr] = (rr, None) if is_r else (None, _norm_rel(dp, bdir_r))
            rr, rb = rr_rb
            if cnt == 1:
                cprim = rr or (f"build:{rb}" if rb else "")
            if rr is not None:
                if _NATIVE_PATH_RE.search(rr) and not rr.endswith((".cubin", ".cubin.tar.zst")):
                    dp_chk = (Path(dr) if os.path.isabs(dr) else (base_r / dr)).resolve()
                    rel_g_chk = os.path.relpath(dp_chk, bdir_r).replace("\\", "/")
                    is_wheel_gen = (
                        posixpath.basename(rr).startswith("fmha_cubin.")
                        or "/fmha_v2_cu/" in f"/{rr}"
                    )
                    if (
                        is_wheel_gen
                        or Path(f"{dp_chk}.d").is_file()
                        or _find_cbts_inputs_sidecar(bdir_r, rel_g_chk, stop_dir=rroot_r)
                        is not None
                    ):
                        cgf.add(rel_g_chk)
                    else:
                        crf.add(rr)
            elif rb:
                cgf.add(rb)
            else:
                dp_oot = (Path(dr) if os.path.isabs(dr) else (base_r / dr)).resolve()
                dp_s = dp_oot.as_posix()
                rel_oot = os.path.relpath(dp_oot, bdir_r).replace("\\", "/")
                if _NATIVE_PATH_RE.search(dp_s) and (
                    posixpath.basename(dp_s).startswith("fmha_cubin.")
                    or "/fmha-gen/" in dp_s
                    or "/fmha_v2_cu/" in dp_s
                    or any(_norm_rel(dp_oot, gd) is not None for gd in oot_gen_dirs)
                    or Path(f"{dp_oot}.d").is_file()
                    or _find_cbts_inputs_sidecar(bdir_r, rel_oot, stop_dir=dp_oot.parent.parent)
                    is not None
                ):
                    cgf.add(rel_oot)
    _flush()
    return res


def _run_ninja_deps_detailed(
    build_dir: Path, repo_root: Path, ninja_dirs: Iterable[Path]
) -> _ParsedNinjaDeps:
    """Read the dependency records of each Ninja build in `ninja_dirs` under one key space."""
    merged = _ParsedNinjaDeps()
    for nd in ninja_dirs:
        cmd = ["ninja", "-C", str(nd), "-t", "deps"]
        pr = subprocess.run(cmd, check=True, capture_output=True, text=True)
        _merge_parsed_ninja_deps(
            merged, _parse_ninja_deps_detailed(pr.stdout, build_dir, repo_root, nd)
        )
    return merged


def _merge_parsed_ninja_deps(acc: _ParsedNinjaDeps, src: _ParsedNinjaDeps) -> _ParsedNinjaDeps:
    acc.obj_to_repo_files.update(src.obj_to_repo_files)
    acc.obj_to_gen_build_files.update(src.obj_to_gen_build_files)
    acc.obj_primary_source.update(src.obj_primary_source)
    acc.valid_objs |= src.valid_objs
    return acc


@dataclass
class CMakeTargetInfo:
    target_id: str
    name: str
    target_type: str
    sources: set[str] = field(default_factory=set)
    generated_sources: set[str] = field(default_factory=set)
    objects: set[str] = field(default_factory=set)
    artifacts: set[str] = field(default_factory=set)
    dependencies: set[str] = field(default_factory=set)
    has_explicit_link_metadata: bool = False
    link_fragments: list[str] = field(default_factory=list)
    whole_archive_libs: set[Path] = field(default_factory=set)
    referenced_link_paths: set[Path] = field(default_factory=set)
    build_scripts: set[str] = field(default_factory=set)
    excluded_config_names: set[str] = field(default_factory=set)
    all_config_names: set[str] = field(default_factory=set)


def _resolve_codemodel_repo_path(raw: str, cm_src: Path, rroot: Path) -> Optional[str]:
    if not raw:
        return None
    if os.path.isabs(raw):
        return _norm_rel(raw, rroot)
    ccm, crp = cm_src / raw, rroot / raw
    if (ccm.exists() or cm_src != rroot) and (rcm := _norm_rel(ccm, rroot)):
        if ccm.exists() or not crp.exists():
            return rcm
    return _norm_rel(crp, rroot)


def parse_codemodel_v2(build_dir: Path, repo_root: Path) -> dict[str, CMakeTargetInfo]:
    """Parse CMake File API `codemodel-v2` reply JSONs in `<build_dir>/.cmake/api/v1/reply`."""
    rdir = build_dir / ".cmake" / "api" / "v1" / "reply"
    cms = sorted(rdir.glob("codemodel-v2-*.json"))
    if not cms:
        return {}
    bdir_r, rroot_r = build_dir.resolve(), repo_root.resolve()
    bdir_rel = _norm_rel(bdir_r, rroot_r)
    cm_data = json.loads(cms[-1].read_text(encoding="utf-8"))
    sraw = str((cm_data.get("paths") or {}).get("source") or "")
    cm_src = (
        (Path(sraw) if os.path.isabs(sraw) else (rroot_r / sraw)).resolve() if sraw else rroot_r
    )
    if not (cfgs := list(cm_data.get("configurations", ()))):
        return {}

    def _parse_cfg(cfg: dict[str, Any]) -> dict[str, CMakeTargetInfo]:
        out: dict[str, CMakeTargetInfo] = {}
        for tref in cfg.get("targets", ()):
            tp = (rdir / jf) if (jf := tref.get("jsonFile")) else None
            if tp is None or not tp.is_file():
                continue
            td = json.loads(tp.read_text(encoding="utf-8"))
            if not (tid := str(td.get("id") or td.get("name") or "")):
                continue
            info = CMakeTargetInfo(tid, str(td.get("name", tid)), str(td.get("type", "")))
            if tdir := str((td.get("paths") or {}).get("source") or ""):
                ocm = "CMakeLists.txt" if tdir == "." else f"{tdir.rstrip('/')}/CMakeLists.txt"
                rcm = _resolve_codemodel_repo_path(ocm, cm_src, rroot_r)
                if rcm and not _is_build_artifact_rel(rcm, bdir_rel):
                    info.build_scripts.add(rcm)
            for btr in (td.get("backtraceGraph") or {}).get("files") or ():
                rbt = _resolve_codemodel_repo_path(str(btr), cm_src, rroot_r)
                if rbt and rbt.endswith(("CMakeLists.txt", ".cmake")):
                    if not _is_build_artifact_rel(rbt, bdir_rel):
                        info.build_scripts.add(rbt)
            for se in td.get("sources", ()):
                if not (sp := se.get("path", "")):
                    continue
                asp = (Path(sp) if os.path.isabs(sp) else (cm_src / sp)).resolve()
                rr = _norm_rel(asp, rroot_r)
                if rr is None and cm_src == rroot_r and not os.path.isabs(sp):
                    rr = _resolve_codemodel_repo_path(sp, cm_src, rroot_r)
                if rr and not se.get("isGenerated") and not _is_build_artifact_rel(rr, bdir_rel):
                    info.sources.add(rr)
                else:
                    rb = _norm_rel(asp, bdir_r)
                    if rb is None and not os.path.isabs(sp) and cm_src == rroot_r:
                        rb = _norm_rel((bdir_r / sp).resolve(), bdir_r)
                    if rb is None and se.get("isGenerated"):
                        rb = os.path.relpath(asp, bdir_r).replace("\\", "/")
                    if rb:
                        if rb.endswith((".o", ".obj")):
                            info.referenced_link_paths.add((bdir_r / rb).resolve())
                        else:
                            info.generated_sources.add(rb)
            for art in td.get("artifacts", ()):
                if ap_r := art.get("path", ""):
                    ap_p = Path(ap_r) if os.path.isabs(ap_r) else (bdir_r / ap_r)
                    if rb := _norm_rel(ap_p, bdir_r):
                        info.artifacts.add(rb)
                        if rb.endswith((".o", ".obj")):
                            info.objects.add(rb)
            for lk in ("link", "archive"):
                if isinstance(lsec := td.get(lk), dict) and "commandFragments" in lsec:
                    info.has_explicit_link_metadata = True
                    raw_fs = lsec.get("commandFragments", ())
                    frags = [f for fe in raw_fs if (f := str(fe.get("fragment") or "").strip())]
                    info.link_fragments.extend(frags)
                    for tok, iw in _iter_link_flag_tokens(" ".join(frags)):
                        if tok.endswith((".a", ".so", ".o", ".obj")):
                            lp = (Path(tok) if os.path.isabs(tok) else (bdir_r / tok)).resolve()
                            info.referenced_link_paths.add(lp)
                            if iw and tok.endswith(".a"):
                                info.whole_archive_libs.add(lp)
            for d in td.get("dependencies", ()):
                if did := str(d.get("id", "")):
                    info.dependencies.add(did)
            out[tid] = info
        return out

    if len(cfgs) == 1:
        targets = _parse_cfg(cfgs[0])
    else:
        cnames = [str(c.get("name") or "<unnamed>") for c in cfgs]
        built = []
        for cn, c in zip(cnames, cfgs):
            ct = _parse_cfg(c)
            t_dirs = tuple(f"/{t.name}.dir/{cn}/" for t in ct.values())
            has_cfg_dir_o = any(
                p.suffix in (".o", ".obj") and any(td in p.as_posix() for td in t_dirs)
                for p in bdir_r.rglob("*")
            )
            has_o = has_cfg_dir_o or any(
                any((bdir_r / a).is_file() for a in t.artifacts)
                or any((bdir_r / o).is_file() for o in t.objects)
                for t in ct.values()
            )
            if has_o:
                built.append((cn, ct, has_cfg_dir_o))
        if len(built) != 1:
            raise ValueError(
                f"Multi-configuration CMake codemodel-v2 ({', '.join(cnames)}) matched {[c for c, *_ in built]}"
            )
        sname, targets, _ = built[0]
        excl = {n for n in cnames if n != sname}
        for ti in targets.values():
            ti.excluded_config_names = set(excl)
            ti.all_config_names = set(cnames)
    return targets


def _merge_toolchain_facts_dicts(dicts: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
    acc: Optional[ToolchainFacts] = None
    for d in dicts:
        acc = merge_toolchain_facts(acc, ToolchainFacts.from_dict(d))
    return acc.to_dict() if acc is not None else None


@dataclass
class NativeBuildGraph:
    """Serialized Post-Merge native build dependency graph and query index."""

    known_files: set[str] = field(default_factory=set)
    host_archs: set[str] = field(default_factory=set)
    object_files: dict[str, set[str]] = field(default_factory=dict)
    object_forward_deps: dict[str, set[str]] = field(default_factory=dict)
    portal_to_objects: dict[str, set[str]] = field(default_factory=dict)
    dlopen_initializer_files: set[str] = field(default_factory=set)
    mv2_family_files: dict[str, set[str]] = field(default_factory=dict)
    weak_hook_symbols: set[str] = field(default_factory=set)
    toolchain_facts: Optional[dict[str, Any]] = None
    incomplete_host_reason: str = ""
    per_host_meta: dict[str, dict[str, Any]] = field(default_factory=dict)
    commit: str = ""

    def __post_init__(self) -> None:
        if self.mv2_family_files and not all(self.mv2_family_files.values()):
            self.mv2_family_files = {k: set(v) for k, v in self.mv2_family_files.items() if v}

    @classmethod
    def merge(cls, graphs: Iterable[NativeBuildGraph]) -> NativeBuildGraph:
        """Fuse per-CPU-arch build graphs (`x86_64` + `aarch64`) while keeping per-arch `.o` subgraphs."""
        all_gs = list(graphs)
        all_commits = {g.commit.strip().lower() for g in all_gs if g.commit.strip()}
        if len(all_commits) > 1:
            raise ValueError(f"Conflicting build graph commits in merge: {sorted(all_commits)}")
        seen_ok_ha, seen_single_ha = set(), set()
        for g in all_gs:
            if (not g.incomplete_host_reason and (seen_ok_ha & g.host_archs)) or (
                len(g.host_archs) == 1 and (seen_single_ha & g.host_archs)
            ):
                raise ValueError(f"Overlapping host_archs in merge: {sorted(g.host_archs)}")
            if not g.incomplete_host_reason:
                seen_ok_ha |= g.host_archs
            if len(g.host_archs) == 1:
                seen_single_ha |= g.host_archs
        if len(all_gs) == 1 and not all_gs[0].incomplete_host_reason and all_gs[0].host_archs:
            return all_gs[0]
        norm_gs = [
            sub
            for g in all_gs
            for sub in (
                [g.extract_host_subgraph(ha) for ha in sorted(g.host_archs)]
                if (len(g.host_archs) > 1 and not g.incomplete_host_reason)
                else [g]
            )
        ]
        rejected, merged_phm = {}, {}
        for g in all_gs:
            for ha_k, hm_v in g.per_host_meta.items():
                if isinstance(hm_v, dict):
                    merged_phm[ha_k] = dict(hm_v)
                    if isinstance(mv_h := merged_phm[ha_k].get("mv2_family_files"), dict):
                        merged_phm[ha_k]["mv2_family_files"] = {
                            k: sorted(v) for k, v in sorted(mv_h.items()) if v
                        }
                    if r_h := str(hm_v.get("incomplete_host_reason") or ""):
                        rejected.setdefault(ha_k, r_h)
        for g in norm_gs:
            if len(g.host_archs) == 1:
                ha0 = next(iter(g.host_archs))
                if g.incomplete_host_reason:
                    rejected.setdefault(ha0, g.incomplete_host_reason)
                prev_dl = set(merged_phm.get(ha0, {}).get("dlopen_initializer_files", ()))
                merged_phm[ha0] = {
                    "known_files": sorted(g.known_files) if not rejected.get(ha0) else [],
                    "dlopen_initializer_files": sorted(prev_dl | g.dlopen_initializer_files),
                    "weak_hook_symbols": sorted(g.weak_hook_symbols),
                    "mv2_family_files": {
                        k: sorted(v) for k, v in sorted(g.mv2_family_files.items()) if v
                    },
                    "toolchain_facts": g.toolchain_facts,
                    "incomplete_host_reason": rejected.get(ha0, g.incomplete_host_reason),
                }
            elif g.incomplete_host_reason:
                for ha_m in g.host_archs:
                    rejected.setdefault(ha_m, g.incomplete_host_reason)
        for ha_r, r_str in rejected.items():
            if ha_r in merged_phm:
                merged_phm[ha_r].update(incomplete_host_reason=r_str, known_files=[])
        extra_dl = set().union(
            *(
                g.dlopen_initializer_files
                for g in norm_gs
                if g.incomplete_host_reason or (g.host_archs & set(rejected))
            ),
            set(),
        )
        items = [
            g
            for g in norm_gs
            if not g.incomplete_host_reason and g.host_archs and not (g.host_archs & set(rejected))
        ]
        c_out = next(iter(all_commits)) if len(all_commits) == 1 else ""
        if not items:
            inc0 = next(
                (r for r in (*rejected.values(), *(g.incomplete_host_reason for g in all_gs)) if r),
                "",
            )
            return cls(
                dlopen_initializer_files=set(extra_dl),
                incomplete_host_reason=inc0,
                per_host_meta=merged_phm,
                commit=c_out,
            )
        merged = cls(
            toolchain_facts=_merge_toolchain_facts_dicts(
                [g.toolchain_facts for g in items if isinstance(g.toolchain_facts, dict)]
            ),
            dlopen_initializer_files=set(extra_dl),
            per_host_meta=merged_phm,
            commit=c_out,
        )
        for g in items:
            merged.known_files |= g.known_files
            merged.host_archs |= g.host_archs
            merged.dlopen_initializer_files |= g.dlopen_initializer_files
            merged.weak_hook_symbols |= g.weak_hook_symbols
            for fam, fset in g.mv2_family_files.items():
                (merged.mv2_family_files.setdefault(fam, set()).update(fset) if fset else None)
            atag = next(iter(g.host_archs)) if len(g.host_archs) == 1 else ""
            _tag = lambda oid, t=atag: oid if (not t or "@" in oid) else f"{t}@{oid}"  # noqa: E731
            for oid, fset in g.object_files.items():
                merged.object_files.setdefault(_tag(oid), set()).update(fset)
            for oid, deps in g.object_forward_deps.items():
                merged.object_forward_deps.setdefault(_tag(oid), set()).update(
                    _tag(d) for d in deps
                )
            for pkey, oids in g.portal_to_objects.items():
                merged.portal_to_objects.setdefault(pkey, set()).update(_tag(o) for o in oids)
        return merged

    def extract_host_subgraph(self, host_arch: str) -> NativeBuildGraph:
        """Extract single-host subgraph while restoring per-host `incomplete_host_reason`."""
        if (
            self.host_archs == {host_arch}
            and not any("@" in u for u in self.object_files)
            and host_arch not in self.per_host_meta
        ):
            return self
        pfx, allow_u = (
            f"{host_arch}@",
            (
                not self._has_tagged_units()
                and len(self.host_archs) <= 1
                and host_arch in self.host_archs
            ),
        )
        _ok = lambda u: u.startswith(pfx) or (allow_u and "@" not in u)  # noqa: E731
        of = {u.removeprefix(pfx): set(fs) for u, fs in self.object_files.items() if _ok(u)}
        fd = {
            u.removeprefix(pfx): k
            for u, ds in self.object_forward_deps.items()
            if _ok(u) and (k := {d.removeprefix(pfx) for d in ds if _ok(d)})
        }
        po = {
            pk: k
            for pk, os_ in self.portal_to_objects.items()
            if (k := {o.removeprefix(pfx) for o in os_ if _ok(o)})
        }
        sub = NativeBuildGraph(
            host_archs={host_arch}, object_files=of, object_forward_deps=fd, portal_to_objects=po
        )
        if isinstance(phm := self.per_host_meta.get(host_arch), dict):
            sub.known_files, sub.dlopen_initializer_files, sub.weak_hook_symbols = (
                set(phm.get("known_files", ())),
                set(phm.get("dlopen_initializer_files", ())),
                set(phm.get("weak_hook_symbols", ())),
            )
            sub.mv2_family_files, sub.toolchain_facts, sub.incomplete_host_reason = (
                {str(k): set(v) for k, v in (phm.get("mv2_family_files") or {}).items() if v},
                phm.get("toolchain_facts"),
                str(phm.get("incomplete_host_reason") or ""),
            )
        else:
            (
                sub.known_files,
                sub.dlopen_initializer_files,
                sub.weak_hook_symbols,
                sub.toolchain_facts,
            ) = (
                (self.known_files & {f for fs in of.values() for f in fs}),
                set(self.dlopen_initializer_files),
                set(self.weak_hook_symbols),
                self.toolchain_facts,
            )
            sub.mv2_family_files = {
                k: fs for k, v in self.mv2_family_files.items() if (fs := set(v) & sub.known_files)
            }
            if host_arch in self.host_archs or not self.host_archs:
                sub.incomplete_host_reason = self.incomplete_host_reason
        return sub

    def reachable_objects(self, seed_objects: Iterable[str]) -> set[str]:
        """Return forward runtime dependency closure `Reach(seed_objects)`."""
        return _bfs_closure(seed_objects, lambda o: self.object_forward_deps.get(o, ()))

    def _get_toolchain_facts(self) -> ToolchainFacts:
        if (cached := getattr(self, "_tc_facts_cache", None)) is None:
            cached = self._tc_facts_cache = (
                ToolchainFacts.from_dict(self.toolchain_facts)
                if isinstance(self.toolchain_facts, dict)
                else _DEFAULT_FACTS
            )  # type: ignore[attr-defined]
        return cached

    def _has_tagged_units(self) -> bool:
        if (cached := getattr(self, "_has_arch_tags_cache", None)) is None:
            pfxs = ("x86_64@", "aarch64@")
            cached = self._has_arch_tags_cache = any(
                k.startswith(pfxs) for k in self.object_files
            ) or any(u.startswith(pfxs) for us in self.portal_to_objects.values() for u in us)  # type: ignore[attr-defined]
        return cached

    @staticmethod
    def _is_cubin_unit(uid: str) -> bool:
        return uid.startswith("cubin:") or "@cubin:" in uid

    def _filter_units_for_host(
        self, units: Iterable[str], host_arch: Optional[str], *, allow_cubin: bool = False
    ) -> set[str]:
        if not host_arch:
            return {u for u in units if allow_cubin or not self._is_cubin_unit(u)}
        pfx, allow_u = f"{host_arch}@", (not self._has_tagged_units() and len(self.host_archs) <= 1)
        return {
            u
            for u in units
            if (allow_cubin or not self._is_cubin_unit(u)) and (allow_u or u.startswith(pfx))
        }

    @staticmethod
    def _is_scoped_symbol_unit(
        unit_id: str, expected: str, is_method: bool, tc: Optional[ToolchainFacts] = None
    ) -> bool:
        _b, sep, sym_p = unit_id.partition("#")
        if not sep or sym_p == expected:
            return True
        proj_s = restore_symbol(sym_p, tc)
        if expected in (proj_s.clone_stripped, proj_s.repaired_mangled):
            return True
        qn = proj_s.qualified_name
        if is_method:
            if qn == expected or ("::" in expected and qn.endswith(f"::{expected}")):
                return True
            if "::" in expected:
                cls_p, leaf_p = expected.rsplit("::", 1)
                return bool(
                    cls_p.rsplit("::", 1)[-1] == leaf_p
                    and (qn == cls_p or qn.endswith(f"::{cls_p}"))
                    and re.search(r"C[123](?:E|B|I)", proj_s.clone_stripped)
                )
            return False
        return (
            qn == expected
            if "::" in expected
            else (qn == expected or proj_s.leaf_name == expected or "::" not in qn)
        )

    def files_for_portal(self, portal_key: str, *, host_arch: Optional[str] = None) -> set[str]:
        """Resolve a runtime portal/kernel hit to its closed set of native repo files."""
        if (p_cache := getattr(self, "_portal_files_cache", None)) is None:
            p_cache = self._portal_files_cache = {}  # type: ignore[attr-defined]
        ckey = (portal_key, host_arch)
        if (hit := p_cache.get(ckey)) is not None:
            return set(hit)
        if host_arch is not None and not (
            host_arch in ("x86_64", "aarch64") and self.host_archs and host_arch in self.host_archs
        ):
            p_cache[ckey] = frozenset()
            return set()
        tc = self._get_toolchain_facts()
        if (so_cache := getattr(self, "_so_members_cache", None)) is None:
            so_cache = self._so_members_cache = {}  # type: ignore[attr-defined]

        def hset(pk: str, cb: bool = False) -> set[str]:
            return self._filter_units_for_host(
                self.portal_to_objects.get(pk, ()), host_arch, allow_cubin=cb
            )

        def in_mem(units: Iterable[str], mem: set[str]) -> set[str]:
            return {u for u in units if u.split("#", 1)[0] in mem}

        def sc_filt(units: Iterable[str], cand: str, is_m: bool) -> set[str]:
            return {u for u in units if self._is_scoped_symbol_unit(u, cand, is_m, tc)}

        def so_mem(sb: str) -> set[str]:
            if (sm := so_cache.get((sb, host_arch))) is None:
                sm = so_cache[(sb, host_arch)] = hset(f"so:{sb}")
            return sm

        supp_direct_files: set[str] = set()

        def _add_reg_obj_files(ro_u: str) -> None:
            ro_b = ro_u.split("#", 1)[0]
            supp_direct_files.update(
                self.object_files.get(ro_u, set()) | self.object_files.get(ro_b, set())
            )
            for d_gn in self.object_forward_deps.get(ro_b, ()):
                if d_gn.startswith("gen:") or "@gen:" in d_gn:
                    supp_direct_files.update(self.object_files.get(d_gn, set()))

        def _portal_seeds(so_part: str, qual: str) -> set[str]:
            sb = posixpath.basename(so_part)
            if hset(f"so_unmapped:{sb}"):
                return {"__unmapped_so__"}
            sm = so_mem(sb)
            if qual == "<dlopen>":
                return hset(f"so_dlopen:{sb}") or sm
            pts = [p for p in qual.split(".") if p]
            is_m = len(pts) >= 2
            leaf, ocls = (pts[-1] if pts else qual), (pts[-2] if is_m else "")
            t2, cq, ct2 = (
                (".".join(pts[-2:]) if is_m else qual),
                "::".join(pts),
                ("::".join(pts[-2:]) if is_m else qual),
            )
            allow_short_t2 = len(pts) <= 2 or sb == "torch_classes" or not sm
            ctor_cands = (
                (f"{'::'.join(pts[:-1])}::{ocls}", *([f"{ocls}::{ocls}"] if allow_short_t2 else ()))
                if (leaf == "__init__" and ocls)
                else ()
            )
            qcands = tuple(
                c
                for c in dict.fromkeys(
                    (qual, cq, *((t2, ct2) if allow_short_t2 else ()), *ctor_cands)
                )
                if c
            )
            if explicit := {u for c in qcands for u in hset(f"so_sym:{sb}:{c}")}:
                return explicit
            if sm:
                pri_sc = [c for c in dict.fromkeys((qual, cq)) if c]
                if leaf == "__init__" and ocls and len(pts) >= 3:
                    pri_sc.append(f"{'::'.join(pts[:-1])}::{ocls}")
                sec_sc = [
                    c
                    for c in dict.fromkeys(
                        (
                            *((t2, ct2) if (len(pts) <= 2 or sb == "torch_classes") else ()),
                            *(
                                [f"{ocls}::{ocls}"]
                                if (
                                    leaf == "__init__"
                                    and ocls
                                    and (len(pts) <= 2 or sb == "torch_classes")
                                )
                                else ()
                            ),
                        )
                    )
                    if c and c not in pri_sc
                ]
                edl_m = hset(f"so_dlopen:{sb}") - sm
                has_cls_meta = bool(ocls and (hset(f"zti_cls:{ocls}") or hset(f"op_name:{ocls}")))

                def _sym_or_tail(c_nm: str) -> set[str]:
                    base_s = hset(f"sym:{c_nm}")
                    if (
                        (len(pts) == 2 or sb == "torch_classes" or c_nm == ct2)
                        and "::" in c_nm
                        and has_cls_meta
                    ):
                        base_s = base_s | hset(f"sym_tail:{c_nm}")
                    return base_s

                exact_pri = {
                    u for c in pri_sc for u in sc_filt(in_mem(hset(f"sym:{c}"), sm), c, is_m)
                }
                shits = {u for c in pri_sc for u in sc_filt(in_mem(_sym_or_tail(c), sm), c, is_m)}
                has_non_cls_hit = True
                if not is_m and shits:
                    non_cls_shits = {
                        u_s
                        for u_s in shits
                        if "#" not in u_s
                        or "::" not in restore_symbol(u_s.partition("#")[2], tc).qualified_name
                    }
                    has_non_cls_hit = bool(non_cls_shits)
                    shits = non_cls_shits | in_mem(hset(f"op_name:{leaf}"), sm)
                if not shits:
                    shits = {
                        u for c in sec_sc for u in sc_filt(in_mem(_sym_or_tail(c), sm), c, is_m)
                    }
                if shits and len(pts) == 2 and ocls:
                    cls_m_u = in_mem(hset(f"op_name:{ocls}") | hset(f"zti_cls:{ocls}"), sm)
                    ex_objs = {u.split("#", 1)[0] for u in exact_pri}
                    if not exact_pri:
                        shits |= cls_m_u
                    else:
                        ex_syms = {u.partition("#")[2] for u in exact_pri if "#" in u}
                        for cu_m in cls_m_u:
                            cbo = cu_m.split("#", 1)[0]
                            if cbo not in ex_objs:
                                fwd_c = self.object_forward_deps.get(cbo, set())
                                if not any(
                                    es in fwd_c or f"{eo}#{es}" in fwd_c or eo in fwd_c
                                    for eo in ex_objs
                                    for es in (ex_syms or ("",))
                                ):
                                    shits.add(cu_m)
                ext_m = (
                    {
                        u
                        for c in (*pri_sc, *sec_sc)
                        for u in sc_filt(in_mem(_sym_or_tail(c), edl_m), c, is_m)
                    }
                    if (is_m and edl_m)
                    else set()
                )
                if not shits and ext_m:
                    shits = set(ext_m) | sm
                if shits and (is_m or has_non_cls_hit):
                    if not is_m and (edl := hset(f"so_dlopen:{sb}") - sm):
                        shits |= sc_filt(in_mem(hset(f"sym:{qual}"), edl), qual, False)
                    elif is_m and ext_m:
                        shits |= ext_m
                        for bu in in_mem(
                            (hset(f"op_name:{leaf}") if leaf != "__call__" else set())
                            | (
                                hset(f"op_name:{ocls}") | hset(f"zti_cls:{ocls}") if ocls else set()
                            ),
                            sm,
                        ):
                            _add_reg_obj_files(bu)
                    return shits
                dl_scope = sm | hset(f"so_dlopen:{sb}")
                same_host_p = {
                    u
                    for c in qcands
                    for u in (
                        sc_filt(hset(f"sym:{c}"), c, is_m)
                        | (
                            sc_filt(hset(f"sym_tail:{c}"), c, True)
                            if (is_m and "::" in c)
                            else set()
                        )
                    )
                }
                op_hits = in_mem(
                    {u for c in qcands for u in (hset(f"sym:{c}") | hset(f"op_name:{c}"))}, dl_scope
                ) or (
                    in_mem(hset(f"sym:{ocls}") | hset(f"op_name:{ocls}"), dl_scope)
                    if ocls
                    else set()
                )
                if op_hits:
                    return dl_scope | op_hits | same_host_p | shits
                return (dl_scope | same_host_p | shits) | (
                    sc_filt(in_mem(hset(f"sym:{leaf}"), dl_scope), leaf, False)
                    if not is_m
                    else set()
                )
            out_u, ctor_ok = set(), False
            mapped_cpps = hset(f"tb_py2cpp:{ocls}") if (sb == "torch_classes" and ocls) else set()
            if not mapped_cpps and sb == "torch_classes" and ocls and not hset(f"sym:{ocls}"):
                ns_p0 = qual.split(".", 1)[0] if "." in qual else ""
                ns_objs0 = (
                    {u_n.split("#", 1)[0] for u_n in hset(f"op_name:{ns_p0}")} if ns_p0 else set()
                )
                mapped_cpps = {
                    m_c
                    for m_c in hset("tb_cpp_cls")
                    if not ns_objs0 or m_c.split("#", 1)[0] in ns_objs0
                }
            if mapped_cpps:
                tb_exact: set[str] = set()
                for reg_o, _, cpp_qn in (m.partition("#") for m in mapped_cpps):
                    if not cpp_qn:
                        continue
                    cpp_l = cpp_qn.rsplit("::", 1)[-1]
                    tb_exact |= (
                        (hset(f"sym:{cpp_qn}::{cpp_l}") | hset(f"sym_tail:{cpp_l}::{cpp_l}"))
                        if leaf == "__init__"
                        else (
                            hset(f"sym:{cpp_qn}::{leaf}")
                            | sc_filt(hset(f"sym_tail:{cpp_l}::{leaf}"), f"{cpp_l}::{leaf}", True)
                        )
                    )
                    _add_reg_obj_files(reg_o)
                if tb_exact:
                    return tb_exact
            has_cls_m2 = bool(ocls and (hset(f"zti_cls:{ocls}") or hset(f"op_name:{ocls}")))
            for c in qcands if is_m else ():
                sh = hset(f"sym:{c}") | (
                    sc_filt(hset(f"sym_tail:{c}"), c, True)
                    if ("::" in c and (has_cls_m2 or sb != "torch_classes"))
                    else set()
                )
                if sh:
                    ctor_ok = True
                    out_u |= sh
                out_u |= hset(f"op_name:{c}")
            if ocls:
                sym_cls = hset(f"sym:{ocls}")
                op_cls = hset(f"op_name:{ocls}")
                if sb == "torch_classes" and "." in qual:
                    ns_p = qual.split(".", 1)[0]
                    if ns_u := hset(f"op_name:{ns_p}"):
                        ns_objs = {u_n.split("#", 1)[0] for u_n in ns_u}
                        op_cls = {u_c for u_c in op_cls if u_c.split("#", 1)[0] in ns_objs}
                cls_u = sym_cls | op_cls | hset(f"zti_cls:{ocls}")
                if sb == "torch_classes":
                    if (
                        leaf == "__init__"
                        and not ctor_ok
                        and (tb_ci := hset(f"tb_cls_init:{ocls}"))
                    ):
                        out_u |= tb_ci
                    if not ctor_ok:
                        out_u |= cls_u & (hset(f"sym:{leaf}") | hset(f"op_name:{leaf}")) or cls_u
                elif leaf == "__init__":
                    out_u |= (cls_u | hset("op_name:__init__")) if not ctor_ok else cls_u
                else:
                    out_u |= cls_u | hset(f"op_name:{qual}") | hset(f"op_name:{ocls}.{leaf}")
                    if leaf != "__call__" and not ctor_ok:
                        out_u |= hset(f"sym:{leaf}") | hset(f"op_name:{leaf}")
            else:
                out_u |= sc_filt(hset(f"sym:{leaf}"), cq if is_m else leaf, is_m) | hset(
                    f"op_name:{leaf}"
                )
            return out_u

        def _c_stubs(kn: str) -> set[str]:
            if kn.startswith(("_Z", "__Z")):
                return set()
            return {
                u
                for u in hset(f"sym:{kn}")
                if "#" not in u
                or "::" not in restore_symbol(u.partition("#")[2], tc).qualified_name
            }

        seeds: set[str] = set()
        if portal_key.startswith("cuda_kernel:"):
            raw_kn = portal_key[12:]
            proj_kn = restore_symbol(raw_kn, tc)
            exact_c = hset(f"cuda_kernel:{raw_kn}", True)
            if exact_c:
                nks = tuple(
                    dict.fromkeys(
                        k for k in (raw_kn, proj_kn.clone_stripped, proj_kn.repaired_mangled) if k
                    )
                )
                seeds = (
                    exact_c
                    | hset(f"op_name:{raw_kn}")
                    | _c_stubs(raw_kn)
                    | {
                        u
                        for nk in nks
                        for u in (
                            sc_filt(hset(f"cuda_kernel_alias:{nk}", True), nk, False)
                            | hset(f"sym_exact:{nk}")
                        )
                    }
                )
            else:
                raw_ks = tuple(
                    dict.fromkeys(
                        k
                        for k in (proj_kn.raw, proj_kn.clone_stripped, proj_kn.repaired_mangled)
                        if k
                    )
                )
                fb_ks = [
                    k
                    for k in proj_kn.lookup_keys()
                    if "::" not in proj_kn.qualified_name
                    or "::" in k
                    or k.startswith(("_Z", "__Z"))
                ]
                for k in dict.fromkeys(
                    (
                        *raw_ks,
                        *(() if raw_kn.startswith(("_Z", "__Z")) else (proj_kn.qualified_name,)),
                        *fb_ks,
                    )
                ):
                    if k:
                        seeds |= (
                            hset(f"cuda_kernel:{k}", True)
                            | sc_filt(hset(f"cuda_kernel_alias:{k}", True), k, False)
                            | hset(f"sym_exact:{k}")
                            | sc_filt(hset(f"sym:{k}"), k, False)
                            | hset(f"op_name:{k}")
                        )
        elif portal_key.startswith("so_sym:"):
            seeds = hset(portal_key)
            if not seeds:
                sb, _, sq = portal_key[7:].partition(":")
                if sb and sq and (sm := so_mem(sb)):
                    seeds = in_mem(hset(f"sym:{sq}") | hset(f"op_name:{sq}"), sm)
        elif portal_key.startswith("torch_op:"):
            opf = portal_key[9:]
            opf_base = opf.split(".", 1)[0] if "::" in opf else opf
            seeds = set(hset(portal_key)) | set(hset(f"torch_op_qual:{opf_base}"))
            if "::" in opf_base:
                ns_p, op_l = opf_base.split("::", 1)
                seeds |= (
                    hset(f"op_name:{opf}")
                    | hset(f"op_name:{opf_base}")
                    | (
                        (hset(f"op_name:{ns_p}") & hset(f"torch_op_leaf:{op_l}"))
                        & hset("torch_reg_obj")
                    )
                    | (
                        (hset(f"op_name:{ns_p}") & hset(f"op_name:{op_l}"))
                        & (hset("torch_reg_obj") - hset("torch_has_op_schema"))
                    )
                )
            elif not seeds:
                seeds = hset(f"op_name:{opf}") | hset(f"op_name:{opf_base}")
        elif portal_key.startswith("portal:"):
            so_p, _, qual_p = portal_key[7:].partition(":")
            sb_d = posixpath.basename(so_p)
            if hset(f"so_unmapped:{sb_d}"):
                p_cache[ckey] = frozenset()
                return set()
            dl_allow = hset(f"so_dlopen:{sb_d}") | so_mem(sb_d)
            seeds = (
                (hset(portal_key) | dl_allow)
                if qual_p == "<dlopen>"
                else (hset(portal_key) or _portal_seeds(so_p, qual_p))
            )
            if seeds and dl_allow and so_mem(sb_d):
                so_by_obj: dict[str, list[str]] = defaultdict(list)
                for pk_s, pv_s in self.portal_to_objects.items():
                    if pk_s.startswith("so:"):
                        for o_s in self._filter_units_for_host(pv_s, host_arch):
                            so_by_obj[o_s.split("#", 1)[0]].append(pk_s[3:])
            if qual_p == "<dlopen>" and seeds and dl_allow and so_mem(sb_d):
                dl_tu_srcs = {
                    sf_d
                    for do_u in dl_allow
                    for sf_d in self.object_files.get(do_u, ())
                    if sf_d != "__unmapped_archive__"
                }
                vis_d, q_d, out_f, seen_dl = set(seeds), deque(seeds), set(), set()
                while q_d:
                    cu = q_d.popleft()
                    co = cu.split("#", 1)[0]
                    co_b = co.split("@", 1)[-1] if "@" in co else co
                    if co_b == "<dlsym>" and (cu in seen_dl or seen_dl.add(cu)):
                        continue
                    c_fs = (
                        set()
                        if cu.endswith("#<shared>")
                        else (self.object_files.get(cu, set()) | self.object_files.get(co, set()))
                    )
                    if co_b.startswith(("comdat_hdr:", "<")):
                        c_fs = c_fs & dl_tu_srcs
                    elif (
                        not cu.endswith("#<shared>")
                        and not co_b.startswith("gen:")
                        and not c_fs
                        and not any(
                            nx.split("@", 1)[-1].startswith("gen:")
                            for nx in (
                                *self.object_forward_deps.get(cu, ()),
                                *self.object_forward_deps.get(co, ()),
                            )
                        )
                    ):
                        return set()
                    elif co not in dl_allow and not co_b.startswith("gen:"):
                        continue
                    out_f |= c_fs
                    prev_d = len(dl_allow)
                    for nx in self.object_forward_deps.get(cu, ()):
                        no = nx.split("#", 1)[0]
                        no_bare = no.split("@", 1)[-1] if "@" in no else no
                        is_syn = no_bare.startswith(("<", "comdat_hdr:", "gen:"))
                        if co_b in ("<dlsym>", "<sym>") and not is_syn and no not in dl_allow:
                            for tso_d in so_by_obj.get(no, ()):
                                dl_allow |= so_mem(tso_d) | hset(f"so_dlopen:{tso_d}")
                            dl_allow.add(no)
                        if nx not in vis_d and (is_syn or no in dl_allow):
                            vis_d.add(nx)
                            q_d.append(nx)
                    if len(dl_allow) > prev_d:
                        dl_tu_srcs = {
                            sf_x
                            for do_x in dl_allow
                            for sf_x in self.object_files.get(do_x, ())
                            if sf_x != "__unmapped_archive__"
                        }
                        q_d.extend(
                            v
                            for v in vis_d
                            if v.split("#", 1)[0].split("@", 1)[-1] not in ("<dlsym>", "<sym>")
                        )
                res_d = frozenset() if "__unmapped_archive__" in out_f else frozenset(out_f)
                p_cache[ckey] = res_d
                return set(res_d)
            if qual_p != "<dlopen>" and seeds and dl_allow and so_mem(sb_d):
                eff_allow = set(dl_allow)
                for sd_o in (sd_u.split("#", 1)[0] for sd_u in seeds):
                    if sd_o not in eff_allow:
                        for ext_sb in so_by_obj.get(sd_o, ()):
                            eff_allow |= hset(f"so_dlopen:{ext_sb}") | so_mem(ext_sb)
                vis_m, q_m, out_m, seen_dl = set(seeds), deque(seeds), set(), set()
                while q_m:
                    cu = q_m.popleft()
                    co = cu.split("#", 1)[0]
                    co_bare = co.split("@", 1)[-1] if "@" in co else co
                    if co_bare == "<dlsym>" and (cu in seen_dl or seen_dl.add(cu)):
                        continue
                    if not cu.endswith("#<shared>"):
                        u_fs = self.object_files.get(cu, set()) | self.object_files.get(co, set())
                        if (
                            not u_fs
                            and not co_bare.startswith(("<", "comdat_hdr:", "gen:"))
                            and not any(
                                nx.split("@", 1)[-1].startswith("gen:")
                                for nx in (
                                    *self.object_forward_deps.get(cu, ()),
                                    *self.object_forward_deps.get(co, ()),
                                )
                            )
                        ):
                            out_m.add("__unmapped_archive__")
                        else:
                            out_m |= u_fs
                    prev_n = len(eff_allow)
                    for nx in self.object_forward_deps.get(cu, ()):
                        no = nx.split("#", 1)[0]
                        is_syn = (no.split("@", 1)[-1] if "@" in no else no).startswith(
                            ("<", "comdat_hdr:", "gen:")
                        )
                        if co_bare in ("<dlsym>", "<sym>") and not is_syn:
                            for ext_sb in so_by_obj.get(no, ()):
                                eff_allow |= hset(f"so_dlopen:{ext_sb}") | so_mem(ext_sb)
                        elif not is_syn and no in so_by_obj and no not in eff_allow:
                            continue
                        if nx not in vis_m:
                            vis_m.add(nx)
                            q_m.append(nx)
                    if len(eff_allow) > prev_n:
                        q_m.extend(
                            v
                            for v in vis_m
                            if v.split("#", 1)[0].split("@", 1)[-1] not in ("<dlsym>", "<sym>")
                        )
                res_m = (
                    frozenset()
                    if "__unmapped_archive__" in out_m
                    else frozenset(out_m | supp_direct_files)
                )
                p_cache[ckey] = res_m
                return set(res_m)
        elif portal_key.startswith("cubin:"):
            raw_cb = portal_key[6:]
            proj_cb = restore_symbol(raw_cb, tc)
            nks_cb = (
                tuple(
                    dict.fromkeys(
                        k for k in (raw_cb, proj_cb.clone_stripped, proj_cb.repaired_mangled) if k
                    )
                )
                if "/" not in raw_cb
                else (raw_cb,)
            )
            seeds = (
                hset(portal_key, True)
                | hset(f"op_name:{raw_cb}")
                | (_c_stubs(raw_cb) if "/" not in raw_cb else set())
            )
            seeds |= {
                u
                for nk in nks_cb
                for u in (
                    sc_filt(hset(f"cuda_kernel_alias:{nk}", True), nk, False)
                    | (hset(f"sym_exact:{nk}") if "/" not in nk else set())
                )
            }
            seeds |= {
                u
                for k in proj_cb.scoped_keys()
                for u in (hset(f"cubin:{k}", True) | hset(f"cuda_kernel:{k}", True))
            }
        else:
            raw_s = hset(portal_key, False)
            seeds = (
                sc_filt(raw_s, portal_key[4:], False) if portal_key.startswith("sym:") else raw_s
            )

        if not seeds:
            p_cache[ckey] = frozenset()
            return set()
        sig = (len(self.object_forward_deps), len(self.object_files), len(self.portal_to_objects))
        scc = getattr(self, "_scc_closure_state", None)
        if scc is None or scc[0] != sig:
            scc = self._scc_closure_state = self._build_scc_bitmask_closure(sig)  # type: ignore[attr-defined]
        _, f_tup, _u_mask, n_scc, scc_rm, m_cache = scc
        cmask = 0
        for s in seeds:
            cid = n_scc.get(s)
            cmask |= scc_rm[cid] if cid is not None else _u_mask(s)
        if cmask == 0:
            p_cache[ckey] = frozenset()
            return set()
        if (dec := m_cache.get(cmask)) is None:
            acc_f, m = [], cmask
            while m:
                lsb = m & -m
                acc_f.append(f_tup[lsb.bit_length() - 1])
                m ^= lsb
            dec = m_cache[cmask] = (
                frozenset() if "__unmapped_archive__" in acc_f else frozenset(acc_f)
            )
        fin_f = (dec | frozenset(supp_direct_files)) if (dec and supp_direct_files) else dec
        p_cache[ckey] = fin_f
        return set(fin_f)

    def is_verified_portal_match(self, portal_key: str, *, host_arch: Optional[str] = None) -> bool:
        """Return False when a portal/kernel hit only matched an unverified leaf/alias collision."""

        def hv(k: str, ac: bool = False) -> set[str]:
            return self._filter_units_for_host(
                self.portal_to_objects.get(k, ()), host_arch, allow_cubin=ac
            )

        if hv(portal_key, True):
            return True
        if portal_key.startswith("portal:"):
            so_p, _, qual_p = portal_key[7:].partition(":")
            sb_v = posixpath.basename(so_p)
            pts_v = [p for p in qual_p.split(".") if p]
            ctor_v = (
                (f"{'::'.join(pts_v[:-1])}::{pts_v[-2]}", f"{pts_v[-2]}::{pts_v[-2]}")
                if (len(pts_v) >= 2 and pts_v[-1] == "__init__")
                else ()
            )
            so_sym_cands = dict.fromkeys(
                (
                    qual_p,
                    "::".join(pts_v),
                    *((".".join(pts_v[-2:]), "::".join(pts_v[-2:])) if len(pts_v) >= 2 else ()),
                    *ctor_v,
                )
            )
            if so_p == "torch_classes":
                if qual_p == "<dlopen>":
                    return True
                if "." not in qual_p:
                    return False
                ocls_t, leaf_t = qual_p.rsplit(".", 1)
                cls_t = ocls_t.rsplit(".", 1)[-1]
                if not hv("__elf_graph__") and (
                    hv(f"op_name:{qual_p}") or hv(f"op_name:{cls_t}.{leaf_t}")
                ):
                    return True
                tc_t = self._get_toolchain_facts()
                if mapped_t := hv(f"tb_py2cpp:{ocls_t}") | hv(f"tb_py2cpp:{cls_t}"):
                    for _, _, cpp_q_t in (m_t.partition("#") for m_t in mapped_t):
                        if cpp_q_t:
                            cpp_l_t = cpp_q_t.rsplit("::", 1)[-1]
                            mc_t = (
                                f"{cpp_q_t}::{cpp_l_t}"
                                if leaf_t == "__init__"
                                else f"{cpp_q_t}::{leaf_t}"
                            )
                            mt_t = (
                                f"{cpp_l_t}::{cpp_l_t}"
                                if leaf_t == "__init__"
                                else f"{cpp_l_t}::{leaf_t}"
                            )
                            if hv(f"sym:{mc_t}") or any(
                                self._is_scoped_symbol_unit(u_m, mt_t, True, tc_t)
                                for u_m in (hv(f"sym:{mt_t}") | hv(f"sym_tail:{mt_t}"))
                            ):
                                return True
                    return False
                mc_fb = f"{cls_t}::{cls_t}" if leaf_t == "__init__" else f"{cls_t}::{leaf_t}"
                return any(
                    self._is_scoped_symbol_unit(u_m, mc_fb, True, tc_t)
                    for u_m in (hv(f"sym:{mc_fb}") | hv(f"sym_tail:{mc_fb}"))
                )
            if qual_p == "<dlopen>":
                return bool(hv(f"so:{sb_v}")) or (
                    "so:__no_link_map__" not in self.portal_to_objects
                    and not any(k.startswith("so:") for k in self.portal_to_objects)
                )
            if hv(f"so:{sb_v}") or any(c_s and hv(f"so_sym:{sb_v}:{c_s}") for c_s in so_sym_cands):
                return True
            if hv("so:__no_link_map__"):
                return False
            if any(
                k != "so:__no_link_map__" and k.startswith("so:") for k in self.portal_to_objects
            ):
                return False
            if "::" not in qual_p and "." not in qual_p:
                tc_p, s_hits = self._get_toolchain_facts(), hv(f"sym:{qual_p}")
                if (
                    not hv(f"op_name:{qual_p}")
                    and s_hits
                    and all(
                        "#" in u_h
                        and "::" in restore_symbol(u_h.partition("#")[2], tc_p).qualified_name
                        for u_h in s_hits
                    )
                ):
                    return False
            elif "." in qual_p:
                tc_p = self._get_toolchain_facts()
                ocls_v, leaf_v = qual_p.rsplit(".", 1)
                cls_s = ocls_v.rsplit(".", 1)[-1]
                m_cands = (
                    (f"{cls_s}::{cls_s}",) if leaf_v == "__init__" else (f"{cls_s}::{leaf_v}",)
                )
                if not any(
                    self._is_scoped_symbol_unit(u_m, mc, True, tc_p)
                    for mc in m_cands
                    for u_m in (hv(f"sym:{mc}") | hv(f"sym_tail:{mc}"))
                ):
                    return False
            return True
        if portal_key.startswith("torch_op:"):
            opf = portal_key[9:]
            opf_base = opf.split(".", 1)[0] if "::" in opf else opf
            if hv(portal_key) or hv(f"torch_op_qual:{opf_base}"):
                return True
            if hv("__elf_graph__"):
                return False
            op_u = hv(f"op_name:{opf}") | hv(f"op_name:{opf_base}")
            if op_u and not hv("torch_has_op_schema"):
                return "torch_reg_obj" not in self.portal_to_objects or bool(
                    op_u & hv("torch_reg_obj")
                )
            return False
        if not portal_key.startswith("cuda_kernel:"):
            return True
        raw_kn = portal_key[12:]
        proj_kn = restore_symbol(raw_kn, self._get_toolchain_facts())
        stub_c_leaf = (
            proj_kn.leaf_name
            if (proj_kn.had_stub_wrapper and "::" not in proj_kn.qualified_name)
            else ""
        )
        return any(
            k and hv(f"cuda_kernel:{k}", True)
            for k in dict.fromkeys(
                (raw_kn, proj_kn.clone_stripped, proj_kn.repaired_mangled, stub_c_leaf)
            )
        ) or bool(raw_kn and any("#" in u for u in hv(f"cuda_kernel_alias:{raw_kn}", True)))

    def _build_scc_bitmask_closure(self, cache_sig: tuple[int, int, int]) -> tuple[Any, ...]:
        files_t = tuple(
            sorted({"__unmapped_archive__", *(f for fs in self.object_files.values() for f in fs)})
        )
        f_bit = {f: (1 << i) for i, f in enumerate(files_t)}
        um_bit = f_bit["__unmapped_archive__"]
        d_mask = {oid: sum(f_bit[f] for f in fs) for oid, fs in self.object_files.items()}

        def _u_mask(u: str) -> int:
            if u.endswith("#<shared>"):
                return 0
            ub = u.split("#", 1)[0]
            ub_b = ub.split("@", 1)[-1] if "@" in ub else ub
            m = d_mask.get(u) or d_mask.get(ub, 0)
            if (
                m
                or ub_b.startswith(("<", "comdat_hdr:", "gen:"))
                or any(
                    nx.split("@", 1)[-1].startswith("gen:")
                    for nx in (
                        *self.object_forward_deps.get(u, ()),
                        *self.object_forward_deps.get(ub, ()),
                    )
                )
            ):
                return m
            return um_bit

        fwd = self.object_forward_deps
        nodes = set(fwd) | {d for ds in fwd.values() for d in ds}
        idx_c, indices, lowlink = 0, {}, {}
        on_stk, t_stk, n_scc, scc_sm = set(), [], {}, []
        for root in nodes:
            if root in indices:
                continue
            c_stk = [(root, list(fwd.get(root, ())), 0)]
            indices[root] = lowlink[root] = idx_c
            idx_c += 1
            t_stk.append(root)
            on_stk.add(root)
            while c_stk:
                v, nbrs, ni = c_stk[-1]
                if ni < len(nbrs):
                    c_stk[-1] = (v, nbrs, ni + 1)
                    w = nbrs[ni]
                    if w not in indices:
                        indices[w] = lowlink[w] = idx_c
                        idx_c += 1
                        t_stk.append(w)
                        on_stk.add(w)
                        c_stk.append((w, list(fwd.get(w, ())), 0))
                    elif w in on_stk and indices[w] < lowlink[v]:
                        lowlink[v] = indices[w]
                else:
                    c_stk.pop()
                    if c_stk and lowlink[v] < lowlink[c_stk[-1][0]]:
                        lowlink[c_stk[-1][0]] = lowlink[v]
                    if lowlink[v] == indices[v]:
                        cid, cmask = len(scc_sm), 0
                        while True:
                            w = t_stk.pop()
                            on_stk.remove(w)
                            n_scc[w] = cid
                            cmask |= _u_mask(w)
                            if w == v:
                                break
                        scc_sm.append(cmask)
        scc_adj: list[set[int]] = [set() for _ in range(len(scc_sm))]
        for u, deps in fwd.items():
            cu = n_scc[u]
            scc_adj[cu].update(cd for d in deps if (cd := n_scc[d]) != cu)
        for cid, chs in enumerate(scc_adj):
            for ch in chs:
                scc_sm[cid] |= scc_sm[ch]
        return (cache_sig, files_t, _u_mask, n_scc, scc_sm, {})

    def _invalidate_caches(self) -> None:
        attrs = ("_portal_files_cache", "_so_members_cache", "_scc_closure_state")
        for a in (*attrs, "_has_arch_tags_cache", "_tc_facts_cache"):
            if hasattr(self, a):
                delattr(self, a)

    def prune_unreachable_units(self) -> None:
        """Drop sub-TU dependency edges unreachable from any portal seed (100% lossless)."""
        if not self.object_forward_deps or not self.portal_to_objects:
            return
        live = self.reachable_objects({u for us in self.portal_to_objects.values() for u in us})
        self.object_forward_deps = {
            u: ds for u, ds in self.object_forward_deps.items() if u in live and ds
        }
        syn = ("comdat_hdr:", "gen:")
        for k in [
            o
            for o in self.object_files
            if o not in live and (o.startswith(syn) or "@comdat_hdr:" in o or "@gen:" in o)
        ]:
            del self.object_files[k]
        self._invalidate_caches()

    def to_dict(self) -> dict[str, Any]:
        f_ex = {
            f for fs in (*self.object_files.values(), *self.mv2_family_files.values()) for f in fs
        }
        files = sorted(self.known_files | self.dlopen_initializer_files | f_ex)
        fi = {f: i for i, f in enumerate(files)}
        f_s = {u for u, ds in self.object_forward_deps.items() if ds}
        f_d = {d for ds in self.object_forward_deps.values() for d in ds}
        p_a = {o for os_ in self.portal_to_objects.values() for o in os_}
        units = sorted(set(self.object_files) | f_s | f_d | p_a)
        bobjs = sorted({u.split("#", 1)[0] for u in units})
        bi, ui = ({b: i for i, b in enumerate(bobjs)}, {u: i for i, u in enumerate(units)})
        u_enc = [[bi[b], s] if sep else bi[b] for u in units for b, sep, s in (u.partition("#"),)]
        psets, pmap, p2s = [], {}, {}
        for pk, oids in sorted(self.portal_to_objects.items()):
            if oids:
                tup = tuple(sorted(ui[o] for o in oids))
                if (si := pmap.get(tup)) is None:
                    si = pmap[tup] = len(psets)
                    psets.append(list(tup))
                p2s[pk] = si
        of_i = [[ui[k], sorted(fi[f] for f in v)] for k, v in sorted(self.object_files.items())]
        fd_i = [
            [ui[k], sorted(ui[d] for d in v)]
            for k, v in sorted(self.object_forward_deps.items())
            if v
        ]
        mv_i = {k: sorted(fi[f] for f in v) for k, v in sorted(self.mv2_family_files.items()) if v}
        kf_i = sorted(fi[f] for f in self.known_files)
        dl_i = sorted(fi[f] for f in self.dlopen_initializer_files)
        wh_s = sorted(self.weak_hook_symbols)
        keys = ("schema", "host_archs", "files", "base_objs", "units", "known_files_idx")
        vals = (BUILD_GRAPH_SCHEMA, sorted(self.host_archs), files, bobjs, u_enc, kf_i)
        out: dict[str, Any] = dict(zip(keys, vals))
        k2 = ("dlopen_initializer_files_idx", "object_files_idx", "object_forward_deps_idx")
        out.update(zip(k2, (dl_i, of_i, fd_i)))
        k3 = ("portal_sets", "portal_to_set", "mv2_family_files_idx")
        out.update(zip(k3, (psets, p2s, mv_i)))
        out["weak_hook_symbols"] = wh_s
        if self.toolchain_facts is not None:
            out["toolchain_facts"] = self.toolchain_facts
        if self.incomplete_host_reason:
            out["incomplete_host_reason"] = self.incomplete_host_reason
        if self.commit:
            out["commit"] = self.commit
        if self.per_host_meta:
            out["per_host_meta"] = {
                hk: (
                    {
                        **hv,
                        "mv2_family_files": {
                            mk: sorted(mv)
                            for mk, mv in sorted(hv["mv2_family_files"].items())
                            if mv
                        },
                    }
                    if isinstance(hv, dict) and isinstance(hv.get("mv2_family_files"), dict)
                    else hv
                )
                for hk, hv in self.per_host_meta.items()
            }
        return out

    @classmethod
    def _validate_multi_host_tagging(cls, g: NativeBuildGraph) -> NativeBuildGraph:
        if len(g.host_archs) > 1:
            syn = ("comdat_hdr:", "gen:")
            hu = [k for k in g.object_files if not k.startswith(syn)]
            if (hu and any("@" not in k for k in hu)) or (
                not hu and not g.per_host_meta and bool(g.known_files or g.portal_to_objects)
            ):
                raise ValueError(
                    f"Untagged per-build artifact cannot claim multiple hosts: {sorted(g.host_archs)}"
                )
        return g

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NativeBuildGraph:
        schema, raw_tf = data.get("schema"), data.get("toolchain_facts")
        tf_d = dict(raw_tf) if isinstance(raw_tf, dict) else None
        ha, wh = set(data.get("host_archs", ())), set(data.get("weak_hook_symbols", ()))
        inc_r = str(data.get("incomplete_host_reason") or "")
        if schema != BUILD_GRAPH_SCHEMA:
            raise ValueError(f"Unsupported build graph schema: {schema!r}")
        fl, bo = (data.get("files", []), data.get("base_objs", []))
        us = [
            bo[it] if isinstance(it, int) else f"{bo[it[0]]}#{it[1]}"
            for it in data.get("units", ())
        ]
        ps = [tuple(us[u] for u in ul) for ul in data.get("portal_sets", ())]
        of = {us[u]: {fl[f] for f in fs} for u, fs in data.get("object_files_idx", ())}
        fd = {us[u]: {us[d] for d in ds} for u, ds in data.get("object_forward_deps_idx", ())}
        p2o = {pk: set(ps[si]) for pk, si in data.get("portal_to_set", {}).items()}
        mv = {k: {fl[f] for f in fs} for k, fs in data.get("mv2_family_files_idx", {}).items()}
        kf = {fl[i] for i in data.get("known_files_idx", ())}
        dl = {fl[i] for i in data.get("dlopen_initializer_files_idx", ())}
        phm, c_sha = (
            (dict(data["per_host_meta"]) if isinstance(data.get("per_host_meta"), dict) else {}),
            str(data.get("commit") or "").strip(),
        )
        return cls._validate_multi_host_tagging(
            cls(kf, ha, of, fd, p2o, dl, mv, wh, tf_d, inc_r, phm, c_sha)
        )

    def save_json_gz(self, out_path: str | Path) -> None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.parent / f".tmp.{os.getpid()}.{secrets.token_hex(4)}.{out.name}"
        raw = json.dumps(self.to_dict(), separators=(",", ":")).encode("utf-8")
        try:
            tmp.write_bytes(gzip.compress(raw, compresslevel=6) if out.suffix == ".gz" else raw)
            os.replace(tmp, out)
        finally:
            tmp.unlink(missing_ok=True)

    @classmethod
    def load_json_gz(cls, path: str | Path) -> NativeBuildGraph:
        p = Path(path)
        with (gzip.open if p.suffix == ".gz" else open)(p, "rt", encoding="utf-8") as fh:  # type: ignore[call-overload]
            return cls.from_dict(json.load(fh))


def _parse_obj_batch(
    batch: list[tuple[str, str]], tc_dict: Optional[dict[str, Any]] = None
) -> list[tuple[str, Optional[ElfObjectFacts]]]:
    tc = ToolchainFacts.from_dict(tc_dict) if tc_dict else _DEFAULT_FACTS
    return [(rel_b, parse_elf_bytes(Path(fp).read_bytes(), rel_b, tc)) for rel_b, fp in batch]


def _parse_cubin_batch(
    batch: list[Any], tc_dict: Optional[dict[str, Any]] = None
) -> list[tuple[str, set[str], set[bytes]]]:
    tc = ToolchainFacts.from_dict(tc_dict) if tc_dict else _DEFAULT_FACTS
    return [
        (
            it[0],
            extract_cubin_tar_zst_kernels(
                Path(it[1]),
                tc,
                it[2] if len(it) > 2 else None,
                it[3] if len(it) > 3 else None,
                ms := set(),
            ),
            ms,
        )
        for it in batch
    ]


def _parse_archive_file_batch(
    batch: list[tuple[str, str, Optional[str]]], tc_dict: Optional[dict[str, Any]] = None
) -> list[tuple[str, ElfObjectFacts, Optional[str], str]]:
    tc = ToolchainFacts.from_dict(tc_dict) if tc_dict else _DEFAULT_FACTS
    out: list[tuple[str, ElfObjectFacts, Optional[str], str]] = []
    for apfx, fp_s, rel_a in batch:
        raw_a = Path(fp_s).read_bytes()
        if not raw_a.startswith(_GIT_LFS_POINTER_PREFIX):
            for mi, (mn, mb) in enumerate(iter_ar_members(raw_a)):
                if f := parse_elf_bytes(mb, oid := f"{apfx}({mi}:{mn})", tc):
                    out.append((oid, f, rel_a, fp_s))
    return out


def _run_unified_parallel_extraction(
    obj_tasks: list[tuple[str, str]],
    cubin_tasks: list[tuple[str, str]],
    ar_file_tasks: list[tuple[str, str, Optional[str]]],
    tc_dict: Optional[dict[str, Any]] = None,
    ninja_args: Optional[tuple[Path, Path, list[Path]]] = None,
) -> tuple[Any, ...]:
    total = len(obj_tasks) + len(cubin_tasks) + len(ar_file_tasks)
    o_b = [obj_tasks[i : i + 8] for i in range(0, len(obj_tasks), 8)]
    c_b = [cubin_tasks[i : i + 64] for i in range(0, len(cubin_tasks), 64)]
    a_b = [[t] for t in ar_file_tasks]
    n_b = len(o_b) + len(c_b) + len(a_b) + (1 if ninja_args else 0)
    workers = min(os.cpu_count() or 4, 64, n_b)
    if total < 32 or n_b <= 1 or workers <= 1 or os.name != "posix":
        ro = [it for b in o_b for it in _parse_obj_batch(b, tc_dict)]
        rc = [it for b in c_b for it in _parse_cubin_batch(b, tc_dict)]
        ra = [it for b in a_b for it in _parse_archive_file_batch(b, tc_dict)]
        return (ro, rc, ra, (_run_ninja_deps_detailed(*ninja_args) if ninja_args else None))
    try:
        mp_ctx = multiprocessing.get_context("fork" if threading.active_count() == 1 else "spawn")
    except ValueError:
        mp_ctx = multiprocessing.get_context()
    try:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as pool:
            fn = pool.submit(_run_ninja_deps_detailed, *ninja_args) if ninja_args else None
            fo = [pool.submit(_parse_obj_batch, b, tc_dict) for b in o_b]
            fc = [pool.submit(_parse_cubin_batch, b, tc_dict) for b in c_b]
            fa = [pool.submit(_parse_archive_file_batch, b, tc_dict) for b in a_b]
            ro, rc = ([it for f in fo for it in f.result()], [it for f in fc for it in f.result()])
            return (ro, rc, [it for f in fa for it in f.result()], (fn.result() if fn else None))
    except OSError:
        return (
            [it for b in o_b for it in _parse_obj_batch(b, tc_dict)],
            [it for b in c_b for it in _parse_cubin_batch(b, tc_dict)],
            [it for b in a_b for it in _parse_archive_file_batch(b, tc_dict)],
            (_run_ninja_deps_detailed(*ninja_args) if ninja_args else None),
        )


def _is_excluded_test_target(tinfo: CMakeTargetInfo) -> bool:
    if tinfo.sources and all(_is_test_repo_path(s) for s in tinfo.sources):
        return True
    return bool(tinfo.build_scripts and all(_is_test_repo_path(b) for b in tinfo.build_scripts))


def _select_archive_closure(
    seed_undefs: Iterable[str], candidates: list[tuple[ElfObjectFacts, bool]], tc: ToolchainFacts
) -> set[int]:
    def _ar_sym_keys(sym_s: str) -> tuple[str, ...]:
        pr = restore_symbol(sym_s, tc)
        return tuple(
            k for k in dict.fromkeys((pr.raw, pr.clone_stripped, pr.repaired_mangled)) if k
        )

    needed = {k for us in seed_undefs for k in _ar_sym_keys(us)}
    selected: set[int] = set()
    def_keys: list[set[str]] = []
    for i, (af, fw) in enumerate(candidates):
        dk = {
            k
            for d in (af.defined_symbols | af.cuda_kernels)
            if not d.startswith(tc.cxx_abi_prefixes)
            for k in _ar_sym_keys(d)
        }
        def_keys.append(dk)
        if fw:
            selected.add(i)
            needed.update(k for u in af.undefined_symbols for k in _ar_sym_keys(u))
    changed = True
    while changed:
        changed = False
        for i, (af, _) in enumerate(candidates):
            if i not in selected and (def_keys[i] & needed):
                selected.add(i)
                changed = True
                needed.update(k for u in af.undefined_symbols for k in _ar_sym_keys(u))
    return selected


def build_native_graph(
    build_dir: str | Path,
    repo_root: str | Path,
    *,
    ninja_deps_text: Optional[str] = None,
    host_arch: Optional[str] = None,
    toolchain_facts: Optional[ToolchainFacts] = None,
    commit: Optional[str] = None,
) -> NativeBuildGraph:
    """Extract a complete `NativeBuildGraph` from `<build_dir>` and `<repo_root>`."""
    if host_arch is not None and host_arch not in ("x86_64", "aarch64"):
        raise ValueError(f"Unsupported host_arch={host_arch!r}; expected 'x86_64' or 'aarch64'")

    bdir, rroot = Path(build_dir).resolve(), Path(repo_root).resolve()
    bdir_rel = _norm_rel(bdir, rroot)
    active_facts = toolchain_facts or merge_toolchain_facts(
        _DEFAULT_FACTS, probe_toolchain_facts(rroot, bdir)
    )
    assert active_facts is not None
    tc_dict = active_facts.to_dict()

    targets = parse_codemodel_v2(bdir, rroot)
    excl_cfgs = {c for t in targets.values() for c in t.excluded_config_names}
    sel_cfgs = {c for t in targets.values() for c in (t.all_config_names - t.excluded_config_names)}
    sel_cfg = next(iter(sel_cfgs)) if len(sel_cfgs) == 1 and excl_cfgs else None
    ninja_manifest = parse_ninja_build_manifest(
        bdir, rroot, excluded_configs=excl_cfgs or None, selected_config=sel_cfg
    )
    gen_to_srcs = dict(ninja_manifest.generated_native_inputs)
    all_cfgs = {c for t in targets.values() for c in t.all_config_names} | {
        "Debug",
        "Release",
        "RelWithDebInfo",
        "MinSizeRel",
    }

    graph = NativeBuildGraph(
        host_archs={host_arch} if host_arch else set(),
        toolchain_facts=tc_dict,
        commit=(commit or "").strip(),
    )
    target_by_name = {t.name: tid for tid, t in targets.items()}

    obj_to_target: dict[str, str] = {}
    cmake_built_archives: set[str] = set()
    l_outs = ninja_manifest.link_inputs_by_output
    all_so_outs = [
        o for o in l_outs if ".so" in posixpath.basename(o) and not _is_excluded_rel_obj(o)
    ]
    built_so_outs = [o for o in all_so_outs if (bdir / o).is_file()]
    so_link_closure = (
        _bfs_closure(all_so_outs, lambda c: l_outs.get(c, ())) if all_so_outs else set()
    )
    expected_product_objs = (
        (so_link_closure & ninja_manifest.expected_compile_objs)
        if all_so_outs
        else set(ninja_manifest.expected_compile_objs)
    )

    link_ttypes = ("SHARED_LIBRARY", "MODULE_LIBRARY", "STATIC_LIBRARY", "EXECUTABLE")
    prod_ts = [t for t in targets.values() if not _is_excluded_test_target(t)]
    has_explicit_link = ninja_manifest.has_build_ninja or any(
        t.has_explicit_link_metadata for t in prod_ts if t.target_type in link_ttypes
    )
    allowed_cubin_members: dict[Path, set[str]] = {
        k: set(v) for k, v in ninja_manifest.extracted_cubin_members.items()
    }
    proven_agg_dirs, direct_cubins = set(), set()
    if all_so_outs:
        so_b2b = _bfs_closure(so_link_closure, lambda c: ninja_manifest.build_dep_graph.get(c, ()))
        sel_prebuilt = {
            p.resolve() for ob in so_b2b for p in ninja_manifest.prebuilt_by_output.get(ob, ())
        }
        direct_cubins |= {
            p.resolve()
            for ob in so_link_closure
            for p in ninja_manifest.prebuilt_by_output.get(ob, ())
            if p.name.endswith((".cubin", ".cubin.tar.zst"))
        }
        for ob_c in (o for o in so_b2b if o.endswith(".cubin")):
            for p_cb in ninja_manifest.prebuilt_by_output.get(ob_c, ()):
                if p_cb.name.endswith(".cubin.tar.zst"):
                    allowed_cubin_members.setdefault(p_cb.resolve(), set()).add(
                        posixpath.basename(ob_c)
                    )
        whole_archives = {
            p for ob in so_link_closure for p in ninja_manifest.whole_archive_by_output.get(ob, ())
        }
    elif targets:
        sel_prebuilt, whole_archives = set(), set()
    else:
        sel_prebuilt, whole_archives = (
            {p.resolve() for p in ninja_manifest.referenced_prebuilt_paths},
            set(ninja_manifest.whole_archive_paths),
        )
    prod_script_dirs: set[str] = set()

    target_direct_objs: dict[str, set[str]] = defaultdict(set)

    def _frag_matches_couts(frags: Iterable[str], couts: set[str]) -> bool:
        ftoks = {
            tk.strip("\"'")
            for lf in frags
            for tk in lf.split()
            if tk.strip("\"'") and not tk.strip("\"'").startswith("-")
        }
        fbases = {posixpath.basename(t) for t in ftoks}
        return any(
            c in ftoks
            or (
                (not c.endswith((".o", ".obj")) or "/" not in c) and posixpath.basename(c) in fbases
            )
            for c in couts
        )

    def _so_explicit_obj_pins(sinfo: CMakeTargetInfo) -> set[str]:
        n_o = (
            {i for p in sinfo.artifacts for i in l_outs.get(p, ()) if i.endswith((".o", ".obj"))}
            if (ninja_manifest.has_build_ninja and sinfo.artifacts)
            else set()
        )
        return n_o or {
            tk.strip("\"'")
            for lf in sinfo.link_fragments
            for tk in lf.split()
            if tk.strip("\"'").endswith((".o", ".obj")) and not tk.strip("\"'").startswith("-")
        }

    def _is_link_edge(
        pinfo: CMakeTargetInfo, cinfo: CMakeTargetInfo, so_pins: Optional[set[str]] = None
    ) -> bool:
        if cinfo.target_type in ("MODULE_LIBRARY", "UTILITY", "EXECUTABLE") or (
            pinfo.target_type == "OBJECT_LIBRARY" and cinfo.target_type != "OBJECT_LIBRARY"
        ):
            return False
        c_tids = (
            _bfs_closure(
                (cinfo.target_id,),
                lambda t: [
                    d
                    for d in targets[t].dependencies
                    if d in targets and targets[d].target_type == "OBJECT_LIBRARY"
                ],
            )
            if cinfo.target_type == "OBJECT_LIBRARY"
            else {cinfo.target_id}
        )
        couts = set().union(
            *(
                targets[ct].artifacts | targets[ct].objects | target_direct_objs.get(ct, set())
                for ct in c_tids
                if ct in targets
            ),
            set(),
        )
        c_has_tu = any(
            _TU_SOURCE_RE.search(s) or s.endswith("_cubin_aggregator.cpp")
            for ct in c_tids
            if ct in targets
            for s in (targets[ct].sources | targets[ct].generated_sources)
        )
        if pinfo.target_type == "OBJECT_LIBRARY":
            return (_frag_matches_couts(so_pins, couts) if couts else c_has_tu) if so_pins else True
        if ninja_manifest.has_build_ninja and pinfo.artifacts:
            pins = {i for p in pinfo.artifacts for i in l_outs.get(p, ())}
            if pins:
                if (
                    pinfo.target_type == "STATIC_LIBRARY"
                    and cinfo.target_type == "OBJECT_LIBRARY"
                    and (
                        not so_pins or (_frag_matches_couts(so_pins, couts) if couts else c_has_tu)
                    )
                ):
                    return True
                return (
                    _frag_matches_couts(pins, couts)
                    if couts
                    else (
                        cinfo.target_type == "OBJECT_LIBRARY"
                        and c_has_tu
                        and not any(i.endswith((".o", ".obj")) for i in pins)
                    )
                )
        if pinfo.has_explicit_link_metadata:
            if cinfo.target_type == "OBJECT_LIBRARY":
                if pinfo.target_type == "STATIC_LIBRARY" and (
                    not so_pins or (_frag_matches_couts(so_pins, couts) if couts else c_has_tu)
                ):
                    return True
                f_o = {
                    tk.strip("\"'")
                    for lf in pinfo.link_fragments
                    for tk in lf.split()
                    if tk.strip("\"'").endswith((".o", ".obj"))
                    and not tk.strip("\"'").startswith("-")
                }
                return (
                    _frag_matches_couts(f_o, couts)
                    if (f_o and couts)
                    else (not f_o and (bool(couts) or c_has_tu))
                )
            return _frag_matches_couts(pinfo.link_fragments, couts)
        return cinfo.target_type in ("OBJECT_LIBRARY", "STATIC_LIBRARY", "SHARED_LIBRARY")

    def _walk_target_deps(root_tid: str) -> tuple[set[str], dict[str, set[str]], set[str]]:
        dir_o, st_o, sh_o = set(), defaultdict(set), set()
        r_p = _so_explicit_obj_pins(targets[root_tid]) or None
        q_t, vis_t = deque([(root_tid, None, r_p)]), {(root_tid, None)}
        while q_t:
            cur, st_anc, c_p = q_t.popleft()
            ci = targets.get(cur)
            for d in (
                d
                for d in (ci.dependencies if ci else ())
                if (di := targets.get(d))
                and _is_link_edge(
                    ci,
                    di,
                    c_p
                    if (cur == root_tid or ci.target_type == "OBJECT_LIBRARY")
                    else (r_p if di.target_type == "OBJECT_LIBRARY" else None),
                )
            ):
                di = targets[d]
                if di.target_type == "OBJECT_LIBRARY":
                    (dir_o if st_anc is None else st_o[st_anc]).add(d)
                    if (d, st_anc) not in vis_t:
                        vis_t.add((d, st_anc))
                        q_t.append((d, st_anc, c_p))
                elif di.target_type == "STATIC_LIBRARY":
                    st_o.setdefault(d, set())
                    if (d, d) not in vis_t:
                        vis_t.add((d, d))
                        q_t.append(
                            (
                                d,
                                d,
                                (_so_explicit_obj_pins(di) | di.objects | r_p)
                                if r_p is not None
                                else None,
                            )
                        )
                elif di.target_type == "SHARED_LIBRARY":
                    sh_o.add(d)
        return dir_o, st_o, sh_o

    so_root_tids = {
        tid_s
        for tid_s, ti_s in targets.items()
        if ti_s.target_type in ("SHARED_LIBRARY", "MODULE_LIBRARY")
        and not _is_excluded_test_target(ti_s)
    }
    has_proven_so_early = ninja_manifest.has_build_ninja or any(
        targets[ts].has_explicit_link_metadata for ts in so_root_tids
    )
    so_dep_tids = (
        set().union(
            *(
                ({ts_r, *do_r, *sto_r, *sh_r, *(o_t for s_t in sto_r.values() for o_t in s_t)})
                for ts_r in so_root_tids
                for do_r, sto_r, sh_r in (_walk_target_deps(ts_r),)
            )
        )
        if so_root_tids
        else {
            tid_p
            for tid_p, ti_p in targets.items()
            if not _is_excluded_test_target(ti_p)
            and ti_p.target_type not in ("EXECUTABLE", "UTILITY")
        }
    )
    shipped_tids = so_dep_tids if (so_root_tids and has_proven_so_early) else set(targets)
    all_so_have_objs = bool(all_so_outs) or (
        bool(so_root_tids) and all(bool(targets[ts].objects) for ts in so_root_tids)
    )
    for tid, tinfo in targets.items():
        is_test_t = _is_excluded_test_target(tinfo)
        was_built = not built_so_outs or any(
            (bdir / p).is_file() for p in (*tinfo.artifacts, *tinfo.objects)
        )
        for orel in tinfo.objects:
            obj_to_target[orel] = tid
            if not all_so_outs and not is_test_t and was_built and tid in shipped_tids:
                expected_product_objs.add(orel)
        cmake_built_archives.update(
            (bdir / a).resolve() for a in tinfo.artifacts if a.endswith(".a")
        )
        if not is_test_t and tid in so_dep_tids:
            ref_lps = {p.resolve() for p in tinfo.referenced_link_paths}
            src_cbs = {
                (rroot / s_cb).resolve()
                for s_cb in tinfo.sources
                if s_cb.endswith((".cubin", ".cubin.tar.zst")) and (rroot / s_cb).is_file()
            }
            sel_prebuilt |= ref_lps | src_cbs
            direct_cubins |= {
                p for p in ref_lps if p.name.endswith((".cubin", ".cubin.tar.zst"))
            } | (
                {p for p in src_cbs if p.name.endswith(".cubin")}
                if (
                    not ninja_manifest.has_build_ninja
                    and tinfo.target_type in ("SHARED_LIBRARY", "MODULE_LIBRARY")
                )
                else set()
            )
            if not all_so_outs:
                t_b2b = _bfs_closure(
                    tinfo.artifacts | tinfo.objects,
                    lambda c: ninja_manifest.build_dep_graph.get(c, ()),
                )
                sel_prebuilt |= {
                    p.resolve()
                    for ob in t_b2b
                    for p in ninja_manifest.prebuilt_by_output.get(ob, ())
                }
            cand_aggs = [
                bdir / gs for gs in tinfo.generated_sources if gs.endswith("_cubin_aggregator.cpp")
            ] + [
                (
                    bdir
                    / (
                        rcd[4:]
                        if rcd.startswith("cpp/") and (rroot / "cpp/CMakeLists.txt").is_file()
                        else rcd
                    )
                    / f"{tinfo.name}_cubin_aggregator.cpp"
                )
                for bs_g in tinfo.build_scripts
                if bs_g.endswith("CMakeLists.txt")
                for rcd in (posixpath.dirname(bs_g),)
            ]
            for agg_p in cand_aggs:
                a_arcs, a_mems, a_ok = _parse_cubin_aggregator_file(agg_p, rroot)
                if a_ok:
                    has_linked_agg = not has_proven_so_early or any(
                        agg_p.name in lf
                        for rt_s in so_root_tids
                        for lf in (
                            *targets[rt_s].link_fragments,
                            *(
                                li
                                for ao_s in targets[rt_s].artifacts
                                for li in ninja_manifest.link_inputs_by_output.get(ao_s, ())
                            ),
                        )
                    )
                    is_wa_st = (
                        tinfo.target_type != "STATIC_LIBRARY"
                        or any(
                            (bdir / a_st).resolve() in whole_archives
                            or any(
                                (bdir / a_st).resolve() in targets[rt_s].whole_archive_libs
                                for rt_s in so_root_tids
                            )
                            for a_st in tinfo.artifacts
                            if a_st.endswith(".a")
                        )
                    ) and has_linked_agg
                    sel_prebuilt |= a_arcs
                    (direct_cubins.__ior__(a_arcs) if is_wa_st else None)
                    proven_agg_dirs.update(
                        d_ag
                        for p in tinfo.build_scripts
                        if (d_ag := posixpath.dirname(p)) and d_ag.count("/") >= 2
                    )
                    for ap_m, ms_m in a_mems.items():
                        allowed_cubin_members.setdefault(ap_m, set()).update(ms_m)
            whole_archives |= tinfo.whole_archive_libs
            prod_script_dirs.update(
                posixpath.dirname(p) for p in (*tinfo.build_scripts, *tinfo.sources)
            )

    elf_facts_by_obj: dict[str, ElfObjectFacts] = {}
    so_to_member_objs: dict[str, set[str]] = defaultdict(set)
    so_to_dlopen_objs: dict[str, set[str]] = defaultdict(set)
    obj_tasks: list[tuple[str, str]] = []
    archive_candidates: list[tuple[str, Path, Optional[str]]] = []
    seen_ar: set[Path] = set()

    def _in_excl_cfg(rel_p: str) -> bool:
        if not excl_cfgs:
            return False
        pts = rel_p.split("/")
        return pts[0] in excl_cfgs or any(
            p.endswith(".dir") and pts[i + 1] in excl_cfgs for i, p in enumerate(pts[:-1])
        )

    bdir_s, rroot_s = str(bdir), str(rroot)
    if bdir.is_dir():
        for dp, dirs, fns in os.walk(bdir_s):
            dirs[:] = sorted(d for d in dirs if d != "_deps")
            for fn in sorted(fns):
                if not fn.endswith((".o", ".obj", ".a")):
                    continue
                fp_s = os.path.join(dp, fn)
                rel_b = posixpath.normpath(os.path.relpath(fp_s, bdir_s).replace(os.sep, "/"))
                bad_b = not rel_b or rel_b == "." or _in_excl_cfg(rel_b) or "/CompilerId" in rel_b
                if bad_b or rel_b.startswith("_deps/") or "/_deps/" in rel_b:
                    continue
                if fn.endswith((".o", ".obj")):
                    if (
                        not expected_product_objs
                        or not all_so_have_objs
                        or rel_b in expected_product_objs
                        or (not all_so_outs and rel_b in ninja_manifest.expected_compile_objs)
                        or rel_b in ninja_manifest.record_less_inputs
                    ):
                        obj_tasks.append((rel_b, fp_s))
                elif Path(fp_s).resolve() not in cmake_built_archives:
                    res_a = Path(fp_s).resolve()
                    if not has_explicit_link or res_a in sel_prebuilt:
                        seen_ar.add(res_a)
                        r_a = _norm_rel(res_a, rroot)
                        archive_candidates.append(
                            (
                                rel_b,
                                res_a,
                                None if (r_a and _is_build_artifact_rel(r_a, bdir_rel)) else r_a,
                            )
                        )

    disc_objs = {k for k, _ in obj_tasks}
    for exp_o in sorted(expected_product_objs):
        etid = obj_to_target.get(exp_o)
        if (
            not (_in_excl_cfg(exp_o) or (etid and _is_excluded_test_target(targets[etid])))
            and exp_o not in disc_objs
        ):
            if not (bdir / exp_o).is_file():
                raise ValueError(f"Missing expected compiled product object in {bdir}: {exp_o}")
            obj_tasks.append((exp_o, str(bdir / exp_o)))
            disc_objs.add(exp_o)

    cubin_tasks, deferred_cubins, seen_cb_rels, sha_to_cubin = [], [], set(), {}
    need_zst_proof = bool(
        targets or ninja_manifest.has_build_ninja or (bdir / "CMakeCache.txt").is_file()
    )

    def _add_cubin_cand(rel_c: str, fp_c: Path) -> None:
        if rel_c in seen_cb_rels:
            return
        seen_cb_rels.add(rel_c)
        am_c = frozenset(allowed_cubin_members[fp_c]) if allowed_cubin_members.get(fp_c) else None
        if need_zst_proof:
            deferred_cubins.append(
                (rel_c, str(fp_c), am_c, fp_c in direct_cubins and am_c is not None)
            )
        else:
            if fp_c.name.endswith(".cubin") and fp_c.is_file():
                sha_to_cubin[hashlib.sha256(fp_c.read_bytes()).digest()] = rel_c
            cubin_tasks.append((rel_c, str(fp_c), am_c))

    if (kroot := rroot / "cpp" / "tensorrt_llm").is_dir():
        for dp, dirs, fns in os.walk(str(kroot)):
            cur_d = Path(dp).resolve()
            if cur_d == bdir:
                dirs.clear()
                continue
            dirs[:] = sorted(d for d in dirs if d != "_deps" and (cur_d / d).resolve() != bdir)
            for fn in sorted(fns):
                if not fn.endswith((".cubin.tar.zst", ".cubin", ".a")):
                    continue
                fp_s = os.path.join(dp, fn)
                rel_r = posixpath.normpath(os.path.relpath(fp_s, rroot_s).replace(os.sep, "/"))
                if not rel_r or rel_r.startswith("..") or _is_build_artifact_rel(rel_r, bdir_rel):
                    continue
                fp = Path(fp_s).resolve()
                if fn.endswith(".a"):
                    if (
                        fp in sel_prebuilt
                        or (not has_explicit_link and not (bdir / "CMakeCache.txt").is_file())
                    ) and fp not in seen_ar:
                        seen_ar.add(fp)
                        archive_candidates.append((f"repo:{rel_r}", fp, rel_r))
                else:
                    cd = posixpath.dirname(rel_r)
                    in_s = any(
                        cd == p or cd.startswith(f"{p}/") or p.startswith(f"{cd}/")
                        for p in prod_script_dirs
                        if p and p.count("/") >= 3
                    )
                    if not need_zst_proof or fp in sel_prebuilt:
                        _add_cubin_cand(rel_r, fp)
                    elif (
                        targets
                        and not has_explicit_link
                        and in_s
                        and not any(cd == pd or cd.startswith(f"{pd}/") for pd in proven_agg_dirs)
                    ):
                        if not graph.incomplete_host_reason:
                            graph.incomplete_host_reason = f"unproven_cubin_ownership:{rel_r}"

    for sp_ext in sorted(sel_prebuilt, key=str):
        rp_ext = sp_ext.resolve()
        rel_e = _norm_rel(rp_ext, rroot)
        is_repo_e = bool(
            rel_e and not rel_e.startswith("..") and not _is_build_artifact_rel(rel_e, bdir_rel)
        )
        if (
            rp_ext.suffix == ".a"
            and rp_ext.is_file()
            and rp_ext not in seen_ar
            and rp_ext not in cmake_built_archives
        ):
            seen_ar.add(rp_ext)
            archive_candidates.append(
                (
                    f"repo:{rel_e}" if is_repo_e else f"ext:{rp_ext.name}",
                    rp_ext,
                    rel_e if is_repo_e else None,
                )
            )
        elif (
            rp_ext.name.endswith((".cubin", ".cubin.tar.zst"))
            and rp_ext.is_file()
            and is_repo_e
            and rel_e
        ):
            _add_cubin_cand(rel_e, rp_ext)

    has_nf, has_cm_cache = (
        ((bdir / ".ninja_deps").is_file() or (bdir / "build.ninja").is_file()),
        (bdir / "CMakeCache.txt").is_file(),
    )
    has_product_tgts = any(
        t.target_type in ("SHARED_LIBRARY", "MODULE_LIBRARY", "STATIC_LIBRARY")
        and not _is_excluded_test_target(t)
        for t in targets.values()
    )
    if (
        (expected_product_objs or has_product_tgts)
        and not has_nf
        and ninja_deps_text is None
        and has_cm_cache
        and "CMAKE_GENERATOR:INTERNAL=Ninja"
        in (bdir / "CMakeCache.txt").read_text("utf-8", "ignore")
    ):
        raise ValueError(f"Missing build.ninja and .ninja_deps for Ninja build in {bdir}")
    ar_tasks = [(apfx, str(ap), rra) for apfx, ap, rra in archive_candidates]
    n_arg = (
        (bdir, rroot, [bdir, *ninja_manifest.nested_ninja_dirs])
        if (ninja_deps_text is None and has_nf)
        else None
    )
    parsed_objs, parsed_cubins, parsed_ars, w_nd = _run_unified_parallel_extraction(
        obj_tasks, cubin_tasks, ar_tasks, tc_dict, n_arg
    )
    if ninja_deps_text is not None:
        ninja_parsed = _parse_ninja_deps_detailed(ninja_deps_text, bdir, rroot)
    elif w_nd is not None:
        ninja_parsed = w_nd
    elif has_cm_cache or targets:
        mk_chunks, seen_mk = [], set()
        for rb_m, _ in obj_tasks:
            if (df_m := bdir / f"{rb_m}.d").is_file() and (dt_m := _read_depfile_tokens(df_m)):
                seen_mk.add(rb_m)
                mk_chunks.append(
                    f"{rb_m}: #deps {len(dt_m)}, deps mtime 1 (VALID)\n"
                    + "".join(f"    {d}\n" for d in dt_m)
                )
        for cmk_p in (
            sorted((bdir / "CMakeFiles").rglob("*depend.make"))
            if (bdir / "CMakeFiles").is_dir()
            else ()
        ):
            with contextlib.suppress(OSError):
                for mln in (
                    cmk_p.read_text("utf-8", "ignore")
                    .replace("\\\r\n", " ")
                    .replace("\\\n", " ")
                    .splitlines()
                ):
                    mlhs, sep_m, mrhs = mln.partition(":")
                    if (
                        sep_m
                        and not mln.lstrip().startswith("#")
                        and (mk_k := _norm_build_key(mlhs.strip(), bdir, bdir)).endswith(
                            (".o", ".obj")
                        )
                        and mk_k not in seen_mk
                        and (mtoks := mrhs.split())
                    ):
                        seen_mk.add(mk_k)
                        mk_chunks.append(
                            f"{mk_k}: #deps {len(mtoks)}, deps mtime 1 (VALID)\n"
                            + "".join(f"    {d}\n" for d in mtoks)
                        )
        ninja_parsed = (
            _parse_ninja_deps_detailed("".join(mk_chunks), bdir, rroot)
            if mk_chunks
            else _ParsedNinjaDeps()
        )
    else:
        ninja_parsed = _ParsedNinjaDeps()
    if has_cm_cache and not parsed_objs and not parsed_ars:
        raise ValueError(f"No compiled native objects found in {bdir}")

    det_archs: set[str] = set()
    missing_nd_objs: list[str] = []
    bad_elf_objs: set[str] = set()
    obj_gen_deps: dict[str, set[str]] = defaultdict(set)
    unver_gen_objs: set[str] = set()

    for rel_b, facts in parsed_objs:
        if _is_excluded_rel_obj(rel_b, strict_nested_tests=False):
            continue
        pts, mtid = rel_b.split("/"), obj_to_target.get(rel_b)
        inf_srcs, inf_gsrcs = set(), set()
        for idx, pt in enumerate(pts):
            if pt.endswith(".dir"):
                if pt[:-4] in target_by_name and mtid is None:
                    mtid = target_by_name[pt[:-4]]
                if idx + 1 < len(pts):
                    rem_pts = pts[idx + 1 :]
                    if len(rem_pts) >= 2 and (rem_pts[0] in all_cfgs or rem_pts[0] in excl_cfgs):
                        rem_pts = rem_pts[1:]
                    ct = re.sub(r"\.(?:o|obj)$", "", "/".join(rem_pts))
                    tobj = targets.get(mtid or "", CMakeTargetInfo("", "", ""))
                    inf_srcs.update(s for s in tobj.sources if s == ct or s.endswith(f"/{ct}"))
                    inf_gsrcs.update(
                        g for g in tobj.generated_sources if g == ct or g.endswith(f"/{ct}")
                    )
                break
        if mtid and (
            _is_excluded_test_target(targets[mtid]) or (shipped_tids and mtid not in shipped_tids)
        ):
            continue
        raw_rf = set(ninja_parsed.obj_to_repo_files.get(rel_b, ()))
        psrc = ninja_parsed.obj_primary_source.get(rel_b, "")
        own_tu = (
            [psrc]
            if (psrc and not psrc.startswith("build:"))
            else [f for f in (raw_rf | inf_srcs) if _TU_SOURCE_RE.search(f)]
        )
        if own_tu and all(_is_test_repo_path(f) for f in own_tu):
            continue
        if facts is None or not facts.has_symtab or facts.host_arch not in ("x86_64", "aarch64"):
            bad_elf_objs.add(rel_b)
            if mtid is not None:
                obj_to_target.setdefault(rel_b, mtid)
            continue
        det_archs.add(facts.host_arch)

        files = raw_rf | inf_srcs
        gen_bf = set(ninja_parsed.obj_to_gen_build_files.get(rel_b, ())) | inf_gsrcs
        if ninja_manifest.in_repo_generated_outputs:
            for rf_cand in list(files):
                if gb_ir := ninja_manifest.in_repo_generated_outputs.get(rf_cand):
                    gen_bf.add(gb_ir)
                    files.discard(rf_cand)
        if mtid and targets[mtid].generated_sources:
            for rf_g in list(files):
                rel_rg = os.path.relpath(rroot / rf_g, bdir).replace("\\", "/")
                if rel_rg in targets[mtid].generated_sources:
                    gen_bf.add(rel_rg)
                    files.discard(rf_g)
        if gen_bf:
            files = {
                rf_c
                for rf_c in files
                if os.path.relpath(rroot / rf_c, bdir).replace("\\", "/") not in gen_bf
            }
        if mtid and not gen_bf and targets[mtid].generated_sources and psrc.startswith("build:"):
            gen_bf.add(psrc[6:])
        if (
            (ninja_deps_text is not None or has_nf or bool(targets) or has_cm_cache)
            and rel_b not in ninja_parsed.valid_objs
            and rel_b not in ninja_manifest.record_less_inputs
        ):
            missing_nd_objs.append(rel_b)
        for gb in gen_bf:
            if not gb.startswith("CMakeFiles/"):
                obj_gen_deps[rel_b].add(gb)
                if gb not in ninja_manifest.verified_generated_outputs:
                    unver_gen_objs.add(rel_b)
        if mtid is not None:
            obj_to_target.setdefault(rel_b, mtid)
        elf_facts_by_obj[rel_b], graph.object_files[rel_b] = facts, files
        graph.known_files |= files

    if len(det_archs) > 1:
        raise ValueError(f"Ambiguous product object architectures in {bdir}: {sorted(det_archs)}")
    cm_arch: Optional[str] = None
    if (cm_cache := bdir / "CMakeCache.txt").is_file():
        try:
            cm_txt = cm_cache.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            cm_txt = ""
        if m_proc := re.search(r"^CMAKE_SYSTEM_PROCESSOR:[A-Z]+=(.+)$", cm_txt, re.MULTILINE):
            pv = m_proc.group(1).strip().lower()
            cm_arch = (
                "x86_64"
                if pv in ("x86_64", "amd64")
                else ("aarch64" if pv in ("aarch64", "arm64") else None)
            )
    if cm_arch:
        if det_archs and det_archs != {cm_arch}:
            raise ValueError(
                f"CMakeCache.txt processor {cm_arch!r} contradicts compiled product objects {sorted(det_archs)}"
            )
        det_archs.add(cm_arch)
    if host_arch is not None and det_archs and det_archs != {host_arch}:
        raise ValueError(
            f"Explicit host_arch={host_arch!r} contradicts compiled product objects {sorted(det_archs)}"
        )
    all_ar_archs = {a[1].host_arch for a in parsed_ars if a[1].host_arch}
    if host_arch is not None and not det_archs and all_ar_archs and host_arch not in all_ar_archs:
        raise ValueError(
            f"Explicit host_arch={host_arch!r} contradicts compiled archives {sorted(all_ar_archs)}"
        )
    if eff_arch := (host_arch or (next(iter(det_archs)) if len(det_archs) == 1 else None)):
        graph.host_archs = {eff_arch}

    ar_host_archs_by_fp: dict[str, set[str]] = defaultdict(set)
    for _oid_a, af_a, _rel_a, fp_a_k in parsed_ars:
        if af_a.host_arch:
            ar_host_archs_by_fp[fp_a_k].add(af_a.host_arch)
    same_ars = [
        a
        for a in parsed_ars
        if not (
            eff_arch
            and (
                (a[1].host_arch and a[1].host_arch != eff_arch)
                or (
                    not a[1].host_arch
                    and ar_host_archs_by_fp.get(a[3])
                    and eff_arch not in ar_host_archs_by_fp[a[3]]
                )
            )
        )
    ]
    if eff_arch is None:
        ar_archs = (
            {a[1].host_arch for a in same_ars if a[1].host_arch}
            if (not has_cm_cache or sel_prebuilt)
            else set()
        )
        if len(ar_archs) > 1:
            raise ValueError(
                f"Ambiguous archive host architectures without --host-arch: {sorted(ar_archs)}"
            )
        if len(ar_archs) == 1:
            eff_arch = next(iter(ar_archs))
            graph.host_archs = {eff_arch}

    raw_same_ars = list(same_ars)
    if elf_facts_by_obj and same_ars:
        seeds_u = [
            *(us for pf in elf_facts_by_obj.values() for us in pf.undefined_symbols),
            *(
                rs
                for pf in elf_facts_by_obj.values()
                for rs in pf.registration_strings
                if _EXPORT_IDENT_CSTR_RE.match(rs)
            ),
        ]
        seeds_u_set = set(seeds_u)
        cu_str_seeds = {
            sl
            for pf in elf_facts_by_obj.values()
            for sl in (
                *pf.unscoped_str_literals,
                *(s_x for ss_x in pf.symbol_str_literals.values() for s_x in ss_x),
            )
            if _EXPORT_IDENT_CSTR_RE.match(sl)
        }
        seeds_u_all = seeds_u_set | cu_str_seeds
        ar_cu_kerns_by_fp: dict[str, set[str]] = defaultdict(set)
        for _, af_k, _, fps_k in same_ars:
            ar_cu_kerns_by_fp[fps_k] |= af_k.cuda_kernels
        ar_cands = [
            (
                af,
                (Path(fps).resolve() in whole_archives)
                or (
                    bool(af.cuda_kernels)
                    and not af.defined_symbols
                    and (
                        bool(af.cuda_kernels & cu_str_seeds)
                        or (
                            not ar_host_archs_by_fp.get(fps)
                            and not targets
                            and not has_nf
                            and not (ar_cu_kerns_by_fp[fps] & seeds_u_all)
                        )
                    )
                ),
            )
            for _, af, _, fps in same_ars
        ]
        same_ars = [
            same_ars[i] for i in sorted(_select_archive_closure(seeds_u, ar_cands, active_facts))
        ]
    ar_key = {str(ap): apfx for apfx, ap, _ in archive_candidates}
    ar_members: dict[str, set[str]] = defaultdict(set)
    for oid, af, rel_a, fp_a in same_ars:
        elf_facts_by_obj[oid] = af
        ar_members[ar_key[fp_a]].add(oid)
        if rel_a:
            graph.object_files.setdefault(oid, set()).add(rel_a)
        else:
            graph.object_files.setdefault(oid, set()).add("__unmapped_archive__")

    def _static_link_adj(c: str) -> list[str]:
        return [
            *(i for i in l_outs.get(c, ()) if _STATIC_LINK_RE.search(i)),
            *ar_members.get(c, ()),
        ]

    rl_objs = {
        ob: {o for o in _bfs_closure(ins, _static_link_adj) if o in elf_facts_by_obj and o != ob}
        for ob, ins in ninja_manifest.record_less_inputs.items()
        if (rf := elf_facts_by_obj.get(ob)) is not None and rf.has_runtime_content()
    }

    gen_nodes_by_obj: dict[str, set[str]] = defaultdict(set)

    for tid, tinfo in targets.items():
        if not _is_excluded_test_target(tinfo):
            for src in (s for s in tinfo.sources if not _is_test_repo_path(s)):
                graph.known_files.add(src)

    for orel, tid in obj_to_target.items():
        if orel in elf_facts_by_obj:
            target_direct_objs[tid].add(orel)

    ar_by_rel: dict[str, str] = {}
    for apfx, ap_res, _ in archive_candidates:
        ar_by_rel[apfx] = apfx
        if rb_a := _norm_rel(ap_res, bdir):
            ar_by_rel[rb_a] = apfx
        if rr_a := _norm_rel(ap_res, rroot):
            ar_by_rel[rr_a] = apfx
        ar_by_rel[posixpath.basename(str(ap_res))] = apfx

    linked_static_tids: set[str] = set()

    def _resolve_target_members(root_tid: str) -> tuple[set[str], set[str]]:
        r_obj_pins = _so_explicit_obj_pins(targets[root_tid])
        dir_objs, st_objs, sh_deps = _walk_target_deps(root_tid)
        linked_static_tids.update(
            dir_objs | set(st_objs) | {o_t for s_t in st_objs.values() for o_t in s_t}
        )
        t_arts = [a for a in targets[root_tid].artifacts if ".so" in posixpath.basename(a)]
        mobjs = set(target_direct_objs.get(root_tid, ()))
        for li in (i for sa in t_arts for i in l_outs.get(sa, ())):
            if li in elf_facts_by_obj:
                mobjs.add(li)
            elif ak := (ar_by_rel.get(li) or ar_by_rel.get(posixpath.basename(li))):
                mobjs |= ar_members.get(ak, set())
        for rp_a in targets[root_tid].referenced_link_paths:
            if ak := ar_key.get(str(rp_a.resolve())):
                mobjs |= ar_members.get(ak, set())
            elif (rr_o := _norm_rel(rp_a, bdir)) and rr_o in elf_facts_by_obj:
                mobjs.add(rr_o)
        for dt in dir_objs:
            dt_o = target_direct_objs.get(dt, set())
            mobjs |= (
                {o_d for o_d in dt_o if _frag_matches_couts(r_obj_pins, {o_d})}
                if r_obj_pins
                else dt_o
            )
        scands, wa_scands, st_all_dobjs, has_unmapped_st_src = set(), set(), {}, False
        for dt, sub_ots in st_objs.items():
            dt_ar_o = (
                _so_explicit_obj_pins(targets[dt])
                | targets[dt].objects
                | {
                    m_nm
                    for a in targets[dt].artifacts
                    if a.endswith(".a") and (bdir / a).is_file()
                    for m_nm, _ in iter_ar_members((bdir / a).read_bytes())
                    if m_nm.endswith((".o", ".obj"))
                }
            )
            sub_all_o = {o_d for ot in sub_ots for o_d in target_direct_objs.get(ot, ())}
            dobjs = set(target_direct_objs.get(dt, ())) | (
                {o_d for o_d in sub_all_o if _frag_matches_couts(dt_ar_o, {o_d})}
                if dt_ar_o
                else set()
            )
            kept_pt = {
                o_p
                for o_p in (sub_all_o - dobjs)
                if not r_obj_pins or _frag_matches_couts(r_obj_pins, {o_p})
            }
            mobjs |= kept_pt
            st_all_dobjs[dt] = dobjs
            excl_ots = {
                ot
                for ot in sub_ots
                if target_direct_objs.get(ot) and not (target_direct_objs[ot] & (dobjs | kept_pt))
            }
            mapped_dt_srcs = {
                f for o_d in (dobjs | kept_pt) for f in graph.object_files.get(o_d, ())
            }
            if any(
                s not in mapped_dt_srcs
                for t_s in (dt, *(ot for ot in sub_ots if ot not in excl_ots))
                for s in targets[t_s].sources
                if _TU_SOURCE_RE.search(s) and not _is_test_repo_path(s)
            ):
                has_unmapped_st_src = True
            if any(
                (bdir / a).resolve() in whole_archives
                or (bdir / a).resolve() in targets[root_tid].whole_archive_libs
                for a in targets[dt].artifacts
            ):
                mobjs |= dobjs
                wa_scands |= dobjs
            else:
                scands |= dobjs
        if scands or has_unmapped_st_src or st_objs:

            def _mark_unmapped(defs: set[str] = set()) -> None:
                um_id = f"__unmapped_ar__:{root_tid}"
                graph.object_files[um_id] = {"__unmapped_archive__"}
                mobjs.add(um_id)
                if defs:
                    elf_facts_by_obj.setdefault(
                        um_id, ElfObjectFacts(object_id=um_id, has_symtab=True)
                    ).defined_symbols |= defs

            b_syms = next(
                (
                    s
                    for sa in t_arts
                    if (bdir / sa).is_file()
                    and (s := _read_elf_defined_symbol_names(bdir / sa)) is not None
                ),
                None,
            )
            if b_syms is not None:
                already_def = set().union(
                    *(elf_facts_by_obj[m].defined_symbols for m in mobjs if m in elf_facts_by_obj),
                    set(),
                )
                pure_cd_cands: list[tuple[str, ElfObjectFacts]] = []
                for o in scands:
                    if o in wa_scands:
                        mobjs.add(o)
                    elif (sf := elf_facts_by_obj.get(o)) is not None:
                        non_cd = sf.defined_symbols - sf.comdat_symbols
                        if non_cd & b_syms:
                            mobjs.add(o)
                        elif not non_cd and (sf.defined_symbols & b_syms):
                            pure_cd_cands.append((o, sf))
                for o_cd, sf_cd in sorted(pure_cd_cands, key=lambda pair: pair[0]):
                    if (sf_cd.defined_symbols - already_def) & b_syms:
                        mobjs.add(o_cd)
            elif mobjs:
                cl = [o for o in sorted(scands) if o in elf_facts_by_obj]
                su = [
                    u
                    for m in mobjs
                    if (mf := elf_facts_by_obj.get(m))
                    for u in mf.undefined_symbols
                ]
                mobjs.update(
                    cl[i]
                    for i in _select_archive_closure(
                        su, [(elf_facts_by_obj[o], False) for o in cl], active_facts
                    )
                )
            else:
                mobjs |= scands
            if has_unmapped_st_src and b_syms is None:
                _mark_unmapped()
            all_undefs = {
                u
                for o_u in (*mobjs, *scands)
                if (f_u := elf_facts_by_obj.get(o_u))
                for u in f_u.undefined_symbols
            }
            for dt, dt_objs in st_all_dobjs.items():
                dt_defs = set().union(
                    *(
                        elf_facts_by_obj[o_s].defined_symbols
                        for o_s in dt_objs
                        if o_s in elf_facts_by_obj
                    ),
                    set(),
                )
                dt_wa = any(
                    (bdir / a).resolve() in whole_archives
                    or (bdir / a).resolve() in targets[root_tid].whole_archive_libs
                    for a in targets[dt].artifacts
                )
                for ar_p in (
                    bdir / a
                    for a in targets[dt].artifacts
                    if a.endswith(".a") and (bdir / a).is_file()
                ):
                    ar_mems = [
                        (m_nm, m_mv)
                        for m_nm, m_mv in iter_ar_members(ar_p.read_bytes())
                        if m_nm.endswith((".o", ".obj"))
                    ]
                    bn_cnt: dict[str, int] = defaultdict(int)
                    for m_nm, _ in ar_mems:
                        bn_cnt[m_nm] += 1
                    for m_nm, m_mv in ar_mems:
                        if (
                            sum(1 for o_m in dt_objs if o_m.endswith(f"/{m_nm}") or o_m == m_nm)
                            < bn_cnt[m_nm]
                            and (mf_u := parse_elf_bytes(m_mv, m_nm, active_facts)) is not None
                        ):
                            u_defs = mf_u.defined_symbols - dt_defs
                            u_chk = (u_defs - mf_u.comdat_symbols) or u_defs
                            if u_chk and (
                                (u_chk & b_syms)
                                if b_syms is not None
                                else (dt_wa or not mobjs or bool(u_chk & all_undefs))
                            ):
                                _mark_unmapped(u_defs)
        return mobjs, sh_deps

    tgt_mobjs_cache: dict[str, tuple[set[str], set[str]]] = {}
    for tid, tinfo in targets.items():
        if tinfo.target_type not in ("SHARED_LIBRARY", "MODULE_LIBRARY"):
            continue
        if _is_excluded_test_target(tinfo):
            continue
        if not (so_arts := [a for a in tinfo.artifacts if ".so" in posixpath.basename(a)]):
            continue
        if tid not in tgt_mobjs_cache:
            tgt_mobjs_cache[tid] = _resolve_target_members(tid)
        mobjs, shared_deps = tgt_mobjs_cache[tid]
        dl_objs = set(mobjs)

        def _sh_adj(c: str) -> list[str]:
            ci = targets.get(c)
            out_s: list[str] = []
            for d in ci.dependencies if ci else ():
                di = targets.get(d)
                if di and ci and _is_link_edge(ci, di) and di.target_type == "SHARED_LIBRARY":
                    out_s.append(d)
            return out_s

        for st in _bfs_closure(shared_deps, _sh_adj):
            if targets.get(st) is not None:
                if st not in tgt_mobjs_cache:
                    tgt_mobjs_cache[st] = _resolve_target_members(st)
                dl_objs |= tgt_mobjs_cache[st][0]
        for sb in (posixpath.basename(a) for a in so_arts):
            so_to_member_objs[sb] |= mobjs
            so_to_dlopen_objs[sb] |= dl_objs
    dt_needed_adj: dict[str, set[str]] = defaultdict(set)
    if not targets and l_outs:

        def _nj_static_adj(c_n: str) -> list[str]:
            ak_n = ar_by_rel.get(c_n) or ar_by_rel.get(posixpath.basename(c_n))
            return [*_static_link_adj(c_n), *(ar_members.get(ak_n, ()) if ak_n else ())]

        for so_out_n in sorted(all_so_outs):
            if _is_excluded_rel_obj(so_out_n):
                continue
            sb_n = posixpath.basename(so_out_n)
            raw_ins_n = l_outs.get(so_out_n, set()) | set(
                ninja_manifest.build_dep_graph.get(so_out_n, ())
            )
            mobjs_n = {
                o_n for o_n in _bfs_closure(raw_ins_n, _nj_static_adj) if o_n in elf_facts_by_obj
            }
            if mobjs_n:
                so_to_member_objs[sb_n] |= mobjs_n
                so_to_dlopen_objs[sb_n] |= mobjs_n
            for in_so_n in raw_ins_n:
                in_sb_n = posixpath.basename(in_so_n)
                if ".so" in in_sb_n and in_sb_n != sb_n:
                    dt_needed_adj[sb_n].add(in_sb_n)
            if (bdir / so_out_n).is_file():
                dt_needed_adj[sb_n] |= _read_elf_dt_needed_sonames(bdir / so_out_n)
    for tid_dt, ti_dt in targets.items():
        if ti_dt.target_type in (
            "SHARED_LIBRARY",
            "MODULE_LIBRARY",
        ) and not _is_excluded_test_target(ti_dt):
            for a_dt in ti_dt.artifacts:
                sb_dt = posixpath.basename(a_dt)
                if ".so" in sb_dt and (bdir / a_dt).is_file():
                    dt_needed_adj[sb_dt] |= _read_elf_dt_needed_sonames(bdir / a_dt)
    for sb_dt in list(dt_needed_adj):
        for need_sb in _bfs_closure({sb_dt}, lambda s_n: dt_needed_adj.get(s_n, ())):
            if need_sb in so_to_member_objs:
                so_to_dlopen_objs[sb_dt] |= so_to_dlopen_objs[need_sb] | so_to_member_objs[need_sb]

    test_only_paths = (
        ninja_manifest.test_referenced_paths
        | (ninja_manifest.referenced_prebuilt_paths if all_so_outs else set())
    ) - sel_prebuilt
    pre_prune_facts = dict(elf_facts_by_obj)
    pre_prune_files = {oid: set(fs) for oid, fs in graph.object_files.items()}
    if so_to_member_objs:
        base_shipped = set().union(*so_to_member_objs.values())
        shipped_undefs = {
            us
            for so_m in base_shipped
            if (sf_m := elf_facts_by_obj.get(so_m))
            for us in sf_m.undefined_symbols
        }
        ext_ar_oids = [oid for oid in sorted(elf_facts_by_obj) if oid.startswith(("repo:", "ext:"))]
        has_proven_so_links = (
            bool(built_so_outs)
            or ninja_manifest.has_build_ninja
            or any(
                (
                    t.has_explicit_link_metadata
                    or any(
                        ".so" in posixpath.basename(a_so) and (bdir / a_so).is_file()
                        for a_so in t.artifacts
                    )
                )
                and t.target_type in ("SHARED_LIBRARY", "MODULE_LIBRARY")
                for t in targets.values()
            )
        )
        if ext_ar_oids and has_proven_so_links:
            filt_ext_oids = [
                o
                for o in ext_ar_oids
                if not any(
                    Path(fp_a).resolve() in test_only_paths
                    for oid_a, _, _, fp_a in same_ars
                    if oid_a == o
                )
            ]
            ext_cands = [
                (
                    elf_facts_by_obj[o],
                    any(
                        Path(fp_a).resolve() in whole_archives
                        for oid_a, _, _, fp_a in same_ars
                        if oid_a == o
                    ),
                )
                for o in filt_ext_oids
            ]
            ext_seeds = [
                *shipped_undefs,
                *(
                    rs
                    for o_s in base_shipped
                    if o_s in elf_facts_by_obj
                    for rs in elf_facts_by_obj[o_s].registration_strings
                    if _EXPORT_IDENT_CSTR_RE.match(rs)
                ),
            ]
            kept_ext = {
                filt_ext_oids[i]
                for i in _select_archive_closure(ext_seeds, ext_cands, active_facts)
            }
        else:
            kept_ext = set(ext_ar_oids)
        shipped_objs = base_shipped | kept_ext
        if has_proven_so_links:
            unshipped_nonso_objs = set(elf_facts_by_obj) - shipped_objs
            shipped_srcs = {
                sf_k
                for so_o in shipped_objs
                for sf_k in graph.object_files.get(so_o, ())
                if sf_k != "__unmapped_archive__"
            }
            for ti_sh in targets.values():
                if ti_sh.target_type in (
                    "SHARED_LIBRARY",
                    "MODULE_LIBRARY",
                ) and not _is_excluded_test_target(ti_sh):
                    shipped_srcs.update(s for s in ti_sh.sources if not _is_test_repo_path(s))
            for fam_fs in graph.mv2_family_files.values():
                shipped_srcs |= fam_fs
            unshipped_tu_srcs = {
                s_u
                for ti_u in targets.values()
                if ti_u.target_type in ("STATIC_LIBRARY", "EXECUTABLE", "UTILITY", "OBJECT_LIBRARY")
                and not _is_excluded_test_target(ti_u)
                for s_u in ti_u.sources
                if s_u not in shipped_srcs
            }
            unshipped_obj_only_srcs = {
                uf_s
                for u_oid in unshipped_nonso_objs
                for uf_s in graph.object_files.pop(u_oid, ())
                if uf_s not in shipped_srcs
            }
            graph.known_files -= unshipped_tu_srcs | unshipped_obj_only_srcs
        else:
            obj_lib_objs = set().union(
                *(
                    target_direct_objs.get(tid_o, set())
                    for tid_o, ti_o in targets.items()
                    if ti_o.target_type == "OBJECT_LIBRARY" and not _is_excluded_test_target(ti_o)
                ),
                set(),
            )
            unshipped_nonso_objs = (
                set().union(
                    *(
                        target_direct_objs.get(tid_u, set())
                        for tid_u, ti_u in targets.items()
                        if ti_u.target_type in ("STATIC_LIBRARY", "EXECUTABLE", "UTILITY")
                    ),
                    set(),
                )
                - shipped_objs
                - obj_lib_objs
            )
        elf_facts_by_obj = {
            oid: f for oid, f in elf_facts_by_obj.items() if oid not in unshipped_nonso_objs
        }

    if bad_elf_objs:
        unshipped_all = {
            o_b
            for tid_b, ti_b in targets.items()
            if ti_b.target_type in ("EXECUTABLE", "UTILITY")
            or (ti_b.target_type == "STATIC_LIBRARY" and tid_b not in linked_static_tids)
            for o_b in (
                target_direct_objs.get(tid_b, set())
                | {ok_b for ok_b, mt_b in obj_to_target.items() if mt_b == tid_b}
            )
        } - (base_shipped if so_to_member_objs else set())
        if bad_shipped := sorted(bad_elf_objs - unshipped_all):
            raise ValueError(
                f"Corrupt, tableless, or non-host ELF product object in {bdir}: {bad_shipped[0]}"
            )

    cm_src_root = (rroot / "cpp") if (rroot / "cpp" / "CMakeLists.txt").is_file() else rroot
    if shipped_unver := sorted(o for o in unver_gen_objs if o in elf_facts_by_obj):
        for uo in shipped_unver:
            for gb in sorted(
                {
                    g
                    for g in (
                        set(ninja_parsed.obj_to_gen_build_files.get(uo) or ())
                        | set(obj_gen_deps.get(uo, ()))
                    )
                    if g not in ninja_manifest.verified_generated_outputs
                    and not g.startswith("CMakeFiles/")
                }
            ):
                if (
                    gb.startswith("_deps/") or "/_deps/" in f"/{gb}"
                ) and gb not in ninja_manifest.all_build_outputs:
                    obj_gen_deps[uo].discard(gb)
                    continue
                nat_f, scr_f, manifest_verified = _resolve_depfile_or_cubin_gen_inputs(
                    gb, bdir, cm_src_root, rroot, bdir_rel
                )
                b2b_unver = False
                for sb_g in _bfs_closure(
                    (gb,), lambda c: ninja_manifest.build_dep_graph.get(c, ())
                ) - {gb}:
                    if sb_g == "__unres_ninja_var__":
                        manifest_verified = False
                        b2b_unver = True
                    elif (
                        _NATIVE_PATH_RE.search(sb_g)
                        or sb_g in gen_to_srcs
                        or sb_g in ninja_manifest.generated_script_inputs
                    ):
                        if sb_g in ninja_manifest.verified_generated_outputs:
                            nat_f |= gen_to_srcs.get(sb_g, set())
                            scr_f |= ninja_manifest.generated_script_inputs.get(sb_g, set())
                        else:
                            sn_b, ss_b, sv_b = _resolve_depfile_or_cubin_gen_inputs(
                                sb_g, bdir, cm_src_root, rroot, bdir_rel
                            )
                            nat_f |= sn_b | gen_to_srcs.get(sb_g, set())
                            scr_f |= ss_b | ninja_manifest.generated_script_inputs.get(sb_g, set())
                            if not sv_b:
                                manifest_verified = False
                                b2b_unver = True
                if (
                    nat_f
                    or scr_f
                    or b2b_unver
                    or gb.startswith("..")
                    or gb in ninja_manifest.generated_native_inputs
                    or gb in ninja_manifest.generated_script_inputs
                ):
                    scr_f = expand_py_generator_imports(
                        scr_f | ninja_manifest.generated_script_inputs.get(gb, set()), rroot
                    )
                    if nat_f:
                        gen_to_srcs[gb] = nat_f
                    if scr_f:
                        ninja_manifest.generated_script_inputs[gb] = scr_f
                    if manifest_verified:
                        ninja_manifest.verified_generated_outputs.add(gb)
                        obj_gen_deps[uo].add(gb)
                    else:
                        if not graph.incomplete_host_reason:
                            gb_rel = (
                                _norm_rel(bdir / gb, rroot) if gb.startswith("..") else None
                            ) or gb
                            graph.incomplete_host_reason = f"unverified_generated_input:{gb_rel}"
                        graph.dlopen_initializer_files |= {
                            f for f in gen_to_srcs.get(gb, ()) if f and not _is_test_repo_path(f)
                        } | {s for s in ninja_manifest.generated_script_inputs.get(gb, ()) if s}
                elif not graph.incomplete_host_reason:
                    gb_rel = (_norm_rel(bdir / gb, rroot) if gb.startswith("..") else None) or gb
                    graph.incomplete_host_reason = f"unverified_generated_input:{gb_rel}"

    if (
        elf_facts_by_obj
        and not graph.incomplete_host_reason
        and (cm_src_root / "CMakeLists.txt").is_file()
    ):
        ver_gen_scrs = {
            s
            for gk in ninja_manifest.verified_generated_outputs
            for s in ninja_manifest.generated_script_inputs.get(gk, ())
        }
        for sc_cand in (
            *bdir.rglob("*.cbts_inputs.json"),
            *cm_src_root.rglob("*.cbts_inputs.json"),
            *(([bdir / ".cbts_inputs.json"]) if (bdir / ".cbts_inputs.json").is_file() else []),
        ):
            with contextlib.suppress(OSError, ValueError):
                raw_sc = json.loads(sc_cand.read_text("utf-8"))
                for pin_s in (raw_sc.get("inputs") or ()) if isinstance(raw_sc, dict) else ():
                    if isinstance(pin_s, str) and pin_s.strip():
                        ver_gen_scrs.add(posixpath.normpath(pin_s.strip()))

        def _repo_dep_sidecar_path(rel_ud: str) -> Optional[Path]:
            abs_ud = rroot / rel_ud
            exact_sc = Path(f"{abs_ud}.cbts_inputs.json")
            if exact_sc.is_file():
                return exact_sc
            par_ud = abs_ud.parent
            if (
                par_ud not in (rroot, cm_src_root)
                and (par_sc := par_ud / ".cbts_inputs.json").is_file()
            ):
                return par_sc
            return None

        def _is_verified_repo_gen(rel_ud: str) -> bool:
            return (
                _repo_dep_sidecar_path(rel_ud) is not None or Path(f"{rroot / rel_ud}.d").is_file()
            )

        for orel_sc, rdeps_sc in ninja_parsed.obj_to_repo_files.items():
            if orel_sc not in elf_facts_by_obj:
                continue
            for ud_sc in list(rdeps_sc):
                if (scp_u := _repo_dep_sidecar_path(ud_sc)) is not None:
                    with contextlib.suppress(OSError, ValueError):
                        raw_usc = json.loads(scp_u.read_text("utf-8"))
                        sc_nat: set[str] = set()
                        sc_py: set[str] = set()
                        for inp_u in (
                            (raw_usc.get("inputs") or ()) if isinstance(raw_usc, dict) else ()
                        ):
                            if isinstance(inp_u, str) and inp_u.strip():
                                n_inp = posixpath.normpath(inp_u.strip())
                                if _NATIVE_PATH_RE.search(n_inp) and not _is_test_repo_path(n_inp):
                                    sc_nat.add(n_inp)
                                elif n_inp.endswith((".py", ".sh")):
                                    sc_py.add(n_inp)
                        if sc_nat:
                            graph.object_files.setdefault(orel_sc, set()).update(sc_nat)
                            graph.known_files |= sc_nat
                        if sc_py:
                            graph.dlopen_initializer_files |= expand_py_generator_imports(
                                sc_py, rroot
                            )

        all_repo_scripts: set[str] = set()
        for w_dp, w_dirs, w_fns in os.walk(rroot):
            w_dirs[:] = [
                d
                for d in w_dirs
                if d not in ("_deps", "tests", "micro_benchmarks", "jenkins", ".git", "__pycache__")
                and not d.startswith((".", "build"))
            ]
            for fn_s in w_fns:
                if fn_s.endswith((".py", ".sh")):
                    rel_sp = Path(w_dp, fn_s).relative_to(rroot).as_posix()
                    all_repo_scripts.add(rel_sp)
        repo_scr_by_base: dict[str, set[str]] = defaultdict(set)
        for rs_p in all_repo_scripts:
            repo_scr_by_base[posixpath.basename(rs_p)].add(rs_p)
        used_repo_deps = {f_d for s_d in ninja_parsed.obj_to_repo_files.values() for f_d in s_d}
        cm_scan_files: list[Path] = []
        for c_dp, c_dirs, c_fns in os.walk(cm_src_root):
            c_dirs[:] = [
                d
                for d in c_dirs
                if d not in ("_deps", "tests", "micro_benchmarks", ".git", "__pycache__")
                and not d.startswith((".", "build"))
            ]
            for c_fn in c_fns:
                if c_fn == "CMakeLists.txt" or c_fn.endswith(".cmake"):
                    cm_scan_files.append(Path(c_dp, c_fn))
        cm_scan_files.sort()
        proj_rel_c = _norm_rel(cm_src_root, rroot) or ""
        all_cm_sets: dict[str, str] = {}
        for cm_set_f in cm_scan_files:
            with contextlib.suppress(OSError):
                st_txt = _CMAKE_COMMENT_RE.sub("", cm_set_f.read_text("utf-8", "ignore"))
                for ms_a in re.finditer(
                    r"\bset\s*\(\s*([A-Za-z0-9_]+)\s+([^()]+?)(?:\s+CACHE\s+[^()]+)?\s*\)",
                    st_txt,
                    re.I | re.S,
                ):
                    val_a = " ".join(ms_a.group(2).replace('"', "").split())
                    if val_a:
                        all_cm_sets[ms_a.group(1)] = val_a

        def _expand_cm_vars(raw_s: str, cur_d: str, loc_m: Mapping[str, str]) -> str:
            vmap_e = {
                **all_cm_sets,
                **loc_m,
                "CMAKE_CURRENT_SOURCE_DIR": cur_d,
                "CMAKE_CURRENT_LIST_DIR": cur_d,
                "PROJECT_SOURCE_DIR": proj_rel_c,
                "CMAKE_SOURCE_DIR": proj_rel_c,
            }
            cur_s = re.sub(r"\$\{(?:TRTLLM_REPO_ROOT_DIR|TRT_LLM_ROOT_DIR)\}/?", "", raw_s)
            for _ in range(4):
                nxt_s = re.sub(
                    r"\$\{([A-Za-z0-9_]+)\}",
                    lambda mv_c: vmap_e.get(mv_c.group(1), mv_c.group(0)),
                    cur_s,
                )
                nxt_s = re.sub(r"\$\{(?:TRTLLM_REPO_ROOT_DIR|TRT_LLM_ROOT_DIR)\}/?", "", nxt_s)
                if nxt_s == cur_s:
                    break
                cur_s = nxt_s
            return cur_s

        reach_cm_files: set[Path] = set()
        cm_q: deque[Path] = deque(
            [
                cm_src_root / "CMakeLists.txt",
                *(
                    p_cm
                    for p_cm in cm_scan_files
                    if p_cm.relative_to(cm_src_root).parts[0] == "cmake"
                ),
            ]
        )
        while cm_q:
            cur_cm = cm_q.popleft()
            if cur_cm in reach_cm_files or not cur_cm.is_file():
                continue
            reach_cm_files.add(cur_cm)
            with contextlib.suppress(OSError):
                sub_raw = _CMAKE_COMMENT_RE.sub("", cur_cm.read_text("utf-8", "ignore"))
                cur_d_rel = _norm_rel(cur_cm.parent, rroot) or ""
                sub_txt = _expand_cm_vars(sub_raw, cur_d_rel, {})
                for m_sub in re.finditer(
                    r"\badd_subdirectory\s*\(\s*\"?([^\s()\"]+)\"?", sub_txt, re.I
                ):
                    arg_sub = m_sub.group(1).strip().lstrip("/")
                    if "${" in arg_sub:
                        for p_all in cm_scan_files:
                            if p_all not in reach_cm_files:
                                cm_q.append(p_all)
                        break
                    for sub_base in (cur_cm.parent, rroot, cm_src_root):
                        cand_sub = (sub_base / arg_sub / "CMakeLists.txt").resolve()
                        if (
                            _norm_rel(cand_sub, cm_src_root) is not None
                            and cand_sub.is_file()
                            and cand_sub not in reach_cm_files
                        ):
                            cm_q.append(cand_sub)
                            break
                for m_inc in re.finditer(
                    r"\binclude\s*\(\s*\"?([^\s()\"]+\.cmake)\"?", sub_txt, re.I
                ):
                    arg_inc = m_inc.group(1).strip().lstrip("/")
                    if "${" in arg_inc:
                        for p_all_i in cm_scan_files:
                            if p_all_i not in reach_cm_files:
                                cm_q.append(p_all_i)
                        break
                    for inc_base in (
                        cur_cm.parent,
                        rroot,
                        cm_src_root,
                        cm_src_root / "cmake",
                        cm_src_root / "cmake/modules",
                    ):
                        cand_inc = (inc_base / arg_inc).resolve()
                        if (
                            _norm_rel(cand_inc, cm_src_root) is not None
                            and cand_inc.is_file()
                            and cand_inc not in reach_cm_files
                        ):
                            cm_q.append(cand_inc)
        for cm_cand_o in cm_scan_files:
            if cm_cand_o not in reach_cm_files:
                sub_rel_d = (_norm_rel(cm_cand_o.parent, rroot) or "").rstrip("/") + "/"
                cm_sub_d = "/".join(cm_cand_o.relative_to(cm_src_root).parts[:-1]).rstrip("/") + "/"
                if any(ud.startswith(sub_rel_d) for ud in used_repo_deps) or (
                    cm_sub_d != "/" and any(cm_sub_d in oid_k for oid_k in elf_facts_by_obj)
                ):
                    reach_cm_files.add(cm_cand_o)
        cm_scan_files = [p_c for p_c in cm_scan_files if p_c in reach_cm_files]
        bin_cfg_copies: list[str] = []
        for cm_ep_f in cm_scan_files:
            with contextlib.suppress(OSError):
                cm_ep_txt = _CMAKE_COMMENT_RE.sub("", cm_ep_f.read_text("utf-8", "ignore"))
                cur_rel_dir = _norm_rel(cm_ep_f.parent, rroot) or ""
                loc_cm_sets = {
                    ms_l.group(1): " ".join(ms_l.group(2).replace('"', "").split())
                    for ms_l in re.finditer(
                        r"\bset\s*\(\s*([A-Za-z0-9_]+)\s+([^()]+?)(?:\s+CACHE\s+[^()]+)?\s*\)",
                        cm_ep_txt,
                        re.I | re.S,
                    )
                    if " ".join(ms_l.group(2).replace('"', "").split())
                }
                pos_c, n_c = 0, len(cm_ep_txt)
                while m_cmd := re.search(
                    r"\b(execute_process|configure_file)\s*\(", cm_ep_txt[pos_c:], re.I
                ):
                    cmd_nm = m_cmd.group(1).lower()
                    i_c = st_c = pos_c + m_cmd.end()
                    dep_c, in_q_c = 1, False
                    while i_c < n_c and dep_c > 0:
                        if cm_ep_txt[i_c] == '"' and (i_c == 0 or cm_ep_txt[i_c - 1] != "\\"):
                            in_q_c = not in_q_c
                        elif not in_q_c and cm_ep_txt[i_c] in "()":
                            dep_c += 1 if cm_ep_txt[i_c] == "(" else -1
                        i_c += 1
                    pos_c = i_c
                    raw_body_c = cm_ep_txt[st_c : max(st_c, i_c - 1)]
                    c_body = _expand_cm_vars(raw_body_c, cur_rel_dir, loc_cm_sets)
                    if cmd_nm == "execute_process":
                        if (
                            "_deps" in raw_body_c
                            or "_deps" in c_body
                            or any(
                                dk in raw_body_c for dk in ("ucxx_source_dir", "cutlass_source_dir")
                            )
                        ):
                            continue
                        call_repo_scrs: set[str] = set()
                        for m_py in re.finditer(r"([A-Za-z0-9_${}./_-]+\.(?:py|sh))\b", c_body):
                            py_base = posixpath.basename(m_py.group(1))
                            call_repo_scrs |= repo_scr_by_base.get(py_base, set())
                        if call_repo_scrs:
                            raw_sp_tks: list[str] = []
                            for tk_s in raw_body_c.replace('"', " ").split():
                                if m_eq := re.match(r"^(--?[A-Za-z0-9_-]+)=(.+)$", tk_s):
                                    raw_sp_tks.extend((m_eq.group(1), m_eq.group(2)))
                                else:
                                    raw_sp_tks.append(tk_s)
                            raw_tks_ep: list[str] = []
                            for tk_e in c_body.replace('"', " ").split():
                                if m_eq2 := re.match(r"^(--?[A-Za-z0-9_-]+)=(.+)$", tk_e):
                                    raw_tks_ep.extend((m_eq2.group(1), m_eq2.group(2)))
                                else:
                                    raw_tks_ep.append(tk_e)
                            has_bin_ep_out = any(
                                idx_b > 0
                                and raw_tks_ep[idx_b - 1]
                                in (
                                    "-o",
                                    "--out",
                                    "--output",
                                    "--out-dir",
                                    "--output-dir",
                                    "OUTPUT_FILE",
                                )
                                and (
                                    "BINARY_DIR" in tk_b
                                    or (
                                        idx_b < len(raw_sp_tks)
                                        and "BINARY_DIR" in raw_sp_tks[idx_b]
                                    )
                                )
                                for idx_b, tk_b in enumerate(raw_tks_ep)
                            )
                            unver_ep_out = any(
                                idx_u > 0
                                and raw_tks_ep[idx_u - 1]
                                in (
                                    "-o",
                                    "--out",
                                    "--output",
                                    "--out-dir",
                                    "--output-dir",
                                    "OUTPUT_FILE",
                                )
                                and "${" in tk_u
                                and "BINARY_DIR" not in tk_u
                                for idx_u, tk_u in enumerate(raw_tks_ep)
                            )
                            for idx_tk, ntk in enumerate(raw_tks_ep):
                                if (
                                    unver_ep_out
                                    or not ntk
                                    or "BINARY_DIR" in ntk
                                    or ntk.startswith("-")
                                ):
                                    continue
                                prev_opt = raw_tks_ep[idx_tk - 1] if idx_tk > 0 else ""
                                is_out_opt = prev_opt in (
                                    "-o",
                                    "--out",
                                    "--output",
                                    "--out-dir",
                                    "--output-dir",
                                    "OUTPUT_FILE",
                                )
                                nb = posixpath.basename(ntk)
                                if _NATIVE_PATH_RE.search(nb) and any(
                                    posixpath.basename(ud) == nb and not _is_verified_repo_gen(ud)
                                    for ud in used_repo_deps
                                ):
                                    unver_ep_out = True
                                    break
                                if is_out_opt or "/" in ntk:
                                    ntk_clean = ntk.lstrip("/") if not Path(ntk).exists() else ntk
                                    for base_d in (rroot, cm_ep_f.parent):
                                        cand_d = (
                                            Path(ntk_clean)
                                            if os.path.isabs(ntk_clean)
                                            else (base_d / ntk_clean)
                                        ).resolve()
                                        rel_d = (
                                            _norm_rel(cand_d, rroot) if cand_d.is_dir() else None
                                        )
                                        if (
                                            rel_d
                                            and rel_d != proj_rel_c
                                            and (
                                                is_out_opt
                                                or not any(
                                                    rs.startswith(f"{rel_d}/")
                                                    for rs in call_repo_scrs
                                                )
                                            )
                                        ):
                                            if any(
                                                ud.startswith(f"{rel_d}/")
                                                and not _is_verified_repo_gen(ud)
                                                for ud in used_repo_deps
                                            ):
                                                unver_ep_out = True
                                                break
                                    if unver_ep_out:
                                        break
                            if (
                                not (call_repo_scrs <= ver_gen_scrs) and not has_bin_ep_out
                            ) or unver_ep_out:
                                cm_rel = _norm_rel(cm_ep_f, rroot) or cm_ep_f.name
                                graph.incomplete_host_reason = (
                                    f"unverified_generated_input:{cm_rel}"
                                )
                                graph.dlopen_initializer_files.update(
                                    active_facts.generator_script_inputs
                                )
                                graph.dlopen_initializer_files.update(
                                    expand_py_generator_imports(call_repo_scrs, rroot)
                                )
                    else:
                        cf_raw_toks = raw_body_c.replace('"', " ").split()
                        cf_toks = c_body.replace('"', " ").split()
                        if len(cf_toks) >= 2 and len(cf_raw_toks) >= 2:
                            in_tk, out_tk = cf_toks[0], cf_toks[1]
                            out_base = posixpath.basename(out_tk)
                            is_bin_out = "BINARY_DIR" in cf_raw_toks[1] or "BINARY_DIR" in out_tk
                            if is_bin_out and _NATIVE_PATH_RE.search(posixpath.basename(in_tk)):
                                for base_in in (cm_ep_f.parent, rroot):
                                    cand_in = (
                                        Path(in_tk) if os.path.isabs(in_tk) else (base_in / in_tk)
                                    ).resolve()
                                    if (
                                        (rel_in := _norm_rel(cand_in, rroot))
                                        and cand_in.is_file()
                                        and not _is_test_repo_path(rel_in)
                                    ):
                                        bin_cfg_copies.append(rel_in)
                                        break
                            elif not is_bin_out and (
                                "${" in out_tk
                                or (
                                    _NATIVE_PATH_RE.search(out_base)
                                    and any(
                                        posixpath.basename(ud) == out_base
                                        and not _is_verified_repo_gen(ud)
                                        for ud in used_repo_deps
                                    )
                                )
                            ):
                                cm_rel = _norm_rel(cm_ep_f, rroot) or cm_ep_f.name
                                graph.incomplete_host_reason = (
                                    f"unverified_generated_input:{cm_rel}"
                                )
                    if graph.incomplete_host_reason:
                        break
            if graph.incomplete_host_reason:
                break
        if not graph.incomplete_host_reason and bin_cfg_copies and obj_gen_deps:
            for orel_bc, gbs_bc in obj_gen_deps.items():
                if orel_bc not in elf_facts_by_obj:
                    continue
                for gb_bc in gbs_bc:
                    if not gen_to_srcs.get(gb_bc) and ninja_manifest.generated_script_inputs.get(
                        gb_bc
                    ):
                        graph.incomplete_host_reason = f"unverified_generated_input:{gb_bc}"
                        break
                if graph.incomplete_host_reason:
                    break

    obj_decl_cubins: dict[str, set[str]] = {
        o_dc: cbs_dc
        for o_dc in elf_facts_by_obj
        if (
            cbs_dc := {
                f_dc
                for gb_g in _bfs_closure(
                    (o_dc, *obj_gen_deps.get(o_dc, ())),
                    lambda c_d: ninja_manifest.build_dep_graph.get(c_d, ()),
                )
                for f_dc in (
                    *gen_to_srcs.get(gb_g, ()),
                    *ninja_manifest.generated_script_inputs.get(gb_g, ()),
                    *(
                        _norm_rel(pb_p, rroot) or ""
                        for pb_p in ninja_manifest.prebuilt_by_output.get(gb_g, ())
                    ),
                )
                if f_dc.endswith((".cubin", ".cubin.tar.zst"))
            }
        )
    }
    for orel, gbs in obj_gen_deps.items():
        if orel not in elf_facts_by_obj:
            continue
        for gb in gbs:
            for f_cb in gen_to_srcs.get(gb, ()):
                if (
                    f_cb.endswith((".cubin", ".cubin.tar.zst"))
                    and not _is_test_repo_path(f_cb)
                    and (rroot / f_cb).is_file()
                ):
                    fp_cb_r = (rroot / f_cb).resolve()
                    if need_zst_proof:
                        _add_cubin_cand(f_cb, fp_cb_r)
                    elif f_cb not in seen_cb_rels:
                        seen_cb_rels.add(f_cb)
                        am_cb = (
                            frozenset(allowed_cubin_members[fp_cb_r])
                            if allowed_cubin_members.get(fp_cb_r)
                            else None
                        )
                        if fp_cb_r.name.endswith(".cubin"):
                            sha_to_cubin[hashlib.sha256(fp_cb_r.read_bytes()).digest()] = f_cb
                        parsed_cubins.extend(
                            _parse_cubin_batch([(f_cb, str(fp_cb_r), am_cb, None)], tc_dict)
                        )
            if nfiles := {
                f
                for f in gen_to_srcs.get(gb, ())
                if _NATIVE_PATH_RE.search(f)
                and not f.endswith((".cubin", ".cubin.tar.zst"))
                and not _is_test_repo_path(f)
            }:
                cur_ofs = graph.object_files.setdefault(orel, set())
                has_own_tu = any(_TU_SOURCE_RE.search(f_o) for f_o in cur_ofs)
                exec_nf = (
                    {f for f in nfiles if not _TU_SOURCE_RE.search(f)} if has_own_tu else nfiles
                )
                if exec_nf:
                    gnode = f"gen:{gb}"
                    graph.object_files.setdefault(gnode, set()).update(exec_nf)
                    gen_nodes_by_obj[orel].add(gnode)
                if has_own_tu or any(_TU_SOURCE_RE.search(gf_o) for gf_o in gbs):
                    graph.dlopen_initializer_files |= nfiles
                graph.known_files |= nfiles

    missing_nd_objs = [o for o in missing_nd_objs if o in elf_facts_by_obj]
    if missing_nd_objs:
        if ninja_deps_text is not None or has_nf:
            raise ValueError(
                f"Incomplete or stale Ninja dependency records in {bdir}: {missing_nd_objs[:5]}"
            )
        if not graph.incomplete_host_reason:
            graph.incomplete_host_reason = "missing_makefile_deps"

    so_disk_paths = {
        *(bdir / s_o for s_o in built_so_outs),
        *(
            bdir / a_t
            for ti_t in targets.values()
            if not _is_excluded_test_target(ti_t)
            for a_t in ti_t.artifacts
            if ".so" in posixpath.basename(a_t) and (bdir / a_t).is_file()
        ),
    }
    so_emb_shas, so_live_emb_kerns, so_covered_objs, trimmed_cov_objs = set(), set(), set(), set()
    all_prod_so_on_disk = False
    if so_disk_paths:
        for so_p_h in so_disk_paths:
            sh_s, kn_s = _scan_elf_embedded_cuda(so_p_h.read_bytes(), so_p_h.name, active_facts)
            so_emb_shas |= sh_s
            so_live_emb_kerns |= kn_s
            so_rel_k = _norm_build_key(str(so_p_h), bdir, bdir)
            so_covered_objs |= {
                li
                for li in ninja_manifest.link_inputs_by_output.get(so_rel_k, ())
                if li in elf_facts_by_obj
            }
            so_covered_objs |= {
                o_m for o_m in so_to_member_objs.get(so_p_h.name, ()) if o_m in elf_facts_by_obj
            }
        for ti_t in targets.values():
            if not _is_excluded_test_target(ti_t) and any(
                (bdir / a_t) in so_disk_paths for a_t in ti_t.artifacts
            ):
                so_covered_objs |= {o_t for o_t in ti_t.objects if o_t in elf_facts_by_obj}
        all_prod_so_on_disk = bool(targets) and all(
            any((bdir / a_t) in so_disk_paths for a_t in ti_p.artifacts)
            for ti_p in targets.values()
            if ti_p.target_type in ("SHARED_LIBRARY", "MODULE_LIBRARY")
            and not _is_excluded_test_target(ti_p)
            and any(".so" in posixpath.basename(a_p) for a_p in ti_p.artifacts)
        )
        if all_prod_so_on_disk:
            for ti_s in targets.values():
                if ti_s.target_type in (
                    "STATIC_LIBRARY",
                    "OBJECT_LIBRARY",
                ) and not _is_excluded_test_target(ti_s):
                    so_covered_objs |= {o_s for o_s in ti_s.objects if o_s in elf_facts_by_obj}
                    for a_s in ti_s.artifacts:
                        ar_pfx = f"{_norm_build_key(a_s, bdir, bdir)}("
                        so_covered_objs |= {
                            o_k for o_k in elf_facts_by_obj if o_k.startswith(ar_pfx)
                        }
        for o_cov in so_covered_objs:
            fc_o = elf_facts_by_obj[o_cov]
            if fc_o.embedded_cuda_shas and not (fc_o.embedded_cuda_shas <= so_emb_shas):
                fc_o.embedded_cuda_shas &= so_emb_shas
                trimmed_cov_objs.add(o_cov)
    host_emb_shas = so_emb_shas | {
        sh_h
        for o_k, f_h in elf_facts_by_obj.items()
        if o_k not in so_covered_objs
        for sh_h in f_h.embedded_cuda_shas
    }
    if deferred_cubins:
        emb_shas = frozenset(host_emb_shas)
        prov_z = (
            [(r_z, p_z, am_z, emb_shas) for r_z, p_z, am_z, _ in deferred_cubins]
            if emb_shas
            else []
        )
        zst_res = _parse_cubin_batch(prov_z, tc_dict) if prov_z else []
        parsed_cubins.extend(zst_res)
        if (
            not any(ck_z for _, ck_z, *_ in zst_res)
            and not (all_prod_so_on_disk if targets else bool(so_disk_paths))
            and not graph.incomplete_host_reason
        ):
            graph.incomplete_host_reason = f"unproven_cubin_ownership:{deferred_cubins[0][0]}"
    if trimmed_cov_objs:
        live_cb_kerns = {
            k_c
            for _, ck_c, ms_c in parsed_cubins
            if not ms_c or (set(ms_c) & so_emb_shas)
            for k_c in ck_c
        }
        for o_tr in trimmed_cov_objs:
            elf_facts_by_obj[o_tr].cuda_kernels &= live_cb_kerns | so_live_emb_kerns
    for r_c0, ck_c0, ms_c0 in parsed_cubins:
        sha_to_cubin.update(
            (sh_c0, r_c0) for sh_c0 in (ms_c0 if ck_c0 else ()) if sh_c0 not in sha_to_cubin
        )
    for orel_fb, f_fb in elf_facts_by_obj.items():
        if (
            f_fb.cuda_kernels
            and f_fb.embedded_cuda_shas
            and not orel_fb.startswith(("repo:", "ext:", "__unmapped_ar__:"))
        ):
            o_all_fb = graph.object_files.get(orel_fb, set()) | {
                gf
                for gn in gen_nodes_by_obj.get(orel_fb, ())
                for gf in graph.object_files.get(gn, ())
            }
            if not any(
                fx.endswith((".cu", ".cubin", ".cubin.tar.zst")) for fx in o_all_fb
            ) and not any(gx.endswith(".cu") for gx in obj_gen_deps.get(orel_fb, ())):
                decl_cbs_fb = obj_decl_cubins.get(orel_fb, set()) if obj_decl_cubins else None
                if all(
                    sh_x in sha_to_cubin
                    and (decl_cbs_fb is None or sha_to_cubin[sh_x] in decl_cbs_fb)
                    for sh_x in f_fb.embedded_cuda_shas
                ):
                    cb_rs = {sha_to_cubin[sh_x] for sh_x in f_fb.embedded_cuda_shas}
                    graph.object_files.setdefault(orel_fb, set()).update(cb_rs)
                    graph.known_files |= cb_rs
                else:
                    if not graph.incomplete_host_reason:
                        graph.incomplete_host_reason = f"unproven_cubin_ownership:{orel_fb}"
                    if need_zst_proof:
                        f_fb.cuda_kernels.clear()

    portal_map: dict[str, set[str]] = defaultdict(set)
    if graph.host_archs:
        for rel_r, ckernels, *_ in parsed_cubins:
            if (rroot / rel_r).resolve() in test_only_paths:
                continue
            if ckernels:
                oid = f"cubin:{rel_r}"
                graph.object_files[oid] = {rel_r}
                graph.known_files.add(rel_r)
                portal_map[oid].add(oid)
                for ks in ckernels:
                    proj_c = restore_symbol(ks, active_facts)
                    portal_map[f"cuda_kernel:{proj_c.raw}"].add(oid)
                    portal_map[f"cubin:{proj_c.raw}"].add(oid)
                    c_alias = {proj_c.clone_stripped, proj_c.repaired_mangled} - {proj_c.raw}
                    if "::" in proj_c.qualified_name:
                        c_alias.add(proj_c.qualified_name)
                    elif not ks.startswith(("_Z", "__Z")):
                        c_alias.update((proj_c.qualified_name, proj_c.leaf_name))
                    for ak in (k for k in c_alias if k):
                        portal_map[f"cuda_kernel_alias:{ak}"].add(oid)
                        portal_map[f"cubin:{ak}"].add(oid)

    exact_u: dict[str, set[str]] = defaultdict(set)
    repaired_u: dict[str, set[str]] = defaultdict(set)
    qual_u: dict[str, set[str]] = defaultdict(set)
    leaf_u: dict[str, set[str]] = defaultdict(set)
    non_comdat_u: dict[str, set[str]] = defaultdict(set)
    zti_children: dict[str, set[str]] = defaultdict(set)
    zti_obj_definers: dict[str, set[str]] = defaultdict(set)
    exc_ztis: set[str] = set()
    raw_zti_der: list[tuple[str, str, str]] = []
    ctor_u_by_cls: dict[str, set[str]] = defaultdict(set)
    dtor_u_by_cls: dict[str, set[str]] = defaultdict(set)

    for oid, facts in elf_facts_by_obj.items():
        graph.weak_hook_symbols |= facts.weak_hook_symbols
        exc_ztis |= facts.exception_typeinfos
        for zti in facts.defined_typeinfos:
            zti_obj_definers[zti].add(oid)
        for uzti in facts.undefined_symbols | facts.defined_typeinfos:
            if uzti.startswith("_ZTI"):
                qz = restore_symbol(uzti, active_facts).qualified_name
                z_leaf = qz.rsplit("::", 1)[-1] if qz else ""
                if z_leaf:
                    portal_map[f"zti_cls:{z_leaf}"].add(oid)
        for sym in facts.defined_symbols:
            if sym.startswith(active_facts.cxx_abi_prefixes):
                continue
            uid = f"{oid}#{sym}" if sym in facts.symbol_deps else oid
            if sym not in facts.comdat_symbols:
                non_comdat_u[sym].add(uid)
            proj = restore_symbol(sym, active_facts)
            exact_u[proj.raw].add(uid)
            portal_map[f"sym_exact:{proj.raw}"].add(uid)
            if proj.clone_stripped != proj.raw:
                portal_map[f"sym_exact:{proj.clone_stripped}"].add(uid)
            if proj.repaired_mangled not in (proj.raw, proj.clone_stripped):
                portal_map[f"sym_exact:{proj.repaired_mangled}"].add(uid)
            repaired_u[proj.clone_stripped].add(uid)
            repaired_u[proj.repaired_mangled].add(uid)
            is_ctor_sym = bool(re.search(r"C[123](?:E|B|I)", sym))
            if is_ctor_sym and proj.qualified_name:
                ctor_u_by_cls[proj.qualified_name].add(uid)
                cls_leaf = proj.qualified_name.rsplit("::", 1)[-1]
                if cls_leaf:
                    portal_map[f"sym_tail:{cls_leaf}::{cls_leaf}"].add(uid)
            if "N5torch6class_I" in sym and sym in facts.symbol_deps:
                m_tc = re.search(r"N5torch6class_I(N.+?E|\d+[A-Za-z_]\w*)E", sym)
                if m_tc:
                    tc_p = restore_symbol(f"_Z{m_tc.group(1)}", active_facts)
                    tc_leaf = (tc_p.qualified_name or tc_p.leaf_name).rsplit("::", 1)[-1]
                    if tc_leaf:
                        portal_map[f"tb_cls_init:{tc_leaf}"].add(uid)
            if "::" in proj.qualified_name:
                qual_u[proj.qualified_name].add(uid)
                q_pts = proj.qualified_name.split("::")
                if len(q_pts) >= 3:
                    portal_map[f"sym_tail:{'::'.join(q_pts[-2:])}"].add(uid)
                if not is_ctor_sym and len(q_pts) >= 2 and q_pts[-1] in ("C1", "C2", q_pts[-2]):
                    ctor_u_by_cls["::".join(q_pts[:-1])].add(uid)
                elif len(q_pts) >= 2 and (
                    q_pts[-1] in ("D0", "D1", "D2") or q_pts[-1] == f"~{q_pts[-2]}"
                ):
                    dtor_u_by_cls["::".join(q_pts[:-1])].add(uid)
            if proj.leaf_name:
                leaf_u[proj.leaf_name].add(uid)
            for ns in proj.lookup_keys():
                portal_map[f"sym:{ns}"].add(uid)
        all_syms_o = facts.defined_symbols | facts.undefined_symbols | facts.local_defined_symbols
        if any(
            tk in s_o
            for s_o in all_syms_o
            for tk in (
                "Library4_def",
                "Library5_impl",
                "parseSchema",
                "RegisterOperators",
                "WrapFunctionIntoRuntimeFunctor_",
            )
        ) or (
            any("TorchLibraryInit" in s_o or "TORCH_LIBRARY" in s_o for s_o in all_syms_o)
            and not any(
                "N5torch6class_" in s_o or "ClassType9addMethod" in s_o for s_o in all_syms_o
            )
        ):
            portal_map["torch_reg_obj"].add(oid)
        for lsym in facts.local_defined_symbols:
            if lsym.startswith(active_facts.cxx_abi_prefixes):
                continue
            luid = f"{oid}#{lsym}" if lsym in facts.symbol_deps else oid
            lproj = restore_symbol(lsym, active_facts)
            for lk_e in dict.fromkeys(
                k for k in (lproj.raw, lproj.clone_stripped, lproj.repaired_mangled) if k
            ):
                portal_map[f"sym_exact:{lk_e}"].add(luid)
            for lns in lproj.lookup_keys():
                portal_map[f"sym:{lns}"].add(luid)
        for ks in facts.cuda_kernels:
            proj_hk = restore_symbol(ks, active_facts)
            portal_map[f"cuda_kernel:{proj_hk.raw}"].add(oid)
            hk_alias = {proj_hk.clone_stripped, proj_hk.repaired_mangled} - {proj_hk.raw}
            if "::" in proj_hk.qualified_name:
                hk_alias.add(proj_hk.qualified_name)
            elif not ks.startswith(("_Z", "__Z")):
                hk_alias.update((proj_hk.qualified_name, proj_hk.leaf_name))
            for ak_h in (k for k in hk_alias if k):
                portal_map[f"cuda_kernel_alias:{ak_h}"].add(oid)
        for sak_ent in facts.cuda_stub_aliases:
            sak, _, sak_raw = sak_ent.partition("\t")
            if sak:
                portal_map[f"cuda_kernel_alias:{sak}"].add(f"{oid}#{sak_raw}" if sak_raw else oid)
        for rs in facts.registration_strings:
            if rs.startswith("__tb_py2cpp__:"):
                py_c, _, cpp_c = rs[len("__tb_py2cpp__:") :].partition("\t")
                if py_c and cpp_c:
                    portal_map[f"tb_py2cpp:{py_c}"].add(f"{oid}#{cpp_c}")
            elif rs.startswith("__tb_cpp_cls__:"):
                if cpp_only := rs[len("__tb_cpp_cls__:") :]:
                    portal_map["tb_cpp_cls"].add(f"{oid}#{cpp_only}")
            elif rs.startswith("__torch_op_qual__:"):
                if op_q := rs[len("__torch_op_qual__:") :]:
                    portal_map[f"torch_op_qual:{op_q}"].add(oid)
                    portal_map["torch_has_op_schema"].add(oid)
            elif rs.startswith("__torch_op_leaf__:"):
                if op_lf := rs[len("__torch_op_leaf__:") :]:
                    portal_map[f"torch_op_leaf:{op_lf}"].add(oid)
                    portal_map["torch_has_op_schema"].add(oid)
            else:
                portal_map[f"op_name:{rs}"].add(oid)
        if facts.typeinfo_edges:
            for dz, bz in facts.typeinfo_edges:
                zti_children[bz].add(dz)
                raw_zti_der.append((oid, dz, bz))
        else:
            raw_zti_der.extend((oid, "", bz) for bz in facts.typeinfo_bases)

    exc_ztis = _bfs_closure(exc_ztis, lambda z: zti_children.get(z, ()))
    ext_zti_pfxs = (
        "std::",
        "__cxxabiv1::",
        *(f"{ns}::" for ns in active_facts.external_namespaces),
    )
    base_zti_to_derived: dict[str, set[str]] = defaultdict(set)
    for oid, dz, bz in raw_zti_der:
        if (
            bz not in exc_ztis
            and dz not in exc_ztis
            and not restore_symbol(bz, active_facts).qualified_name.startswith(ext_zti_pfxs)
        ):
            base_zti_to_derived[bz].add(oid)

    res_cache: dict[str, tuple[str, ...]] = {}
    sym_hubs: dict[tuple[str, ...], str] = {}

    def _has_itanium_tmpl(mangled: str) -> bool:
        idx_m, n_m = 0, len(mangled)
        while idx_m < n_m:
            if mangled[idx_m].isdigit():
                j_m = idx_m
                while j_m < n_m and mangled[j_m].isdigit():
                    j_m += 1
                idx_m = j_m + int(mangled[idx_m:j_m])
            elif mangled[idx_m] == "I":
                return True
            else:
                idx_m += 1
        return False

    def _resolve_sym(usym: str) -> tuple[str, ...]:
        if (c := res_cache.get(usym)) is not None:
            return c
        proj = restore_symbol(usym, active_facts)
        if proj.qualified_name.startswith(("std::", "__gnu_cxx::", "__cxxabiv1::")) and not (
            _has_user_template_arg(proj, active_facts)
            or exact_u.get(proj.raw)
            or repaired_u.get(proj.clone_stripped)
        ):
            res_cache[usym] = ()
            return ()
        hits = exact_u.get(proj.raw) or repaired_u.get(proj.clone_stripped)
        hits = hits or repaired_u.get(proj.repaired_mangled)
        if (
            not hits
            and "::" in proj.qualified_name
            and not _has_itanium_tmpl(proj.repaired_mangled)
        ):
            hits = qual_u.get(proj.qualified_name)
        if not hits and proj.had_stub_wrapper:
            if lh := leaf_u.get(proj.leaf_name):
                hits = lh
        res = res_cache[usym] = tuple(sorted(hits)) if hits else ()
        return res

    def _hub(units: tuple[str, ...]) -> str:
        if (hid := sym_hubs.get(units)) is None:
            hid = sym_hubs[units] = f"<sym>#{len(sym_hubs)}"
            graph.object_forward_deps[hid] = set(units)
        return hid

    ldr_seeds: set[tuple[str, str]] = set()
    sym_callers: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for oid, facts in elf_facts_by_obj.items():
        for fn in set(facts.symbol_call_deps) | set(facts.symbol_deps):
            for cs in set(facts.symbol_call_deps.get(fn, ())) | set(facts.symbol_deps.get(fn, ())):
                cp = restore_symbol(cs, active_facts)
                if cp.raw in _DLSYM_LOADER_SYMS or cp.leaf_name in _DLSYM_LOADER_SYMS:
                    ldr_seeds.add((oid, fn))
                else:
                    sym_callers[cs].add((oid, fn))
        if any(
            restore_symbol(us, active_facts).raw in _DLSYM_LOADER_SYMS
            or restore_symbol(us, active_facts).leaf_name in _DLSYM_LOADER_SYMS
            for us in facts.unscoped_deps
        ):
            for fn in facts.defined_symbols:
                ldr_seeds.add((oid, fn))
    unit_syms: dict[str, list[str]] = defaultdict(list)
    for cs in sym_callers:
        for tu in _resolve_sym(cs):
            unit_syms[tu].append(cs)
    ldr_syms: set[str] = set()

    def _ldr_u(p: tuple[str, str]) -> Iterable[tuple[str, str]]:
        u = f"{p[0]}#{p[1]}" if p[1] in elf_facts_by_obj[p[0]].symbol_deps else p[0]
        for cs in unit_syms.get(u, ()):
            if cs not in ldr_syms:
                ldr_syms.add(cs)
                yield from sym_callers[cs]

    ldr_cap = _bfs_closure(ldr_seeds, _ldr_u)
    ldr_objs = {lo for lo, _ in ldr_cap}

    def _is_ldr(cs: str) -> bool:
        cp = restore_symbol(cs, active_facts)
        if cp.raw in _DLSYM_LOADER_SYMS or cp.leaf_name in _DLSYM_LOADER_SYMS:
            return True
        for tu in _resolve_sym(cs):
            b, sep, s = tu.partition("#")
            if (b, s) in ldr_cap if sep else (b in ldr_objs):
                return True
        return False

    all_u_keys = tuple(dict.fromkeys((*exact_u, *repaired_u)))

    def _expand_dlsym_lits(lits: Iterable[str]) -> list[str]:
        out_l: list[str] = []
        for lk in lits:
            if lk.startswith("__ro_pfx__:"):
                pfx = lk[11:]
                out_l.extend(
                    uk for uk in all_u_keys if uk.startswith(pfx) and uk not in _DLSYM_LOADER_SYMS
                )
            elif lk not in _DLSYM_LOADER_SYMS and (exact_u.get(lk) or repaired_u.get(lk)):
                out_l.append(lk)
        return out_l

    dlsym_lit_targets: dict[str, set[str]] = defaultdict(set)
    dlsym_any_callers: list[tuple[str, str, set[str]]] = []
    for oid, facts in elf_facts_by_obj.items():
        for fn in {f for o, f in ldr_cap if o == oid}:
            raw_lits_f = facts.symbol_str_literals.get(fn, set())
            exp_lits_f = _expand_dlsym_lits(raw_lits_f)
            for lit in exp_lits_f:
                facts.symbol_deps.setdefault(fn, set()).add(lit)
                facts.symbol_call_deps.setdefault(fn, set()).add(lit)
                facts.coalescible_refs.add(lit)
                dlsym_lit_targets[oid].add(lit)
            if fn not in facts.local_defined_symbols:
                so_lits = {posixpath.basename(s_l) for s_l in raw_lits_f if ".so" in s_l}
                dlsym_any_callers.append((oid, fn, so_lits))
        if facts.unscoped_str_literals and any(
            _is_ldr(u) for u in (facts.unscoped_deps | facts.undefined_symbols)
        ):
            for lit in _expand_dlsym_lits(facts.unscoped_str_literals):
                facts.unscoped_deps.add(lit)
                facts.coalescible_refs.add(lit)
                dlsym_lit_targets[oid].add(lit)
        init_or_py = facts.init_called_symbols | facts.py_called_symbols
        if facts.init_str_literals and any(
            _is_ldr(ic) or any(_is_ldr(sc) for sc in facts.symbol_call_deps.get(ic, ()))
            for ic in init_or_py
        ):
            for ilit in _expand_dlsym_lits(facts.init_str_literals):
                facts.init_called_symbols.add(ilit)
                dlsym_lit_targets[oid].add(ilit)
        for ic_sym in list(init_or_py):
            if _is_ldr(ic_sym) or any(
                _is_ldr(sub_c) for sub_c in facts.symbol_call_deps.get(ic_sym, ())
            ):
                for fn_init in [
                    f_i
                    for f_i in (init_or_py & (facts.local_defined_symbols | facts.defined_symbols))
                    if ic_sym in facts.symbol_call_deps.get(f_i, ()) or ic_sym == f_i
                ]:
                    for ilit_s in _expand_dlsym_lits(facts.symbol_str_literals.get(fn_init, ())):
                        facts.init_called_symbols.add(ilit_s)
                        dlsym_lit_targets[oid].add(ilit_s)
        for gs in list(facts.defined_symbols | facts.local_defined_symbols):
            if gs in facts.symbol_deps:
                loc_rch = _bfs_closure(
                    facts.local_call_deps.get(gs, ()),
                    lambda lc: (
                        facts.local_call_deps.get(lc, ())
                        if lc in facts.local_defined_symbols
                        else ()
                    ),
                )
                for ls_d in loc_rch & facts.local_defined_symbols:
                    for dl_t in dlsym_lit_targets.get(oid, ()):
                        if dl_t in facts.symbol_deps.get(ls_d, ()):
                            facts.symbol_deps.setdefault(gs, set()).add(dl_t)
                            facts.symbol_call_deps.setdefault(gs, set()).add(dl_t)

    hdr_cache: dict[str, Optional[tuple[bytes, tuple[bytes, ...]]]] = {}

    def _hdr_has_ident(hrel: str, ib: bytes) -> bool:
        if hrel not in hdr_cache:
            hp = rroot / hrel
            try:
                rb = hp.read_bytes() if hp.is_file() else None
            except OSError:
                rb = None
            rb_nc = re.sub(rb"//[^\n]*|/\*.*?\*/", b" ", rb, flags=re.S) if rb is not None else None
            frags = (
                (m.group(1) or m.group(2) for m in _PASTE_FRAG_RE.finditer(rb_nc))
                if rb_nc is not None and b"##" in rb_nc
                else ()
            )
            hdr_cache[hrel] = (
                None
                if rb_nc is None
                else (rb_nc, tuple(dict.fromkeys(f for f in frags if f and len(f) >= 2)))
            )
        if (hc := hdr_cache[hrel]) is None:
            return True
        if ib in hc[0] and b"{" in hc[0]:
            if (
                re.search(
                    rb"\b" + re.escape(ib) + rb"\s*(?:<[^;{}]*>)?\s*\([^;{}]*\)[^{};]*\{", hc[0]
                )
                or re.search(
                    rb"#\s*define\b(?:\\\r?\n|[^\n])*" + re.escape(ib) + rb"(?:\\\r?\n|[^\n])*\{",
                    hc[0],
                )
                or re.search(rb"\b(?:class|struct)\s+" + re.escape(ib) + rb"\b[^{;]*\{", hc[0])
            ):
                return True
        return any(fr in ib for fr in hc[1])

    hdr_exts = (".h", ".hh", ".hpp", ".hxx", ".cuh")
    hdr_to_poly: dict[str, set[str]] = defaultdict(set)

    def _obj_zti_adj(do: str) -> list[str]:
        ztis = [cz for cz in elf_facts_by_obj[do].defined_typeinfos if cz not in exc_ztis]
        return [go for cz in ztis for go in base_zti_to_derived.get(cz, ())]

    obj_to_own_sos: dict[str, set[str]] = defaultdict(set)
    for _sb_k, _mos_v in so_to_member_objs.items():
        for _mo in _mos_v:
            obj_to_own_sos[_mo].add(_sb_k)
    obj_to_fwd_scope: dict[str, set[str]] = {}
    for _mo, _osbs in obj_to_own_sos.items():
        obj_to_fwd_scope[_mo] = set().union(*(so_to_dlopen_objs[s] for s in _osbs))

    for cls_q, c_uids in ctor_u_by_cls.items():
        if d_uids := dtor_u_by_cls.get(cls_q):
            for c_u in c_uids:
                c_sc = obj_to_fwd_scope.get(c_u.split("#", 1)[0])
                for d_u in d_uids:
                    if d_u != c_u and (c_sc is None or d_u.split("#", 1)[0] in c_sc):
                        graph.object_forward_deps.setdefault(c_u, set()).add(d_u)

    for bz, dobjs in base_zti_to_derived.items():
        if bz in zti_children:
            sub_z = _bfs_closure(
                zti_children[bz],
                lambda z: [c for c in zti_children.get(z, ()) if c not in exc_ztis],
            )
            all_d = set(dobjs) | {go for cz in sub_z for go in base_zti_to_derived.get(cz, ())}
        else:
            all_d = _bfs_closure(dobjs, _obj_zti_adj)
        bdefs, chdrs = zti_obj_definers.get(bz, set()), None
        for ao in bdefs or all_d:
            if hs := {f for f in graph.object_files.get(ao, ()) if f.endswith(hdr_exts)}:
                chdrs = hs if chdrs is None else (chdrs & hs)
        for do in all_d:
            for bo in bdefs:
                b_sc = obj_to_fwd_scope.get(bo)
                if bo != do and (b_sc is None or do in b_sc):
                    graph.object_forward_deps.setdefault(bo, set()).add(do)
        if chdrs:
            if bz.startswith("_ZTI") and len(bz) > 4:
                if zl := restore_symbol(f"_Z{bz[4:]}", active_facts).leaf_name:
                    chdrs = {h for h in chdrs if _hdr_has_ident(h, zl.encode("utf-8", "ignore"))}
            for h in chdrs:
                hdr_to_poly[h] |= all_d

    poly_hubs: dict[str, str] = {}
    for hdr, ds in hdr_to_poly.items():
        if len(ds) > 2 and not obj_to_fwd_scope:
            graph.object_forward_deps[poly_hubs.setdefault(hdr, f"<poly>#{len(poly_hubs)}")] = set(
                ds
            )

    chdr_cache: dict[tuple[str, tuple[str, ...]], Optional[str]] = {}
    chdr_raw: list[tuple[str, tuple[str, ...], set[str]]] = []
    dlsym_hubs: dict[tuple[str, ...], str] = {}

    raw_wh_syms: set[str] = set()
    for oid_w, facts_w in elf_facts_by_obj.items():
        raw_wh_syms |= (
            facts_w.defined_symbols - facts_w.comdat_symbols
        ) & facts_w.weak_hook_symbols
        w_scope = obj_to_fwd_scope.get(oid_w)
        for ws in facts_w.weak_undefined_symbols:
            wu_raw = _resolve_sym(ws)
            wu_l = (
                tuple(u for u in wu_raw if u.split("#", 1)[0] in w_scope)
                if w_scope is not None
                else wu_raw
            )
            nc_l = (
                tuple(u for u in non_comdat_u.get(ws, ()) if u.split("#", 1)[0] in w_scope)
                if w_scope is not None
                else non_comdat_u.get(ws, ())
            )
            is_cd = bool(wu_l) and not nc_l
            for wu in wu_l if is_cd else ():
                wb, sep, s = wu.partition("#")
                wbf = elf_facts_by_obj.get(wb)
                if wbf is None or (
                    (s if sep else ws) not in wbf.comdat_symbols and ws not in wbf.comdat_symbols
                ):
                    is_cd = False
                    break
            if not is_cd:
                raw_wh_syms.add(ws)
                wp = restore_symbol(ws, active_facts)
                graph.weak_hook_symbols.update(
                    x for x in (ws, wp.qualified_name, wp.leaf_name) if x
                )
    weak_provider_veto_files: set[str] = set()
    uncertain_wh_syms: set[str] = set()
    if raw_wh_syms:
        wh_raw_match = {
            x
            for ws in raw_wh_syms
            for wp in (restore_symbol(ws, active_facts),)
            for x in (ws, wp.clone_stripped, wp.repaired_mangled)
            if x
        }
        wh_qual_match = {
            wp.qualified_name
            for ws in raw_wh_syms
            if (wp := restore_symbol(ws, active_facts)).qualified_name
        }
        non_prod_oids = {
            o_np
            for tid_np, ti_np in targets.items()
            if ti_np.target_type in ("EXECUTABLE", "UTILITY")
            or (
                so_to_member_objs
                and ti_np.target_type == "STATIC_LIBRARY"
                and tid_np not in linked_static_tids
            )
            for o_np in (
                target_direct_objs.get(tid_np, set())
                | {ok_np for ok_np, mt_np in obj_to_target.items() if mt_np == tid_np}
            )
        } - set(elf_facts_by_obj)
        cand_provs: list[tuple[str, ElfObjectFacts, set[str], bool]] = [
            (
                po,
                pf,
                pre_prune_files.get(po, set()),
                po not in elf_facts_by_obj or po.startswith(("repo:", "ext:")),
            )
            for po, pf in pre_prune_facts.items()
            if po not in non_prod_oids
        ]
        for oid_a, af_a, rel_a, fp_a in raw_same_ars:
            if oid_a not in pre_prune_facts and Path(fp_a).resolve() not in test_only_paths:
                cand_provs.append((oid_a, af_a, {rel_a} if rel_a else set(), True))
        for tid_st in (
            linked_static_tids
            if so_to_member_objs
            else [
                t_k
                for t_k, ti_k in targets.items()
                if ti_k.target_type == "STATIC_LIBRARY" and not _is_excluded_test_target(ti_k)
            ]
        ):
            if (ti_st := targets.get(tid_st)) and ti_st.target_type == "STATIC_LIBRARY":
                st_defs = set().union(
                    *(
                        pre_prune_facts[o_s].defined_symbols
                        for o_s in target_direct_objs.get(tid_st, ())
                        if o_s in pre_prune_facts
                    ),
                    set(),
                )
                for ar_p in (
                    bdir / a for a in ti_st.artifacts if a.endswith(".a") and (bdir / a).is_file()
                ):
                    for m_nm, m_mv in iter_ar_members(ar_p.read_bytes()):
                        if (
                            m_nm.endswith((".o", ".obj"))
                            and (mf_st := parse_elf_bytes(m_mv, m_nm, active_facts)) is not None
                            and (mf_st.defined_symbols - st_defs)
                        ):
                            cand_provs.append((f"ar:{ar_p.name}({m_nm})", mf_st, set(), True))
        for p_oid, p_facts, p_files, is_dormant in cand_provs:
            for dsym in p_facts.defined_symbols - p_facts.comdat_symbols:
                dp = restore_symbol(dsym, active_facts)
                if (
                    dsym in wh_raw_match
                    or dp.clone_stripped in wh_raw_match
                    or dp.repaired_mangled in wh_raw_match
                    or (dp.qualified_name and dp.qualified_name in wh_qual_match)
                ):
                    p_all_f = {
                        f
                        for f in (
                            *p_files,
                            *(
                                f_g
                                for gn in gen_nodes_by_obj.get(p_oid, ())
                                for f_g in graph.object_files.get(gn, ())
                            ),
                            *(
                                f_r
                                for ro in rl_objs.get(p_oid, ())
                                for f_r in pre_prune_files.get(ro, ())
                            ),
                        )
                        if f and f != "__unmapped_archive__" and not _is_test_repo_path(f)
                    }
                    weak_provider_veto_files |= p_all_f
                    if (
                        not is_dormant
                        and p_oid in elf_facts_by_obj
                        and p_oid not in ninja_parsed.valid_objs
                        and p_oid not in ninja_manifest.record_less_inputs
                        and not graph.incomplete_host_reason
                    ):
                        graph.incomplete_host_reason = f"unverified_weak_provider:{p_oid}"
                    if (
                        is_dormant
                        or not p_all_f
                        or "__unmapped_archive__" in p_files
                        or (
                            so_to_member_objs
                            and any(
                                p_oid not in mos
                                and any(
                                    (
                                        elf_facts_by_obj[mo].weak_undefined_symbols
                                        | (
                                            (
                                                elf_facts_by_obj[mo].defined_symbols
                                                - elf_facts_by_obj[mo].comdat_symbols
                                            )
                                            & elf_facts_by_obj[mo].weak_hook_symbols
                                        )
                                    )
                                    & {dsym, dp.clone_stripped, dp.repaired_mangled}
                                    for mo in mos
                                    if mo in elf_facts_by_obj
                                )
                                for mos in so_to_member_objs.values()
                            )
                        )
                    ):
                        uncertain_wh_syms.update(
                            x for x in (dsym, dp.clone_stripped, dp.repaired_mangled) if x
                        )
                        uncertain_wh_syms.update(
                            ws
                            for ws in raw_wh_syms
                            if (wp := restore_symbol(ws, active_facts)).qualified_name
                            and wp.qualified_name == dp.qualified_name
                        )

    def _comdat_unit(usym: str, units: tuple[str, ...]) -> Optional[str]:
        ckey = (usym, units)
        if ckey in chdr_cache:
            return chdr_cache[ckey]
        if usym in graph.weak_hook_symbols or non_comdat_u.get(usym):
            chdr_cache[ckey] = None
            return None
        bobjs, leafless, callees, cd_sigs = [], set(), set(), []
        proj = restore_symbol(usym, active_facts)
        ext_ns_pfxs = (
            "std::",
            "__gnu_cxx::",
            "__cxxabiv1::",
            *(f"{ns}::" for ns in active_facts.external_namespaces),
        )
        is_std = (
            proj.qualified_name == "std"
            or proj.raw.startswith("_ZSt")
            or proj.qualified_name.startswith(ext_ns_pfxs)
        )
        std_has_user = is_std and _has_user_template_arg(proj, active_facts)
        for u in units:
            bo, sep, sp = u.partition("#")
            bf = elf_facts_by_obj.get(bo)
            in_cd = bf is not None and (
                usym in bf.comdat_symbols or (bool(sep) and sp in bf.comdat_symbols)
            )
            if (
                not in_cd
                or bf is None
                or usym in bf.comdat_tu_local_syms
                or (bool(sep) and sp in bf.comdat_tu_local_syms)
            ):
                chdr_cache[ckey] = None
                return None
            if not sep:
                leafless.add(bo)
                if not (is_std and not std_has_user):
                    callees |= bf.undefined_symbols | bf.coalescible_refs
                cd_sigs.append(bf.comdat_fn_sigs.get(usym))
            else:
                callees |= bf.symbol_deps.get(sp, set())
                cd_sigs.append(bf.comdat_fn_sigs.get(sp) or bf.comdat_fn_sigs.get(usym))
            if bo not in bobjs:
                bobjs.append(bo)
        identical_code = None not in cd_sigs and len(set(cd_sigs)) == 1
        if len(bobjs) < 2 or (not identical_code and obj_to_fwd_scope):
            chdr_cache[ckey] = None
            return None
        leaf_b = proj.leaf_name.encode("utf-8", "ignore") if proj.leaf_name else b""
        synthesized = "." in proj.clone_stripped and not proj.clone_stripped.startswith(
            ("_Z", "__Z")
        )
        hfiles: set[str] = set()
        for b in () if synthesized else bobjs:
            b_all = graph.object_files.get(b, set())
            g_files = {
                f for gn in gen_nodes_by_obj.get(b, ()) for f in graph.object_files.get(gn, ())
            }
            if is_std and not std_has_user:
                hfiles |= g_files
            elif (
                b in leafless
                or b.startswith("repo:")
                or not identical_code
                or (is_std and proj.has_internal_linkage)
            ):
                hfiles |= b_all | g_files
            else:
                hdr_c = {f for f in b_all if not _TU_SOURCE_RE.search(f)} | g_files
                hfiles |= (
                    hdr_c
                    if (
                        hdr_c
                        and (is_std or not leaf_b or any(_hdr_has_ident(h, leaf_b) for h in hdr_c))
                    )
                    else (b_all | g_files)
                )
        cid = chdr_cache[ckey] = f"comdat_hdr:{len(chdr_raw)}"
        cid_fwd: set[str] = set()
        for bo in bobjs:
            if bo in obj_to_fwd_scope:
                cid_fwd |= obj_to_fwd_scope[bo]
            if bo in dlsym_lit_targets:
                dlsym_lit_targets[cid] |= dlsym_lit_targets[bo]
        if cid_fwd:
            obj_to_fwd_scope[cid] = cid_fwd
        graph.object_files[cid] = hfiles
        chdr_raw.append(
            (cid, () if (synthesized or (is_std and not std_has_user)) else tuple(bobjs), callees)
        )
        return cid

    shared_lib_objs = {
        o_sh
        for tid_sh, ti_sh in targets.items()
        if ti_sh.target_type == "SHARED_LIBRARY" and not _is_excluded_test_target(ti_sh)
        for o_sh in (tgt_mobjs_cache[tid_sh][0] if tid_sh in tgt_mobjs_cache else ti_sh.objects)
    }
    mod_only_objs = {
        o_md
        for tid_md, ti_md in targets.items()
        if ti_md.target_type == "MODULE_LIBRARY" and not _is_excluded_test_target(ti_md)
        for o_md in (tgt_mobjs_cache[tid_md][0] if tid_md in tgt_mobjs_cache else ti_md.objects)
        if o_md not in shared_lib_objs
    }
    linked_so_tids, order_only_so_tids = set(), set()
    for ci_so in targets.values():
        if not _is_excluded_test_target(ci_so):
            for d_so in ci_so.dependencies:
                if (di_so := targets.get(d_so)) and di_so.target_type == "SHARED_LIBRARY":
                    (linked_so_tids if _is_link_edge(ci_so, di_so) else order_only_so_tids).add(
                        d_so
                    )
    oo_only = order_only_so_tids - linked_so_tids
    non_oo_sh = {
        o
        for t_k, ti_k in targets.items()
        if ti_k.target_type == "SHARED_LIBRARY"
        and t_k not in oo_only
        and not _is_excluded_test_target(ti_k)
        for o in (tgt_mobjs_cache[t_k][0] if t_k in tgt_mobjs_cache else ti_k.objects)
    }
    isolated_so_objs = mod_only_objs | {
        o_oo
        for tid_oo in oo_only
        for o_oo in (
            tgt_mobjs_cache[tid_oo][0] if tid_oo in tgt_mobjs_cache else targets[tid_oo].objects
        )
        if o_oo not in non_oo_sh
    }

    co_load_scope: dict[str, set[str]] = {}
    for _dos_l in so_to_dlopen_objs.values():
        for _do_l in _dos_l:
            co_load_scope.setdefault(_do_l, set()).update(_dos_l)

    def _add_edges(
        tset: set[str], c_obj: str, c_unit: str, c_facts: ElfObjectFacts, csym: str
    ) -> None:
        if csym.startswith(active_facts.cxx_abi_prefixes):
            return
        raw_all_units = _resolve_sym(csym)
        is_dlsym_edge = csym in dlsym_lit_targets.get(c_obj, ())
        c_fscope = None if is_dlsym_edge else obj_to_fwd_scope.get(c_obj)
        c_lscope = None if is_dlsym_edge else co_load_scope.get(c_obj)
        all_units = (
            tuple(
                u
                for u in raw_all_units
                if (c_lscope is None or u.split("#", 1)[0] in c_lscope)
                and (
                    not isolated_so_objs
                    or (
                        u.split("#", 1)[0] not in isolated_so_objs and c_obj not in isolated_so_objs
                    )
                    or u.split("#", 1)[0] == c_obj
                    or (c_fscope is not None and u.split("#", 1)[0] in c_fscope)
                )
            )
            if not is_dlsym_edge
            else raw_all_units
        )
        units = (
            tuple(u for u in raw_all_units if u.split("#", 1)[0] in c_fscope)
            if (raw_all_units and c_fscope is not None)
            else raw_all_units
        )
        if is_dlsym_edge and units:
            dkey = tuple(sorted(units))
            if (dh := dlsym_hubs.get(dkey)) is None:
                dh = dlsym_hubs[dkey] = f"<dlsym>#{len(dlsym_hubs)}"
                graph.object_forward_deps[dh] = set(units)
            tset.add(dh)
            return
        if len(all_units) > 1:
            if (cu_all := _comdat_unit(csym, all_units)) is not None:
                tset.add(cu_all)
                tset.update(
                    u
                    for u in non_comdat_u.get(csym, ())
                    if (c_fscope is None or u.split("#", 1)[0] in c_fscope)
                    and u != c_unit
                    and u.split("#", 1)[0] != c_obj
                )
                return
            if any(
                (ef_u := elf_facts_by_obj.get(u_a.split("#", 1)[0])) is not None
                and csym in ef_u.comdat_symbols
                for u_a in all_units
            ):
                tset.add(_hub(all_units))
                return
        if len(units) > 1:
            cu = _comdat_unit(csym, units)
            tset.add(cu if cu is not None else _hub(units))
            tset.update(
                u
                for u in non_comdat_u.get(csym, ())
                if (c_fscope is None or u.split("#", 1)[0] in c_fscope)
                and u != c_unit
                and u.split("#", 1)[0] != c_obj
            )
        elif csym in c_facts.defined_symbols and csym not in graph.weak_hook_symbols:
            if (su := (f"{c_obj}#{csym}" if csym in c_facts.symbol_deps else c_obj)) != c_unit:
                tset.add(su)
        elif len(units) == 1 and units[0] != c_unit:
            tset.add(units[0])
        if csym in base_zti_to_derived:
            tset.update(
                d
                for d in base_zti_to_derived[csym]
                if d != c_obj and (c_fscope is None or d in c_fscope)
            )

    all_poly_typeinfos: set[str] = {
        *(
            s_zt[4:]
            for f_zt in elf_facts_by_obj.values()
            for s_zt in (
                *f_zt.defined_data_symbols,
                *f_zt.undefined_symbols,
                *f_zt.local_defined_symbols,
                *(r_zt for rs_zt in f_zt.data_obj_refs.values() for r_zt in rs_zt),
                *(r_sd for rs_sd in f_zt.symbol_deps.values() for r_sd in rs_sd),
            )
            if s_zt.startswith("_ZTV")
        ),
        *(k_bz[4:] for k_bz in base_zti_to_derived if k_bz.startswith("_ZTI")),
    }
    all_def_ztis = {
        s_zi[4:]
        for f_zi in elf_facts_by_obj.values()
        for s_zi in (*f_zi.defined_data_symbols, *f_zi.local_defined_symbols)
        if s_zi.startswith("_ZTI")
    }
    has_no_rtti_ztv = any(
        s_zv.startswith("_ZTV")
        and not s_zv.startswith("_ZTVN10__cxxabiv1")
        and s_zv[4:] not in all_def_ztis
        for f_zv in elf_facts_by_obj.values()
        for s_zv in (*f_zv.defined_data_symbols, *f_zv.local_defined_symbols)
    )
    wptr_globals: set[str] = set()
    for f_x in elf_facts_by_obj.values():
        for vp_k in [
            s_vp for s_vp in f_x.unresolved_indirect_syms if s_vp.startswith("__vptr_cls__:")
        ]:
            f_x.unresolved_indirect_syms.discard(vp_k)
            _, fn_vp, cls_vp = vp_k.split(":", 2)
            if cls_vp in all_poly_typeinfos and not has_no_rtti_ztv:
                f_x.unresolved_indirect_syms.discard(fn_vp)
                f_x.global_indirect_syms.discard(fn_vp)
                f_x.symbol_deps.setdefault(fn_vp, set()).update((f"_ZTI{cls_vp}", f"_ZTV{cls_vp}"))
        for wp_k in [s_wp for s_wp in f_x.unresolved_indirect_syms if s_wp.startswith("__wptr__:")]:
            f_x.unresolved_indirect_syms.discard(wp_k)
            wptr_globals.add(wp_k[9:])

    for oid, facts in elf_facts_by_obj.items():
        shared = set(gen_nodes_by_obj.get(oid, ())) | rl_objs.get(oid, set())
        o_fscope = obj_to_fwd_scope.get(oid)
        for inc in graph.object_files.get(oid, set()) & set(hdr_to_poly):
            ds = (
                {d for d in hdr_to_poly[inc] if d in o_fscope}
                if o_fscope is not None
                else hdr_to_poly[inc]
            )
            if (ph := poly_hubs.get(inc)) is not None and oid not in ds:
                shared.add(ph)
            else:
                shared.update(d for d in ds if d != oid)
        for us in facts.unscoped_deps:
            _add_edges(shared, oid, oid, facts, us)
        hid = f"{oid}#<shared>" if shared else None
        if hid:
            graph.object_forward_deps[hid] = shared
        g_nodes_o = gen_nodes_by_obj.get(oid, set())
        for sym in facts.defined_symbols | facts.local_defined_symbols:
            if sym in facts.symbol_deps:
                uid = f"{oid}#{sym}"
                uf = graph.object_forward_deps.setdefault(uid, set())
                if hid:
                    uf.add(hid)
                if g_nodes_o:
                    uf |= g_nodes_o
                for cs in facts.symbol_deps[sym]:
                    _add_edges(uf, oid, uid, facts, cs)
        fwd = graph.object_forward_deps.setdefault(oid, set())
        if hid:
            fwd.add(hid)
        if g_nodes_o:
            fwd |= g_nodes_o
        for us in facts.undefined_symbols | facts.coalescible_refs:
            _add_edges(fwd, oid, oid, facts, us)
    if dlsym_any_callers:
        all_c_abi_objs = tuple(
            sorted(
                o_d
                for o_d, f_d in elf_facts_by_obj.items()
                if any(not ds_c.startswith("_Z") for ds_c in f_d.defined_symbols)
            )
        )
        all_def_objs = tuple(
            sorted(o_d for o_d, f_d in elf_facts_by_obj.items() if f_d.defined_symbols)
        )
        for oid_dl, fn_dl, so_lits_dl in dlsym_any_callers:
            so_cands = (
                tuple(
                    sorted(
                        o_m
                        for sb_m in so_lits_dl
                        for o_m in portal_map.get(f"so:{sb_m}", ())
                        if o_m != oid_dl
                    )
                )
                if so_lits_dl
                else ()
            )
            c_units = so_cands or tuple(
                o_x for o_x in (all_c_abi_objs or all_def_objs) if o_x != oid_dl
            )
            if c_units:
                if (dh_a := dlsym_hubs.get(c_units)) is None:
                    dh_a = dlsym_hubs[c_units] = f"<dlsym>#{len(dlsym_hubs)}"
                    graph.object_forward_deps[dh_a] = set(c_units)
                graph.object_forward_deps.setdefault(f"{oid_dl}#{fn_dl}", set()).add(dh_a)
                graph.object_forward_deps.setdefault(oid_dl, set()).add(dh_a)

    ci = 0
    while ci < len(chdr_raw):
        cid, cbobjs, rcallees = chdr_raw[ci]
        ci += 1
        cf = graph.object_forward_deps.setdefault(cid, set())
        for bo_c in cbobjs:
            if f"{bo_c}#<shared>" in graph.object_forward_deps:
                cf.add(f"{bo_c}#<shared>")
        ef = ElfObjectFacts(object_id=cid)
        for cs in rcallees:
            _add_edges(cf, cid, cid, ef, cs)
        cf.discard(cid)

    dl_init_objs, dl_q, dl_vis_u, dl_vis_s = set(), deque(), set(), {}
    dl_vis_pairs: set[tuple[str, bool, int]] = set()

    def _dl_unit_edges(
        bf: ElfObjectFacts, obj_nm: str, sp: str, sep: str, inc_addr: bool, chk_ind: int = 2
    ) -> tuple[set[str], set[str], set[str]]:
        ind_set = (
            bf.unresolved_indirect_syms
            if chk_ind >= 2
            else (bf.global_indirect_syms if chk_ind == 1 else set())
        )
        if (
            chk_ind > 0
            and (sp in ind_set if sep else bool(ind_set))
            and not graph.incomplete_host_reason
        ):
            graph.incomplete_host_reason = f"unresolved_init_helper_indirect:{obj_nm}#{sp}"
        addr_s = (
            set(bf.symbol_deps.get(sp, ()))
            if sep
            else (bf.unscoped_deps | {c for s in bf.symbol_deps.values() for c in s})
        )
        calls = (
            set(bf.symbol_call_deps.get(sp, ()))
            if sep
            else (bf.unscoped_deps | {c for s in bf.symbol_call_deps.values() for c in s})
        )
        return addr_s, calls, (addr_s - calls if inc_addr else set())

    def _enq_exec_sym(
        rsym: str, *, include_addr_deps: bool = False, check_indirect: int = 2
    ) -> bool:
        vkey = (rsym, include_addr_deps, check_indirect)
        if (c := dl_vis_s.get(vkey)) is not None:
            return c
        stk, rhit = deque([rsym]), False
        while stk:
            sn = stk.popleft()
            skey = (sn, include_addr_deps, check_indirect)
            if skey in dl_vis_s:
                if sn == rsym:
                    rhit = dl_vis_s[skey]
                continue
            if _is_framework_or_abi_sym(sn, active_facts) or not (ru_list := _resolve_sym(sn)):
                dl_vis_s[skey] = False
                continue
            dl_vis_s[skey] = True
            if sn == rsym:
                rhit = True
            if len(ru_list) > 1 and (cu := _comdat_unit(sn, ru_list)) is not None:
                if (cu, include_addr_deps, check_indirect) not in dl_vis_pairs:
                    dl_vis_pairs.add((cu, include_addr_deps, check_indirect))
                    dl_vis_u.add(cu)
                    for ru in ru_list:
                        dl_q.append((ru, include_addr_deps, check_indirect))
                continue
            for ru in ru_list:
                if (ru, include_addr_deps, check_indirect) not in dl_vis_pairs:
                    dl_vis_pairs.add((ru, include_addr_deps, check_indirect))
                    dl_vis_u.add(ru)
                    dl_q.append((ru, include_addr_deps, check_indirect))
        return rhit

    data_def_objs: dict[str, set[str]] = defaultdict(set)
    data_refs_all: dict[str, set[str]] = defaultdict(set)
    for oid_d, f_d in elf_facts_by_obj.items():
        for dsym in f_d.defined_data_symbols:
            data_def_objs[dsym].add(oid_d)
        for rk, rv in f_d.data_obj_refs.items():
            if rk in f_d.defined_data_symbols:
                data_refs_all[rk] |= rv

    unresolved_got_init_objs: list[str] = []

    def _record_dl_data_sym(ds: str, *, check_indirect: int = 2, src_oid: str = "") -> None:
        if check_indirect > 0 and ds in wptr_globals:
            for do_w in data_def_objs.get(ds, ()):
                dl_init_objs.add(do_w)
                if not src_oid or src_oid != do_w:
                    unresolved_got_init_objs.append(src_oid or do_w)
                    wf_d = elf_facts_by_obj[do_w]
                    for w_dep in (
                        *wf_d.undefined_symbols,
                        *(s_wd for dv_w in wf_d.symbol_deps.values() for s_wd in dv_w),
                    ):
                        if not _is_framework_or_abi_sym(w_dep, active_facts):
                            _enq_exec_sym(w_dep, include_addr_deps=True, check_indirect=1)
        for d_cur in _bfs_closure((ds,), lambda d_k: data_refs_all.get(d_k, ())):
            d_units = _resolve_sym(d_cur)
            if d_cur not in data_def_objs and d_units:
                _enq_exec_sym(d_cur, include_addr_deps=True, check_indirect=check_indirect)
            if len(d_units) > 1 and (cu_d := _comdat_unit(d_cur, d_units)) is not None:
                dl_vis_u.add(cu_d)
            elif d_units:
                dl_init_objs.update(du.split("#", 1)[0] for du in d_units)
            else:
                dl_init_objs.update(data_def_objs.get(d_cur, ()))
            for do_c in data_def_objs.get(d_cur, ()):
                if (df_c := elf_facts_by_obj.get(do_c)) is not None:
                    for sub_ds in df_c.symbol_deps.get(d_cur, ()):
                        if sub_ds not in data_def_objs and not _is_framework_or_abi_sym(
                            sub_ds, active_facts
                        ):
                            _enq_exec_sym(
                                sub_ds, include_addr_deps=True, check_indirect=check_indirect
                            )

    def _retain_so_members(o_id: str) -> None:
        matched = [
            mos for mos in (*so_to_dlopen_objs.values(), *so_to_member_objs.values()) if o_id in mos
        ]
        for mos in matched or [set(elf_facts_by_obj)]:
            dl_init_objs.update(mos)

    def _drain_dl_queue() -> None:
        while dl_q:
            cur_u, inc_addr, chk_ind = dl_q.popleft()
            bo, sep, sp = cur_u.partition("#")
            if bf := elf_facts_by_obj.get(bo):
                dl_vis_u.update(gen_nodes_by_obj.get(bo, ()))
                eff_inc_addr = inc_addr or any(
                    "pthread_once" in c_o or "call_once" in c_o
                    for c_o in (bf.symbol_call_deps.get(sp, ()) if sep else bf.undefined_symbols)
                )
                addr_s, calls_i, addr_only_i = _dl_unit_edges(
                    bf, bo, sp, sep, eff_inc_addr, chk_ind
                )
                for z_dl in bf.defined_typeinfos | addr_s:
                    for do_z in base_zti_to_derived.get(z_dl, ()):
                        dl_init_objs.add(do_z)
                        if z_dl in addr_s and (df_z := elf_facts_by_obj.get(do_z)) is not None:
                            for vt_k in (*df_z.data_obj_refs, *df_z.symbol_deps):
                                if vt_k.startswith("_ZTV"):
                                    for vm_z in (
                                        *df_z.data_obj_refs.get(vt_k, ()),
                                        *df_z.symbol_deps.get(vt_k, ()),
                                    ):
                                        if not _is_framework_or_abi_sym(vm_z, active_facts):
                                            _enq_exec_sym(
                                                vm_z, include_addr_deps=True, check_indirect=0
                                            )
                                            if vm_z in df_z.local_defined_symbols:
                                                for vm_sub in df_z.symbol_call_deps.get(vm_z, ()):
                                                    _enq_exec_sym(
                                                        vm_sub,
                                                        include_addr_deps=True,
                                                        check_indirect=0,
                                                    )
                for ad_s in addr_s:
                    if ad_s in data_def_objs or (
                        ad_s in bf.comdat_symbols and ad_s not in bf.defined_symbols
                    ):
                        _record_dl_data_sym(ad_s, check_indirect=min(chk_ind, 1), src_oid=bo)
                    elif (
                        chk_ind > 0
                        and ad_s not in calls_i
                        and ad_s not in bf.defined_symbols
                        and ad_s not in bf.local_defined_symbols
                        and not _resolve_sym(ad_s)
                        and not _is_framework_or_abi_sym(ad_s, active_facts)
                        and not _is_host_c_runtime_sym(ad_s)
                        and not active_facts.init_ignored_data_re.match(ad_s)
                        and not active_facts.cuda_rt_boilerplate_re.match(ad_s)
                    ):
                        if not graph.incomplete_host_reason:
                            graph.incomplete_host_reason = (
                                f"unresolved_init_helper_indirect:{bo}#{sp}"
                            )
                for n_set, n_chk in ((calls_i, chk_ind), (addr_only_i, min(chk_ind, 1))):
                    for nx in n_set:
                        if nx in bf.local_defined_symbols:
                            for lc_n in bf.symbol_deps.get(nx, ()):
                                if lc_n in data_def_objs:
                                    _record_dl_data_sym(lc_n, check_indirect=n_chk, src_oid=bo)
                                else:
                                    _enq_exec_sym(
                                        lc_n, include_addr_deps=eff_inc_addr, check_indirect=n_chk
                                    )
                        elif (
                            not _enq_exec_sym(
                                nx, include_addr_deps=eff_inc_addr, check_indirect=n_chk
                            )
                            and n_chk >= 2
                            and nx not in bf.defined_symbols
                            and not _is_framework_or_abi_sym(nx, active_facts)
                            and not active_facts.cuda_rt_boilerplate_re.match(nx)
                            and not _is_host_c_runtime_sym(nx)
                        ):
                            if not graph.incomplete_host_reason:
                                graph.incomplete_host_reason = (
                                    f"unresolved_init_helper_indirect:{bo}#{sp}"
                                )

    for oid, facts in elf_facts_by_obj.items():
        if facts.has_unresolved_init_indirect and not graph.incomplete_host_reason:
            graph.incomplete_host_reason = f"unresolved_init_indirect:{oid}"
        has_treg_u = any(
            "TorchLibraryInit" in s or "RegisterOperators" in s for s in facts.undefined_symbols
        )
        got_d_syms = [
            gs
            for gs in (
                set(facts.init_got_undef_symbols)
                | (set(facts.undefined_symbols) & wptr_globals if has_treg_u else set())
            )
            if gs in data_def_objs
        ]
        if facts.has_unexempt_init_slot or got_d_syms:
            dl_init_objs.add(oid)
            if has_treg_u and any(gs in wptr_globals for gs in got_d_syms):
                for u_reg in facts.undefined_symbols:
                    if not _is_framework_or_abi_sym(
                        u_reg, active_facts
                    ) and not active_facts.cuda_rt_boilerplate_re.match(u_reg):
                        _enq_exec_sym(u_reg, include_addr_deps=True, check_indirect=1)
        for ds in (*facts.init_data_symbols, *got_d_syms):
            ds_chk = (
                (2 if ds in facts.init_called_symbols else 1) if facts.has_unexempt_init_slot else 0
            )
            _record_dl_data_sym(ds, check_indirect=ds_chk, src_oid=oid)
            if (
                ds in facts.init_data_symbols
                and ds not in facts.init_called_symbols
                and ds not in data_def_objs
                and not _resolve_sym(ds)
                and not _is_framework_or_abi_sym(ds, active_facts)
                and not active_facts.cuda_rt_boilerplate_re.match(ds)
            ):
                unresolved_got_init_objs.append(oid)
        for gf in (
            gs
            for gs in facts.init_got_undef_symbols
            if gs not in data_def_objs and not _is_framework_or_abi_sym(gs, active_facts)
        ):
            if _enq_exec_sym(gf, include_addr_deps=True, check_indirect=1):
                dl_init_objs.add(oid)
            elif not active_facts.cuda_rt_boilerplate_re.match(gf):
                unresolved_got_init_objs.append(oid)
        has_init_ext_call = any(
            c_x not in facts.local_defined_symbols
            and c_x not in facts.defined_symbols
            and not _is_framework_or_abi_sym(c_x, active_facts)
            and not active_facts.cuda_rt_boilerplate_re.match(c_x)
            for c_x in facts.init_called_symbols
        )
        for c_set, inc_a_c, chk_i_c, is_py_c in (
            (facts.init_called_symbols, has_init_ext_call, 2, False),
            (facts.py_called_symbols, False, 0, True),
        ):
            for cs in c_set:
                is_ext_libpython = bool(
                    is_py_c
                    and cs.startswith(("Py", "_Py"))
                    and cs not in data_def_objs
                    and not _resolve_sym(cs)
                )
                if not _is_framework_or_abi_sym(cs, active_facts) and not is_ext_libpython:
                    eff_py_inc = inc_a_c
                    if is_py_c:
                        ru_py = _resolve_sym(cs)
                        eff_py_inc = not bool(
                            ru_py
                            and all(
                                "#" in u_r
                                and (rf_r := elf_facts_by_obj.get(u_r.partition("#")[0]))
                                is not None
                                and (
                                    (sp_b := u_r.partition("#")[2].split(".cold", 1)[0])
                                    in rf_r.py_registrar_syms
                                    or sp_b in rf_r.py_registrar_deps
                                )
                                for u_r in ru_py
                            )
                        )
                        if not eff_py_inc:
                            for u_r in ru_py:
                                ro_r, _, rsp_r = u_r.partition("#")
                                if (
                                    rf_r := elf_facts_by_obj.get(ro_r)
                                ) is not None and rsp_r in rf_r.py_registrar_deps:
                                    for sub_rd in rf_r.py_registrar_deps[rsp_r] - set(
                                        rf_r.symbol_call_deps.get(rsp_r, ())
                                    ):
                                        if not _is_framework_or_abi_sym(
                                            sub_rd, active_facts
                                        ) and not (
                                            sub_rd.startswith(("Py", "_Py"))
                                            and sub_rd not in data_def_objs
                                            and not _resolve_sym(sub_rd)
                                        ):
                                            _enq_exec_sym(
                                                sub_rd,
                                                include_addr_deps=True,
                                                check_indirect=chk_i_c,
                                            )
                    eff_chk_c = (
                        1 if (not is_py_c and cs in facts.init_got_undef_symbols) else chk_i_c
                    )
                    if (
                        _enq_exec_sym(cs, include_addr_deps=eff_py_inc, check_indirect=eff_chk_c)
                        or cs in facts.local_defined_symbols
                    ):
                        dl_init_objs.add(oid)
                        if is_py_c:
                            for ru_p in _resolve_sym(cs):
                                ro_p, _, rsp_p = ru_p.partition("#")
                                rf_p = elf_facts_by_obj.get(ro_p)
                                if rf_p is not None and (
                                    rsp_p in rf_p.unresolved_indirect_syms
                                    if rsp_p
                                    else bool(rf_p.unresolved_indirect_syms)
                                ):
                                    facts.torchbind_prop_dtor_syms.add("__py_mod_coarsen__")
                    elif (
                        cs not in facts.defined_symbols
                        and cs not in data_def_objs
                        and not active_facts.cuda_rt_boilerplate_re.match(cs)
                        and not _is_host_c_runtime_sym(cs)
                    ):
                        if not is_py_c and chk_i_c >= 2:
                            unresolved_got_init_objs.append(oid)
                if cs in facts.local_defined_symbols:
                    for lc_d in facts.symbol_deps.get(cs, ()):
                        if lc_d in data_def_objs:
                            _record_dl_data_sym(lc_d, check_indirect=chk_i_c)
                    for lc in facts.symbol_call_deps.get(cs, ()):
                        _enq_exec_sym(
                            lc,
                            include_addr_deps=(True if is_py_c else inc_a_c),
                            check_indirect=chk_i_c,
                        )

    _drain_dl_queue()
    _PY_IGNORED_EXT_SYMS = (
        *_PURE_SCALAR_LIBC_SYMS,
        *_DLSYM_LOADER_SYMS,
        "_GLOBAL_OFFSET_TABLE_",
        "dlopen",
        "dlclose",
        "dlerror",
        "snprintf",
        "vsnprintf",
        "__fprintf_chk",
        "__printf_chk",
        "__snprintf_chk",
        "__stack_chk_fail",
        "stderr",
        "stdout",
        "stdin",
        "__libc_single_threaded",
        "environ",
        "__environ",
        "_environ",
        "optarg",
        "optind",
        "poll",
        "ppoll",
        "select",
        "pselect",
        "epoll_create",
        "epoll_create1",
        "epoll_ctl",
        "epoll_wait",
        "close",
        "open",
        "open64",
        "openat",
        "read",
        "write",
        "pread",
        "pwrite",
        "lseek",
        "dup",
        "dup2",
        "pipe",
        "pipe2",
        "fcntl",
        "ioctl",
        "kill",
        "raise",
        "sigaction",
        "sigprocmask",
        "nanosleep",
        "clock_gettime",
        "gettimeofday",
        "usleep",
        "sleep",
        "sched_yield",
        "pthread_create",
        "pthread_join",
        "pthread_detach",
        "pthread_self",
        "pthread_setname_np",
        "pthread_getname_np",
        "pthread_kill",
        "pthread_sigmask",
        "pthread_key_create",
        "pthread_key_delete",
        "pthread_setspecific",
        "pthread_getspecific",
        "pthread_mutex_lock",
        "pthread_mutex_unlock",
        "pthread_mutex_init",
        "pthread_mutex_destroy",
        "pthread_cond_wait",
        "pthread_cond_signal",
        "pthread_cond_broadcast",
        "sem_init",
        "sem_destroy",
        "sem_wait",
        "sem_post",
        "shm_open",
        "shm_unlink",
        "mmap",
        "mmap64",
        "munmap",
        "mprotect",
        "madvise",
        "socket",
        "connect",
        "bind",
        "listen",
        "accept",
        "accept4",
        "send",
        "sendto",
        "sendmsg",
        "recv",
        "recvfrom",
        "recvmsg",
        "setsockopt",
        "getsockopt",
        "shutdown",
        "getpid",
        "getppid",
        "gettid",
        "getuid",
        "geteuid",
        "fork",
        "wait",
        "waitpid",
        "_exit",
        "prctl",
        "syscall",
        "__errno_location",
        "strerror",
        "strerror_r",
        "stat",
        "fstat",
        "lstat",
        "access",
        "unlink",
        "rename",
        "mkdir",
        "rmdir",
        "getcwd",
        "chdir",
        "realpath",
        "opendir",
        "readdir",
        "closedir",
        "sysconf",
        "getenv",
        "secure_getenv",
        "setenv",
        "unsetenv",
        "__tls_get_addr",
        "__tlsdesc_resolver",
        "__once_proxy",
        "__pthread_key_create",
        "__dynamic_cast",
        "__assert_fail",
        "__assert_perror_fail",
        "__cxa_guard_acquire",
        "__cxa_guard_release",
        "__cxa_guard_abort",
        "__cxa_thread_atexit",
        "__cxa_thread_atexit_impl",
        "__dso_handle",
        "backtrace",
        "backtrace_symbols",
        "backtrace_symbols_fd",
        "dladdr",
        "dladdr1",
        "dlinfo",
    )
    has_complete_build_manifest = bool(targets or ninja_manifest.has_build_ninja)

    def _py_cov_mems(src_o_p: str) -> set[str]:
        return {
            m_p
            for mos_p in (*so_to_dlopen_objs.values(), *so_to_member_objs.values())
            if src_o_p in mos_p
            for m_p in mos_p
        }

    def _py_wptr_escapes_so(src_o_p: str, w_sym_p: str) -> bool:
        if not (so_to_dlopen_objs or so_to_member_objs):
            return False
        cov_mems_p = _py_cov_mems(src_o_p)
        if not cov_mems_p:
            return True
        ref_objs_p = set(data_def_objs.get(w_sym_p, ())) | {
            o_rp for o_rp, f_rp in elf_facts_by_obj.items() if w_sym_p in f_rp.undefined_symbols
        }
        return not bool(ref_objs_p and ref_objs_p <= cov_mems_p)

    def _has_py_dyn_loader(syms_d: Iterable[str], rf_d: ElfObjectFacts) -> bool:
        bare_d = {s.split("@", 1)[0] for s in syms_d}
        if "PyCapsule_Import" in bare_d:
            return True
        if bare_d & _DLSYM_LOADER_SYMS:
            lits_d = {
                lt for ls in rf_d.symbol_str_literals.values() for lt in ls
            } | rf_d.registration_strings
            if (
                lits_d
                and all(not lt.startswith("PyInit_") for lt in lits_d)
                and any(lt.startswith(("cu", "nvml", "libcuda", "libnvidia")) for lt in lits_d)
            ):
                return False
            return True
        return False

    for oid_py, facts_py in elf_facts_by_obj.items():
        if not (
            facts_py.py_called_symbols
            or facts_py.py_undef_refs
            or "__py_mod_coarsen__" in facts_py.torchbind_prop_dtor_syms
        ):
            continue
        py_loc_w = (
            facts_py.defined_data_symbols
            if "__py_mod_coarsen__" in facts_py.torchbind_prop_dtor_syms
            else set()
        )
        for dr_py in (facts_py.py_undef_refs | py_loc_w) & set(data_def_objs):
            if dr_py in wptr_globals:
                facts_py.torchbind_prop_dtor_syms.add("__py_mod_coarsen__")
                if _py_wptr_escapes_so(oid_py, dr_py) and not graph.incomplete_host_reason:
                    graph.incomplete_host_reason = f"unresolved_pyinit_descriptor:{oid_py}"
            _record_dl_data_sym(dr_py, check_indirect=0)
            for do_dr in data_def_objs[dr_py]:
                dl_init_objs.add(do_dr)
        if _has_py_dyn_loader(facts_py.py_called_symbols, facts_py):
            facts_py.torchbind_prop_dtor_syms.add("__py_mod_coarsen__")
            if not graph.incomplete_host_reason:
                graph.incomplete_host_reason = f"unresolved_pyinit_descriptor:{oid_py}"
        py_bfs_q: deque[tuple[str, int]] = deque(
            (s_p, 0)
            for s_p in (
                facts_py.py_called_symbols
                | (
                    (
                        facts_py.py_undef_refs
                        | py_loc_w
                        | (facts_py.defined_data_symbols & set(facts_py.data_obj_refs))
                    )
                    & set(data_def_objs)
                )
            )
            if not _is_framework_or_abi_sym(s_p, active_facts)
            and (
                not s_p.startswith(("Py", "_Py")) or s_p in data_def_objs or bool(_resolve_sym(s_p))
            )
        )
        py_bfs_seen: set[str] = set()
        while py_bfs_q:
            cur_ps, hop_p = py_bfs_q.popleft()
            if (
                cur_ps in py_bfs_seen
                or cur_ps.startswith(_NB_PB_INT_PFX)
                or _is_framework_or_abi_sym(cur_ps, active_facts)
                or (
                    cur_ps.startswith(("Py", "_Py"))
                    and cur_ps not in data_def_objs
                    and not _resolve_sym(cur_ps)
                )
            ):
                continue
            py_bfs_seen.add(cur_ps)
            ru_ps = _resolve_sym(cur_ps)
            if cur_ps in data_def_objs:
                if cur_ps in wptr_globals:
                    facts_py.torchbind_prop_dtor_syms.add("__py_mod_coarsen__")
                    if _py_wptr_escapes_so(oid_py, cur_ps) and not graph.incomplete_host_reason:
                        graph.incomplete_host_reason = f"unresolved_pyinit_descriptor:{oid_py}"
                _record_dl_data_sym(cur_ps, check_indirect=0)
                for do_py in data_def_objs[cur_ps]:
                    dl_init_objs.add(do_py)
                    if (rf_do := elf_facts_by_obj.get(do_py)) is not None:
                        d_deps_do = set(rf_do.symbol_deps.get(cur_ps, ())) | set(
                            data_refs_all.get(cur_ps, ())
                        )
                        if cur_ps in rf_do.unresolved_indirect_syms:
                            facts_py.torchbind_prop_dtor_syms.add("__py_mod_coarsen__")
                            if (
                                (not has_complete_build_manifest and not rf_do.data_obj_refs)
                                or (
                                    (so_to_dlopen_objs or so_to_member_objs)
                                    and do_py not in _py_cov_mems(oid_py)
                                )
                            ) and not graph.incomplete_host_reason:
                                graph.incomplete_host_reason = (
                                    f"unresolved_pyinit_descriptor:{do_py}"
                                )
                        if _has_py_dyn_loader(d_deps_do, rf_do):
                            facts_py.torchbind_prop_dtor_syms.add("__py_mod_coarsen__")
                            if not graph.incomplete_host_reason:
                                graph.incomplete_host_reason = (
                                    f"unresolved_pyinit_descriptor:{do_py}"
                                )
                        elif w_hits_do := (d_deps_do & wptr_globals):
                            facts_py.torchbind_prop_dtor_syms.add("__py_mod_coarsen__")
                            if (
                                (
                                    not has_complete_build_manifest
                                    and not rf_do.data_obj_refs
                                    and any(not data_refs_all.get(w_h) for w_h in w_hits_do)
                                )
                                or any(_py_wptr_escapes_so(oid_py, w_h) for w_h in w_hits_do)
                            ) and not graph.incomplete_host_reason:
                                graph.incomplete_host_reason = (
                                    f"unresolved_pyinit_descriptor:{do_py}"
                                )
                        for sub_dc in (*rf_do.py_called_symbols, *d_deps_do):
                            if sub_dc not in py_bfs_seen:
                                py_bfs_q.append((sub_dc, hop_p + 1))
                continue
            if not ru_ps:
                if (
                    cur_ps not in facts_py.defined_symbols
                    and cur_ps not in facts_py.local_defined_symbols
                    and cur_ps not in data_def_objs
                    and not _PY_EXT_LIB_C_RE.match(cur_ps)
                    and not active_facts.cuda_rt_boilerplate_re.match(cur_ps)
                    and not active_facts.init_ignored_data_re.match(cur_ps)
                    and not active_facts.compiler_synth_init_re.match(cur_ps)
                    and not _is_host_c_runtime_sym(cur_ps)
                    and cur_ps.split("@", 1)[0] not in _PY_IGNORED_EXT_SYMS
                ):
                    facts_py.py_undef_refs.add(cur_ps)
                continue
            for ru_u in ru_ps:
                ro_u, _, rsp_u = ru_u.partition("#")
                rf_u = elf_facts_by_obj.get(ro_u)
                if rf_u is None:
                    continue
                dl_init_objs.add(ro_u)
                if rf_u.py_called_symbols:
                    for sub_py_c in rf_u.py_called_symbols:
                        if sub_py_c not in py_bfs_seen:
                            py_bfs_q.append((sub_py_c, hop_p + 1))
                if (
                    rsp_u in rf_u.unresolved_indirect_syms
                    if rsp_u
                    else bool(rf_u.unresolved_indirect_syms)
                ):
                    facts_py.torchbind_prop_dtor_syms.add("__py_mod_coarsen__")
                    rf_u.torchbind_prop_dtor_syms.add("__py_mod_coarsen__")
                    cov_u = _py_cov_mems(oid_py)
                    rf_u_defs = rf_u.defined_symbols | rf_u.defined_data_symbols
                    escapes_sib_so = bool(so_to_dlopen_objs or so_to_member_objs) and (
                        ro_u not in cov_u
                        or any(
                            o_ex not in cov_u and bool(f_ex.undefined_symbols & rf_u_defs)
                            for o_ex, f_ex in elf_facts_by_obj.items()
                        )
                    )
                    if (
                        (not has_complete_build_manifest and not rf_u.data_obj_refs)
                        or escapes_sib_so
                    ) and not graph.incomplete_host_reason:
                        graph.incomplete_host_reason = f"unresolved_pyinit_descriptor:{ro_u}"
                rsp_u_b = rsp_u.split(".cold", 1)[0] if rsp_u else ""
                u_deps = (
                    set(rf_u.py_registrar_deps[rsp_u_b])
                    if (rsp_u_b and rsp_u_b in rf_u.py_registrar_deps)
                    else (
                        set(rf_u.symbol_call_deps.get(rsp_u_b, ()))
                        if (rsp_u_b and rsp_u_b in rf_u.py_registrar_syms)
                        else (
                            set(rf_u.symbol_deps.get(rsp_u, ()))
                            | set(rf_u.symbol_call_deps.get(rsp_u, ()))
                            if rsp_u
                            else (
                                rf_u.unscoped_deps
                                | {c_d for s_d in rf_u.symbol_deps.values() for c_d in s_d}
                            )
                        )
                    )
                )
                for d_py in u_deps & set(data_def_objs):
                    _record_dl_data_sym(d_py, check_indirect=0)
                if _has_py_dyn_loader(u_deps, rf_u):
                    facts_py.torchbind_prop_dtor_syms.add("__py_mod_coarsen__")
                    if (
                        "PyCapsule_Import" in {s_c.split("@", 1)[0] for s_c in u_deps}
                        or not (so_to_dlopen_objs or so_to_member_objs)
                        or ro_u in _py_cov_mems(oid_py)
                    ) and not graph.incomplete_host_reason:
                        graph.incomplete_host_reason = f"unresolved_pyinit_descriptor:{ro_u}"
                elif w_hits := (u_deps & wptr_globals):
                    facts_py.torchbind_prop_dtor_syms.add("__py_mod_coarsen__")
                    if (
                        (
                            not has_complete_build_manifest
                            and not rf_u.data_obj_refs
                            and any(not data_refs_all.get(w_h) for w_h in w_hits)
                        )
                        or any(_py_wptr_escapes_so(oid_py, w_h) for w_h in w_hits)
                    ) and not graph.incomplete_host_reason:
                        graph.incomplete_host_reason = f"unresolved_pyinit_descriptor:{ro_u}"
                for nx_ps in u_deps:
                    if nx_ps not in py_bfs_seen:
                        py_bfs_q.append((nx_ps, hop_p + 1))
    if unresolved_got_init_objs and not graph.incomplete_host_reason:
        graph.incomplete_host_reason = f"unresolved_init_indirect:{unresolved_got_init_objs[0]}"

    local_def_all = {s_l for f_l in elf_facts_by_obj.values() for s_l in f_l.local_defined_symbols}
    py_undef_seed_objs = {
        bo_p
        for bo_p, bf_p in elf_facts_by_obj.items()
        if any(
            not _PY_EXT_LIB_C_RE.match(u_p)
            and u_p.split("@", 1)[0] not in _PY_IGNORED_EXT_SYMS
            and not _is_framework_or_abi_sym(u_p, active_facts)
            and not active_facts.cuda_rt_boilerplate_re.match(u_p)
            and not active_facts.init_ignored_data_re.match(u_p)
            and not active_facts.compiler_synth_init_re.match(u_p)
            and not _is_host_c_runtime_sym(u_p)
            and u_p not in data_def_objs
            and not _resolve_sym(u_p)
            and u_p not in bf_p.defined_symbols
            and u_p not in local_def_all
            and u_p not in bf_p.py_exempt_undef_fns
            for u_p in bf_p.py_undef_refs
        )
    }
    for bo_u in sorted(py_undef_seed_objs):
        if not graph.incomplete_host_reason:
            graph.incomplete_host_reason = f"unresolved_pyinit_descriptor:{bo_u}"
    py_coarsen_seeds = [
        bo_p
        for bo_p, bf_p in elf_facts_by_obj.items()
        if "__py_mod_coarsen__" in bf_p.torchbind_prop_dtor_syms or bo_p in py_undef_seed_objs
    ]
    if py_coarsen_seeds:
        for bo_p in py_coarsen_seeds:
            dl_init_objs.add(bo_p)
            _retain_so_members(bo_p)
        so_py_objs = set(dl_init_objs)
        for mo_p in list(so_py_objs):
            mf_p = elf_facts_by_obj.get(mo_p)
            if mf_p is None:
                continue
            cand_refs = (
                set(mf_p.undefined_symbols)
                | set(mf_p.coalescible_refs)
                | set(mf_p.py_undef_refs)
                | set(mf_p.py_called_symbols)
            )
            for d_r in _bfs_closure(
                cand_refs & set(data_def_objs), lambda d_k: data_refs_all.get(d_k, ())
            ):
                _record_dl_data_sym(d_r, check_indirect=0)
                cand_refs |= data_refs_all.get(d_r, set())
            for r_sym in cand_refs:
                if (
                    (
                        _PY_EXT_LIB_C_RE.match(r_sym)
                        and r_sym not in data_def_objs
                        and not _resolve_sym(r_sym)
                    )
                    or r_sym.split("@", 1)[0] in _PY_IGNORED_EXT_SYMS
                    or _is_framework_or_abi_sym(r_sym, active_facts)
                    or active_facts.cuda_rt_boilerplate_re.match(r_sym)
                    or active_facts.init_ignored_data_re.match(r_sym)
                    or active_facts.compiler_synth_init_re.match(r_sym)
                ):
                    continue
                if r_sym in data_def_objs:
                    _record_dl_data_sym(r_sym, check_indirect=0)
                else:
                    _enq_exec_sym(r_sym, include_addr_deps=True, check_indirect=0)
        _drain_dl_queue()

    pre_slot_objs, pre_slot_vis = set(dl_init_objs), set(dl_vis_u)
    slot_root_objs: set[str] = set()
    for bo, bf in elf_facts_by_obj.items():
        if bf.has_unresolved_init_indirect and not graph.incomplete_host_reason:
            graph.incomplete_host_reason = f"unresolved_init_indirect:{bo}"
        if bf.has_implicit_slot_tu or (
            "__scan_nb_pb_slots__" in bf.torchbind_prop_dtor_syms
            and (
                any(
                    rs in _C_INVOKED_CLASS_SLOT_DUNDERS
                    for fn_sl, lits_sl in bf.symbol_str_literals.items()
                    if not fn_sl.startswith(_NB_PB_INT_PFX)
                    for rs in lits_sl
                )
                if bf.symbol_str_literals
                else any(rs in _C_INVOKED_CLASS_SLOT_DUNDERS for rs in bf.registration_strings)
            )
        ):
            dl_init_objs.add(bo)
            slot_root_objs.add(bo)
            slot_deps = (
                set(bf.undefined_symbols)
                | set(bf.coalescible_refs)
                | {s for l_im in bf.local_defined_symbols for s in bf.symbol_deps.get(l_im, ())}
            )
            for isym in slot_deps:
                dl_init_objs.update(base_zti_to_derived.get(isym, ()))
                if not _is_framework_or_abi_sym(isym, active_facts):
                    _enq_exec_sym(isym, include_addr_deps=True, check_indirect=False)
        for tbsym in bf.torchbind_prop_dtor_syms - {"__scan_nb_pb_slots__", "__py_mod_coarsen__"}:
            if tbsym.startswith("__tb_dtor_cls__:"):
                cls_q = tbsym[len("__tb_dtor_cls__:") :]
                for oid_dt, f_dt in elf_facts_by_obj.items():
                    for d_sym in f_dt.defined_symbols | f_dt.local_defined_symbols:
                        pr_dt = restore_symbol(d_sym, active_facts)
                        if pr_dt.qualified_name == cls_q and re.search(
                            r"D[012]Ev", pr_dt.clone_stripped
                        ):
                            if d_sym not in f_dt.comdat_symbols:
                                dl_init_objs.add(oid_dt)
                                _enq_exec_sym(d_sym, include_addr_deps=True, check_indirect=False)
                            for sub_dt in f_dt.symbol_deps.get(d_sym, ()):
                                if (
                                    not _is_framework_or_abi_sym(sub_dt, active_facts)
                                    and restore_symbol(sub_dt, active_facts).qualified_name != cls_q
                                ):
                                    _enq_exec_sym(
                                        sub_dt, include_addr_deps=True, check_indirect=False
                                    )
            elif tbsym in data_def_objs:
                dl_init_objs.add(bo)
                for ds_tb in _bfs_closure((tbsym,), lambda d: data_refs_all.get(d, ())):
                    _record_dl_data_sym(ds_tb, check_indirect=False)
                    if ds_tb not in data_def_objs and not _is_framework_or_abi_sym(
                        ds_tb, active_facts
                    ):
                        _enq_exec_sym(ds_tb, include_addr_deps=True, check_indirect=False)
            else:
                dl_init_objs.add(bo)
                if tbsym in bf.local_defined_symbols or tbsym in bf.defined_symbols:
                    for sub_tb in bf.symbol_deps.get(tbsym, ()):
                        if not _is_framework_or_abi_sym(sub_tb, active_facts):
                            _enq_exec_sym(sub_tb, include_addr_deps=True, check_indirect=False)
                _enq_exec_sym(tbsym, include_addr_deps=True, check_indirect=False)
    _drain_dl_queue()
    slot_seed_objs = slot_root_objs | (dl_init_objs - pre_slot_objs)
    slot_fwd_seeds: set[str] = set(slot_seed_objs) | (dl_vis_u - pre_slot_vis)
    for bo_s in slot_seed_objs:
        if f"{bo_s}#<shared>" in graph.object_forward_deps:
            slot_fwd_seeds.add(f"{bo_s}#<shared>")
        for fn_s in elf_facts_by_obj.get(bo_s, ElfObjectFacts(bo_s)).defined_symbols:
            if f"{bo_s}#{fn_s}" in graph.object_forward_deps:
                slot_fwd_seeds.add(f"{bo_s}#{fn_s}")
    if slot_fwd_seeds:
        for u_fw in _bfs_closure(
            slot_fwd_seeds,
            lambda u_k: [
                nx_fw
                for nx_fw in (
                    *graph.object_forward_deps.get(u_k, ()),
                    *(
                        graph.object_forward_deps.get(f"{u_k}#<shared>", ())
                        if "#" not in u_k
                        else ()
                    ),
                    *(
                        sub_fw
                        for fn_d in (
                            elf_facts_by_obj[u_k].defined_symbols if u_k in elf_facts_by_obj else ()
                        )
                        for sub_fw in graph.object_forward_deps.get(f"{u_k}#{fn_d}", ())
                    ),
                )
                if not nx_fw.startswith("<dlsym>#")
            ],
        ):
            u_bo = u_fw.split("#", 1)[0]
            if u_bo in elf_facts_by_obj:
                dl_init_objs.add(u_bo)
            elif u_fw in graph.object_files:
                dl_vis_u.add(u_fw)

    if elf_facts_by_obj:
        portal_map["__elf_graph__"] |= set(elf_facts_by_obj)
        if not so_to_member_objs:
            portal_map["so:__no_link_map__"] |= set(elf_facts_by_obj)
    for sb, mos in so_to_member_objs.items():
        if any("__unmapped_archive__" in graph.object_files.get(mo, ()) for mo in mos):
            portal_map[f"so_unmapped:{sb}"].add("__unmapped__")
        portal_map[f"so:{sb}"] |= mos
    for sb, dos in so_to_dlopen_objs.items():
        if dos != so_to_member_objs.get(sb, set()):
            portal_map[f"so_dlopen:{sb}"] |= dos
    graph.portal_to_objects = dict(portal_map)

    if uncertain_wh_syms:
        uw_node = "gen:__weak_ar_uncertain__"
        graph.object_files[uw_node] = {"__unmapped_archive__"}
        for oid_u, cf_u in elf_facts_by_obj.items():
            defs_wh = bool(
                (cf_u.defined_symbols - cf_u.comdat_symbols)
                & cf_u.weak_hook_symbols
                & uncertain_wh_syms
            )
            if defs_wh or (
                (cf_u.undefined_symbols | cf_u.weak_undefined_symbols | cf_u.unscoped_deps)
                & uncertain_wh_syms
            ):
                graph.object_forward_deps.setdefault(oid_u, set()).add(uw_node)
            for fn_u, deps_u in cf_u.symbol_deps.items():
                if defs_wh or (deps_u & uncertain_wh_syms):
                    graph.object_forward_deps.setdefault(f"{oid_u}#{fn_u}", set()).add(uw_node)
    for bo in dl_init_objs | {u.split("#", 1)[0] for u in dl_vis_u}:
        graph.dlopen_initializer_files |= graph.object_files.get(bo, set())
        for ro in rl_objs.get(bo, ()):
            graph.dlopen_initializer_files |= graph.object_files.get(ro, set())
        for gn in gen_nodes_by_obj.get(bo, ()):
            graph.dlopen_initializer_files |= graph.object_files.get(gn, set())

    graph.dlopen_initializer_files |= weak_provider_veto_files | {
        s for sset in ninja_manifest.generated_script_inputs.values() for s in sset if s
    }
    graph.prune_unreachable_units()
    for f in graph.known_files:
        if m := _MV2_CSRC_RE.match(f):
            graph.mv2_family_files.setdefault(m.group(1), set()).add(f)
    graph.known_files = {
        f for f in graph.known_files if _NATIVE_PATH_RE.search(f) and not _is_test_repo_path(f)
    }
    return graph
