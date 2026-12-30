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
"""Dynamic toolchain ABI & repository fact probe and JSON generator (`cbts-toolchain-facts-v1`)."""

from __future__ import annotations

import ast
import contextlib
import functools
import json
import os
import posixpath
import re
import shlex
import shutil
import struct
import subprocess
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, fields
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

FACTS_SCHEMA = "cbts-toolchain-facts-v1"
_ELF_MAGIC, _SHN_XINDEX = b"\x7fELF", 0xFFFF
_SRC_EXT_RE = re.compile(r"\.(?:c|cc|cpp|cxx|cu|h|hh|hpp|hxx|cuh|inl|inc|tpp|ipp|py)$")
_HDR_EXTS = (".h", ".hh", ".hpp", ".hxx", ".cuh")
_NATIVE_SCAN_EXTS = (*_HDR_EXTS, ".cpp", ".cc", ".cu")
_SKIP_DIRS = frozenset({"build", "_deps", "tests", "micro_benchmarks", "3rdparty"})
_NON_SRC_TOP = _SKIP_DIRS | set("jenkins docs docker enroot benchmarks examples scripts".split())

_FALLBACK_CLONE_SUFFIXES = tuple("part isra constprop cold lto_priv localalias ipcp omp_fn".split())
_FALLBACK_SYNTH_INIT_PATTERNS = (
    r"_GLOBAL__sub_I[_.]",
    r"_GLOBAL__I[_.]",
    r"__cxx_global_var_init",
    r"__dtor_",
    r"_Z(?:L)?\d+__static_initialization_and_destruction",
    r"(?:_ZL\d+)?(?:__sti__|____cudaRegisterAll|__cudaUnregisterBinaryUtil|"
    r"__nv_cudaEntityRegisterCallback|__nv_init_managed_rt)",
)
_FALLBACK_NVCC_STI_PATTERNS = (r"(?:_ZL\d+)?(?:__sti____cudaRegisterAll|____cudaRegisterAll)",)
_FALLBACK_CUDA_STUB_MARKERS = ("__device_stub_",)
_FALLBACK_CUDA_RT_PREFIXES = tuple(
    "__cudaRegister __cudaUnregister __nv_cudaEntityRegister __nv_init_managed_rt "
    "atexit __cxa_atexit _ZNSt8ios_base4Init".split()
)
_FALLBACK_IGNORED_DATA_PATTERNS = tuple(
    r"_ZStL\d+__ioinit __dso_handle _ZGV _ZTV _ZTI _ZTS "
    r"(?:_ZL\d+)?__fatDeviceText (?:_ZL\d+)?__cudaFatCubinHandle _ZZ.*__device_stub_".split()
)
_FALLBACK_CXX_ABI_PREFIXES = tuple(
    "_Znwm _Znam _ZdlPv _ZdaPv __cxa_ __gxx_ __clang_call_terminate _Unwind_".split()
)
_FALLBACK_WEAK_UNDEF_PREFIXES = tuple(
    "__cxa_ __gxx_ _ITM_ __pthread_ pthread_ __gmon_start__ _Jv_ _Unwind_ "
    "_ZTI _ZTV _ZTS _ZGV _Znwm _Znam _ZdlPv _ZdaPv".split()
)
_FALLBACK_EXT_NAMESPACES = tuple(
    "std __gnu_cxx c10 torch at pybind11 nanobind google::protobuf absl testing".split()
)
_FALLBACK_REG_QUAL_PREFIXES = tuple(
    "std:: __gnu_cxx:: torch::detail::TorchLibraryInit torch::jit::RegisterOperators "
    "torch::Library torch::class_ c10:: TORCH_LIBRARY_ at::Register pybind11:: nanobind:: "
    "google::protobuf:: absl:: descriptor_table_ protobuf_".split()
)
_FALLBACK_EXT_TORCH_NS = tuple(
    "aten prim prims profiler quantized cuda nccl c10d inductor "
    "torchvision torchaudio _c10d_functional HigherOrderOperator symint".split()
)
_FALLBACK_EXT_SO_PREFIXES = tuple(
    "libc.so libm.so libdl.so libpthread.so librt.so libstdc++.so libgcc_s.so ld-linux "
    "libpython libsqlite3.so _sqlite3 libz.so libzstd.so libssl.so libcrypto.so libcuda.so "
    "libcudart.so libcublas libcudnn libcufft libcurand libcusolver libcusparse libnvrtc "
    "libnvJitLink libnccl.so libtorch libc10 libshm.so libucp.so libuct.so libucs.so libucm.so".split()
)
_FALLBACK_NS_MACRO_PATTERN = r"\b[A-Z][A-Z0-9_]*_NAMESPACE_(?:BEGIN|END)\b(?!\s*\()"
_ISYSTEM_NS_RAW = (
    "torch:torch c10:c10 aten:at nanobind:nanobind "
    "pybind11:pybind11 protobuf:google::protobuf absl:absl gtest:testing"
)
_ISYSTEM_NS_MAP = tuple(p.split(":", 1) for p in _ISYSTEM_NS_RAW.split())


def _rel_posix(path: str | Path, root: str | Path) -> str:
    return posixpath.normpath(os.path.relpath(str(path), str(root)).replace(os.sep, "/"))


def _anchored_re(pats: Iterable[str], *, esc: bool = False) -> re.Pattern[str]:
    return re.compile("^(?:" + "|".join(re.escape(p) if esc else p for p in pats) + ")")


@functools.lru_cache(maxsize=16)
def compile_clone_suffix_re(clone_suffixes: tuple[str, ...]) -> re.Pattern[str]:
    alts = "|".join(re.escape(s) for s in clone_suffixes if s)
    return re.compile(rf"(?:\.(?:{alts})(?:\.\d+)?|\$local)+$")


@dataclass
class ToolchainFacts:
    """Dynamically probed compiler/CUDA ABI and repository coupling configuration."""

    schema: str = FACTS_SCHEMA
    cxx_compiler: str = ""
    cuda_compiler: str = ""
    clone_suffixes: tuple[str, ...] = _FALLBACK_CLONE_SUFFIXES
    synth_init_patterns: tuple[str, ...] = _FALLBACK_SYNTH_INIT_PATTERNS
    nvcc_sti_patterns: tuple[str, ...] = _FALLBACK_NVCC_STI_PATTERNS
    cuda_stub_markers: tuple[str, ...] = _FALLBACK_CUDA_STUB_MARKERS
    cuda_rt_prefixes: tuple[str, ...] = _FALLBACK_CUDA_RT_PREFIXES
    ignored_init_data_patterns: tuple[str, ...] = _FALLBACK_IGNORED_DATA_PATTERNS
    cxx_abi_prefixes: tuple[str, ...] = _FALLBACK_CXX_ABI_PREFIXES
    sys_weak_undef_prefixes: tuple[str, ...] = _FALLBACK_WEAK_UNDEF_PREFIXES
    external_namespaces: tuple[str, ...] = _FALLBACK_EXT_NAMESPACES
    framework_reg_prefixes: tuple[str, ...] = _FALLBACK_REG_QUAL_PREFIXES
    external_torch_namespaces: tuple[str, ...] = _FALLBACK_EXT_TORCH_NS
    external_so_prefixes: tuple[str, ...] = _FALLBACK_EXT_SO_PREFIXES
    namespace_macro_pattern: str = _FALLBACK_NS_MACRO_PATTERN
    driver_wrapper_prefixes: tuple[str, ...] = ()
    generator_script_inputs: tuple[str, ...] = ()
    source_scan_prefix_map: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @staticmethod
    def matches_source_scan_key(key: str, canon_path: str) -> bool:
        """Match `canon_path` against a direct-glob (`dir/*.cu`), recursive (`dir/`), or file key."""
        if "*" in key:
            dp, _, pat = key.rpartition("/")
            same_d = posixpath.dirname(canon_path) == dp
            return same_d and fnmatchcase(posixpath.basename(canon_path), pat)
        if key.endswith("/"):
            return canon_path.startswith(key)
        is_dir = "." not in posixpath.basename(key) and canon_path.startswith(f"{key}/")
        return canon_path == key or is_dir

    @functools.cached_property
    def compiler_synth_init_re(self) -> re.Pattern[str]:
        return _anchored_re(
            tuple(dict.fromkeys((*self.synth_init_patterns, *_FALLBACK_SYNTH_INIT_PATTERNS)))
        )

    @functools.cached_property
    def nvcc_sti_re(self) -> re.Pattern[str]:
        return _anchored_re(self.nvcc_sti_patterns)

    @functools.cached_property
    def cuda_rt_boilerplate_re(self) -> re.Pattern[str]:
        return _anchored_re(self.cuda_rt_prefixes, esc=True)

    @functools.cached_property
    def init_ignored_data_re(self) -> re.Pattern[str]:
        return _anchored_re(self.ignored_init_data_patterns)

    @functools.cached_property
    def framework_reg_re(self) -> re.Pattern[str]:
        return _anchored_re(self.framework_reg_prefixes, esc=True)

    @functools.cached_property
    def std_or_framework_mangled_prefixes(self) -> tuple[str, ...]:
        out = ["_ZSt", "_ZNSt", "_ZNKSt"]
        for ns in (n for n in self.external_namespaces if n != "std"):
            body = "".join(f"{len(s)}{s}" for s in ns.split("::") if s)
            out.extend(p for p in (f"_ZN{body}", f"_ZNK{body}") if p not in out)
        return tuple(out)

    @functools.cached_property
    def framework_vtable_re(self) -> re.Pattern[str]:
        skip = ("std", "__gnu_cxx", "testing")
        ns_f = [n for n in self.external_namespaces if n not in skip]
        ps = ["".join(f"{len(s)}{s}" for s in n.split("::") if s) for n in ns_f]
        return re.compile(
            rf"^(?:\.data\.rel\.ro\.)?_ZTVN(?:{'|'.join(dict.fromkeys(ps)) or '3c10|5torch'})"
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"schema": FACTS_SCHEMA, "cxx_compiler": self.cxx_compiler}
        out["cuda_compiler"] = self.cuda_compiler
        out["namespace_macro_pattern"] = self.namespace_macro_pattern
        smap = {k: list(v) for k, v in sorted(self.source_scan_prefix_map.items())}
        out["source_scan_prefix_map"] = smap
        for fd in fields(self):
            if str(fd.type).startswith("tuple["):
                out[fd.name] = list(getattr(self, fd.name))
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ToolchainFacts:
        rmap = data.get("source_scan_prefix_map") or {}
        kw: dict[str, Any] = {
            fd.name: tuple(str(x) for x in v)
            if isinstance(v := data.get(fd.name), (list, tuple))
            else fd.default
            for fd in fields(cls)
            if str(fd.type).startswith("tuple[")
        }
        kw["schema"] = str(data.get("schema") or FACTS_SCHEMA)
        kw["cxx_compiler"] = str(data.get("cxx_compiler") or "")
        kw["cuda_compiler"] = str(data.get("cuda_compiler") or "")
        kw["namespace_macro_pattern"] = str(
            data.get("namespace_macro_pattern") or _FALLBACK_NS_MACRO_PATTERN
        )
        kw["source_scan_prefix_map"] = {
            str(k): tuple(str(x) for x in v) for k, v in rmap.items() if isinstance(v, list)
        }
        return cls(**kw)

    def save_json(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.parent / f".tmp-{out.name}.{os.getpid()}"
        payload = json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, out)

    @classmethod
    def load_json(cls, path: str | Path) -> ToolchainFacts:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


_SEQUENCE_FIELDS = tuple(
    fd.name for fd in fields(ToolchainFacts) if str(fd.type).startswith("tuple[")
)


def merge_toolchain_facts(
    a: Optional[ToolchainFacts], b: Optional[ToolchainFacts]
) -> Optional[ToolchainFacts]:
    """Combine `ToolchainFacts` profiles while preserving ABI precedence and unioning scan maps."""
    if a is None or b is None:
        return a or b
    seqs = {nm: tuple(dict.fromkeys((*getattr(a, nm), *getattr(b, nm)))) for nm in _SEQUENCE_FIELDS}
    if a.external_torch_namespaces and b.external_torch_namespaces:
        bt = set(b.external_torch_namespaces)
        seqs["external_torch_namespaces"] = tuple(x for x in a.external_torch_namespaces if x in bt)
    seqs["driver_wrapper_prefixes"] = tuple(sorted(seqs["driver_wrapper_prefixes"]))
    la, lb = a.source_scan_prefix_map, b.source_scan_prefix_map
    ns_pat = a.namespace_macro_pattern
    if b.namespace_macro_pattern and b.namespace_macro_pattern != ns_pat:
        ns_pat = (
            f"(?:{ns_pat})|(?:{b.namespace_macro_pattern})" if ns_pat else b.namespace_macro_pattern
        )
    return ToolchainFacts(
        schema=a.schema or b.schema or FACTS_SCHEMA,
        cxx_compiler=a.cxx_compiler or b.cxx_compiler,
        cuda_compiler=a.cuda_compiler or b.cuda_compiler,
        namespace_macro_pattern=ns_pat,
        source_scan_prefix_map={
            k: tuple(sorted(set(la.get(k, ())) | set(lb.get(k, ()))))
            for k in sorted(la.keys() | lb.keys())
        },
        **seqs,
    )


def read_cstr(buf: bytes | bytearray | memoryview, offset: int) -> str:
    if offset < 0 or offset >= len(buf) or buf[offset] == 0:
        return ""
    raw, st = (buf, offset) if isinstance(buf, (bytes, bytearray)) else (bytes(buf[offset:]), 0)
    end = raw.find(b"\x00", st)
    return (raw[st:end] if end >= 0 else raw[st:]).decode("utf-8", errors="replace")


def parse_elf_layout(
    hdr: bytes | memoryview, total_size: int, read_at: Callable[[int, int], bytes | memoryview]
) -> Optional[tuple[bool, int, int, list[tuple[int, int, int, int, int, int, int, int]]]]:
    if len(hdr) < 64 or bytes(hdr[:4]) != _ELF_MAGIC or hdr[5] != 1 or hdr[4] not in (1, 2):
        return None
    is64 = hdr[4] == 2
    eh_fmt = "<16sHHIQQQIHHHHHH" if is64 else "<16sHHIIIIIHHHHHH"
    sh_fmt = "<IIQQQQIIQQ" if is64 else "<IIIIIIIIII"
    eh = struct.unpack_from(eh_fmt, hdr, 0)
    mach, shoff, shentsz, shnum, shstrndx = eh[2], eh[6], eh[11], eh[12], eh[13]
    if shoff == 0 or shentsz < struct.calcsize(sh_fmt) or shoff + shentsz > total_size:
        return None
    if shnum == 0:
        sh0 = struct.unpack_from(sh_fmt, read_at(shoff, shentsz), 0)
        shnum, shstrndx = int(sh0[5]), (int(sh0[6]) if shstrndx == _SHN_XINDEX else shstrndx)
    if shnum <= 0 or shoff + shnum * shentsz > total_size:
        return None
    sh_raw = read_at(shoff, shnum * shentsz)
    secs = [struct.unpack_from(sh_fmt, sh_raw, i * shentsz) for i in range(shnum)]
    return is64, mach, shstrndx, [(s[0], s[1], s[2], s[4], s[5], s[6], s[7], s[9]) for s in secs]


def iter_symtab_entries(
    sym_buf: bytes | memoryview,
    strtab: bytes | memoryview,
    is64: bool,
    entsz: int,
    xidx: Any = None,
    *,
    strict: bool = False,
) -> Iterable[tuple[str, int, int, int, int, int, int]]:
    fmt = "<IBBHQQ" if is64 else "<IIIBBH"
    min_sz = struct.calcsize(fmt)
    step = max(entsz, min_sz)
    if strict and ((0 < entsz < min_sz) or (step > 0 and len(sym_buf) % step != 0)):
        raise ValueError("corrupt ELF symtab layout")
    for i in range(len(sym_buf) // step if step > 0 else 0):
        u = struct.unpack_from(fmt, sym_buf, i * step)
        nm_i, info, oth, shndx, val, sz = u if is64 else (u[0], u[3], u[4], u[5], u[1], u[2])
        if strict and (
            nm_i < 0
            or nm_i >= len(strtab)
            or (shndx == _SHN_XINDEX and (not xidx or i >= len(xidx)))
        ):
            raise ValueError("corrupt ELF symtab entry")
        shndx = xidx[i] if (shndx == _SHN_XINDEX and xidx and i < len(xidx)) else shndx
        yield (read_cstr(strtab, nm_i) if nm_i else ""), info >> 4, info & 0xF, shndx, val, sz, oth


def iter_elf_symbols(
    total_size: int,
    read_at: Callable[[int, int], bytes | memoryview],
    *,
    require_symtab: bool = False,
) -> Optional[Iterable[tuple[str, int, int, int]]]:
    """Yield `(name_without_version, bind, type, shndx)` of named `SYMTAB`/`DYNSYM` entries."""
    if total_size < 64 or (layout := parse_elf_layout(read_at(0, 64), total_size, read_at)) is None:
        return None
    is64, _, _, secs = layout
    if require_symtab and not any(sh_t == 2 for _, sh_t, *_ in secs):
        return None

    def _walk() -> Iterable[tuple[str, int, int, int]]:
        xmap = {
            lk: list(struct.unpack_from(f"<{sz // 4}I", read_at(off, sz), 0))
            for _, st, _, off, sz, lk, _, _ in secs
            if st == 18 and off + sz <= total_size
        }
        for si, (_, sh_t, _, off, sz, link, _, entsz) in enumerate(secs):
            if sh_t not in (2, 11) or off + sz > total_size or not (0 <= link < len(secs)):
                continue
            so, ssz = secs[link][3], secs[link][4]
            if so + ssz > total_size:
                continue
            for nm, sb, st, shx, _, _, _ in iter_symtab_entries(
                read_at(off, sz), read_at(so, ssz), is64, entsz, xmap.get(si)
            ):
                if nm:
                    yield nm.split("@", 1)[0], sb, st, shx

    return _walk()


def _parse_canary_elf(elf_bytes: bytes) -> tuple[list[tuple[str, int, int, int]], set[str]]:
    mv = memoryview(elf_bytes)
    if (layout := parse_elf_layout(mv[:64], len(mv), lambda o, s: mv[o : o + s])) is None:
        return [], set()
    is64, _, _, secs = layout
    xmap = {
        s[5]: list(struct.unpack_from(f"<{s[4] // 4}I", mv, s[3]))
        for s in secs
        if s[1] == 18 and s[3] + s[4] <= len(mv)
    }
    syms, needed, dfmt = [], set(), ("<qq" if is64 else "<ii")
    for si, (_, sh_t, _, off, sz, lk, _, entsz) in enumerate(secs):
        if sh_t not in (2, 6, 11) or off + sz > len(mv) or not (0 <= lk < len(secs)):
            continue
        so, ssz = secs[lk][3], secs[lk][4]
        if so + ssz > len(mv):
            continue
        if sh_t in (2, 11):
            eb, sb_v = mv[off : off + sz], mv[so : so + ssz]
            ents = iter_symtab_entries(eb, sb_v, is64, entsz, xmap.get(si))
            syms.extend((n.split("@", 1)[0], b, t, x) for n, b, t, x, _, _, _ in ents if n)
        else:
            dstr, step = bytes(mv[so : so + ssz]), max(entsz, struct.calcsize(dfmt))
            for pos in range(off, off + sz - step + 1, step):
                d_tag, d_val = struct.unpack_from(dfmt, mv, pos)
                if d_tag == 0:
                    break
                if d_tag == 1 and (sn := read_cstr(dstr, d_val)):
                    needed.add(sn)
    return syms, needed


def _discover_compilers_from_build(build_dir: Optional[Path]) -> tuple[str, str, set[str]]:
    cxx = os.environ.get("CXX") or shutil.which("c++") or shutil.which("g++") or ""
    nvcc = os.environ.get("CUDACXX") or shutil.which("nvcc") or ""
    ext_ns: set[str] = set(_FALLBACK_EXT_NAMESPACES)
    saw_cxx = saw_cuda = False
    if build_dir and (cm_cache := build_dir / "CMakeCache.txt").is_file():
        for ln in cm_cache.read_text(encoding="utf-8", errors="ignore").splitlines():
            if (
                ln.startswith("CMAKE_CXX_COMPILER:")
                and "=" in ln
                and (v := ln.split("=", 1)[1].strip())
            ):
                cxx, saw_cxx = v, True
            elif (
                ln.startswith("CMAKE_CUDA_COMPILER:")
                and "=" in ln
                and (v := ln.split("=", 1)[1].strip())
            ):
                nvcc, saw_cuda = v, True
    cc_json = (build_dir / "compile_commands.json") if build_dir and build_dir.is_dir() else None
    if not (cc_json and cc_json.is_file()):
        return cxx, nvcc, ext_ns
    try:
        for ent in json.loads(cc_json.read_text(encoding="utf-8", errors="ignore")):
            if not isinstance(ent, dict):
                continue
            cmd_str, f_str, args_v = (
                ent.get("command") or "",
                ent.get("file") or "",
                ent.get("arguments"),
            )
            try:
                toks = (
                    shlex.split(cmd_str)
                    if cmd_str
                    else ([str(x) for x in args_v if x] if isinstance(args_v, list) else [])
                )
            except ValueError:
                continue
            if not toks:
                continue
            exe = next(
                (t for t in toks if not t.endswith(("ccache", "sccache")) and "=" not in t), ""
            )
            if f_str.endswith(".cu") and exe and not saw_cuda:
                nvcc, saw_cuda = exe, True
            elif f_str.endswith((".cpp", ".cc")) and exe and not saw_cxx:
                cxx, saw_cxx = exe, True
            for j, tok in enumerate(toks):
                inc = toks[j + 1] if (tok == "-isystem" and j + 1 < len(toks)) else tok[8:]
                if (tok == "-isystem" or (tok.startswith("-isystem") and len(tok) > 8)) and inc:
                    ext_ns.update(ns for mk, ns in _ISYSTEM_NS_MAP if mk in inc.lower())
    except Exception:
        pass
    return cxx, nvcc, ext_ns


def _compile_canary_elf(
    compiler: str, src_name: str, src: str, flags: list[str], timeout_s: int = 20
) -> tuple[list[tuple[str, int, int, int]], set[str]]:
    if not compiler or not shutil.which(compiler):
        return [], set()
    rkw: dict[str, Any] = {"capture_output": True, "timeout": timeout_s, "check": False}
    with tempfile.TemporaryDirectory(prefix="cbts_probe_") as td:
        sf, of, sof = Path(td) / src_name, Path(td) / "c.o", Path(td) / "c.so"
        sf.write_text(src, encoding="utf-8")
        rc = subprocess.run([compiler, *flags, "-c", str(sf), "-o", str(of)], **rkw).returncode
        if rc != 0 or not of.is_file():
            return [], set()
        syms, _ = _parse_canary_elf(of.read_bytes())
        rso = subprocess.run([compiler, "-shared", str(of), "-o", str(sof)], **rkw)
        ok = rso.returncode == 0 and sof.is_file()
        return syms, (_parse_canary_elf(sof.read_bytes())[1] if ok else set())


@functools.lru_cache(maxsize=8)
def _probe_compiler_canaries_cached(
    cxx: str, nvcc: str
) -> tuple[dict[str, tuple[str, ...]], frozenset[str]]:
    clones, stubs = set(_FALLBACK_CLONE_SUFFIXES), set(_FALLBACK_CUDA_STUB_MARKERS)
    s_init, nv_sti = list(_FALLBACK_SYNTH_INIT_PATTERNS), list(_FALLBACK_NVCC_STI_PATTERNS)
    cu_rt, ig_data = set(_FALLBACK_CUDA_RT_PREFIXES), list(_FALLBACK_IGNORED_DATA_PATTERNS)
    c_abi, w_undef = set(_FALLBACK_CXX_ABI_PREFIXES), set(_FALLBACK_WEAK_UNDEF_PREFIXES)

    cxx_src = (
        "#include <iostream>\n"
        "__attribute__((noinline)) static int cbts_clone_probe(int a, int b) { return a + (b * 0); }\n"
        "static int s_cbts_canary = ([]() { return cbts_clone_probe(7, 42); })();\n"
        "int cbts_export_entry(int x) {\n"
        "    int* p = new int(x + s_cbts_canary + cbts_clone_probe(x, 99));\n"
        "    int v = *p; delete p; return v;\n}\n"
    )
    c_flags = ["-std=c++17", "-O3", "-fPIC"]
    cxx_syms, need_cxx = _compile_canary_elf(cxx, "c.cpp", cxx_src, c_flags, 15)
    init_mks = ("GLOBAL__", "init", "sub_I", "__sti")
    abi_pfxs = ("_Zn", "_Zd", "__cxa_", "__gxx_", "_Unwind_")
    for nm, bind, st_type, shndx in cxx_syms:
        if "cbts_clone_probe" in nm and "." in nm:
            clones.update(p for p in nm.split(".")[1:] if p and not p.isdigit())
        if shndx != 0 and st_type == 2 and "cbts_" not in nm and any(k in nm for k in init_mks):
            mh = re.match(r"^(_GLOBAL__[A-Za-z0-9_]+?[_.]|__cxx_global_var_init)", nm)
            if mh and (pt := re.escape(mh.group(1))) not in s_init:
                s_init.append(pt)
        if shndx == 0:
            if bind == 2 and not any(nm.startswith(w) for w in w_undef):
                w_undef.add(nm[:8] if nm.startswith("__") else nm)
            elif nm.startswith(abi_pfxs) and not any(nm.startswith(a) for a in c_abi):
                c_abi.add(nm[:6])
        elif st_type == 1 and "ioinit" in nm and (pio := re.escape(nm)) not in ig_data:
            ig_data.append(pio)

    cu_src = (
        "static __global__ void cbts_kern_probe(int* o) { *o = 1; }\n"
        "void cbts_host(int* o) { cbts_kern_probe<<<1, 1>>>(o); }\n"
    )
    cu_syms, need_cu = _compile_canary_elf(nvcc, "c.cu", cu_src, ["-O2", "-Xcompiler=-fPIC"], 25)
    for nm, _bind, st_type, shndx in cu_syms:
        if shndx == 0 and any(k in nm for k in ("cudaRegister", "cudaUnregister", "nv_cuda")):
            mrt = re.match(r"^(__[A-Za-z0-9_]+?(?:Register|Unregister))", nm)
            cu_rt.add(mrt.group(1) if mrt else nm)
        elif shndx != 0 and st_type == 2 and "cbts_" not in nm:
            if "cudaRegisterAll" in nm or "__sti__" in nm:
                pat = rf"(?:_ZL\d+)?{re.escape(re.sub(r'^_ZL\d+', '', nm).rstrip('v'))}"
                for lst in (nv_sti, s_init):
                    if pat not in lst:
                        lst.append(pat)
        if "cbts_kern_probe" in nm:
            if mst := re.search(r"(__[A-Za-z0-9_]*stub[A-Za-z0-9_]*?_)", nm):
                stubs.add(mst.group(1))

    keys = (
        "clone_suffixes synth_init_patterns nvcc_sti_patterns cuda_stub_markers "
        "cuda_rt_prefixes ignored_init_data_patterns cxx_abi_prefixes sys_weak_undef_prefixes"
    ).split()
    v1 = (tuple(sorted(clones)), tuple(s_init), tuple(nv_sti), tuple(sorted(stubs)))
    vals = (*v1, tuple(sorted(cu_rt)), tuple(ig_data), tuple(sorted(c_abi)), tuple(sorted(w_undef)))
    return dict(zip(keys, vals)), frozenset(need_cxx | need_cu)


def _discover_repo_identity(
    repo_root: Optional[Path], ns_pat: str = ""
) -> tuple[frozenset[str], frozenset[str]]:
    pkgs, markers = set(), set()
    for m in re.finditer(r"([A-Za-z][A-Za-z0-9_]*?)_(?:ABI_)?(?:NAMESPACE|NS)_", ns_pat):
        s = m.group(1).lower()
        markers.update((s, s.replace("_", "")))
    if repo_root is not None and repo_root.is_dir():
        try:
            for d in repo_root.iterdir():
                if d.is_dir() and not d.name.startswith(".") and d.name not in _NON_SRC_TOP:
                    if (d / "__init__.py").is_file():
                        pkgs.add(d.name)
            cpp_d = repo_root / "cpp"
            if cpp_d.is_dir():
                skip_c = {"include", "kernels", "cmake", *_NON_SRC_TOP}
                for d in cpp_d.iterdir():
                    if d.is_dir() and not d.name.startswith(".") and d.name not in skip_c:
                        pkgs.add(d.name)
            cm_pat = r"\bproject\s*\(\s*([A-Za-z_][A-Za-z0-9_-]*)|\b([A-Za-z][A-Za-z0-9_]*)_ABI_NAMESPACE\b"
            for cm in (repo_root / "CMakeLists.txt", cpp_d / "CMakeLists.txt"):
                if cm.is_file():
                    raw_cm = cm.read_text(encoding="utf-8", errors="ignore")
                    for pm in re.finditer(cm_pat, raw_cm, re.I):
                        tok = (pm.group(1) or pm.group(2)).lower().replace("-", "_")
                        markers.update((tok, tok.replace("_", "")))
        except OSError:
            pass
    for pk in pkgs:
        markers.update((pk.lower(), pk.lower().replace("_", "")))
    return frozenset(pkgs), frozenset(m for m in markers if len(m) >= 3)


@functools.lru_cache(maxsize=2)
def _probe_proc_maps() -> tuple[str, ...]:
    mapped: list[str] = []
    try:
        for ln in Path("/proc/self/maps").read_text(encoding="utf-8", errors="ignore").splitlines():
            if len(pts := ln.split(None, 5)) >= 6 and pts[5].startswith("/"):
                mapped.append(pts[5].split(" (deleted)", 1)[0].strip())
    except OSError:
        pass
    return tuple(dict.fromkeys(mapped))


def _resolve_external_so_prefixes(
    rroot: Optional[Path],
    mapped: Iterable[str],
    needed: Iterable[str],
    pkgs: frozenset[str],
    mks: frozenset[str],
) -> tuple[str, ...]:
    pfxs = list(_FALLBACK_EXT_SO_PREFIXES)

    def _add(base: str) -> None:
        low = base.lower()
        if ".so" not in base or low.startswith("mv2_") or any(t in low for t in mks):
            return
        stem = "ld-linux" if base.startswith("ld-linux") else f"{base.split('.so', 1)[0]}.so"
        if stem.startswith(("lib", "ld-")) and not any(stem.startswith(p) for p in pfxs):
            pfxs.append(stem)

    for sn in sorted(needed):
        _add(posixpath.basename(sn))
    for p in mapped:
        if any(f"/{pk}/" in p for pk in pkgs):
            continue
        if rroot is not None:
            try:
                rp = Path(p).resolve()
                if rp == rroot or rroot in rp.parents:
                    continue
            except OSError:
                continue
        _add(posixpath.basename(p))
    return tuple(pfxs)


def discover_namespace_macro_pattern(repo_root: Path) -> str:
    """Scan `cpp/include/**/*.h` for object-like `#define <NAME> namespace ... {` / `}` wrappers."""
    inc_root = repo_root.resolve() / "cpp" / "include"
    if not inc_root.is_dir():
        return _FALLBACK_NS_MACRO_PATTERN
    defs: list[tuple[str, str]] = []
    cmt_re = re.compile(r"/\*.*?\*/|//[^\n]*", re.S)
    def_re = re.compile(r"^\s*#\s*define\s+([A-Z][A-Z0-9_]*)(?!\()\s*(.*)$", re.M)
    for dp, dirs, fns in os.walk(str(inc_root)):
        dirs[:] = [d for d in dirs if d not in _SKIP_DIRS]
        for fn in (f for f in sorted(fns) if f.endswith(_HDR_EXTS)):
            try:
                raw = (Path(dp) / fn).read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if any(k in raw for k in ("namespace", "NAMESPACE", "_NS")):
                clean = cmt_re.sub(" ", raw).replace("\\\r\n", " ").replace("\\\n", " ")
                defs.extend(
                    (m.group(1), b) for m in def_re.finditer(clean) if (b := m.group(2).strip())
                )

    accepted, stems = set(), set()
    tok_re = re.compile(r"[A-Za-z_][A-Za-z0-9_:]*|[{}]|\S")
    open_sfx, close_sfx = re.compile(r"_(?:BEGIN|OPEN|START)$"), re.compile(r"_(?:END|CLOSE|STOP)$")
    changed = True
    while changed:
        changed = False
        for nm, body in defs:
            if nm in accepted or not (toks := tok_re.findall(body)):
                continue
            end_ok = bool(close_sfx.search(nm) and close_sfx.sub("", nm) in stems)
            is_end = toks == ["}"] and (end_ok or nm.endswith(("_NAMESPACE_END", "_NS_END")))
            tok_ok = all(
                t in ("{", "}", "inline", "namespace") or t[0].isalpha() or t[0] == "_"
                for t in toks
            )
            ref_ok = ("namespace" in toks and "{" in toks) or (
                ("{" in toks or "}" in toks) and any(t in accepted for t in toks)
            )
            if is_end or (tok_ok and ref_ok):
                accepted.add(nm)
                if not is_end and open_sfx.search(nm):
                    stems.add(open_sfx.sub("", nm))
                changed = True
    return (
        rf"\b(?:{'|'.join(sorted(accepted))})\b(?!\s*\()"
        if accepted
        else _FALLBACK_NS_MACRO_PATTERN
    )


def _collapse_driver_prefix(rel_p: str, *, is_dir: bool = False) -> str:
    pts = [p for p in rel_p.split("/") if p]
    for ki in (1, 2):
        if pts[:1] == ["cpp"] and len(pts) > ki + 1 and pts[ki] == "kernels":
            if is_dir or len(pts) > ki + 2:
                return "/".join(pts[: ki + 2]) + "/"
    return f"{rel_p.rstrip('/')}/" if is_dir else rel_p


def _git_grep_rel_paths(repo_root: Path, args: list[str]) -> Optional[list[str]]:
    if not (repo_root / ".git").exists() or not shutil.which("git"):
        return None
    cmd = ["git", "-C", str(repo_root), "grep", "--untracked", "-I", "-l", *args]
    pr = subprocess.run(cmd, capture_output=True, text=True, timeout=20, check=False)
    ls = [s for ln in pr.stdout.splitlines() if (s := ln.strip())]
    return ls if pr.returncode in (0, 1) else None


def _is_skipped_scan_dir(name: str, parent_dir: Optional[str] = None) -> bool:
    if name in _SKIP_DIRS or name.startswith(("build_", "build-", "build.")):
        return True
    if parent_dir is None:
        return False
    cand = os.path.join(parent_dir, name)
    return os.path.exists(os.path.join(cand, "CMakeCache.txt")) or os.path.exists(
        os.path.join(cand, "build.ninja")
    )


def discover_driver_wrapper_prefixes(repo_root: Path) -> tuple[str, ...]:
    """Scan `cpp/` and linked NVRTC/cubin kernel subtrees for `CUDADriverWrapper` launch paths."""
    rroot, cpp_dir = repo_root.resolve(), repo_root.resolve() / "cpp"
    if not cpp_dir.is_dir():
        return ()
    pat = r"(CUDADriverWrapper|cudaDriverWrapper|cuLaunchKernel|cuGetProcAddress)"
    n_re = re.compile(rf"\b(?:{pat}|cuLaunchKernelEx)\b")
    if (gh := _git_grep_rel_paths(rroot, ["-E", pat, "--", "cpp"])) is None:
        gh = []
        for dp, dirs, files in os.walk(str(cpp_dir)):
            dirs[:] = [d for d in dirs if not _is_skipped_scan_dir(d)]
            for fn in (f for f in files if f.endswith(_NATIVE_SCAN_EXTS)):
                fp = Path(dp) / fn
                try:
                    if n_re.search(fp.read_text(encoding="utf-8", errors="ignore")):
                        gh.append(_rel_posix(fp, rroot))
                except OSError:
                    continue
    found = {
        _collapse_driver_prefix(posixpath.normpath(r))
        for r in gh
        if r.endswith(_NATIVE_SCAN_EXTS) and not any(_is_skipped_scan_dir(p) for p in r.split("/"))
    }
    for kd_root in [c.rstrip("/") for c in sorted(found) if c.endswith("/")]:
        for cm_p in (rroot / kd_root).rglob("CMakeLists.txt"):
            try:
                cm_txt = re.sub(r"#[^\n]*", "", cm_p.read_text(encoding="utf-8", errors="ignore"))
            except OSError:
                continue
            for m_k in re.finditer(r"(?:cpp/)?(kernels/[A-Za-z0-9_]+)\b", cm_txt):
                cand_kd = rroot / "cpp" / m_k.group(1)
                if cand_kd.is_dir():
                    found.add(_collapse_driver_prefix(f"cpp/{m_k.group(1)}", is_dir=True))
    return tuple(sorted(found))


def _ok_src_tgt(p: str, valid_roots: frozenset[str]) -> bool:
    pts = [s for s in p.split("/") if s and s != "*"]
    if not pts or "/" not in p:
        return False
    if (pts[0] not in valid_roots) if valid_roots else (pts[0] in _NON_SRC_TOP):
        return False
    if len(pts) == 1:
        return bool(_SRC_EXT_RE.search(pts[0]))
    if pts[0] == "cpp" and len(pts) == 2 and pts[1] != "include":
        return bool(_SRC_EXT_RE.search(pts[1]))
    return True


def _extract_literal_repo_refs(
    tree: ast.Module, valid_roots: frozenset[str], rroot: Path, *, depth: int = 0
) -> set[str]:
    refs: set[str] = set()
    var_lits: dict[str, str] = {}

    def _flat_div(n: ast.AST, *, allow_root_name: bool = True) -> Optional[str]:
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            return n.value.strip().replace("\\", "/")
        if isinstance(n, ast.Name):
            return var_lits[n.id] if n.id in var_lits else ("" if allow_root_name else None)
        if (
            isinstance(n, ast.Subscript)
            and isinstance(n.value, ast.Attribute)
            and n.value.attr == "parents"
        ) or (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == "resolve"
        ):
            return "" if allow_root_name else None
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div):
            lp, rp = (
                _flat_div(n.left, allow_root_name=True),
                _flat_div(n.right, allow_root_name=False),
            )
            return (
                f"{lp.strip('/')}/{rp.strip('/')}".strip("/")
                if (lp is not None and rp is not None)
                else None
            )
        return None

    for st in tree.body:
        if (
            isinstance(st, ast.Assign)
            and len(st.targets) == 1
            and isinstance(st.targets[0], ast.Name)
        ):
            if fv := _flat_div(st.value):
                var_lits[st.targets[0].id] = fv

    str_cands, iterdir_dirs, rglob_dirs = set(), set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            str_cands.add(node.value.strip().replace("\\", "/"))
        elif (
            isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div) and (fv := _flat_div(node))
        ):
            str_cands.add(fv)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if (
                node.func.attr in ("read_text", "read_bytes")
                and isinstance(node.func.value, ast.BinOp)
                and isinstance(node.func.value.op, ast.Div)
            ):
                if _flat_div(node.func.value) is None and (dv := _flat_div(node.func.value.left)):
                    dv_c = posixpath.normpath(dv).removeprefix("./").rstrip("/")
                    str_cands.add(dv_c)
                    iterdir_dirs.add(dv_c)
            elif rv := _flat_div(node.func.value):
                rc_v = posixpath.normpath(rv).removeprefix("./").rstrip("/")
                if node.func.attr in ("iterdir", "rglob", "glob"):
                    (iterdir_dirs if node.func.attr == "iterdir" else rglob_dirs).add(rc_v)
    for raw_s in str_cands:
        if (
            not raw_s
            or len(raw_s) > 240
            or any(ch in raw_s for ch in "\n\r\t ")
            or raw_s.startswith("/")
            or ".." in raw_s.split("/")
        ):
            continue
        clean = posixpath.normpath(raw_s).removeprefix("./")
        if depth == 0 and clean.endswith(".py") and not clean.startswith(("tests/", "jenkins/")):
            sp = rroot / clean
            if sp.is_file():
                with contextlib.suppress(OSError, SyntaxError):
                    refs |= _extract_literal_repo_refs(
                        ast.parse(sp.read_text("utf-8", "ignore")), valid_roots, rroot, depth=1
                    )
        if not _ok_src_tgt(clean, valid_roots) or any(
            _is_skipped_scan_dir(p) for p in clean.split("/")
        ):
            continue
        tp = rroot / clean
        if _SRC_EXT_RE.search(clean):
            refs.add(clean)
        elif (clean.startswith("cpp/") or "/csrc/" in f"{clean}/") and (
            tp.is_dir() or len([s for s in clean.split("/") if s]) >= 3
        ):
            ck = clean.rstrip("/")
            refs.add(f"{ck}/*" if (ck in iterdir_dirs and ck not in rglob_dirs) else f"{ck}/")
    return refs


def discover_source_reading_tests(repo_root: Path) -> dict[str, tuple[str, ...]]:
    """AST-scan `tests/unittest` for tests reading repo `.cu`/`.h`/`.cpp`/`.cuh`/`.py` sources."""
    rroot, ut_root = repo_root.resolve(), repo_root.resolve() / "tests" / "unittest"
    if not ut_root.is_dir():
        return {}
    pkgs, _ = _discover_repo_identity(rroot)
    valid_roots = frozenset({"cpp", *pkgs}) if ((rroot / "cpp").is_dir() or pkgs) else frozenset()
    gargs = (
        "--all-match -E -e (read_text|read_bytes|open\\() -e "
        "(cpp|csrc|spec_from_file_location) -- tests/unittest"
    ).split()
    if (git_ut := _git_grep_rel_paths(rroot, gargs)) is not None:
        cands = [
            rroot / r
            for r in sorted(git_ut)
            if posixpath.basename(r).startswith("test_") and r.endswith(".py") and "/cbts/" not in r
        ]
    else:
        cands = []
        for dp, dirs, files in os.walk(str(ut_root)):
            dirs[:] = [d for d in dirs if d != "cbts"]
            cands.extend(
                Path(dp) / fn
                for fn in sorted(files)
                if fn.startswith("test_") and fn.endswith(".py")
            )

    p2t: dict[str, set[str]] = {}
    for fp in cands:
        try:
            raw = fp.read_text(encoding="utf-8", errors="ignore")
            has_r = any(k in raw for k in ("read_text", "read_bytes", "open("))
            tree = ast.parse(raw) if has_r else None
        except (OSError, SyntaxError):
            continue
        if tree is None:
            continue
        refs = _extract_literal_repo_refs(tree, valid_roots, rroot)
        if not refs or not any(p.startswith("cpp/") or "/csrc/" in p for p in refs):
            continue
        rel_r = _rel_posix(fp, rroot)
        uts = {rel_r[len("tests/") :]}
        if len(refs) > 1 and (
            any("/csrc/" in p for p in refs) or any(p.endswith(".py") for p in refs)
        ):
            sibs = sorted(fp.parent.glob("test_*.py"))
            if len(sibs) <= 4:
                uts.update(_rel_posix(s, rroot)[len("tests/") :] for s in sibs)
        for rp in refs:
            p2t.setdefault(rp, set()).update(uts)
    return {k: tuple(sorted(v)) for k, v in sorted(p2t.items())}


def expand_py_generator_imports(seeds: Iterable[str], rroot: Path) -> set[str]:
    """Transitively expand repo-local Python generator scripts with imported repo `.py` modules."""
    out, rres = set(seeds), rroot.resolve()
    dq = deque(
        s
        for s in seeds
        if s.endswith(".py")
        and (not s.startswith("tensorrt_llm/") or "/csrc/" in s)
        and not s.startswith("tests/")
        and "/tests/" not in f"/{s}"
    )

    def _add_py(cand: Path, leaf_ok: bool = False) -> None:
        with contextlib.suppress(ValueError):
            if (
                cand.is_file()
                and (rp := cand.resolve().relative_to(rres).as_posix()) not in out
                and not rp.startswith(("tests/", "jenkins/", "cpp/tests/"))
                and "/tests/" not in f"/{rp}"
                and "/_deps/" not in f"/{rp}"
            ):
                if not rp.startswith("tensorrt_llm/") or "/csrc/" in rp:
                    out.add(rp)
                    dq.append(rp)
                elif (leaf_ok and not rp.endswith("/__init__.py")) or rp.endswith("/__init__.py"):
                    out.add(rp)
                if rp.startswith("tensorrt_llm/"):
                    anc = posixpath.dirname(rp)
                    while anc and anc.startswith("tensorrt_llm"):
                        if (rres / anc / "__init__.py").is_file():
                            out.add(f"{anc}/__init__.py")
                        anc = posixpath.dirname(anc)

    while dq:
        gp_s = dq.popleft()
        sdir = posixpath.dirname(gp_s)
        pts = [p for p in sdir.split("/") if p]
        with contextlib.suppress(OSError, SyntaxError):
            gt = ast.parse((rres / gp_s).read_text(encoding="utf-8", errors="ignore"))
            sub_b = [
                d.relative_to(rres).as_posix()
                for d in (
                    sorted((rres / sdir).iterdir()) if sdir and (rres / sdir).is_dir() else ()
                )
                if d.is_dir() and not _is_skipped_scan_dir(d.name)
            ]
            bases = list(dict.fromkeys([sdir, "", *sub_b]))
            for gn in ast.walk(gt):
                if (
                    isinstance(gn, ast.Constant)
                    and isinstance(gn.value, str)
                    and gn.value.endswith(".py")
                    and "/" in gn.value
                    and " " not in gn.value
                ):
                    for b in (sdir, ""):
                        _add_py(rres / b / gn.value if b else rres / gn.value, True)
                elif isinstance(gn, (ast.Import, ast.ImportFrom)):
                    lvl = getattr(gn, "level", 0) or 0
                    mp = (
                        (gn.module or "").replace(".", "/")
                        if isinstance(gn, ast.ImportFrom)
                        else ""
                    )
                    ib = (
                        ["/".join(pts[: len(pts) - lvl + 1])]
                        if (lvl and lvl - 1 <= len(pts))
                        else ([] if lvl else bases)
                    )
                    mrs = (
                        [a.name.replace(".", "/") for a in gn.names if a.name != "*"]
                        if isinstance(gn, ast.Import)
                        else [
                            *([mp] if mp else []),
                            *(f"{mp}/{a.name}".lstrip("/") for a in gn.names if a.name != "*"),
                        ]
                    )
                    for b in ib:
                        for mr in mrs:
                            _add_py(rres / f"{b}/{mr}.py".lstrip("/"), True)
                            _add_py(rres / f"{b}/{mr}/__init__.py".lstrip("/"))
    for rp_o in list(out):
        if rp_o.endswith(".py"):
            anc_p = posixpath.dirname(rp_o)
            while anc_p:
                if (rres / anc_p / "__init__.py").is_file():
                    out.add(f"{anc_p}/__init__.py")
                anc_p = posixpath.dirname(anc_p)
    return out


def probe_toolchain_facts(
    repo_root: Optional[str | Path] = None,
    build_dir: Optional[str | Path] = None,
    *,
    run_compiler_canaries: bool = True,
) -> ToolchainFacts:
    """Dynamically probe active C++/CUDA compilers, runtime SONAMEs, and repo couplings."""
    rroot = Path(repo_root).resolve() if repo_root is not None else None
    bdir = Path(build_dir).resolve() if build_dir is not None else None
    has_r = rroot is not None and rroot.is_dir()
    cxx, nvcc, ext_ns = _discover_compilers_from_build(bdir)
    c_pair = (cxx, nvcc) if run_compiler_canaries else ("", "")
    abi, dt_needed = _probe_compiler_canaries_cached(*c_pair)
    ns_pat = discover_namespace_macro_pattern(rroot) if has_r else _FALLBACK_NS_MACRO_PATTERN  # type: ignore[arg-type]
    repo_pkgs, repo_markers = _discover_repo_identity(rroot if has_r else None, ns_pat)
    ext_torch_ns = _FALLBACK_EXT_TORCH_NS
    ext_so = _resolve_external_so_prefixes(
        rroot, _probe_proc_maps(), dt_needed, repo_pkgs, repo_markers
    )
    if has_r and rroot is not None:
        with ThreadPoolExecutor(max_workers=2) as tp_ex:
            f_drv, f_sm = (
                tp_ex.submit(discover_driver_wrapper_prefixes, rroot),
                tp_ex.submit(discover_source_reading_tests, rroot),
            )
        drv, smap = f_drv.result(), f_sm.result()
    else:
        drv, smap = (), {}
    gen_py: set[str] = set()
    if has_r and rroot is not None:
        cpp_root = rroot / "cpp"
        cm_roots = [d for d in (cpp_root, rroot) if d.is_dir()]
        cm_files = [
            *(cpp_root.rglob("CMakeLists.txt") if cpp_root.is_dir() else ()),
            *(cpp_root.rglob("*.cmake") if cpp_root.is_dir() else ()),
            *([rroot / "CMakeLists.txt"] if (rroot / "CMakeLists.txt").is_file() else []),
        ]
        proj_rel = "cpp" if (cpp_root / "CMakeLists.txt").is_file() else ""
        repo_py_by_base: dict[str, list[Path]] = {}
        for p_dp, p_dirs, p_fns in os.walk(rroot):
            p_dirs[:] = [
                d
                for d in p_dirs
                if d not in ("_deps", "tests", "jenkins", ".git", "__pycache__")
                and not d.startswith((".", "build"))
            ]
            for p_fn in p_fns:
                if p_fn.endswith(".py"):
                    repo_py_by_base.setdefault(p_fn, []).append(Path(p_dp, p_fn))
        for cm_f in cm_files:
            rel_cm = cm_f.relative_to(rroot).as_posix()
            if rel_cm.startswith("cpp/tests/") or "/_deps/" in f"/{rel_cm}":
                continue
            with contextlib.suppress(OSError):
                cm_t = cm_f.read_text(encoding="utf-8", errors="ignore")
                cm_dir = cm_f.parent
                local_sets = {
                    ms.group(1): ms.group(2).strip().strip('"')
                    for ms in re.finditer(r"\bset\s*\(\s*([A-Za-z0-9_]+)\s+([^()\n]+)\)", cm_t)
                }
                cm_vars = {
                    "CMAKE_CURRENT_SOURCE_DIR": "",
                    "CMAKE_CURRENT_LIST_DIR": "",
                    "PROJECT_SOURCE_DIR": proj_rel,
                    "TRTLLM_REPO_ROOT_DIR": "",
                    "TRT_LLM_ROOT_DIR": "",
                    "CMAKE_SOURCE_DIR": proj_rel,
                    **local_sets,
                }
                for pm in re.finditer(r"([A-Za-z0-9_./${}-]+\.py)\b", cm_t):
                    raw_py = pm.group(1)
                    for _ in range(4):
                        nxt_py = re.sub(
                            r"\$\{([A-Za-z0-9_]+)\}/?",
                            lambda mv_p: (
                                f"{cm_vars[mv_p.group(1)]}/"
                                if mv_p.group(1) in cm_vars and cm_vars[mv_p.group(1)]
                                else ("" if mv_p.group(1) in cm_vars else mv_p.group(0))
                            ),
                            raw_py,
                        ).lstrip("/")
                        if nxt_py == raw_py:
                            break
                        raw_py = nxt_py
                    cands_py = (
                        repo_py_by_base.get(posixpath.basename(raw_py), [])
                        if "$" in raw_py
                        else [cm_dir / raw_py, *(r / raw_py for r in cm_roots)]
                    )
                    for cand_p in cands_py:
                        if cand_p.is_file():
                            with contextlib.suppress(ValueError):
                                rel_py = cand_p.resolve().relative_to(rroot.resolve()).as_posix()
                                if (
                                    not rel_py.startswith(("tests/", "jenkins/", "cpp/tests/"))
                                    and "/tests/" not in f"/{rel_py}"
                                    and "/_deps/" not in f"/{rel_py}"
                                    and not any(
                                        seg.startswith("build") for seg in rel_py.split("/")
                                    )
                                ):
                                    gen_py.add(rel_py)
                                    if "$" not in raw_py:
                                        break
        gen_py = expand_py_generator_imports(gen_py, rroot)
    kw: dict[str, Any] = {"cxx_compiler": cxx, "cuda_compiler": nvcc, **abi}
    kw.update(external_namespaces=tuple(sorted(ext_ns)), external_torch_namespaces=ext_torch_ns)
    kw.update(external_so_prefixes=ext_so, namespace_macro_pattern=ns_pat)
    kw.update(
        driver_wrapper_prefixes=drv,
        generator_script_inputs=tuple(sorted(gen_py)),
        source_scan_prefix_map=smap,
    )
    return ToolchainFacts(**kw)


@functools.lru_cache(maxsize=8)
def get_cached_repo_facts(repo_root_str: str) -> ToolchainFacts:
    """Cached lightweight repository-coupling probe for `tier.py` when DB metadata is absent."""
    return probe_toolchain_facts(Path(repo_root_str), None, run_compiler_canaries=False)
