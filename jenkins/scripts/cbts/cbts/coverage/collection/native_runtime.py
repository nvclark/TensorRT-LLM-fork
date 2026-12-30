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
"""Four-way runtime cross-language portal and CUDA kernel one-shot probes."""

from __future__ import annotations

import builtins
import contextlib
import contextvars
import ctypes
import enum
import functools
import gc
import importlib.machinery
import importlib.util
import inspect
import itertools as _itertools_mod
import os
import posixpath
import secrets
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import threading
import weakref
from pathlib import Path
from types import (
    BuiltinFunctionType,
    FunctionType,
    GetSetDescriptorType,
    MemberDescriptorType,
    ModuleType,
)
from typing import Any, Callable, Iterable, Iterator, Mapping, Optional

from cbts.coverage.collection.import_watch import ImportCompletionWatcher

NATIVE_PORTAL_SENTINEL = "<native_portal>"
NATIVE_TOUCH_QUALNAME = "<native>"
NATIVE_META_TOUCH_QUALNAME = "<native_meta>"

_PY_TPFLAGS_IMMUTABLETYPE = 1 << 8
_RTLD_NOLOAD = getattr(os, "RTLD_NOLOAD", 4)
_RTLD_DI_LINKMAP = 2
_DEFAULT_REPO_PREFIX = os.path.realpath(Path(__file__).resolve().parents[6]).rstrip("/") + "/"

_ORIG_CDLL_INIT = ctypes.CDLL.__init__
_ORIG_CDLL_GETITEM = ctypes.CDLL.__getitem__
_CDLL_HOOK_BYPASS = threading.local()

_BUNDLED_EXTERNAL_LIB_SEGMENTS = tuple(
    f"/tensorrt_llm/libs/{d}/" for d in ("ucx", "nixl", "nvshmem")
)
_BUILTIN_TORCH_NAMESPACES: frozenset[str] = frozenset(
    "aten prim prims profiler inductor quantized c10d c10d_functional torchvision torchaudio _c10d_functional".split()
)
_STDLIB_ROOT_MODULES: frozenset[str] = sys.stdlib_module_names | frozenset(sys.builtin_module_names)
_BUILTIN_TYPES: frozenset[type] = frozenset(
    v for v in vars(builtins).values() if isinstance(v, type)
)
_PICKLE_HOOK_NAMES = frozenset("__getstate__ __setstate__ __reduce__ __reduce_ex__".split())
_OBJECT_DEFAULT_PICKLE_HOOKS = tuple(
    h for n in _PICKLE_HOOK_NAMES if (h := getattr(object, n, None)) is not None
)

_CPP_BUILTIN_NS = ", ".join(f'"{ns}"' for ns in sorted(_BUILTIN_TORCH_NAMESPACES))
TORCH_DISPATCH_EXT_CPP = f"""#include <ATen/record_function.h>
#include <c10/core/impl/TorchDispatchModeTLS.h>
#include <torch/extension.h>
#include <atomic>
#include <cstring>
#include <mutex>
#include <string>
#include <string_view>
#include <unistd.h>
#include <unordered_set>
namespace {{
std::mutex g_mu; std::unordered_set<std::string> g_ops; at::CallbackHandle g_h = 0; std::atomic<pid_t> g_pid{{0}};
bool is_custom_op(const char* nm) {{
    const char* s = nm ? std::strstr(nm, "::") : nullptr;
    static const std::unordered_set<std::string_view> kB = {{{_CPP_BUILTIN_NS}}};
    return s && kB.find(std::string_view(nm, static_cast<size_t>(s - nm))) == kB.end();
}}
bool t_is_meta(const at::Tensor& t) {{
    if (!t.defined()) return false;
    if (t.is_meta() || t.key_set().has(c10::DispatchKey::Python)
        || t.key_set().has(c10::DispatchKey::PythonTLSSnapshot)) return true;
    return false;
}}
bool iv_is_meta(const c10::IValue& v, int d = 0) {{
    if (d > 8) return true;
    if (v.isSymInt() || v.isSymFloat() || v.isSymBool()) return true;
    if (v.isTensor()) return t_is_meta(v.toTensor());
    if (v.isDevice()) return v.toDevice().is_meta();
    if (v.isString()) {{
        std::string_view sv = v.toStringView();
        if (sv == "meta") return true;
        if (sv.size() > 5 && sv.substr(0, 5) == "meta:") {{
            bool all_d = true;
            for (size_t i = 5; i < sv.size(); ++i) if (sv[i] < '0' || sv[i] > '9') {{ all_d = false; break; }}
            if (all_d) return true;
        }}
        return false;
    }}
    if (v.isTensorList()) {{ for (const auto& t : v.toTensorList()) if (t_is_meta(t)) return true; return false; }}
    if (v.isList()) {{ for (const auto& e : v.toListRef()) if (iv_is_meta(e, d + 1)) return true; return false; }}
    if (v.isTuple()) {{
        for (const auto& e : v.toTupleRef().elements()) if (iv_is_meta(e, d + 1)) return true;
        return false;
    }}
    if (v.isGenericDict()) {{
        for (const auto& kv : v.toGenericDict()) {{
            if (iv_is_meta(kv.key(), d + 1) || iv_is_meta(kv.value(), d + 1)) return true;
        }}
        return false;
    }}
    return false;
}}
bool rf_is_meta(const at::RecordFunction& fn) {{
    if (c10::impl::TorchDispatchModeTLS::any_modes_set()
        || c10::impl::TorchDispatchModeTLS::get_mode(c10::impl::TorchDispatchModeKey::FAKE).has_value()) {{
        return true;
    }}
    for (const auto& iv : fn.inputs()) if (iv_is_meta(iv)) return true;
    for (const auto& kv : fn.kwinputs()) if (iv_is_meta(kv.second)) return true;
    return false;
}}
struct CbtsObsCtx : public at::ObserverContext {{
    std::string nm;
    bool in_meta = false;
    bool done = false;
    CbtsObsCtx(const char* n, bool m) : nm(n ? n : ""), in_meta(m) {{}}
    ~CbtsObsCtx() override {{
        if (!done && !nm.empty() && getpid() == g_pid.load(std::memory_order_relaxed)) {{
            std::lock_guard<std::mutex> lk(g_mu);
            g_ops.emplace((in_meta ? "torch_op_meta:" : "torch_op:") + nm);
        }}
    }}
}};
void install_cbts_callback() {{
    pid_t cur = getpid(); if (g_h && g_pid.load(std::memory_order_relaxed) == cur) return;
    g_pid.store(cur, std::memory_order_relaxed); if (g_h) return;
    g_h = at::addGlobalCallback(at::RecordFunctionCallback(
        [](const at::RecordFunction& fn) -> std::unique_ptr<at::ObserverContext> {{
            if (getpid() == g_pid.load(std::memory_order_relaxed) && is_custom_op(fn.name())) {{
                return std::make_unique<CbtsObsCtx>(fn.name(), rf_is_meta(fn));
            }}
            return nullptr;
        }}, [](const at::RecordFunction& fn, at::ObserverContext* ctx) {{
            auto* c = static_cast<CbtsObsCtx*>(ctx);
            if (!c || c->done) return;
            c->done = true;
            if (getpid() != g_pid.load(std::memory_order_relaxed)) return;
            bool m = c->in_meta;
            if (!m) {{ for (const auto& ov : fn.outputs()) if (iv_is_meta(ov)) {{ m = true; break; }} }}
            std::lock_guard<std::mutex> lk(g_mu);
            g_ops.emplace((m ? "torch_op_meta:" : "torch_op:") + c->nm);
        }}).needsInputs(true).needsOutputs(true).scopes({{at::RecordScope::FUNCTION}}));
}}
pybind11::list drain_cbts_ops() {{
    if (getpid() != g_pid.load(std::memory_order_relaxed)) return pybind11::list();
    std::lock_guard<std::mutex> lk(g_mu); pybind11::list out;
    for (const auto& op : g_ops) out.append(pybind11::str(op));
    g_ops.clear(); return out;
}}
}} // namespace
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {{
    m.def("install", &install_cbts_callback); m.def("drain", &drain_cbts_ops);
}}
"""


def _safe_fspath_str(raw: object) -> str:
    if isinstance(raw, os.PathLike):
        try:
            raw = os.fspath(raw)
        except Exception:
            return ""
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="surrogateescape")
    return raw if isinstance(raw, str) else ""


def _try_setattr(target: object, name: str, val: object) -> None:
    with contextlib.suppress(Exception):
        setattr(target, name, val)


class _LinkMap(ctypes.Structure):
    _fields_ = [("l_addr", ctypes.c_void_p), ("l_name", ctypes.c_char_p)]


class _DlInfo(ctypes.Structure):
    _fields_ = [
        ("dli_fname", ctypes.c_char_p),
        ("dli_fbase", ctypes.c_void_p),
        ("dli_sname", ctypes.c_char_p),
        ("dli_saddr", ctypes.c_void_p),
    ]


_DL_LOCK = threading.Lock()
_DL_STATE: Optional[tuple[Optional[ctypes.CDLL], Optional[Callable], Optional[Callable]]] = None


def _with_cdll_bypass(fn: Callable, *args):
    prev = getattr(_CDLL_HOOK_BYPASS, "active", False)
    _CDLL_HOOK_BYPASS.active = True
    try:
        return fn(*args)
    finally:
        _CDLL_HOOK_BYPASS.active = prev


def _dl_resolver() -> tuple[Optional[ctypes.CDLL], Optional[Callable], Optional[Callable]]:
    global _DL_STATE
    if _DL_STATE is not None:
        return _DL_STATE
    with _DL_LOCK:
        if _DL_STATE is None:
            raw: Optional[ctypes.CDLL] = None
            fns: list[Optional[Callable]] = [None, None]
            with contextlib.suppress(Exception):
                raw = object.__new__(ctypes.CDLL)
                _with_cdll_bypass(_ORIG_CDLL_INIT, raw, None, ctypes.DEFAULT_MODE)
                specs = (
                    ("dlinfo", [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]),
                    ("dladdr", [ctypes.c_void_p, ctypes.POINTER(_DlInfo)]),
                )
                for idx, (sym, argtypes) in enumerate(specs):
                    with contextlib.suppress(Exception):
                        fn = _with_cdll_bypass(_ORIG_CDLL_GETITEM, raw, sym)
                        fn.argtypes, fn.restype = argtypes, ctypes.c_int
                        with contextlib.suppress(Exception):
                            object.__getattribute__(fn, "__dict__")["_cbts_portal_key"] = ""
                        fns[idx] = fn
            _DL_STATE = (raw, fns[0], fns[1])
        return _DL_STATE


def _lookup_proc_maps_path(
    *, contain_addr: Optional[int] = None, base_addr: Optional[int] = None
) -> str:
    with contextlib.suppress(Exception):
        with open("/proc/self/maps", encoding="utf-8", errors="replace") as maps_fh:
            for line in maps_fh:
                parts = line.split(None, 5)
                if len(parts) < 6 or not (raw_path := parts[5].strip()) or raw_path.startswith("["):
                    continue
                start_s, sep, end_s = parts[0].partition("-")
                if not sep:
                    continue
                start, end = int(start_s, 16), int(end_s, 16)
                if (contain_addr is not None and start <= contain_addr < end) or (
                    base_addr is not None and start == base_addr
                ):
                    return os.path.realpath(raw_path.removesuffix(" (deleted)"))
    return ""


def _verified_file(primary: str, fallback: str = "") -> str:
    if primary and os.path.isfile(primary):
        return primary
    return os.path.realpath(fallback) if fallback and os.path.isfile(fallback) else ""


def _resolve_symbol_mapped_path(func_addr: Optional[int]) -> tuple[str, str]:
    if not func_addr:
        return "", ""
    _, _, dladdr_fn = _dl_resolver()
    sname, fname, fbase = "", "", 0
    if dladdr_fn is not None:
        with contextlib.suppress(Exception):
            info = _DlInfo()
            if dladdr_fn(ctypes.c_void_p(func_addr), ctypes.byref(info)) != 0:
                sname, fname, fbase = (
                    _safe_fspath_str(info.dli_sname),
                    _safe_fspath_str(info.dli_fname),
                    info.dli_fbase or 0,
                )
    mapped = _lookup_proc_maps_path(contain_addr=func_addr) or (
        _lookup_proc_maps_path(base_addr=fbase) if fbase else ""
    )
    return _verified_file(mapped, fname if fname and os.path.isabs(fname) else ""), sname


def _find_compiler(env_var: str, candidates: tuple[str, ...], target: str) -> str:
    if found := os.environ.get(env_var) or next(
        (p for c in candidates if (p := shutil.which(c))), None
    ):
        return found
    names = ", ".join(f"`{c}`" for c in candidates[:-1]) + f", or `{candidates[-1]}`"
    raise RuntimeError(f"Cannot build {target}: no compiler ({names}) found on PATH")


@contextlib.contextmanager
def _shared_output(out_so: str | Path) -> Iterator[Path]:
    out_path = Path(out_so)
    existed = out_path.parent.exists()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not existed:
        with contextlib.suppress(OSError):
            os.chmod(out_path.parent, 0o1777)
    with tempfile.NamedTemporaryFile(
        prefix=f".tmp-{out_path.name}.", dir=out_path.parent, delete=False
    ) as tmp:
        tmp_so = Path(tmp.name)
    try:
        yield tmp_so
        if not tmp_so.stat().st_size:
            raise OSError(f"Empty shared library: {tmp_so}")
        with contextlib.suppress(OSError):
            os.chmod(tmp_so, 0o755)
        os.replace(tmp_so, out_path)
    finally:
        with contextlib.suppress(OSError):
            tmp_so.unlink(missing_ok=True)


def _atomic_compile_shared(cmd_builder: Callable[[Path], list[str]], out_so: str | Path) -> Path:
    with _shared_output(out_so) as tmp_so:
        subprocess.run(cmd_builder(tmp_so), check=True, stdout=sys.stderr)
    return Path(out_so)


def _copy_prebuilt_if_configured(out_so: str | Path, canonical_name: str) -> Optional[Path]:
    prebuilt = os.environ.get("CBTS_PREBUILT_NATIVE_DIR")
    if not prebuilt:
        return None
    out_p = Path(out_so)
    p_dir = Path(prebuilt)
    src_p = p_dir / canonical_name
    if not src_p.is_file() or not src_p.stat().st_size or not _prebuilt_so_matches_host_abi(src_p):
        other_nm = (
            "_cbts_torch_dispatch.so"
            if canonical_name == "libcbts_cuda_hook.so"
            else "libcbts_cuda_hook.so"
        )
        has_other_probe = (p_dir / other_nm).is_file() and (p_dir / other_nm).stat().st_size > 0
        if os.environ.get("CBTS_REQUIRE_NATIVE_PROBES") == "1" or (
            not src_p.is_file() and not has_other_probe
        ):
            raise FileNotFoundError(
                f"CBTS_PREBUILT_NATIVE_DIR={prebuilt!r} missing or incompatible {canonical_name}"
            )
        return None
    if src_p.resolve() != out_p.resolve():
        with _shared_output(out_p) as tmp_so:
            shutil.copyfile(src_p, tmp_so)
    return out_p


def build_cuda_preload_hook(out_so: str | Path, *, _allow_prebuilt: bool = True) -> Path:
    if (
        _allow_prebuilt
        and (pb := _copy_prebuilt_if_configured(out_so, "libcbts_cuda_hook.so")) is not None
    ):
        return pb
    cc = _find_compiler("CC", ("gcc", "cc", "clang"), "libcbts_cuda_hook.so")
    c_src = str(Path(__file__).with_name("cbts_cuda_hook.c"))
    flags = [*"-std=c11 -O2 -shared -fPIC".split(), f"-Wl,-soname,{Path(out_so).name}"]
    return _atomic_compile_shared(
        lambda tmp: [cc, *flags, c_src, "-o", str(tmp), "-ldl", "-lpthread"], out_so
    )


def build_torch_dispatch_hook(out_so: str | Path, *, _allow_prebuilt: bool = True) -> Path:
    if (
        _allow_prebuilt
        and (pb := _copy_prebuilt_if_configured(out_so, "_cbts_torch_dispatch.so")) is not None
    ):
        return pb
    cxx = _find_compiler("CXX", ("g++", "c++", "clang++"), "_cbts_torch_dispatch.so")
    import torch
    from torch.utils import cpp_extension

    py_inc = sysconfig.get_paths().get("include") or ""
    inc = [f"-I{p}" for p in (*cpp_extension.include_paths(), py_inc) if p]
    libs = [f"-L{lp}" for lp in cpp_extension.library_paths() if lp]
    abi = int(getattr(torch._C, "_GLIBCXX_USE_CXX11_ABI", 1))
    out_p = Path(out_so)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".tmp-cbts_torch_ext_", dir=out_p.parent) as tmpdir:
        cpp_file = Path(tmpdir) / "cbts_torch_dispatch.cpp"
        cpp_file.write_text(TORCH_DISPATCH_EXT_CPP, encoding="utf-8")
        c_flags = [
            *"-std=c++20 -O2 -DNDEBUG -shared -fPIC -DTORCH_EXTENSION_NAME=_cbts_torch_dispatch".split(),
            f"-Wl,-soname,{Path(out_so).name}",
            f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
        ]
        l_flags = "-ltorch -ltorch_cpu -ltorch_python -lc10".split()
        return _atomic_compile_shared(
            lambda tmp: [cxx, *c_flags, *inc, str(cpp_file), *libs, *l_flags, "-o", str(tmp)],
            out_so,
        )


def _discovered_wheel_commit() -> str:
    from importlib import metadata

    with contextlib.suppress(Exception):
        for url in metadata.distribution("tensorrt-llm").metadata.get_all("Project-URL") or ():
            if "Source Commit" in url and "/commit/" in url:
                c_sha = url.rsplit("/commit/", 1)[1].strip().lower()
                if len(c_sha) == 40 and all(ch in "0123456789abcdef" for ch in c_sha):
                    return c_sha
    return ""


def _wheel_matches(expected: str, source: str = "") -> bool:
    import json
    import urllib.parse
    from importlib import metadata

    def _git_head(root: Path) -> str:
        hp = root / ".git" / "HEAD"
        if (
            hp.is_file()
            and len(t := hp.read_text("utf-8", "ignore").strip()) == 40
            and all(c in "0123456789abcdefABCDEF" for c in t)
        ):
            return t.lower()
        p = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        return p.stdout.strip().lower() if p.returncode == 0 else ""

    eff = expected.strip().lower()
    try:
        dist = metadata.distribution("tensorrt-llm")
        urls = dist.metadata.get_all("Project-URL") or ()
    except metadata.PackageNotFoundError:
        return not bool(eff)
    if not eff and source and (Path(source) / ".git").exists():
        eff = _git_head(Path(source))
    if any("Source Commit" in u for u in urls):
        commit = _discovered_wheel_commit()
        return bool(commit and eff and commit == eff)
    durl = (dist.read_text("direct_url.json") or "").strip()
    if durl and source and (Path(source) / ".git").exists():
        try:
            dobj = json.loads(durl)
            is_ed = (
                isinstance(dobj, dict)
                and isinstance(dobj.get("dir_info"), dict)
                and dobj["dir_info"].get("editable") is True
            )
            pu = urllib.parse.urlparse(str(dobj.get("url") or "")) if is_ed else None
            dpath = (
                urllib.parse.unquote(pu.path)
                if (pu is not None and pu.scheme in ("file", ""))
                else ""
            )
        except Exception:
            dpath = ""
        if dpath and Path(dpath).resolve() == Path(source).resolve():
            return not eff or _git_head(Path(source)) == eff
    return not bool(eff or source)


def _prebuilt_so_matches_host_abi(src: Path) -> bool:
    try:
        st_sz = src.stat().st_size
        with src.open("rb") as fp:
            hdr = fp.read(64)
        exp_cls = 2 if sys.maxsize > 2**32 else 1
        exp_end = 1 if sys.byteorder == "little" else 2
        if len(hdr) < 64 or hdr[:4] != b"\x7fELF" or hdr[4] != exp_cls or hdr[5] != exp_end:
            return False
        bo = "little" if exp_end == 1 else "big"
        if int.from_bytes(hdr[16:18], bo) != 3:
            return False
        import platform as _plat

        m_nm = _plat.machine().lower()
        exp_em = (
            62
            if m_nm in ("x86_64", "amd64")
            else (183 if m_nm in ("aarch64", "arm64") else int.from_bytes(hdr[18:20], bo))
        )
        if int.from_bytes(hdr[18:20], bo) != exp_em:
            return False
        if st_sz > 256 and src.name in ("_cbts_torch_dispatch.so", "libcbts_cuda_hook.so"):
            probe_py = (
                "import ctypes, sys; sys.exit(0 if ctypes.CDLL(sys.argv[1]).cbts_cuda_hook_abi_version()>=3 else 1)"
                if src.name == "libcbts_cuda_hook.so"
                else (
                    "import importlib.util as u, sys\ntry:\n import torch\nexcept "
                    "Exception:\n raise SystemExit(0)\n"
                    "sp=u.spec_from_file_location('_cbts_torch_dispatch', sys.argv[1]); "
                    "m=u.module_from_spec(sp); sp.loader.exec_module(m)"
                )
            )
            env_chk = {
                k: v
                for k, v in os.environ.items()
                if not k.startswith("CBTS_") and k != "LD_PRELOAD"
            }
            if kept_pl := _strip_cbts_preload(os.environ.get("LD_PRELOAD", "")):
                env_chk["LD_PRELOAD"] = ":".join(kept_pl)
            return (
                subprocess.run(
                    [sys.executable, "-c", probe_py, str(src)],
                    env=env_chk,
                    capture_output=True,
                    timeout=15,
                ).returncode
                == 0
            )
    except Exception:
        return False
    return True


def _install_probe(path: Path, candidates: list[Path], build: Callable[[Path], Path]) -> None:
    for directory in candidates:
        src = directory / path.name
        try:
            if src.is_file() and src.stat().st_size and _prebuilt_so_matches_host_abi(src):
                with _shared_output(path) as tmp:
                    shutil.copyfile(src, tmp)
                return
        except OSError as exc:
            print(f"WARNING: CBTS cannot copy {src}: {exc}", file=sys.stderr)
    build(path)


_CUDA_PROBE = "libcbts_cuda_hook.so"
_DISPATCH_PROBE = "_cbts_torch_dispatch.so"
_PROBE_BUILDERS = {
    _CUDA_PROBE: lambda p: build_cuda_preload_hook(p, _allow_prebuilt=False),
    _DISPATCH_PROBE: lambda p: build_torch_dispatch_hook(p, _allow_prebuilt=False),
}


def _prepare_probes(
    root: Path,
    candidates: list[Path],
    *,
    enabled: bool = True,
    reuse: bool = False,
    clean: bool = True,
) -> set[str]:
    """Publish independently successful probes and discard an older binary on failure."""
    active = set()
    for name, build in _PROBE_BUILDERS.items():
        path = root / name
        if enabled:
            try:
                if not (reuse and path.is_file() and path.stat().st_size):
                    _install_probe(path, candidates, build)
                active.add(name)
                continue
            except Exception as exc:
                print(f"WARNING: CBTS cannot prepare {name}: {exc}", file=sys.stderr)
        if clean:
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)
    return active


def _prepare_worker_probes(source: str = "") -> None:
    """Emit only the worker's probe variables. Manual rcfile setup reuses existing binaries."""
    import fcntl

    root = Path(os.environ.get("CBTS_NATIVE_DIR") or "/tmp/cbts_native")
    expected = os.environ.get("CBTS_EXPECTED_COMMIT", "").strip().lower()
    external = os.environ.get("CBTS_EXTERNAL_WHEEL", "").lower() == "true"
    enabled = not external and _wheel_matches(expected, source)
    if not enabled:
        reason = "external wheel" if external else f"wheel commit differs from {expected}"
        print(f"WARNING: CBTS skipping native probes ({reason})", file=sys.stderr)

    candidates: list[Path] = []
    if env_dir := os.environ.get("CBTS_PREBUILT_NATIVE_DIR"):
        env_p = Path(env_dir)
        if enabled:
            req_fn = all if os.environ.get("CBTS_REQUIRE_NATIVE_PROBES") == "1" else any
            if not req_fn(
                (env_p / req_nm).is_file() and (env_p / req_nm).stat().st_size > 0
                for req_nm in _PROBE_BUILDERS
            ):
                raise FileNotFoundError(
                    f"CBTS_PREBUILT_NATIVE_DIR={env_dir!r} missing required prebuilt native probes"
                )
        candidates.append(env_p)
    if source:
        checkout = Path(source)
        candidates.extend(p / "attribution" / "cbts_native" for p in (checkout.parent, checkout))
        if res_node := os.environ.get("resourcePathNode"):
            candidates.append(Path(res_node) / "TensorRT-LLM" / "attribution" / "cbts_native")
        img_dir = Path(
            os.environ.get("CBTS_IMAGE_NATIVE_DIR") or "/tmp/TensorRT-LLM/attribution/cbts_native"
        )
        if os.environ.get("CBTS_IMAGE_NATIVE_DIR") or not str(checkout.resolve()).startswith(
            tempfile.gettempdir()
        ):
            candidates.append(img_dir)
    job = os.environ.get("SLURM_JOB_ID") if source else None
    clean = not source or os.environ.get("SLURM_LOCALID", "0") == "0"
    active = set()
    try:
        root.mkdir(parents=True, exist_ok=True)
        if job and enabled:
            # Ranks share one container per node. Serialize fallback builds and reuse only
            # successful installs from this job, even if a follower starts first.
            with (root / ".install.lock").open("a+") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                key = f"{job}:{expected}"
                lock.seek(0)
                reuse = lock.read() == key
                lock.seek(0)
                lock.truncate(0)
                active = _prepare_probes(root, candidates, reuse=reuse, clean=clean)
                if active == _PROBE_BUILDERS.keys():
                    lock.write(key)
                    lock.flush()
        else:
            active = _prepare_probes(
                root, candidates, enabled=enabled, reuse=not source, clean=clean
            )
    except OSError as exc:
        print(f"WARNING: CBTS cannot prepare {root}: {exc}", file=sys.stderr)

    preload = _strip_cbts_preload(os.getenv("LD_PRELOAD", ""))
    if _CUDA_PROBE in active:
        preload.insert(0, str(root / _CUDA_PROBE))
    print("LD_PRELOAD=" + ":".join(preload))
    print(
        "CBTS_TORCH_DISPATCH_SO="
        + (str(root / _DISPATCH_PROBE) if _DISPATCH_PROBE in active else "")
    )


def _strip_cbts_preload(raw_ld: str) -> list[str]:
    return [e for e in raw_ld.replace(":", " ").split() if os.path.basename(e) != _CUDA_PROBE]


_CUDA_HOOK_SPECS: tuple[tuple[str, str, list[type], Optional[type]], ...] = (
    (
        "_cuda_drain_fn",
        "cbts_cuda_drain_kernels",
        [ctypes.c_char_p, ctypes.c_size_t],
        ctypes.c_size_t,
    ),
    ("_cuda_overflow_fn", "cbts_cuda_consume_overflow", [], ctypes.c_int),
    ("_cuda_loss_fn", "cbts_cuda_consume_loss", [], ctypes.c_int),
    ("_cuda_ready_fn", "cbts_cuda_probe_ready", [], ctypes.c_int),
    ("_cuda_dlsym_fn", "cbts_cuda_has_dlsym_interposer", [], ctypes.c_int),
    ("_cuda_disable_fn", "cbts_cuda_disable_in_process", [], None),
    ("_cuda_fork_fn", "cbts_cuda_consume_fork", [], ctypes.c_int),
)


class NativePortalTracker:
    """Per-process thread-safe collector for native portal and CUDA kernel hits."""

    def __init__(self, source_roots: Iterable[str] = ()) -> None:
        self._owner_pid = os.getpid()
        self._forked_child = False
        self._sticky_portals: set[str] = set()
        self._source_roots: tuple[str, ...] = ()
        self._cuda_disabled_in_proc = self._cuda_resolved = False
        self._reset_proc_state()
        self.set_source_roots(source_roots)

    def _reset_proc_state(self) -> None:
        self._lock = threading.Lock()
        self._drain_lock = threading.RLock()
        self._hits: set[str] = set()
        self._latched_drain_failures: set[str] = set()
        self._expected_child_spawns = 0
        self._expected_spawn_tokens: list[str] = []
        self._spawn_seq = 0
        self._saved_fork_flag = False
        self._pending_preexec_pipes: list[int] = []
        self._cpp_dispatch_ext: Optional[ModuleType] = None
        self._cpp_dispatch_installed = self._torch_dispatch_load_failed = False
        self._reported_dispatch_errors: set[tuple[str, str]] = set()
        for attr, *_ in _CUDA_HOOK_SPECS:
            setattr(self, attr, None)

    def _check_fork(self) -> None:
        global _DL_LOCK
        if (cur_pid := os.getpid()) != self._owner_pid:
            _DL_LOCK = threading.Lock()
            self._owner_pid, self._forked_child = cur_pid, True
            self._reset_proc_state()

    reset_after_fork = _check_fork

    def set_source_roots(self, roots: Iterable[str]) -> None:
        self._check_fork()
        self._source_roots = tuple(os.path.realpath(r).rstrip("/") + "/" for r in roots if r)

    def is_repo_shared_lib(self, path: str | os.PathLike[str]) -> bool:
        path_str = _safe_fspath_str(path)
        if not path_str or (
            not os.path.isabs(path_str) and ("/" not in path_str or not os.path.isfile(path_str))
        ):
            return False
        real = os.path.realpath(path_str)
        norm = real.replace("\\", "/")
        base_nm = os.path.basename(norm)
        if base_nm.startswith(("libcbts_cuda_hook.so", "_cbts_torch_dispatch")) or any(
            seg in norm for seg in _BUNDLED_EXTERNAL_LIB_SEGMENTS
        ):
            return False
        return (
            real.startswith(self._source_roots)
            if self._source_roots
            else ("/tensorrt_llm/" in norm or "/tensorrt_llm_" in norm)
        )

    def _locked_add(self, attr: str, val: object) -> None:
        if isinstance(val, str) and val:
            with contextlib.suppress(Exception):
                self._check_fork()
                with self._lock:
                    getattr(self, attr).add(val)

    def _locked_copy(self, attr: str) -> set[str]:
        self._check_fork()
        if not (target := getattr(self, attr)):
            return set()
        with self._lock:
            return set(target)

    def record(self, portal_key: str) -> None:
        self._locked_add("_hits", portal_key)

    def add_sticky_portal(self, portal_key: str) -> None:
        self._locked_add("_sticky_portals", portal_key)

    def sticky_portals(self) -> set[str]:
        return self._locked_copy("_sticky_portals")

    def note_drain_failure(self, reason: str) -> None:
        self._locked_add("_latched_drain_failures", reason)

    def latched_drain_failures(self) -> set[str]:
        return self._locked_copy("_latched_drain_failures")

    def bind_cuda_hook_lib(self, handle: ctypes.CDLL) -> None:
        self._check_fork()
        self._forked_child = self._cuda_disabled_in_proc = False
        self._cuda_resolved = True
        for attr, *_ in _CUDA_HOOK_SPECS:
            setattr(self, attr, None)
        try:
            try:
                afn = _with_cdll_bypass(_ORIG_CDLL_GETITEM, handle, "cbts_cuda_hook_abi_version")
            except Exception:
                afn = getattr(handle, "cbts_cuda_hook_abi_version", None)
            if afn is None:
                return
            with contextlib.suppress(Exception):
                object.__getattribute__(afn, "__dict__")["_cbts_portal_key"] = ""
            afn.argtypes, afn.restype = [], ctypes.c_int
            if int(_with_cdll_bypass(afn)) < 3:
                return
        except Exception:
            return
        for attr, sym_name, argtypes, restype in _CUDA_HOOK_SPECS:
            try:
                fn = _with_cdll_bypass(_ORIG_CDLL_GETITEM, handle, sym_name)
            except Exception:
                fn = getattr(handle, sym_name, None)
            if fn is not None:
                with contextlib.suppress(Exception):
                    object.__getattribute__(fn, "__dict__")["_cbts_portal_key"] = ""
                fn.argtypes, fn.restype = argtypes, restype
                setattr(self, attr, fn)

    def _resolve_cuda_drain(self) -> None:
        if self._cuda_resolved or self._forked_child or self._cuda_disabled_in_proc:
            return
        self._cuda_resolved = True
        with contextlib.suppress(Exception):
            if (raw := _dl_resolver()[0]) is not None:
                self.bind_cuda_hook_lib(raw)

    def _query_cuda_flag(self, fn_attr: str, *, fallback_to_drain: bool = False) -> bool:
        self._check_fork()
        if self._forked_child or self._cuda_disabled_in_proc:
            return False
        self._resolve_cuda_drain()
        if (fn := getattr(self, fn_attr)) is not None:
            try:
                return bool(fn())
            except Exception:
                return False
        return self._cuda_drain_fn is not None if fallback_to_drain else False

    def cuda_probe_ready(self) -> bool:
        return self._query_cuda_flag("_cuda_ready_fn", fallback_to_drain=True)

    def cuda_has_dlsym_interposer(self) -> bool:
        return self._query_cuda_flag("_cuda_dlsym_fn")

    def consume_cuda_fork(self) -> bool:
        return self._query_cuda_flag("_cuda_fork_fn")

    def torch_probe_ready(self) -> bool:
        self._check_fork()
        return bool(
            not self._forked_child and self._cpp_dispatch_installed and self._cpp_dispatch_ext
        )

    def _consume_cuda_taint(self, fn_attr: str, *, record_err: bool = False) -> int:
        if (fn := getattr(self, fn_attr)) is None:
            return 0
        try:
            return int(fn())
        except Exception:
            if record_err:
                self.note_drain_failure(
                    "native_cuda_loss_read_failed"
                    if "loss" in fn_attr
                    else "native_cuda_overflow_read_failed"
                )
            return 0

    def arm_post_final_guard(self) -> None:
        self._check_fork()
        if self._forked_child or self._cuda_disabled_in_proc:
            return
        self._resolve_cuda_drain()
        if self._cuda_drain_fn is not None:
            with contextlib.suppress(Exception):
                buf1 = ctypes.create_string_buffer(1)
                self._cuda_drain_fn(buf1, 1)

    def _drain_cuda_buf(
        self, out: Optional[set[str]], cap: int, max_rounds: int, *, advance_epoch: bool = False
    ) -> bool:
        buf = ctypes.create_string_buffer(cap)
        ep_bit = (1 << (ctypes.sizeof(ctypes.c_size_t) * 8 - 2)) if advance_epoch else 0
        for rnd in range(max_rounds):
            if not (nbytes := self._cuda_drain_fn(buf, cap | (ep_bit if rnd == 0 else 0))):  # type: ignore[misc]
                return False
            if out is not None:
                for ln in buf.raw[:nbytes].decode("utf-8", errors="ignore").splitlines():
                    if ln.startswith("__CBTS_CSPAWNS__:"):
                        with contextlib.suppress(ValueError), self._lock:
                            self._expected_child_spawns += int(ln.split(":", 1)[1])
                    elif ln:
                        out.add(ln)
        return True

    def disable_cuda_in_process(self) -> None:
        self._check_fork()
        self._resolve_cuda_drain()
        if self._cuda_disable_fn is not None:
            with contextlib.suppress(Exception):
                self._cuda_disable_fn()
        elif (raw := _dl_resolver()[0]) is not None:
            with contextlib.suppress(Exception):
                _with_cdll_bypass(lambda: _ORIG_CDLL_GETITEM(raw, "cbts_cuda_disable_in_process")())
        if self._cuda_drain_fn is not None and self._cuda_disable_fn is None:
            with contextlib.suppress(Exception):
                self._drain_cuda_buf(None, 65536, 16)
            self._consume_cuda_taint("_cuda_overflow_fn")
            self._consume_cuda_taint("_cuda_loss_fn")
        self._cuda_disabled_in_proc = True
        for attr, *_ in _CUDA_HOOK_SPECS:
            setattr(self, attr, None)

    def drain_with_flags(self, *, advance_epoch: bool = False) -> tuple[set[str], bool, bool]:
        """Atomically drain portal/CUDA/Torch hits and return `(hits, had_overflow, had_loss)`."""
        self._check_fork()
        with self._drain_lock:
            with self._lock:
                out = set(self._hits)
                self._hits.clear()
            if self._forked_child:
                return out, False, False

            self._resolve_cuda_drain()
            had_overflow = False
            if self._cuda_drain_fn is not None:
                try:
                    had_overflow = self._drain_cuda_buf(
                        out, 262144, 256, advance_epoch=advance_epoch
                    )
                except Exception:
                    self.note_drain_failure("native_cuda_drain_failed")

            if self._consume_cuda_taint("_cuda_overflow_fn", record_err=True):
                had_overflow = True
            loss_mask = self._consume_cuda_taint("_cuda_loss_fn", record_err=True)
            had_loss: Any = True if loss_mask == 1 else (int(loss_mask) if loss_mask else False)

            if self._cpp_dispatch_ext is not None:
                try:
                    out.update(
                        op if op.startswith(("torch_op:", "torch_op_meta:")) else f"torch_op:{op}"
                        for op in self._cpp_dispatch_ext.drain()
                        if op
                    )
                except Exception:
                    self.note_drain_failure("native_torch_dispatch_drain_failed")
            return out, had_overflow, had_loss

    def drain_with_status(self) -> tuple[set[str], bool]:
        return self.drain_with_flags()[:2]

    def drain(self) -> set[str]:
        return self.drain_with_flags()[0]


portal_tracker = NativePortalTracker()
disable_cuda_hook_in_process = portal_tracker.disable_cuda_in_process
_INSTRUMENTED_MODULES: weakref.WeakValueDictionary[int, ModuleType] = weakref.WeakValueDictionary()
_INSTRUMENTED_OBJS: set[int] = set()
_REGISTERED_PORTAL_TYPES: dict[type, tuple[str, str]] = {}
_REGISTERED_PORTAL_CALLABLES: dict[int, tuple[object, bool, str]] = {}
_MODULE_SO_TAGS: dict[str, str] = {}
_PROBES_INSTALLED = False
_TORCH_WATCHER_INSTALLED = False


def _is_non_binding_class(cls: type, so_tag: str = "") -> bool:
    cls_mod = getattr(cls, "__module__", "") or ""
    top = cls_mod.partition(".")[0]
    if cls in _BUILTIN_TYPES or top == "builtins":
        return True
    if (
        not cls_mod
        or cls_mod == "__main__"
        or so_tag == "torch_classes"
        or (
            so_tag.endswith(".so")
            and (_is_immutable_type(cls) or (issubclass(cls, enum.Enum) and cls_mod != "enum"))
        )
        or top in ("tensorrt_llm", "trtllm", "torch")
        or cls_mod.startswith("__torch__")
    ):
        return False
    if top in _STDLIB_ROOT_MODULES:
        return True
    mod_obj = sys.modules.get(cls_mod) or sys.modules.get(top)
    mfile = _safe_fspath_str(getattr(mod_obj, "__file__", None)) if mod_obj is not None else ""
    if not mfile or not os.path.isfile(mfile):
        return False
    real = os.path.realpath(mfile)
    if any(seg in real.replace("\\", "/") for seg in _BUNDLED_EXTERNAL_LIB_SEGMENTS):
        return True
    return not real.startswith(portal_tracker._source_roots or (_DEFAULT_REPO_PREFIX,))


_BUILTIN_TYPE_NAMES = frozenset(t.__name__ for t in _BUILTIN_TYPES if hasattr(t, "__name__"))


def _is_builtin_type_method(obj: object) -> bool:
    if (
        getattr(obj, "__objclass__", None) in _BUILTIN_TYPES
        or getattr(obj, "__self__", None) in _BUILTIN_TYPES
        or getattr(obj, "__module__", None) == "enum"
    ):
        return True
    qn = getattr(obj, "__qualname__", "") or ""
    return (
        "." in qn
        and qn.split(".", 1)[0] in _BUILTIN_TYPE_NAMES
        and (getattr(obj, "__module__", None) in (None, "builtins"))
    )


def _register_portal_callable(obj: object, portal_key: str) -> None:
    if (
        obj is None
        or not isinstance(portal_key, str)
        or not portal_key
        or _is_builtin_type_method(obj)
    ):
        return
    for target in (obj, getattr(obj, "__func__", None)):
        if (
            target is None
            or _is_builtin_type_method(target)
            or target in (_BUILTIN_TYPES if isinstance(target, type) else ())
        ):
            continue
        oid = id(target)
        try:
            ref: object = weakref.ref(
                target, lambda _dead, _oid=oid: _REGISTERED_PORTAL_CALLABLES.pop(_oid, None)
            )
            is_weak = True
        except TypeError:
            ref, is_weak = target, False
        _REGISTERED_PORTAL_CALLABLES[oid] = (ref, is_weak, portal_key)


def _lookup_portal_type(
    cls: Optional[type], mname: Optional[str] = None
) -> Optional[tuple[str, str]]:
    if cls is None:
        return None
    if mname is None:
        return _REGISTERED_PORTAL_TYPES.get(cls) or next(
            (h for b in getattr(cls, "__mro__", ())[1:] if (h := _REGISTERED_PORTAL_TYPES.get(b))),
            None,
        )
    if not mname:
        return _REGISTERED_PORTAL_TYPES.get(cls)
    for base in getattr(cls, "__mro__", ()):
        with contextlib.suppress(Exception):
            if mname in vars(base):
                if _is_builtin_type_method(vars(base)[mname]):
                    return None
                return _REGISTERED_PORTAL_TYPES.get(base)
    return None


def _record_callable_hit(target: object) -> bool:
    if (reg := _REGISTERED_PORTAL_CALLABLES.get(id(target))) is not None:
        live = reg[0]() if reg[1] else reg[0]  # type: ignore[operator]
        if live is target:
            portal_tracker.record(reg[2])
            return True
        if reg[1] and live is None:
            _REGISTERED_PORTAL_CALLABLES.pop(id(target), None)
    return False


def _record_script_method(owner: object, mname: object) -> bool:
    if not (
        isinstance(mname, str) and mname and callable(type_fn := getattr(owner, "_type", None))
    ):
        return False
    tobj = type_fn()
    qname = qfn() if callable(qfn := getattr(tobj, "qualified_name", None)) else ""
    if isinstance(qname, str) and qname:
        oq = next(
            (
                qname[len(p) :]
                for p in ("__torch__.torch.classes.", "torch.classes.")
                if qname.startswith(p)
            ),
            qname.lstrip("."),
        )
    else:
        nval = nfn() if callable(nfn := getattr(tobj, "name", None)) else ""
        oq = nval if isinstance(nval, str) else ""
    if oq:
        portal_tracker.record(f"portal:torch_classes:{oq}.{mname}")
        return True
    return False


def _ctypes_portal_key(def_path: str, sym: str) -> str:
    return (
        f"portal:{os.path.basename(def_path)}:{sym}"
        if portal_tracker.is_repo_shared_lib(def_path)
        else ""
    )


def _record_mod_qual(fn: object, fmod: object, prefixes: tuple[str, ...], suffix: str = "") -> bool:
    if not isinstance(fmod, str) or not (fmod in _MODULE_SO_TAGS or fmod.startswith(prefixes)):
        return False
    if (
        isinstance(qn := (getattr(fn, "__qualname__", None) or getattr(fn, "__name__", "")), str)
        and qn
    ):
        portal_tracker.record(f"portal:{_MODULE_SO_TAGS.get(fmod, fmod)}:{qn}{suffix}")
    return True


def _record_reg_method(reg: tuple[str, str], mname: object) -> bool:
    portal_tracker.record(
        f"portal:{reg[0]}:{reg[1]}.{mname}"
        if isinstance(mname, str) and mname
        else f"portal:{reg[0]}:{reg[1]}"
    )
    return True


def record_c_call_event(fn: object, arg0: object) -> bool:
    """Record C-extension callable/constructor/method/ctypes invocations from `sys.monitoring` `CALL`."""
    fn_type = type(fn)
    if fn_type is FunctionType:
        return False
    saw_poly = False
    with contextlib.suppress(Exception):
        while fn_type is functools.partial:
            saw_poly = True
            if fn.args:  # type: ignore[attr-defined]
                arg0 = fn.args[0]  # type: ignore[attr-defined]
            fn = fn.func  # type: ignore[attr-defined]
            fn_type = type(fn)
            if fn_type is FunctionType:
                return True

        if (
            fn is map
            or fn is filter
            or fn in _HOF_ARG0_CALLABLES
            or (
                fn_type is BuiltinFunctionType
                and getattr(fn, "__name__", "") == "run"
                and isinstance(getattr(fn, "__self__", None), contextvars.Context)
            )
        ):
            if arg0 is not None and type(arg0) is not FunctionType:
                record_c_call_event(arg0, None)
            return True

        if getattr(_CDLL_HOOK_BYPASS, "active", False):
            return saw_poly
        if getattr(fn_type, "__module__", "") == "unittest.mock" or (
            (um := sys.modules.get("unittest.mock")) is not None
            and isinstance(fn, um.NonCallableMock)
        ):
            return saw_poly

        if _record_callable_hit(fn):
            return True

        if (fn_type is type and fn in _BUILTIN_TYPES) or (
            fn_type is BuiltinFunctionType
            and ((bself := fn.__self__) is builtins or type(bself) in _BUILTIN_TYPES)
        ):
            return saw_poly

        if isinstance(fn, ctypes._CFuncPtr):
            fn_dict = object.__getattribute__(fn, "__dict__")
            if (ct_key := fn_dict.get("_cbts_portal_key")) is None:
                addr = ctypes.cast(fn, ctypes.c_void_p).value
                def_path, def_sym = _resolve_symbol_mapped_path(addr)
                if def_path:
                    ct_key = _ctypes_portal_key(
                        def_path, def_sym or getattr(fn, "__name__", "") or "<dlopen>"
                    )
                    with contextlib.suppress(Exception):
                        fn_dict["_cbts_portal_key"] = ct_key
                elif addr:
                    portal_tracker.note_drain_failure("native_portal_flush_failed")
                    return True
            if isinstance(ct_key, str) and ct_key:
                portal_tracker.record(ct_key)
                return True
            return saw_poly

        if (
            (
                getattr(fn_type, "__name__", "") == "ScriptMethod"
                or inspect.getattr_static(fn, "raw_owner", None) is not None
            )
            and (raw_owner := getattr(fn, "raw_owner", None)) is not None
            and _record_script_method(
                raw_owner, getattr(fn, "name", None) or getattr(fn, "__name__", "")
            )
        ):
            return True

        if (inner_fn := getattr(fn, "__func__", None)) is not None and _record_callable_hit(
            inner_fn
        ):
            return True

        if isinstance(fn, type):
            if (reg := _lookup_portal_type(fn)) is not None:
                portal_tracker.record(f"portal:{reg[0]}:{reg[1]}.__init__")
                return True
            if _record_mod_qual(
                fn,
                getattr(fn, "__module__", ""),
                ("tensorrt_llm", "trtllm", "torch.classes"),
                ".__init__",
            ):
                return True

        if _lookup_portal_type(fn_type) is not None:
            for base in getattr(fn_type, "__mro__", ()):
                if "__call__" in vars(base):
                    _record_callable_hit(vars(base)["__call__"])
                    break
            return True
        if (
            getattr(fn_type, "__name__", "") == "ScriptObject"
            or inspect.getattr_static(fn, "_type", None) is not None
        ) and _record_script_method(fn, "__call__"):
            return True

        self_obj = getattr(fn, "__self__", None)
        if self_obj is not None and not isinstance(self_obj, ModuleType):
            if (
                getattr(type(self_obj), "__name__", "") == "ScriptObject"
                or inspect.getattr_static(self_obj, "_type", None) is not None
            ) and _record_script_method(self_obj, getattr(fn, "__name__", "")):
                return True
            mname = getattr(fn, "__name__", "")
            obj_cls = getattr(fn, "__objclass__", None)
            if (
                isinstance(obj_cls, type)
                and (reg_o := _REGISTERED_PORTAL_TYPES.get(obj_cls)) is not None
            ):
                return _record_reg_method(reg_o, mname)
            s_cls = self_obj if isinstance(self_obj, type) else type(self_obj)
            if (
                reg := _lookup_portal_type(s_cls, mname if isinstance(mname, str) else "")
            ) is not None:
                return _record_reg_method(reg, mname)
            return saw_poly

        if (
            self_obj is None
            and arg0 is not None
            and isinstance(decl_cls := getattr(fn, "__objclass__", None), type)
        ):
            if (reg := _REGISTERED_PORTAL_TYPES.get(decl_cls)) is not None:
                mname = getattr(fn, "__name__", "") or getattr(fn, "__qualname__", "")
                return _record_reg_method(
                    reg,
                    mname.rsplit(".", 1)[-1] if isinstance(mname, str) and "." in mname else mname,
                )
            return saw_poly

        fmod = getattr(fn, "__module__", "") or (
            getattr(self_obj, "__name__", "") if isinstance(self_obj, ModuleType) else ""
        )
        if _record_mod_qual(fn, fmod, ("tensorrt_llm", "trtllm")):
            return True
    return saw_poly


def _wrap_callable(fn: object, portal_key: str, *, descr_bind: bool = False) -> Callable:
    if getattr(fn, "_cbts_native_wrapped", False):
        return fn  # type: ignore[return-value]
    dget = getattr(fn, "__get__", None) if descr_bind else None
    if descr_bind:

        def _wrapped(self, /, *args, **kwargs):
            portal_tracker.record(portal_key)
            return dget(self, type(self))(*args, **kwargs) if dget else fn(self, *args, **kwargs)  # type: ignore[operator]
    else:

        def _wrapped(*args, **kwargs):  # type: ignore[misc]
            portal_tracker.record(portal_key)
            return fn(*args, **kwargs)  # type: ignore[operator]

    with contextlib.suppress(Exception):
        _wrapped.__name__ = getattr(fn, "__name__", _wrapped.__name__)
        _wrapped.__qualname__ = getattr(fn, "__qualname__", _wrapped.__qualname__)
        _wrapped.__doc__ = getattr(fn, "__doc__", None)
    setattr(_wrapped, "_cbts_native_wrapped", True)
    return _wrapped


def instrument_binding_module(
    mod: ModuleType, *, parent_so_tag: str = "", force: bool = False
) -> None:
    if not isinstance(mod, ModuleType) or (not force and _INSTRUMENTED_MODULES.get(id(mod)) is mod):
        return
    _INSTRUMENTED_MODULES[id(mod)] = mod

    mod_file = _safe_fspath_str(getattr(mod, "__file__", None)) or _safe_fspath_str(
        getattr(getattr(mod, "__spec__", None), "origin", None)
    )
    mod_name = getattr(mod, "__name__", "") or ""
    so_tag = (
        posixpath.basename(os.path.realpath(mod_file) if os.path.isfile(mod_file) else mod_file)
        if mod_file.endswith(".so")
        else (parent_so_tag or mod_name)
    )
    if mod_name:
        _MODULE_SO_TAGS[mod_name] = so_tag

    mod_vars = vars(mod)
    if callable(raw_ga := mod_vars.get("__getattr__")) and not getattr(
        raw_ga, "_cbts_native_wrapped", False
    ):

        def _patched_mod_getattr(attr: str, _orig: Callable = raw_ga, _tag: str = so_tag):
            val = _orig(attr)
            portal_tracker.record(f"portal:{_tag}:{attr}")
            return val

        setattr(_patched_mod_getattr, "_cbts_native_wrapped", True)
        _try_setattr(mod, "__getattr__", _patched_mod_getattr)

    for attr_name, obj in list(mod_vars.items()):
        if attr_name.startswith("__"):
            continue
        if isinstance(obj, ModuleType):
            sub_name = getattr(obj, "__name__", "") or ""
            sub_file = _safe_fspath_str(getattr(obj, "__file__", None))
            if (mod_name and sub_name.startswith(f"{mod_name}.")) or (
                mod_file and sub_file == mod_file
            ):
                instrument_binding_module(obj, parent_so_tag=so_tag)
        elif inspect.isclass(obj):
            _instrument_binding_class(obj, so_tag, attr_name)
        elif type(obj) is FunctionType:
            _try_setattr(mod, attr_name, _wrap_callable(obj, f"portal:{so_tag}:{attr_name}"))
        elif callable(obj):
            _register_portal_callable(obj, f"portal:{so_tag}:{attr_name}")


def _is_immutable_type(cls: type) -> bool:
    return isinstance(f := getattr(cls, "__flags__", 0), int) and bool(
        f & _PY_TPFLAGS_IMMUTABLETYPE
    )


def _set_cls_attr_or_sticky(
    cls: type,
    mname: str,
    val: object,
    sticky: str,
    *,
    bypass_meta: bool = False,
    force_dict: bool = False,
) -> None:
    try:
        with _temporarily_mutable_type(cls):
            if force_dict or (bypass_meta and type(cls) is not type):
                cls_dict = vars(cls)
                if isinstance(cls_dict, dict):
                    cls_dict[mname] = val
                    return
                for ref in gc.get_referents(cls_dict):
                    if type(ref) is dict:
                        ref[mname] = val
                        with contextlib.suppress(Exception):
                            _with_cdll_bypass(
                                lambda: ctypes.pythonapi.PyType_Modified(ctypes.py_object(cls))
                            )
                        return
                portal_tracker.add_sticky_portal(sticky)
            else:
                setattr(cls, mname, val)
    except TypeError:
        portal_tracker.add_sticky_portal(sticky)
    except Exception:
        pass


def _is_static_prop(cls: type, m: object) -> bool:
    if isinstance(m, _PortalDescriptorProxy):
        return m._is_static
    if "static_property" in type(m).__name__.lower():
        return True
    if (
        type(cls) is not type
        and type(m) not in (GetSetDescriptorType, MemberDescriptorType, property)
        and not callable(m)
        and hasattr(m, "__get__")
        and hasattr(m, "__set__")
    ):
        with contextlib.suppress(Exception):
            return not isinstance(m, cls)
        return True
    return False


_TP_FLAGS_WORD_OFFSET: Optional[int] = None


def _get_tp_flags_word_offset() -> Optional[int]:
    global _TP_FLAGS_WORD_OFFSET
    if _TP_FLAGS_WORD_OFFSET is not None:
        return _TP_FLAGS_WORD_OFFSET if _TP_FLAGS_WORD_OFFSET >= 0 else None
    try:

        class _ProbeType:
            pass

        f0 = _ProbeType.__flags__
        word_sz = ctypes.sizeof(ctypes.c_ulong)
        for wi in range(16, 48):
            p = ctypes.cast(id(_ProbeType) + wi * word_sz, ctypes.POINTER(ctypes.c_ulong))
            if p[0] == f0:
                p[0] = f0 ^ _PY_TPFLAGS_IMMUTABLETYPE
                matched = _ProbeType.__flags__ == (f0 ^ _PY_TPFLAGS_IMMUTABLETYPE)
                p[0] = f0
                if matched:
                    _TP_FLAGS_WORD_OFFSET = wi
                    return wi
    except Exception:
        pass
    _TP_FLAGS_WORD_OFFSET = -1
    return None


@contextlib.contextmanager
def _temporarily_mutable_type(tp: type):
    wi = _get_tp_flags_word_offset() if _is_immutable_type(tp) else None
    p = None
    orig_f = 0
    if wi is not None:
        p = ctypes.cast(id(tp) + wi * ctypes.sizeof(ctypes.c_ulong), ctypes.POINTER(ctypes.c_ulong))
        orig_f = p[0]
        p[0] = orig_f & ~_PY_TPFLAGS_IMMUTABLETYPE
    try:
        yield
    finally:
        if p is not None and (orig_f & _PY_TPFLAGS_IMMUTABLETYPE):
            p[0] = p[0] | _PY_TPFLAGS_IMMUTABLETYPE


_TP_SETATTRO_WORD_OFFSET: Optional[int] = None
_PY_SETATTRO_FN = ctypes.PYFUNCTYPE(
    ctypes.c_int, ctypes.py_object, ctypes.py_object, ctypes.py_object
)
_PY_DELATTRO_FN = ctypes.PYFUNCTYPE(
    ctypes.c_int, ctypes.py_object, ctypes.py_object, ctypes.c_void_p
)


def _get_tp_setattro_word_offset() -> Optional[int]:
    global _TP_SETATTRO_WORD_OFFSET
    if _TP_SETATTRO_WORD_OFFSET is not None:
        return _TP_SETATTRO_WORD_OFFSET if _TP_SETATTRO_WORD_OFFSET >= 0 else None
    try:

        class _M0(type):
            pass

        class _M1(type):
            def __setattr__(cls, k: str, v: object) -> None:
                super().__setattr__(k, v)

        p_t = ctypes.cast(id(type), ctypes.POINTER(ctypes.c_void_p))
        p0 = ctypes.cast(id(_M0), ctypes.POINTER(ctypes.c_void_p))
        p1 = ctypes.cast(id(_M1), ctypes.POINTER(ctypes.c_void_p))
        for wi in range(14, 42):
            if p0[wi] and p0[wi] == p_t[wi] and p1[wi] and p1[wi] != p0[wi]:
                _TP_SETATTRO_WORD_OFFSET = wi
                return wi
    except Exception:
        pass
    _TP_SETATTRO_WORD_OFFSET = -1
    return None


def _hook_meta_setattr(mcls: type) -> bool:
    if getattr(mcls, "_cbts_patched_mset", False):
        return True
    if mcls is type:
        return False
    wi_sa = _get_tp_setattro_word_offset()
    orig_c_sa = orig_c_del = None
    if wi_sa is not None:
        raw_fp = ctypes.cast(
            id(mcls) + wi_sa * ctypes.sizeof(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p)
        )[0]
        if raw_fp:
            orig_c_sa = _PY_SETATTRO_FN(raw_fp)
            orig_c_del = _PY_DELATTRO_FN(raw_fp)
    orig_mset = mcls.__dict__.get("__setattr__") or type.__setattr__
    orig_mdel = mcls.__dict__.get("__delattr__") or type.__delattr__

    def _patched_mset(target_cls: type, attr: str, val: object) -> None:
        if isinstance(val, _PortalDescriptorProxy) or attr == "_cbts_patched_mset":
            with _temporarily_mutable_type(target_cls):
                type.__setattr__(target_cls, attr, val)
            return
        cur = None
        for base in getattr(target_cls, "__mro__", ()):
            with contextlib.suppress(Exception):
                cur = vars(base).get(attr)
            if cur is not None:
                break
        if isinstance(cur, _PortalDescriptorProxy) and cur._is_static:
            cur.__set__(target_cls, val)
            return
        if orig_c_sa is not None:
            orig_c_sa(target_cls, attr, val)
            return
        orig_mset(target_cls, attr, val)

    def _patched_mdel(target_cls: type, attr: str) -> None:
        if orig_c_del is not None:
            orig_c_del(target_cls, attr, 0)
            return
        with _temporarily_mutable_type(target_cls):
            orig_mdel(target_cls, attr)

    try:
        with _temporarily_mutable_type(mcls):
            type.__setattr__(mcls, "__setattr__", _patched_mset)
            type.__setattr__(mcls, "__delattr__", _patched_mdel)
            type.__setattr__(mcls, "_cbts_patched_mset", True)
        return True
    except Exception:
        return False


def _instrument_binding_class(cls: type, so_tag: str, cls_qual: str) -> None:
    if id(cls) in _INSTRUMENTED_OBJS or _is_non_binding_class(cls, so_tag):
        return
    cls_mod = getattr(cls, "__module__", "") or ""
    _INSTRUMENTED_OBJS.add(id(cls))
    _REGISTERED_PORTAL_TYPES[cls] = (so_tag, cls_qual)
    sticky_dlopen = f"portal:{so_tag}:<dlopen>"

    is_py_enum = issubclass(cls, enum.Enum)
    for mname, raw_member in list(vars(cls).items()):
        if (
            is_py_enum
            and mname.startswith("_")
            and mname.endswith("_")
            and not mname.startswith("__")
        ):
            continue
        portal_key = f"portal:{so_tag}:{cls_qual}.{mname}"
        if mname.startswith("__") and mname.endswith("__"):
            if mname in ("__init__", "__call__") and type(raw_member) is FunctionType:
                _try_setattr(cls, mname, _wrap_callable(raw_member, portal_key))
            elif (
                mname == "__call__"
                or (
                    mname in _PICKLE_HOOK_NAMES
                    and not any(raw_member is dh for dh in _OBJECT_DEFAULT_PICKLE_HOOKS)
                )
            ) and (callable(raw_member) or hasattr(raw_member, "__get__")):
                _register_portal_callable(raw_member, portal_key)
            continue

        if inspect.isclass(raw_member):
            sub_mod = getattr(raw_member, "__module__", "") or ""
            if (
                (not mname.startswith("_") or sub_mod == cls_mod)
                and not _is_non_binding_class(raw_member, so_tag)
                and (
                    sub_mod == cls_mod
                    or sub_mod.startswith((f"{cls_mod}.", "tensorrt_llm", "trtllm", "torch"))
                )
            ):
                _instrument_binding_class(raw_member, so_tag, f"{cls_qual}.{mname}")
            continue

        if isinstance(raw_member, _PortalDescriptorProxy):
            continue
        if isinstance(raw_member, (staticmethod, classmethod)):
            fn = raw_member.__func__
            if type(fn) is FunctionType:
                _try_setattr(cls, mname, type(raw_member)(_wrap_callable(fn, portal_key)))
            else:
                _register_portal_callable(fn, portal_key)
        elif type(raw_member) is property:
            fget = _wrap_callable(raw_member.fget, portal_key) if raw_member.fget else None
            fset = _wrap_callable(raw_member.fset, portal_key) if raw_member.fset else None
            _try_setattr(cls, mname, property(fget, fset, raw_member.fdel, raw_member.__doc__))
        elif _is_static_prop(cls, raw_member):
            if _hook_meta_setattr(type(cls)):
                _set_cls_attr_or_sticky(
                    cls,
                    mname,
                    _PortalDescriptorProxy(raw_member, portal_key, is_static=True),
                    sticky_dlopen,
                    force_dict=True,
                )
        elif type(raw_member) is FunctionType:
            _try_setattr(cls, mname, _wrap_callable(raw_member, portal_key))
        elif callable(raw_member):
            _register_portal_callable(raw_member, portal_key)
        elif type(raw_member) in (GetSetDescriptorType, MemberDescriptorType) or (
            not mname.startswith("__")
            and hasattr(raw_member, "__get__")
            and hasattr(raw_member, "__set__")
        ):
            _set_cls_attr_or_sticky(
                cls,
                mname,
                _PortalDescriptorProxy(raw_member, portal_key, is_static=False),
                sticky_dlopen,
                bypass_meta=True,
            )


class _PortalDescriptorProxy:
    def __init__(self, desc: object, portal_key: str, *, is_static: bool = False) -> None:
        self._desc, self._pkey, self._is_static = desc, portal_key, is_static
        self.__doc__ = getattr(desc, "__doc__", None)

    def __get__(self, inst: object, owner: Optional[type] = None) -> object:
        if inst is None and not self._is_static:
            return self._desc.__get__(None, owner)  # type: ignore[attr-defined]
        portal_tracker.record(self._pkey)
        return self._desc.__get__(
            inst, owner if owner is not None else (type(inst) if inst is not None else None)
        )  # type: ignore[attr-defined]

    def __set__(self, inst: object, val: object) -> None:
        portal_tracker.record(self._pkey)
        self._desc.__set__(inst, val)  # type: ignore[attr-defined]

    def __delete__(self, inst: object) -> None:
        portal_tracker.record(self._pkey)
        self._desc.__delete__(inst)  # type: ignore[attr-defined]


_PY_PRIMITIVE_SCALARS = (int, float, bool, str, bytes, bytearray, memoryview, type(None))
_REAL_TORCH_ARGS = frozenset(
    {
        "Tensor",
        "Parameter",
        "dtype",
        "layout",
        "memory_format",
        "Stream",
        "Event",
        "Generator",
        "ScriptObject",
    }
)
_REAL_TORCH_MODULES = ("torch", "torch.nn.parameter")


def _is_meta_or_fake_py(x: object, depth: int = 0) -> bool:
    if depth > 8:
        return True
    if isinstance(x, str):
        s_m = x.strip().lower()
        return s_m == "meta" or (s_m.startswith("meta:") and s_m[5:].isdigit())
    if isinstance(x, _PY_PRIMITIVE_SCALARS):
        return False
    tx = type(x)
    if tx.__name__ == "device":
        return getattr(x, "type", None) == "meta"
    if isinstance(x, dict):
        return any(
            _is_meta_or_fake_py(k, depth + 1) or _is_meta_or_fake_py(v, depth + 1)
            for k, v in x.items()
        )
    if isinstance(x, (list, tuple, set, frozenset)):
        return any(_is_meta_or_fake_py(e, depth + 1) for e in x)
    if (
        tx.__module__ not in _REAL_TORCH_MODULES
        or tx.__name__ not in _REAL_TORCH_ARGS
        or any(
            b.__module__ not in _REAL_TORCH_MODULES
            and ("__torch_dispatch__" in b.__dict__ or "__torch_function__" in b.__dict__)
            for b in tx.__mro__
        )
    ):
        return True
    return (
        bool(getattr(x, "is_meta", False))
        or getattr(getattr(x, "device", None), "type", None) == "meta"
        or getattr(x, "fake_mode", None) is not None
    )


def _call_is_meta_or_fake(args: tuple, kwargs: dict) -> bool:
    with contextlib.suppress(Exception):
        if (
            kwargs
            and isinstance(dev_kw := kwargs.get("device"), str)
            and dev_kw.strip().lower().split(":", 1)[0] == "meta"
        ):
            return True
        if _is_meta_or_fake_py(args) or (kwargs and _is_meta_or_fake_py(kwargs)):
            return True
        t_mod = sys.modules.get("torch")
        tg = sys.modules.get("torch._guards") or getattr(t_mod, "_guards", None)
        if callable(df := getattr(tg, "detect_fake_mode", None)) and (
            df((args, kwargs)) is not None or df() is not None
        ):
            return True
        if (
            callable(
                gf := getattr(getattr(t_mod, "overrides", None), "_get_current_function_mode", None)
            )
            and gf() is not None
        ):
            return True
        return bool(
            callable(
                gd := getattr(
                    sys.modules.get("torch.utils._python_dispatch"),
                    "_get_current_dispatch_mode",
                    None,
                )
            )
            and gd() is not None
        )
    return False


def patch_torch_ops_module(torch_ops_mod: ModuleType) -> None:
    for cls_name in ("OpOverloadPacket", "OpOverload"):
        if (cls := getattr(torch_ops_mod, cls_name, None)) is None or getattr(
            cls, "_cbts_patched_call", False
        ):
            continue

        def _make_op_wrapper(orig_call):
            def _patched_call(self, /, *args, **kwargs):
                qname, is_custom_q = "", False
                with contextlib.suppress(Exception):
                    qname = getattr(self, "_qualified_op_name", None) or str(
                        getattr(self, "_name", "") or getattr(self, "__name__", "")
                    )
                    is_custom_q = (
                        "::" in qname and qname.split("::", 1)[0] not in _BUILTIN_TORCH_NAMESPACES
                    )
                is_meta = _call_is_meta_or_fake(args, kwargs) if is_custom_q else False

                def _rec_qname(meta_flag: bool) -> None:
                    if is_custom_q:
                        with contextlib.suppress(Exception):
                            portal_tracker.record(
                                f"{'torch_op_meta' if meta_flag else 'torch_op'}:{qname}"
                            )

                try:
                    res = orig_call(self, *args, **kwargs)
                except NotImplementedError:
                    raise
                except Exception as exc:
                    if type(exc).__name__ != "UnsupportedOperatorException":
                        _rec_qname(is_meta)
                    raise
                if not is_meta and is_custom_q and res is not None:
                    with contextlib.suppress(Exception):
                        is_meta = _is_meta_or_fake_py(res)
                _rec_qname(is_meta)
                return res

            return _patched_call

        with contextlib.suppress(Exception):
            cls.__call__ = _make_op_wrapper(cls.__call__)
            setattr(cls, "_cbts_patched_call", True)


def patch_torch_classes_module(torch_classes_mod: ModuleType) -> None:
    ns_cls = getattr(torch_classes_mod, "_ClassNamespace", None)
    for target_cls, skip_ns in (
        (ns_cls, False),
        (getattr(torch_classes_mod, "_Classes", None), True),
    ):
        if target_cls is None or getattr(target_cls, "_cbts_patched_getattr", False):
            continue

        def _patched_getattr(self, attr: str, _orig=target_cls.__getattr__, _skip: bool = skip_ns):
            cls_obj = _orig(self, attr)
            with contextlib.suppress(Exception):
                if (
                    cls_obj is not None
                    and not isinstance(cls_obj, ModuleType)
                    and not (_skip and ns_cls is not None and isinstance(cls_obj, ns_cls))
                ):
                    ns = getattr(self, "name", "torch_classes") or "torch_classes"
                    if inspect.isclass(cls_obj):
                        _instrument_binding_class(cls_obj, "torch_classes", f"{ns}.{attr}")
                    elif callable(cls_obj):
                        _register_portal_callable(
                            cls_obj, f"portal:torch_classes:{ns}.{attr}.__init__"
                        )
            return cls_obj

        with contextlib.suppress(Exception):
            target_cls.__getattr__ = _patched_getattr
            setattr(target_cls, "_cbts_patched_getattr", True)


def patch_ctypes_cdll() -> None:
    if getattr(ctypes.CDLL, "_cbts_patched_getitem", False):
        return

    def _patched_init(
        self: ctypes.CDLL, name, mode: int = ctypes.DEFAULT_MODE, handle=None, *args, **kwargs
    ):
        _ORIG_CDLL_INIT(self, name, mode, handle, *args, **kwargs)
        if getattr(_CDLL_HOOK_BYPASS, "active", False):
            return
        with contextlib.suppress(Exception):
            if (
                not _safe_fspath_str(name)
                or handle is not None
                or (isinstance(mode, int) and (mode & _RTLD_NOLOAD))
            ):
                return
            hval = getattr(self, "_handle", None)
            _, dlinfo_fn, _ = _dl_resolver() if hval else (None, None, None)
            mapped_path = ""
            if dlinfo_fn is not None:
                lm_ptr = ctypes.POINTER(_LinkMap)()
                if (
                    dlinfo_fn(ctypes.c_void_p(hval), _RTLD_DI_LINKMAP, ctypes.byref(lm_ptr)) == 0
                    and lm_ptr
                ):
                    lname, l_addr = (
                        _safe_fspath_str(lm_ptr.contents.l_name),
                        lm_ptr.contents.l_addr or 0,
                    )
                    if lname:
                        mapped_path = _verified_file(
                            _lookup_proc_maps_path(base_addr=l_addr) if l_addr else "", lname
                        )
            if mapped_path:
                if pkey := _ctypes_portal_key(mapped_path, "<dlopen>"):
                    portal_tracker.record(pkey)
            else:
                portal_tracker.note_drain_failure("native_portal_flush_failed")

    def _patched_getitem(self: ctypes.CDLL, name_or_ordinal):
        func_ptr = _ORIG_CDLL_GETITEM(self, name_or_ordinal)
        if (
            not getattr(_CDLL_HOOK_BYPASS, "active", False)
            and isinstance(name_or_ordinal, str)
            and name_or_ordinal
        ):
            with contextlib.suppress(Exception):
                def_path, _ = _resolve_symbol_mapped_path(
                    ctypes.cast(func_ptr, ctypes.c_void_p).value
                )
                if def_path:
                    object.__getattribute__(func_ptr, "__dict__")["_cbts_portal_key"] = (
                        _ctypes_portal_key(def_path, name_or_ordinal)
                    )
        return func_ptr

    ctypes.CDLL.__init__ = _patched_init  # type: ignore[method-assign]
    ctypes.CDLL.__getitem__ = _patched_getitem  # type: ignore[method-assign]
    setattr(ctypes.CDLL, "_cbts_patched_getitem", True)


def _maybe_instrument_extension(
    module: object, loader: object = None, *, force: bool = False, sys_key: str = ""
) -> None:
    if not isinstance(module, ModuleType):
        return
    mname = getattr(module, "__name__", "") or sys_key or ""
    if not isinstance(mname, str) or mname == "_cbts_torch_dispatch":
        return
    mfile = _safe_fspath_str(getattr(module, "__file__", None)) or _safe_fspath_str(
        getattr(loader, "path", None)
    )
    if (
        ((loader is not None or mfile.endswith(".so")) and portal_tracker.is_repo_shared_lib(mfile))
        or (loader is not None and mname.startswith(("tensorrt_llm", "trtllm")))
        or (mname.startswith(("tensorrt_llm.", "trtllm.")) and mfile.endswith(".so"))
        or mname.startswith("tensorrt_llm.bindings")
        or sys_key.startswith("tensorrt_llm.bindings")
    ):
        tag = (
            posixpath.basename(os.path.realpath(mfile) if os.path.isfile(mfile) else mfile)
            if mfile.endswith(".so")
            else ""
        )
        instrument_binding_module(module, parent_so_tag=tag, force=force)


def patch_extension_loader() -> None:
    loader_cls = importlib.machinery.ExtensionFileLoader
    if getattr(loader_cls, "_cbts_patched_exec", False):
        return

    def _wrap_loader(orig: Callable, *, force: bool) -> Callable:
        def _hook(self: importlib.machinery.ExtensionFileLoader, arg):
            res = orig(self, arg)
            with contextlib.suppress(Exception):
                _maybe_instrument_extension(arg if force else res, self, force=force)
            return res

        return _hook

    loader_cls.create_module = _wrap_loader(loader_cls.create_module, force=False)  # type: ignore[method-assign]
    loader_cls.exec_module = _wrap_loader(loader_cls.exec_module, force=True)  # type: ignore[method-assign]
    setattr(loader_cls, "_cbts_patched_exec", True)


def try_install_torch_dispatch_probe() -> bool:
    if portal_tracker.torch_probe_ready():
        return True
    if portal_tracker._forked_child:
        return False
    if not isinstance(sys.modules.get("torch"), ModuleType):
        return False
    precompiled_so = os.environ.get("CBTS_TORCH_DISPATCH_SO", "").strip()
    if not precompiled_so:
        portal_tracker._torch_dispatch_load_failed = True
        return False
    try:
        if not os.path.isfile(precompiled_so):
            raise FileNotFoundError(f"dispatcher probe library not found: {precompiled_so}")
        spec = importlib.util.spec_from_file_location("_cbts_torch_dispatch", precompiled_so)
        if spec is None or spec.loader is None:
            raise ImportError(f"unable to create module spec for {precompiled_so}")
        ext = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ext)
        ext.install()
        portal_tracker._cpp_dispatch_ext, portal_tracker._cpp_dispatch_installed = ext, True
        return True
    except Exception as exc:
        portal_tracker._torch_dispatch_load_failed = True
        if (err_key := (precompiled_so, repr(exc))) not in portal_tracker._reported_dispatch_errors:
            portal_tracker._reported_dispatch_errors.add(err_key)
            with contextlib.suppress(Exception):
                print(
                    f"[cbts] failed to load dispatcher probe {precompiled_so!r}: {exc!r}",
                    file=sys.stderr,
                )
        return False


def scan_loaded_native_modules() -> None:
    with contextlib.suppress(Exception):
        try_install_torch_dispatch_probe()
    for mkey, patch_fn in (
        ("torch._ops", patch_torch_ops_module),
        ("torch._classes", patch_torch_classes_module),
    ):
        with contextlib.suppress(Exception):
            if isinstance(mod := sys.modules.get(mkey), ModuleType):
                patch_fn(mod)
    for _mname, mod in list(sys.modules.items()):
        with contextlib.suppress(Exception):
            _maybe_instrument_extension(mod, sys_key=_mname if isinstance(_mname, str) else "")


_ORIG_GROUPBY = _itertools_mod.groupby
_HOF_ARG0_CALLABLES: tuple[object, ...] = (
    functools.reduce,
    _itertools_mod.starmap,
    _itertools_mod.takewhile,
    _itertools_mod.dropwhile,
    _itertools_mod.filterfalse,
)


class _GroupbyMeta(type):
    def __instancecheck__(cls, inst: object) -> bool:
        return isinstance(inst, _ORIG_GROUPBY)


class _CbtsGroupby(_ORIG_GROUPBY, metaclass=_GroupbyMeta):  # type: ignore[misc]
    def __new__(cls, iterable, key=None):
        if key is not None and type(key) is not FunctionType:
            with contextlib.suppress(Exception):
                record_c_call_event(key, None)
        return (
            super().__new__(cls, iterable) if key is None else super().__new__(cls, iterable, key)
        )


_IN_FORK_EXEC = threading.local()


def _prepare_spawn_env_with_token(
    env_raw: object, argv_raw: object = None
) -> tuple[object, Optional[str]]:
    ps_mod = sys.modules.get("cbts.coverage.collection.pystart")
    if ps_mod is None or not any(
        getattr(tr_o, "_active", False) and getattr(tr_o, "_owns_native", False)
        for tref in getattr(ps_mod, "_ACTIVE_TRACKERS", ())
        if (tr_o := (tref() if callable(tref) else None)) is not None
    ):
        return env_raw, None
    _s = lambda x: x.decode("utf-8", "ignore") if isinstance(x, bytes) else str(x)  # noqa: E731
    is_map = env_raw is None or isinstance(env_raw, Mapping)
    if env_raw is None:
        eff: dict[str, str] = dict(os.environ)
    elif isinstance(env_raw, Mapping):
        eff = {_s(k): _s(v) for k, v in env_raw.items()}
    else:
        eff = dict(s_e.split("=", 1) for ent in env_raw if "=" in (s_e := _s(ent)))  # type: ignore[union-attr]

    def _pack(d: dict[str, str]) -> object:
        if is_map:
            return d
        as_b = any(isinstance(x, bytes) for x in env_raw) if env_raw else True  # type: ignore[arg-type]
        return [f"{k}={v}".encode("utf-8") if as_b else f"{k}={v}" for k, v in d.items()]

    is_opted_out = False
    if argv_raw is not None:
        with contextlib.suppress(Exception):
            from cbts.coverage.collection import process_roles

            av_s = [_s(a) for a in list(argv_raw)]  # type: ignore[arg-type]
            is_opted_out = process_roles.is_dependency_build_process(
                av_s
            ) or process_roles.is_ray_infra_process(av_s)
    if is_opted_out:
        new_opt = {
            k: v
            for k, v in eff.items()
            if k not in ("CBTS_SPAWN_TOKEN", "CBTS_NATIVE_SPOOL_DIR", "CBTS_COVERAGE_CONFIG")
        }
        if raw_ld := new_opt.get("LD_PRELOAD", ""):
            if kept_ld := _strip_cbts_preload(raw_ld):
                new_opt["LD_PRELOAD"] = ":".join(kept_ld)
            else:
                new_opt.pop("LD_PRELOAD", None)
        return _pack(new_opt), None
    if not (eff.get("CBTS_NATIVE_SPOOL_DIR") and "libcbts_cuda_hook" in eff.get("LD_PRELOAD", "")):
        return env_raw, None
    with portal_tracker._lock:
        portal_tracker._spawn_seq += 1
        tok = f"{os.getpid()}_{portal_tracker._spawn_seq}_{secrets.token_hex(4)}"
    new_d = {k: v for k, v in eff.items() if k != "CBTS_MPI_WORKER"}
    new_d["CBTS_NATIVE_SPOOL_ZERO_HIT"], new_d["CBTS_SPAWN_TOKEN"] = "1", tok
    return _pack(new_d), tok


def _note_spawned_token(sp_tok: Optional[str]) -> None:
    if sp_tok:
        with portal_tracker._lock:
            portal_tracker._expected_child_spawns += 1
            portal_tracker._expected_spawn_tokens.append(sp_tok)


def _patch_spawn_and_subproc() -> None:
    for sp_nm in ("posix_spawn", "posix_spawnp"):
        orig_sp = getattr(os, sp_nm, None)
        if callable(orig_sp) and not getattr(orig_sp, "_cbts_wrapped", False):

            def _mk_sp(fn_sp):
                @functools.wraps(fn_sp)
                def _w_sp(path, argv, env, *args, **kwargs):
                    use_env, sp_tok = env, None
                    with contextlib.suppress(Exception):
                        use_env, sp_tok = _prepare_spawn_env_with_token(env, argv)
                    pid = fn_sp(path, argv, use_env, *args, **kwargs)
                    _note_spawned_token(sp_tok)
                    return pid

                setattr(_w_sp, "_cbts_wrapped", True)
                return _w_sp

            with contextlib.suppress(Exception):
                setattr(os, sp_nm, _mk_sp(orig_sp))
    with contextlib.suppress(Exception):
        import _posixsubprocess

        orig_fe = getattr(_posixsubprocess, "fork_exec", None)
        if callable(orig_fe) and not getattr(orig_fe, "_cbts_wrapped", False):

            @functools.wraps(orig_fe)
            def _w_fe(*args, **kwargs):
                sp_tok: Optional[str] = None
                call_args = list(args)
                pre_idx = (
                    21
                    if (len(call_args) > 21 and callable(call_args[21]))
                    else (
                        len(call_args) - 2
                        if (len(call_args) >= 20 and callable(call_args[-2]))
                        else -1
                    )
                )
                user_preexec = call_args[pre_idx] if pre_idx >= 0 else None
                with contextlib.suppress(Exception):
                    if portal_tracker.consume_cuda_fork() or (
                        callable(user_preexec) and user_preexec is not os.setsid
                    ):
                        portal_tracker._saved_fork_flag = True
                    env_l = call_args[5] if len(call_args) > 5 else None
                    new_env_l, sp_tok = _prepare_spawn_env_with_token(
                        env_l, call_args[0] if call_args else None
                    )
                    if new_env_l is not env_l and len(call_args) > 5:
                        call_args[5] = (
                            [f"{k}={v}".encode("utf-8") for k, v in new_env_l.items()]
                            if isinstance(new_env_l, dict)
                            else new_env_l
                        )
                _IN_FORK_EXEC.active = True
                try:
                    pid = orig_fe(*call_args, **kwargs)
                except Exception:
                    if callable(user_preexec):
                        portal_tracker._saved_fork_flag = True
                    raise
                finally:
                    _IN_FORK_EXEC.active = False
                    with contextlib.suppress(Exception):
                        portal_tracker.consume_cuda_fork()
                _note_spawned_token(sp_tok)
                return pid

            setattr(_w_fe, "_cbts_wrapped", True)
            _posixsubprocess.fork_exec = _w_fe
            if hasattr(subprocess, "_fork_exec"):
                setattr(subprocess, "_fork_exec", _w_fe)


def patch_higher_order_builtins() -> None:
    import bisect
    import builtins
    import heapq
    import itertools

    def _wrap_key_fn(fn_orig):
        @functools.wraps(fn_orig)
        def _wrapped(*args, **kwargs):
            if (kfn := kwargs.get("key")) is not None and type(kfn) is not FunctionType:
                with contextlib.suppress(Exception):
                    record_c_call_event(kfn, None)
            return fn_orig(*args, **kwargs)

        return _wrapped

    for mod_h, names_h in (
        (builtins, ("sorted", "min", "max")),
        (
            bisect,
            ("bisect_left", "bisect_right", "bisect", "insort_left", "insort_right", "insort"),
        ),
        (heapq, ("nsmallest", "nlargest")),
    ):
        if not getattr(mod_h, "_cbts_patched_hof", False):
            for fname in names_h:
                if callable(orig_fn := getattr(mod_h, fname, None)):
                    with contextlib.suppress(Exception):
                        setattr(mod_h, fname, _wrap_key_fn(orig_fn))
            if mod_h is builtins:
                orig_sort = list.sort

                @functools.wraps(orig_sort)
                def _wrapped_list_sort(self, /, *, key=None, reverse=False):
                    if key is not None and type(key) is not FunctionType:
                        with contextlib.suppress(Exception):
                            record_c_call_event(key, None)
                    return orig_sort(self, key=key, reverse=reverse)

                with contextlib.suppress(Exception):
                    for ref_d in gc.get_referents(vars(list)):
                        if type(ref_d) is dict:
                            ref_d["sort"] = _wrapped_list_sort
                            _with_cdll_bypass(
                                lambda: ctypes.pythonapi.PyType_Modified(ctypes.py_object(list))
                            )
                            break
            with contextlib.suppress(Exception):
                setattr(mod_h, "_cbts_patched_hof", True)
    if not getattr(itertools, "_cbts_patched_hof", False):
        with contextlib.suppress(Exception):
            itertools.groupby = _CbtsGroupby  # type: ignore[misc,assignment]
            setattr(itertools, "_cbts_patched_hof", True)
    _patch_spawn_and_subproc()


def install_native_runtime_probes(source_roots: Iterable[str] = ()) -> None:
    global _PROBES_INSTALLED, _TORCH_WATCHER_INSTALLED
    if source_roots:
        portal_tracker.set_source_roots(source_roots)
    if not _TORCH_WATCHER_INSTALLED:
        _TORCH_WATCHER_INSTALLED = True
        sys.meta_path.insert(
            0,
            ImportCompletionWatcher(
                dict.fromkeys(("torch", "torch._ops", "torch._classes"), scan_loaded_native_modules)
            ),
        )
    if not _PROBES_INSTALLED:
        _PROBES_INSTALLED = True
        patch_ctypes_cdll()
        patch_extension_loader()
        patch_higher_order_builtins()
    scan_loaded_native_modules()


if __name__ == "__main__":
    import argparse

    portal_tracker.disable_cuda_in_process()

    parser = argparse.ArgumentParser(
        description="Prepare CBTS native probes for a worker or package."
    )
    parser.add_argument("source", nargs="?", default="")
    parser.add_argument("--prebuild", type=Path)
    args = parser.parse_args()
    if args.prebuild:
        args.prebuild.mkdir(parents=True, exist_ok=True)
        _prepare_probes(args.prebuild, [])
    else:
        _prepare_worker_probes(args.source)
