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
import functools
import gc
import importlib.machinery
import importlib.util
import inspect
import os
import posixpath
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import threading
import weakref
from collections import deque
from pathlib import Path
from types import (
    BuiltinFunctionType,
    FunctionType,
    GetSetDescriptorType,
    MemberDescriptorType,
    ModuleType,
)
from typing import Callable, Iterable, Iterator, Optional

from cbts.coverage.collection.import_watch import ImportCompletionWatcher

NATIVE_PORTAL_SENTINEL = "<native_portal>"
NATIVE_TOUCH_QUALNAME = "<native>"
NATIVE_REPORT_ONLY_QUALNAME = "<native_report_only>"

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
    "aten autograd higher_order prim prims profiler inductor quantized c10d c10d_functional torchvision torchaudio _c10d_functional".split()
)
_STDLIB_ROOT_MODULES: frozenset[str] = sys.stdlib_module_names | frozenset(sys.builtin_module_names)
_BUILTIN_TYPES: frozenset[type] = frozenset(
    v for v in vars(builtins).values() if isinstance(v, type)
)
_PICKLE_HOOK_NAMES = frozenset("__getstate__ __setstate__ __reduce__ __reduce_ex__".split())
_OBJECT_DEFAULT_PICKLE_HOOKS = frozenset(
    h for n in _PICKLE_HOOK_NAMES if (h := getattr(object, n, None)) is not None
)

_CPP_BUILTIN_NS = ", ".join(f'"{ns}"' for ns in sorted(_BUILTIN_TORCH_NAMESPACES))
TORCH_DISPATCH_EXT_CPP = f"""#include <ATen/record_function.h>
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
void install_cbts_callback() {{
    std::lock_guard<std::mutex> lk(g_mu);
    pid_t cur = getpid();
    if (g_h && g_pid.load(std::memory_order_acquire) == cur) return;
    g_pid.store(cur, std::memory_order_release);
    if (g_h) return;
    g_h = at::addGlobalCallback(at::RecordFunctionCallback(
        [](const at::RecordFunction& fn) -> std::unique_ptr<at::ObserverContext> {{
            if (getpid() == g_pid.load(std::memory_order_acquire) && is_custom_op(fn.name())) {{
                auto dks = fn.dispatch_key_set();
                if (!dks.has(c10::DispatchKey::Meta) && !dks.has(c10::DispatchKey::Python) &&
                    !dks.has(c10::DispatchKey::PythonTLSSnapshot) &&
                    !dks.has(c10::DispatchKey::PythonDispatcher)) {{
                    std::lock_guard<std::mutex> lk(g_mu); g_ops.emplace(fn.name());
                }}
            }}
            return nullptr;
        }}, [](const at::RecordFunction&, at::ObserverContext*) {{}}).scopes({{at::RecordScope::FUNCTION}}));
}}
pybind11::list drain_cbts_ops() {{
    if (getpid() != g_pid) return pybind11::list();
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
            os.chmod(out_path.parent, 0o700)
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


def build_cuda_preload_hook(out_so: str | Path) -> Path:
    cc = _find_compiler("CC", ("gcc", "cc", "clang"), "libcbts_cuda_hook.so")
    c_src = str(Path(__file__).with_name("cbts_cuda_hook.c"))
    flags = "-std=c11 -O2 -shared -fPIC".split()
    return _atomic_compile_shared(
        lambda tmp: [cc, *flags, c_src, "-o", str(tmp), "-ldl", "-lpthread"], out_so
    )


def build_torch_dispatch_hook(out_so: str | Path) -> Path:
    cxx = _find_compiler("CXX", ("g++", "c++", "clang++"), "_cbts_torch_dispatch.so")
    import torch
    from torch.utils import cpp_extension

    py_inc = sysconfig.get_paths().get("include") or ""
    inc = [f"-I{p}" for p in (*cpp_extension.include_paths(), py_inc) if p]
    libs = [
        f for lp in cpp_extension.library_paths() if lp for f in (f"-L{lp}", f"-Wl,-rpath,{lp}")
    ]
    abi = int(getattr(torch._C, "_GLIBCXX_USE_CXX11_ABI", 1))
    with tempfile.TemporaryDirectory(prefix="cbts_torch_ext_") as tmpdir:
        cpp_file = Path(tmpdir) / "cbts_torch_dispatch.cpp"
        cpp_file.write_text(TORCH_DISPATCH_EXT_CPP, encoding="utf-8")
        c_flags = [
            *"-std=c++20 -O2 -shared -fPIC -DTORCH_EXTENSION_NAME=_cbts_torch_dispatch".split(),
            f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
        ]
        l_flags = "-ltorch -ltorch_cpu -ltorch_python -lc10".split()
        return _atomic_compile_shared(
            lambda tmp: [cxx, *c_flags, *inc, str(cpp_file), *libs, *l_flags, "-o", str(tmp)],
            out_so,
        )


def _wheel_matches(expected: str) -> bool:
    if not expected:
        return False
    from importlib import metadata

    try:
        urls = metadata.metadata("tensorrt-llm").get_all("Project-URL") or ()
    except metadata.PackageNotFoundError:
        return False
    found_commit = False
    for url in urls:
        if "Source Commit" in url and "/commit/" in url:
            commit = url.rsplit("/commit/", 1)[1].strip().lower()
            if commit:
                found_commit = True
                if commit != expected:
                    return False
    return found_commit


def _install_probe(path: Path, candidates: list[Path], build: Callable[[Path], Path]) -> None:
    for directory in candidates:
        src = directory / path.name
        try:
            if src.is_file() and src.stat().st_size:
                with _shared_output(path) as tmp:
                    shutil.copyfile(src, tmp)
                return
        except OSError as exc:
            print(f"WARNING: CBTS cannot copy {src}: {exc}", file=sys.stderr)
    build(path)


_CUDA_PROBE = "libcbts_cuda_hook.so"
_DISPATCH_PROBE = "_cbts_torch_dispatch.so"
_PROBE_BUILDERS = {_CUDA_PROBE: build_cuda_preload_hook, _DISPATCH_PROBE: build_torch_dispatch_hook}


def _is_safe_probe_path(path: Path) -> bool:
    """Verify `path` is a non-symlink regular file owned by current UID or root and not world-writable."""
    import stat

    try:
        st = os.lstat(path)
    except OSError:
        return False
    return (
        stat.S_ISREG(st.st_mode)
        and st.st_size > 0
        and st.st_uid in (os.getuid(), 0)
        and (st.st_mode & 0o002) == 0
    )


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
                if not (reuse and _is_safe_probe_path(path)):
                    _install_probe(path, candidates, build)
                if _is_safe_probe_path(path):
                    active.add(name)
                    continue
                raise OSError(f"unsafe probe binary permissions or symlink: {path}")
            except Exception as exc:
                print(f"WARNING: CBTS cannot prepare {name}: {exc}", file=sys.stderr)
        if clean:
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)
    return active


def _prepare_worker_probes(source: str = "") -> None:
    """Emit only the worker's probe variables. Manual rcfile setup reuses existing binaries."""
    import fcntl
    import stat

    root = Path(os.environ.get("CBTS_NATIVE_DIR") or f"/tmp/cbts_native_{os.getuid()}")
    expected = os.environ.get("CBTS_EXPECTED_COMMIT", "").strip().lower()
    external = os.environ.get("CBTS_EXTERNAL_WHEEL", "").lower() == "true"
    in_ci = bool(
        os.environ.get("JENKINS_URL")
        or os.environ.get("CI")
        or os.environ.get("CBTS_REQUIRE_EXPECTED_COMMIT") == "1"
    )
    enabled = not external and (_wheel_matches(expected) if (expected or in_ci) else True)
    if not enabled:
        reason = "external wheel" if external else f"wheel commit differs from {expected}"
        print(f"WARNING: CBTS skipping native probes ({reason})", file=sys.stderr)

    candidates: list[Path] = []
    if env_dir := os.environ.get("CBTS_PREBUILT_NATIVE_DIR"):
        candidates.append(Path(env_dir))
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
        existed_root = root.exists()
        root.mkdir(parents=True, exist_ok=True)
        if not existed_root:
            with contextlib.suppress(OSError):
                os.chmod(root, 0o700)
        st_r = os.lstat(root)
        if not stat.S_ISDIR(st_r.st_mode) or st_r.st_uid not in (os.getuid(), 0) or (st_r.st_mode & 0o002):
            raise OSError(f"unsafe probe directory ownership/permissions: {root}")
        lock_fd = os.open(
            str(root / ".install.lock"),
            os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0),
            0o600,
        )
        with os.fdopen(lock_fd, "r+", encoding="utf-8") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if job and enabled:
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

    preload = [
        entry
        for entry in os.getenv("LD_PRELOAD", "").replace(":", " ").split()
        if os.path.basename(entry) != _CUDA_PROBE
    ]
    if _CUDA_PROBE in active:
        preload.insert(0, str(root / _CUDA_PROBE))
    print("LD_PRELOAD=" + ":".join(preload))
    print(
        "CBTS_TORCH_DISPATCH_SO="
        + (str(root / _DISPATCH_PROBE) if _DISPATCH_PROBE in active else "")
    )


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
    ("_cuda_advance_epoch_fn", "cbts_cuda_advance_context_epoch", [], None),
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
        self._cpp_dispatch_ext: Optional[ModuleType] = None
        self._cpp_dispatch_installed = self._torch_dispatch_load_failed = False
        self._reported_dispatch_errors: set[tuple[str, str]] = set()
        for attr, *_ in _CUDA_HOOK_SPECS:
            setattr(self, attr, None)

    def _check_fork(self) -> None:
        if (cur_pid := os.getpid()) != self._owner_pid:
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
        if any(seg in norm for seg in _BUNDLED_EXTERNAL_LIB_SEGMENTS):
            return False
        return (
            real.startswith(self._source_roots)
            if self._source_roots
            else ("/tensorrt_llm/" in norm or "/tensorrt_llm_" in norm)
        )

    def _locked_add(self, attr: str, val: object) -> None:
        if isinstance(val, str) and val:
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
        found_drain = False
        for attr, sym_name, argtypes, restype in _CUDA_HOOK_SPECS:
            try:
                fn = _with_cdll_bypass(_ORIG_CDLL_GETITEM, handle, sym_name)
            except Exception:
                fn = getattr(handle, sym_name, None)
            if fn is not None:
                fn.argtypes, fn.restype = argtypes, restype
                setattr(self, attr, fn)
                if attr == "_cuda_drain_fn":
                    found_drain = True
        if found_drain:
            self._cuda_resolved = True

    def _resolve_cuda_drain(self) -> None:
        if self._cuda_resolved or self._forked_child or self._cuda_disabled_in_proc:
            return
        with self._lock:
            if self._cuda_resolved or self._forked_child or self._cuda_disabled_in_proc:
                return
            try:
                if (raw := _dl_resolver()[0]) is not None:
                    self.bind_cuda_hook_lib(raw)
            except Exception:
                pass
            finally:
                self._cuda_resolved = True

    def advance_cuda_context_epoch(self) -> None:
        self._check_fork()
        if self._forked_child or self._cuda_disabled_in_proc:
            return
        self._resolve_cuda_drain()
        if self._cuda_advance_epoch_fn is not None:
            with contextlib.suppress(Exception):
                self._cuda_advance_epoch_fn()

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

    def torch_probe_ready(self) -> bool:
        self._check_fork()
        return bool(
            not self._forked_child and self._cpp_dispatch_installed and self._cpp_dispatch_ext
        )

    def _consume_cuda_taint(self, fn_attr: str, *, record_err: bool = False) -> bool:
        if (fn := getattr(self, fn_attr)) is None:
            return False
        try:
            return fn() != 0
        except Exception:
            if record_err:
                self.note_drain_failure(
                    "native_cuda_loss_read_failed"
                    if "loss" in fn_attr
                    else "native_cuda_overflow_read_failed"
                )
            return False

    def _drain_cuda_buf(self, out: Optional[set[str]], cap: int, max_rounds: int) -> bool:
        buf = ctypes.create_string_buffer(cap)
        for _ in range(max_rounds):
            if not (nbytes := self._cuda_drain_fn(buf, cap)):  # type: ignore[misc]
                return False
            if out is not None:
                out.update(
                    ln
                    for ln in buf.raw[:nbytes].decode("utf-8", errors="ignore").splitlines()
                    if ln
                )
        return True

    def disable_cuda_in_process(self) -> None:
        self._check_fork()
        self._resolve_cuda_drain()
        if self._cuda_disable_fn is not None:
            with contextlib.suppress(Exception):
                self._cuda_disable_fn()
        elif self._cuda_drain_fn is not None:
            with contextlib.suppress(Exception):
                self._drain_cuda_buf(None, 65536, 16)
            self._consume_cuda_taint("_cuda_overflow_fn")
            self._consume_cuda_taint("_cuda_loss_fn")
        self._cuda_disabled_in_proc = True
        for attr, *_ in _CUDA_HOOK_SPECS:
            setattr(self, attr, None)

    def drain_with_flags(self) -> tuple[set[str], bool, bool]:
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
                    had_overflow = self._drain_cuda_buf(out, 262144, 256)
                except Exception:
                    self.note_drain_failure("native_cuda_drain_failed")

            if self._consume_cuda_taint("_cuda_overflow_fn", record_err=True):
                had_overflow = True
            had_loss = self._consume_cuda_taint("_cuda_loss_fn", record_err=True)

            if self._cpp_dispatch_ext is not None:
                try:
                    out.update(f"torch_op:{op}" for op in self._cpp_dispatch_ext.drain() if op)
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
        or (so_tag.endswith(".so") and _is_immutable_type(cls))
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


def _register_portal_callable(obj: object, portal_key: str) -> None:
    if obj is None or not isinstance(portal_key, str) or not portal_key:
        return
    for target in (obj, getattr(obj, "__func__", None)):
        if target is None:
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
            or (
                fn_type is BuiltinFunctionType
                and getattr(fn, "__name__", "") == "run"
                and isinstance(getattr(fn, "__self__", None), contextvars.Context)
            )
        ):
            if arg0 is not None and type(arg0) is not FunctionType:
                record_c_call_event(arg0, None)
            return True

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

        self_obj = getattr(fn, "__self__", None)
        if self_obj is not None and not isinstance(self_obj, ModuleType):
            if (
                getattr(type(self_obj), "__name__", "") == "ScriptObject"
                or inspect.getattr_static(self_obj, "_type", None) is not None
            ) and _record_script_method(self_obj, getattr(fn, "__name__", "")):
                return True
            s_cls = self_obj if isinstance(self_obj, type) else type(self_obj)
            mname = getattr(fn, "__name__", "")
            if (
                reg := _lookup_portal_type(s_cls, mname if isinstance(mname, str) else "")
            ) is not None:
                portal_tracker.record(
                    f"portal:{reg[0]}:{reg[1]}.{mname}"
                    if isinstance(mname, str) and mname
                    else f"portal:{reg[0]}:{reg[1]}"
                )
                return True
            return saw_poly

        if (
            self_obj is None
            and arg0 is not None
            and isinstance(decl_cls := getattr(fn, "__objclass__", None), type)
        ):
            if (reg := _REGISTERED_PORTAL_TYPES.get(decl_cls)) is not None:
                mname = getattr(fn, "__name__", "") or getattr(fn, "__qualname__", "")
                if isinstance(mname, str) and "." in mname:
                    mname = mname.rsplit(".", 1)[-1]
                portal_tracker.record(
                    f"portal:{reg[0]}:{reg[1]}.{mname}"
                    if isinstance(mname, str) and mname
                    else f"portal:{reg[0]}:{reg[1]}"
                )
                return True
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
        if _is_immutable_type(cls):
            raise TypeError("immutable C type")
        if force_dict or (bypass_meta and type(cls) is not type):
            cls_dict = vars(cls)
            if isinstance(cls_dict, dict):
                cls_dict[mname] = val
                return
            for ref in gc.get_referents(cls_dict):
                if type(ref) is dict:
                    ref[mname] = val
                    with contextlib.suppress(Exception):
                        ctypes.pythonapi.PyType_Modified(ctypes.py_object(cls))
                    return
            portal_tracker.add_sticky_portal(sticky)
        else:
            setattr(cls, mname, val)
    except TypeError:
        portal_tracker.add_sticky_portal(sticky)
    except Exception:
        portal_tracker.add_sticky_portal(sticky)


def _is_static_prop(cls: type, m: object) -> bool:
    del cls
    if isinstance(m, _PortalDescriptorProxy):
        return m._is_static
    return "static_property" in type(m).__name__.lower()


def _hook_meta_setattr(mcls: type) -> bool:
    if getattr(mcls, "_cbts_patched_mset", False):
        return True
    if mcls is type or _is_immutable_type(mcls):
        return False
    orig_mset = mcls.__setattr__

    def _patched_mset(target_cls: type, attr: str, val: object) -> None:
        for base in getattr(target_cls, "__mro__", ()):
            with contextlib.suppress(Exception):
                if (cur := vars(base).get(attr)) is not None:
                    if (
                        isinstance(cur, _PortalDescriptorProxy)
                        and cur._is_static
                        and not isinstance(val, _PortalDescriptorProxy)
                    ):
                        cur.__set__(target_cls, val)
                        return
                    break
        orig_mset(target_cls, attr, val)

    with contextlib.suppress(Exception):
        type.__setattr__(mcls, "__setattr__", _patched_mset)
        type.__setattr__(mcls, "_cbts_patched_mset", True)
        return True
    return False


def _instrument_binding_class(cls: type, so_tag: str, cls_qual: str) -> None:
    if id(cls) in _INSTRUMENTED_OBJS or _is_non_binding_class(cls, so_tag):
        return
    cls_mod = getattr(cls, "__module__", "") or ""
    _INSTRUMENTED_OBJS.add(id(cls))
    _REGISTERED_PORTAL_TYPES[cls] = (so_tag, cls_qual)
    sticky_dlopen = f"portal:{so_tag}:<dlopen>"

    for mname, raw_member in list(vars(cls).items()):
        portal_key = f"portal:{so_tag}:{cls_qual}.{mname}"
        if mname.startswith("__") and mname.endswith("__"):
            if mname in ("__init__", "__call__") and type(raw_member) is FunctionType:
                _try_setattr(cls, mname, _wrap_callable(raw_member, portal_key))
            elif mname == "__call__" and (callable(raw_member) or hasattr(raw_member, "__get__")):
                _register_portal_callable(raw_member, portal_key)
            elif (
                mname in _PICKLE_HOOK_NAMES
                and raw_member not in _OBJECT_DEFAULT_PICKLE_HOOKS
                and (callable(raw_member) or hasattr(raw_member, "__get__"))
            ):
                _set_cls_attr_or_sticky(
                    cls,
                    mname,
                    _wrap_callable(raw_member, portal_key, descr_bind=True),
                    sticky_dlopen,
                )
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
            else:
                portal_tracker.add_sticky_portal(sticky_dlopen)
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


def _has_fake_tensor(obj: object, _seen: Optional[set[int]] = None) -> bool:
    if obj is None or isinstance(obj, (int, float, bool, str, bytes)):
        return False
    if type(obj).__name__ == "FakeTensor":
        return True
    dev = getattr(obj, "device", None)
    if dev is not None and getattr(dev, "type", None) == "meta":
        return True
    seen = set() if _seen is None else _seen
    oid = id(obj)
    if oid in seen:
        return False
    seen.add(oid)
    if isinstance(obj, dict):
        return any(_has_fake_tensor(v, seen) for v in obj.values())
    if isinstance(obj, (list, tuple, set, frozenset, deque)):
        return any(_has_fake_tensor(x, seen) for x in obj)
    if hasattr(obj, "__dict__") and isinstance(obj.__dict__, dict):
        if any(_has_fake_tensor(v, seen) for v in obj.__dict__.values()):
            return True
    for base in type(obj).__mro__:
        if slots := base.__dict__.get("__slots__"):
            snames = (slots,) if isinstance(slots, str) else slots
            bname = base.__name__.lstrip("_")
            for sn in snames:
                an = f"_{bname}{sn}" if (sn.startswith("__") and not sn.endswith("__") and bname) else sn
                if hasattr(obj, an) and _has_fake_tensor(getattr(obj, an), seen):
                    return True
    return False


def _in_fake_tensor_mode() -> bool:
    torch_mod = sys.modules.get("torch")
    if not isinstance(torch_mod, ModuleType):
        return False
    pd = getattr(getattr(torch_mod, "utils", None), "_python_dispatch", None)
    get_mode = getattr(pd, "_get_current_dispatch_mode", None)
    if callable(get_mode):
        mode = get_mode()
        if mode is not None:
            return True
    return False


def patch_torch_ops_module(torch_ops_mod: ModuleType) -> None:
    for cls_name in ("OpOverloadPacket", "OpOverload"):
        if (cls := getattr(torch_ops_mod, cls_name, None)) is None or getattr(
            cls, "_cbts_patched_call", False
        ):
            continue

        def _make_op_wrapper(orig_call):
            def _patched_call(self, /, *args, **kwargs):
                try:
                    if not _in_fake_tensor_mode() and not any(
                        _has_fake_tensor(a) for a in (*args, *kwargs.values())
                    ):
                        qname = getattr(self, "_qualified_op_name", None) or str(
                            getattr(self, "_name", "") or getattr(self, "__name__", "")
                        )
                        if (
                            "::" in qname
                            and qname.split("::", 1)[0] not in _BUILTIN_TORCH_NAMESPACES
                        ):
                            portal_tracker.record(f"torch_op:{qname}")
                except Exception:
                    portal_tracker.note_drain_failure("native_portal_flush_failed")
                return orig_call(self, *args, **kwargs)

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
        try:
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
        except Exception:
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
    with portal_tracker._drain_lock:
        if portal_tracker.torch_probe_ready():
            return True
        if portal_tracker._forked_child:
            return False
        precompiled_so = os.environ.get("CBTS_TORCH_DISPATCH_SO", "").strip()
        if not precompiled_so:
            portal_tracker._torch_dispatch_load_failed = False
            return False
        if not isinstance(sys.modules.get("torch"), ModuleType):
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
            portal_tracker._torch_dispatch_load_failed = False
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
    scan_loaded_native_modules()


def collect_loaded_product_build_ids() -> dict[str, list[str]]:
    """Collect `{canonical_so_basename: [hex_build_id, ...]}` for loaded TensorRT-LLM `.so` files."""
    from cbts.coverage.collection.native_build_graph import (
        normalize_so_basename,
        read_elf_gnu_build_id,
    )

    seen_paths: set[str] = set()
    out: dict[str, set[str]] = {}
    try:
        with open("/proc/self/maps", encoding="utf-8", errors="ignore") as f:
            for line in f:
                parts = line.strip().split(None, 5)
                if len(parts) < 6:
                    continue
                p = parts[5].strip()
                if (
                    not p.startswith("/")
                    or p in seen_paths
                    or ".so" not in os.path.basename(p)
                    or "tensorrt_llm" not in p
                ):
                    continue
                seen_paths.add(p)
                if bid := read_elf_gnu_build_id(p):
                    out.setdefault(normalize_so_basename(p), set()).add(bid)
    except OSError:
        pass
    return {k: sorted(v) for k, v in sorted(out.items())}


if __name__ == "__main__":
    import argparse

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
