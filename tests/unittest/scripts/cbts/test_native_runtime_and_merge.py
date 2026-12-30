# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""End-to-end tests for 4-way runtime probes, CUDA Graph replay, and TouchDB file-v3 merge."""

from __future__ import annotations

import contextlib
import itertools
import json
import os
import shutil
import socket
import sqlite3
import subprocess
import sys
import sysconfig
import tempfile
import textwrap
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

import pytest
from click.testing import CliRunner

__extra_import_path__ = ["~/jenkins/scripts/cbts"]
import cbts.coverage.collection.compact_db as compact_db_mod
from cbts.command.coverage.collection.pystart_report import main as pystart_report_main
from cbts.coverage.collection.channel import ChannelError, ContextServer, ContextSubscriber
from cbts.coverage.collection.compact_db import write_leaf_database
from cbts.coverage.collection.native_build_graph import NativeBuildGraph
from cbts.coverage.collection.native_runtime import NATIVE_PORTAL_SENTINEL, build_cuda_preload_hook
from cbts.coverage.collection.pystart import PyStartTracker
from cbts.coverage.selection.touch_db import TouchDB

pytestmark = pytest.mark.cpu_only

_REPO_ROOT = Path(__file__).resolve().parents[4]
_CBTS_OUTER_DIR = _REPO_ROOT / "jenkins" / "scripts" / "cbts"
_CBTS_INJECTORS_DIR = _CBTS_OUTER_DIR / "cbts_injectors"
_SOCK_SEQ = itertools.count()
_JSON_MARKER = "__CBTS_CHILD_JSON__="


def _find_c_compiler() -> str:
    if prebuilt := os.environ.get("CBTS_PREBUILT_NATIVE_DIR"):
        from cbts.coverage.collection.native_runtime import _prebuilt_so_matches_host_abi

        hook_p = Path(prebuilt) / "libcbts_cuda_hook.so"
        if not hook_p.is_file() or not _prebuilt_so_matches_host_abi(hook_p):
            pytest.fail(
                f"CBTS_PREBUILT_NATIVE_DIR={prebuilt!r} missing or ABI-mismatched libcbts_cuda_hook.so"
            )
        if os.environ.get("CBTS_REQUIRE_NATIVE_PROBES") == "1":
            td_so = Path(prebuilt) / "_cbts_torch_dispatch.so"
            if not td_so.is_file() or not _prebuilt_so_matches_host_abi(td_so):
                pytest.fail(
                    f"CBTS_PREBUILT_NATIVE_DIR={prebuilt!r} missing or ABI-mismatched _cbts_torch_dispatch.so"
                )
    cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
    if not cc:
        if os.environ.get("CBTS_REQUIRE_NATIVE_PROBES") == "1" and not os.environ.get(
            "CBTS_PREBUILT_NATIVE_DIR"
        ):
            pytest.fail("C compiler required when CBTS_REQUIRE_NATIVE_PROBES=1")
        pytest.skip("C compiler required")
    return cc


def _require_python_headers() -> tuple[str, str]:
    cc = _find_c_compiler()
    py_inc = sysconfig.get_paths().get("include", "")
    if not py_inc or not (Path(py_inc) / "Python.h").is_file():
        if os.environ.get("CBTS_REQUIRE_NATIVE_PROBES") == "1":
            pytest.fail("C compiler and Python.h required when CBTS_REQUIRE_NATIVE_PROBES=1")
        pytest.skip("C compiler and Python.h required")
    return cc, py_inc


def _sqlite_default_connect_supports_attach_uri() -> bool:
    with sqlite3.connect(":memory:") as con:
        return "USE_URI" in {r[0] for r in con.execute("PRAGMA compile_options")}


_HOST_SQLITE_NEEDS_URI_FLAG = not _sqlite_default_connect_supports_attach_uri()


@pytest.fixture(autouse=True)
def _compat_sqlite_attach_uri_on_non_uri_builds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Allow `merge_databases` tests to run on Python builds compiled with `SQLITE_USE_URI=0`."""
    if not _HOST_SQLITE_NEEDS_URI_FLAG:
        return
    real_connect = sqlite3.connect

    def _connect_with_uri(database: Any, *args: Any, **kwargs: Any) -> sqlite3.Connection:
        kwargs.setdefault("uri", True)
        return real_connect(database, *args, **kwargs)

    monkeypatch.setattr(compact_db_mod.sqlite3, "connect", _connect_with_uri)


def _sanitized_child_env(
    *,
    extra_env: Mapping[str, str] | None = None,
    preload_libs: Sequence[str | Path] = (),
    include_injector: bool = False,
) -> dict[str, str]:
    """Build a clean child environment preserving `cbts` and unrelated `LD_PRELOAD` entries."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("CBTS_")}

    raw_py_path = os.pathsep.join(
        p for p in ((extra_env or {}).get("PYTHONPATH", ""), env.get("PYTHONPATH", "")) if p
    )
    kept_py: list[str] = []
    if include_injector:
        kept_py.append(str(_CBTS_INJECTORS_DIR))
    kept_py.append(str(_CBTS_OUTER_DIR))
    for entry in raw_py_path.split(os.pathsep):
        if not entry:
            continue
        norm = os.path.normpath(entry)
        if not include_injector and os.path.basename(norm) == "cbts_injectors":
            continue
        if norm not in kept_py:
            kept_py.append(norm)
    env["PYTHONPATH"] = os.pathsep.join(kept_py)

    raw_preload = env.get("LD_PRELOAD", "")
    unrelated_preloads = [
        item
        for tok in raw_preload.split(":")
        for item in tok.split()
        if item and "libcbts_cuda_hook" not in os.path.basename(item)
    ]
    merged_preloads = [str(p) for p in preload_libs if p] + unrelated_preloads
    if merged_preloads:
        env["LD_PRELOAD"] = ":".join(merged_preloads)
    else:
        env.pop("LD_PRELOAD", None)

    if extra_env:
        for ek, ev in extra_env.items():
            if ek != "PYTHONPATH":
                env[ek] = ev
    return env


def _installed_wheel_source_commit(extra_paths: Sequence[str] = ()) -> str:
    from importlib import metadata as _im_meta

    with contextlib.suppress(Exception):
        for _d in _im_meta.distributions(path=[*extra_paths, *sys.path]):
            if (_d.metadata.get("Name") or "").lower().replace("_", "-") == "tensorrt-llm":
                for _u in _d.metadata.get_all("Project-URL") or ():
                    if "Source Commit" in _u and "/commit/" in _u:
                        return _u.rsplit("/commit/", 1)[1].strip().lower()
                break
    return ""


def _run_isolated_python(
    script: str,
    *,
    payload: Mapping[str, Any] | None = None,
    extra_env: Mapping[str, str] | None = None,
    preload_libs: Sequence[str | Path] = (),
    include_injector: bool = False,
    cwd: str | Path | None = None,
    python_args: Sequence[str] = (),
) -> dict[str, Any]:
    """Execute `script` in a fresh Python interpreter and decode its `emit(...)` JSON dict."""
    env = _sanitized_child_env(
        extra_env=extra_env,
        preload_libs=preload_libs,
        include_injector=include_injector,
    )
    w_sha = _installed_wheel_source_commit(env.get("PYTHONPATH", "").split(os.pathsep))
    if w_sha and payload:
        for pv in payload.values():
            if isinstance(pv, str) and os.path.isdir(pv) and not (Path(pv) / ".git").exists():
                (Path(pv) / ".git").mkdir(exist_ok=True)
                (Path(pv) / ".git" / "HEAD").write_text(f"{w_sha}\n", encoding="utf-8")
    if payload is not None:
        env["TEST_PAYLOAD_JSON"] = json.dumps(payload)

    prelude = textwrap.dedent(
        f"""
        import json as _cbts_json, os as _cbts_os, sqlite3 as _cbts_sql
        PAYLOAD = _cbts_json.loads(_cbts_os.environ.get("TEST_PAYLOAD_JSON", "{{}}"))
        if {w_sha!r} and not _cbts_os.environ.get("CBTS_EXPECTED_COMMIT"):
            import pathlib as _cbts_pl, tempfile as _cbts_tf
            from cbts.coverage.collection import pystart as _cbts_ps
            for _pv in PAYLOAD.values():
                if isinstance(_pv, str) and _cbts_os.path.isdir(_pv) and not (_cbts_pl.Path(_pv) / ".git").exists():
                    (_cbts_pl.Path(_pv) / ".git").mkdir(exist_ok=True)
                    (_cbts_pl.Path(_pv) / ".git" / "HEAD").write_text(f"{w_sha}\\n", "utf-8")
            _w_base = next(
                (v for v in PAYLOAD.values() if isinstance(v, str) and _cbts_os.path.isdir(v)),
                _cbts_tf.gettempdir(),
            )
            _w_dir = _cbts_pl.Path(_w_base) / ".cbts_wheel_git"
            (_w_dir / ".git").mkdir(parents=True, exist_ok=True)
            (_w_dir / ".git" / "HEAD").write_text(f"{w_sha}\\n", "utf-8")
            _cbts_ps.REPOSITORY_ROOT = str(_w_dir)
        def emit(data):
            print({_JSON_MARKER!r} + _cbts_json.dumps(data), flush=True)
        def portals_of(tr, ctx):
            return sorted(q for f, q in tr._data.get(ctx, set()) if f == {NATIVE_PORTAL_SENTINEL!r})
        def portal_rows_by_test(db_path):
            q_sql = "SELECT test, qualname FROM touch_rows WHERE file = ?"
            with _cbts_sql.connect(db_path) as con:
                rows = con.execute(q_sql, ({NATIVE_PORTAL_SENTINEL!r},)).fetchall()
            out = {{}}
            for t, q in rows:
                out.setdefault(t, []).append(q)
            return {{k: sorted(v) for k, v in out.items()}}
        """
    )
    full_code = prelude + "\n" + textwrap.dedent(script)
    proc = subprocess.run(
        [sys.executable, *python_args, "-c", full_code],
        env=env,
        cwd=str(cwd) if cwd is not None else None,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode == 0, (
        f"Child failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(_JSON_MARKER):
            return json.loads(line[len(_JSON_MARKER) :])
    return {}


def _compile_c(
    out_path: Path,
    c_code: str,
    *,
    shared: bool = True,
    py_ext: bool = False,
    std_c11: bool = False,
    extra: Sequence[str | Path] = (),
) -> Path:
    cc, py_inc = _require_python_headers() if py_ext else (_find_c_compiler(), "")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        c_src = Path(td) / "unit.c"
        c_src.write_text(textwrap.dedent(c_code), encoding="utf-8")
        cmd = [cc, *(["-std=c11"] if std_c11 else []), "-O2"]
        if shared:
            cmd.extend(["-shared", "-fPIC", f"-Wl,-soname,{out_path.name}"])
        if py_inc:
            cmd.append(f"-I{py_inc}")
        staged = Path(td) / out_path.name
        cmd.extend([str(c_src), *(str(x) for x in extra), "-o", str(staged)])
        subprocess.run(cmd, check=True)
        shutil.move(str(staged), str(out_path))
    return out_path


def _compile_py_ext(ext_dir: Path, mod_name: str, c_code: str) -> Path:
    ext_dir.mkdir(parents=True, exist_ok=True)
    so_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    return _compile_c(ext_dir / f"{mod_name}{so_suffix}", c_code, py_ext=True)


def _invoke_report(
    glob_pat: str | Path,
    out_sqlite: Path,
    *,
    graphs: Sequence[NativeBuildGraph | Path] = (),
    source_root: Path | None = None,
    allow_unrostered: bool = True,
):
    args = ["--glob", str(glob_pat), "--out-sqlite", str(out_sqlite)]
    if allow_unrostered:
        args.append("--allow-unrostered-stages")
    for idx, g in enumerate(graphs):
        if isinstance(g, NativeBuildGraph):
            gp = out_sqlite.with_name(f".{out_sqlite.stem}_g{idx}.json.gz")
            g.save_json_gz(gp)
        else:
            gp = g
        args.extend(["--native-build-graph", str(gp)])
    if source_root is not None:
        args.extend(["--source-root", str(source_root)])
        return CliRunner().invoke(
            pystart_report_main, args, env={"GIT_COMMIT": None, "gitlabCommit": None}
        )
    return CliRunner().invoke(
        pystart_report_main,
        args,
        env={"GIT_COMMIT": os.environ.get("GIT_COMMIT") or ("4" * 40), "gitlabCommit": None},
    )


@contextlib.contextmanager
def _mock_channel_listener(
    tag: str, on_accept: Callable[[socket.socket], None], backlog: int = 2
) -> Iterator[str]:
    from cbts.coverage.collection.channel import _unix_sock_op

    addr = _short_sock_addr(tag)
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    _unix_sock_op(listener.bind, addr)
    listener.listen(backlog)

    def _serve() -> None:
        conn, _ = listener.accept()
        try:
            on_accept(conn)
        finally:
            conn.close()

    thr = threading.Thread(target=_serve, daemon=True)
    thr.start()
    try:
        yield addr
    finally:
        listener.close()
        thr.join(timeout=3.0)
        with contextlib.suppress(OSError):
            os.unlink(addr)


def _short_sock_addr(tag: str = "rt") -> str:
    raw_tmp = tempfile.gettempdir()
    root_d = Path("/dev/shm") if len(raw_tmp) > 50 and Path("/dev/shm").is_dir() else Path(raw_tmp)
    base = root_d / f"cbts-{os.getuid()}"
    base.mkdir(mode=0o700, parents=True, exist_ok=True)
    return str(base / f"{tag}-{os.getpid()}-{next(_SOCK_SEQ)}.sock")


def test_four_way_runtime_probes_cuda_graph_replay_and_file_v1_merge(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "tensorrt_llm").mkdir(parents=True)
    (repo / "tensorrt_llm" / "py_mod.py").write_text("def host_entry():\n    return 1\n", "utf-8")
    _find_c_compiler()
    hook_so = build_cuda_preload_hook(tmp_path / "libcbts_cuda_hook.so")
    dispatch_so_str = ""
    from cbts.coverage.collection.native_runtime import build_torch_dispatch_hook

    if os.environ.get("CBTS_REQUIRE_NATIVE_PROBES") == "1":
        dispatch_so_str = str(build_torch_dispatch_hook(tmp_path / "_cbts_torch_dispatch.so"))
    else:
        with contextlib.suppress(Exception):
            dispatch_so_str = str(build_torch_dispatch_hook(tmp_path / "_cbts_torch_dispatch.so"))
    repo_so = _compile_c(
        repo / "tensorrt_llm" / "libcustom_c.so", "int c_api_compute(int x) { return x + 9; }\n"
    )
    data_dir = tmp_path / "cov_data"
    child_res = _run_isolated_python(
        """
        import ctypes, operator, sqlite3
        from pathlib import Path
        from types import ModuleType
        from cbts.coverage.collection.native_runtime import (
            install_native_runtime_probes, instrument_binding_module,
            patch_torch_classes_module, patch_torch_ops_module, portal_tracker,
        )
        from cbts.coverage.collection.pystart import PyStartTracker

        repo = Path(PAYLOAD["repo"])
        hook_lib = ctypes.CDLL(PAYLOAD["hook_so"])
        portal_tracker.bind_cuda_hook_lib(hook_lib)
        portal_tracker.drain()
        if PAYLOAD.get("dispatch_so"):
            _cbts_os.environ["CBTS_TORCH_DISPATCH_SO"] = PAYLOAD["dispatch_so"]
            import torch  # noqa: F401
        install_native_runtime_probes([str(repo)])

        fake_torch_ops = ModuleType("torch._ops")
        class OpOverload:
            def __init__(self, qname: str) -> None: self._qualified_op_name = qname
            def __call__(self, x: int) -> int: return x + 1
        class OpOverloadPacket(OpOverload): pass
        fake_torch_ops.OpOverload, fake_torch_ops.OpOverloadPacket = OpOverload, OpOverloadPacket
        patch_torch_ops_module(fake_torch_ops)
        op_a, op_b = OpOverloadPacket("trtllm::op_a"), OpOverload("trtllm::op_b")
        aten_add = OpOverload("aten::add")

        fake_torch_classes = ModuleType("torch._classes")
        class EngineBind:
            def step(self) -> int: return 5
        class _Classes:
            name = "trtllm"
            def __getattr__(self, attr: str):
                if attr == "EngineBind": return EngineBind
                raise AttributeError(attr)
        fake_torch_classes._Classes = _Classes
        patch_torch_classes_module(fake_torch_classes)
        classes_ns = _Classes()

        nb_mod = ModuleType("tensorrt_llm.bindings.executor")
        nb_mod.__file__ = str(repo / "tensorrt_llm" / "bindings.cpython-312-x86_64-linux-gnu.so")
        class ExecutorConfig:
            def __init__(self, max_bs: int) -> None: self._max_bs = max_bs
            @property
            def max_batch_size(self) -> int: return self._max_bs
        nb_mod.ExecutorConfig = ExecutorConfig
        instrument_binding_module(nb_mod)

        tracker = PyStartTracker(
            [str(repo)], PAYLOAD["data_dir"], stage="A10-PyTorch-1", repository_root=str(repo)
        )
        assert tracker.start()
        try:
            tracker.switch_test_context("unittest/test_ops.py::test_capture_and_op_a")
            _unused_registry = {op_b: True}
            assert _unused_registry[op_b] is True
            aten_add(1)
            op_a(10)
            stream_ptr = ctypes.c_void_p(0x1001)
            graph_ptr, graph_exec_ptr = ctypes.c_void_p(0x2002), ctypes.c_void_p(0x3003)
            hook_lib.cbts_cuda_simulate_stream_begin_capture(stream_ptr)
            hook_lib.cbts_cuda_simulate_launch(b"moe_gemm_kernel", stream_ptr)
            hook_lib.cbts_cuda_simulate_stream_end_capture(stream_ptr, graph_ptr)
            hook_lib.cbts_cuda_simulate_graph_instantiate(graph_exec_ptr, graph_ptr)
            tracker.record_outcome("unittest/test_ops.py::test_capture_and_op_a", "passed")

            tracker.switch_test_context("unittest/test_ops.py::test_replay_and_portals")
            operator.attrgetter("fn")(type("Holder", (), {"fn": op_b})())(20)
            assert classes_ns.EngineBind().step() == 5
            assert nb_mod.ExecutorConfig(8).max_batch_size == 8
            assert getattr(ctypes.CDLL(PAYLOAD["repo_so"]), "c_" + "api_compute")(3) == 12
            hook_lib.cbts_cuda_simulate_graph_launch(graph_exec_ptr)
            tracker.record_outcome("unittest/test_ops.py::test_replay_and_portals", "passed")

            py_mod = repo / "tensorrt_llm" / "sparse29.py"
            py_mod.write_text(
                "\\n".join(f"def fn_{i}():\\n    return {i}\\n" for i in range(29)), "utf-8"
            )
            ns29 = {"__file__": str(py_mod)}
            exec(compile(py_mod.read_text(encoding="utf-8"), str(py_mod), "exec"), ns29)
            tracker.switch_test_context("unittest/test_ops.py::test_sparse_29_plus_native")
            for i in range(29): ns29[f"fn_{i}"]()
            op_a(1)
            tracker.record_outcome("unittest/test_ops.py::test_sparse_29_plus_native", "passed")

            tracker.switch_test_context("")
            periodic_path = tracker.save(final=False)
            assert periodic_path is not None
            with sqlite3.connect(periodic_path) as pcon:
                p_diag = dict(pcon.execute("SELECT key, value FROM process_diagnostic_rows"))
            assert "cbts_native_final" not in p_diag
            leaf_path = tracker.save(final=True)
        finally:
            tracker.stop()

        with sqlite3.connect(leaf_path) as fcon:
            f_diag = dict(fcon.execute("SELECT key, value FROM process_diagnostic_rows"))
        emit({"leaf_path": leaf_path, "diag": f_diag})
        """,
        payload={
            "repo": str(repo),
            "hook_so": str(hook_so),
            "dispatch_so": dispatch_so_str,
            "repo_so": str(repo_so),
            "data_dir": str(data_dir),
        },
        preload_libs=[hook_so],
    )

    assert Path(child_res["leaf_path"]).is_file()
    assert child_res["diag"]["cbts_native_final"] == "1"
    assert child_res["diag"]["cbts_cuda_probe"] == "1"
    assert child_res["diag"]["cbts_torch_probe"] == ("1" if dispatch_so_str else "0")

    obj_files = {
        "op_a.o": {"cpp/tensorrt_llm/thop/op_a.cpp"},
        "op_b.o": {"cpp/tensorrt_llm/thop/op_b.cpp"},
        "moe.o": {"cpp/tensorrt_llm/kernels/moe_gemm.cu"},
        "eng.o": {"cpp/tensorrt_llm/runtime/engine_bind.cpp"},
        "nb_exec.o": {"cpp/tensorrt_llm/nanobind/executor_bindings.cpp"},
        "custom_c.o": {"cpp/tensorrt_llm/common/custom_c.c"},
    }
    graph = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={f for fs in obj_files.values() for f in fs},
        object_files=obj_files,
        portal_to_objects={
            "op_name:trtllm::op_a": {"op_a.o"},
            "op_name:trtllm::op_b": {"op_b.o"},
            "cuda_kernel:moe_gemm_kernel": {"moe.o"},
            "op_name:EngineBind.step": {"eng.o"},
            "so_sym:bindings.cpython-312-x86_64-linux-gnu.so:ExecutorConfig.max_batch_size": {
                "nb_exec.o"
            },
            "so_sym:libcustom_c.so:c_api_compute": {"custom_c.o"},
        },
        dlopen_initializer_files={"cpp/tensorrt_llm/common/custom_c.c"},
    )
    out_sqlite = tmp_path / "cbts_touchmap.sqlite"
    res = _invoke_report(data_dir / ".cbtscov.*.sqlite", out_sqlite, graphs=[graph])
    assert res.exit_code == 0, res.output

    t1 = "A10-PyTorch-1/unittest/test_ops.py::test_capture_and_op_a"
    t2 = "A10-PyTorch-1/unittest/test_ops.py::test_replay_and_portals"
    t_sparse = "A10-PyTorch-1/unittest/test_ops.py::test_sparse_29_plus_native"
    with TouchDB.open(out_sqlite) as db:
        assert db.has_native_file_v1()
        assert db.known_native_files() == frozenset(graph.known_files)
        assert db.native_dlopen_initializer_files() == frozenset(
            {"cpp/tensorrt_llm/common/custom_c.c"}
        )
        assert db.tests_touching_file("cpp/tensorrt_llm/thop/op_a.cpp") == {t1, t_sparse}
        assert db.tests_touching_file("cpp/tensorrt_llm/thop/op_b.cpp") == {t2}
        assert db.tests_touching_file("cpp/tensorrt_llm/kernels/moe_gemm.cu") == {t1, t2}
        assert db.tests_touching_file("cpp/tensorrt_llm/runtime/engine_bind.cpp") == {t2}
        assert db.tests_touching_file("cpp/tensorrt_llm/nanobind/executor_bindings.cpp") == {t2}
        assert db.tests_touching_file("cpp/tensorrt_llm/common/custom_c.c") == {t2}
        assert db.native_covered_stage_families() == frozenset({"A10-PyTorch"})
        assert {t1, t2, t_sparse} <= db.untrusted_tests(
            "tensorrt_llm/nonexistent_worker.py", (), min_funcs=30
        )


def test_instrumented_host_pytest_isolation_preserves_parent_and_unrelated_preload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Running under an instrumented parent interpreter (ID 4 taken) succeeds cleanly."""
    unrelated_so = _compile_c(
        tmp_path / "libunrelated_keep.so", "int unrelated_probe_marker(void) { return 77; }\n"
    )
    hook_so = build_cuda_preload_hook(tmp_path / "libcbts_cuda_hook.so")
    parent_src, parent_cov = tmp_path / "parent_src", tmp_path / "parent_cov"
    parent_src.mkdir()
    parent_cov.mkdir()
    (parent_src / "host_mod.py").write_text("def parent_fn():\n    return 42\n", encoding="utf-8")
    decoy_pkg = tmp_path / "decoy_site" / "tests"
    decoy_pkg.mkdir(parents=True)
    (decoy_pkg / "__init__.py").write_text("SHADOWED = True\n", encoding="utf-8")

    outer = _run_isolated_python(
        """
        import importlib.util, os, sys
        from pathlib import Path
        from cbts.coverage.collection.native_runtime import portal_tracker
        from cbts.coverage.collection.pystart import PyStartTracker

        parent_src = Path(PAYLOAD["parent_src"])
        sys.path.insert(0, str(parent_src))
        import host_mod

        os.environ.pop("CBTS_NATIVE_SPOOL_DIR", None)
        outer_tracker = PyStartTracker(
            [str(parent_src)], PAYLOAD["parent_cov"], stage="OUTER", tool_id=4
        )
        assert outer_tracker.start()
        try:
            outer_tracker.switch_test_context("outer::test_host")
            portal_tracker.record("portal:outer_only.so:keep_me")
            assert host_mod.parent_fn() == 42
            os.environ["CBTS_COVERAGE_CONFIG"] = "/nonexistent/.coveragerc"
            os.environ["CBTS_TEST_ID"] = "outer::test_host"
            os.environ["LD_PRELOAD"] = f"{PAYLOAD['hook_so']}:{PAYLOAD['unrelated_so']}"

            import tests as _decoy_tests
            assert getattr(_decoy_tests, "SHADOWED", False) is True
            _spec = importlib.util.spec_from_file_location("_cbts_tmod", PAYLOAD["self_file"])
            assert _spec is not None and _spec.loader is not None
            tmod = importlib.util.module_from_spec(_spec)
            sys.modules["_cbts_tmod"] = tmod
            _spec.loader.exec_module(tmod)
            inner_res = tmod._run_isolated_python(
                '''
                import ctypes, os
                from cbts.coverage.collection.pystart import PyStartTracker
                src = PAYLOAD["inner_src"]
                os.makedirs(src, exist_ok=True)
                tr = PyStartTracker([src], PAYLOAD["inner_cov"], stage="INNER", tool_id=4)
                started, spool_while_active = tr.start(), os.environ.get("CBTS_NATIVE_SPOOL_DIR")
                tr.stop()
                emit({
                    "started_id4": started,
                    "spool_while_active": spool_while_active,
                    "ld_preload": os.environ.get("LD_PRELOAD", ""),
                    "cbts_keys": [k for k in os.environ if k.startswith("CBTS_")],
                    "unrel_sym": ctypes.CDLL(None).unrelated_probe_marker(),
                })
                ''',
                payload={
                    "inner_src": str(Path(PAYLOAD["parent_cov"]) / "inner_s"),
                    "inner_cov": str(Path(PAYLOAD["parent_cov"]) / "inner_c"),
                },
            )
            outer_tracker.switch_test_context("")
        finally:
            outer_tracker.stop()

        outer_hits = sorted(outer_tracker._data.get("outer::test_host", set()))
        emit({"inner": inner_res, "outer_hits": [list(x) for x in outer_hits]})
        """,
        payload={
            "parent_src": str(parent_src),
            "parent_cov": str(parent_cov),
            "hook_so": str(hook_so),
            "unrelated_so": str(unrelated_so),
            "self_file": str(Path(__file__).resolve()),
        },
        extra_env={
            "PYTHONPATH": os.pathsep.join(
                [str(_CBTS_OUTER_DIR), str(_REPO_ROOT), str(decoy_pkg.parent)]
            )
        },
    )
    assert outer["inner"]["started_id4"] is True
    assert outer["inner"]["spool_while_active"] is not None
    assert outer["inner"]["cbts_keys"] == []
    assert outer["inner"]["unrel_sym"] == 77
    assert "libcbts_cuda_hook" not in outer["inner"]["ld_preload"]
    assert str(unrelated_so) in outer["inner"]["ld_preload"]
    assert [NATIVE_PORTAL_SENTINEL, "portal:outer_only.so:keep_me"] in outer["outer_hits"]


def test_pystart_report_fuses_x86_and_sbsa_graphs_with_stage_arch_expansion(tmp_path: Path) -> None:
    cov_dir = tmp_path / "cov"
    cov_dir.mkdir()
    for fname, stg, puid, tmap in (
        (
            "h100",
            "DGX_H100-PyTorch-1",
            "h100/p1",
            {"t.py::test_simd": {(NATIVE_PORTAL_SENTINEL, "torch_op:trtllm::simd_op")}},
        ),
        (
            "gh200",
            "GH200-PyTorch-1",
            "gh200/p1",
            {"t.py::test_simd": {(NATIVE_PORTAL_SENTINEL, "torch_op:trtllm::simd_op")}},
        ),
        (
            "b200_py_only",
            "DGX_B200-PyTorch-1",
            "b200/p1",
            {"t.py::test_py": {("tensorrt_llm/mod.py", "fn")}},
        ),
    ):
        write_leaf_database(
            str(cov_dir / f".cbtscov.{fname}.sqlite"),
            stage=stg,
            process_uid=puid,
            touches=tmap,
            outcomes=dict.fromkeys(tmap, "passed"),
            diagnostics={
                puid: {
                    "cbts_native_final": "1",
                    "cbts_cuda_probe": "1",
                    "cbts_torch_probe": "1",
                    "cbts_cuda_dlsym": "1",
                }
            },
        )

    graphs = [
        NativeBuildGraph(
            host_archs={arch},
            known_files={"cpp/tensorrt_llm/thop/simd.cpp", hdr},
            object_files={"simd.o": {"cpp/tensorrt_llm/thop/simd.cpp", hdr}},
            portal_to_objects={"op_name:trtllm::simd_op": {"simd.o"}},
        )
        for arch, hdr in (
            ("x86_64", "cpp/include/x86_avx.h"),
            ("aarch64", "cpp/include/arm_neon.h"),
        )
    ]
    out_db = tmp_path / "fused_touchmap.sqlite"
    res = _invoke_report(cov_dir / ".cbtscov.*.sqlite", out_db, graphs=graphs)
    assert res.exit_code == 0, res.output

    with TouchDB.open(out_db) as db:
        assert db.native_host_archs() == frozenset({"x86_64", "aarch64"})
        assert db.tests_touching_file("cpp/tensorrt_llm/thop/simd.cpp") == {
            "DGX_H100-PyTorch-1/t.py::test_simd",
            "GH200-PyTorch-1/t.py::test_simd",
        }
        assert db.tests_touching_file("cpp/include/x86_avx.h") == {
            "DGX_H100-PyTorch-1/t.py::test_simd"
        }
        assert db.tests_touching_file("cpp/include/arm_neon.h") == {
            "GH200-PyTorch-1/t.py::test_simd"
        }
        assert db.native_covered_stage_families() == frozenset(
            {"DGX_H100-PyTorch", "GH200-PyTorch"}
        )


def test_cu_get_proc_address_interposition_and_pure_cpp_child_spool(tmp_path: Path) -> None:
    """Verify `cuGetProcAddress_v2` interception (`cudart_static`) and pure-C++ child spooling."""
    _find_c_compiler()
    hook_so = build_cuda_preload_hook(tmp_path / "libcbts_cuda_hook.so")
    mock_cuda_so = _compile_c(
        tmp_path / "libcuda_mock.so",
        """
        #include <stdint.h>
        #include <string.h>
        static int internal_cuFuncGetName(const char** out, void* f) {
            *out = (const char*)f; return 0;
        }
        static int internal_cuLaunchKernel(void* f, unsigned gx, unsigned gy, unsigned gz,
            unsigned bx, unsigned by, unsigned bz, unsigned sm, void* s, void** p, void** ex) {
            (void)f; (void)gx; (void)gy; (void)gz; (void)bx; (void)by; (void)bz;
            (void)sm; (void)s; (void)p; (void)ex;
            return 0;
        }
        __attribute__((visibility("default")))
        int cuGetProcAddress_v2(const char* sym, void** pfn, int ver, uint64_t flags, void* st) {
            (void)ver; (void)flags; (void)st;
            if (!strcmp(sym, "cuFuncGetName")) { *pfn = (void*)&internal_cuFuncGetName; return 0; }
            if (!strcmp(sym, "cuLaunchKernel")) { *pfn = (void*)&internal_cuLaunchKernel; return 0; }
            return 1;
        }
        """,
        std_c11=True,
    )
    child_bin = _compile_c(
        tmp_path / "pure_cpp_gtest_child",
        """
        #include <stdint.h>
        extern int cuGetProcAddress_v2(const char*, void**, int, uint64_t, void*);
        typedef int (*launch_fn)(void*, unsigned, unsigned, unsigned,
            unsigned, unsigned, unsigned, unsigned, void*, void**, void**);
        int main(void) {
            void *p_name = 0, *p_launch = 0;
            cuGetProcAddress_v2("cuFuncGetName", &p_name, 13000, 0, 0);
            if (cuGetProcAddress_v2("cuLaunchKernel", &p_launch, 13000, 0, 0) != 0 || !p_launch)
                return 2;
            void* k = (void*)"_Z21cudart_static_cubin_kPf";
            return ((launch_fn)p_launch)(k, 1, 1, 1, 32, 1, 1, 0, 0, 0, 0);
        }
        """,
        shared=False,
        std_c11=True,
        extra=[mock_cuda_so, "-Wl,-rpath,$ORIGIN"],
    )

    cov_dir = tmp_path / "cov"
    cov_dir.mkdir()
    write_leaf_database(
        str(cov_dir / ".cbtscov.h100.sqlite"),
        stage="DGX_H100-PyTorch-1",
        process_uid="h100/outer",
        touches={"cpp/test_unit_tests.py::test_cubin": {("tensorrt_llm/wrapper.py", "run_bin")}},
        outcomes={"cpp/test_unit_tests.py::test_cubin": "passed"},
        diagnostics={
            "h100/outer": {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_torch_probe": "1",
                "cbts_cuda_dlsym": "1",
            }
        },
    )
    env = _sanitized_child_env(
        preload_libs=[hook_so, mock_cuda_so],
        extra_env={
            "CBTS_NATIVE_SPOOL_DIR": str(cov_dir),
            "CBTS_STAGE": "DGX_H100-PyTorch-1",
            "CBTS_TEST_ID": "DGX_H100-PyTorch-1/cpp/test_unit_tests.py::test_cubin",
        },
    )
    subprocess.run([str(child_bin)], check=True, env=env)
    assert len(list(cov_dir.glob(".cbtsnative.*.spool"))) == 1

    graph = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={"cpp/tensorrt_llm/kernels/fmha_cubin.cubin.tar.zst"},
        object_files={"cubin:fmha": {"cpp/tensorrt_llm/kernels/fmha_cubin.cubin.tar.zst"}},
        portal_to_objects={"cuda_kernel:_Z21cudart_static_cubin_kPf": {"cubin:fmha"}},
    )
    out_db = tmp_path / "merged.sqlite"
    res = _invoke_report(cov_dir / ".cbtscov.*.sqlite", out_db, graphs=[graph])
    assert res.exit_code == 0, res.output
    with TouchDB.open(out_db) as db:
        assert db.tests_touching_file("cpp/tensorrt_llm/kernels/fmha_cubin.cubin.tar.zst") == set()
        assert db.native_collection_time_stages(
            ["cpp/tensorrt_llm/kernels/fmha_cubin.cubin.tar.zst"]
        ) == frozenset({"DGX_H100-PyTorch-1"})


@pytest.mark.skipif(not hasattr(sys, "monitoring"), reason="requires Python 3.12+ sys.monitoring")
def test_immutable_c_extension_type_and_callable_instance_across_contexts(tmp_path: Path) -> None:
    """Verify immutable C-extension `__init__`, retained `__call__`, and override guard."""
    res = _run_isolated_python(
        """
        import sqlite3
        from pathlib import Path
        from types import ModuleType
        from cbts.coverage.collection.native_runtime import instrument_binding_module
        from cbts.coverage.collection.pystart import PyStartTracker

        orig_conn_call = vars(sqlite3.Connection)["__call__"]
        fake_bindings = ModuleType("tensorrt_llm.bindings")
        fake_bindings.__file__ = "/opt/tensorrt_llm/bindings.cpython-312-x86_64-linux-gnu.so"
        sub_mod = ModuleType("tensorrt_llm.bindings.executor")
        sub_mod.__file__ = fake_bindings.__file__
        sub_mod.sub_op = lambda x: x + 1

        class OuterBind:
            class NestedConfig:
                @staticmethod
                def make_default() -> int: return 7

        fake_bindings.executor, fake_bindings.OuterBind = sub_mod, OuterBind
        fake_bindings.ImmutableConn = sqlite3.Connection
        instrument_binding_module(fake_bindings)
        assert vars(sqlite3.Connection)["__call__"] is orig_conn_call

        class PyOverrideCallable(sqlite3.Connection):
            def __call__(self, other_conn): return 99

        root = Path(PAYLOAD["tmp"])
        src_dir, cov_dir = root / "src" / "tensorrt_llm", root / "cov"
        src_dir.mkdir(parents=True)
        cov_dir.mkdir()

        tracker = PyStartTracker([str(src_dir)], str(cov_dir), stage="S1")
        assert tracker.start()
        try:
            tracker.switch_test_context("t_construct")
            assert fake_bindings.executor.sub_op(4) == 5
            assert fake_bindings.OuterBind.NestedConfig.make_default() == 7
            conn = fake_bindings.ImmutableConn(":memory:")
            py_over = PyOverrideCallable(":memory:")

            tracker.switch_test_context("t_call_retained")
            assert conn("SELECT 1") is not None

            tracker.switch_test_context("t_py_override_with_conn_arg")
            assert py_over(conn) == 99

            tracker.switch_test_context("t_imm_prop_only")
            _ = conn.in_transaction
            conn.close()
            py_over.close()
            tracker.switch_test_context(None)
        finally:
            tracker.stop()

        emit({
            "construct": portals_of(tracker, "t_construct"),
            "call_retained": portals_of(tracker, "t_call_retained"),
            "py_override": portals_of(tracker, "t_py_override_with_conn_arg"),
            "prop_only": portals_of(tracker, "t_imm_prop_only"),
        })
        """,
        payload={"tmp": str(tmp_path)},
    )
    so_base = "bindings.cpython-312-x86_64-linux-gnu.so"
    assert f"portal:{so_base}:sub_op" in res["construct"]
    assert f"portal:{so_base}:OuterBind.NestedConfig.make_default" in res["construct"]
    assert f"portal:{so_base}:ImmutableConn.__init__" in res["construct"]
    assert f"portal:{so_base}:ImmutableConn.__call__" not in res["construct"]
    assert f"portal:{so_base}:ImmutableConn.__call__" in res["call_retained"]
    assert f"portal:{so_base}:ImmutableConn.__init__" not in res["call_retained"]
    assert res["py_override"] == []
    assert f"portal:{so_base}:ImmutableConn.in_transaction" in res["prop_only"]


def test_ctypes_non_mutating_abi_and_cuda_graph_update_and_overflow_taint(tmp_path: Path) -> None:
    """Preload fixture hook before `cudaGraphExecUpdate` mock, assert mock call & ABI."""
    c_so = _compile_c(
        tmp_path / "repo_root" / "tensorrt_llm" / "libptr64.so",
        "#include <stdint.h>\nuint64_t get_high_ptr(void) { return 0x7FFFDEADBEEF1234ULL; }\n",
        std_c11=True,
    )
    hook_so = build_cuda_preload_hook(tmp_path / "libcbts_cuda_hook.so")
    mock_cudart_so = _compile_c(
        tmp_path / "libmock_cudart.so",
        """
        #include <stddef.h>
        #include <stdint.h>
        #include <string.h>
        typedef struct { unsigned int x, y, z; } dim3_t;
        typedef struct {
            void* func; dim3_t gridDim, blockDim; unsigned int sharedMemBytes; void **kernelParams, **extra;
        } cudaKernelNodeParams_t;
        static int g_graph_update_calls = 0, g_upd_mode = 0;
        __attribute__((visibility("default"))) void mock_set_upd_mode(int m) { g_upd_mode = m; }
        __attribute__((visibility("default"))) int cudaRuntimeGetVersion(int* v) { if (v) *v = 11080; return 0; }
        __attribute__((visibility("default"))) int cuFuncGetName(const char** out, void* f) {
            *out = (const char*)f; return 0;
        }
        __attribute__((visibility("default"))) int cuKernelGetName(const char** out, void* k) {
            *out = (const char*)k; return 0;
        }
        __attribute__((visibility("default")))
        int cudaGraphGetNodes(void* g, void** nodes, size_t* num) {
            if (g == (void*)0xA002) { if (nodes) nodes[0] = (void*)0xB002; *num = 1; return 0; }
            if (g == (void*)0xA004) { *num = 0; return 0; }
            return 1;
        }
        __attribute__((visibility("default"))) int cudaGraphNodeGetType(void* n, int* t) { (void)n; *t = 0; return 0; }
        __attribute__((visibility("default"))) void kern_updated(void) {}
        __attribute__((visibility("default")))
        int cudaGraphKernelNodeGetParams(void* n, cudaKernelNodeParams_t* p) {
            memset(p, 0, sizeof(*p));
            if (n == (void*)0xB002) { p->func = (void*)&kern_updated; return 0; }
            return 1;
        }
        __attribute__((visibility("default")))
        int cudaGraphExecUpdate(void* ge, void* g, void* err_node, int* upd_res) {
            (void)ge; (void)g; (void)err_node;
            ++g_graph_update_calls;
            if (g_upd_mode == 1) return 702;
            if (upd_res) *upd_res = (g_upd_mode == 2) ? 3 : 0;
            return 0;
        }
        __attribute__((visibility("default")))
        int mock_get_graph_update_calls(void) { return g_graph_update_calls; }
        """,
        std_c11=True,
    )

    res = _run_isolated_python(
        """
        import ctypes
        from cbts.coverage.collection.native_runtime import portal_tracker
        from cbts.coverage.collection.pystart import PyStartTracker

        tracker = PyStartTracker([PAYLOAD["repo_root"]], PAYLOAD["cov_dir"], stage="DGX_H100-PyTorch-1")
        assert tracker.start()
        errcheck_calls = []
        def my_errcheck(result, func, arguments):
            errcheck_calls.append(result)
            return result

        try:
            tracker.switch_test_context("t_ptr64")
            fn = ctypes.CDLL(PAYLOAD["c_so"])["get_high_ptr"]
            fn.restype, fn.errcheck = ctypes.c_uint64, my_errcheck
            assert fn.errcheck is my_errcheck
            assert fn() == 0x7FFFDEADBEEF1234
            assert errcheck_calls == [0x7FFFDEADBEEF1234]
            assert ctypes.cast(fn, ctypes.c_void_p).value is not None
            tracker.record_outcome("t_ptr64", "passed")

            tracker.switch_test_context("t_graph_upd")
            proc = ctypes.CDLL(None)
            g_a, g_b, g_empty, g_unrd, ge = (
                ctypes.c_void_p(0xA001), ctypes.c_void_p(0xA002),
                ctypes.c_void_p(0xA004), ctypes.c_void_p(0xA099), ctypes.c_void_p(0xA003),
            )
            ur = ctypes.c_int(0)
            proc.cbts_cuda_simulate_graph_add_kernel_node(g_a, b"kern_old")
            proc.cbts_cuda_simulate_graph_instantiate(ge, g_a)
            proc.cbts_cuda_simulate_graph_add_kernel_node(g_unrd, b"kern_stale_destroyed")
            assert proc.cudaGraphExecUpdate(ge, g_b, ctypes.c_void_p(0), ctypes.byref(ur)) == 0 and ur.value == 0
            assert proc.mock_get_graph_update_calls() == 1
            proc.cbts_cuda_simulate_graph_launch(ge)
            tracker.record_outcome("t_graph_upd", "passed")

            tracker.switch_test_context("t_graph_rej")
            proc.mock_set_upd_mode(2)
            assert proc.cudaGraphExecUpdate(ge, g_unrd, ctypes.c_void_p(0), ctypes.byref(ur)) == 0 and ur.value == 3
            proc.cbts_cuda_simulate_graph_launch(ge)
            tracker.record_outcome("t_graph_rej", "passed")

            tracker.switch_test_context("t_graph_empty")
            proc.mock_set_upd_mode(0)
            assert proc.cudaGraphExecUpdate(ge, g_empty, ctypes.c_void_p(0), ctypes.byref(ur)) == 0 and ur.value == 0
            proc.cbts_cuda_simulate_graph_launch(ge)
            tracker.record_outcome("t_graph_empty", "passed")

            tracker.switch_test_context("t_graph_unrd")
            assert proc.cudaGraphExecUpdate(ge, g_unrd, ctypes.c_void_p(0), ctypes.byref(ur)) == 0 and ur.value == 0
            proc.cbts_cuda_simulate_graph_launch(ge)
            tracker.record_outcome("t_graph_unrd", "passed")

            proc.cbts_cuda_simulate_graph_exec_destroy(ge)
            proc.cbts_cuda_simulate_graph_destroy(g_a)
            proc.cbts_cuda_simulate_graph_destroy(g_b)
            proc.cbts_cuda_simulate_graph_destroy(g_unrd)

            tracker.switch_test_context("")
            leaf_path = tracker.save(final=True)
            for idx in range(1400):
                proc.cbts_cuda_simulate_launch(
                    f"big_{idx:04d}_{'x' * 200}".encode(), ctypes.c_void_p(0)
                )
            big_hits, big_ov = portal_tracker.drain_with_status()
            assert not big_ov
            big_count = sum(1 for h in big_hits if h.startswith("cuda_kernel:big_"))

            proc.cbts_cuda_simulate_launch(("z" * 1200).encode(), ctypes.c_void_p(0))
            _ov_hits, had_ov = portal_tracker.drain_with_status()
        finally:
            tracker.stop()

        emit({
            "leaf_path": leaf_path,
            "ptr64": portals_of(tracker, "t_ptr64"),
            "graph_upd": portals_of(tracker, "t_graph_upd"),
            "graph_rej": portals_of(tracker, "t_graph_rej"),
            "graph_empty": portals_of(tracker, "t_graph_empty"),
            "graph_unrd": portals_of(tracker, "t_graph_unrd"),
            "taints": sorted([list(t[1:]) for t in tracker._taints]),
            "big_count": big_count,
            "had_ov": had_ov,
        })
        """,
        payload={
            "repo_root": str(tmp_path / "repo_root"),
            "cov_dir": str(tmp_path / "cov"),
            "c_so": str(c_so),
        },
        preload_libs=[hook_so, mock_cudart_so],
    )
    assert "portal:libptr64.so:<dlopen>" in res["ptr64"]
    assert "portal:libptr64.so:get_high_ptr" in res["ptr64"]
    assert res["graph_upd"] == ["cuda_kernel:kern_updated"]
    assert res["graph_rej"] == ["cuda_kernel:kern_updated"]
    assert res["graph_empty"] == []
    assert res["graph_unrd"] == []
    assert ["t_graph_unrd", "incomplete", "native_cuda_graph_loss"] in res["taints"]
    assert res["big_count"] == 1400
    assert res["had_ov"] is True

    g_upd = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={"cpp/k_old.cu", "cpp/k_upd.cu", "cpp/k_stale.cu"},
        object_files={
            "ko.o": {"cpp/k_old.cu"},
            "ku.o": {"cpp/k_upd.cu"},
            "ks.o": {"cpp/k_stale.cu"},
        },
        portal_to_objects={
            "cuda_kernel:kern_old": {"ko.o"},
            "cuda_kernel:kern_updated": {"ku.o"},
            "cuda_kernel:kern_stale_destroyed": {"ks.o"},
        },
    )
    upd_db = tmp_path / "upd_touchmap.sqlite"
    assert (
        _invoke_report(
            Path(res["leaf_path"]).parent / ".cbtscov.*.sqlite", upd_db, graphs=[g_upd]
        ).exit_code
        == 0
    )
    with TouchDB.open(upd_db) as tdb:
        assert tdb.tests_touching_file("cpp/k_upd.cu") == {
            "DGX_H100-PyTorch-1/t_graph_upd",
            "DGX_H100-PyTorch-1/t_graph_rej",
        }
        assert tdb.tests_touching_file("cpp/k_old.cu") == set()
        assert tdb.tests_touching_file("cpp/k_stale.cu") == set()
        assert "DGX_H100-PyTorch-1/t_graph_unrd" in tdb.native_unresolved_portal_cases()[0]


def test_real_cpython_non_basetype_heap_class_and_subclass_zero_mutation(tmp_path: Path) -> None:
    """Heap types (`Py_tp_call` + non-`BASETYPE`), Mock & bound-enum safety."""
    ext_dir = tmp_path / "tensorrt_llm"
    so_path = _compile_py_ext(
        ext_dir,
        "_cbts_fake_pybind",
        """
        #define PY_SSIZE_T_CLEAN
        #include <Python.h>
        typedef struct { PyObject_HEAD long val; } HeapReqObject;
        static unsigned long long g_init_tp_call_id = 0;

        static int HeapReq_init(HeapReqObject* self, PyObject* args, PyObject* kwds) {
            (void)kwds; long v = 7;
            if (!PyArg_ParseTuple(args, "|l", &v)) return -1;
            self->val = v; return 0;
        }
        static PyObject* HeapReq_add(HeapReqObject* self, PyObject* args) {
            long x = 0;
            return PyArg_ParseTuple(args, "l", &x) ? PyLong_FromLong(self->val + x) : NULL;
        }
        static PyObject* HeapReq_call(HeapReqObject* self, PyObject* args, PyObject* kwds) {
            (void)kwds; return HeapReq_add(self, args);
        }
        static PyObject* HeapReq_static_ping(PyObject* Py_UNUSED(s), PyObject* args) {
            long x = 0; return PyArg_ParseTuple(args, "l", &x) ? PyLong_FromLong(x * 10) : NULL;
        }
        static PyObject* HeapReq_get_val(HeapReqObject* self, void* Py_UNUSED(c)) {
            return PyLong_FromLong(self->val);
        }
        static PyMethodDef HeapReq_methods[] = {
            {"compute", (PyCFunction)HeapReq_add, METH_VARARGS, NULL},
            {"static_ping", (PyCFunction)HeapReq_static_ping, METH_STATIC | METH_VARARGS, NULL},
            {NULL, NULL, 0, NULL}
        };
        static PyGetSetDef HeapReq_getset[] = {
            {"val", (getter)HeapReq_get_val, NULL, NULL, NULL}, {NULL, NULL, NULL, NULL, NULL}
        };
        static PyType_Slot HeapReq_slots[] = {
            {Py_tp_new, (void*)PyType_GenericNew}, {Py_tp_init, (void*)HeapReq_init},
            {Py_tp_call, (void*)HeapReq_call}, {Py_tp_methods, HeapReq_methods},
            {Py_tp_getset, HeapReq_getset}, {0, NULL}
        };
        static PyType_Spec HeapReq_spec = {
            "tensorrt_llm._cbts_fake_pybind.LlmRequestLike", sizeof(HeapReqObject), 0,
            Py_TPFLAGS_DEFAULT, HeapReq_slots
        };

        static PyObject* BaseAgent_transfer(PyObject* Py_UNUSED(s), PyObject* Py_UNUSED(a)) {
            return PyLong_FromLong(99);
        }
        static PyMethodDef BaseAgent_methods[] = {
            {"transfer", BaseAgent_transfer, METH_NOARGS, NULL}, {NULL, NULL, 0, NULL}
        };
        static PyType_Slot BaseAgent_slots[] = {
            {Py_tp_new, (void*)PyType_GenericNew}, {Py_tp_methods, BaseAgent_methods}, {0, NULL}
        };
        static PyType_Spec BaseAgent_spec = {
            "tensorrt_llm._cbts_fake_pybind.BaseAgentLike", sizeof(PyObject), 0,
            Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE, BaseAgent_slots
        };

        static PyObject* mod_free_op(PyObject* Py_UNUSED(s), PyObject* args) {
            long v = 0; return PyArg_ParseTuple(args, "l", &v) ? PyLong_FromLong(v + 100) : NULL;
        }
        static PyObject* mod_init_tp_call_id(PyObject* Py_UNUSED(s), PyObject* Py_UNUSED(a)) {
            return PyLong_FromUnsignedLongLong(g_init_tp_call_id);
        }
        static PyObject* Sched_call_method(PyObject* Py_UNUSED(s), PyObject* args) {
            long n = 0; return PyArg_ParseTuple(args, "l", &n) ? PyLong_FromLong(n + 10) : NULL;
        }
        static PyMethodDef Sched_call_def = {"__call__", Sched_call_method, METH_VARARGS, NULL};
        static PyObject* Sched_tp_call(PyObject* self, PyObject* args, PyObject* kwds) {
            (void)kwds; return Sched_call_method(self, args);
        }
        static PyType_Slot Sched_slots[] = {
            {Py_tp_new, (void*)PyType_GenericNew}, {Py_tp_call, (void*)Sched_tp_call}, {0, NULL}
        };
        static PyType_Spec Sched_spec = {
            "tensorrt_llm._cbts_fake_pybind.CapacitySchedulerLike", sizeof(PyObject), 0,
            Py_TPFLAGS_DEFAULT, Sched_slots
        };

        static PyMethodDef Mod_methods[] = {
            {"free_op", mod_free_op, METH_VARARGS, NULL},
            {"init_tp_call_id", mod_init_tp_call_id, METH_NOARGS, NULL},
            {NULL, NULL, 0, NULL}
        };
        static struct PyModuleDef mod_def = {
            PyModuleDef_HEAD_INIT, "_cbts_fake_pybind", NULL, -1, Mod_methods
        };

        PyMODINIT_FUNC PyInit__cbts_fake_pybind(void) {
            PyObject* m = PyModule_Create(&mod_def);
            PyObject* req_t = PyType_FromSpec(&HeapReq_spec);
            PyObject* raw_c = PyDict_GetItemString(((PyTypeObject*)req_t)->tp_dict, "__call__");
            g_init_tp_call_id = (unsigned long long)(uintptr_t)raw_c;
            PyModule_AddObject(m, "LlmRequestLike", req_t);
            PyModule_AddObject(m, "BaseAgentLike", PyType_FromSpec(&BaseAgent_spec));
            PyObject* sched_t = PyType_FromSpec(&Sched_spec);
            PyObject* m_call = PyCFunction_New(&Sched_call_def, NULL);
            PyObject* im_call = PyInstanceMethod_New(m_call);
            Py_DECREF(m_call);
            PyDict_SetItemString(((PyTypeObject*)sched_t)->tp_dict, "__call__", im_call);
            Py_DECREF(im_call);
            PyType_Modified((PyTypeObject*)sched_t);
            PyModule_AddObject(m, "CapacitySchedulerLike", sched_t);
            PyObject* enum_mod = PyImport_ImportModule("enum");
            if (enum_mod) {
                PyObject* int_enum = PyObject_GetAttrString(enum_mod, "IntEnum");
                PyObject* kv = PyDict_New();
                PyObject* v5 = PyLong_FromLong(5);
                PyDict_SetItemString(kv, "FAST", v5);
                Py_DECREF(v5);
                PyObject* be = PyObject_CallFunction(int_enum, "sO", "BoundIntEnum", kv);
                Py_DECREF(kv);
                Py_DECREF(int_enum);
                Py_DECREF(enum_mod);
                if (be) PyModule_AddObject(m, "BoundIntEnum", be);
            }
            return m;
        }
        """,
    )

    res = _run_isolated_python(
        """
        import enum, importlib.util, sys
        from unittest.mock import Mock
        from cbts.coverage.collection import native_runtime as nr_mod
        from cbts.coverage.collection.native_runtime import (
            install_native_runtime_probes, scan_loaded_native_modules,
        )
        from cbts.coverage.collection.pystart import PyStartTracker

        spec = importlib.util.spec_from_file_location(
            "tensorrt_llm._cbts_fake_pybind", PAYLOAD["so_path"]
        )
        ext_mod = importlib.util.module_from_spec(spec)
        sys.modules["tensorrt_llm._cbts_fake_pybind"] = ext_mod
        spec.loader.exec_module(ext_mod)
        assert id(ext_mod.LlmRequestLike.__dict__["__call__"]) == ext_mod.init_tp_call_id()

        class _StaticEnumDescr:
            def __init__(self, value: int) -> None: self._value = value
            def __get__(self, inst: object, owner: object = None) -> int: return self._value
        class EnumLike:
            __module__ = "tensorrt_llm._cbts_fake_pybind"
            HALF = _StaticEnumDescr(2)
        ext_mod.EnumLike = EnumLike
        BoundIntEnum = ext_mod.BoundIntEnum

        orig_free_op = ext_mod.free_op
        orig_new = ext_mod.LlmRequestLike.__dict__["__new__"]
        orig_tp_call = ext_mod.LlmRequestLike.__dict__["__call__"]
        orig_sched_call = ext_mod.CapacitySchedulerLike.__dict__["__call__"]

        install_native_runtime_probes([PAYLOAD["ext_dir"]])
        scan_loaded_native_modules()
        assert BoundIntEnum in nr_mod._REGISTERED_PORTAL_TYPES
        assert object not in nr_mod._REGISTERED_PORTAL_TYPES
        assert int not in nr_mod._REGISTERED_PORTAL_TYPES
        assert ext_mod.free_op is orig_free_op
        assert ext_mod.LlmRequestLike.__dict__["__new__"] is orig_new
        assert ext_mod.LlmRequestLike.__dict__["__call__"] is orig_tp_call
        assert ext_mod.CapacitySchedulerLike.__dict__["__call__"] is orig_sched_call
        assert ext_mod.EnumLike.HALF == 2

        class PySubAgent(ext_mod.BaseAgentLike): pass
        tracker = PyStartTracker([PAYLOAD["ext_dir"]], PAYLOAD["cov_dir"], stage="S_HEAP")
        assert tracker.start()
        try:
            tracker.switch_test_context("t_heap")
            req, sched = ext_mod.LlmRequestLike(12), ext_mod.CapacitySchedulerLike()
            assert req.compute(8) == 20
            assert ext_mod.LlmRequestLike.static_ping(3) == 30
            assert req.static_ping(4) == 40
            assert PySubAgent().transfer() == 99
            assert ext_mod.free_op(5) == 105

            tracker.switch_test_context("t_retained_tp_call")
            assert req(5) == 17
            assert sched(2) == 12

            tracker.switch_test_context("t_mock_and_enum_bitlen")
            Mock()(req)
            class CustomSubMock(Mock): pass
            sub_mock = CustomSubMock()
            sub_mock(req)
            assert "raw_owner" not in sub_mock.__dict__
            enum_val = ext_mod.BoundIntEnum.FAST
            assert int.bit_length(enum_val) == 3
            assert enum_val.bit_length() == 3
            saved_bl = enum_val.bit_length
            assert saved_bl() == 3
            assert tracker.save(final=False) is not None

            tracker.switch_test_context("t_getset_only")
            assert ext_mod.LlmRequestLike.val is not None
            tracker.switch_test_context("t_getset_read")
            assert req.val == 12
            tracker.switch_test_context("")
            final_db = tracker.save(final=True)
        finally:
            tracker.stop()

        emit({"by_test": portal_rows_by_test(final_db)})
        """,
        payload={
            "so_path": str(so_path),
            "ext_dir": str(ext_dir),
            "cov_dir": str(tmp_path / "cov"),
        },
    )
    so_name, by_test = so_path.name, res["by_test"]
    assert f"portal:{so_name}:LlmRequestLike.__init__" in by_test["S_HEAP/t_heap"]
    assert f"portal:{so_name}:LlmRequestLike.compute" in by_test["S_HEAP/t_heap"]
    assert f"portal:{so_name}:LlmRequestLike.static_ping" in by_test["S_HEAP/t_heap"]
    assert f"portal:{so_name}:BaseAgentLike.__init__" in by_test["S_HEAP/t_heap"]
    assert f"portal:{so_name}:BaseAgentLike.transfer" in by_test["S_HEAP/t_heap"]
    assert f"portal:{so_name}:free_op" in by_test["S_HEAP/t_heap"]
    assert by_test["S_HEAP/t_retained_tp_call"] == [
        f"portal:{so_name}:CapacitySchedulerLike.__call__",
        f"portal:{so_name}:LlmRequestLike.__call__",
    ]
    assert by_test.get("S_HEAP/t_mock_and_enum_bitlen", []) == []
    assert by_test.get("S_HEAP/t_getset_only", []) == []
    assert by_test["S_HEAP/t_getset_read"] == [f"portal:{so_name}:LlmRequestLike.val"]


def _make_bootstrap_rc_env(tmp_path: Path, sock_addr: str) -> dict[str, str]:
    src = tmp_path / "prod_src"
    src.mkdir(exist_ok=True)
    cov = tmp_path / "prod_cov"
    cov.mkdir(exist_ok=True)
    rc = tmp_path / ".coveragerc"
    rc.write_text(
        f"[run]\nsource =\n    {src}/\ndata_file = {cov}/.coverage.unit\n",
        encoding="utf-8",
    )
    return {
        "CBTS_COVERAGE_CONFIG": str(rc),
        "CBTS_STAGE": "S_FORK",
        "CBTS_CONTEXT_SOCKET": sock_addr,
    }


def test_concurrent_record_save_context_switch_and_fork_safety(tmp_path: Path) -> None:
    """Serialize drain/switch/save, reject non-str hits, preserve parent channel on fork."""
    sock_addr = _short_sock_addr("fork")
    server = ContextServer.start(sock_addr)
    fork_done_flag = tmp_path / "fork_done"

    def _announce_b_once_fork_exits() -> None:
        deadline = time.monotonic() + 15.0
        while not fork_done_flag.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        if fork_done_flag.exists():
            assert server.announce("suite.py::test_B_after_fork", ack_timeout=5.0) is True

    announcer = threading.Thread(target=_announce_b_once_fork_exits, daemon=True)
    try:
        server.announce("suite.py::test_A", ack_timeout=0)
        announcer.start()
        res = _run_isolated_python(
            """
            import os, threading, time
            from pathlib import Path
            from cbts.coverage.collection.native_runtime import portal_tracker
            import sitecustomize

            portal_tracker.drain()
            for bad in ("", None, 12345):
                portal_tracker.record(bad)
            assert portal_tracker.drain() == set()

            tracker = sitecustomize._tracker
            for round_idx in range(30):
                ctx_a, ctx_b = f"race.py::test_A_{round_idx}", f"race.py::test_B_{round_idx}"
                tracker.switch_test_context(ctx_a)
                done_a = threading.Event()
                def writer_a():
                    for k in range(25):
                        portal_tracker.record(f"portal:race.so:a_{round_idx}_{k}")
                    done_a.set()
                tw = threading.Thread(target=writer_a)
                ts = threading.Thread(target=lambda: tracker.save(final=False))
                tw.start(); ts.start(); tw.join(); done_a.wait()
                tracker.switch_test_context(ctx_b)
                ts.join()
                b_hits = {q for (_, q) in tracker._data.get(ctx_b, set())}
                assert not any(f"a_{round_idx}_" in h for h in b_hits), b_hits

            drain_entered, allow_drain_finish = threading.Event(), threading.Event()
            switched_to_b = threading.Event()
            orig_drain_fn = portal_tracker._cuda_drain_fn
            orig_resolved = portal_tracker._cuda_resolved
            portal_tracker._cuda_resolved = True

            def _reentrant_py_helper(): return len((1, 2))
            paused_calls = [0]
            def _paused_cuda_drain(buf, cap):
                paused_calls[0] += 1
                if paused_calls[0] == 1:
                    _reentrant_py_helper()
                    payload = b"cuda_kernel:paused_under_A\\n"
                    buf[: len(payload)] = payload
                    drain_entered.set()
                    allow_drain_finish.wait(timeout=5.0)
                    return len(payload)
                return 0

            tracker.switch_test_context("paused.py::test_A")
            portal_tracker._cuda_drain_fn = _paused_cuda_drain
            t_save = threading.Thread(target=lambda: tracker.save(final=False))
            t_switch = threading.Thread(
                target=lambda: (
                    drain_entered.wait(5.0),
                    tracker.switch_test_context("paused.py::test_B"),
                    switched_to_b.set(),
                )
            )
            t_save.start(); t_switch.start()
            assert drain_entered.wait(timeout=5.0)
            time.sleep(0.03)
            assert not switched_to_b.is_set()
            allow_drain_finish.set()
            t_save.join(timeout=5.0); t_switch.join(timeout=5.0)
            assert switched_to_b.is_set()

            fail_calls = [0]
            def _failing_partial_drain(buf, cap):
                fail_calls[0] += 1
                if fail_calls[0] == 1:
                    payload = b"cuda_kernel:partial_before_fail\\n"
                    buf[: len(payload)] = payload
                    return len(payload)
                raise RuntimeError("simulated mid-drain error")

            tracker.switch_test_context("paused.py::test_fail_drain")
            portal_tracker._cuda_drain_fn = _failing_partial_drain
            tracker.switch_test_context("paused.py::test_after_fail")
            portal_tracker._cuda_drain_fn = orig_drain_fn
            portal_tracker._cuda_resolved = orig_resolved

            stop_first_tr = sitecustomize.PyStartTracker(
                sitecustomize._src, str(Path(PAYLOAD["fork_done_flag"]).parent / "stop_cov"),
                stage="S_STOP_FIRST", tool_id=3,
            )
            assert stop_first_tr.start()
            assert stop_first_tr._owns_native is False
            stop_first_tr.switch_test_context("stop_first::test_last")
            portal_tracker.record("portal:stop_first.so:before_stop")
            stop_first_tr.stop()
            assert stop_first_tr.save(final=False) is None
            stop_first_tr.record_outcome("stop_first::test_last", "passed")
            assert stop_first_tr.save(final=True) is not None
            tracker.switch_test_context("paused.py::test_after_fail")

            tracker._save_lock.acquire()
            try:
                pid = os.fork()
                if pid == 0:
                    sitecustomize._final_save()
                    os._exit(0)
                _, status = os.waitpid(pid, 0)
                assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0
            finally:
                tracker._save_lock.release()

            Path(PAYLOAD["fork_done_flag"]).write_text("1", encoding="utf-8")
            deadline = time.monotonic() + 5.0
            while tracker._ctx != "suite.py::test_B_after_fork" and time.monotonic() < deadline:
                time.sleep(0.01)
            portal_tracker.record("portal:after_fork.so:fn_b")
            sitecustomize._final_save()

            emit({
                "final_ctx": tracker._ctx,
                "paused_a": portals_of(tracker, "paused.py::test_A"),
                "paused_b": portals_of(tracker, "paused.py::test_B"),
                "fail_drain_hits": portals_of(tracker, "paused.py::test_fail_drain"),
                "after_fail_hits": portals_of(tracker, "paused.py::test_after_fail"),
                "has_drain_taint": any(
                    r == "native_cuda_drain_failed" and k == "incomplete"
                    for (_u, _c, k, r) in tracker._taints
                ),
                "stop_first_hits": portals_of(stop_first_tr, "stop_first::test_last"),
                "b_portals": portals_of(tracker, "suite.py::test_B_after_fork"),
            })
            """,
            payload={"fork_done_flag": str(fork_done_flag)},
            include_injector=True,
            extra_env=_make_bootstrap_rc_env(tmp_path, sock_addr),
        )
        announcer.join(timeout=5.0)
        assert res["final_ctx"] == "suite.py::test_B_after_fork"
        assert res["paused_a"] == ["cuda_kernel:paused_under_A"]
        assert res["paused_b"] == []
        assert res["fail_drain_hits"] == ["cuda_kernel:partial_before_fail"]
        assert res["after_fail_hits"] == ["portal:stop_first.so:before_stop"]
        assert res["has_drain_taint"] is True
        assert res["stop_first_hits"] == []
        assert res["b_portals"] == ["portal:after_fork.so:fn_b"]
        assert server.taints == []
    finally:
        server.close(drain_timeout=1.0)


def test_switch_context_scan_fault_isolation_and_weak_module_rescan(tmp_path: Path) -> None:
    """Guard scan vs restart_events; weakref module cache handles GC and Path."""
    res = _run_isolated_python(
        """
        import builtins, gc, sys, weakref, _json
        from pathlib import Path
        from types import ModuleType
        from cbts.coverage.collection import native_runtime as nr_mod
        from cbts.coverage.collection.native_runtime import (
            instrument_binding_module, scan_loaded_native_modules,
        )
        from cbts.coverage.collection.pystart import PyStartTracker

        root = Path(PAYLOAD["tmp"])
        src_root = root / "tensorrt_llm"
        src_root.mkdir(parents=True)
        (src_root / "__init__.py").write_text("", encoding="utf-8")
        (src_root / "tracked_mod.py").write_text("def same_py_fn():\\n    return 11\\n", "utf-8")
        sys.path.insert(0, str(root))
        from tensorrt_llm import tracked_mod

        class BrokenLazyModule(ModuleType):
            def __getattr__(self, attr):
                if attr == "__file__": raise RuntimeError("lazy import exploded")
                raise AttributeError(attr)
        class PathNonModule: __file__ = Path("/tmp/non_module_with_path.so")
        class NamelessNonModule: pass

        instrument_binding_module(NamelessNonModule())  # type: ignore[arg-type]
        visit_counter = [0]
        class _CountingExportCallable:
            @property
            def __func__(self):
                visit_counter[0] += 1
                return None
            def __call__(self): return 1

        FORCED_MOD_ID, orig_id = 0x7BEEF001, builtins.id
        rep_key = "tensorrt_llm.bindings.replaceable"
        nr_mod.id = lambda obj: (
            FORCED_MOD_ID
            if isinstance(obj, ModuleType) and getattr(obj, "__name__", "") == rep_key
            else orig_id(obj)
        )

        mod1 = ModuleType(rep_key)
        mod1.__file__ = str(src_root / "rep.so")
        mod1.export_fn, mod1.c_fn = _CountingExportCallable(), _json.encode_basestring
        w_mod1 = weakref.ref(mod1)
        sys.modules[rep_key] = mod1

        scan_loaded_native_modules(); scan_loaded_native_modules()
        assert visit_counter[0] == 1
        assert nr_mod._INSTRUMENTED_MODULES.get(FORCED_MOD_ID) is mod1

        sys.modules.pop(rep_key, None)
        del mod1; gc.collect()
        assert w_mod1() is None
        assert nr_mod._INSTRUMENTED_MODULES.get(FORCED_MOD_ID) is None

        path_mod = ModuleType("000_real_mod_with_path")
        path_mod.__file__ = Path("/tmp/real_mod_with_path.so")  # type: ignore[assignment]
        sys.modules["000_real_mod_with_path"] = path_mod
        sys.modules["000_path_non_mod"] = PathNonModule()  # type: ignore[assignment]
        sys.modules["tensorrt_llm.bindings.000_nameless"] = NamelessNonModule()  # type: ignore
        sys.modules["001_broken_lazy"] = BrokenLazyModule("001_broken_lazy")

        mod2 = ModuleType(rep_key)
        mod2.__file__, mod2.export_fn = str(src_root / "rep.so"), _CountingExportCallable()
        sys.modules[rep_key] = mod2
        assert nr_mod.id(mod2) == FORCED_MOD_ID

        tracker = PyStartTracker(
            [str(root)], str(root / "cov"), stage="S_SCAN", repository_root=str(root)
        )
        assert tracker.start()
        try:
            tracker.switch_test_context("t_side_1")
            assert tracked_mod.same_py_fn() == 11

            ps_mod = sys.modules["cbts.coverage.collection.pystart"]
            orig_scan = ps_mod.scan_loaded_native_modules
            def raising_scan():
                orig_scan()
                raise RuntimeError("simulated scan crash")
            ps_mod.scan_loaded_native_modules = raising_scan
            try:
                tracker.switch_test_context("t_side_2")
            finally:
                ps_mod.scan_loaded_native_modules = orig_scan

            assert tracked_mod.same_py_fn() == 11
            assert mod2.export_fn() == 1
            tracker.switch_test_context("")
        finally:
            tracker.stop()

        emit({
            "s1": sorted(q for (_f, q) in tracker._data.get("t_side_1", set())),
            "s2": sorted(q for (_f, q) in tracker._data.get("t_side_2", set())),
            "visits": visit_counter[0],
        })
        """,
        payload={"tmp": str(tmp_path)},
    )
    assert "same_py_fn" in res["s1"]
    assert "same_py_fn" in res["s2"]
    assert "portal:rep.so:export_fn" in res["s2"]
    assert res["visits"] == 2


def test_torchbind_script_class_namespace_weak_ctor_and_script_method_owner(tmp_path: Path) -> None:
    """`_ClassNamespace` unchanged, weak `ScriptClass` ctor, `ScriptMethod` owner."""
    res = _run_isolated_python(
        """
        import gc, weakref
        from pathlib import Path
        from types import ModuleType
        from cbts.coverage.collection.native_runtime import patch_torch_classes_module
        from cbts.coverage.collection.pystart import PyStartTracker

        class _FakeJitType:
            def __init__(self, qname: str, short: str) -> None: self._q, self._s = qname, short
            def qualified_name(self) -> str: return self._q
            def name(self) -> str: return self._s

        class ScriptMethod:
            def __init__(self, owner: "ScriptObject", mname: str, fn) -> None:
                self.raw_owner, self.name, self._fn = owner, mname, fn
            def __call__(self, *args, **kwargs): return self._fn(*args, **kwargs)

        class ScriptObject:
            def __init__(self, qname: str, short: str) -> None:
                self._jit_t, self._items = _FakeJitType(qname, short), []
            def _type(self) -> _FakeJitType: return self._jit_t
            def __getattr__(self, mname: str):
                ops = {
                    "push": lambda x: self._items.append(x),
                    "pop": lambda: self._items.pop(),
                    "send": lambda v: v + 1,
                }
                if mname in ops: return ScriptMethod(self, mname, ops[mname])
                raise AttributeError(mname)

        class ScriptClass:
            def __init__(self, ns: str, cname: str) -> None: self._ns, self._cname = ns, cname
            def __call__(self, *args, **kwargs) -> ScriptObject:
                qn = f"__torch__.torch.classes.{self._ns}.{self._cname}"
                return ScriptObject(qn, self._cname)

        class _ClassNamespace(ModuleType):
            def __init__(self, name: str) -> None:
                super().__init__("torch.classes." + name)
                self.name = name
            def __getattr__(self, attr: str): return ScriptClass(self.name, attr)

        class _Classes(ModuleType):
            def __init__(self) -> None: super().__init__("torch.classes")
            def __getattr__(self, name: str) -> _ClassNamespace:
                ns = _ClassNamespace(name)
                setattr(self, name, ns)
                return ns

        tc_mod = ModuleType("torch._classes")
        tc_mod._ClassNamespace, tc_mod._Classes = _ClassNamespace, _Classes
        classes = _Classes()
        patch_torch_classes_module(tc_mod)

        ns_obj = classes.aten
        assert type(ns_obj) is _ClassNamespace
        tmp_proxy = ns_obj._TensorQueue
        assert type(tmp_proxy) is ScriptClass
        w_tmp = weakref.ref(tmp_proxy)
        del tmp_proxy; gc.collect()
        assert w_tmp() is None

        root = Path(PAYLOAD["tmp"])
        (root / "src").mkdir()
        tracker = PyStartTracker([str(root / "src")], str(root / "cov"), stage="S_TB")
        assert tracker.start()
        try:
            tracker.switch_test_context("t_lookup_only")
            tq_ctor = classes.aten._TensorQueue

            tracker.switch_test_context("t_ctor_and_ops")
            q = tq_ctor()
            q.push(10)
            assert q.pop() == 10

            tracker.switch_test_context("t_cpp_returned_mv2")
            cpp_obj = ScriptObject("__torch__.torch.classes.mv2_deepseek.CommPipe", "CommPipe")
            assert cpp_obj.send(4) == 5

            tracker.switch_test_context("")
        finally:
            tracker.stop()

        emit({
            "lookup": portals_of(tracker, "t_lookup_only"),
            "ctor_ops": portals_of(tracker, "t_ctor_and_ops"),
            "mv2_cpp": portals_of(tracker, "t_cpp_returned_mv2"),
        })
        """,
        payload={"tmp": str(tmp_path)},
    )
    assert res["lookup"] == []
    assert res["ctor_ops"] == [
        "portal:torch_classes:aten._TensorQueue.__init__",
        "portal:torch_classes:aten._TensorQueue.pop",
        "portal:torch_classes:aten._TensorQueue.push",
    ]
    assert res["mv2_cpp"] == ["portal:torch_classes:mv2_deepseek.CommPipe.send"]

    tb_cov = tmp_path / "tb_cov"
    tb_cov.mkdir()
    write_leaf_database(
        str(tb_cov / ".cbtscov.tb.sqlite"),
        stage="A100X-PyTorch-1",
        process_uid="A100X-PyTorch-1/p1",
        touches={
            "t_comm": {(NATIVE_PORTAL_SENTINEL, "portal:torch_classes:mv2_deepseek.CommPipe.send")},
            "t_prop_only": {("tensorrt_llm/tb_user.py", "read_prop")},
        },
        outcomes={"t_comm": "passed", "t_prop_only": "passed"},
        diagnostics={
            "A100X-PyTorch-1/p1": {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_torch_probe": "1",
                "cbts_cuda_dlsym": "1",
            }
        },
    )
    tb_graph = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={"cpp/tensorrt_llm/thop/comm_pipe.cpp", "cpp/tensorrt_llm/thop/other_pipe.cpp"},
        object_files={
            "comm.o": {"cpp/tensorrt_llm/thop/comm_pipe.cpp"},
            "other.o": {"cpp/tensorrt_llm/thop/other_pipe.cpp"},
        },
        portal_to_objects={
            "op_name:mv2_deepseek.CommPipe.send": {"comm.o"},
            "op_name:other_ns.OtherPipe.send": {"other.o"},
        },
    )
    tb_db_path = tmp_path / "tb_merged.sqlite"
    tb_run = _invoke_report(tb_cov / ".cbtscov.*.sqlite", tb_db_path, graphs=[tb_graph])
    assert tb_run.exit_code == 0, tb_run.output
    with TouchDB.open(tb_db_path) as tb_db:
        assert tb_db.tests_touching_file("cpp/tensorrt_llm/thop/comm_pipe.cpp") == {
            "A100X-PyTorch-1/t_comm"
        }
        assert tb_db.tests_touching_file("cpp/tensorrt_llm/thop/other_pipe.cpp") == set()
        assert "A100X-PyTorch-1/t_prop_only" in tb_db.tests_touching_file("tensorrt_llm/tb_user.py")

    import importlib.util as _ilu_tb

    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
    if (
        _ilu_tb.find_spec("torch") is not None
        and cxx
        and subprocess.run(
            [cxx, "-std=c++20", "-x", "c++", "-", "-fsyntax-only"],
            input="#include <compare>\n",
            text=True,
            capture_output=True,
        ).returncode
        == 0
    ):
        import torch
        from cbts.coverage.collection.native_build_graph import build_native_graph
        from torch.utils import cpp_extension

        rt_tb = tmp_path / "real_tb20"
        (rt_tb / "cpp/src").mkdir(parents=True)
        (rt_tb / "cpp/build").mkdir(parents=True)
        inc_tb = [f"-I{p}" for p in cpp_extension.include_paths()]
        lib_tb = [f"-L{p}" for p in cpp_extension.library_paths()] + [
            f"-Wl,-rpath,{p}" for p in cpp_extension.library_paths()
        ]
        abi_tb = f"-D_GLIBCXX_USE_CXX11_ABI={int(getattr(torch._C, '_GLIBCXX_USE_CXX11_ABI', 1))}"
        (rt_tb / "cpp/src/box.h").write_text(
            (
                "#pragma once\n#include <torch/custom_class.h>\nnamespace trt { "
                "struct CppBox : torch::CustomClassHolder { int64_t step(int64_t "
                "x); int64_t get_p() const; }; }\n"
            )
        )
        (rt_tb / "cpp/src/step_impl.cpp").write_text(
            '#include "box.h"\nint64_t trt::CppBox::step(int64_t x) { return x + 9; }\n'
        )
        (rt_tb / "cpp/src/prop_impl.cpp").write_text(
            '#include "box.h"\nint64_t trt::CppBox::get_p() const { return 3; }\n'
        )
        (rt_tb / "cpp/src/reg_tb.cpp").write_text(
            (
                '#include "box.h"\nTORCH_LIBRARY(cbts_rt20, m) { '
                'm.class_<trt::CppBox>("PyBox").def(torch::init<>()).def("step", '
                '&trt::CppBox::step).def_property("p", &trt::CppBox::get_p); }\n'
                "trt::CppBox* raw_box() { return nullptr; }\n"
                'TORCH_LIBRARY_FRAGMENT(cbts_rt20, m) { m.def("make_box() -> '
                '__torch__.torch.classes.cbts_rt20.PyBox", []() { return '
                "c10::make_intrusive<trt::CppBox>(); }); }\n"
            )
        )
        tb_objs = []
        for sn in ("step_impl", "prop_impl", "reg_tb"):
            oo = rt_tb / f"cpp/build/{sn}.o"
            subprocess.run(
                [
                    cxx,
                    "-std=c++20",
                    "-O2",
                    "-fPIC",
                    abi_tb,
                    f"-I{rt_tb / 'cpp/src'}",
                    *inc_tb,
                    "-c",
                    str(rt_tb / f"cpp/src/{sn}.cpp"),
                    "-o",
                    str(oo),
                ],
                check=True,
            )
            tb_objs.append(str(oo))
        tb_so = rt_tb / "cpp/build/libcbts_rt20.so"
        subprocess.run(
            [cxx, "-shared", "-o", str(tb_so), *tb_objs, *lib_tb, "-ltorch", "-lc10"], check=True
        )
        nd_tb = "".join(
            (
                f"{sn}.o: #deps 2, deps mtime 1 (VALID)\n    {rt_tb / 'cpp/src' / f'{sn}.cpp'}\n "
                f"   {rt_tb / 'cpp/src/box.h'}\n"
            )
            for sn in ("step_impl", "prop_impl", "reg_tb")
        )
        g_rt20 = build_native_graph(rt_tb / "cpp/build", rt_tb, ninja_deps_text=nd_tb)
        from cbts.coverage.collection.native_runtime import (
            build_cuda_preload_hook,
            build_torch_dispatch_hook,
        )

        pdir_20 = tmp_path / "probes_tb20"
        pdir_20.mkdir()
        cuda_so_20 = build_cuda_preload_hook(pdir_20 / "libcbts_cuda_hook.so")
        torch_so_20 = build_torch_dispatch_hook(pdir_20 / "_cbts_torch_dispatch.so")
        leaf_dir20 = rt_tb / "leaf_cov"
        leaf_dir20.mkdir()
        r20_out = _run_isolated_python(
            """
            import torch
            from cbts.coverage.collection.native_runtime import install_native_runtime_probes
            from cbts.coverage.collection.pystart import PyStartTracker
            install_native_runtime_probes([PAYLOAD["repo"]])
            torch.ops.load_library(PAYLOAD["so"])
            tr = PyStartTracker([PAYLOAD["repo"]], PAYLOAD["leaf"], stage="A100X-PyTorch-1")
            assert tr.start()
            try:
                inst = torch.ops.cbts_rt20.make_box()
                tr.switch_test_context("t_lookup_real")
                cls = torch.classes.cbts_rt20.PyBox
                mref = inst.step
                assert cls is not None and mref is not None
                tr.switch_test_context("t_call_real")
                assert mref(4) == 13
                tr._data.setdefault("t_call_real", set()).update((f"tensorrt_llm/f{i}.py", f"fn{i}") for i in range(35))
                tr.record_outcome("t_call_real", "passed")
                tr.switch_test_context("")
                db_f = tr.save(final=True)
            finally:
                tr.stop()
            emit({"lookup": portals_of(tr, "t_lookup_real"), "call": portals_of(tr, "t_call_real"), "db": str(db_f)})
            """,
            payload={"repo": str(rt_tb), "so": str(tb_so), "leaf": str(leaf_dir20)},
            preload_libs=[cuda_so_20],
            extra_env={"CBTS_TORCH_DISPATCH_SO": str(torch_so_20)},
        )
        assert r20_out["lookup"] == []
        assert "portal:torch_classes:cbts_rt20.PyBox.step" in r20_out["call"]
        m20_db = rt_tb / "merged_rt20.sqlite"
        assert (
            _invoke_report(leaf_dir20 / ".cbtscov.*.sqlite", m20_db, graphs=[g_rt20]).exit_code == 0
        )
        with TouchDB.open(m20_db) as db20:
            assert db20.tests_touching_file("cpp/src/step_impl.cpp") == {
                "A100X-PyTorch-1/t_call_real"
            }
            assert "cpp/src/prop_impl.cpp" in db20.native_dlopen_initializer_files()
            assert "cpp/src/step_impl.cpp" not in db20.native_dlopen_initializer_files()


def test_channel_fragmented_join_and_subscriber_env_test_id_sync(tmp_path: Path) -> None:
    """Fragmented join, env ID sync before ACK, STOP clears env, local close != STOP."""
    ticket_file = tmp_path / "ticket.1"

    def _fragmented_producer(conn: socket.socket) -> None:
        conn.sendall(f"T {ticket_file}\nC 1 suite.py::".encode("utf-8"))
        time.sleep(0.08)
        conn.sendall(b"test_fragmented\n")
        conn.settimeout(2.0)
        _ = conn.recv(1024)
        time.sleep(0.2)

    seen_ctxs: list[str] = []
    stop_calls = [0]
    with _mock_channel_listener("frag", _fragmented_producer, backlog=4) as frag_sock:
        sub = ContextSubscriber.subscribe(
            frag_sock,
            on_context=seen_ctxs.append,
            on_stop=lambda: stop_calls.__setitem__(0, stop_calls[0] + 1),
            timeout=3.0,
        )
        assert sub is not None
        assert seen_ctxs == ["suite.py::test_fragmented"]
        sub.close()
        assert stop_calls[0] == 0

    def _stalled_producer(conn: socket.socket) -> None:
        conn.sendall(f"T {ticket_file}\nC 1 incomplete_without_newline".encode("utf-8"))
        time.sleep(0.4)

    with _mock_channel_listener("tmo", _stalled_producer) as timeout_sock:
        with pytest.raises(ChannelError):
            ContextSubscriber.subscribe(
                timeout_sock, on_context=lambda _c: None, on_stop=lambda: None, timeout=0.15
            )

    def _stalled_boot_producer(conn: socket.socket) -> None:
        conn.sendall(f"T {ticket_file}\nC 1 partial_no_nl".encode("utf-8"))
        time.sleep(2.3)

    (tmp_path / "boot_tmo").mkdir(exist_ok=True)
    with _mock_channel_listener("tmb", _stalled_boot_producer) as stall_boot_sock:
        boot_tmo_res = _run_isolated_python(
            """
            import os, sitecustomize
            emit({
                "env_id": os.environ.get("CBTS_TEST_ID"),
                "taints": sorted(list(t) for t in sitecustomize._tracker._taints),
            })
            """,
            include_injector=True,
            extra_env={
                **_make_bootstrap_rc_env(tmp_path / "boot_tmo", stall_boot_sock),
                "CBTS_TEST_ID": "stale_parent_test",
            },
        )
        assert boot_tmo_res["env_id"] is None
        assert any(t[3] == "context_channel_unreachable" for t in boot_tmo_res["taints"])

    prev_id = os.environ.get("CBTS_TEST_ID")
    os.environ["CBTS_TEST_ID"] = "outer_keep_id"
    try:
        standalone = PyStartTracker([], str(tmp_path / "standalone_cov"), stage="S")
        standalone.switch_test_context("other_ctx")
        standalone.switch_test_context("")
        standalone.stop()
        assert os.environ.get("CBTS_TEST_ID") == "outer_keep_id"
    finally:
        if prev_id is None:
            os.environ.pop("CBTS_TEST_ID", None)
        else:
            os.environ["CBTS_TEST_ID"] = prev_id

    live_sock = _short_sock_addr("sync")
    server = ContextServer.start(live_sock)
    joined_flag = tmp_path / "sub_joined"
    try:
        server.announce("suite.py::test_init", ack_timeout=0)

        def _drive_announcements() -> None:
            deadline = time.monotonic() + 10.0

            def _sync_flag(ack_f: str, chk_f: str) -> None:
                (tmp_path / ack_f).write_text("1", encoding="utf-8")
                while not (tmp_path / chk_f).exists() and time.monotonic() < deadline:
                    time.sleep(0.01)

            while not joined_flag.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert server.announce("suite.py::test_B", ack_timeout=5.0) is True
            _sync_flag("b_acked", "b_checked")
            assert server.announce("", ack_timeout=5.0) is True
            _sync_flag("empty_acked", "empty_checked")
            assert server.announce("suite.py::test_final", ack_timeout=5.0) is True
            _sync_flag("final_acked", "step_done")
            server.close(drain_timeout=5.0)

        drv = threading.Thread(target=_drive_announcements, daemon=True)
        drv.start()
        sub_res = _run_isolated_python(
            """
            import os, subprocess, sys, time
            from pathlib import Path
            from cbts.coverage.collection.native_runtime import portal_tracker
            import sitecustomize

            root = Path(PAYLOAD["tmp"])
            init_env_id = os.environ.get("CBTS_TEST_ID")
            (root / "sub_joined").write_text("1", encoding="utf-8")
            deadline = time.monotonic() + 8.0

            def _wait_and_probe(ack_name, chk_name=None):
                while not (root / ack_name).exists() and time.monotonic() < deadline:
                    time.sleep(0.01)
                if chk_name is None:
                    return None
                cmd = "import os; print(os.environ.get('CBTS_TEST_ID', '<none>'))"
                val = subprocess.check_output([sys.executable, "-S", "-c", cmd], text=True).strip()
                (root / chk_name).write_text("1", encoding="utf-8")
                return val

            b_helper = _wait_and_probe("b_acked", "b_checked")
            empty_helper = _wait_and_probe("empty_acked", "empty_checked")
            _wait_and_probe("final_acked")
            portal_tracker.record("portal:last.so:before_stop")
            (root / "step_done").write_text("1", encoding="utf-8")

            while not sitecustomize._stop_event.is_set() and time.monotonic() < deadline:
                time.sleep(0.01)
            emit({
                "init_env_id": init_env_id,
                "b_helper": b_helper,
                "empty_helper": empty_helper,
                "env_after_stop": os.environ.get("CBTS_TEST_ID", "<cleared>"),
                "ctx_after_stop": sitecustomize._tracker._ctx,
                "final_hits": portals_of(sitecustomize._tracker, "suite.py::test_final"),
            })
            """,
            payload={"tmp": str(tmp_path)},
            include_injector=True,
            extra_env={
                **_make_bootstrap_rc_env(tmp_path, live_sock),
                "CBTS_TEST_ID": "stale_inherited_id",
            },
        )
        drv.join(timeout=5.0)
        assert sub_res["init_env_id"] == "suite.py::test_init"
        assert sub_res["b_helper"] == "suite.py::test_B"
        assert sub_res["empty_helper"] == "<none>"
        assert sub_res["env_after_stop"] == "<cleared>"
        assert sub_res["ctx_after_stop"] == "suite.py::test_final"
        assert sub_res["final_hits"] == ["portal:last.so:before_stop"]
    finally:
        server.close(drain_timeout=1.0)


def test_drain_failure_latch_and_lone_taint_publication(tmp_path: Path) -> None:
    """Latch failed drain reasons without altering `had_overflow`; publish lone taint."""
    res = _run_isolated_python(
        """
        import sqlite3
        from types import ModuleType
        from cbts.coverage.collection.native_runtime import portal_tracker
        from cbts.coverage.collection.pystart import PyStartTracker

        fake_ext = ModuleType("_cbts_torch_dispatch")
        class _ExplodingIter:
            def __iter__(self):
                yield "trtllm::ok_before_oom"
                raise MemoryError("simulated conversion OOM")
        fake_ext.drain = lambda: _ExplodingIter()
        portal_tracker._cpp_dispatch_ext, portal_tracker._cpp_dispatch_installed = fake_ext, True
        portal_tracker.record("portal:py_side.so:kept")

        hits, had_ov = portal_tracker.drain_with_status()
        assert had_ov is False
        assert "portal:py_side.so:kept" in hits
        assert "torch_op:trtllm::ok_before_oom" in hits
        assert "native_torch_dispatch_drain_failed" in portal_tracker.latched_drain_failures()

        ov_calls, loss_calls = [0], [0]
        portal_tracker._cuda_resolved = True
        portal_tracker._cuda_overflow_fn = lambda: (ov_calls.__setitem__(0, ov_calls[0] + 1) or 1)
        portal_tracker._cuda_loss_fn = lambda: (loss_calls.__setitem__(0, loss_calls[0] + 1) or 1)
        _h2, both_ov, both_loss = portal_tracker.drain_with_flags()
        assert both_ov is True and both_loss is True
        assert ov_calls[0] == 1 and loss_calls[0] == 1
        portal_tracker._cuda_overflow_fn, portal_tracker._cuda_loss_fn = (lambda: 0), (lambda: 1)

        tracker = PyStartTracker([PAYLOAD["src_dir"]], PAYLOAD["cov_dir"], stage="S_LONE")
        assert tracker.start()
        try:
            tracker.switch_test_context("t_loss_only")
            tracker.switch_test_context("")
            portal_tracker._cuda_loss_fn = portal_tracker._cuda_overflow_fn = None
            leaf_path = tracker.save(final=True)
        finally:
            tracker.stop()

        assert leaf_path is not None
        with sqlite3.connect(leaf_path) as con:
            rows = con.execute("SELECT test, kind, reason FROM taint_rows")
            emit({"taints": [list(r) for r in rows]})
        """,
        payload={"src_dir": str(tmp_path / "src"), "cov_dir": str(tmp_path / "cov")},
    )
    assert ["", "incomplete", "native_torch_dispatch_drain_failed"] in res["taints"]
    assert ["S_LONE/t_loss_only", "incomplete", "native_cuda_graph_loss"] in res["taints"]

    good_disp_so = _compile_c(
        tmp_path / "_cbts_torch_dispatch_rec.so",
        """
        #define PY_SSIZE_T_CLEAN
        #include <Python.h>
        static PyObject* inst(PyObject* s, PyObject* a) { (void)s;(void)a; Py_RETURN_NONE; }
        static PyObject* drn(PyObject* s, PyObject* a) { (void)s;(void)a; return PyList_New(0); }
        static PyMethodDef m[] = {
            {"install", inst, METH_NOARGS, NULL},
            {"drain", drn, METH_NOARGS, NULL},
            {NULL, NULL, 0, NULL}
        };
        static struct PyModuleDef d = {PyModuleDef_HEAD_INIT, "_cbts_torch_dispatch", NULL, -1, m};
        PyMODINIT_FUNC PyInit__cbts_torch_dispatch(void) { return PyModule_Create(&d); }
        """,
        py_ext=True,
    )
    r_probe = _run_isolated_python(
        """
        import io, os, shutil, sys
        from pathlib import Path
        from types import ModuleType
        from cbts.coverage.collection.native_runtime import (
            portal_tracker, try_install_torch_dispatch_probe,
        )
        from cbts.coverage.collection.pystart import PyStartTracker

        sys.modules["torch"] = ModuleType("torch")
        buf, old_err = io.StringIO(), sys.stderr
        sys.stderr = buf
        try:
            os.environ.pop("CBTS_TORCH_DISPATCH_SO", None)
            assert try_install_torch_dispatch_probe() is False
            quiet_err = buf.getvalue()

            target_so = Path(PAYLOAD["tmp"]) / "delayed_disp.so"
            os.environ["CBTS_TORCH_DISPATCH_SO"] = str(target_so)
            tr = PyStartTracker([PAYLOAD["tmp"]], str(Path(PAYLOAD["tmp"]) / "c1"), stage="S_REC")
            assert tr.start()
            fail_err = buf.getvalue()
            assert str(target_so) in fail_err and "FileNotFoundError" in fail_err

            shutil.copyfile(PAYLOAD["good_so"], target_so)
            tr.switch_test_context("t_recovered")
            ready_after = portal_tracker.torch_probe_ready()
            tr.switch_test_context("")
            tr.stop()
            emit({
                "quiet_err": quiet_err,
                "ready_after": ready_after,
                "taints_recovered": sorted(list(t) for t in tr._taints),
            })
        finally:
            sys.stderr = old_err
        """,
        payload={"tmp": str(tmp_path), "good_so": str(good_disp_so)},
    )
    assert r_probe["quiet_err"] == ""
    assert r_probe["ready_after"] is True
    assert ["", "incomplete", "native_torch_dispatch_drain_failed"] in [
        t[1:] for t in r_probe["taints_recovered"]
    ]

    r_unrec = _run_isolated_python(
        """
        import os, sys
        from pathlib import Path
        from types import ModuleType
        from cbts.coverage.collection.pystart import PyStartTracker

        sys.modules["torch"] = ModuleType("torch")
        os.environ["CBTS_TORCH_DISPATCH_SO"] = str(Path(PAYLOAD["tmp"]) / "permanently_missing.so")
        tr = PyStartTracker([PAYLOAD["tmp"]], str(Path(PAYLOAD["tmp"]) / "c2"), stage="S_UNREC")
        assert tr.start()
        tr.switch_test_context("t_unrec"); tr.switch_test_context(""); tr.stop()
        emit({"taints": [list(t[1:]) for t in tr._taints]})
        """,
        payload={"tmp": str(tmp_path)},
    )
    assert ["", "incomplete", "native_torch_dispatch_drain_failed"] in r_unrec["taints"]
    assert ["t_unrec", "incomplete", "native_torch_probe_unready"] in r_unrec["taints"]


def test_torch_ops_positional_only_receiver_allows_self_keyword(tmp_path: Path) -> None:
    """`op(self=x, other=y)` works on `OpOverloadPacket` and `OpOverload` after patching."""
    res = _run_isolated_python(
        """
        from types import ModuleType
        from cbts.coverage.collection.native_runtime import patch_torch_ops_module, portal_tracker

        fake_ops = ModuleType("torch._ops")
        class OpOverload:
            def __init__(self, qname: str) -> None: self._qualified_op_name = qname
            def __call__(self, /, *args, **kwargs):
                return kwargs["self"] + kwargs["other"] if "self" in kwargs else args[0] + args[1]
        class OpOverloadPacket(OpOverload): pass
        fake_ops.OpOverload, fake_ops.OpOverloadPacket = OpOverload, OpOverloadPacket
        patch_torch_ops_module(fake_ops)
        portal_tracker.drain()

        aten_pkt, aten_ovl = OpOverloadPacket("aten::add"), OpOverload("aten::add.Tensor")
        custom_pkt = OpOverloadPacket("trtllm::custom_add")
        custom_ovl = OpOverload("trtllm::custom_add.default")
        assert aten_pkt(self=2, other=2) == 4
        assert aten_ovl(self=2, other=2) == 4
        assert aten_pkt(2, 2) == 4
        assert custom_pkt(self=3, other=5) == 8
        assert custom_ovl(self=10, other=20) == 30
        assert custom_pkt(3, 5) == 8
        hits = sorted(portal_tracker.drain())
        try:
            import torch as _rt_torch
        except Exception:
            _rt_torch = None
        if _rt_torch is not None:
            t_x = _rt_torch.tensor(2)
            exp_pkt = _rt_torch.ops.aten.add(self=t_x, other=t_x)
            exp_ovl = _rt_torch.ops.aten.add.Tensor(self=t_x, other=t_x)
            patch_torch_ops_module(_rt_torch._ops)
            assert _rt_torch.equal(_rt_torch.ops.aten.add(self=t_x, other=t_x), exp_pkt)
            assert _rt_torch.equal(_rt_torch.ops.aten.add.Tensor(self=t_x, other=t_x), exp_ovl)
            portal_tracker.drain()
        emit({"hits": hits})
        """
    )
    assert res["hits"] == ["torch_op:trtllm::custom_add", "torch_op:trtllm::custom_add.default"]


def test_ctypes_loader_mapping_resolution_dlopen_exclusions_and_chdir(tmp_path: Path) -> None:
    """Resolve via loader mappings (`dlinfo`/`dladdr`/`/proc/self/maps`), not `cwd`."""
    repo, outside_dir = tmp_path / "repo", tmp_path / "outside_work"
    rel_lib_dir = repo / "tensorrt_llm" / "libs"
    dep_so = _compile_c(
        rel_lib_dir / "libdep_inner.so", "int repo_dep_fn(int x) { return x * 3; }\n"
    )
    opener_so = _compile_c(
        rel_lib_dir / "libopener_outer.so",
        "extern int repo_dep_fn(int);\nint repo_opener_fn(int x) { return repo_dep_fn(x) + 1; }\n",
        extra=[dep_so],
    )
    ucx_so = _compile_c(
        rel_lib_dir / "ucx" / "libucp_mock.so", "int ucx_bundled_fn(void) { return 5; }\n"
    )
    ext_real_so = _compile_c(
        outside_dir / "libexternal_real.so", "int ucx_bundled_fn(void) { return 5; }\n"
    )
    symlink_in_repo = rel_lib_dir / "libsymlink_to_external.so"
    symlink_in_repo.symlink_to(ext_real_so)
    alias_link = outside_dir / "libalias_name.so"
    alias_link.symlink_to(dep_so)

    res = _run_isolated_python(
        """
        import ctypes, os
        from pathlib import Path
        from cbts.coverage.collection.pystart import PyStartTracker

        repo, outside = Path(PAYLOAD["repo"]), Path(PAYLOAD["outside"])
        cached_pre_fn = ctypes.CDLL(PAYLOAD["dep_so"], mode=ctypes.RTLD_GLOBAL).repo_dep_fn

        tracker = PyStartTracker([str(repo)], str(outside / "cov"), stage="S_CT")
        assert tracker.start()
        try:
            os.chdir(repo / "tensorrt_llm")
            tracker.switch_test_context("t_sys_inside_load")
            sys_in = ctypes.CDLL("libc.so.6")
            tracker.switch_test_context("t_sys_inside_lookup")
            sys_in_pid = sys_in.getpid
            tracker.switch_test_context("t_sys_inside_call")
            assert sys_in_pid() == os.getpid()

            os.chdir(outside)
            tracker.switch_test_context("t_sys_outside_load")
            sys_out = ctypes.CDLL("libc.so.6")
            tracker.switch_test_context("t_sys_outside_lookup")
            sys_out_pid = sys_out.getpid
            tracker.switch_test_context("t_sys_outside_call")
            assert sys_out_pid() == os.getpid()

            os.chdir(repo)
            tracker.switch_test_context("t_load_only")
            opened = ctypes.CDLL("libopener_outer.so")
            tracker.switch_test_context("t_lookup_inside_only")
            fn_inside_only = opened["repo_opener_fn"]
            tracker.switch_test_context("t_call_inside_only")
            assert fn_inside_only(1) == 4

            os.chdir(outside)
            tracker.switch_test_context("t_lookup_only_after_chdir")
            dep_via_opener = opened["repo_dep_fn"]

            os.environ["LD_LIBRARY_PATH"] = str(repo / "tensorrt_llm/libs")
            tracker.switch_test_context("t_outside_repo_load")
            out_opened = ctypes.CDLL("libopener_outer.so")
            tracker.switch_test_context("t_outside_repo_lookup")
            out_fn = out_opened["repo_opener_fn"]
            tracker.switch_test_context("t_outside_repo_call")
            assert out_fn(2) == 7

            tracker.switch_test_context("t_call_dep_and_cdll_none")
            assert dep_via_opener(4) == 12
            assert ctypes.CDLL(None)["repo_dep_fn"](5) == 15

            tracker.switch_test_context("t_pre_cached_ptr")
            assert cached_pre_fn(6) == 18

            tracker.switch_test_context("t_adopted_and_noload_open")
            adopted = ctypes.CDLL("libopener_outer.so", handle=opened._handle)
            noload = ctypes.CDLL(PAYLOAD["opener_so"], mode=ctypes.DEFAULT_MODE | os.RTLD_NOLOAD)
            fn_ad, fn_nl = adopted["repo_opener_fn"], noload["repo_opener_fn"]

            tracker.switch_test_context("t_adopted_and_noload_call")
            assert fn_ad(2) == 7
            assert fn_nl(3) == 10

            tracker.switch_test_context("t_symlink_and_bundled_ucx")
            assert ctypes.CDLL(PAYLOAD["alias_link"]).repo_dep_fn(2) == 6
            assert ctypes.CDLL(PAYLOAD["ucx_so"]).ucx_bundled_fn() == 5
            assert ctypes.CDLL(PAYLOAD["symlink_in_repo"]).ucx_bundled_fn() == 5

            tracker.switch_test_context("")
        finally:
            tracker.stop()

        emit({
            "sys_inside": (
                portals_of(tracker, "t_sys_inside_load")
                + portals_of(tracker, "t_sys_inside_lookup")
                + portals_of(tracker, "t_sys_inside_call")
                + portals_of(tracker, "t_sys_outside_load")
                + portals_of(tracker, "t_sys_outside_lookup")
                + portals_of(tracker, "t_sys_outside_call")
            ),
            "load_only": portals_of(tracker, "t_load_only"),
            "lookup_inside": portals_of(tracker, "t_lookup_inside_only"),
            "call_inside": portals_of(tracker, "t_call_inside_only"),
            "outside_repo_load": portals_of(tracker, "t_outside_repo_load"),
            "outside_repo_lookup": portals_of(tracker, "t_outside_repo_lookup"),
            "outside_repo_call": portals_of(tracker, "t_outside_repo_call"),
            "lookup_only": portals_of(tracker, "t_lookup_only_after_chdir"),
            "call_dep": portals_of(tracker, "t_call_dep_and_cdll_none"),
            "pre_cached": portals_of(tracker, "t_pre_cached_ptr"),
            "adopted_open": portals_of(tracker, "t_adopted_and_noload_open"),
            "adopted_call": portals_of(tracker, "t_adopted_and_noload_call"),
            "symlink_ucx": portals_of(tracker, "t_symlink_and_bundled_ucx"),
        })
        """,
        payload={
            "repo": str(repo),
            "outside": str(outside_dir),
            "dep_so": str(dep_so),
            "opener_so": str(opener_so),
            "ucx_so": str(ucx_so),
            "symlink_in_repo": str(symlink_in_repo),
            "alias_link": str(alias_link),
        },
        cwd=repo,
        extra_env={"LD_LIBRARY_PATH": "tensorrt_llm/libs"},
    )
    assert res["sys_inside"] == []
    assert res["load_only"] == ["portal:libopener_outer.so:<dlopen>"]
    assert res["lookup_inside"] == []
    assert res["call_inside"] == ["portal:libopener_outer.so:repo_opener_fn"]
    assert res["outside_repo_load"] == ["portal:libopener_outer.so:<dlopen>"]
    assert res["outside_repo_lookup"] == []
    assert res["outside_repo_call"] == ["portal:libopener_outer.so:repo_opener_fn"]
    assert res["lookup_only"] == []
    assert res["call_dep"] == ["portal:libdep_inner.so:repo_dep_fn"]
    assert res["pre_cached"] == ["portal:libdep_inner.so:repo_dep_fn"]
    assert res["adopted_open"] == []
    assert res["adopted_call"] == ["portal:libopener_outer.so:repo_opener_fn"]
    assert res["symlink_ucx"] == [
        "portal:libdep_inner.so:<dlopen>",
        "portal:libdep_inner.so:repo_dep_fn",
    ]


def test_nanobind_static_property_class_and_subclass_rw_without_setter_invocation(
    tmp_path: Path,
) -> None:
    """Track `def_rw_static` class/subclass R/W without invoking setter on instrument."""
    ext_dir = tmp_path / "tensorrt_llm"
    so_path = _compile_py_ext(
        ext_dir,
        "_nb_static_prop_ext",
        """
        #define PY_SSIZE_T_CLEAN
        #include <Python.h>
        static long g_steady_offset = 17, g_setter_calls = 0;
        static PyTypeObject* g_nb_sp_type = NULL;
        typedef struct { PyObject_HEAD } NbSpObj;
        typedef struct { PyHeapTypeObject ht; void* nb_extra_slot; } NbMetaObj;

        static PyObject* nb_sp_get(PyObject* s, PyObject* i, PyObject* o) {
            (void)s; (void)i; (void)o; return PyLong_FromLong(g_steady_offset);
        }
        static int nb_sp_set(PyObject* s, PyObject* i, PyObject* val) {
            (void)s; (void)i;
            if (!PyLong_CheckExact(val)) {
                PyErr_SetString(PyExc_TypeError, "native static setter expects exact int");
                return -1;
            }
            g_steady_offset = PyLong_AsLong(val); g_setter_calls += 1; return 0;
        }
        static PyType_Slot nb_sp_slots[] = {
            {Py_tp_descr_get, (void*)nb_sp_get}, {Py_tp_descr_set, (void*)nb_sp_set}, {0, NULL}
        };
        static PyType_Spec nb_sp_spec = {
            "tensorrt_llm._nb_static_prop_ext.nb_static_property", sizeof(NbSpObj), 0,
            Py_TPFLAGS_DEFAULT, nb_sp_slots
        };

        static int nb_meta_setattro(PyObject* o, PyObject* name, PyObject* value) {
            PyObject* mro = ((PyTypeObject*)o)->tp_mro;
            if (mro && PyTuple_Check(mro)) {
                for (Py_ssize_t k = 0; k < PyTuple_GET_SIZE(mro); ++k) {
                    PyObject* d = ((PyTypeObject*)PyTuple_GET_ITEM(mro, k))->tp_dict;
                    PyObject* cur = d ? PyDict_GetItemWithError(d, name) : NULL;
                    if (cur) {
                        if ((PyObject*)Py_TYPE(cur) == (PyObject*)g_nb_sp_type &&
                            (!value || (PyObject*)Py_TYPE(value) != (PyObject*)g_nb_sp_type))
                            return nb_sp_set(cur, o, value);
                        break;
                    }
                }
            }
            return PyType_Type.tp_setattro(o, name, value);
        }
        static PyType_Slot nb_meta_slots[] = {{Py_tp_setattro, (void*)nb_meta_setattro}, {0, NULL}};
        static PyObject* inst_get_metric(PyObject* s, void* c) {
            (void)s; (void)c; return PyLong_FromLong(128);
        }
        static PyGetSetDef req_getset[] = {
            {"kv_cache_size", inst_get_metric, NULL, NULL, NULL}, {NULL, NULL, NULL, NULL, NULL}
        };
        static PyType_Slot req_slots[] = {
            {Py_tp_new, (void*)PyType_GenericNew}, {Py_tp_getset, req_getset}, {0, NULL}
        };
        static PyType_Spec req_spec = {
            "tensorrt_llm._nb_static_prop_ext.LlmRequest", sizeof(PyObject), 0,
            Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE, req_slots
        };

        static PyObject* get_setter_calls(PyObject* s, PyObject* a) {
            (void)s; (void)a; return PyLong_FromLong(g_setter_calls);
        }
        static PyMethodDef mod_methods[] = {
            {"setter_calls", get_setter_calls, METH_NOARGS, NULL}, {NULL, NULL, 0, NULL}
        };
        static struct PyModuleDef mod_def = {
            PyModuleDef_HEAD_INIT, "_nb_static_prop_ext", NULL, -1, mod_methods
        };

        PyMODINIT_FUNC PyInit__nb_static_prop_ext(void) {
            PyObject* m = PyModule_Create(&mod_def);
            g_nb_sp_type = (PyTypeObject*)PyType_FromSpec(&nb_sp_spec);
            PyType_Spec meta_spec = {
                "tensorrt_llm._nb_static_prop_ext.nb_type", sizeof(NbMetaObj), 0,
                Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE | Py_TPFLAGS_IMMUTABLETYPE, nb_meta_slots
            };
            PyObject* bases = PyTuple_Pack(1, (PyObject*)&PyType_Type);
            PyTypeObject* nb_meta = (PyTypeObject*)PyType_FromSpecWithBases(&meta_spec, bases);
            Py_DECREF(bases);
            PyObject* req_cls = PyType_FromSpec(&req_spec);
            Py_INCREF(nb_meta);
            Py_SET_TYPE(req_cls, nb_meta);
            PyObject* sp_inst = g_nb_sp_type->tp_alloc(g_nb_sp_type, 0);
            PyObject_SetAttrString(req_cls, "global_steady_clock_offset", sp_inst);
            Py_DECREF(sp_inst);
            PyModule_AddObject(m, "nb_type", (PyObject*)nb_meta);
            PyModule_AddObject(m, "LlmRequest", req_cls);
            return m;
        }
        """,
    )

    res = _run_isolated_python(
        """
        import importlib.util
        from cbts.coverage.collection.native_runtime import instrument_binding_module
        from cbts.coverage.collection.pystart import PyStartTracker

        spec = importlib.util.spec_from_file_location(
            "tensorrt_llm._nb_static_prop_ext", PAYLOAD["so_path"]
        )
        ext = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ext)
        instrument_binding_module(ext)
        assert ext.setter_calls() == 0
        assert ext.nb_type.__flags__ & (1 << 8)

        class SubLlmRequest(ext.LlmRequest): pass
        tracker = PyStartTracker([PAYLOAD["ext_dir"]], PAYLOAD["cov_dir"], stage="S_SP")
        assert tracker.start()
        try:
            tracker.switch_test_context("t_base_read")
            assert ext.LlmRequest.global_steady_clock_offset == 17

            tracker.switch_test_context("t_sub_read")
            assert SubLlmRequest.global_steady_clock_offset == 17

            tracker.switch_test_context("t_inspect_inst_descr")
            assert ext.LlmRequest.kv_cache_size is not None
            assert SubLlmRequest.kv_cache_size is not None

            tracker.switch_test_context("t_sub_write")
            SubLlmRequest.global_steady_clock_offset = 42

            tracker.switch_test_context("")
            assert ext.LlmRequest.global_steady_clock_offset == 42

            tracker.switch_test_context("t_base_write")
            ext.LlmRequest.global_steady_clock_offset = 55

            tracker.switch_test_context("")
            assert ext.setter_calls() == 2
        finally:
            tracker.stop()

        assert ext.LlmRequest.global_steady_clock_offset == 55
        SubLlmRequest.temp_override = 777
        assert SubLlmRequest.temp_override == 777
        del SubLlmRequest.temp_override
        assert not hasattr(SubLlmRequest, "temp_override")
        from unittest.mock import patch
        with patch.object(SubLlmRequest, "patched_fn", create=True, new=lambda: 9):
            assert SubLlmRequest.patched_fn() == 9
        assert not hasattr(SubLlmRequest, "patched_fn")
        emit({
            "base_read": portals_of(tracker, "t_base_read"),
            "sub_read": portals_of(tracker, "t_sub_read"),
            "inspect": portals_of(tracker, "t_inspect_inst_descr"),
            "sub_write": portals_of(tracker, "t_sub_write"),
            "base_write": portals_of(tracker, "t_base_write"),
        })
        """,
        payload={
            "so_path": str(so_path),
            "ext_dir": str(ext_dir),
            "cov_dir": str(tmp_path / "cov"),
        },
    )
    expected_portal = [f"portal:{so_path.name}:LlmRequest.global_steady_clock_offset"]
    assert res["base_read"] == expected_portal
    assert res["sub_read"] == expected_portal
    assert res["inspect"] == []
    assert res["sub_write"] == expected_portal
    assert res["base_write"] == expected_portal


def test_c_pickle_getstate_setstate_roundtrip_and_wrong_length_state_error(tmp_path: Path) -> None:
    """Verify C `_pickle` leaves bound serializer descriptors unchanged and preserves `RuntimeError`."""
    ext_dir = tmp_path / "tensorrt_llm"
    so_path = _compile_py_ext(
        ext_dir,
        "_nb_pickle_ext",
        """
        #define PY_SSIZE_T_CLEAN
        #include <Python.h>
        typedef struct { PyObject_HEAD long a, b; } PairObj;
        static int Pair_init(PairObj* self, PyObject* args, PyObject* kw) {
            (void)kw; return PyArg_ParseTuple(args, "ll", &self->a, &self->b) ? 0 : -1;
        }
        static PyObject* Pair_tuple(PairObj* self, PyObject* Py_UNUSED(ig)) {
            return Py_BuildValue("(ll)", self->a, self->b);
        }
        static PyObject* Pair_setstate(PairObj* self, PyObject* state) {
            if (!PyTuple_Check(state) || PyTuple_Size(state) != 2) {
                PyErr_SetString(PyExc_RuntimeError, "Invalid Request state!"); return NULL;
            }
            self->a = PyLong_AsLong(PyTuple_GetItem(state, 0));
            self->b = PyLong_AsLong(PyTuple_GetItem(state, 1));
            if (PyErr_Occurred()) return NULL;
            Py_RETURN_NONE;
        }
        static PyMethodDef Pair_methods[] = {
            {"__getstate__", (PyCFunction)Pair_tuple, METH_NOARGS, "getstate_doc"},
            {"__setstate__", (PyCFunction)Pair_setstate, METH_O, "setstate_doc"},
            {"as_tuple", (PyCFunction)Pair_tuple, METH_NOARGS, NULL},
            {NULL, NULL, 0, NULL}
        };
        static PyType_Slot Pair_slots[] = {
            {Py_tp_new, (void*)PyType_GenericNew}, {Py_tp_init, (void*)Pair_init},
            {Py_tp_methods, Pair_methods}, {0, NULL}
        };
        static PyType_Spec Req_spec = {
            "tensorrt_llm._nb_pickle_ext.Request", sizeof(PairObj), 0,
            Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE, Pair_slots
        };
        static PyType_Spec Sched_spec = {
            "tensorrt_llm._nb_pickle_ext.SchedulerConfig", sizeof(PairObj), 0,
            Py_TPFLAGS_DEFAULT, Pair_slots
        };
        static struct PyModuleDef mod_def = {
            PyModuleDef_HEAD_INIT, "_nb_pickle_ext", NULL, -1, NULL
        };
        PyMODINIT_FUNC PyInit__nb_pickle_ext(void) {
            PyObject* m = PyModule_Create(&mod_def);
            PyModule_AddObject(m, "Request", PyType_FromSpec(&Req_spec));
            PyModule_AddObject(m, "SchedulerConfig", PyType_FromSpec(&Sched_spec));
            return m;
        }
        """,
    )
    (ext_dir / "__init__.py").write_text("", encoding="utf-8")

    res = _run_isolated_python(
        """
        import copyreg, io, pickle, sys
        from cbts.coverage.collection.pystart import PyStartTracker

        sys.path.insert(0, PAYLOAD["parent_dir"])
        import tensorrt_llm._nb_pickle_ext as pk_pre
        gs_before = vars(pk_pre.Request)["__getstate__"]
        ss_before = vars(pk_pre.Request)["__setstate__"]
        sgs_before = vars(pk_pre.SchedulerConfig)["__getstate__"]

        tracker = PyStartTracker([PAYLOAD["ext_dir"]], PAYLOAD["cov_dir"], stage="S_PK")
        assert tracker.start()
        try:
            import tensorrt_llm._nb_pickle_ext as pk_ext
            assert vars(pk_ext.Request)["__getstate__"] is gs_before
            assert vars(pk_ext.Request)["__setstate__"] is ss_before
            assert vars(pk_ext.SchedulerConfig)["__getstate__"] is sgs_before
            assert getattr(gs_before, "__doc__", None) == "getstate_doc"
            assert getattr(gs_before, "__name__", None) == "__getstate__"

            tracker.switch_test_context("t_construct")
            req, scfg = pk_ext.Request(11, 22), pk_ext.SchedulerConfig(33, 44)
            req_restored = pickle.loads(pickle.dumps(req))
            scfg_restored = pickle.loads(pickle.dumps(scfg))
            assert req_restored.as_tuple() == (11, 22)
            assert scfg_restored.as_tuple() == (33, 44)

            tracker.switch_test_context("t_py_getstate")
            assert req.__getstate__() == (11, 22)
            tracker.switch_test_context("t_py_setstate")
            req.__setstate__((55, 66))
            tracker.switch_test_context("")
            assert req.as_tuple() == (55, 66)

            class _BadPickler(pickle.Pickler):
                def reducer_override(self, obj):
                    if type(obj) is pk_ext.Request:
                        return (copyreg.__newobj__, (pk_ext.Request,), (999,))
                    return NotImplemented

            buf = io.BytesIO()
            _BadPickler(buf, protocol=4).dump(req)
            tracker.switch_test_context("t_load_bad_req")
            err_msg = ""
            try:
                pickle.loads(buf.getvalue())
            except RuntimeError as exc:
                err_msg = str(exc)
            tracker.switch_test_context("")
        finally:
            tracker.stop()

        emit({
            "py_gs": portals_of(tracker, "t_py_getstate"),
            "py_ss": portals_of(tracker, "t_py_setstate"),
            "err_msg": err_msg,
        })
        """,
        payload={
            "parent_dir": str(tmp_path),
            "ext_dir": str(ext_dir),
            "cov_dir": str(tmp_path / "cov"),
        },
    )
    so_name = so_path.name
    assert res["py_gs"] == [f"portal:{so_name}:Request.__getstate__"]
    assert res["py_ss"] == [f"portal:{so_name}:Request.__setstate__"]
    assert "Invalid Request state!" in res["err_msg"]


def test_opted_out_build_and_ray_subprocesses_strip_cbts_preload_and_disable_spool(
    tmp_path: Path,
) -> None:
    """Opt-out strips spool & CBTS preload, disables hook, keeps other preloads."""
    hook_so = build_cuda_preload_hook(tmp_path / "libcbts_cuda_hook.so")
    other_so = _compile_c(
        tmp_path / "libuser_preload.so", "int user_preload_alive(void) { return 314; }\n"
    )
    pure_bin = _compile_c(
        tmp_path / "launch_child",
        """
        #define _GNU_SOURCE
        #include <dlfcn.h>
        typedef void (*sim_fn)(const char*, void*);
        int main(void) {
            sim_fn fn = (sim_fn)dlsym(RTLD_DEFAULT, "cbts_cuda_simulate_launch");
            if (fn) fn("should_never_spool_kernel", 0);
            return 0;
        }
        """,
        shared=False,
        extra=["-ldl"],
    )

    spool_dir = tmp_path / "spool"
    spool_dir.mkdir()
    setup_py = tmp_path / "setup.py"
    setup_py.write_text(
        textwrap.dedent(
            f"""
            import ctypes, json, os, subprocess
            proc = ctypes.CDLL(None)
            assert proc.user_preload_alive() == 314
            sim = getattr(proc, "cbts_cuda_simulate_launch", None)
            if sim is not None:
                sim(b"opted_out_parent_kernel", ctypes.c_void_p(0))
            subprocess.run([{str(pure_bin)!r}], check=True)
            print({_JSON_MARKER!r} + json.dumps({{
                "cov_cfg": os.environ.get("CBTS_COVERAGE_CONFIG"),
                "spool_dir": os.environ.get("CBTS_NATIVE_SPOOL_DIR"),
                "ld_preload": os.environ.get("LD_PRELOAD", ""),
            }}))
            """
        ),
        encoding="utf-8",
    )
    env = _sanitized_child_env(
        include_injector=True,
        preload_libs=[hook_so, other_so],
        extra_env={
            "CBTS_COVERAGE_CONFIG": str(tmp_path / ".coveragerc"),
            "CBTS_NATIVE_SPOOL_DIR": str(spool_dir),
            "CBTS_STAGE": "S_OPT",
            "CBTS_TEST_ID": "S_OPT/test_should_not_be_polluted",
        },
    )
    proc = subprocess.run(
        [sys.executable, str(setup_py)],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    line = next(ln for ln in reversed(proc.stdout.splitlines()) if ln.startswith(_JSON_MARKER))
    info = json.loads(line[len(_JSON_MARKER) :])
    assert info["cov_cfg"] is None
    assert info["spool_dir"] is None
    assert "libcbts_cuda_hook.so" not in info["ld_preload"]
    assert str(other_so) in info["ld_preload"]
    assert list(spool_dir.glob(".cbtsnative.*.spool")) == []

    fake_disp_so = _compile_c(
        tmp_path / "_cbts_torch_dispatch.so",
        """
        #define PY_SSIZE_T_CLEAN
        #include <Python.h>
        static int g_installed = 0;
        static PyObject* disp_install(PyObject* s, PyObject* a) {
            (void)s; (void)a; g_installed = 1; Py_RETURN_NONE;
        }
        static PyObject* disp_drain(PyObject* s, PyObject* a) {
            (void)s; (void)a; PyObject* lst = PyList_New(0);
            if (g_installed) {
                PyObject* item = PyUnicode_FromString("trtllm::deferred_op");
                PyList_Append(lst, item); Py_DECREF(item);
            }
            return lst;
        }
        static PyMethodDef methods[] = {
            {"install", disp_install, METH_NOARGS, NULL},
            {"drain", disp_drain, METH_NOARGS, NULL},
            {NULL, NULL, 0, NULL}
        };
        static struct PyModuleDef mdef = {
            PyModuleDef_HEAD_INIT, "_cbts_torch_dispatch", NULL, -1, methods
        };
        PyMODINIT_FUNC PyInit__cbts_torch_dispatch(void) { return PyModule_Create(&mdef); }
        """,
        py_ext=True,
    )
    fake_pkg_root = tmp_path / "fake_pkgs"
    (fake_pkg_root / "torch").mkdir(parents=True)
    (fake_pkg_root / "torch" / "__init__.py").write_text("x = 1\n", encoding="utf-8")

    lazy_res = _run_isolated_python(
        """
        import sys
        from cbts.coverage.collection.native_runtime import (
            install_native_runtime_probes, portal_tracker,
        )

        sys.path.insert(0, PAYLOAD["fake_pkg_root"])
        install_native_runtime_probes([PAYLOAD["fake_pkg_root"]])
        ready_before = portal_tracker.torch_probe_ready()
        import torch  # noqa: F401
        ready_after = portal_tracker.torch_probe_ready()
        emit({"before": ready_before, "after": ready_after, "hits": sorted(portal_tracker.drain())})
        """,
        payload={"fake_pkg_root": str(fake_pkg_root)},
        extra_env={"CBTS_TORCH_DISPATCH_SO": str(fake_disp_so)},
    )
    assert lazy_res["before"] is False
    assert lazy_res["after"] is True
    assert lazy_res["hits"] == ["torch_op:trtllm::deferred_op"]


def test_atomic_hook_build_and_pystart_report_records_commit_meta(tmp_path: Path) -> None:
    """Verify atomic `.so` build leaves no `.tmp-*` files and `pystart-report` records `commit`."""
    hook_dir = tmp_path / "hooks"
    if not os.environ.get("CBTS_PREBUILT_NATIVE_DIR"):
        _find_c_compiler()
    so_out = build_cuda_preload_hook(hook_dir / "libcbts_cuda_hook.so")
    assert so_out.is_file()
    assert not list(hook_dir.glob(".tmp-*"))

    fake_repo = tmp_path / "git_repo"
    (fake_repo / "tensorrt_llm").mkdir(parents=True)
    (fake_repo / "tensorrt_llm" / "m.py").write_text("def fn():\n    return 1\n", encoding="utf-8")
    for cmd in (
        ["git", "init", str(fake_repo)],
        ["git", "-C", str(fake_repo), "config", "user.email", "t@example.com"],
        ["git", "-C", str(fake_repo), "config", "user.name", "Test"],
        ["git", "-C", str(fake_repo), "add", "."],
        ["git", "-C", str(fake_repo), "commit", "-s", "-m", "init"],
    ):
        subprocess.run(cmd, check=True, capture_output=True)
    expected_sha = subprocess.check_output(
        ["git", "-C", str(fake_repo), "rev-parse", "HEAD"], text=True
    ).strip()

    write_leaf_database(
        str(tmp_path / ".cbtscov.A100X-PyTorch-1.h.X1.pid1.sqlite"),
        stage="A100X-PyTorch-1",
        process_uid="A100X-PyTorch-1/p1",
        touches={"t_ok": {("tensorrt_llm/m.py", "fn")}},
        outcomes={"t_ok": "passed"},
        taints=set(),
    )
    out_db = tmp_path / "merged.sqlite"
    res = _invoke_report(tmp_path / ".cbtscov.*.sqlite", out_db, source_root=fake_repo)
    assert res.exit_code == 0, res.output
    with TouchDB.open(out_db) as tdb:
        assert tdb.collection_commit() == expected_sha


def test_external_site_packages_call_disable_and_streaming_dual_graph_flatten(
    tmp_path: Path,
) -> None:
    """Verify `_MON.DISABLE` on external `site-packages` and streaming dual-graph flattening."""
    code = """
import asyncio, contextlib, functools, gc, sqlite3, threading, weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType
from cbts.coverage.collection.native_runtime import instrument_binding_module
from cbts.coverage.collection.pystart import PyStartTracker

root = Path(PAYLOAD["tmp"])
repo_src = root / "repo" / "tensorrt_llm"
ext_pkg = root / "venv" / "lib" / "python3.12" / "site-packages" / "uvicorn_mock"
pytest_pkg = root / "venv" / "lib" / "python3.12" / "site-packages" / "_pytest"
for d in (repo_src, ext_pkg, pytest_pkg): d.mkdir(parents=True)

ext_mod_file = ext_pkg / "loop.py"
ext_mod_file.write_text(
    "def hot_gateway_step(n):\\n    acc = 0\\n"
    "    for i in range(n):\\n        acc += len((i,))\\n    return acc\\n",
    "utf-8",
)
repo_mod_file = repo_src / "poly_caller.py"
repo_mod_file.write_text("def run_poly(cbs):\\n    for cb in cbs:\\n        cb()\\n", "utf-8")
pytest_mod_file = pytest_pkg / "fixtures.py"
pytest_mod_file.write_text(
    "def run_finalizers(fins):\\n    for fin in fins:\\n        fin()\\n", "utf-8"
)

fake_b = ModuleType("tensorrt_llm.bindings")
fake_b.__file__ = str(repo_src / "bindings.cpython-312-x86_64-linux-gnu.so")
fake_b.ImmConn = sqlite3.Connection
instrument_binding_module(fake_b)

tracker = PyStartTracker(
    [str(repo_src)], str(root / "cov"), stage="S_PERF", repository_root=str(root / "repo")
)
orig_on_call, ext_call_fires = tracker._on_py_call, 0
def counting_on_call(code_obj, offset, fn, arg0):
    global ext_call_fires
    if code_obj.co_filename == str(ext_mod_file): ext_call_fires += 1
    return orig_on_call(code_obj, offset, fn, arg0)
tracker._on_py_call = counting_on_call

def _load_ns(f):
    ns = {"__file__": str(f)}
    exec(compile(f.read_text(), str(f), "exec"), ns)
    return ns
ext_ns, repo_ns = _load_ns(ext_mod_file), _load_ns(repo_mod_file)
pytest_ns = _load_ns(pytest_mod_file)

assert tracker.start()
try:
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    tracker.switch_test_context("t_serve_qps")
    assert ext_ns["hot_gateway_step"](50000) == 50000
    repo_ns["run_poly"]([lambda: 1, conn.cursor])
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(lambda: 1).result()
        pool.submit(conn.commit).result()

    tracker.switch_test_context("t_thread_cb")
    for fn in (lambda: 1, conn.commit):
        t = threading.Thread(target=fn); t.start(); t.join()

    tracker.switch_test_context("t_exitstack_cb")
    with contextlib.ExitStack() as st:
        st.callback(conn.commit); st.callback(lambda: 1)

    tracker.switch_test_context("t_partial_cb")
    functools.partial(lambda: 1)(); functools.partial(conn.commit)()

    tracker.switch_test_context("t_map_cb")
    list(map(lambda x: x, [1])); list(map(conn, ["SELECT 1"]))

    tracker.switch_test_context("t_asyncio_cb")
    async def _run_async():
        loop = asyncio.get_running_loop()
        loop.call_soon(lambda: 1); loop.call_soon(conn.commit)
        await asyncio.sleep(0)
    asyncio.run(_run_async())

    tracker.switch_test_context("t_weakref_cb")
    class _Box: pass
    b1, b2 = _Box(), _Box()
    weakref.finalize(b1, lambda: 1); weakref.finalize(b2, conn.commit)
    del b1, b2; gc.collect()

    tracker.switch_test_context("t_pytest_runner_cb")
    pytest_ns["run_finalizers"]([lambda: 1, conn.commit])
    tracker.switch_test_context("")
    conn.close()
finally:
    tracker.stop()

assert ext_call_fires <= 5, f"Expected CALL disable on first hit, got {ext_call_fires}"
so_tag = "bindings.cpython-312-x86_64-linux-gnu.so"
hits = set(portals_of(tracker, "t_serve_qps"))
assert f"portal:{so_tag}:ImmConn.cursor" in hits
assert f"portal:{so_tag}:ImmConn.commit" in hits
cb_ctxs = (
    "t_thread_cb", "t_exitstack_cb", "t_partial_cb",
    "t_asyncio_cb", "t_weakref_cb", "t_pytest_runner_cb",
)
for ctx_name in cb_ctxs:
    assert f"portal:{so_tag}:ImmConn.commit" in portals_of(tracker, ctx_name), ctx_name
assert f"portal:{so_tag}:ImmConn.__call__" in portals_of(tracker, "t_map_cb")
emit({"ext_call_fires": ext_call_fires})
"""
    _run_isolated_python(code, payload={"tmp": str(tmp_path)})

    from cbts.command.coverage.collection import pystart_report as pr_mod
    from cbts.command.coverage.collection.pystart_report import _flatten_graph_paths_streaming
    from cbts.coverage.collection.compact_db import merge_databases

    gx_path, ga_path = tmp_path / "g_x86.json.gz", tmp_path / "g_arm.json.gz"
    NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={"cpp/x1.cu", "cpp/x2.cu", "cpp/shared.h"},
        object_files={"x1.o": {"cpp/x1.cu", "cpp/shared.h"}, "x2.o": {"cpp/x2.cu", "cpp/shared.h"}},
        portal_to_objects={"cuda_kernel:kx1": {"x1.o"}, "cuda_kernel:kx2": {"x2.o"}},
    ).save_json_gz(gx_path)
    NativeBuildGraph(
        host_archs={"aarch64"},
        known_files={"cpp/a1.cu", "cpp/shared.h"},
        object_files={"a1.o": {"cpp/a1.cu", "cpp/shared.h"}},
        portal_to_objects={"cuda_kernel:ka1": {"a1.o"}},
    ).save_json_gz(ga_path)

    lx = tmp_path / ".cbtscov.A100X-PyTorch-1.h.X1.pid1.sqlite"
    la = tmp_path / ".cbtscov.GH200-PyTorch-1.h.X2.pid2.sqlite"
    write_leaf_database(
        str(lx),
        stage="A100X-PyTorch-1",
        process_uid="A100X-PyTorch-1/p1",
        touches={
            "t1": {
                (NATIVE_PORTAL_SENTINEL, "cuda_kernel:kx1"),
                (NATIVE_PORTAL_SENTINEL, "cuda_kernel:kx2"),
            },
            "t2": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:kx1")},
        },
        outcomes={"t1": "passed", "t2": "passed"},
        diagnostics={
            "A100X-PyTorch-1/p1": {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_torch_probe": "1",
                "cbts_cuda_dlsym": "1",
            }
        },
    )
    write_leaf_database(
        str(la),
        stage="GH200-PyTorch-1",
        process_uid="GH200-PyTorch-1/p2",
        touches={"t3": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:ka1")}},
        outcomes={"t3": "passed"},
        diagnostics={
            "GH200-PyTorch-1/p2": {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_torch_probe": "1",
                "cbts_cuda_dlsym": "1",
            }
        },
    )
    out_stream = tmp_path / "streamed.sqlite"
    con = merge_databases([str(lx), str(la)], str(out_stream))
    try:
        exp_pairs, unres, digests, meta_g = _flatten_graph_paths_streaming(
            con, [str(gx_path), str(ga_path)], batch_size=3
        )
    finally:
        con.close()
    assert unres == 0
    assert exp_pairs == 7
    assert set(digests) == {"x86_64", "aarch64"}
    assert meta_g is not None and meta_g.portal_to_objects == {}
    assert pr_mod._peek_json_gz_host_archs(gx_path) == {"x86_64"}
    assert pr_mod._peek_json_gz_host_archs(ga_path) == {"aarch64"}
    with TouchDB.open(out_stream) as db:
        assert db.native_host_archs() == frozenset({"x86_64", "aarch64"})
        assert db.tests_touching_file("cpp/shared.h") == {
            "A100X-PyTorch-1/t1",
            "A100X-PyTorch-1/t2",
            "GH200-PyTorch-1/t3",
        }


def test_pep489_multiphase_py_mod_exec_extension_loader_and_unresolved_ctypes(
    tmp_path: Path,
) -> None:
    """Real PEP 489 `{Py_mod_create, Py_mod_exec}` and unresolved ctypes taint."""
    pkg_root = tmp_path / "repo"
    ext_dir = pkg_root / "tensorrt_llm"
    so_path = _compile_py_ext(
        ext_dir,
        "_pep489_nb_ext",
        """
        #define PY_SSIZE_T_CLEAN
        #include <Python.h>
        static long compute_cuda_arch_helper(void) { return 90; }
        static PyObject* NbEngine_run(PyObject* s, PyObject* Py_UNUSED(a)) {
            (void)s; return PyLong_FromLong(77);
        }
        static PyMethodDef NbEngine_methods[] = {
            {"run", NbEngine_run, METH_NOARGS, NULL}, {NULL, NULL, 0, NULL}
        };
        static PyType_Slot NbEngine_slots[] = {
            {Py_tp_new, (void*)PyType_GenericNew}, {Py_tp_methods, NbEngine_methods}, {0, NULL}
        };
        static PyType_Spec NbEngine_spec = {
            "tensorrt_llm._pep489_nb_ext.NbEngine", sizeof(PyObject), 0,
            Py_TPFLAGS_DEFAULT, NbEngine_slots
        };

        static PyObject* deferred_op(PyObject* Py_UNUSED(s), PyObject* args) {
            long x = 0; return PyArg_ParseTuple(args, "l", &x) ? PyLong_FromLong(x * 2) : NULL;
        }
        static PyMethodDef pep489_methods[] = {
            {"deferred_op", deferred_op, METH_VARARGS, NULL}, {NULL, NULL, 0, NULL}
        };
        static PyObject* pep489_mod_create(PyObject* spec, PyModuleDef* def) {
            (void)def; PyObject* name = PyObject_GetAttrString(spec, "name");
            if (!name) return NULL;
            PyObject* mod = PyModule_NewObject(name); Py_DECREF(name); return mod;
        }
        static int pep489_mod_exec(PyObject* mod) {
            PyObject* arch = PyLong_FromLong(compute_cuda_arch_helper());
            if (!arch || PyModule_AddObject(mod, "CUDA_ARCHITECTURES", arch) < 0) {
                Py_XDECREF(arch); return -1;
            }
            PyObject* eng_cls = PyType_FromSpec(&NbEngine_spec);
            if (!eng_cls || PyModule_AddObject(mod, "NbEngine", eng_cls) < 0) {
                Py_XDECREF(eng_cls); return -1;
            }
            return 0;
        }
        static PyModuleDef_Slot pep489_slots[] = {
            {Py_mod_create, (void*)pep489_mod_create},
            {Py_mod_exec, (void*)pep489_mod_exec},
            {0, NULL}
        };
        static struct PyModuleDef pep489_def = {
            PyModuleDef_HEAD_INIT, "_pep489_nb_ext", NULL, 0,
            pep489_methods, pep489_slots, NULL, NULL, NULL
        };
        PyMODINIT_FUNC PyInit__pep489_nb_ext(void) { return PyModuleDef_Init(&pep489_def); }
        """,
    )
    (ext_dir / "__init__.py").write_text("", encoding="utf-8")

    cov_dir = tmp_path / "cov"
    res = _run_isolated_python(
        """
        import ctypes, sys
        from pathlib import Path
        from cbts.coverage.collection import native_runtime as nr_mod
        from cbts.coverage.collection.pystart import PyStartTracker

        repo = Path(PAYLOAD["repo"])
        (repo / "tensorrt_llm" / "const_reader.py").write_text(
            "import tensorrt_llm._pep489_nb_ext as ext\\n"
            "def read_arch():\\n    return ext.CUDA_ARCHITECTURES\\n",
            "utf-8",
        )
        sys.path.insert(0, str(repo))

        tracker = PyStartTracker(
            [str(repo)], PAYLOAD["cov_dir"], stage="A100X-PyTorch-1", repository_root=str(repo)
        )
        assert tracker.start()
        try:
            tracker.switch_test_context("t_const_only")
            from tensorrt_llm import const_reader
            assert const_reader.read_arch() == 90
            tracker.record_outcome("t_const_only", "passed")

            tracker.switch_test_context("t_call_deferred")
            import tensorrt_llm._pep489_nb_ext as ext
            assert ext.deferred_op(6) == 12
            assert ext.NbEngine().run() == 77
            tracker.record_outcome("t_call_deferred", "passed")
            tracker.switch_test_context("")
            leaf_path = tracker.save(final=True)
        finally:
            tracker.stop()

        tr_unres = PyStartTracker([str(repo)], str(repo / "cov_unres"), stage="S_UNRES")
        assert tr_unres.start()
        orig_sym_res = nr_mod._resolve_symbol_mapped_path
        nr_mod._resolve_symbol_mapped_path = lambda _addr: ("", "")
        try:
            tr_unres.switch_test_context("t_unres_call")
            assert ctypes.CDLL("libc.so.6")["getpid"]() > 0
            tr_unres.switch_test_context("")
        finally:
            nr_mod._resolve_symbol_mapped_path = orig_sym_res
            tr_unres.stop()

        emit({
            "leaf_path": leaf_path,
            "const_portals": portals_of(tracker, "t_const_only"),
            "deferred_portals": portals_of(tracker, "t_call_deferred"),
            "unres_taints": [list(t[1:]) for t in tr_unres._taints],
        })
        """,
        payload={"repo": str(pkg_root), "cov_dir": str(cov_dir)},
    )
    so_name = so_path.name
    assert res["const_portals"] == []
    assert res["deferred_portals"] == [
        f"portal:{so_name}:NbEngine.__init__",
        f"portal:{so_name}:NbEngine.run",
        f"portal:{so_name}:deferred_op",
    ]
    assert ["", "incomplete", "native_portal_flush_failed"] in res["unres_taints"]

    g = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={
            "cpp/tensorrt_llm/nanobind/cuda_arch_helper.cpp",
            "cpp/tensorrt_llm/nanobind/deferred_op.cpp",
        },
        object_files={
            "arch.o": {"cpp/tensorrt_llm/nanobind/cuda_arch_helper.cpp"},
            "def.o": {"cpp/tensorrt_llm/nanobind/deferred_op.cpp"},
        },
        portal_to_objects={
            f"so_sym:{so_name}:deferred_op": {"def.o"},
            f"so_sym:{so_name}:NbEngine.run": {"def.o"},
            f"so_sym:{so_name}:NbEngine.__init__": {"def.o"},
        },
        dlopen_initializer_files={"cpp/tensorrt_llm/nanobind/cuda_arch_helper.cpp"},
    )
    out_db = tmp_path / "pep489_touchmap.sqlite"
    m_res = _invoke_report(cov_dir / ".cbtscov.*.sqlite", out_db, graphs=[g])
    assert m_res.exit_code == 0, m_res.output
    with TouchDB.open(out_db) as db:
        assert db.native_dlopen_initializer_files() == frozenset(
            {"cpp/tensorrt_llm/nanobind/cuda_arch_helper.cpp"}
        )
        assert db.tests_touching_file("cpp/tensorrt_llm/nanobind/deferred_op.cpp") == {
            "A100X-PyTorch-1/t_call_deferred"
        }


def test_clean_sanitized_env_editable_wheel_post_stop_hits_and_mpi_pool_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify clean child env, editable wheel without Source Commit, post-STOP hits, and MPI defaults."""
    from cbts.coverage.collection.compact_db import write_leaf_database
    from cbts.coverage.collection.native_runtime import _wheel_matches

    assert {k: v for k, v in _sanitized_child_env().items() if k.startswith("CBTS_")} == {}

    ed_site = tmp_path / "editable_site"
    (ed_site / "tensorrt_llm-1.0.dist-info").mkdir(parents=True)
    (ed_site / "tensorrt_llm-1.0.dist-info" / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: tensorrt-llm\nVersion: 1.0\n", encoding="utf-8"
    )
    monkeypatch.syspath_prepend(str(ed_site))
    assert _wheel_matches("", "") is True
    assert _wheel_matches("1" * 40, "") is False

    iso_res = _run_isolated_python(
        """
        import os, sys
        from pathlib import Path
        from types import SimpleNamespace
        from cbts.coverage.collection import hooks, pool
        from cbts.coverage.collection.native_runtime import portal_tracker
        from cbts.coverage.collection.pystart import PyStartTracker

        root = Path(PAYLOAD["tmp"])
        src_d, cov_d = root / "ps_src", root / "ps_cov"
        src_d.mkdir()
        cov_d.mkdir()
        tr = PyStartTracker([str(src_d)], str(cov_d), stage="DGX_H100-PyTorch-1")
        assert tr.start()
        try:
            tr.switch_test_context("t_before_stop")
            portal_tracker.record("portal:bindings.so:fn_in_test")
            tr.record_outcome("t_before_stop", "passed")
        finally:
            tr.stop()
        p1 = tr.save(final=True)
        assert p1 is not None
        portal_tracker.record("portal:bindings.so:fn_post_stop")
        p2 = tr.save(final=True)
        assert p2 == p1 and portal_tracker._hits == set()

        rec_diags = []
        class _DiagHooks(hooks.Hooks):
            def record_process_diagnostics(self, diagnostics):
                rec_diags.append({k: dict(v) for k, v in diagnostics.items()})

        u_box = [None]
        fake_mpi_fut = SimpleNamespace()
        class _FakePool:
            def __init__(self, *args, **kwargs):
                if kwargs.get("_set_attr"):
                    self._max_workers = kwargs["_set_attr"]
        fake_mpi_fut.MPIPoolExecutor = _FakePool
        fake_mpi_pkg = SimpleNamespace(
            UNIVERSE_SIZE=7,
            COMM_WORLD=SimpleNamespace(Get_size=lambda: 1, Get_attr=lambda k: u_box[0] if k == 7 else None),
        )
        sys.modules["mpi4py"] = SimpleNamespace(futures=fake_mpi_fut, MPI=fake_mpi_pkg)
        sys.modules["mpi4py.futures"] = fake_mpi_fut
        hooks.active = _DiagHooks()
        os.environ.pop("MPI4PY_FUTURES_MAX_WORKERS", None)
        assert pool._install_pool_env_patch() is True
        _FakePool()
        w_def = rec_diags[-1]["__cbts_self__"]["cbts_expected_mpi_workers"]
        u_box[0] = 4
        _FakePool()
        w_univ = rec_diags[-1]["__cbts_self__"]["cbts_expected_mpi_workers"]
        os.environ["MPI4PY_FUTURES_MAX_WORKERS"] = "3"
        _FakePool()
        w_env = rec_diags[-1]["__cbts_self__"]["cbts_expected_mpi_workers"]
        _FakePool(_set_attr=5)
        w_attr = rec_diags[-1]["__cbts_self__"]["cbts_expected_mpi_workers"]
        emit({"db": str(p2), "workers": [w_def, w_univ, w_env, w_attr]})
        """,
        payload={"tmp": str(tmp_path)},
    )
    assert iso_res["workers"] == ["1", "4", "3", "5"]
    with sqlite3.connect(iso_res["db"]) as con_ps:
        empty_hits = {
            r[0]
            for r in con_ps.execute(
                "SELECT qualname FROM touch_rows WHERE stage='DGX_H100-PyTorch-1' AND test='' AND file=?",
                (NATIVE_PORTAL_SENTINEL,),
            )
        }
        assert "portal:bindings.so:fn_post_stop" in empty_hits

    fake_setup = tmp_path / "setup.py"
    fake_setup.write_text("pass\n", encoding="utf-8")
    g_opt = NativeBuildGraph(
        host_archs={"x86_64"},
        commit="4" * 40,
        known_files={"cpp/k.cu"},
        object_files={"k.o": {"cpp/k.cu"}},
        portal_to_objects={"cuda_kernel:k1": {"k.o"}},
    )
    base_diag = {
        "cbts_native_final": "1",
        "cbts_cuda_probe": "1",
        "cbts_cuda_dlsym": "1",
        "cbts_torch_imported": "0",
    }
    for tag_o, extra_o, p_diag_o, has_c_sub in (
        (
            "optout_py_tok",
            {"CBTS_SPAWN_TOKEN": "tok_op1"},
            {
                **base_diag,
                "cbts_expected_children": "1",
                "cbts_expected_spawns_json": '["tok_op1"]',
            },
            False,
        ),
        ("optout_c_subproc", {"CBTS_C_SUBPROC": "1"}, dict(base_diag), True),
    ):
        d_op = tmp_path / tag_o
        d_op.mkdir()
        cfg_op = d_op / "cov.ini"
        cfg_op.write_text("[run]\nsource = " + str(tmp_path) + "\n", encoding="utf-8")
        env_op = _sanitized_child_env(
            extra_env={
                "CBTS_COVERAGE_CONFIG": str(cfg_op),
                "CBTS_STAGE": "DGX_H100-PyTorch-1",
                "CBTS_NATIVE_SPOOL_DIR": str(d_op),
                **extra_o,
            },
            include_injector=True,
        )
        subprocess.run([sys.executable, str(fake_setup)], env=env_op, check=True)
        if has_c_sub:
            (d_op / ".cbtsnative.DGX_H100-PyTorch-1.99.p.spool").write_text(
                "STAGE\tDGX_H100-PyTorch-1\nTEST\tt1\nCAPS\tdlsym=1\nSUBPROCS\t1\ncuda_kernel:k1\n__CBTS_FINAL__\n",
                encoding="utf-8",
            )
        write_leaf_database(
            str(d_op / ".cbtscov.s.1.p.sqlite"),
            stage="DGX_H100-PyTorch-1",
            process_uid="h100/p",
            touches={"t1": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:k1")}},
            outcomes={"t1": "passed"},
            diagnostics={"h100/p": p_diag_o},
        )
        out_op = d_op / "out.sqlite"
        assert _invoke_report(d_op / ".cbtscov.*.sqlite", out_op, graphs=[g_opt]).exit_code == 0
        with TouchDB.open(out_op) as db_op:
            assert sorted(db_op.native_covered_stages()) == ["DGX_H100-PyTorch-1"]
