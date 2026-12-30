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
"""Function/class-level per-test coverage tracker via sys.monitoring PY_START (Python 3.12+)."""

from __future__ import annotations

import configparser
import contextlib
import json
import os
import secrets
import socket
import subprocess
import sys
import sysconfig
import threading
import weakref
from fnmatch import fnmatchcase
from pathlib import Path
from types import CodeType, FunctionType
from typing import Iterable, Mapping, Optional

from cbts.coverage.collection.channel import all_active_subscriber_pids
from cbts.coverage.collection.compact_db import canonicalize_path, write_leaf_database
from cbts.coverage.collection.native_runtime import (
    NATIVE_PORTAL_SENTINEL,
    _discovered_wheel_commit,
    _wheel_matches,
    install_native_runtime_probes,
    portal_tracker,
    record_c_call_event,
    scan_loaded_native_modules,
)

_MON = getattr(sys, "monitoring", None)
_DEFAULT_TOOL_ID = int(os.environ.get("CBTS_PYSTART_TOOL_ID", "4"))
REPOSITORY_ROOT = str(Path(__file__).resolve().parents[6])
_SYSCONFIG_SITE_PREFIXES = tuple(
    dict.fromkeys(
        os.path.realpath(p).rstrip("/") + "/"
        for k in ("purelib", "platlib")
        if (p := sysconfig.get_paths().get(k))
    )
)

Taint = tuple[str, str, str, str]


def read_source_config(path: str | os.PathLike[str] | None = None) -> configparser.ConfigParser:
    """Read collection settings with the checkout path resolved in this process."""
    config = configparser.ConfigParser(defaults={"repository_root": REPOSITORY_ROOT})
    with open(path or Path(__file__).with_name("coveragerc.template"), encoding="utf-8") as stream:
        config.read_file(stream)
    return config


class PyStartTracker:
    """Per-process tracker; one SQLite data file per process, merged (unioned) downstream."""

    _SKIP_QUALNAMES = frozenset(("<genexpr>", "<lambda>"))
    _RUNNER_SITE_SEGMENTS = ("/_pytest/", "/pluggy/")

    def __init__(
        self,
        source_roots: Iterable[str],
        data_dir: str,
        stage: str = "stage",
        tool_id: int = _DEFAULT_TOOL_ID,
        *,
        repository_root: Optional[str] = None,
        include: Iterable[str] = (),
        sync_env_test_id: bool = False,
        native_publisher: Optional[bool] = None,
    ) -> None:
        self.source_roots = tuple(os.path.realpath(p).rstrip("/") + "/" for p in source_roots if p)
        self.repository_root = os.path.realpath(repository_root) if repository_root else None
        self._repo_prefix = (self.repository_root or REPOSITORY_ROOT).rstrip("/") + "/"
        self.include = tuple(include)
        self.data_dir, self.stage, self.tool_id = data_dir, stage, tool_id
        self._sync_env_test_id = sync_env_test_id
        self._native_publisher_pref = native_publisher
        self._init_pid = os.getpid()
        self._ctx: str = os.environ.get("CBTS_TEST_ID", "") or ""
        self._source_files: dict[str, str] = {}
        self._call_site_keep: dict[str, bool] = {}
        self._active = self._was_started = False
        self._suffix = ""
        self._reset_proc_state()
        self._is_mpi_worker = os.environ.pop("CBTS_MPI_WORKER", "") == "1"
        self._new_suffix()
        _register_tracker_for_atfork(self)

    def _reset_proc_state(self) -> None:
        self._is_mpi_worker = False
        self._ctx_lock = threading.RLock()
        self._save_lock = threading.Lock()
        self._data: dict[str, set[tuple[str, str]]] = {}
        self._outcomes: dict[str, str] = {}
        self._taints: set[Taint] = set()
        self._diagnostics: dict[str, dict[str, str]] = {}
        self._finalized = self._set_spool_env = False
        self._last_save_path: Optional[str] = None
        self._native_eligible = self._owns_native = False
        self._fork_worker_tainted = False
        self._ctx_entry_children: set[int] = set()
        self._ctx_entry_os_tids: set[int] = set()
        self._leaked_unsubscribed_pids: set[int] = set()

    def _check_fork(self) -> None:
        if (cur_pid := os.getpid()) != self._init_pid:
            was_elig = self._native_eligible
            self._init_pid = cur_pid
            self._reset_proc_state()
            self._forked_from_native_eligible = was_elig
            portal_tracker.reset_after_fork()

    @property
    def process_uid(self) -> str:
        return f"{self.stage}/{self._suffix}.pid{os.getpid()}"

    @property
    def available(self) -> bool:
        return _MON is not None and bool(self.source_roots)

    def _new_suffix(self) -> None:
        self._suffix = f"{socket.gethostname()}.X{secrets.token_urlsafe(6)}"

    def _in_source(self, filename: str) -> bool:
        if not filename or filename[0] == "<" or not filename.endswith(".py"):
            return False
        absolute = os.path.realpath(filename)
        if not absolute.startswith(self.source_roots):
            return False
        relative = canonicalize_path(absolute, self.repository_root)
        return not self.include or any(fnmatchcase(relative, pattern) for pattern in self.include)

    def _keep_call_site(self, filename: str) -> bool:
        if not filename or (filename[0] == "<" and filename not in ("<string>", "<stdin>")):
            return False
        if filename[0] == "<":
            return True
        absolute = os.path.realpath(filename)
        if absolute.startswith(self.source_roots) or absolute.startswith(self._repo_prefix):
            return True
        norm = absolute.replace("\\", "/")
        if (
            absolute.startswith(_SYSCONFIG_SITE_PREFIXES)
            or "/site-packages/" in norm
            or "/dist-packages/" in norm
        ):
            return any(seg in norm for seg in self._RUNNER_SITE_SEGMENTS)
        return True

    def _guard_event_fork(self) -> None:
        if os.getpid() != self._init_pid:
            self._check_fork()
        if portal_tracker._forked_child and not self._fork_worker_tainted:
            self._fork_worker_tainted = True
            self._new_suffix()
            if getattr(self, "_forked_from_native_eligible", False) or getattr(
                self, "_native_eligible", False
            ):
                self.note_taint(None, self._ctx, "incomplete", "native_fork_worker_unexeced")
            _install_fork_worker_finalizer(self)

    def _on_py_start(self, code: CodeType, offset: int):
        with contextlib.suppress(Exception):
            self._guard_event_fork()
            filename = code.co_filename
            if (fn := self._source_files.get(filename)) is None:
                fn = self._source_files[filename] = (
                    os.path.realpath(filename) if self._in_source(filename) else ""
                )
            if fn and (qual := code.co_qualname).rpartition(".")[2] not in self._SKIP_QUALNAMES:
                with self._ctx_lock:
                    self._data.setdefault(self._ctx, set()).add((fn, qual))
        return _MON.DISABLE

    def _on_py_call(self, code: CodeType, offset: int, fn: object, arg0: object):
        self._guard_event_fork()
        c_keep = False
        if type(fn) is not FunctionType:
            c_keep = record_c_call_event(fn, arg0)
        filename = code.co_filename
        if (keep := self._call_site_keep.get(filename)) is None:
            keep = self._call_site_keep[filename] = self._keep_call_site(filename)
        if keep or c_keep:
            return None
        fn_name = getattr(fn, "__name__", "")
        if (
            getattr(fn, "__module__", "") == "builtins"
            and isinstance(fn_name, str)
            and fn_name
            and fn_name in code.co_names
        ):
            return _MON.DISABLE
        return None

    def start(self) -> bool:
        self._check_fork()
        if os.environ.pop("CBTS_MPI_WORKER", "") == "1":
            self._is_mpi_worker = True
        if not self.available:
            return False
        try:
            _MON.use_tool_id(self.tool_id, "cbts-pystart")
        except ValueError:
            if _MON.get_tool(self.tool_id) == "cbts-pystart" and not any(
                isinstance(r, weakref.ReferenceType)
                and (t_r := r()) is not None
                and t_r.tool_id == self.tool_id
                and t_r._active
                for r in _ACTIVE_TRACKERS
            ):
                with contextlib.suppress(Exception):
                    _MON.set_events(self.tool_id, 0)
                    _MON.free_tool_id(self.tool_id)
                try:
                    _MON.use_tool_id(self.tool_id, "cbts-pystart")
                except ValueError:
                    return False
            else:
                return False
        owns_native = _claim_native_publisher(self)
        try:
            events = _MON.events.PY_START
            _MON.register_callback(self.tool_id, _MON.events.PY_START, self._on_py_start)
            if owns_native and (call_ev := getattr(_MON.events, "CALL", 0)):
                _MON.register_callback(self.tool_id, call_ev, self._on_py_call)
                events |= call_ev
            _MON.set_events(self.tool_id, events)
        except Exception:
            with contextlib.suppress(Exception):
                _MON.free_tool_id(self.tool_id)
            return False
        exp_sha = os.environ.get("CBTS_EXPECTED_COMMIT", "").strip().lower()
        ext_wheel = os.environ.get("CBTS_EXTERNAL_WHEEL", "").lower() == "true"
        wheel_match_ok = _wheel_matches(exp_sha, self.repository_root or REPOSITORY_ROOT)
        native_ok = owns_native and not ext_wheel and wheel_match_ok
        if native_ok:
            _enable_child_subreaper()
        with self._ctx_lock:
            self._active = self._was_started = True
            self._finalized = False
            self._owns_native = owns_native
            self._native_eligible = native_ok
            self._wheel_mismatch = bool(
                ext_wheel
                or (owns_native and not native_ok)
                or (bool(exp_sha) and not wheel_match_ok)
            )
            self._ctx_entry_children = _live_tree_descendants()
            self._leaked_unsubscribed_pids.clear()
            if native_ok and self.data_dir and "CBTS_NATIVE_SPOOL_DIR" not in os.environ:
                os.environ["CBTS_NATIVE_SPOOL_DIR"] = self.data_dir
                self._set_spool_env = True
            if native_ok and self.stage and "CBTS_STAGE" not in os.environ:
                os.environ["CBTS_STAGE"] = self.stage
                self._set_stage_env = True
        if native_ok:
            with contextlib.suppress(Exception):
                install_native_runtime_probes(self.source_roots)
        return True

    def _flush_native_portals_locked(
        self, *, check_unrecovered_probes: bool = False, advance_epoch: bool = False
    ) -> None:
        try:
            hits, had_overflow, had_loss = portal_tracker.drain_with_flags(
                advance_epoch=advance_epoch
            )
            if self._ctx and (sticky := portal_tracker.sticky_portals()):
                hits = hits | sticky
            if hits:
                self._data.setdefault(self._ctx, set()).update(
                    (NATIVE_PORTAL_SENTINEL, h) for h in hits if isinstance(h, str) and h
                )
            if had_overflow:
                self.note_taint(None, "", "incomplete", "native_cuda_hook_overflow")
            if had_loss:
                loss_m = int(had_loss)
                if loss_m & 2:
                    self.note_taint(None, "", "incomplete", "native_cuda_graph_loss")
                if loss_m & 1:
                    self.note_taint(None, self._ctx or "", "incomplete", "native_cuda_graph_loss")
            had_saved_fork = getattr(portal_tracker, "_saved_fork_flag", False)
            if had_saved_fork:
                portal_tracker._saved_fork_flag = False
            if had_saved_fork or portal_tracker.consume_cuda_fork():
                self.note_taint(None, self._ctx or "", "incomplete", "native_fork_worker_unexeced")
            if (
                self._ctx
                and (self._native_eligible or portal_tracker._torch_dispatch_load_failed)
                and sys.modules.get("torch") is not None
                and not portal_tracker.torch_probe_ready()
            ):
                portal_tracker._torch_dispatch_load_failed = True
                self.note_taint(None, self._ctx, "incomplete", "native_torch_probe_unready")
            if (
                self._ctx or check_unrecovered_probes
            ) and portal_tracker._torch_dispatch_load_failed:
                portal_tracker.note_drain_failure("native_torch_dispatch_drain_failed")
            for fail_reason in portal_tracker.latched_drain_failures():
                self.note_taint(None, "", "incomplete", fail_reason)
        except Exception:
            with contextlib.suppress(Exception):
                portal_tracker.note_drain_failure("native_portal_flush_failed")
                self.note_taint(None, "", "incomplete", "native_portal_flush_failed")

    def _check_live_children_on_leave_locked(self, old_ctx: str, new_ctx: str) -> None:
        sub_pids = all_active_subscriber_pids()
        cur_tree = _live_tree_descendants()
        self._leaked_unsubscribed_pids = {
            p for p in self._leaked_unsubscribed_pids if p not in sub_pids and _is_pid_live(p)
        }
        if old_ctx:
            newly_leaked = (cur_tree - self._ctx_entry_children) - sub_pids
            self._leaked_unsubscribed_pids |= newly_leaked
            if self._leaked_unsubscribed_pids:
                self.note_taint(None, old_ctx, "incomplete", "native_live_child_across_context")
                if new_ctx:
                    self.note_taint(None, new_ctx, "incomplete", "native_live_child_across_context")
        elif new_ctx and self._leaked_unsubscribed_pids:
            self.note_taint(None, new_ctx, "incomplete", "native_live_child_across_context")
        self._ctx_entry_children = cur_tree - self._leaked_unsubscribed_pids

    def switch_test_context(self, nodeid: Optional[str]) -> None:
        self._check_fork()
        new_ctx = nodeid or ""
        with self._ctx_lock:
            if self._finalized:
                return
            old_ctx = self._ctx
            if is_active := self._active:
                if self._owns_native:
                    self._flush_native_portals_locked(advance_epoch=(old_ctx != new_ctx))
                if old_ctx != new_ctx and self._native_eligible:
                    self._check_live_children_on_leave_locked(old_ctx, new_ctx)
                    if threading.current_thread().name == "cbts-context-subscriber":
                        cur_tid = threading.get_ident()
                        tainted_conc = False
                        with contextlib.suppress(Exception):
                            for tid, frm in sys._current_frames().items():
                                if tid == cur_tid or frm is None:
                                    continue
                                top_fn = (frm.f_code.co_filename or "").replace("\\", "/")
                                if not any(
                                    seg in top_fn
                                    for seg in (
                                        "/threading.py",
                                        "/queue.py",
                                        "/selectors.py",
                                        "/socket.py",
                                        "/concurrent/futures/",
                                        "/multiprocessing/",
                                    )
                                ):
                                    tainted_conc = True
                                    break
                        with contextlib.suppress(Exception):
                            os_tids = {int(e) for e in os.listdir("/proc/self/task") if e.isdigit()}
                            py_nids = {
                                t.native_id
                                for t in threading.enumerate()
                                if getattr(t, "native_id", None)
                            }
                            if old_ctx and not tainted_conc:
                                for raw_t in os_tids - py_nids:
                                    comm_p = f"/proc/self/task/{raw_t}/comm"
                                    comm_s = (
                                        open(comm_p, encoding="utf-8", errors="ignore")
                                        .read()
                                        .strip()
                                        if os.path.exists(comm_p)
                                        else ""
                                    )
                                    if comm_s.startswith(
                                        ("cuda", "cuInit", "jemalloc", "gmain", "gdbus", "nccl")
                                    ):
                                        continue
                                    if raw_t not in self._ctx_entry_os_tids:
                                        tainted_conc = True
                                        break
                                    stat_p = f"/proc/self/task/{raw_t}/stat"
                                    wchan_p = f"/proc/self/task/{raw_t}/wchan"
                                    sysc_p = f"/proc/self/task/{raw_t}/syscall"
                                    st_s = (
                                        open(stat_p, encoding="utf-8", errors="ignore").read()
                                        if os.path.exists(stat_p)
                                        else ""
                                    )
                                    wc_s = (
                                        open(wchan_p, encoding="utf-8", errors="ignore")
                                        .read()
                                        .strip()
                                        if os.path.exists(wchan_p)
                                        else ""
                                    )
                                    sc_s = (
                                        open(sysc_p, encoding="utf-8", errors="ignore")
                                        .read()
                                        .strip()
                                        if os.path.exists(sysc_p)
                                        else ""
                                    )
                                    rp_i = st_s.rfind(") ")
                                    t_state = st_s[rp_i + 2 : rp_i + 3] if rp_i >= 0 else ""
                                    sc_tok = sc_s.split(None, 1)[0] if sc_s else ""
                                    sc_idle = sc_tok.lstrip("-").isdigit() and int(sc_tok) in (
                                        202,
                                        232,
                                        281,
                                        435,
                                        98,
                                        22,
                                    )
                                    wc_idle = bool(
                                        wc_s
                                        and wc_s != "0"
                                        and any(
                                            k in wc_s for k in ("futex", "ep_poll", "sigsuspend")
                                        )
                                    )
                                    if (
                                        t_state in ("R", "D")
                                        or sc_tok == "running"
                                        or (sc_tok and not sc_idle)
                                        or (wc_s and wc_s != "0" and not wc_idle)
                                    ):
                                        tainted_conc = True
                                        break
                            self._ctx_entry_os_tids = os_tids
                        if old_ctx and tainted_conc:
                            self.note_taint(
                                None, old_ctx, "incomplete", "native_concurrent_subscriber_worker"
                            )
                            if new_ctx:
                                self.note_taint(
                                    None,
                                    new_ctx,
                                    "incomplete",
                                    "native_concurrent_subscriber_worker",
                                )
            self._ctx = new_ctx
            if self._sync_env_test_id:
                if new_ctx:
                    os.environ["CBTS_TEST_ID"] = new_ctx
                else:
                    os.environ.pop("CBTS_TEST_ID", None)
        if is_active:
            if self._owns_native:
                with contextlib.suppress(Exception):
                    scan_loaded_native_modules()
            with contextlib.suppress(Exception):
                _MON.restart_events()

    def record_outcome(self, nodeid: Optional[str], outcome: str) -> None:
        self._check_fork()
        with self._ctx_lock:
            self._outcomes[nodeid or ""] = outcome

    def note_taint(
        self, process_uid: Optional[str], nodeid: Optional[str], kind: str, reason: str
    ) -> None:
        self._check_fork()
        with self._ctx_lock:
            self._taints.add(
                (
                    self.process_uid if process_uid is None else process_uid,
                    nodeid or "",
                    kind,
                    reason,
                )
            )

    def note_process_diagnostic(self, process_uid: str, facts: Mapping[str, str]) -> None:
        self._check_fork()
        if process_uid and facts:
            eff_uid = self.process_uid if process_uid == "__cbts_self__" else process_uid
            with self._ctx_lock:
                cur_d = self._diagnostics.setdefault(eff_uid, {})
                for fk, fv in facts.items():
                    if fk == "cbts_expected_mpi_workers":
                        prev_m = cur_d.get(fk)
                        cur_d[fk] = (
                            "unknown"
                            if "unknown" in (prev_m, fv)
                            else str(int(prev_m or 0) + int(fv or 0))
                        )
                    else:
                        cur_d[fk] = fv

    def _release_post_stop_call(self) -> None:
        if getattr(self, "_post_stop_call_armed", False):
            self._post_stop_call_armed = False
            with contextlib.suppress(Exception):
                if _MON is not None and _MON.get_tool(self.tool_id) == "cbts-pystart":
                    _MON.set_events(self.tool_id, 0)
                    _MON.free_tool_id(self.tool_id)

    def _flush_post_final(self) -> None:
        with contextlib.suppress(Exception):
            if self._last_save_path and os.path.exists(os.path.dirname(self._last_save_path)):
                self.save(final=True)

    def save(self, *, final: bool = False) -> Optional[str]:
        self._check_fork()
        with self._save_lock:
            with self._ctx_lock:
                if self._finalized:
                    if not (final and self._owns_native):
                        return self._last_save_path if final else None
                    saved_ctx, self._ctx = self._ctx, ""
                    self._flush_native_portals_locked(check_unrecovered_probes=True)
                    self._ctx = saved_ctx
                    cur_sig = (
                        sum(len(v) for v in self._data.values()),
                        len(self._outcomes),
                        len(self._taints),
                        portal_tracker._expected_child_spawns,
                        len(getattr(portal_tracker, "_expected_spawn_tokens", ())),
                        not getattr(self, "_post_stop_call_armed", False),
                    )
                    if cur_sig == getattr(self, "_last_final_sig", None):
                        return self._last_save_path
                elif self._owns_native and (self._active or final):
                    self._flush_native_portals_locked(check_unrecovered_probes=final)
                    if final and self._ctx and self._native_eligible:
                        self._check_live_children_on_leave_locked(self._ctx, "")
                emit_nf = final and not getattr(self, "_post_stop_call_armed", False)
                if (
                    self._owns_native
                    and self._native_eligible
                    and emit_nf
                    and not portal_tracker._forked_child
                ):
                    has_torch = isinstance(sys.modules.get("torch"), type(sys))
                    tf_s = "1" if portal_tracker._torch_dispatch_load_failed else "0"
                    cp, tp, dl, ti = (
                        "1" if f else "0"
                        for f in (
                            portal_tracker.cuda_probe_ready(),
                            portal_tracker.torch_probe_ready(),
                            portal_tracker.cuda_has_dlsym_interposer(),
                            has_torch,
                        )
                    )
                    diag_entry = {
                        "cbts_native_final": "1",
                        "cbts_cuda_probe": cp,
                        "cbts_torch_probe": tp,
                        "cbts_cuda_dlsym": dl,
                        "cbts_torch_imported": ti,
                    }
                    diag_entry["cbts_final_verdict"] = json.dumps(
                        {
                            "cuda": diag_entry["cbts_cuda_probe"],
                            "dlsym": diag_entry["cbts_cuda_dlsym"],
                            "torch_fail": tf_s,
                            "torch_imp": diag_entry["cbts_torch_imported"],
                            "torch_probe": diag_entry["cbts_torch_probe"],
                        },
                        separators=(",", ":"),
                        sort_keys=True,
                    )
                    if portal_tracker._expected_child_spawns > 0:
                        diag_entry["cbts_expected_children"] = str(
                            portal_tracker._expected_child_spawns
                        )
                    if getattr(portal_tracker, "_expected_spawn_tokens", None):
                        diag_entry["cbts_expected_spawns_json"] = json.dumps(
                            list(portal_tracker._expected_spawn_tokens)
                        )
                    if tf_s == "1":
                        diag_entry["cbts_torch_failed"] = "1"
                    self._diagnostics.setdefault(self.process_uid, {}).update(diag_entry)
                if final:
                    self._finalized = True
                    self._last_final_sig = (
                        sum(len(v) for v in self._data.values()),
                        len(self._outcomes),
                        len(self._taints),
                        portal_tracker._expected_child_spawns,
                        len(getattr(portal_tracker, "_expected_spawn_tokens", ())),
                        not getattr(self, "_post_stop_call_armed", False),
                    )
                touches = {ctx: set(syms) for ctx, syms in self._data.items()}
                outcomes, taints = dict(self._outcomes), set(self._taints)
                diagnostics = {uid: dict(facts) for uid, facts in self._diagnostics.items()}
                process_uid = self.process_uid
                if getattr(self, "_wheel_mismatch", False):
                    diagnostics.setdefault(process_uid, {})["cbts_wheel_mismatch"] = (
                        _discovered_wheel_commit() or "1"
                    )
                has_other_owner = (
                    _NATIVE_PUBLISHER is not None
                    and _NATIVE_PUBLISHER[0] == os.getpid()
                    and (ow_p := _NATIVE_PUBLISHER[1]()) is not None
                    and ow_p is not self
                )
                if (
                    not self._owns_native
                    and (self._native_publisher_pref is False or has_other_owner)
                    and (touches or outcomes or taints or diagnostics)
                ):
                    diagnostics.setdefault(process_uid, {})["cbts_auxiliary"] = "1"
                if self._owns_native and final:
                    has_child_tok = bool(
                        os.environ.get("CBTS_SPAWN_TOKEN", "").strip()
                        or os.environ.get("CBTS_C_SUBPROC") == "1"
                    )
                    spmd_ws = (
                        0
                        if has_child_tok
                        else max(
                            (
                                int(v_w)
                                for k_w in (
                                    "WORLD_SIZE",
                                    "OMPI_COMM_WORLD_SIZE",
                                    "PMI_SIZE",
                                    "PMIX_SIZE",
                                    "SLURM_NTASKS",
                                    "CBTS_SLURM_NTASKS",
                                )
                                if (v_w := os.environ.get(k_w, "").strip()).isdigit()
                            ),
                            default=0,
                        )
                    )
                    spmd_rk = (
                        next(
                            (
                                v_r
                                for k_r in (
                                    "RANK",
                                    "OMPI_COMM_WORLD_RANK",
                                    "PMI_RANK",
                                    "PMIX_RANK",
                                    "SLURM_PROCID",
                                )
                                if (v_r := os.environ.get(k_r, "").strip()).isdigit()
                            ),
                            "",
                        )
                        if spmd_ws > 1
                        else ""
                    )
                    bld_c = next(
                        (
                            v_c
                            for k_c in (
                                "CBTS_BUILD_COMMIT",
                                "CBTS_EXPECTED_COMMIT",
                                "GIT_COMMIT",
                                "gitlabCommit",
                                "BUILD_COMMIT",
                            )
                            if (v_c := os.environ.get(k_c, "").strip())
                        ),
                        "",
                    )
                    for dk_e, dv_e in (
                        ("cbts_spawn_token", os.environ.get("CBTS_SPAWN_TOKEN", "").strip()),
                        ("cbts_c_subproc", "1" if os.environ.get("CBTS_C_SUBPROC") == "1" else ""),
                        ("cbts_mpi_worker", "1" if getattr(self, "_is_mpi_worker", False) else ""),
                        ("cbts_spmd_world_size", str(spmd_ws) if spmd_ws > 1 else ""),
                        ("cbts_spmd_rank", spmd_rk),
                        ("cbts_build_commit", bld_c),
                    ):
                        if dv_e:
                            diagnostics.setdefault(process_uid, {})[dk_e] = dv_e

            if not (touches or outcomes or taints or diagnostics):
                return None

            os.makedirs(self.data_dir, exist_ok=True)
            path = os.path.join(
                self.data_dir, f".cbtscov.{self.stage}.{self._suffix}.pid{os.getpid()}.sqlite"
            )
            tmp = os.path.join(self.data_dir, f".tmp-{os.path.basename(path)}")
            if os.path.exists(tmp):
                os.remove(tmp)
            write_leaf_database(
                tmp,
                stage=self.stage,
                process_uid=process_uid,
                touches=touches,
                outcomes=outcomes,
                taints=taints,
                diagnostics=diagnostics,
                repository_root=self.repository_root,
            )
            os.replace(tmp, path)
            self._last_save_path = path
            if emit_nf and self._owns_native:
                if not getattr(self, "_post_final_atexit", False):
                    self._post_final_atexit = True
                    import atexit

                    with contextlib.suppress(Exception):
                        atexit.register(self._flush_post_final)
                with contextlib.suppress(Exception):
                    had_sp = "CBTS_NATIVE_SPOOL_DIR" in os.environ
                    had_st = "CBTS_STAGE" in os.environ
                    if not had_sp and self._native_eligible and self.data_dir:
                        os.environ["CBTS_NATIVE_SPOOL_DIR"] = self.data_dir
                    if not had_st and self._native_eligible and self.stage:
                        os.environ["CBTS_STAGE"] = self.stage
                    try:
                        portal_tracker.arm_post_final_guard()
                    finally:
                        if not had_sp:
                            os.environ.pop("CBTS_NATIVE_SPOOL_DIR", None)
                        if not had_st:
                            os.environ.pop("CBTS_STAGE", None)
            return path

    def stop(self, *, keep_native_call: bool = False) -> None:
        self._check_fork()
        with self._ctx_lock:
            if self._sync_env_test_id:
                os.environ.pop("CBTS_TEST_ID", None)
            if self._set_spool_env and os.environ.get("CBTS_NATIVE_SPOOL_DIR") == self.data_dir:
                os.environ.pop("CBTS_NATIVE_SPOOL_DIR", None)
            self._set_spool_env = False
            if (
                getattr(self, "_set_stage_env", False)
                and os.environ.get("CBTS_STAGE") == self.stage
            ):
                os.environ.pop("CBTS_STAGE", None)
            self._set_stage_env = False
            if not self._active:
                if not keep_native_call:
                    self._release_post_stop_call()
                return
            if self._owns_native and not self._finalized:
                self._flush_native_portals_locked(check_unrecovered_probes=True)
            if self._ctx and getattr(self, "_native_eligible", True):
                self._check_live_children_on_leave_locked(self._ctx, "")
            self._active = False
            arm_c = bool(
                keep_native_call and self._owns_native and getattr(self, "_native_eligible", False)
            )
        with contextlib.suppress(Exception):
            if arm_c and (call_ev := getattr(_MON.events, "CALL", 0)):
                _MON.set_events(self.tool_id, call_ev)
                self._post_stop_call_armed = True
            else:
                _MON.set_events(self.tool_id, 0)
                _MON.free_tool_id(self.tool_id)
        with self._ctx_lock:
            if self._owns_native and not self._finalized:
                self._flush_native_portals_locked(check_unrecovered_probes=True)


_ACTIVE_TRACKERS: list[object] = []
_ATFORK_REGISTERED = False
_NATIVE_PUBLISHER_LOCK = threading.Lock()
_NATIVE_PUBLISHER: Optional[tuple[int, weakref.ReferenceType[PyStartTracker]]] = None


def _claim_native_publisher(tracker: PyStartTracker) -> bool:
    global _NATIVE_PUBLISHER
    if tracker._native_publisher_pref is False:
        return False
    cur_pid = os.getpid()
    with _NATIVE_PUBLISHER_LOCK:
        if _NATIVE_PUBLISHER is not None and _NATIVE_PUBLISHER[0] == cur_pid:
            owner = _NATIVE_PUBLISHER[1]()
            if owner is tracker:
                return True
            if owner is not None:
                if (
                    tracker._native_publisher_pref is True
                    and owner._native_publisher_pref is not True
                ) or (not owner._active and owner._native_publisher_pref is not True):
                    owner._owns_native = owner._native_eligible = False
                    if (
                        getattr(owner, "_set_spool_env", False)
                        and os.environ.get("CBTS_NATIVE_SPOOL_DIR") == owner.data_dir
                    ):
                        os.environ.pop("CBTS_NATIVE_SPOOL_DIR", None)
                        owner._set_spool_env = False
                    if (
                        getattr(owner, "_set_stage_env", False)
                        and os.environ.get("CBTS_STAGE") == owner.stage
                    ):
                        os.environ.pop("CBTS_STAGE", None)
                        owner._set_stage_env = False
                elif owner._native_publisher_pref is True or owner._active:
                    return False
        _NATIVE_PUBLISHER = (cur_pid, weakref.ref(tracker))
        return True


def _is_pid_live(pid: int) -> bool:
    with contextlib.suppress(OSError):
        with open(f"/proc/{pid}/status", encoding="ascii", errors="ignore") as sfp:
            return "\nState:\tZ" not in sfp.read()
    return False


def _live_tree_descendants() -> set[int]:
    pids: set[int] = set()
    q = [os.getpid()]
    seen = {os.getpid()}
    while q:
        cur = q.pop()
        task_dir = f"/proc/{cur}/task"
        with contextlib.suppress(OSError):
            for tid in os.listdir(task_dir):
                with contextlib.suppress(OSError):
                    with open(f"{task_dir}/{tid}/children", encoding="ascii") as fp:
                        for tok in fp.read().split():
                            if tok.isdigit() and (cpid := int(tok)) not in seen:
                                seen.add(cpid)
                                if _is_pid_live(cpid):
                                    pids.add(cpid)
                                    q.append(cpid)
    return pids


def _enable_child_subreaper() -> None:
    if sys.platform.startswith("linux"):
        with contextlib.suppress(Exception):
            import ctypes

            from cbts.coverage.collection.native_runtime import _with_cdll_bypass

            _with_cdll_bypass(lambda: ctypes.CDLL(None).prctl(36, 1, 0, 0, 0))


def _install_fork_worker_finalizer(tracker: PyStartTracker) -> None:
    import atexit

    def _flush_child() -> None:
        with contextlib.suppress(Exception):
            tracker.save(final=False)

    with contextlib.suppress(Exception):
        atexit.register(_flush_child)
    with contextlib.suppress(Exception):
        from multiprocessing import util as mp_util

        mp_util.Finalize(None, _flush_child, exitpriority=-100)
        mp_util.register_after_fork(
            tracker,
            lambda _tr: mp_util.Finalize(None, _flush_child, exitpriority=-100),
        )


_STDLIB_SUBPROCESS_REAL = os.path.realpath(subprocess.__file__)


def _atfork_parent() -> None:
    import weakref

    from cbts.coverage.collection.native_runtime import _IN_FORK_EXEC

    if getattr(_IN_FORK_EXEC, "active", False):
        portal_tracker.consume_cuda_fork()
        return
    with contextlib.suppress(Exception):
        frm = sys._getframe(1)
        while frm is not None:
            if os.path.realpath(frm.f_code.co_filename) == _STDLIB_SUBPROCESS_REAL:
                portal_tracker.consume_cuda_fork()
                return
            frm = frm.f_back
    for ref in list(_ACTIVE_TRACKERS):
        if isinstance(ref, weakref.ReferenceType) and (tr := ref()) is not None:
            with contextlib.suppress(Exception):
                if getattr(tr, "_active", False) and getattr(tr, "_native_eligible", True):
                    portal_tracker.consume_cuda_fork()
                    tr.note_taint(None, tr._ctx, "incomplete", "native_fork_worker_unexeced")


def _atfork_child() -> None:
    global _NATIVE_PUBLISHER_LOCK, _NATIVE_PUBLISHER
    import weakref

    _NATIVE_PUBLISHER_LOCK = threading.Lock()
    _NATIVE_PUBLISHER = None
    portal_tracker.reset_after_fork()
    for ref in list(_ACTIVE_TRACKERS):
        if isinstance(ref, weakref.ReferenceType) and (tr := ref()) is not None:
            with contextlib.suppress(Exception):
                tr._check_fork()
                tr._new_suffix()
                tr._fork_worker_tainted = True
                if getattr(tr, "_forked_from_native_eligible", False) or getattr(
                    tr, "_native_eligible", False
                ):
                    tr.note_taint(None, tr._ctx, "incomplete", "native_fork_worker_unexeced")
                _install_fork_worker_finalizer(tr)
    if _MON is not None:
        with contextlib.suppress(Exception):
            _MON.restart_events()


def _register_tracker_for_atfork(tracker: PyStartTracker) -> None:
    global _ATFORK_REGISTERED
    import weakref

    _ACTIVE_TRACKERS[:] = [
        r for r in _ACTIVE_TRACKERS if isinstance(r, weakref.ReferenceType) and r() is not None
    ]
    _ACTIVE_TRACKERS.append(weakref.ref(tracker))
    with contextlib.suppress(Exception):
        from multiprocessing import util as mp_util

        mp_util.register_after_fork(tracker, lambda tr: _install_fork_worker_finalizer(tr))
    if not _ATFORK_REGISTERED and hasattr(os, "register_at_fork"):
        _ATFORK_REGISTERED = True
        with contextlib.suppress(Exception):
            os.register_at_fork(after_in_parent=_atfork_parent, after_in_child=_atfork_child)
