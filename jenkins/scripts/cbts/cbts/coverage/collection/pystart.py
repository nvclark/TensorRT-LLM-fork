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
import re
import secrets
import socket
import sys
import sysconfig
import threading
from fnmatch import fnmatchcase
from pathlib import Path
from types import CodeType, FunctionType, ModuleType
from typing import Iterable, Mapping, Optional

from cbts.coverage.collection.compact_db import canonicalize_path, write_leaf_database
from cbts.coverage.collection.native_runtime import (
    NATIVE_PORTAL_SENTINEL,
    _wheel_matches,
    collect_loaded_product_build_ids,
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
    ) -> None:
        self.source_roots = tuple(os.path.realpath(p).rstrip("/") + "/" for p in source_roots if p)
        self.repository_root = os.path.realpath(repository_root) if repository_root else None
        self._repo_prefix = (self.repository_root or REPOSITORY_ROOT).rstrip("/") + "/"
        self.include = tuple(include)
        self.data_dir, self.stage, self.tool_id = data_dir, stage, tool_id
        self._sync_env_test_id = sync_env_test_id
        self._init_pid = os.getpid()
        self._ctx: str = os.environ.get("CBTS_TEST_ID", "") or ""
        self._source_files: dict[str, str] = {}
        self._call_site_keep: dict[str, bool] = {}
        self._active = self._was_started = False
        self._suffix = ""
        self._reset_proc_state()
        self._new_suffix()

    def _reset_proc_state(self) -> None:
        self._ctx_lock = threading.RLock()
        self._save_lock = threading.Lock()
        self._data: dict[str, set[tuple[str, str]]] = {}
        self._outcomes: dict[str, str] = {}
        self._taints: set[Taint] = set()
        self._diagnostics: dict[str, dict[str, str]] = {}
        self._finalized = self._set_spool_env = False
        self._active = self._was_started = False
        self._roster_ticket: Optional[str] = None

    def _check_fork(self) -> None:
        if (cur_pid := os.getpid()) != self._init_pid:
            self._init_pid = cur_pid
            self._reset_proc_state()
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

    def _on_py_start(self, code: CodeType, offset: int):
        with contextlib.suppress(Exception):
            if os.getpid() != self._init_pid:
                self._check_fork()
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
        c_keep = False
        if type(fn) is not FunctionType:
            if os.getpid() != self._init_pid:
                self._check_fork()
            c_keep = record_c_call_event(fn, arg0)
        filename = code.co_filename
        if (keep := self._call_site_keep.get(filename)) is None:
            keep = self._call_site_keep[filename] = self._keep_call_site(filename)
        if keep or c_keep or (code.co_argcount > 0 and not code.co_names):
            return None
        return _MON.DISABLE

    def start(self) -> bool:
        self._check_fork()
        if not self.available:
            return False
        try:
            _MON.use_tool_id(self.tool_id, "cbts-pystart")
        except ValueError:
            return False
        try:
            events = _MON.events.PY_START
            _MON.register_callback(self.tool_id, _MON.events.PY_START, self._on_py_start)
            if call_ev := getattr(_MON.events, "CALL", 0):
                _MON.register_callback(self.tool_id, call_ev, self._on_py_call)
                events |= call_ev
            _MON.set_events(self.tool_id, events)
        except Exception:
            with contextlib.suppress(Exception):
                _MON.free_tool_id(self.tool_id)
            return False
        expected_commit = os.environ.get("CBTS_EXPECTED_COMMIT", "").strip().lower()
        in_ci = bool(
            os.environ.get("JENKINS_URL")
            or os.environ.get("CI")
            or os.environ.get("CBTS_REQUIRE_EXPECTED_COMMIT") == "1"
        )
        native_ok = os.environ.get("CBTS_EXTERNAL_WHEEL", "").lower() != "true" and (
            _wheel_matches(expected_commit) if (expected_commit or in_ci) else True
        )
        with self._ctx_lock:
            self._active = self._was_started = True
            self._finalized = False
            self._native_eligible = native_ok
            if native_ok and self.data_dir and "CBTS_NATIVE_SPOOL_DIR" not in os.environ:
                os.environ["CBTS_NATIVE_SPOOL_DIR"] = self.data_dir
                self._set_spool_env = True
            if native_ok and self.data_dir and self.stage and self._roster_ticket is None:
                with contextlib.suppress(OSError):
                    os.makedirs(self.data_dir, exist_ok=True)
                    safe_st = re.sub(r"[^A-Za-z0-9._-]+", "_", self.stage)[:64] or "stage"
                    t_name = f".cbtsroster.{safe_st}.{self._suffix}.pid{os.getpid()}.pending"
                    t_path = os.path.join(self.data_dir, t_name)
                    t_tmp = os.path.join(self.data_dir, f".tmp-{t_name}")
                    with open(t_tmp, "w", encoding="utf-8") as tfp:
                        json.dump({"stage": self.stage, "pid": os.getpid(), "uid": self.process_uid}, tfp)
                    os.replace(t_tmp, t_path)
                    self._roster_ticket = t_path
        if native_ok:
            with contextlib.suppress(Exception):
                install_native_runtime_probes(self.source_roots)
        return True

    def _flush_native_portals_locked(self, *, check_unrecovered_probes: bool = False) -> None:
        try:
            hits, had_overflow, had_loss = portal_tracker.drain_with_flags()
            if self._ctx and (sticky := portal_tracker.sticky_portals()):
                hits = hits | sticky
            if hits:
                self._data.setdefault(self._ctx, set()).update(
                    (NATIVE_PORTAL_SENTINEL, h) for h in hits if isinstance(h, str) and h
                )
            if had_overflow:
                self.note_taint(None, "", "incomplete", "native_cuda_hook_overflow")
            if had_loss:
                self.note_taint(None, self._ctx or "", "incomplete", "native_cuda_graph_loss")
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

    def switch_test_context(self, nodeid: Optional[str]) -> None:
        self._check_fork()
        new_ctx = nodeid or ""
        with self._ctx_lock:
            if self._finalized:
                return
            if is_active := self._active:
                self._flush_native_portals_locked()
                if new_ctx != self._ctx:
                    portal_tracker.advance_cuda_context_epoch()
            self._ctx = new_ctx
            if self._sync_env_test_id:
                if new_ctx:
                    os.environ["CBTS_TEST_ID"] = new_ctx
                else:
                    os.environ.pop("CBTS_TEST_ID", None)
        if is_active:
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
            with self._ctx_lock:
                self._diagnostics.setdefault(process_uid, {}).update(facts)

    def save(self, *, final: bool = False) -> Optional[str]:
        self._check_fork()
        with self._save_lock:
            with self._ctx_lock:
                if self._active or (portal_tracker._forked_child and not self._finalized):
                    self._flush_native_portals_locked(
                        check_unrecovered_probes=final and self._active
                    )
                for reason in portal_tracker.latched_drain_failures():
                    self._taints.add((self.process_uid, "", "incomplete", reason))
                if (
                    getattr(self, "_native_eligible", True)
                    and final
                    and not (portal_tracker._forked_child and not self._was_started)
                ):
                    torch_mod = sys.modules.get("torch")
                    diag_entry = {
                        "cbts_native_final": "1",
                        "cbts_cuda_probe": "1" if portal_tracker.cuda_probe_ready() else "0",
                        "cbts_torch_probe": "1" if portal_tracker.torch_probe_ready() else "0",
                        "cbts_torch_imported": "1" if isinstance(torch_mod, ModuleType) else "0",
                        "cbts_cuda_dlsym": "1"
                        if portal_tracker.cuda_has_dlsym_interposer()
                        else "0",
                    }
                    if portal_tracker._torch_dispatch_load_failed:
                        diag_entry["cbts_torch_failed"] = "1"
                    if loaded_bids := collect_loaded_product_build_ids():
                        diag_entry["cbts_loaded_build_ids"] = json.dumps(
                            loaded_bids, sort_keys=True
                        )
                    self._diagnostics.setdefault(self.process_uid, {}).update(diag_entry)
                if final:
                    self._finalized = True
                touches = {ctx: set(syms) for ctx, syms in self._data.items()}
                outcomes, taints = dict(self._outcomes), set(self._taints)
                diagnostics = {uid: dict(facts) for uid, facts in self._diagnostics.items()}
                process_uid = self.process_uid

            if not (touches or outcomes or taints or diagnostics):
                return None

            os.makedirs(self.data_dir, exist_ok=True)
            safe_stage = re.sub(r"[^A-Za-z0-9_.-]+", "_", self.stage or "stage").strip(".") or "stage"
            path = os.path.join(
                self.data_dir, f".cbtscov.{safe_stage[:128]}.{self._suffix}.pid{os.getpid()}.sqlite"
            )
            tmp = os.path.join(self.data_dir, f".tmp-{os.path.basename(path)}")
            if os.path.exists(tmp):
                os.remove(tmp)
            try:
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
            except BaseException:
                with contextlib.suppress(OSError):
                    os.unlink(tmp)
                raise
            if final and self._roster_ticket:
                with contextlib.suppress(OSError):
                    os.unlink(self._roster_ticket)
                self._roster_ticket = None
            return path

    def stop(self) -> None:
        self._check_fork()
        with self._ctx_lock:
            if self._sync_env_test_id:
                os.environ.pop("CBTS_TEST_ID", None)
            if self._set_spool_env and os.environ.get("CBTS_NATIVE_SPOOL_DIR") == self.data_dir:
                os.environ.pop("CBTS_NATIVE_SPOOL_DIR", None)
            self._set_spool_env = False
            if not self._active:
                if portal_tracker._forked_child and not self._finalized:
                    self._flush_native_portals_locked(check_unrecovered_probes=False)
                return
            self._flush_native_portals_locked(check_unrecovered_probes=True)
            self._active = False
        with contextlib.suppress(Exception):
            _MON.set_events(self.tool_id, 0)
            _MON.free_tool_id(self.tool_id)
        with self._ctx_lock:
            if not self._finalized:
                self._flush_native_portals_locked(check_unrecovered_probes=True)
