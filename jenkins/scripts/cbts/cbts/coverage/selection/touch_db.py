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
"""Read-only accessor for a compact merged CBTS touch DB (`cbts_touchmap.sqlite`)."""

from __future__ import annotations

import contextlib
import json
import posixpath
import re
import sqlite3
import sys
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any, Optional

from cbts.blocks import ALWAYS_RUN_STAGE_PREFIX, infer_stage_host_arch, normalize_test_id
from cbts.coverage.collection.compact_db import canonicalize_path
from cbts.coverage.collection.native_runtime import (
    NATIVE_META_TOUCH_QUALNAME,
    NATIVE_PORTAL_SENTINEL,
    NATIVE_TOUCH_QUALNAME,
)
from cbts.coverage.collection.toolchain_probe import ToolchainFacts

NATIVE_SCHEMA_VERSION = "file-v3"
_UNITTEST_WRAP_RE = re.compile(r"::test_unittests_v2\[(?P<inner>.+)\]$")
_SPLIT_SUFFIX_RE = re.compile(r"-\d+(_of_\d+)?$")
_NCCL_KERNEL_RE = re.compile(r"(?:^|_Z\d+)nccl(?:Dev)?Kernel")

_WORKER_SENTINEL = "tensorrt_llm/_torch/pyexecutor/py_executor.py"
_LAUNCH_MARKERS: tuple[tuple[str, str], ...] = (
    ("tensorrt_llm/llmapi/llm.py", "generate"),
    ("tensorrt_llm/executor/executor.py", "GenerationExecutor.generate"),
    ("tensorrt_llm/llmapi/engine_client/executor.py", "GenerationExecutor.generate"),
)
_UNTRUSTED_STAGE_MARKERS, _MIN_FUNCS = ("-Ray-",), 30
_SCHEMA_VERSIONS, _STORAGE_SCHEMA = ("5", "6"), "compact-v1"

_NATIVE_ONLY_DRAIN_TAINT_REASONS: tuple[str, ...] = tuple(
    "native_cuda_drain_failed native_cuda_overflow_read_failed native_cuda_loss_read_failed "
    "native_torch_dispatch_drain_failed native_portal_flush_failed native_cuda_graph_loss "
    "native_spool_truncated_or_untagged native_spool_write_failed native_torch_probe_unready "
    "missing_retry_attempt_coverage native_fork_worker_unexeced".split()
)
_PARTICIPANT_LOSS_TAINT_REASONS: frozenset[str] = frozenset(
    "did_not_finish_before_deadline subscriber_stopped_recording subscriber_confirmed_dead "
    "context_not_acknowledged unreachable_on_subscribe no_context_channel "
    "context_channel_unreachable pool_env_unavailable context_switch_failed "
    "session_teardown_failed".split()
)
_STDLIB_PY_MODULES: frozenset[str] = sys.stdlib_module_names | frozenset(sys.builtin_module_names)
_TRUSTED_EXTERNAL_PY_MODULES: frozenset[str] = frozenset(
    "pytest _pytest pluggy yaml numpy scipy torch triton cuda cupy mpi4py "
    "pydantic transformers safetensors einops click jinja2 psutil requests urllib3 packaging".split()
)
_DEFAULT_FACTS = ToolchainFacts()
_QUALIFIED_TEST_SQL = (
    "CASE WHEN case_stage.test='' THEN '' WHEN stage.name='' THEN case_stage.test "
    "ELSE stage.name || '/' || case_stage.test END"
)
_TOUCH_JOIN_SQL = (
    "FROM file JOIN symbol ON symbol.file_id=file.id JOIN touch ON touch.symbol_id=symbol.id "
    "JOIN case_stage ON case_stage.id=touch.case_stage_id JOIN stage ON stage.id=case_stage.stage_id"
)
_NON_PY_CTE_SQL = (
    "WITH non_py(id) AS MATERIALIZED ("
    "SELECT sym.id FROM symbol sym JOIN file f ON f.id = sym.file_id "
    "WHERE f.path = ? OR sym.qualname IN (?, ?, '<native_report_only>')), "
)


def query_native_touch_stages(
    con: sqlite3.Connection,
    *,
    require_named_test: bool = True,
    only_empty_test: bool = False,
    include_meta: bool = False,
) -> list[tuple[int, str]]:
    """Return `(stage_id, stage_name)` for stages with `<native>` touches via B-tree range seek."""
    pred = (
        " AND cs.test=''" if only_empty_test else (" AND cs.test!=''" if require_named_test else "")
    )
    quals = (
        NATIVE_TOUCH_QUALNAME,
        NATIVE_META_TOUCH_QUALNAME if include_meta else NATIVE_TOUCH_QUALNAME,
    )
    return [
        (int(sid), str(sname))
        for sid, sname in con.execute(
            "WITH nat_sym(id) AS MATERIALIZED (SELECT id FROM symbol WHERE qualname IN (?, ?)), "
            "nat_bounds AS (SELECT MIN(id) AS lo, MAX(id) AS hi FROM nat_sym) "
            "SELECT s.id, s.name FROM stage s, nat_bounds nb "
            "WHERE nb.lo IS NOT NULL AND s.name != '' AND EXISTS ("
            f"SELECT 1 FROM case_stage cs WHERE cs.stage_id = s.id{pred} AND EXISTS ("
            "SELECT 1 FROM touch tc WHERE tc.case_stage_id = cs.id "
            "AND tc.symbol_id BETWEEN nb.lo AND nb.hi AND tc.symbol_id IN (SELECT id FROM nat_sym)))",
            quals,
        )
    ]


def _query_tainted_native_stages(con: sqlite3.Connection) -> list[tuple[int, str]]:
    ph = ",".join("?" for _ in _PARTICIPANT_LOSS_TAINT_REASONS)
    return [
        (int(sid), str(sname))
        for sid, sname in con.execute(
            "SELECT DISTINCT s.id, s.name FROM taint t JOIN case_stage cs ON cs.id=t.case_stage_id "
            "JOIN stage s ON s.id=cs.stage_id WHERE t.reason!='native_cuda_graph_loss' "
            "AND (cs.test='' OR t.kind='attribution' OR t.reason LIKE 'native_%') "
            "UNION SELECT DISTINCT s.id, s.name FROM taint t JOIN process p ON p.id=t.process_id "
            "JOIN stage s ON s.id=p.stage_id WHERE t.kind='attribution' OR t.reason='corrupt_leaf_sqlite' "
            f"OR (t.reason LIKE 'native_%' AND t.reason!='native_cuda_graph_loss') OR t.reason IN ({ph})",
            tuple(_PARTICIPANT_LOSS_TAINT_REASONS),
        )
    ]


def query_untainted_native_stages(con: sqlite3.Connection) -> list[tuple[int, str]]:
    """Return `(stage_id, stage_name)` for stages with `<native>` hits and no native/session taint."""
    if not (candidates := query_native_touch_stages(con, require_named_test=True)):
        return []
    tainted_sids = {sid for sid, _ in _query_tainted_native_stages(con)}
    passed_sids = {
        int(sid)
        for (sid,) in con.execute(
            "SELECT DISTINCT case_stage.stage_id FROM test_result "
            "JOIN case_stage ON case_stage.id=test_result.case_stage_id WHERE test_result.outcome='passed'"
        )
    }
    has_results = bool(passed_sids) or (
        con.execute("SELECT 1 FROM test_result LIMIT 1").fetchone() is not None
    )
    return [
        (s, n)
        for s, n in candidates
        if s not in tainted_sids and (not has_results or s in passed_sids)
    ]


def canon(path: str) -> str:
    return canonicalize_path(path)


def _is_external_py_top_module(top: str) -> bool:
    return bool(
        top and top.isidentifier() and top in (_STDLIB_PY_MODULES | _TRUSTED_EXTERNAL_PY_MODULES)
    )


def _is_proven_external_lib_or_module(
    so_base: str, raw_target: str, active_facts: ToolchainFacts
) -> bool:
    if not so_base and not raw_target:
        return True
    if "tensorrt_llm" in raw_target or "trtllm" in raw_target:
        return False
    ext_so_pfxs = tuple(active_facts.external_so_prefixes or _DEFAULT_FACTS.external_so_prefixes)
    if so_base.endswith(".so") or ".so." in so_base:
        is_std_ext = (".cpython-" in so_base or ".abi3." in so_base) and so_base.split(".", 1)[
            0
        ] in _STDLIB_PY_MODULES
        return is_std_ext or so_base.startswith(ext_so_pfxs)
    top = raw_target.split(".", 1)[0]
    return _is_external_py_top_module(top)


def _is_potentially_in_repo_portal(portal_key: str, facts: Optional[ToolchainFacts] = None) -> bool:
    """Return True unless `portal_key` is a proven external, stdlib, or framework event."""
    if (
        not isinstance(portal_key, str)
        or not portal_key
        or (portal_key[0] == "<" and portal_key[-1] == ">")
    ):
        return False
    active_facts = facts or _DEFAULT_FACTS
    ext_torch_ns = frozenset(
        active_facts.external_torch_namespaces or _DEFAULT_FACTS.external_torch_namespaces
    )
    if portal_key.startswith(("torch_op:", "torch_op_meta:")):
        ns, sep, _ = portal_key.split(":", 1)[1].partition("::")
        return (ns if sep else "") not in ext_torch_ns
    if portal_key.startswith(("portal:", "so_sym:")):
        target, _, qual = portal_key[7:].partition(":")
        if portal_key.startswith("portal:") and target == "torch_classes":
            ns, sep, _ = qual.partition(".")
            return (ns if sep else "") not in ext_torch_ns
        return not _is_proven_external_lib_or_module(
            posixpath.basename(target), target, active_facts
        )
    if portal_key.startswith(("cuda_kernel:", "cuda_kernel_meta:")):
        kern = portal_key.split(":", 1)[1]
        if "tensorrt_llm" in kern or "trtllm" in kern or "fastertransformer" in kern:
            return True
        ext_kern_pfxs = tuple(
            p
            for p in active_facts.std_or_framework_mangled_prefixes
            if p not in ("_ZSt", "_ZNSt", "_ZNKSt")
        )
        return not (
            kern.startswith(ext_kern_pfxs)
            or bool(_NCCL_KERNEL_RE.search(kern))
            or any(
                kern.startswith(f"{ns}::") for ns in active_facts.external_namespaces if ns != "std"
            )
        )
    return True


def split_stage(test: str) -> tuple[str, str]:
    stage, sep, nodeid = test.partition("/")
    return (stage, nodeid) if sep else ("", test)


def stage_family(stage: str) -> str:
    return _SPLIT_SUFFIX_RE.sub("", re.sub(r"(?:-cbts|-attempt-\d+)+$", "", stage))


def unwrap_unittest(nodeid: str) -> Optional[str]:
    m = _UNITTEST_WRAP_RE.search(nodeid)
    return m.group("inner") if m else None


def db_key(entry: str) -> Optional[str]:
    e = normalize_test_id(entry)
    return (
        f"test_unittests.py::test_unittests_v2[{e}]"
        if e.startswith("unittest/")
        else (None if " -k " in e else e)
    )


class TouchDB:
    """Read-only view over a merged `cbts_touchmap.sqlite`."""

    def __init__(
        self, conn: sqlite3.Connection, *, meta: Optional[Mapping[str, str]] = None
    ) -> None:
        self._conn = conn
        self._cache: dict[Any, Any] = {}
        if meta is not None:
            self._cache["_meta_all"] = {str(k): str(v) for k, v in meta.items()}
        with contextlib.suppress(sqlite3.Error):
            conn.execute("PRAGMA cache_size=-65536")
            conn.execute("PRAGMA temp_store=MEMORY")
            conn.execute("PRAGMA mmap_size=268435456")

    @classmethod
    def open(cls, sqlite_path: Path | str) -> "TouchDB":
        """Open the DB read-only (`mode=ro`) and verify the compact schema."""
        path = Path(sqlite_path).resolve()
        conn: Optional[sqlite3.Connection] = None
        try:
            conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
            cols = {
                tbl: {row[1] for row in conn.execute(f"PRAGMA table_info({tbl})")}
                for tbl in ("touch", "touch_rows", "test_case_meta")
            }
            metadata = dict(conn.execute("SELECT key, value FROM meta"))
        except sqlite3.Error as exc:
            if conn is not None:
                conn.close()
            raise ValueError(f"{path}: unable to read compact touch database: {exc}") from exc
        if (
            not {"case_stage_id", "symbol_id"} <= cols["touch"]
            or not {"test", "file", "qualname", "stage"} <= cols["touch_rows"]
            or not {"test", "stage", "outcome", "tainted"} <= cols["test_case_meta"]
            or metadata.get("schema_version") not in _SCHEMA_VERSIONS
            or metadata.get("storage_schema") != _STORAGE_SCHEMA
        ):
            conn.close()
            raise ValueError(
                f"unexpected compact touch schema, touch_columns={sorted(cols['touch'])}, "
                f"row_columns={sorted(cols['touch_rows'])}, test_meta_columns={sorted(cols['test_case_meta'])}, "
                f"schema_version={metadata.get('schema_version')}, storage_schema={metadata.get('storage_schema')}"
            )
        return cls(conn, meta=metadata)

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "TouchDB":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def meta(self, key: str, default: Optional[str] = None) -> Optional[str]:
        if "_meta_all" not in self._cache:
            rows: dict[str, str] = {}
            with contextlib.suppress(sqlite3.OperationalError):
                rows = {
                    str(k): str(v) for k, v in self._conn.execute("SELECT key, value FROM meta")
                }
            self._cache["_meta_all"] = rows
        return self._cache["_meta_all"].get(key, default)

    def _meta_frozenset(self, meta_key: str) -> frozenset[str]:
        if meta_key not in self._cache:
            raw = (self.meta(meta_key) or "").strip()
            vals: frozenset[str] = frozenset()
            if raw:
                with contextlib.suppress(ValueError, TypeError):
                    parsed = json.loads(raw)
                    if isinstance(parsed, list) and all(isinstance(x, str) for x in parsed):
                        vals = frozenset(x for x in parsed if x)
            self._cache[meta_key] = vals
        return self._cache[meta_key]

    def _query_tests(self, body_sql: str, params: tuple[object, ...] = ()) -> set[str]:
        return {
            str(r[0])
            for r in self._conn.execute(f"SELECT DISTINCT {_QUALIFIED_TEST_SQL} {body_sql}", params)
        }

    def _cached_tests(self, key: object, where: str, params: tuple[object, ...]) -> frozenset[str]:
        if key not in self._cache:
            self._cache[key] = frozenset(
                self._query_tests(f"{_TOUCH_JOIN_SQL} WHERE {where}", params)
            )
        return self._cache[key]

    def schema_version(self) -> Optional[str]:
        return self.meta("schema_version")

    def collection_commit(self) -> Optional[str]:
        if any(
            self.meta(k) == "1"
            for k in ("spool_only", "diagnostic_only", "cbts_provenance_conflict")
        ):
            return None
        return self.meta("commit") or self.meta("collection_commit")

    def toolchain_facts(self) -> Optional[ToolchainFacts]:
        """Deserialized `ToolchainFacts` from `native_toolchain_facts_json`, or `None`."""
        if "toolchain_facts" not in self._cache:
            facts: Optional[ToolchainFacts] = None
            if raw := self.meta("native_toolchain_facts_json"):
                with contextlib.suppress(ValueError):
                    if isinstance(parsed := json.loads(raw), dict):
                        facts = ToolchainFacts.from_dict(parsed)
            self._cache["toolchain_facts"] = facts
        return self._cache["toolchain_facts"]

    def tests_touching_file(self, file: str) -> set[str]:
        return set(
            self._cached_tests(
                ("file_tests", file),
                "file.path=? AND symbol.qualname NOT IN (?, '<native_report_only>') AND case_stage.test!=''",
                (file, NATIVE_META_TOUCH_QUALNAME),
            )
        )

    def tests_touching_file_for_retention(self, file: str) -> set[str]:
        return set(
            self._cached_tests(
                ("file_ret_tests", file),
                "file.path=? AND symbol.qualname != '<native_report_only>' AND case_stage.test!=''",
                (file,),
            )
        )

    def tests_touching_func(self, file: str, qualname: str) -> set[str]:
        return set(
            self._cached_tests(
                ("func_tests", file, qualname),
                "file.path=? AND symbol.qualname=? AND case_stage.test!=''",
                (file, qualname),
            )
        )

    def file_has_touch_rows(self, file: str) -> bool:
        if ("file_tests", file) in self._cache:
            return bool(self._cache[("file_tests", file)])
        ck = ("file_has_rows", file)
        if ck not in self._cache:
            sql = (
                "SELECT 1 FROM file JOIN symbol ON symbol.file_id=file.id "
                "JOIN touch ON touch.symbol_id=symbol.id JOIN case_stage ON case_stage.id=touch.case_stage_id "
                "WHERE file.path=? AND symbol.qualname NOT IN (?, "
                "'<native_report_only>') AND case_stage.test!='' LIMIT 1"
            )
            self._cache[ck] = (
                self._conn.execute(sql, (file, NATIVE_META_TOUCH_QUALNAME)).fetchone() is not None
            )
        return bool(self._cache[ck])

    def _ensure_case_py_caps(self, cap: int = _MIN_FUNCS) -> dict[str, int]:
        req_cap = max(_MIN_FUNCS, cap, 1)
        if "per_test_footprint" in self._cache:
            return self._cache["per_test_footprint"]
        if "case_py_caps" not in self._cache or self._cache.get("case_py_cap_limit", 0) < req_cap:
            caps = {
                str(qtest): int(py_cap)
                for qtest, py_cap in self._conn.execute(
                    f"{_NON_PY_CTE_SQL}per_case AS ("
                    f"SELECT {_QUALIFIED_TEST_SQL} AS qtest, case_stage.id AS cs_id, "
                    "(SELECT COUNT(*) FROM (SELECT 1 FROM touch tc WHERE tc.case_stage_id = case_stage.id "
                    "AND tc.symbol_id NOT IN (SELECT id FROM non_py) LIMIT ?)) AS py_cap "
                    "FROM case_stage JOIN stage ON stage.id = case_stage.stage_id WHERE case_stage.test != '') "
                    "SELECT qtest, py_cap FROM per_case WHERE py_cap > 0 OR EXISTS ("
                    "SELECT 1 FROM touch tc WHERE tc.case_stage_id = per_case.cs_id)",
                    (
                        NATIVE_PORTAL_SENTINEL,
                        NATIVE_TOUCH_QUALNAME,
                        NATIVE_META_TOUCH_QUALNAME,
                        req_cap,
                    ),
                )
            }
            self._cache["case_py_caps"] = caps
            self._cache["case_py_cap_limit"] = req_cap
            self._cache["known_tests"] = frozenset(caps)
        return self._cache["case_py_caps"]

    def _known_tests_frozen(self) -> frozenset[str]:
        if "known_tests" not in self._cache:
            self._ensure_case_py_caps(_MIN_FUNCS)
        return self._cache["known_tests"]

    def known_tests(self) -> set[str]:
        return set(self._known_tests_frozen())

    def per_test_footprint(self) -> dict[str, int]:
        if "per_test_footprint" not in self._cache:
            fp = {
                str(r[0]): int(r[1])
                for r in self._conn.execute(
                    f"{_NON_PY_CTE_SQL}"
                    "tot AS (SELECT case_stage_id, COUNT(*) AS n FROM touch GROUP BY case_stage_id), "
                    "nat AS (SELECT tc.case_stage_id, COUNT(*) AS n "
                    "FROM non_py CROSS JOIN touch tc ON tc.symbol_id = non_py.id GROUP BY tc.case_stage_id) "
                    f"SELECT {_QUALIFIED_TEST_SQL}, tot.n - COALESCE(nat.n, 0) "
                    "FROM tot JOIN case_stage ON case_stage.id = tot.case_stage_id "
                    "JOIN stage ON stage.id = case_stage.stage_id "
                    "LEFT JOIN nat ON nat.case_stage_id = case_stage.id WHERE case_stage.test != ''",
                    (NATIVE_PORTAL_SENTINEL, NATIVE_TOUCH_QUALNAME, NATIVE_META_TOUCH_QUALNAME),
                )
            }
            self._cache["per_test_footprint"] = fp
            self._cache["known_tests"] = frozenset(fp)
        return dict(self._cache["per_test_footprint"])

    def instrumented_stages(self) -> set[str]:
        if "instrumented_stages" not in self._cache:
            self._cache["instrumented_stages"] = frozenset(
                st for st, _ in map(split_stage, self._known_tests_frozen()) if st
            )
        return set(self._cache["instrumented_stages"])

    def _group_known(self, cache_key: str, key_fn: Callable[[str], str]) -> dict[str, set[str]]:
        if cache_key not in self._cache:
            tmp: dict[str, set[str]] = {}
            for test in self._known_tests_frozen():
                stage, nodeid = split_stage(test)
                if stage:
                    tmp.setdefault(key_fn(stage), set()).add(nodeid)
            self._cache[cache_key] = {k: frozenset(v) for k, v in tmp.items()}
        return {k: set(v) for k, v in self._cache[cache_key].items()}

    def known_by_stage(self) -> dict[str, set[str]]:
        return self._group_known("known_by_stage", lambda s: s)

    def known_by_family(self) -> dict[str, set[str]]:
        return self._group_known("known_by_family", stage_family)

    def files_touched_by(self, test: str) -> list[tuple[str, str]]:
        stage, nodeid = split_stage(test)
        where = "case_stage.test=?" + (" AND stage.name=?" if stage else "")
        params = (nodeid, stage) if stage else (nodeid,)
        sql = f"SELECT file.path, symbol.qualname {_TOUCH_JOIN_SQL} WHERE {where}"
        return [(r[0], r[1]) for r in self._conn.execute(sql, params)]

    def incomplete_capture_tests(self) -> set[str]:
        if "incomplete_capture_tests" not in self._cache:
            ph = ",".join("?" for _ in _NATIVE_ONLY_DRAIN_TAINT_REASONS)
            flagged = self._query_tests(
                "FROM case_stage JOIN stage ON stage.id=case_stage.stage_id WHERE case_stage.test != '' AND ("
                f"EXISTS (SELECT 1 FROM taint WHERE taint.case_stage_id=case_stage.id AND taint.reason NOT IN ({ph})) "
                "OR EXISTS (SELECT 1 FROM taint JOIN case_stage AS empty_cs ON empty_cs.id=taint.case_stage_id "
                f"WHERE empty_cs.stage_id=case_stage.stage_id AND empty_cs.test='' AND taint.reason NOT IN ({ph})) "
                "OR case_stage.id NOT IN ("
                "SELECT case_stage_id FROM test_result GROUP BY case_stage_id "
                "HAVING MAX(CASE WHEN outcome='passed' THEN 1 ELSE 0 END)=1 "
                "AND MAX(CASE WHEN outcome NOT IN ('', 'passed', 'skipped') THEN 1 ELSE 0 END)=0))",
                (*_NATIVE_ONLY_DRAIN_TAINT_REASONS, *_NATIVE_ONLY_DRAIN_TAINT_REASONS),
            )
            self._cache["incomplete_capture_tests"] = frozenset(
                flagged & self._known_tests_frozen()
            )
        return set(self._cache["incomplete_capture_tests"])

    def untrusted_tests(
        self,
        worker_file: str,
        launch_markers: tuple[tuple[str, str], ...],
        min_funcs: int,
        untrusted_stage_markers: tuple[str, ...] = (),
    ) -> set[str]:
        drove = set().union(
            *(
                self._cached_tests(
                    ("launch_tests", f, q),
                    "file.path=? AND symbol.qualname LIKE ? AND case_stage.test!=''",
                    (f, f"%{q}%"),
                )
                for f, q in launch_markers
            )
        )
        tiny = (
            {t for t, c in self._ensure_case_py_caps(min_funcs).items() if c < min_funcs}
            if min_funcs > 0
            else set()
        )
        on_untrusted = (
            {
                t
                for t in self._known_tests_frozen()
                if any(m in split_stage(t)[0] for m in untrusted_stage_markers)
            }
            if untrusted_stage_markers
            else set()
        )
        return (
            (drove - self.tests_touching_file(worker_file))
            | tiny
            | on_untrusted
            | self.incomplete_capture_tests()
        )

    def has_native_file_v1(self) -> bool:
        return (
            self.meta("native_schema") == NATIVE_SCHEMA_VERSION
            and self.meta("spool_only") != "1"
            and self.meta("diagnostic_only") != "1"
            and self.meta("cbts_provenance_conflict") != "1"
            and self.meta("native_verified_stages_json") is not None
            and self.meta("native_dlopen_files_json") is not None
            and bool(self.native_host_archs())
            and (
                self.meta("native_stage_archs_json") is not None
                or len(self.native_host_archs()) <= 1
            )
        )

    def has_driver_wrapper_hook(self) -> bool:
        return self.meta("native_cuda_dlsym_hook") == "1"

    def native_host_archs(self) -> frozenset[str]:
        return self._meta_frozenset("native_host_archs_json")

    def native_covered_stages(
        self, groovy_stages: Optional[Mapping[str, object]] = None
    ) -> frozenset[str]:
        if "native_covered_stages" not in self._cache:
            res: frozenset[str] = frozenset()
            if (
                not any(
                    self.meta(k) == "1"
                    for k in ("spool_only", "diagnostic_only", "cbts_provenance_conflict")
                )
                and (raw_ver := self.meta("native_verified_stages_json")) is not None
            ):
                tainted_canons = {
                    re.sub(r"(?:-cbts|-attempt-\d+)+$", "", sn)
                    for _, sn in _query_tainted_native_stages(self._conn)
                    if sn
                }
                raw_elig = frozenset(
                    s
                    for _, s in query_untainted_native_stages(self._conn)
                    if re.sub(r"(?:-cbts|-attempt-\d+)+$", "", s) not in tainted_canons
                )
                with contextlib.suppress(ValueError):
                    if isinstance(parsed := json.loads(raw_ver), list):
                        res = raw_elig & frozenset(str(x) for x in parsed if isinstance(x, str))
            self._cache["native_covered_stages"] = res
        cov: frozenset[str] = self._cache["native_covered_stages"]
        host_archs = self.native_host_archs()
        if not host_archs:
            return frozenset()
        if groovy_stages is None or not cov:
            return cov
        raw_sa = self.meta("native_stage_archs_json")
        if raw_sa is not None:
            try:
                psa = json.loads(raw_sa)
            except ValueError:
                return frozenset()
            if not isinstance(psa, dict) or not psa:
                return frozenset()
            rec_a = {str(k): str(v) for k, v in psa.items() if isinstance(v, str) and v}

            def _groovy_ok(sn: str, ra_v: str) -> bool:
                st_o = groovy_stages.get(sn) or groovy_stages.get(sn.removesuffix("-cbts"))
                return (
                    True
                    if (st_o is None or not getattr(st_o, "cpu_arch", ""))
                    else (infer_stage_host_arch(sn, groovy_stages) == ra_v)
                )

            return frozenset(
                st
                for st in cov
                if (
                    ra := rec_a.get(st)
                    or rec_a.get(st.removesuffix("-cbts"))
                    or rec_a.get(f"{st}-cbts")
                )
                and ra in host_archs
                and _groovy_ok(st, ra)
            )
        if len(host_archs) > 1:
            return frozenset()
        return frozenset(
            st
            for st in cov
            if (na := infer_stage_host_arch(st, None))
            and na in host_archs
            and na == infer_stage_host_arch(st, groovy_stages)
        )

    def native_covered_stage_families(
        self, groovy_stages: Optional[Mapping[str, object]] = None
    ) -> frozenset[str]:
        cov = self.native_covered_stages(groovy_stages=groovy_stages)
        if "obs_stages" not in self._cache:
            proc_st = {
                str(r[0])
                for r in self._conn.execute(
                    "SELECT DISTINCT s.name FROM process p JOIN stage s ON s.id=p.stage_id WHERE s.name!=''"
                )
            }
            self._cache["obs_stages"] = (
                frozenset(sn for _, sn in _query_tainted_native_stages(self._conn) if sn) | proc_st
            )
        blind = {
            stage_family(st)
            for st in (self.instrumented_stages() | self._cache["obs_stages"])
            if st not in cov
        }
        base: frozenset[str] = frozenset(map(stage_family, cov)) - blind
        if groovy_stages is None:
            return base
        pairs = [
            (s, s.removesuffix("-cbts"))
            for raw in groovy_stages
            if (s := str(raw))
            and "_Nodes" not in s
            and not s.startswith(ALWAYS_RUN_STAGE_PREFIX)
            and not any(m in s for m in _UNTRUSTED_STAGE_MARKERS)
        ]
        missing = {stage_family(ns) for s, ns in pairs if ns not in cov and s not in cov}
        return (base & {stage_family(ns) for _, ns in pairs}) - missing

    def native_unresolved_portal_cases(self) -> tuple[frozenset[str], frozenset[str]]:
        if "unresolved_portals" not in self._cache:
            facts = self.toolchain_facts()
            sids = [
                int(sid)
                for sid, qual in self._conn.execute(
                    "SELECT s.id, s.qualname FROM symbol s JOIN file f ON f.id=s.file_id WHERE f.path=?",
                    (NATIVE_PORTAL_SENTINEL,),
                )
                if _is_potentially_in_repo_portal(str(qual), facts)
            ]
            rows = self._conn.execute(
                "SELECT DISTINCT stage.name, case_stage.test FROM touch "
                "JOIN case_stage ON case_stage.id=touch.case_stage_id "
                "JOIN stage ON stage.id=case_stage.stage_id "
                "WHERE touch.symbol_id IN (SELECT value FROM json_each(?)) "
                "UNION SELECT stage.name, case_stage.test FROM taint "
                "JOIN case_stage ON case_stage.id=taint.case_stage_id "
                "JOIN stage ON stage.id=case_stage.stage_id WHERE taint.reason='native_cuda_graph_loss'",
                (json.dumps(sids),),
            ).fetchall()
            pairs = [(str(sn), str(tc)) for sn, tc in rows]
            self._cache["unresolved_portals"] = (
                frozenset(f"{sn}/{tc}" if sn else tc for sn, tc in pairs if tc != ""),
                frozenset(sn for sn, tc in pairs if tc == "" and sn),
            )
        return self._cache["unresolved_portals"]

    def native_collection_time_stages(
        self, files: Optional[Iterable[str]] = None
    ) -> frozenset[str]:
        _, empty_unresolved = self.native_unresolved_portal_cases()
        if files is None:
            snames = (s for _, s in query_native_touch_stages(self._conn, only_empty_test=True))
            return frozenset(snames) | empty_unresolved
        if not (target_files := sorted({canon(f) for f in files if isinstance(f, str) and f})):
            return frozenset()
        rows = self._conn.execute(
            f"SELECT DISTINCT stage.name {_TOUCH_JOIN_SQL} "
            "WHERE case_stage.test='' AND stage.name!='' AND symbol.qualname IN (?, ?) "
            "AND file.path IN (SELECT value FROM json_each(?))",
            (NATIVE_TOUCH_QUALNAME, NATIVE_META_TOUCH_QUALNAME, json.dumps(target_files)),
        )
        return frozenset(str(r[0]) for r in rows) | empty_unresolved

    def has_valid_native_veto_meta(self) -> bool:
        return self.has_native_file_v1() or (
            self.meta("diagnostic_only") != "1"
            and self.meta("native_schema") is None
            and self.collection_commit() is not None
            and (
                self.meta("native_dlopen_files_json") is not None
                or self.meta("native_unverified_gen_archs_json") is not None
            )
        )

    def known_native_files(self) -> frozenset[str]:
        return self._meta_frozenset("native_known_files_json")

    def native_dlopen_initializer_files(self) -> frozenset[str]:
        return self._meta_frozenset("native_dlopen_files_json")

    def native_unverified_gen_archs(self) -> frozenset[str]:
        return self._meta_frozenset("native_unverified_gen_archs_json")

    def native_weak_hook_symbols(self) -> frozenset[str]:
        return self._meta_frozenset("native_weak_hooks_json")

    def mv2_family_files(self, family: str) -> tuple[str, ...]:
        if "native_mv2_files" not in self._cache:
            raw = json.loads(self.meta("native_mv2_files_json") or "{}")
            self._cache["native_mv2_files"] = {k: tuple(v) for k, v in raw.items()}
        return self._cache["native_mv2_files"].get(family, ())

    def tests_touching_mv2_family(self, family: str) -> set[str]:
        return set().union(*(self.tests_touching_file(fp) for fp in self.mv2_family_files(family)))
