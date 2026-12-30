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
"""Compact, hierarchically mergeable SQLite storage for CBTS coverage."""

from __future__ import annotations

import hashlib
import os
import re
import sqlite3
from collections.abc import Iterable, Mapping, Set
from pathlib import Path
from typing import Optional

SCHEMA_VERSION = "6"
SUPPORTED_SCHEMA_VERSIONS = ("5", "6")
STORAGE_SCHEMA = "compact-v1"
_REDUCED_META_KEYS = frozenset(
    (
        "tests files functions native_schema spool_only diagnostic_only "
        "cbts_reduced cbts_provenance_conflict commit"
    ).split()
)

_CANON_RE = re.compile(r"(?:^|/)(tensorrt_llm/.*)$")
_INSTALLED_RE = re.compile(r"(?:^|/)(?:site-packages|dist-packages)/(tensorrt_llm/.*)$")
_REQUIRED_COLUMNS = {
    "stage": {"id", "name"},
    "case_stage": {"id", "test", "stage_id"},
    "file": {"id", "path"},
    "symbol": {"id", "file_id", "qualname"},
    "process": {"id", "uid", "stage_id"},
    "touch": {"case_stage_id", "symbol_id"},
    "test_result": {
        "process_id",
        "case_stage_id",
        "outcome",
    },
    "taint": {"process_id", "case_stage_id", "kind", "reason"},
    "process_diagnostic": {"process_id", "key", "value"},
    "meta": {"key", "value"},
    "touch_rows": {"test", "file", "qualname", "stage"},
    "taint_rows": {"process", "test", "stage", "kind", "reason"},
    "process_diagnostic_rows": {"process", "stage", "key", "value"},
    "test_case_meta": {
        "test",
        "stage",
        "outcome",
        "tainted",
    },
}


def canonicalize_path(path: str, repository_root: Optional[str] = None) -> str:
    """Collapse a checkout or installed-package path to its repository-relative form."""
    if not os.path.isabs(path):
        return path
    absolute = os.path.realpath(path)
    match = _INSTALLED_RE.search(absolute)
    if match:
        return match.group(1)
    if repository_root:
        root = os.path.realpath(repository_root).rstrip("/") + "/"
        if absolute.startswith(root):
            return absolute[len(root) :]
    match = _CANON_RE.search(absolute)
    return match.group(1) if match else absolute


def _bare_test_id(test: str, stage: str) -> str:
    prefix = f"{stage}/"
    return test[len(prefix) :] if stage and test.startswith(prefix) else test


def database_sha1(path: str | os.PathLike[str]) -> str:
    """Hash a SQLite database in bounded O(1) memory."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha1").hexdigest()


def read_only_uri(path: str | os.PathLike[str]) -> str:
    """Return a SQLite URI that cannot create or mutate ``path``."""
    return f"{Path(path).resolve().as_uri()}?mode=ro"


def _configure_writer(connection: sqlite3.Connection) -> None:
    connection.execute("PRAGMA journal_mode=OFF")
    connection.execute("PRAGMA synchronous=OFF")
    connection.execute("PRAGMA foreign_keys=ON")
    connection.execute("PRAGMA temp_store=FILE")


def _create_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE stage (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL UNIQUE
        );
        CREATE TABLE case_stage (
            id INTEGER PRIMARY KEY,
            test TEXT NOT NULL,
            stage_id INTEGER NOT NULL REFERENCES stage(id),
            UNIQUE(test, stage_id)
        );
        CREATE TABLE file (
            id INTEGER PRIMARY KEY,
            path TEXT NOT NULL UNIQUE
        );
        CREATE TABLE symbol (
            id INTEGER PRIMARY KEY,
            file_id INTEGER NOT NULL REFERENCES file(id),
            qualname TEXT NOT NULL,
            UNIQUE(file_id, qualname)
        );
        CREATE TABLE process (
            id INTEGER PRIMARY KEY,
            uid TEXT NOT NULL,
            stage_id INTEGER NOT NULL REFERENCES stage(id),
            UNIQUE(uid, stage_id)
        );
        CREATE TABLE touch (
            case_stage_id INTEGER NOT NULL REFERENCES case_stage(id),
            symbol_id INTEGER NOT NULL REFERENCES symbol(id),
            PRIMARY KEY(case_stage_id, symbol_id)
        ) WITHOUT ROWID;
        CREATE TABLE test_result (
            process_id INTEGER NOT NULL REFERENCES process(id),
            case_stage_id INTEGER NOT NULL REFERENCES case_stage(id),
            outcome TEXT NOT NULL,
            PRIMARY KEY(process_id, case_stage_id, outcome)
        ) WITHOUT ROWID;
        -- kind says which half of the data is in doubt: 'attribution' means the rows
        -- present here may belong to another test, 'incomplete' means the rows present
        -- are right but some are missing. One event usually produces both, against
        -- different tests.
        CREATE TABLE taint (
            process_id INTEGER NOT NULL REFERENCES process(id),
            case_stage_id INTEGER NOT NULL REFERENCES case_stage(id),
            kind TEXT NOT NULL,
            reason TEXT NOT NULL,
            PRIMARY KEY(process_id, case_stage_id, kind, reason)
        ) WITHOUT ROWID;
        -- Diagnostic only: arbitrary facts recorded about a process, from whatever source
        -- (currently a subscriber's own cmdline and inherited pytest case, sent at
        -- subscribe time -- see ``ContextServer.diagnostics``). Open-ended by design: a
        -- new fact is a new (process_id, key) row, never a schema change. No row feeds a
        -- selection decision; a process with none known is not a correctness gap.
        CREATE TABLE process_diagnostic (
            process_id INTEGER NOT NULL REFERENCES process(id),
            key TEXT NOT NULL,
            value TEXT NOT NULL,
            PRIMARY KEY(process_id, key)
        ) WITHOUT ROWID;
        CREATE TABLE meta (
            key TEXT PRIMARY KEY,
            value TEXT
        );

        CREATE VIEW touch_rows AS
        SELECT CASE
                   WHEN case_stage.test = '' THEN ''
                   WHEN stage.name = '' THEN case_stage.test
                   ELSE stage.name || '/' || case_stage.test
               END AS test,
               file.path AS file,
               symbol.qualname AS qualname,
               stage.name AS stage
        FROM touch
        JOIN case_stage ON case_stage.id = touch.case_stage_id
        JOIN stage ON stage.id = case_stage.stage_id
        JOIN symbol ON symbol.id = touch.symbol_id
        JOIN file ON file.id = symbol.file_id;

        CREATE VIEW taint_rows AS
        SELECT process.uid AS process,
               CASE
                   WHEN case_stage.test = '' THEN ''
                   WHEN stage.name = '' THEN case_stage.test
                   ELSE stage.name || '/' || case_stage.test
               END AS test,
               stage.name AS stage,
               taint.kind AS kind,
               taint.reason AS reason
        FROM taint
        JOIN process ON process.id = taint.process_id
        JOIN case_stage ON case_stage.id = taint.case_stage_id
        JOIN stage ON stage.id = case_stage.stage_id;

        -- Long format (one row per fact): join on ``process`` to pair a taint_rows row
        -- with whatever diagnostics its process has, e.g. ``SELECT t.*, d.key, d.value
        -- FROM taint_rows t JOIN process_diagnostic_rows d ON d.process = t.process``.
        CREATE VIEW process_diagnostic_rows AS
        SELECT process.uid AS process,
               stage.name AS stage,
               process_diagnostic.key AS key,
               process_diagnostic.value AS value
        FROM process_diagnostic
        JOIN process ON process.id = process_diagnostic.process_id
        JOIN stage ON stage.id = process.stage_id;

        CREATE VIEW test_case_meta AS
        WITH per_process AS (
            SELECT process_id,
                   case_stage_id,
                   SUM(CASE WHEN outcome != '' THEN 1 ELSE 0 END) AS outcome_count,
                   MAX(CASE WHEN outcome = 'passed' THEN 1 ELSE 0 END) AS has_passed,
                   MAX(CASE WHEN outcome NOT IN ('', 'passed', 'skipped') THEN 1 ELSE 0 END)
                       AS has_failure
            FROM test_result
            GROUP BY process_id, case_stage_id
        ),
        result_summary AS (
            SELECT case_stage_id,
                   SUM(outcome_count) AS outcome_count,
                   MAX(has_passed) AS has_passed,
                   MAX(has_failure) AS has_failure
            FROM per_process
            GROUP BY case_stage_id
        ),
        taint_summary AS (
            SELECT case_stage_id, COUNT(*) AS taint_rows
            FROM taint
            GROUP BY case_stage_id
        ),
        -- A taint on the empty context is stage-scoped: whoever recorded it could not
        -- say which tests it covers, so it covers all of them.
        session_taint AS (
            SELECT DISTINCT case_stage.stage_id AS stage_id
            FROM taint
            JOIN case_stage ON case_stage.id = taint.case_stage_id
            WHERE case_stage.test = ''
        )
        SELECT CASE
                   WHEN case_stage.test = '' THEN ''
                   WHEN stage.name = '' THEN case_stage.test
                   ELSE stage.name || '/' || case_stage.test
               END AS test,
               stage.name AS stage,
               CASE
                   WHEN COALESCE(result_summary.outcome_count, 0) = 0 THEN NULL
                   WHEN result_summary.has_failure != 0 OR result_summary.has_passed = 0
                       THEN 'incomplete'
                   ELSE 'passed'
               END AS outcome,
               CASE
                   WHEN COALESCE(taint_summary.taint_rows, 0) > 0 THEN 1
                   WHEN session_taint.stage_id IS NOT NULL THEN 1
                   ELSE 0
               END AS tainted
        FROM case_stage
        JOIN stage ON stage.id = case_stage.stage_id
        LEFT JOIN result_summary ON result_summary.case_stage_id = case_stage.id
        LEFT JOIN taint_summary ON taint_summary.case_stage_id = case_stage.id
        LEFT JOIN session_taint ON session_taint.stage_id = case_stage.stage_id;
        """
    )
    connection.executemany(
        "INSERT INTO meta(key, value) VALUES (?, ?)",
        (("schema_version", SCHEMA_VERSION), ("storage_schema", STORAGE_SCHEMA)),
    )


def create_query_indexes(connection: sqlite3.Connection) -> None:
    """Create the reverse indexes used by reports and coverage selection."""
    connection.executescript(
        """
        CREATE INDEX IF NOT EXISTS ix_case_test ON case_stage(test);
        CREATE INDEX IF NOT EXISTS ix_case_stage ON case_stage(stage_id, id);
        CREATE INDEX IF NOT EXISTS ix_touch_symbol ON touch(symbol_id, case_stage_id);
        CREATE INDEX IF NOT EXISTS ix_test_result_case
            ON test_result(case_stage_id, process_id);
        ANALYZE main;
        """
    )


def _new_database(path: str | os.PathLike[str]) -> sqlite3.Connection:
    output_path = Path(path)
    if output_path.exists():
        output_path.unlink()
    connection = sqlite3.connect(output_path.resolve().as_uri(), uri=True)
    _configure_writer(connection)
    _create_schema(connection)
    return connection


def _table_columns(connection: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}


def validate_database(path: str | os.PathLike[str]) -> None:
    """Raise ``ValueError`` unless ``path`` is a compact CBTS database."""
    database_path = Path(path).resolve()
    try:
        connection = sqlite3.connect(read_only_uri(database_path), uri=True)
    except sqlite3.Error as exc:
        raise ValueError(f"{database_path}: unable to open compact CBTS database: {exc}") from exc

    try:
        for table, required in _REQUIRED_COLUMNS.items():
            missing = required - _table_columns(connection, table)
            if missing:
                raise ValueError(f"{database_path}: {table} is missing columns: {sorted(missing)}")
        metadata = dict(connection.execute("SELECT key, value FROM meta"))
        if metadata.get("schema_version") not in SUPPORTED_SCHEMA_VERSIONS:
            raise ValueError(
                f"{database_path}: expected schema {SCHEMA_VERSION}, "
                f"found {metadata.get('schema_version')}"
            )
        if metadata.get("storage_schema") != STORAGE_SCHEMA:
            raise ValueError(
                f"{database_path}: expected storage {STORAGE_SCHEMA}, "
                f"found {metadata.get('storage_schema')}"
            )
    except sqlite3.Error as exc:
        raise ValueError(f"{database_path}: unable to read compact CBTS database: {exc}") from exc
    finally:
        connection.close()


def write_leaf_database(
    path: str | os.PathLike[str],
    *,
    stage: str,
    process_uid: str,
    touches: Mapping[str, Set[tuple[str, str]]],
    outcomes: Mapping[str, str],
    taints: Iterable[tuple[str, str, str, str]] = (),
    diagnostics: Optional[Mapping[str, Mapping[str, str]]] = None,
    repository_root: Optional[str] = None,
) -> None:
    """Write one process snapshot in the same compact schema used by aggregates.

    ``taints`` is ``(process_uid, test, kind, reason)`` for coverage nobody can vouch for. The
    named process is usually this one, but a process that watches others records theirs too.
    ``diagnostics`` is ``process_uid -> {key: value}``, arbitrary and diagnostic only -- see
    ``ContextServer.diagnostics``.
    """
    diagnostics = diagnostics or {}
    connection = _new_database(path)
    try:
        stage_id = connection.execute("INSERT INTO stage(name) VALUES (?)", (stage,)).lastrowid
        process_id = connection.execute(
            "INSERT INTO process(uid, stage_id) VALUES (?, ?)", (process_uid, stage_id)
        ).lastrowid

        taint_records = sorted(
            {(str(uid), str(test), str(kind), str(reason)) for uid, test, kind, reason in taints}
        )
        source_tests = set(touches) | set(outcomes)
        source_tests |= {test for _uid, test, _kind, _reason in taint_records}
        bare_tests = {test: _bare_test_id(test, stage) for test in source_tests}
        tests = sorted(set(bare_tests.values()))
        connection.executemany(
            "INSERT INTO case_stage(test, stage_id) VALUES (?, ?)",
            ((test, stage_id) for test in tests),
        )
        case_ids = dict(connection.execute("SELECT test, id FROM case_stage"))

        canonical_touches = {
            test: {
                (canonicalize_path(file, repository_root), qualname) for file, qualname in symbols
            }
            for test, symbols in touches.items()
        }
        symbol_keys = {symbol for symbols in canonical_touches.values() for symbol in symbols}
        files = sorted({file for file, _ in symbol_keys})
        connection.executemany("INSERT INTO file(path) VALUES (?)", ((file,) for file in files))
        file_ids = dict(connection.execute("SELECT path, id FROM file"))
        connection.executemany(
            "INSERT INTO symbol(file_id, qualname) VALUES (?, ?)",
            ((file_ids[file], qualname) for file, qualname in sorted(symbol_keys)),
        )
        symbol_ids = {
            (file, qualname): symbol_id
            for file, qualname, symbol_id in connection.execute(
                "SELECT file.path, symbol.qualname, symbol.id "
                "FROM symbol JOIN file ON file.id = symbol.file_id"
            )
        }

        other_uids = {uid for uid, _t, _k, _r in taint_records} | set(diagnostics)
        for uid in sorted(other_uids - {process_uid}):
            connection.execute(
                "INSERT OR IGNORE INTO process(uid, stage_id) VALUES (?, ?)", (uid, stage_id)
            )
        process_ids = dict(connection.execute("SELECT uid, id FROM process"))
        connection.executemany(
            "INSERT OR IGNORE INTO taint(process_id, case_stage_id, kind, reason) "
            "VALUES (?, ?, ?, ?)",
            (
                (process_ids[uid], case_ids[_bare_test_id(test, stage)], kind, reason)
                for uid, test, kind, reason in taint_records
            ),
        )
        connection.executemany(
            "INSERT OR IGNORE INTO process_diagnostic(process_id, key, value) VALUES (?, ?, ?)",
            (
                (process_ids[uid], key, value)
                for uid, facts in diagnostics.items()
                if uid in process_ids
                for key, value in facts.items()
            ),
        )

        connection.executemany(
            "INSERT OR IGNORE INTO touch(case_stage_id, symbol_id) VALUES (?, ?)",
            (
                (case_ids[_bare_test_id(test, stage)], symbol_ids[symbol])
                for test, symbols in canonical_touches.items()
                for symbol in symbols
            ),
        )
        connection.executemany(
            "INSERT OR IGNORE INTO test_result "
            "(process_id, case_stage_id, outcome) VALUES (?, ?, ?)",
            (
                (
                    process_id,
                    case_ids[_bare_test_id(test, stage)],
                    outcomes.get(test) or "",
                )
                for test in sorted(outcomes)
            ),
        )
        for diag_map in diagnostics.values():
            if diag_map.get("cbts_wheel_mismatch"):
                connection.execute(
                    "INSERT OR REPLACE INTO meta(key, value) VALUES ('cbts_provenance_conflict', '1')"
                )
                break
        connection.commit()
    finally:
        connection.close()


def _merge_attached(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        INSERT OR IGNORE INTO main.stage(name)
        SELECT name FROM source.stage;

        INSERT OR IGNORE INTO main.case_stage(test, stage_id)
        SELECT source_case.test, target_stage.id
        FROM source.case_stage AS source_case
        JOIN source.stage AS source_stage ON source_stage.id = source_case.stage_id
        JOIN main.stage AS target_stage ON target_stage.name = source_stage.name;

        INSERT OR IGNORE INTO main.file(path)
        SELECT path FROM source.file;

        INSERT OR IGNORE INTO main.symbol(file_id, qualname)
        SELECT target_file.id, source_symbol.qualname
        FROM source.symbol AS source_symbol
        JOIN source.file AS source_file ON source_file.id = source_symbol.file_id
        JOIN main.file AS target_file ON target_file.path = source_file.path;

        INSERT OR IGNORE INTO main.process(uid, stage_id)
        SELECT source_process.uid, target_stage.id
        FROM source.process AS source_process
        JOIN source.stage AS source_stage ON source_stage.id = source_process.stage_id
        JOIN main.stage AS target_stage ON target_stage.name = source_stage.name;

        WITH case_map(sid, did) AS (
            SELECT sc.id, tc.id FROM source.case_stage sc
            JOIN source.stage ss ON ss.id = sc.stage_id JOIN main.stage ts ON ts.name = ss.name
            JOIN main.case_stage tc ON tc.test = sc.test AND tc.stage_id = ts.id
        ), sym_map(sid, did) AS (
            SELECT ss.id, ts.id FROM source.symbol ss
            JOIN source.file sf ON sf.id = ss.file_id JOIN main.file tf ON tf.path = sf.path
            JOIN main.symbol ts ON ts.file_id = tf.id AND ts.qualname = ss.qualname
        )
        INSERT OR IGNORE INTO main.touch(case_stage_id, symbol_id)
        SELECT cm.did, sm.did FROM source.touch st
        JOIN case_map cm ON cm.sid = st.case_stage_id JOIN sym_map sm ON sm.sid = st.symbol_id;

        WITH proc_map(sid, did) AS (
            SELECT sp.id, tp.id FROM source.process sp
            JOIN source.stage ss ON ss.id = sp.stage_id JOIN main.stage ts ON ts.name = ss.name
            JOIN main.process tp ON tp.uid = sp.uid AND tp.stage_id = ts.id
        ), case_map(sid, did) AS (
            SELECT sc.id, tc.id FROM source.case_stage sc
            JOIN source.stage ss ON ss.id = sc.stage_id JOIN main.stage ts ON ts.name = ss.name
            JOIN main.case_stage tc ON tc.test = sc.test AND tc.stage_id = ts.id
        )
        INSERT OR IGNORE INTO main.test_result(process_id, case_stage_id, outcome)
        SELECT pm.did, cm.did, sr.outcome FROM source.test_result sr
        JOIN proc_map pm ON pm.sid = sr.process_id JOIN case_map cm ON cm.sid = sr.case_stage_id;

        WITH proc_map(sid, did) AS (
            SELECT sp.id, tp.id FROM source.process sp
            JOIN source.stage ss ON ss.id = sp.stage_id JOIN main.stage ts ON ts.name = ss.name
            JOIN main.process tp ON tp.uid = sp.uid AND tp.stage_id = ts.id
        ), case_map(sid, did) AS (
            SELECT sc.id, tc.id FROM source.case_stage sc
            JOIN source.stage ss ON ss.id = sc.stage_id JOIN main.stage ts ON ts.name = ss.name
            JOIN main.case_stage tc ON tc.test = sc.test AND tc.stage_id = ts.id
        )
        INSERT OR IGNORE INTO main.taint(process_id, case_stage_id, kind, reason)
        SELECT pm.did, cm.did, st.kind, st.reason FROM source.taint st
        JOIN proc_map pm ON pm.sid = st.process_id JOIN case_map cm ON cm.sid = st.case_stage_id;

        INSERT INTO main.process_diagnostic(process_id, key, value)
        SELECT tp.id, 'cbts_torch_failed', '1' FROM source.process sp
        JOIN source.stage ss ON ss.id = sp.stage_id
        JOIN main.stage ts ON ts.name = ss.name JOIN main.process tp ON tp.uid = sp.uid AND tp.stage_id = ts.id
        WHERE ss.name NOT LIKE 'CPU-%'
          AND sp.uid NOT LIKE '%/cbts_native_spool/%'
          AND (
              (
                  EXISTS (SELECT 1 FROM source.process_diagnostic st_i
                          WHERE st_i.process_id = sp.id AND st_i.key = 'cbts_torch_imported' AND st_i.value = '1')
                  AND NOT EXISTS (SELECT 1 FROM source.process_diagnostic st_p
                                  WHERE st_p.process_id = sp.id AND st_p.key = 'cbts_torch_probe' AND st_p.value = '1')
              )
              OR (
                  EXISTS (SELECT 1 FROM main.process_diagnostic mt_i
                          WHERE mt_i.process_id = tp.id AND mt_i.key = 'cbts_torch_imported' AND mt_i.value = '1')
                  AND NOT EXISTS (SELECT 1 FROM main.process_diagnostic mt_p
                                  WHERE mt_p.process_id = tp.id AND mt_p.key = 'cbts_torch_probe' AND mt_p.value = '1')
              )
              OR (
                  EXISTS (SELECT 1 FROM source.process_diagnostic sf
                          WHERE sf.process_id = sp.id AND sf.key = 'cbts_native_final' AND sf.value = '1')
                  AND EXISTS (SELECT 1 FROM main.process_diagnostic mf
                              WHERE mf.process_id = tp.id AND mf.key = 'cbts_native_final' AND mf.value = '1')
                  AND (
                      NOT (
                          EXISTS (SELECT 1 FROM source.process_diagnostic sv
                                  WHERE sv.process_id = sp.id AND sv.key = 'cbts_final_verdict')
                          OR EXISTS (
                              SELECT 1 FROM source.process_diagnostic si0
                              WHERE si0.process_id = sp.id AND si0.key = 'cbts_torch_imported' AND si0.value = '0'
                          )
                          OR (
                              EXISTS (SELECT 1 FROM source.process_diagnostic sp1
                                      WHERE sp1.process_id = sp.id AND sp1.key = 'cbts_torch_probe' AND sp1.value = '1')
                              AND EXISTS (SELECT 1 FROM source.process_diagnostic si1
                                          WHERE si1.process_id = sp.id AND si1.key = 'cbts_torch_imported')
                          )
                      )
                      OR NOT (
                          EXISTS (SELECT 1 FROM main.process_diagnostic mv
                                  WHERE mv.process_id = tp.id AND mv.key = 'cbts_final_verdict')
                          OR EXISTS (
                              SELECT 1 FROM main.process_diagnostic mi0
                              WHERE mi0.process_id = tp.id AND mi0.key = 'cbts_torch_imported' AND mi0.value = '0'
                          )
                          OR (
                              EXISTS (SELECT 1 FROM main.process_diagnostic mp1
                                      WHERE mp1.process_id = tp.id AND mp1.key = 'cbts_torch_probe' AND mp1.value = '1')
                              AND EXISTS (SELECT 1 FROM main.process_diagnostic mi1
                                          WHERE mi1.process_id = tp.id AND mi1.key = 'cbts_torch_imported')
                          )
                      )
                      OR NOT (
                          EXISTS (SELECT 1 FROM source.process_diagnostic scv
                                  WHERE scv.process_id = sp.id AND scv.key = 'cbts_final_verdict')
                          OR (
                              EXISTS (SELECT 1 FROM source.process_diagnostic scp
                                      WHERE scp.process_id = sp.id AND scp.key = 'cbts_cuda_probe' AND scp.value = '1')
                              AND EXISTS (SELECT 1 FROM source.process_diagnostic scd
                                          WHERE scd.process_id = sp.id AND scd.key = 'cbts_cuda_dlsym')
                          )
                      )
                      OR NOT (
                          EXISTS (SELECT 1 FROM main.process_diagnostic mcv
                                  WHERE mcv.process_id = tp.id AND mcv.key = 'cbts_final_verdict')
                          OR (
                              EXISTS (SELECT 1 FROM main.process_diagnostic mcp
                                      WHERE mcp.process_id = tp.id AND mcp.key = 'cbts_cuda_probe' AND mcp.value = '1')
                              AND EXISTS (SELECT 1 FROM main.process_diagnostic mcd
                                          WHERE mcd.process_id = tp.id AND mcd.key = 'cbts_cuda_dlsym')
                          )
                      )
                  )
              )
          )
        ON CONFLICT(process_id, key) DO UPDATE SET value = '1';

        DELETE FROM main.process_diagnostic
        WHERE key IN (
            'cbts_cuda_probe', 'cbts_cuda_dlsym', 'cbts_dlsym_hook',
            'cbts_torch_imported', 'cbts_torch_probe', 'cbts_final_verdict'
        )
          AND NOT (key IN ('cbts_cuda_probe', 'cbts_cuda_dlsym', 'cbts_dlsym_hook') AND value = '0')
          AND NOT (key = 'cbts_torch_imported' AND value = '1')
          AND NOT (
              key = 'cbts_torch_probe' AND value = '0'
              AND EXISTS (SELECT 1 FROM main.process_diagnostic mt0
                          WHERE mt0.process_id = main.process_diagnostic.process_id
                            AND mt0.key = 'cbts_torch_imported' AND mt0.value = '1')
          )
          AND NOT EXISTS (
              SELECT 1 FROM main.process_diagnostic md
              WHERE md.process_id = main.process_diagnostic.process_id
                AND md.key = 'cbts_native_final' AND md.value = '1'
          )
          AND process_id IN (
              SELECT tp.id FROM source.process_diagnostic sd
              JOIN source.process sp ON sp.id = sd.process_id JOIN source.stage ss ON ss.id = sp.stage_id
              JOIN main.stage ts ON ts.name = ss.name JOIN main.process tp ON tp.uid = sp.uid AND tp.stage_id = ts.id
              WHERE sd.key = 'cbts_native_final' AND sd.value = '1'
          );

        INSERT INTO main.process_diagnostic(process_id, key, value)
        SELECT tp.id, sd.key, sd.value FROM source.process_diagnostic sd
        JOIN source.process sp ON sp.id = sd.process_id JOIN source.stage ss ON ss.id = sp.stage_id
        JOIN main.stage ts ON ts.name = ss.name JOIN main.process tp ON tp.uid = sp.uid AND tp.stage_id = ts.id
        WHERE sd.key NOT IN (
            'cbts_cuda_probe', 'cbts_cuda_dlsym', 'cbts_dlsym_hook',
            'cbts_torch_imported', 'cbts_torch_probe', 'cbts_final_verdict'
        )
           OR (sd.key IN ('cbts_cuda_probe', 'cbts_cuda_dlsym', 'cbts_dlsym_hook') AND sd.value = '0')
           OR (sd.key = 'cbts_torch_imported' AND sd.value = '1')
           OR (
               sd.key = 'cbts_torch_probe' AND sd.value = '0'
               AND EXISTS (SELECT 1 FROM source.process_diagnostic st0
                           WHERE st0.process_id = sp.id AND st0.key = 'cbts_torch_imported' AND st0.value = '1')
           )
           OR EXISTS (SELECT 1 FROM source.process_diagnostic sf
                      WHERE sf.process_id = sp.id AND sf.key = 'cbts_native_final' AND sf.value = '1')
           OR NOT EXISTS (SELECT 1 FROM main.process_diagnostic mf
                          WHERE mf.process_id = tp.id AND mf.key = 'cbts_native_final' AND mf.value = '1')
        ON CONFLICT(process_id, key) DO UPDATE SET value = CASE
            WHEN excluded.key = 'cbts_expected_mpi_workers'
                 AND (process_diagnostic.value = 'unknown' OR excluded.value = 'unknown') THEN 'unknown'
            WHEN excluded.key = 'cbts_final_verdict' THEN json_object(
                'cuda', CASE WHEN json_extract(process_diagnostic.value, '$.cuda') = '1'
                              AND json_extract(excluded.value, '$.cuda') = '1' THEN '1' ELSE '0' END,
                'dlsym', CASE WHEN json_extract(process_diagnostic.value, '$.dlsym') = '1'
                               AND json_extract(excluded.value, '$.dlsym') = '1' THEN '1' ELSE '0' END,
                'torch_fail', CASE WHEN json_extract(process_diagnostic.value, '$.torch_fail') = '1'
                                    OR json_extract(excluded.value, '$.torch_fail') = '1' THEN '1' ELSE '0' END,
                'torch_imp', CASE WHEN json_extract(process_diagnostic.value, '$.torch_imp') = '1'
                                   OR json_extract(excluded.value, '$.torch_imp') = '1' THEN '1' ELSE '0' END,
                'torch_probe', CASE WHEN json_extract(process_diagnostic.value, '$.torch_probe') = '1'
                                     AND json_extract(excluded.value, '$.torch_probe') = '1' THEN '1' ELSE '0' END)
            WHEN excluded.key IN ('cbts_torch_imported', 'cbts_torch_failed')
                 AND (process_diagnostic.value = '1' OR excluded.value = '1') THEN '1'
            WHEN excluded.key NOT IN ('cbts_torch_imported', 'cbts_torch_failed')
                 AND (process_diagnostic.value = '0' OR excluded.value = '0') THEN '0'
            ELSE excluded.value
        END;
        """
    )


def merge_databases(
    inputs: Iterable[str | os.PathLike[str]],
    output_path: str | os.PathLike[str],
    *,
    query_indexes: bool = True,
    allow_uncommitted_with_commit: Optional[str] = None,
) -> sqlite3.Connection:
    """Union compact inputs into a compact output and return its open connection."""
    input_paths = [Path(path).resolve() for path in inputs]
    for input_path in input_paths:
        validate_database(input_path)

    output = Path(output_path).resolve()
    if output in input_paths:
        raise ValueError(f"output database is also an input: {output}")
    connection = _new_database(output)
    try:
        saw_reduced = saw_spool_only = saw_diag_only = saw_conflict = saw_committed = (
            saw_uncommitted
        ) = False
        reduced_commits: set[str] = set()
        for input_path in input_paths:
            connection.execute("ATTACH DATABASE ? AS source", (read_only_uri(input_path),))
            try:
                smeta = {
                    str(k): str(v)
                    for k, v in connection.execute("SELECT key, value FROM source.meta")
                    if v is not None
                }
                has_ns = (
                    connection.execute(
                        "SELECT 1 FROM source.symbol WHERE qualname IN ('<native>', "
                        "'<native_meta>', '<native_report_only>') "
                        "UNION ALL SELECT 1 FROM source.process WHERE uid LIKE '%/cbts_native_spool/%' LIMIT 1"
                    ).fetchone()
                    is not None
                )
                c_sha = smeta.get("commit", "").strip().lower()
                if (_REDUCED_META_KEYS & set(smeta)) or has_ns:
                    saw_reduced = True
                    is_sp, is_dg = (
                        smeta.get("spool_only") == "1",
                        smeta.get("diagnostic_only") == "1",
                    )
                    saw_spool_only, saw_diag_only = saw_spool_only or is_sp, saw_diag_only or is_dg
                    if smeta.get("cbts_provenance_conflict") == "1" or (
                        not c_sha and not is_sp and not is_dg
                    ):
                        saw_conflict = True
                    elif c_sha:
                        saw_committed = True
                        reduced_commits.add(c_sha)
                elif c_sha:
                    saw_committed = True
                    reduced_commits.add(c_sha)
                else:
                    saw_uncommitted = True
                _merge_attached(connection)
                connection.commit()
            except sqlite3.Error:
                connection.rollback()
                raise
            finally:
                connection.execute("DETACH DATABASE source")
        mixed_uncommitted = (
            saw_committed
            and saw_uncommitted
            and (
                not allow_uncommitted_with_commit
                or reduced_commits != {allow_uncommitted_with_commit.strip().lower()}
            )
        )
        if saw_reduced or mixed_uncommitted:
            has_conf = (
                saw_conflict
                or mixed_uncommitted
                or len(reduced_commits) > 1
                or (saw_diag_only and bool(reduced_commits))
                or (not saw_spool_only and not saw_diag_only and len(reduced_commits) != 1)
            )
            prov: list[tuple[str, str]] = [("cbts_reduced", "1")]
            if saw_spool_only:
                prov.append(("spool_only", "1"))
            if has_conf or saw_diag_only:
                connection.execute("DELETE FROM main.meta WHERE key = 'commit'")
                prov.append(("diagnostic_only", "1"))
                if has_conf:
                    prov.append(("cbts_provenance_conflict", "1"))
            elif len(reduced_commits) == 1 and not saw_spool_only:
                prov.append(("commit", next(iter(reduced_commits))))
            connection.executemany(
                "INSERT OR REPLACE INTO main.meta(key, value) VALUES (?, ?)", prov
            )
        if query_indexes:
            create_query_indexes(connection)
        connection.commit()
        return connection
    except (OSError, sqlite3.Error, ValueError):
        connection.close()
        output.unlink(missing_ok=True)
        raise
