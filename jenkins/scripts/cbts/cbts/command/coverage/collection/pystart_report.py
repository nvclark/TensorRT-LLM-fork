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
"""Merge compact CBTS coverage databases into a compact touch DB and reports."""

from __future__ import annotations

import ast
import contextlib
import functools
import gc
import glob
import gzip
import hashlib
import itertools
import json
import os
import re
import secrets
import sqlite3
import subprocess
import tempfile
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from html import escape
from pathlib import Path
from typing import Any, Optional, Union

import click

from cbts.blocks import Stage, infer_stage_host_arch, parse_stages_from_groovy
from cbts.coverage.collection.compact_db import (
    SCHEMA_VERSION,
    _bare_test_id,
    canonicalize_path,
    merge_databases,
    read_only_uri,
)
from cbts.coverage.collection.native_build_graph import NativeBuildGraph, normalize_so_basename
from cbts.coverage.collection.native_runtime import (
    NATIVE_PORTAL_SENTINEL,
    NATIVE_REPORT_ONLY_QUALNAME,
    NATIVE_TOUCH_QUALNAME,
)
from cbts.coverage.collection.pystart import read_source_config
from cbts.coverage.collection.toolchain_probe import ToolchainFacts, merge_toolchain_facts
from cbts.coverage.selection.touch_db import (
    NATIVE_SCHEMA_VERSION,
    query_native_touch_stages,
    query_untainted_native_stages,
)

_COMMIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_STREAM_BATCH_SIZE = 50_000
_PEEK_HOST_ARCHS_RE = re.compile(rb'"host_archs"\s*:\s*\[([^\]]*)\]')
_SPOOL_CONTROL_TOKENS: frozenset[str] = frozenset(
    "__CBTS_OVERFLOW__ __CBTS_LOSS__ __CBTS_REPLAY_LOSS__ __CBTS_FINAL__ __CBTS_NATIVE_OK__".split()
)
GraphSource = Union[NativeBuildGraph, str, os.PathLike[str]]


def _graph_toolchain_facts(graph: Optional[NativeBuildGraph]) -> Optional[ToolchainFacts]:
    raw = (
        (getattr(graph, "toolchain_facts", None) or getattr(graph, "facts", None))
        if graph
        else None
    )
    if isinstance(raw, ToolchainFacts):
        return raw
    return ToolchainFacts.from_dict(raw) if isinstance(raw, dict) and raw else None


def _merge_graphs_with_facts(items: Sequence[NativeBuildGraph]) -> NativeBuildGraph:
    merged = items[0] if len(items) == 1 else NativeBuildGraph.merge(items)
    if (
        tf := functools.reduce(merge_toolchain_facts, map(_graph_toolchain_facts, items), None)
    ) is not None:
        setattr(merged, "toolchain_facts", tf)
    return merged


def _merge_meta_summary_into(acc: NativeBuildGraph, src: NativeBuildGraph) -> None:
    acc.known_files.update(src.known_files)
    acc.host_archs.update(src.host_archs)
    acc.dlopen_initializer_files.update(src.dlopen_initializer_files)
    acc.weak_hook_symbols.update(src.weak_hook_symbols)
    for fam, fset in src.mv2_family_files.items():
        acc.mv2_family_files.setdefault(fam, set()).update(fset)
    src_arch = next(iter(src.host_archs)) if len(src.host_archs) == 1 else ""
    for sb_k, sb_ids in src.so_build_ids.items():
        k_t = (
            f"{src_arch}@{sb_k}"
            if src_arch and not sb_k.startswith(("x86_64@", "aarch64@"))
            else sb_k
        )
        acc.so_build_ids.setdefault(k_t, set()).update(sb_ids)
    for fpath, (d_ids, r_ids) in src.file_target_cones.items():
        prev = acc.file_target_cones.get(fpath)
        acc.file_target_cones[fpath] = (
            tuple(sorted(set(prev[0]) | set(d_ids))) if prev else tuple(sorted(set(d_ids))),
            tuple(sorted(set(prev[1]) | set(r_ids))) if prev else tuple(sorted(set(r_ids))),
        )
    if (
        tf := merge_toolchain_facts(_graph_toolchain_facts(acc), _graph_toolchain_facts(src))
    ) is not None:
        setattr(acc, "toolchain_facts", tf)


def _extract_host_subgraph(graph: NativeBuildGraph, host_arch: str) -> NativeBuildGraph:
    host_pfxs = ("x86_64@", "aarch64@")
    if graph.host_archs == {host_arch} and not any(
        u.startswith(host_pfxs) for u in graph.object_files
    ):
        return graph
    pfx = f"{host_arch}@"

    def _belongs(uid: str) -> bool:
        return uid.startswith(pfx) or not uid.startswith(host_pfxs)

    obj_files: dict[str, set[str]] = {}
    for uid, fset in graph.object_files.items():
        if _belongs(uid):
            obj_files.setdefault(uid.removeprefix(pfx), set()).update(fset)
    fwd_deps: dict[str, set[str]] = {}
    for uid, deps in graph.object_forward_deps.items():
        if _belongs(uid) and (
            kept := {d.removeprefix(pfx) for d in deps if _belongs(d)}
        ):
            fwd_deps.setdefault(uid.removeprefix(pfx), set()).update(kept)
    portals = {
        pkey: kept
        for pkey, oids in graph.portal_to_objects.items()
        if (kept := {o.removeprefix(pfx) for o in oids if _belongs(o)})
    }
    sub = NativeBuildGraph(
        object_files=obj_files, object_forward_deps=fwd_deps, portal_to_objects=portals
    )
    _merge_meta_summary_into(sub, graph)
    sub.host_archs = {host_arch}
    return sub


def _compute_single_graph_digest(g: NativeBuildGraph) -> str:
    """Incrementally hash canonical `NativeBuildGraph` contents with O(1) extra memory."""
    h = hashlib.sha256()
    for s in (g.host_archs, g.known_files, g.dlopen_initializer_files, g.weak_hook_symbols):
        h.update(f"{len(s)}:".encode() + "\0".join(sorted(s)).encode() + b"\n")
    for m in (g.object_files, g.object_forward_deps, g.portal_to_objects, g.mv2_family_files):
        h.update(f"{len(m)}:".encode())
        for k in sorted(m):
            h.update(f"{k}={','.join(sorted(m[k]))}\0".encode())
    h.update(f"{len(g.file_target_cones)}:".encode())
    for k, (d_ids, r_ids) in sorted(g.file_target_cones.items()):
        h.update(f"{k}={','.join(sorted(set(d_ids)))};{','.join(sorted(set(r_ids)))}\0".encode())
    if (tf := _graph_toolchain_facts(g)) is not None:
        h.update(json.dumps(tf.to_dict(), sort_keys=True, separators=(",", ":")).encode())
    return h.hexdigest()


def _peek_json_gz_host_archs(path: str | os.PathLike[str]) -> Optional[set[str]]:
    with contextlib.suppress(Exception):
        with gzip.open(path, "rb") as gz:
            head = gz.read(16384)
        if (m := _PEEK_HOST_ARCHS_RE.search(head)) is not None:
            parsed = json.loads(b"[" + m.group(1) + b"]")
            if isinstance(parsed, list) and all(isinstance(x, str) and x for x in parsed):
                return set(parsed)
    return None


def _try_load_graph(path: str | os.PathLike[str]) -> Optional[NativeBuildGraph]:
    try:
        return NativeBuildGraph.load_json_gz(path)
    except Exception as exc:
        click.echo(f"[cbts] warning: ignoring unusable native build graph {path}: {exc}", err=True)
        return None


def _iter_host_subgraphs(
    items: Sequence[GraphSource],
) -> Iterator[tuple[Optional[str], NativeBuildGraph, bool]]:
    """Yield `(host_arch, sub_graph, disposable)` one host at a time for paths or instances."""
    if not items:
        return
    all_paths = all(isinstance(it, (str, os.PathLike)) for it in items)
    if all_paths:
        paths = [os.fspath(it) for it in items]  # type: ignore[arg-type]
        peeked = [_peek_json_gz_host_archs(p) for p in paths]
        if all(a is not None and len(a) == 1 for a in peeked) and len(
            {next(iter(a)) for a in peeked if a}
        ) == len(paths):
            for arch, gpath in sorted(
                ((next(iter(a)), p) for a, p in zip(peeked, paths) if a), key=lambda x: x[0]
            ):
                gc.collect()
                if (raw_g := _try_load_graph(gpath)) is not None:
                    sub_g = _extract_host_subgraph(raw_g, arch)
                    del raw_g
                    yield arch, sub_g, True
            return
    caller_ids = {id(it) for it in items if isinstance(it, NativeBuildGraph)}
    loaded = [
        g
        for it in items
        if (g := (it if isinstance(it, NativeBuildGraph) else _try_load_graph(it))) is not None
    ]
    if any(bool(rg.host_archs) for rg in loaded):
        loaded = [rg for rg in loaded if rg.host_archs]
    if not loaded:
        return
    if not (all_archs := sorted({a for rg in loaded for a in rg.host_archs})):
        merged = _merge_graphs_with_facts(loaded)
        yield None, merged, id(merged) not in caller_ids
        return
    if any(not rg.host_archs for rg in loaded):
        fused = _merge_graphs_with_facts(loaded)
        for arch in all_archs:
            sub = _extract_host_subgraph(fused, arch)
            yield arch, sub, id(sub) not in caller_ids and sub is not fused
        return
    for arch in all_archs:
        sub = _merge_graphs_with_facts(
            [_extract_host_subgraph(rg, arch) for rg in loaded if arch in rg.host_archs]
        )
        yield arch, sub, id(sub) not in caller_ids


def _scan_unreconciled_roster_stages(
    glob_pattern: str, sqlite_files: Sequence[str], spool_files: Sequence[str]
) -> set[str]:
    """Return stage names (or `{'*'}` on unreadable ticket) with leftover `.cbtsroster.*.pending`."""
    if glob_pattern:
        base_chk = os.path.basename(glob_pattern)
        is_exact_sqlite = not glob.has_magic(glob_pattern) and glob_pattern.endswith(".sqlite")
        is_custom_sqlite_glob = (
            base_chk.endswith(".sqlite")
            and base_chk not in (".cbtscov.*.sqlite", "*.sqlite")
            and not base_chk.startswith(".cbts")
        )
        if is_exact_sqlite or (is_custom_sqlite_glob and not spool_files):
            return set()
    dirs = {
        os.path.dirname(os.path.abspath(p))
        for p in (*sqlite_files, *spool_files)
        if p
    }
    if glob_pattern:
        dir_part, base_pat = os.path.split(glob_pattern)
        search_dir = glob_pattern if base_pat == "**" else dir_part
        for s_pat in (".cbtsnative.spool_error.*", ".cbtsroster.*.pending"):
            g_p = os.path.join(search_dir, s_pat) if search_dir else s_pat
            for hit in glob.glob(g_p, recursive=True):
                dirs.add(os.path.dirname(os.path.abspath(hit)))
    bad: set[str] = set()
    for d in sorted(dirs):
        try:
            entries = os.listdir(d)
        except OSError:
            continue
        for nm in entries:
            if nm.startswith(".cbtsnative.spool_error."):
                rest = nm[len(".cbtsnative.spool_error.") :]
                st_part = rest.rsplit(".", 1)[0] if "." in rest else ""
                bad.add(
                    "*" if (not st_part or st_part in ("ANY_STAGE", "__any__", "stage")) else st_part
                )
                continue
            if not (nm.startswith(".cbtsroster.") and nm.endswith(".pending")):
                continue
            try:
                doc = json.loads(Path(d, nm).read_text(encoding="utf-8"))
                st = doc.get("stage") if isinstance(doc, dict) else None
                bad.add(str(st) if isinstance(st, str) and st else "*")
            except (OSError, ValueError):
                bad.add("*")
    return bad


def _compute_native_stage_readiness(
    con: sqlite3.Connection,
    *,
    allowed_host_archs: set[str],
    require_host_arch_match: bool,
    groovy_stages: Mapping[str, Stage] | None = None,
    spool_only: bool = False,
    unreconciled_stages: Iterable[str] = (),
    expected_so_build_ids: Mapping[str, set[str]] | None = None,
) -> tuple[set[str], Optional[str]]:
    if spool_only:
        return set(), "0"
    bad_roster = set(unreconciled_stages)
    if "*" in bad_roster:
        return set(), "0"
    procs_by_stage: dict[int, list[tuple[int, str]]] = defaultdict(list)
    for pid, puid, sid in con.execute("SELECT id, uid, stage_id FROM process"):
        procs_by_stage[int(sid)].append((int(pid), str(puid)))

    diag_by_proc: dict[int, dict[str, str]] = defaultdict(dict)
    for pid, k, v in con.execute("SELECT process_id, key, value FROM process_diagnostic"):
        diag_by_proc[int(pid)][str(k)] = str(v)

    verified: set[str] = set()
    for sid, sname in query_untainted_native_stages(con):
        if sname in bad_roster:
            continue
        if require_host_arch_match and (
            not (harch := infer_stage_host_arch(sname, groovy_stages))
            or harch not in allowed_host_archs
        ):
            continue
        if not (stage_procs := procs_by_stage.get(sid, [])):
            continue
        if not any("/cbts_native_spool" not in u for _, u in stage_procs):
            continue
        ok_final = all(
            (d := diag_by_proc.get(p, {})).get("cbts_native_final") == "1"
            and d.get("cbts_torch_failed") != "1"
            and (
                "/cbts_native_spool" in u
                or d.get("cbts_torch_imported") == "0"
                or d.get("cbts_torch_probe") == "1"
            )
            and (
                "/cbts_native_spool" in u
                or (
                    d.get("cbts_cuda_probe") in ("1", "0")
                    and (sname.startswith("CPU-") or d.get("cbts_cuda_probe") == "1")
                )
            )
            for p, u in stage_procs
        )
        ok_cuda = sname.startswith("CPU-") or any(
            diag_by_proc.get(p, {}).get("cbts_cuda_probe") == "1" or "/cbts_native_spool" in u
            for p, u in stage_procs
        )
        ok_build_ids = True
        if expected_so_build_ids:
            st_arch = infer_stage_host_arch(sname, groovy_stages)
            arch_exp: dict[str, set[str]] = defaultdict(set)
            for ek, ev in expected_so_build_ids.items():
                if ek.startswith(("x86_64@", "aarch64@")):
                    ea, _, eb = ek.partition("@")
                    if st_arch and ea == st_arch:
                        arch_exp[normalize_so_basename(eb)].update(ev)
                else:
                    arch_exp[normalize_so_basename(ek)].update(ev)
            if arch_exp:
                matched_any = False
                for p, u in stage_procs:
                    if "/cbts_native_spool" in u:
                        continue
                    raw_bids = diag_by_proc.get(p, {}).get("cbts_loaded_build_ids")
                    if not raw_bids:
                        continue
                    try:
                        parsed_bids = json.loads(raw_bids)
                    except ValueError:
                        ok_build_ids = False
                        break
                    if not isinstance(parsed_bids, dict):
                        ok_build_ids = False
                        break
                    for sb_n, sb_v in parsed_bids.items():
                        exp_set = arch_exp.get(normalize_so_basename(str(sb_n)))
                        if not exp_set:
                            continue
                        vals = [sb_v] if isinstance(sb_v, str) else (
                            sb_v if isinstance(sb_v, list) and sb_v and all(isinstance(x, str) for x in sb_v) else None
                        )
                        if not vals or any(x not in exp_set for x in vals):
                            ok_build_ids = False
                            break
                        matched_any = True
                    if not ok_build_ids:
                        break
                if not matched_any:
                    ok_build_ids = False
        if not (ok_final and ok_cuda and ok_build_ids):
            continue
        verified.add(sname)

    dlsym_flag: Optional[str] = None
    if (
        gpu_py_procs := [
            pid
            for sid, sname in con.execute("SELECT id, name FROM stage")
            if str(sname) in verified and not str(sname).startswith("CPU-")
            for pid, puid in procs_by_stage.get(int(sid), [])
            if "/cbts_native_spool" not in puid or "cbts_cuda_dlsym" in diag_by_proc.get(pid, {})
        ]
    ):
        ok_dlsym = all(
            diag_by_proc.get(p, {}).get("cbts_cuda_dlsym") == "1"
            for p in gpu_py_procs
        )
        dlsym_flag = "1" if ok_dlsym else "0"
    return verified, dlsym_flag


def _ensure_file_symbol_ids(
    con: sqlite3.Connection,
    pairs: Iterable[tuple[str, str]],
    sym_cache: dict[tuple[str, str], int],
) -> None:
    """Shared batch `file` + `symbol` insertion for portal expansion and spool ingestion."""
    if not (missing := sorted({p for p in pairs if p not in sym_cache})):
        return
    files = sorted({f for f, _ in missing})
    con.executemany("INSERT OR IGNORE INTO file(path) VALUES (?)", [(f,) for f in files])
    files_json = json.dumps(files)
    file_ids = {
        str(fp): int(fid)
        for fp, fid in con.execute(
            "SELECT path, id FROM file WHERE path IN (SELECT value FROM json_each(?))",
            (files_json,),
        )
    }
    con.executemany(
        "INSERT OR IGNORE INTO symbol(file_id, qualname) VALUES (?, ?)",
        [(file_ids[f], q) for f, q in missing if f in file_ids],
    )
    wanted = set(missing)
    for fp, qual, sym_id in con.execute(
        "SELECT f.path, s.qualname, s.id FROM symbol s JOIN file f ON s.file_id = f.id "
        "WHERE f.path IN (SELECT value FROM json_each(?))",
        (files_json,),
    ):
        if (pair := (str(fp), str(qual))) in wanted:
            sym_cache[pair] = int(sym_id)


_INS_TOUCH_SQL = "INSERT OR IGNORE INTO touch(case_stage_id, symbol_id) VALUES (?, ?)"


def _stream_expand_host_graph(
    con: sqlite3.Connection,
    target_graph: NativeBuildGraph,
    *,
    harch: Optional[str],
    cs_arch_map: Mapping[int, str],
    sym_rows: Sequence[tuple[int, str]],
    sym_cache: dict[tuple[str, str], int],
    batch_size: int = _STREAM_BATCH_SIZE,
    reporting_only: bool = False,
    deferred_del: Optional[set[tuple[int, int]]] = None,
) -> int:
    """Stream-expand `<native_portal>` rows matching `harch` in bounded SQLite batches."""
    touch_batch: list[tuple[int, int]] = []
    del_batch: list[tuple[int, int]] = []
    unresolved_portals = 0
    del_sql = "DELETE FROM touch WHERE case_stage_id = ? AND symbol_id = ?"

    for sym_id, pkey in sym_rows:
        cs_ids = [
            int(r[0])
            for r in con.execute("SELECT case_stage_id FROM touch WHERE symbol_id = ?", (sym_id,))
        ]
        if reporting_only:
            matching = cs_ids if harch is None else [c for c in cs_ids if not cs_arch_map.get(c, "")]
        elif harch:
            matching = [c for c in cs_ids if cs_arch_map.get(c, "") == harch]
        else:
            matching = [c for c in cs_ids if not cs_arch_map.get(c, "")]
        if not matching:
            continue
        fpaths, is_exact = target_graph.files_for_portal_detailed(
            pkey, host_arch=(None if reporting_only else harch)
        )
        if not fpaths:
            if not reporting_only and harch is not None:
                unresolved_portals += len(matching)
            continue
        row_qual = NATIVE_TOUCH_QUALNAME if (not reporting_only and is_exact) else NATIVE_REPORT_ONLY_QUALNAME
        if missing := [
            (fp, row_qual)
            for fp in fpaths
            if (fp, row_qual) not in sym_cache
        ]:
            _ensure_file_symbol_ids(con, missing, sym_cache)
        nsids = [
            sym_cache[(fp, row_qual)]
            for fp in fpaths
            if (fp, row_qual) in sym_cache
        ]
        for cs_id in matching:
            touch_batch.extend((cs_id, nsid) for nsid in nsids)
            if reporting_only:
                if deferred_del is not None:
                    deferred_del.add((cs_id, sym_id))
            elif is_exact:
                del_batch.append((cs_id, sym_id))
            if len(touch_batch) >= batch_size:
                con.executemany(_INS_TOUCH_SQL, touch_batch)
                touch_batch.clear()
        if not is_exact and not reporting_only and harch is not None:
            unresolved_portals += len(matching)
        if len(del_batch) >= batch_size:
            con.executemany(del_sql, del_batch)
            del_batch.clear()

    if touch_batch:
        con.executemany(_INS_TOUCH_SQL, touch_batch)
    if del_batch:
        con.executemany(del_sql, del_batch)
    return unresolved_portals


def _format_native_meta_dict(
    summary: NativeBuildGraph,
    digests: Mapping[str, str],
    verified_stages: set[str],
    unresolved_portals: int,
    groovy_stages: Mapping[str, Stage] | None = None,
) -> dict[str, str]:
    cones = {
        k: [sorted(set(v[0])), sorted(set(v[1]))]
        for k, v in sorted(summary.file_target_cones.items())
    }
    mv2 = {k: sorted(v) for k, v in sorted(summary.mv2_family_files.items()) if v}
    stage_archs = {
        st: infer_stage_host_arch(st, groovy_stages)
        for st in sorted(verified_stages)
        if infer_stage_host_arch(st, groovy_stages)
    }
    out = {
        "native_host_archs_json": json.dumps(sorted(summary.host_archs)),
        "native_graph_digests_json": json.dumps(dict(digests), sort_keys=True),
        "native_known_files_json": json.dumps(sorted(summary.known_files)),
        "native_target_cones_json": json.dumps(cones, separators=(",", ":")),
        "native_dlopen_files_json": json.dumps(sorted(summary.dlopen_initializer_files)),
        "native_mv2_files_json": json.dumps(mv2, separators=(",", ":")),
        "native_weak_hooks_json": json.dumps(sorted(summary.weak_hook_symbols)),
        "native_verified_stages_json": json.dumps(sorted(verified_stages)),
        "native_stage_archs_json": json.dumps(stage_archs, sort_keys=True),
        "unresolved_portals": str(unresolved_portals),
    }
    if (tf := _graph_toolchain_facts(summary)) is not None:
        out["native_toolchain_facts_json"] = json.dumps(
            tf.to_dict(), separators=(",", ":"), sort_keys=True
        )
    if summary.so_build_ids:
        out["native_so_build_ids_json"] = json.dumps(
            {k: sorted(v) for k, v in sorted(summary.so_build_ids.items()) if v},
            separators=(",", ":"),
            sort_keys=True,
        )
    return out


def _flatten_graph_paths_streaming(
    con: sqlite3.Connection,
    graphs: GraphSource | Sequence[GraphSource],
    *,
    groovy_stages: Mapping[str, Stage] | None = None,
    write_meta: bool = True,
    spool_only: bool = False,
    unreconciled_stages: Iterable[str] = (),
    batch_size: int = _STREAM_BATCH_SIZE,
) -> tuple[int, int, dict[str, str], Optional[NativeBuildGraph]]:
    """Single unified engine flattening pre-loaded `NativeBuildGraph`(s) or `.json.gz` path(s)."""
    seq: Sequence[GraphSource] = (
        (graphs,) if isinstance(graphs, (NativeBuildGraph, str, os.PathLike)) else graphs
    )
    if not seq:
        return 0, 0, {}, None

    nat_cnt_sql = "SELECT COUNT(*) FROM touch JOIN symbol ON symbol.id = touch.symbol_id WHERE symbol.qualname = ?"
    before_pairs = int(con.execute(nat_cnt_sql, (NATIVE_TOUCH_QUALNAME,)).fetchone()[0])
    prow = con.execute("SELECT id FROM file WHERE path = ?", (NATIVE_PORTAL_SENTINEL,)).fetchone()
    portal_file_id = int(prow[0]) if prow is not None else None
    sym_rows: list[tuple[int, str]] = []
    cs_arch_map: dict[int, str] = {}
    sym_cache: dict[tuple[str, str], int] = {}
    if portal_file_id is not None:
        sym_rows = [
            (int(r[0]), str(r[1]))
            for r in con.execute(
                "SELECT id, qualname FROM symbol WHERE file_id = ?", (portal_file_id,)
            )
        ]
        cs_arch_map = {
            int(cs_id): infer_stage_host_arch(str(sname), groovy_stages)
            for cs_id, sname in con.execute(
                "SELECT case_stage.id, stage.name FROM case_stage JOIN stage ON stage.id = case_stage.stage_id"
            )
        }
        sym_cache = {
            (str(fpath), NATIVE_TOUCH_QUALNAME): int(sym_id)
            for fpath, sym_id in con.execute(
                "SELECT f.path, s.id FROM symbol s JOIN file f ON s.file_id = f.id WHERE s.qualname = ?",
                (NATIVE_TOUCH_QUALNAME,),
            )
        }

    meta_summary = NativeBuildGraph()
    digests: dict[str, str] = {}
    unresolved_portals = loaded_count = 0
    rep_del_pairs: set[tuple[int, int]] = set()

    for arch, sub_g, disposable in _iter_host_subgraphs(seq):
        loaded_count += 1
        if arch is not None:
            digests[arch] = _compute_single_graph_digest(sub_g)
        if portal_file_id is not None:
            if arch is None:
                _stream_expand_host_graph(
                    con,
                    sub_g,
                    harch=None,
                    cs_arch_map=cs_arch_map,
                    sym_rows=sym_rows,
                    sym_cache=sym_cache,
                    batch_size=batch_size,
                    reporting_only=True,
                    deferred_del=rep_del_pairs,
                )
            else:
                unresolved_portals += _stream_expand_host_graph(
                    con,
                    sub_g,
                    harch=arch,
                    cs_arch_map=cs_arch_map,
                    sym_rows=sym_rows,
                    sym_cache=sym_cache,
                    batch_size=batch_size,
                )
            if arch is not None and any(not a for a in cs_arch_map.values()):
                _stream_expand_host_graph(
                    con,
                    sub_g,
                    harch=arch,
                    cs_arch_map=cs_arch_map,
                    sym_rows=sym_rows,
                    sym_cache=sym_cache,
                    batch_size=batch_size,
                    reporting_only=True,
                    deferred_del=rep_del_pairs,
                )
        if disposable:
            sub_g.portal_to_objects.clear()
            sub_g.object_files.clear()
            sub_g.object_forward_deps.clear()
        _merge_meta_summary_into(meta_summary, sub_g)
        del sub_g
        gc.collect()

    if loaded_count == 0:
        return 0, 0, {}, None

    if rep_del_pairs:
        con.executemany(
            "DELETE FROM touch WHERE case_stage_id = ? AND symbol_id = ?",
            list(rep_del_pairs),
        )
    if portal_file_id is not None:
        con.execute(
            "DELETE FROM symbol WHERE file_id = ? "
            "AND NOT EXISTS (SELECT 1 FROM touch WHERE touch.symbol_id = symbol.id)",
            (portal_file_id,),
        )
        con.execute(
            "DELETE FROM file WHERE id = ? "
            "AND NOT EXISTS (SELECT 1 FROM symbol WHERE symbol.file_id = file.id)",
            (portal_file_id,),
        )
    after_pairs = int(con.execute(nat_cnt_sql, (NATIVE_TOUCH_QUALNAME,)).fetchone()[0])
    expanded = max(0, after_pairs - before_pairs)
    if write_meta:
        verified_stages, dlsym_flag = _compute_native_stage_readiness(
            con,
            allowed_host_archs=set(meta_summary.host_archs),
            require_host_arch_match=True,
            groovy_stages=groovy_stages,
            spool_only=spool_only,
            unreconciled_stages=unreconciled_stages,
            expected_so_build_ids=meta_summary.so_build_ids,
        )
        meta = _format_native_meta_dict(
            meta_summary, digests, verified_stages, unresolved_portals, groovy_stages
        )
        if spool_only:
            meta["spool_only"] = "1"
        elif meta_summary.host_archs:
            meta["native_schema"] = NATIVE_SCHEMA_VERSION
        if dlsym_flag is not None:
            meta["native_cuda_dlsym_hook"] = dlsym_flag
        con.executemany("INSERT OR REPLACE INTO meta VALUES (?, ?)", list(meta.items()))
    con.commit()
    return expanded, unresolved_portals, digests, meta_summary


def flatten_native_portals_into_sqlite(
    con: sqlite3.Connection,
    graph: GraphSource | Sequence[GraphSource],
    groovy_stages: Mapping[str, Stage] | None = None,
) -> int:
    return _flatten_graph_paths_streaming(con, graph, groovy_stages=groovy_stages, write_meta=True)[
        0
    ]


def _collect_published(
    paths: Sequence[str], *, is_spool: bool, exclude_real: Optional[str] = None
) -> list[str]:
    by_real: dict[str, str] = {}
    for p in sorted(paths):
        nm = os.path.basename(p)
        ok = (
            os.path.isfile(p)
            and not nm.startswith(".tmp")
            and (
                (nm.startswith(".cbtsnative.") and nm.endswith(".spool"))
                if is_spool
                else (nm.endswith(".sqlite") and ".tmp." not in nm)
            )
        )
        if ok and (rp := os.path.realpath(p)) != exclude_real:
            by_real.setdefault(rp, rp)
    return sorted(by_real.values())


def _resolve_reducer_inputs(
    pattern: str, *, exclude_output: Optional[str] = None
) -> tuple[list[str], list[str]]:
    if not pattern or not pattern.strip():
        raise click.UsageError("Empty --glob pattern")
    exclude_real = os.path.realpath(exclude_output) if exclude_output else None

    def _glob_pub(gpat: Optional[str], *, is_spool: bool) -> list[str]:
        return (
            _collect_published(
                glob.glob(gpat, recursive=True), is_spool=is_spool, exclude_real=exclude_real
            )
            if gpat
            else []
        )

    if not glob.has_magic(pattern):
        cand = [pattern] if os.path.exists(pattern) else []
        bname = os.path.basename(pattern)
        if pattern.endswith(".sqlite") and not bname.startswith(".tmp") and ".tmp." not in bname:
            return _collect_published(cand, is_spool=False, exclude_real=exclude_real), []
        if bname.startswith(".cbtsnative.") and pattern.endswith(".spool"):
            return [], _collect_published(cand, is_spool=True, exclude_real=exclude_real)
        raise click.UsageError(f"Unsupported exact --glob input path: {pattern!r}")
    if pattern.endswith(("/", os.sep)):
        raise click.UsageError(f"Ambiguous trailing-slash --glob pattern: {pattern!r}")

    dir_part, base_pat = os.path.split(pattern)
    sibling_spool = (
        os.path.join(dir_part, ".cbtsnative.*.spool") if dir_part else ".cbtsnative.*.spool"
    )
    sqlite_glob = spool_glob = None
    if base_pat == "**":
        sqlite_glob = os.path.join(pattern, ".cbtscov.*.sqlite")
        spool_glob = os.path.join(pattern, ".cbtsnative.*.spool")
    elif base_pat in (".cbtscov.*.sqlite", "*.sqlite"):
        sqlite_glob, spool_glob = pattern, sibling_spool
    elif base_pat == ".cbtsnative.*.spool":
        spool_glob = pattern
    elif base_pat.endswith(".sqlite") and not base_pat.startswith(".cbts"):
        if _glob_pub(sibling_spool, is_spool=True):
            raise click.UsageError(
                f"Ambiguous mixed --glob basename filter alongside native spools: {pattern!r}"
            )
        sqlite_glob = pattern
    else:
        raise click.UsageError(f"Ambiguous mixed --glob basename filter: {pattern!r}")
    return _glob_pub(sqlite_glob, is_spool=False), _glob_pub(spool_glob, is_spool=True)


_MAX_SPOOL_BYTES = 128 * 1024 * 1024


def _ingest_spool_files(
    con: sqlite3.Connection, spool_files: Sequence[str | Path]
) -> tuple[int, int, set[str]]:
    if not spool_files:
        return 0, 0, set()
    ingested_files = 0
    spool_stages: set[str] = set()
    id_cache: dict[tuple[object, ...], int] = {}
    sym_cache: dict[tuple[str, str], int] = {}
    pending_portal_touches: list[tuple[int, str]] = []
    taint_sql = "INSERT OR IGNORE INTO taint(process_id, case_stage_id, kind, reason) VALUES (?, ?, 'incomplete', ?)"

    def _get_id(tag: str, ins: str, sel: str, params: tuple[object, ...]) -> int:
        ck = (tag, *params)
        if ck not in id_cache:
            con.execute(ins, params)
            id_cache[ck] = int(con.execute(sel, params).fetchone()[0])
        return id_cache[ck]

    def _taint_corrupt_spool(sp_path: Path) -> None:
        nm = sp_path.name
        st_hint = ""
        if nm.startswith(".cbtsnative.") and nm.endswith(".spool"):
            parts = nm[len(".cbtsnative.") : -len(".spool")].rsplit(".", 2)
            if len(parts) == 3 and parts[0]:
                st_hint = parts[0]
        existing = [str(r[0]) for r in con.execute("SELECT name FROM stage")]
        existing_set = set(existing)
        targets = (
            [st_hint]
            if st_hint
            and st_hint not in ("ANY_STAGE", "__any__", "stage")
            and (not existing_set or st_hint in existing_set)
            else (existing or ["*"])
        )
        for st_nm in targets:
            st_id = _get_id(
                "st",
                "INSERT OR IGNORE INTO stage(name) VALUES (?)",
                "SELECT id FROM stage WHERE name=?",
                (st_nm,),
            )
            proc_id = _get_id(
                "pr",
                "INSERT OR IGNORE INTO process(uid, stage_id) VALUES (?, ?)",
                "SELECT id FROM process WHERE uid=? AND stage_id=?",
                (f"{st_nm}/cbts_native_spool/{sp_path.name}", st_id),
            )
            cs_id = _get_id(
                "cs",
                "INSERT OR IGNORE INTO case_stage(test, stage_id) VALUES (?, ?)",
                "SELECT id FROM case_stage WHERE test=? AND stage_id=?",
                ("", st_id),
            )
            con.execute(taint_sql, (proc_id, cs_id, "native_spool_corrupt"))

    for sp_raw in sorted(Path(p) for p in spool_files):
        try:
            if sp_raw.stat().st_size > _MAX_SPOOL_BYTES:
                _taint_corrupt_spool(sp_raw)
                continue
            lines = sp_raw.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            _taint_corrupt_spool(sp_raw)
            continue
        if len(lines) < 2:
            _taint_corrupt_spool(sp_raw)
            continue
        line0, line1 = lines[0], lines[1]
        tagged = line0.startswith("STAGE\t") and line1.startswith("TEST\t")
        stage = line0[6:].strip() if tagged else (line0.strip() or "stage")
        raw_test = line1[5:].strip() if tagged else line1.strip()
        if not stage:
            _taint_corrupt_spool(sp_raw)
            continue

        bare_test = _bare_test_id(raw_test, stage) if raw_test else ""
        raw_body = [ln.strip() for ln in lines[2:] if ln.strip()]
        had_overflow = "__CBTS_OVERFLOW__" in raw_body
        had_loss = "__CBTS_LOSS__" in raw_body or "__CBTS_REPLAY_LOSS__" in raw_body
        had_final = "__CBTS_FINAL__" in raw_body or "__CBTS_NATIVE_OK__" in raw_body
        portals = {
            ln
            for ln in raw_body
            if ln not in _SPOOL_CONTROL_TOKENS
            and not (ln.startswith("__CBTS_") and ln.endswith("__"))
        }
        if not tagged and not (portals or had_overflow or had_loss or had_final):
            _taint_corrupt_spool(sp_raw)
            continue

        ingested_files += 1
        spool_stages.add(stage)
        st_id = _get_id(
            "st",
            "INSERT OR IGNORE INTO stage(name) VALUES (?)",
            "SELECT id FROM stage WHERE name=?",
            (stage,),
        )
        puid = f"{stage}/cbts_native_spool/{sp_raw.name}"
        proc_id = _get_id(
            "pr",
            "INSERT OR IGNORE INTO process(uid, stage_id) VALUES (?, ?)",
            "SELECT id FROM process WHERE uid=? AND stage_id=?",
            (puid, st_id),
        )
        con.executemany(
            "INSERT OR IGNORE INTO process_diagnostic(process_id, key, value) VALUES (?, ?, ?)",
            [
                (proc_id, "cbts_native_final", "1" if (had_final or portals or had_overflow or had_loss) else "0"),
                (proc_id, "cbts_cuda_dlsym", "0" if "__CBTS_DLSYM_0__" in raw_body else "1"),
            ],
        )
        cs_ins, cs_sel = (
            "INSERT OR IGNORE INTO case_stage(test, stage_id) VALUES (?, ?)",
            "SELECT id FROM case_stage WHERE test=? AND stage_id=?",
        )
        if had_overflow:
            con.execute(
                taint_sql,
                (proc_id, _get_id("cs", cs_ins, cs_sel, ("", st_id)), "native_cuda_hook_overflow"),
            )
        if had_loss or portals:
            cs_id = _get_id("cs", cs_ins, cs_sel, (bare_test, st_id))
            if had_loss:
                con.execute(taint_sql, (proc_id, cs_id, "native_cuda_graph_loss"))
            if portals:
                pending_portal_touches.extend((cs_id, pkey) for pkey in sorted(portals))

    if pending_portal_touches:
        _ensure_file_symbol_ids(
            con, ((NATIVE_PORTAL_SENTINEL, pkey) for _, pkey in pending_portal_touches), sym_cache
        )
        rows = [
            (cs_id, sym_cache[(NATIVE_PORTAL_SENTINEL, pkey)])
            for cs_id, pkey in pending_portal_touches
        ]
        for i in range(0, len(rows), _STREAM_BATCH_SIZE):
            con.executemany(_INS_TOUCH_SQL, rows[i : i + _STREAM_BATCH_SIZE])
    con.commit()
    return len(pending_portal_touches), ingested_files, spool_stages


def merge_to_sqlite(pattern: str, out_path: str) -> tuple[sqlite3.Connection, int]:
    norm_pat = pattern.rstrip("/")
    sql_pat = (
        os.path.join(norm_pat, ".cbtscov.*.sqlite")
        if os.path.basename(norm_pat) == "**"
        else pattern
    )
    exclude_real = os.path.realpath(out_path) if out_path else None
    files = _collect_published(
        glob.glob(sql_pat, recursive=True), is_spool=False, exclude_real=exclude_real
    )
    return merge_databases(files, out_path), len(files)


@dataclass
class _ContributorSummary:
    path: str
    meta: dict[str, str]
    is_aggregate: bool
    has_rows: bool
    all_stages: set[str] = field(default_factory=set)
    native_stages: set[str] = field(default_factory=set)
    raw_portal_stages: set[str] = field(default_factory=set)


def _inspect_contributor(sqlite_path: str) -> _ContributorSummary:
    con = sqlite3.connect(read_only_uri(sqlite_path), uri=True)
    try:
        meta = {
            str(k): str(v) for k, v in con.execute("SELECT key, value FROM meta") if v is not None
        }
        return _ContributorSummary(
            sqlite_path,
            meta,
            bool({"tests", "files", "functions", "native_schema", "spool_only"} & set(meta)),
            con.execute("SELECT 1 FROM case_stage LIMIT 1").fetchone() is not None,
            {str(r[0]) for r in con.execute("SELECT name FROM stage WHERE name != ''")},
            {s for _, s in query_native_touch_stages(con, require_named_test=False)},
            {
                str(r[0])
                for r in con.execute(
                    "SELECT DISTINCT stage.name FROM file JOIN symbol ON symbol.file_id=file.id "
                    "JOIN touch ON touch.symbol_id=symbol.id JOIN case_stage ON case_stage.id=touch.case_stage_id "
                    "JOIN stage ON stage.id=case_stage.stage_id WHERE file.path=? AND stage.name!=''",
                    (NATIVE_PORTAL_SENTINEL,),
                )
            },
        )
    finally:
        con.close()


def _load_json_obj(raw: Optional[str], expected_type: type) -> Any:
    if raw:
        with contextlib.suppress(ValueError):
            if isinstance(val := json.loads(raw), expected_type):
                return val
    return None


def _parse_json_set(raw: Optional[str]) -> Optional[set[str]]:
    val = [] if raw == "[]" else _load_json_obj(raw, list)
    return set(val) if isinstance(val, list) and all(isinstance(x, str) for x in val) else None


def _parse_contrib_meta_graph(
    meta: Mapping[str, str], in_archs: set[str]
) -> Optional[NativeBuildGraph]:
    in_known = _parse_json_set(meta.get("native_known_files_json"))
    in_dlopen = _parse_json_set(meta.get("native_dlopen_files_json"))
    in_weak = _parse_json_set(meta.get("native_weak_hooks_json"))
    if in_known is None or in_dlopen is None or in_weak is None:
        return None
    g = NativeBuildGraph(
        known_files=in_known,
        host_archs=in_archs,
        dlopen_initializer_files=in_dlopen,
        weak_hook_symbols=in_weak,
    )
    if raw_mv2 := meta.get("native_mv2_files_json"):
        if (pmv2 := _load_json_obj(raw_mv2, dict)) is None or any(
            not isinstance(v, list) or not all(isinstance(x, str) for x in v) for v in pmv2.values()
        ):
            return None
        g.mv2_family_files = {str(k): set(v) for k, v in pmv2.items()}
    if raw_cones := meta.get("native_target_cones_json"):
        if (pcones := _load_json_obj(raw_cones, dict)) is None:
            return None
        for fpath, pair in pcones.items():
            if not (
                isinstance(pair, list) and len(pair) == 2 and all(isinstance(x, list) for x in pair)
            ):
                return None
            g.file_target_cones[str(fpath)] = (tuple(map(str, pair[0])), tuple(map(str, pair[1])))
    if raw_tf := meta.get("native_toolchain_facts_json"):
        if (ptf := _load_json_obj(raw_tf, dict)) is None:
            return None
        setattr(g, "toolchain_facts", ToolchainFacts.from_dict(ptf))
    if raw_sbid := meta.get("native_so_build_ids_json"):
        if (psbid := _load_json_obj(raw_sbid, dict)) is None or any(
            not isinstance(v, list) or not all(isinstance(x, str) for x in v)
            for v in psbid.values()
        ):
            return None
        g.so_build_ids = {str(k): set(v) for k, v in psbid.items() if v}
    return g


def _fuse_verified_aggregate_native_meta(
    con: sqlite3.Connection,
    contributors: Sequence[_ContributorSummary],
    *,
    cli_graph: Optional[NativeBuildGraph],
    cli_digests: Mapping[str, str],
    cli_unresolved_portals: int,
    spool_files_count: int,
    spool_stages: set[str],
    env_commit_sha: str,
    groovy_stages: Mapping[str, Stage] | None,
    unreconciled_stages: Iterable[str] = (),
) -> Optional[dict[str, str]]:
    """Verify and fuse `file-v2` metadata across aggregate, leaf, spool, and graph inputs."""
    env_commit_sha = env_commit_sha.strip()
    if not contributors or (env_commit_sha and not _COMMIT_SHA_RE.fullmatch(env_commit_sha)):
        return None
    cli_archs = set(cli_graph.host_archs) if cli_graph is not None else set()
    if cli_graph is not None and not env_commit_sha:
        return None
    commits = {env_commit_sha.lower()} if env_commit_sha else set()
    fused_summary = NativeBuildGraph()
    if cli_graph is not None:
        _merge_meta_summary_into(fused_summary, cli_graph)
    fused_digests = dict(cli_digests)
    prior_verified: set[str] = set()
    prior_stage_archs: dict[str, str] = {}
    raw_or_leaf = set(spool_stages)
    dlsym_flags: list[bool] = []
    has_any_rows = False

    def _archs_ok(st_set: set[str], allowed: set[str], *, allow_unknown: bool = False) -> bool:
        for st in st_set:
            a = infer_stage_host_arch(st, groovy_stages)
            if (a not in allowed) if a else (not allow_unknown):
                return False
        return True

    for info in contributors:
        if info.meta.get("spool_only") == "1":
            return None
        if not info.has_rows and not info.is_aggregate:
            continue
        has_any_rows = has_any_rows or info.has_rows
        if info.is_aggregate:
            if not info.has_rows and info.meta.get("native_schema") != NATIVE_SCHEMA_VERSION:
                continue
            c_sha = info.meta.get("commit", "").strip()
            in_archs = _parse_json_set(info.meta.get("native_host_archs_json"))
            in_digests = _load_json_obj(info.meta.get("native_graph_digests_json"), dict)
            if (
                info.meta.get("native_schema") != NATIVE_SCHEMA_VERSION
                or not _COMMIT_SHA_RE.fullmatch(c_sha)
                or not in_archs
                or in_digests is None
            ):
                return None
            commits.add(c_sha.lower())
            for arch in in_archs:
                dg = in_digests.get(arch)
                if not isinstance(dg, str) or not dg or fused_digests.get(arch, dg) != dg:
                    return None
                fused_digests[arch] = dg
            in_ver = _parse_json_set(info.meta.get("native_verified_stages_json"))
            if in_ver is None or "native_dlopen_files_json" not in info.meta:
                return None
            allowed_cli = in_archs | cli_archs
            if not (
                _archs_ok(info.native_stages | in_ver, in_archs)
                and _archs_ok(info.raw_portal_stages, allowed_cli, allow_unknown=True)
                and _archs_ok(info.all_stages, allowed_cli, allow_unknown=True)
                and (contrib_g := _parse_contrib_meta_graph(info.meta, in_archs)) is not None
            ):
                return None
            prior_verified.update(in_ver)
            raw_sa = info.meta.get("native_stage_archs_json")
            if in_ver and not raw_sa:
                return None
            if raw_sa:
                try:
                    psa = json.loads(raw_sa)
                except ValueError:
                    return None
                if not isinstance(psa, dict):
                    return None
                for vst in in_ver:
                    if not isinstance(psa.get(vst), str) or not psa.get(vst):
                        return None
                for sk, sv in psa.items():
                    if isinstance(sv, str) and sv:
                        if prior_stage_archs.get(str(sk), sv) != sv:
                            return None
                        prior_stage_archs[str(sk)] = sv
            unflattened_raw = info.raw_portal_stages - in_ver
            raw_or_leaf.update(unflattened_raw)
            if unflattened_raw and not env_commit_sha:
                return None
            if (
                any(not s.startswith("CPU-") for s in info.all_stages)
                or "native_cuda_dlsym_hook" in info.meta
            ):
                dlsym_flags.append(info.meta.get("native_cuda_dlsym_hook") == "1")
            _merge_meta_summary_into(fused_summary, contrib_g)
        else:
            if not env_commit_sha or not cli_archs or not _archs_ok(info.all_stages, cli_archs):
                return None
            raw_or_leaf.update(info.all_stages)

    if (
        (
            spool_files_count > 0
            and (not env_commit_sha or not cli_archs or not _archs_ok(spool_stages, cli_archs))
        )
        or not has_any_rows
        or len(commits) != 1
        or not fused_summary.host_archs
    ):
        return None

    cur_ver, cli_dlsym = _compute_native_stage_readiness(
        con,
        allowed_host_archs=set(fused_summary.host_archs),
        require_host_arch_match=True,
        groovy_stages=groovy_stages,
        unreconciled_stages=unreconciled_stages,
        expected_so_build_ids=fused_summary.so_build_ids,
    )
    eligible_new = {
        st
        for st in cur_ver
        if st in raw_or_leaf and infer_stage_host_arch(st, groovy_stages) in cli_archs
    }
    if cli_dlsym is not None:
        dlsym_flags.append(cli_dlsym == "1")
    total_unres = cli_unresolved_portals if cli_graph is not None else 0
    final_ver = cur_ver & (prior_verified | eligible_new)
    out_meta = {
        **_format_native_meta_dict(
            fused_summary,
            fused_digests,
            final_ver,
            total_unres,
            groovy_stages,
        ),
        "commit": next(iter(commits)),
        "native_schema": NATIVE_SCHEMA_VERSION,
        "native_cuda_dlsym_hook": "1" if (dlsym_flags and all(dlsym_flags)) else "0",
    }
    if prior_stage_archs:
        merged_sa = json.loads(out_meta["native_stage_archs_json"])
        for st_k in final_ver:
            if st_k in prior_stage_archs:
                merged_sa[st_k] = prior_stage_archs[st_k]
        out_meta["native_stage_archs_json"] = json.dumps(merged_sa, sort_keys=True)
    return out_meta


def _collect_defs(node: ast.AST, prefix: str, rel: str, funcs: set[tuple[str, str]]) -> None:
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            funcs.add((rel, prefix + child.name))
            _collect_defs(child, f"{prefix}{child.name}.<locals>.", rel, funcs)
        elif isinstance(child, ast.ClassDef):
            _collect_defs(child, f"{prefix}{child.name}.", rel, funcs)
        else:
            _collect_defs(child, prefix, rel, funcs)


def enumerate_defs(source_root: str) -> tuple[set[str], set[tuple[str, str]]]:
    funcs: set[tuple[str, str]] = set()
    patterns = read_source_config().get("run", "include", fallback="").split()
    source_root = os.path.realpath(source_root)
    repo_root = (
        os.path.dirname(source_root)
        if os.path.basename(source_root) == "tensorrt_llm"
        else source_root
    )
    top_levels = {p.split("/", 1)[0] for p in patterns}
    prune_top = bool(patterns) and not any(c in top for top in top_levels for c in "*?[")
    for dirpath, dirs, names in os.walk(source_root):
        if dirpath == repo_root and prune_top:
            dirs[:] = [d for d in dirs if d in top_levels]
        for nm in names:
            if not nm.endswith(".py"):
                continue
            full = os.path.join(dirpath, nm)
            rel = canonicalize_path(os.path.abspath(full), repo_root)
            if patterns and not any(fnmatchcase(rel, p) for p in patterns):
                continue
            with contextlib.suppress(OSError, SyntaxError):
                with open(full, encoding="utf-8") as src_fh:
                    _collect_defs(ast.parse(src_fh.read()), "", rel, funcs)
    return {f for f, _ in funcs}, funcs


_CSS = (
    "<style>body{font-family:-apple-system,Segoe UI,sans-serif;margin:24px;font-size:13px}"
    "h1{font-size:20px}a{color:#1a5fb4;text-decoration:none}a:hover{text-decoration:underline}"
    "table{border-collapse:collapse;font-size:12px}td,th{border:1px solid #ddd;padding:3px 8px;text-align:right}"
    "td.l,th.l{text-align:left}th{background:#eee}.mono{font-family:ui-monospace,Menlo,monospace;font-size:12px}"
    ".t{color:#557;font-size:11px}summary{cursor:pointer;font-weight:600}"
    "details{margin:5px 0;border:1px solid #ddd;border-radius:6px;padding:4px 10px}</style>"
)


def _page_name(file: str) -> str:
    return f"{re.sub(r'[^A-Za-z0-9]', '_', file)}-{hashlib.sha1(file.encode('utf-8')).hexdigest()[:10]}.html"


def _summary_header_lines(
    rate_line: str,
    n_tests: int,
    n_files: int,
    n_data_files: int,
    n_native_files: int = 0,
    *,
    with_css: bool = False,
) -> list[str]:
    return (
        [
            f"<!doctype html><meta charset='utf-8'><title>CBTS coverage</title>{_CSS if with_css else ''}",
            "<h1>CBTS function-level coverage (PY_START)</h1>",
            f"<p>{n_tests} tests · {n_files} product files touched · {n_data_files} data files merged.</p>",
        ]
        + (
            [f"<p class='t'>{n_native_files} native files touched.</p>"]
            if n_native_files > 0
            else []
        )
        + ([f"<p><b>{escape(rate_line)}</b></p>"] if rate_line else [])
    )


def write_html_tree(
    out_dir: str,
    con: sqlite3.Connection,
    rate_line: str,
    n_tests: int,
    n_data_files: int,
    n_native_files: int = 0,
) -> None:
    files_dir = os.path.join(out_dir, "files")
    os.makedirs(files_dir, exist_ok=True)
    rows = con.execute(
        "SELECT DISTINCT file, qualname, test FROM touch_rows "
        "WHERE test != '' AND file != ? AND qualname NOT IN (?, ?) ORDER BY file, qualname, test",
        (NATIVE_PORTAL_SENTINEL, NATIVE_TOUCH_QUALNAME, NATIVE_REPORT_ONLY_QUALNAME),
    )
    by_dir: dict[str, list[tuple[str, int, int]]] = defaultdict(list)
    n_py_files = 0
    for file, fgrp in itertools.groupby(rows, key=lambda r: r[0]):
        n_py_files += 1
        funcs: dict[str, list[str]] = defaultdict(list)
        file_tests: set[str] = set()
        for _, qual, test in fgrp:
            funcs[qual].append(test)
            file_tests.add(test)
        h = [
            f"<!doctype html><meta charset='utf-8'><title>{escape(file)}</title>{_CSS}",
            f"<p><a href='../index.html'>&larr; index</a></p><h1 class='mono'>{escape(file)}</h1>",
            f"<p class='t'>{len(funcs)} functions touched</p>",
        ]
        for qual, tests in funcs.items():
            h.append(
                f"<details><summary class='mono'>{escape(qual)} "
                f"<span class='t'>&larr; {len(tests)} tests</span></summary>"
            )
            h.extend(f"<div class='mono t'>{escape(t)}</div>" for t in tests)
            h.append("</details>")
        Path(files_dir, _page_name(file)).write_text("\n".join(h), encoding="utf-8")
        by_dir[os.path.dirname(file)].append((file, len(funcs), len(file_tests)))

    h = _summary_header_lines(
        rate_line, n_tests, n_py_files, n_data_files, n_native_files, with_css=True
    )
    for d in sorted(by_dir):
        flist = by_dir[d]
        h.append(
            f"<details><summary class='mono'>{escape(d or '.')} <span class='t'>({len(flist)} files)</span></summary>"
            "<table><tr><th class='l'>file</th><th>funcs</th><th>tests</th></tr>"
        )
        for f, nf, nt in flist:
            h.append(
                f"<tr><td class='l mono'><a href='files/{_page_name(f)}'>{escape(os.path.basename(f))}</a></td>"
                f"<td>{nf}</td><td>{nt}</td></tr>"
            )
        h.append("</table></details>")
    Path(out_dir, "index.html").write_text("\n".join(h), encoding="utf-8")


def write_summary_html(
    out_dir: str,
    rate_line: str,
    n_tests: int,
    n_files: int,
    n_data_files: int,
    n_native_files: int = 0,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    Path(out_dir, "index.html").write_text(
        "\n".join(_summary_header_lines(rate_line, n_tests, n_files, n_data_files, n_native_files)),
        encoding="utf-8",
    )


def write_json(con: sqlite3.Connection, out_path: str) -> None:
    rows = con.execute(
        "SELECT DISTINCT test, file, qualname FROM touch_rows WHERE test != '' ORDER BY test, file, qualname"
    )
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("{")
        for idx, (test, grp) in enumerate(itertools.groupby(rows, key=lambda r: r[0])):
            items = sorted(f"{fl}::{ql}" for _, fl, ql in grp)
            f.write(("," if idx else "") + f"{json.dumps(test)}:{json.dumps(items)}")
        f.write("}")


@click.command("pystart-report", context_settings={"help_option_names": ["-h", "--help"]})
@click.option(
    "--glob",
    "glob_pattern",
    default=".cbtscov.*.sqlite",
    help="glob for compact leaf or aggregate SQLite inputs",
)
@click.option("--out-sqlite", default=None, help="indexed compact touch DB for the selector")
@click.option(
    "--out-dir",
    default=None,
    help="directory for the summary HTML; add --full-html for per-file pages",
)
@click.option("--full-html", is_flag=True, help="also generate the full per-file HTML report")
@click.option("--out-json", default=None, help="optional full per-test -> [file::qualname] map")
@click.option(
    "--source-root",
    default=None,
    help="source tree; when given, compute file/function coverage rate",
)
@click.option(
    "--native-build-graph",
    "native_build_graph_paths",
    multiple=True,
    help="native_build_graph*.json.gz files to fuse and flatten",
)
def main(
    glob_pattern: str,
    out_sqlite: str | None,
    out_dir: str | None,
    full_html: bool,
    out_json: str | None,
    source_root: str | None,
    native_build_graph_paths: tuple[str, ...],
) -> None:
    """Merge compact CBTS coverage databases into a compact touch DB and reports."""
    if full_html and not out_dir:
        raise click.UsageError("--full-html requires --out-dir")

    sqlite_files, spool_files = _resolve_reducer_inputs(glob_pattern, exclude_output=out_sqlite)
    if not sqlite_files and not spool_files and out_sqlite and os.path.exists(out_sqlite):
        raise click.UsageError(
            f"No published SQLite or spool inputs matched --glob {glob_pattern!r}; "
            f"refusing to overwrite existing {out_sqlite!r}"
        )
    contributors = [_inspect_contributor(p) for p in sqlite_files]
    groovy_stages = (
        parse_stages_from_groovy(gf, include_post_merge=True)
        if source_root and (gf := Path(source_root) / "jenkins" / "L0_Test.groovy").is_file()
        else None
    )

    commit_sha = (os.environ.get("gitlabCommit") or os.environ.get("GIT_COMMIT") or "").strip()
    if not commit_sha and source_root:
        proc = subprocess.run(
            ["git", "-C", str(source_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and _COMMIT_SHA_RE.fullmatch(proc.stdout.strip()):
            commit_sha = proc.stdout.strip()
    env_commit = commit_sha

    if out_sqlite is not None:
        out_target = Path(out_sqlite)
        out_target.parent.mkdir(parents=True, exist_ok=True)
        work_db_path = str(
            out_target.parent
            / f".tmp-cbts-report.{os.getpid()}.{secrets.token_hex(4)}.{out_target.name}"
        )
    else:
        fd, work_db_path = tempfile.mkstemp(prefix="cbts_merge_", suffix=".sqlite")
        os.close(fd)

    con: Optional[sqlite3.Connection] = None
    try:
        con = merge_databases(sqlite_files, work_db_path)
        _, n_spool_files, spool_stages = _ingest_spool_files(con, spool_files)
        n_sqlite_files = len(sqlite_files)
        n_data_files = n_sqlite_files + n_spool_files
        spool_only = n_sqlite_files == 0 and n_spool_files > 0

        unrec_roster = _scan_unreconciled_roster_stages(glob_pattern, sqlite_files, spool_files)
        fuse_mode = any(c.is_aggregate for c in contributors) and (
            any(c.meta.get("native_schema") == NATIVE_SCHEMA_VERSION for c in contributors)
            or bool(native_build_graph_paths)
        )
        n_native_pairs, unresolved_portals, cli_digests, cli_meta_graph = (
            _flatten_graph_paths_streaming(
                con,
                native_build_graph_paths,
                groovy_stages=groovy_stages,
                write_meta=not fuse_mode,
                spool_only=spool_only,
                unreconciled_stages=unrec_roster,
            )
            if native_build_graph_paths
            else (0, 0, {}, None)
        )
        extra_native_meta = (
            _fuse_verified_aggregate_native_meta(
                con,
                contributors,
                cli_graph=cli_meta_graph,
                cli_digests=cli_digests,
                cli_unresolved_portals=unresolved_portals,
                spool_files_count=n_spool_files,
                spool_stages=spool_stages,
                env_commit_sha=env_commit,
                groovy_stages=groovy_stages,
                unreconciled_stages=unrec_roster,
            )
            or {}
            if fuse_mode
            else {}
        )

        py_filter = (NATIVE_PORTAL_SENTINEL, NATIVE_TOUCH_QUALNAME, NATIVE_REPORT_ONLY_QUALNAME)
        n_tests, n_native_files = con.execute(
            "SELECT COUNT(DISTINCT test), COUNT(DISTINCT CASE WHEN file != ? AND qualname IN (?, ?) THEN file END) "
            "FROM touch_rows WHERE test != ''",
            py_filter,
        ).fetchone()
        touched_funcs = {
            (r[0], r[1])
            for r in con.execute(
                "SELECT DISTINCT file, qualname FROM touch_rows WHERE test != '' AND file != ? AND qualname NOT IN (?, ?)",
                py_filter,
            )
        }
        touched_py_files = {f for f, _ in touched_funcs}
        n_files, n_funcs = len(touched_py_files), len(touched_funcs)

        if cli_meta_graph is not None and (
            not fuse_mode or extra_native_meta.get("native_schema") == NATIVE_SCHEMA_VERSION
        ):
            print(
                f"CBTS native {NATIVE_SCHEMA_VERSION}: fused {len(cli_digests) or 1} graph(s) "
                f"(archs={sorted(cli_meta_graph.host_archs)}) -> flattened {n_native_pairs} "
                f"(case_stage, file) pairs across {n_native_files}/{len(cli_meta_graph.known_files)} "
                f"native files ({unresolved_portals} unresolved portal(s))"
            )
        elif extra_native_meta.get("native_schema") == NATIVE_SCHEMA_VERSION:
            archs_out = json.loads(extra_native_meta.get("native_host_archs_json", "[]"))
            print(
                f"CBTS native {NATIVE_SCHEMA_VERSION}: merged aggregate metadata (archs={archs_out}) -> "
                f"{n_native_files} native files touched"
            )

        print(
            f"CBTS PY_START: merged {n_data_files} data files -> "
            f"{n_tests} tests, {n_files} product files, {n_funcs} functions touched"
        )
        n_meta, n_unsafe = con.execute(
            "SELECT COUNT(*), COALESCE(SUM(CASE WHEN outcome IS NULL OR outcome != 'passed' "
            "OR tainted != 0 THEN 1 ELSE 0 END), 0) FROM test_case_meta WHERE test != ''"
        ).fetchone()
        print(
            f"CBTS completeness: {n_meta} (test, stage) rows, {n_unsafe} not safe to skip (non-passed or tainted)"
        )

        meta: dict[str, str] = {
            "schema_version": SCHEMA_VERSION,
            "tests": str(n_tests),
            "files": str(n_files),
            "functions": str(n_funcs),
            "native_files": str(n_native_files),
        }
        if env_commit:
            meta["commit"] = env_commit
        if spool_only:
            meta["spool_only"] = "1"
        meta.update(extra_native_meta)

        rate_line = ""
        if source_root:
            coverable_files, all_funcs = enumerate_defs(source_root)
            touched_files = touched_py_files & coverable_files
            touched_in_scope = touched_funcs & all_funcs
            fr = 100.0 * len(touched_files) / len(coverable_files) if coverable_files else 0.0
            qr = 100.0 * len(touched_in_scope) / len(all_funcs) if all_funcs else 0.0
            rate_line = (
                f"coverage rate: files {len(touched_files)}/{len(coverable_files)} ({fr:.1f}%), "
                f"functions {len(touched_in_scope)}/{len(all_funcs)} ({qr:.1f}%)"
            )
            print(rate_line)
            meta.update(
                {
                    "file_rate_pct": f"{fr:.2f}",
                    "func_rate_pct": f"{qr:.2f}",
                    "total_files": str(len(coverable_files)),
                    "total_functions": str(len(all_funcs)),
                }
            )

        con.executemany("INSERT OR REPLACE INTO meta VALUES (?, ?)", list(meta.items()))
        con.commit()
        if out_json:
            write_json(con, out_json)
            print(f"wrote {out_json}")
        if out_dir:
            if full_html:
                write_html_tree(out_dir, con, rate_line, n_tests, n_data_files, n_native_files)
            else:
                write_summary_html(
                    out_dir, rate_line, n_tests, n_files, n_data_files, n_native_files
                )
            print(f"wrote {out_dir}/index.html")
        con.close()
        con = None
        if out_sqlite is not None:
            os.replace(work_db_path, out_sqlite)
            print(f"wrote {out_sqlite}")
    finally:
        if con is not None:
            con.close()
        with contextlib.suppress(OSError):
            if os.path.exists(work_db_path):
                os.unlink(work_db_path)


if __name__ == "__main__":
    main()
