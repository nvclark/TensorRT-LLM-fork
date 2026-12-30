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
import gc
import glob
import gzip
import hashlib
import itertools
import json
import os
import re
import secrets
import shutil
import sqlite3
import subprocess
import sys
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
    canonicalize_path,
    merge_databases,
    read_only_uri,
)
from cbts.coverage.collection.native_build_graph import NativeBuildGraph
from cbts.coverage.collection.native_runtime import (
    NATIVE_META_TOUCH_QUALNAME,
    NATIVE_PORTAL_SENTINEL,
    NATIVE_TOUCH_QUALNAME,
)
from cbts.coverage.collection.pystart import read_source_config
from cbts.coverage.collection.toolchain_probe import ToolchainFacts, merge_toolchain_facts
from cbts.coverage.selection.touch_db import (
    NATIVE_SCHEMA_VERSION,
    _is_potentially_in_repo_portal,
    query_native_touch_stages,
    query_untainted_native_stages,
    stage_family,
)

_COMMIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_ATTEMPT_TAG_RE = re.compile(
    r"(?:^|[._/-])((?:pod-\d+-)?attempt-\d+|pod-\d+|att\d+)(?:$|[._/-])", re.IGNORECASE
)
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


def _merge_meta_summary_into(acc: NativeBuildGraph, src: NativeBuildGraph) -> None:
    acc.known_files.update(src.known_files)
    acc.host_archs.update(src.host_archs)
    acc.dlopen_initializer_files.update(src.dlopen_initializer_files)
    acc.weak_hook_symbols.update(src.weak_hook_symbols)
    if src.commit.strip() and not acc.commit:
        acc.commit = src.commit.strip().lower()
    for fam, fset in src.mv2_family_files.items():
        if fset:
            acc.mv2_family_files.setdefault(fam, set()).update(fset)
    if (
        tf := merge_toolchain_facts(_graph_toolchain_facts(acc), _graph_toolchain_facts(src))
    ) is not None:
        acc.toolchain_facts = tf.to_dict()


def _union_same_host_subgraphs(
    subs: Sequence[NativeBuildGraph], inc_reason: str = ""
) -> NativeBuildGraph:
    reason = inc_reason or next(
        (s.incomplete_host_reason for s in subs if s.incomplete_host_reason), ""
    )
    if len(subs) == 1 and not reason:
        return subs[0]
    out = NativeBuildGraph(incomplete_host_reason=reason)
    for s in subs:
        _merge_meta_summary_into(out, s)
        for k, v in s.object_files.items():
            out.object_files.setdefault(k, set()).update(v)
        for k, v in s.object_forward_deps.items():
            out.object_forward_deps.setdefault(k, set()).update(v)
        for k, v in s.portal_to_objects.items():
            out.portal_to_objects.setdefault(k, set()).update(v)
    if reason:
        out.known_files.clear()
        out.object_files.clear()
        out.object_forward_deps.clear()
        out.portal_to_objects.clear()
    return out


def _extract_host_subgraph(graph: NativeBuildGraph, host_arch: str) -> NativeBuildGraph:
    sub = graph.extract_host_subgraph(host_arch)
    if graph.commit and not sub.commit:
        sub.commit = graph.commit
    if any(not v for v in sub.mv2_family_files.values()):
        sub.mv2_family_files = {k: set(v) for k, v in sub.mv2_family_files.items() if v}
    return sub


def _compute_single_graph_digest(g: NativeBuildGraph) -> str:
    """Incrementally hash canonical `NativeBuildGraph` contents with O(1) extra memory."""
    h = hashlib.sha256()
    for s in (g.host_archs, g.known_files, g.dlopen_initializer_files, g.weak_hook_symbols):
        h.update(f"{len(s)}:".encode() + "\0".join(sorted(s)).encode() + b"\n")
    for m in (g.object_files, g.object_forward_deps, g.portal_to_objects, g.mv2_family_files):
        nz = {k: v for k, v in m.items() if v}
        h.update(f"{len(nz)}:".encode())
        for k in sorted(nz):
            h.update(f"{k}={','.join(sorted(nz[k]))}\0".encode())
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


def _load_raw_graph(path: str | os.PathLike[str]) -> Optional[NativeBuildGraph]:
    try:
        g = NativeBuildGraph.load_json_gz(path)
    except Exception as exc:
        click.echo(f"[cbts] warning: ignoring unusable native build graph {path}: {exc}", err=True)
        return None
    if g.incomplete_host_reason:
        click.echo(
            f"[cbts] warning: withholding incomplete host graph {path}: {g.incomplete_host_reason}",
            err=True,
        )
    return g


def _iter_host_subgraphs(
    items: Sequence[GraphSource],
    withheld_dlopen_out: Optional[set[str]] = None,
    withheld_gen_archs_out: Optional[set[str]] = None,
    expected_commit: str = "",
    require_stamped_commit: bool = False,
) -> Iterator[tuple[Optional[str], NativeBuildGraph, bool]]:
    """Yield `(host_arch, sub_graph, disposable)` one host at a time for paths or instances."""
    if not items:
        return
    exp_c = expected_commit.strip().lower()
    seen_c: set[str] = set()
    saw_unstamped = False

    def _chk_c(rg: NativeBuildGraph) -> int:
        nonlocal saw_unstamped
        rc_s = rg.commit.strip().lower()
        if rc_s:
            if exp_c and rc_s != exp_c:
                return 0
            seen_c.add(rc_s)
        else:
            if require_stamped_commit and exp_c:
                return 0
            saw_unstamped = True
        return -1 if (len(seen_c) > 1 or (seen_c and saw_unstamped)) else 1

    def _rec_withheld(rsn: str, arch_w: Optional[str], dl_fs: Iterable[str]) -> None:
        if rsn:
            if withheld_dlopen_out is not None:
                withheld_dlopen_out.update(dl_fs)
            if rsn.startswith("unverified_generated_input") and withheld_gen_archs_out is not None:
                withheld_gen_archs_out.add(arch_w or "*")

    all_paths = all(isinstance(it, (str, os.PathLike)) for it in items)
    if all_paths:
        paths = [os.fspath(it) for it in items]  # type: ignore[arg-type]
        peeked = [_peek_json_gz_host_archs(p) for p in paths]
        if all(a is not None and len(a) == 1 for a in peeked) and len(
            {next(iter(a)) for a in peeked if a}
        ) == len(paths):
            staged_subs: list[tuple[str, NativeBuildGraph]] = []
            for arch, gpath in sorted(
                ((next(iter(a)), p) for a, p in zip(peeked, paths) if a), key=lambda x: x[0]
            ):
                gc.collect()
                if (raw_g := _load_raw_graph(gpath)) is not None:
                    ck_r = _chk_c(raw_g)
                    if ck_r < 0:
                        return
                    if ck_r == 0:
                        del raw_g
                        continue
                    sub_g = _extract_host_subgraph(raw_g, arch)
                    if raw_g.incomplete_host_reason and not sub_g.incomplete_host_reason:
                        sub_g.incomplete_host_reason = raw_g.incomplete_host_reason
                    staged_subs.append((arch, sub_g))
                    del raw_g
            for arch, sub_g in staged_subs:
                if sub_g.incomplete_host_reason:
                    _rec_withheld(
                        sub_g.incomplete_host_reason, arch, sub_g.dlopen_initializer_files
                    )
                yield arch, sub_g, True
            return
    caller_ids = {id(it) for it in items if isinstance(it, NativeBuildGraph)}
    loaded: list[NativeBuildGraph] = []
    tainted_archs: dict[str, str] = {}
    hostless_inc = ""
    for it in items:
        pk = None if isinstance(it, NativeBuildGraph) else _peek_json_gz_host_archs(it)
        g = it if isinstance(it, NativeBuildGraph) else _load_raw_graph(it)
        if g is None:
            for pa in pk or ():
                tainted_archs.setdefault(pa, "unreadable_graph")
            continue
        ck_g = _chk_c(g)
        if ck_g < 0:
            return
        if ck_g == 0:
            continue
        for ha_k, hm_v in g.per_host_meta.items():
            if isinstance(hm_v, dict) and (hr := str(hm_v.get("incomplete_host_reason") or "")):
                tainted_archs.setdefault(ha_k, hr)
        if g.incomplete_host_reason:
            if g.host_archs:
                for ha in g.host_archs:
                    tainted_archs.setdefault(ha, g.incomplete_host_reason)
            else:
                hostless_inc = hostless_inc or g.incomplete_host_reason
        loaded.append(g)
    if all_paths and any(bool(rg.host_archs or rg.per_host_meta) for rg in loaded):
        loaded = [rg for rg in loaded if rg.host_archs or rg.per_host_meta]
    if not loaded:
        return
    seen_ok_ha: set[str] = set()
    saw_ok_hl = False
    arch_counts: dict[str, int] = defaultdict(int)
    for rg in loaded:
        for ha_c in {*rg.host_archs, *rg.per_host_meta}:
            arch_counts[ha_c] += 1
        ok_ha = {
            a
            for a in (*rg.host_archs, *rg.per_host_meta)
            if not rg.incomplete_host_reason
            and not str((rg.per_host_meta.get(a) or {}).get("incomplete_host_reason") or "")
        }
        ok_hl = (
            not ok_ha
            and not rg.incomplete_host_reason
            and bool(rg.known_files or rg.object_files or rg.portal_to_objects)
        )
        if (seen_ok_ha & ok_ha) or (saw_ok_hl and ok_hl):
            return
        seen_ok_ha, saw_ok_hl = seen_ok_ha | ok_ha, saw_ok_hl or ok_hl
    has_host_conflict = any(cnt_a > 1 for cnt_a in arch_counts.values()) or (
        not arch_counts and len(loaded) > 1
    )
    if not has_host_conflict:
        for rg in loaded:
            for ha_k, hm_v in rg.per_host_meta.items():
                if isinstance(hm_v, dict) and (hr := str(hm_v.get("incomplete_host_reason") or "")):
                    _rec_withheld(hr, ha_k, hm_v.get("dlopen_initializer_files", ()))
            if rg.incomplete_host_reason:
                for ha in rg.host_archs or (None,):
                    _rec_withheld(rg.incomplete_host_reason, ha, rg.dlopen_initializer_files)
    all_archs = sorted(arch_counts)
    if not all_archs:
        merged = (
            _union_same_host_subgraphs(loaded, hostless_inc)
            if len(loaded) == 1
            else NativeBuildGraph(
                incomplete_host_reason=hostless_inc or "conflicting_same_host_graphs"
            )
        )
        yield None, merged, id(merged) not in caller_ids
        return
    for arch in all_archs:
        subs_a = [
            _extract_host_subgraph(rg, arch)
            for rg in loaded
            if arch in rg.host_archs or arch in rg.per_host_meta
        ]
        inc_a = tainted_archs.get(arch) or hostless_inc
        if len(subs_a) > 1:
            sub = NativeBuildGraph(
                host_archs={arch}, incomplete_host_reason=inc_a or "conflicting_same_host_graphs"
            )
        else:
            sub = _union_same_host_subgraphs(subs_a, inc_a)
            if sub.incomplete_host_reason and not has_host_conflict:
                _rec_withheld(sub.incomplete_host_reason, arch, sub.dlopen_initializer_files)
        yield arch, sub, id(sub) not in caller_ids


def _attempt_id_for_file(path: str | Path) -> str:
    rp = os.path.realpath(path)
    dname, bname = os.path.dirname(rp), os.path.basename(rp)
    m = _ATTEMPT_TAG_RE.search(bname) or _ATTEMPT_TAG_RE.search(dname)
    return f"{dname}::{m.group(1).lower() if m else 'default'}"


def _groovy_stage_has_arch(sname: str, groovy_stages: Mapping[str, Stage] | None) -> bool:
    if not groovy_stages:
        return False
    st = groovy_stages.get(sname) or groovy_stages.get(sname.removesuffix("-cbts"))
    return bool(st is not None and getattr(st, "cpu_arch", ""))


def _resolve_stage_arch(
    sname: str,
    groovy_stages: Mapping[str, Stage] | None,
    rec_map: Mapping[str, str] | None = None,
) -> str:
    if rec_map:
        if hit := (rec_map.get(sname) or rec_map.get(sname.removesuffix("-cbts"))):
            if not _groovy_stage_has_arch(sname, groovy_stages):
                return hit
    return infer_stage_host_arch(sname, groovy_stages)


def _proc_verdict(
    d: Mapping[str, str],
) -> tuple[Optional[str], Optional[str], Optional[str], Optional[str], Optional[str]]:
    rc, rd, rti, rtp, rtf = (
        d.get("cbts_cuda_probe"),
        d.get("cbts_cuda_dlsym") or d.get("cbts_dlsym_hook"),
        d.get("cbts_torch_imported"),
        d.get("cbts_torch_probe"),
        d.get("cbts_torch_failed"),
    )
    if isinstance(fv := _load_json_obj(d.get("cbts_final_verdict"), dict), dict):
        return (
            "0" if "0" in (fv.get("cuda"), rc) else (fv.get("cuda") or rc),
            "0" if "0" in (fv.get("dlsym"), rd) else (fv.get("dlsym") or rd),
            "1" if "1" in (fv.get("torch_imp"), rti) else (fv.get("torch_imp") or rti),
            "0" if "0" in (fv.get("torch_probe"), rtp) else (fv.get("torch_probe") or rtp),
            "1" if "1" in (fv.get("torch_fail"), rtf) else (fv.get("torch_fail") or rtf),
        )
    return rc, rd, rti, rtp, rtf


def _compute_native_stage_readiness(
    con: sqlite3.Connection,
    *,
    allowed_host_archs: set[str],
    require_host_arch_match: bool,
    groovy_stages: Mapping[str, Stage] | None = None,
    spool_only: bool = False,
    prior_stage_archs: Mapping[str, str] | None = None,
    expected_commit: str = "",
    expected_roster: Mapping[str, Any] | None = None,
    require_roster: bool = True,
) -> tuple[set[str], Optional[str]]:
    if spool_only:
        return set(), "0"
    exp_c = expected_commit.strip().lower()
    roster_stages: dict[str, Any] | None = None
    roster_vetoed: set[str] = set()
    if expected_roster is not None:
        raw_rs = expected_roster.get("stages") if "stages" in expected_roster else expected_roster
        if isinstance(raw_rs, list):
            roster_stages = {str(s): 1 for s in raw_rs if s}
        elif isinstance(raw_rs, Mapping):
            roster_stages = {str(k): v for k, v in raw_rs.items()}
        raw_vt = (
            expected_roster.get("vetoed_stages") if isinstance(expected_roster, Mapping) else None
        )
        if isinstance(raw_vt, list):
            roster_vetoed = {str(s) for s in raw_vt if s}
            roster_vetoed |= {
                re.sub(r"(?:-cbts|-attempt-\d+)+$", "", s) for s in list(roster_vetoed)
            }
    elif require_roster:
        roster_stages = {}
    procs_by_stage: dict[int, list[tuple[int, str]]] = defaultdict(list)
    for pid, puid, sid in con.execute("SELECT id, uid, stage_id FROM process"):
        procs_by_stage[int(sid)].append((int(pid), str(puid)))

    diag_by_proc: dict[int, dict[str, str]] = defaultdict(dict)
    with contextlib.suppress(sqlite3.OperationalError):
        for pid, k, v in con.execute("SELECT process_id, key, value FROM process_diagnostic"):
            diag_by_proc[int(pid)][str(k)] = str(v)

    stages_with_results = {
        int(r[0])
        for r in con.execute(
            "SELECT DISTINCT cs.stage_id FROM test_result tr "
            "JOIN case_stage cs ON cs.id = tr.case_stage_id"
        )
    }
    all_db_stages = [
        (int(sid), str(sn))
        for sid, sn in con.execute("SELECT id, name FROM stage WHERE name != ''")
    ]
    untainted_ids = {int(sid) for sid, _ in query_untainted_native_stages(con)}
    verified: set[str] = set()
    vetoed_canons = {
        re.sub(r"(?:-cbts|-attempt-\d+)+$", "", sn)
        for sid, sn in all_db_stages
        if sid not in untainted_ids
    }
    from cbts.blocks import load_groovy_cbts_stage_filters

    excl_cbts_stages, non_cbts_markers = load_groovy_cbts_stage_filters(
        (
            Path("jenkins/L0_Test.groovy"),
            Path("llm/jenkins/L0_Test.groovy"),
            Path(__file__).resolve().parents[6] / "jenkins/L0_Test.groovy",
        ),
        extra_excluded_env=os.environ.get("CBTS_EXCLUDE_STAGES", ""),
    )
    vetoed_families = {
        fam_v
        for v in roster_vetoed
        if v
        and v != "*"
        and v not in excl_cbts_stages
        and not any(_mk in v for _mk in non_cbts_markers)
        for v_c in (re.sub(r"(?:-cbts|-attempt-\d+)+$", "", v),)
        if v_c not in excl_cbts_stages
        for fam_v in (stage_family(v_c),)
        if fam_v
    }
    for sid, sname in all_db_stages:
        canon_sn = re.sub(r"(?:-cbts|-attempt-\d+)+$", "", sname)
        if sid not in untainted_ids or canon_sn in vetoed_canons:
            continue
        if require_host_arch_match and (
            not (harch := _resolve_stage_arch(sname, groovy_stages, prior_stage_archs))
            or harch not in allowed_host_archs
        ):
            vetoed_canons.add(canon_sn)
            continue
        real_procs = [
            (p, u)
            for p, u in procs_by_stage.get(sid, [])
            if diag_by_proc.get(p, {}).get("cbts_auxiliary") != "1"
        ]
        if (
            not real_procs
            or sid not in stages_with_results
            or not any("/cbts_native_spool" not in u for _, u in real_procs)
        ):
            if real_procs:
                vetoed_canons.add(canon_sn)
            continue
        by_att: dict[str, list[tuple[int, str]]] = defaultdict(list)
        for p, u in real_procs:
            att_k = diag_by_proc.get(p, {}).get("cbts_attempt_id") or (
                m_a.group(1).lower() if (m_a := _ATTEMPT_TAG_RE.search(u)) else "default"
            )
            by_att[att_k].append((p, u))

        def _att_ready(att_procs: list[tuple[int, str]]) -> bool:
            exp_toks: set[str] = set()
            obs_toks: set[str] = set()
            exp_ch = obs_ch = uncl_sp = untok_exp = exp_mpi = obs_mpi = 0
            uncl_zero_sp = spmd_att_cnt = max_spmd = 0
            spmd_ranks_seen: set[int] = set()
            att_bcommits = {
                (diag_by_proc.get(px, {}).get("cbts_build_commit") or "").strip().lower()
                for px, _ in att_procs
                if (diag_by_proc.get(px, {}).get("cbts_build_commit") or "").strip()
            }
            if len(att_bcommits) > 1:
                return False
            must_have_bcommit = bool(exp_c and (require_roster or att_bcommits))
            for p, u in att_procs:
                pd = diag_by_proc.get(p, {})
                b_c = (pd.get("cbts_build_commit") or "").strip().lower()
                if exp_c and ((must_have_bcommit and not b_c) or (b_c and b_c != exp_c)):
                    return False
                is_sp = "/cbts_native_spool/" in u
                st_v = pd.get("cbts_spawn_token") or ""
                if st_v:
                    obs_toks.add(st_v)
                is_uncl_c = not st_v and pd.get("cbts_c_subproc") == "1"
                if st_v or is_uncl_c:
                    obs_ch += 1
                uncl_sp += int(is_uncl_c)
                if is_sp:
                    if (
                        not st_v
                        and pd.get("cbts_c_subproc") != "1"
                        and pd.get("cbts_spool_zero_hit") == "1"
                    ):
                        uncl_zero_sp += 1
                    sp_sub = int(pd.get("cbts_spool_subprocs") or 0)
                    exp_ch += sp_sub
                    untok_exp += sp_sub
                    continue
                raw_spmd = pd.get("cbts_spmd_world_size") or "0"
                if not raw_spmd.isdigit():
                    return False
                spmd_v = int(raw_spmd)
                if spmd_v > 1 and not st_v and pd.get("cbts_c_subproc") != "1":
                    spmd_att_cnt += 1
                    max_spmd = max(max_spmd, spmd_v)
                    raw_rk = pd.get("cbts_spmd_rank") or ""
                    if raw_rk:
                        if (
                            not raw_rk.isdigit()
                            or int(raw_rk) >= spmd_v
                            or int(raw_rk) in spmd_ranks_seen
                        ):
                            return False
                        spmd_ranks_seen.add(int(raw_rk))
                ec_v = int(pd.get("cbts_expected_children") or 0)
                exp_ch += ec_v
                raw_mpi = pd.get("cbts_expected_mpi_workers") or "0"
                if not raw_mpi.isdigit():
                    return False
                exp_mpi += int(raw_mpi)
                obs_mpi += int(pd.get("cbts_mpi_worker") == "1")
                proc_toks: set[str] = set()
                if raw_et := pd.get("cbts_expected_spawns_json"):
                    if (pet := _load_json_obj(raw_et, list)) is None:
                        return False
                    proc_toks = {str(x) for x in pet if x}
                    exp_toks |= proc_toks
                untok_exp += max(0, ec_v - len(proc_toks))
            return not (
                (exp_toks - obs_toks)
                or obs_ch < exp_ch
                or uncl_sp < untok_exp
                or uncl_zero_sp > 0
                or (exp_mpi > 0 and obs_mpi < exp_mpi)
                or (max_spmd > 1 and spmd_att_cnt < max_spmd)
                or (spmd_ranks_seen and len(spmd_ranks_seen) < max_spmd)
            )

        if (
            "*" in roster_vetoed
            or sname in roster_vetoed
            or canon_sn in roster_vetoed
            or stage_family(canon_sn) in vetoed_families
        ):
            vetoed_canons.add(canon_sn)
            continue
        req_w = 0
        if roster_stages is not None:
            r_spec = roster_stages.get(sname, roster_stages.get(canon_sn))
            if r_spec is None:
                vetoed_canons.add(canon_sn)
                continue
            req_w = (
                int(r_spec)
                if isinstance(r_spec, int)
                else int(r_spec.get("workers") or 0)
                if isinstance(r_spec, Mapping)
                else 0
            )
            req_ts = (
                {str(t) for t in (r_spec.get("tests") or ()) if t}
                if isinstance(r_spec, Mapping)
                else set()
            )
            req_leaves = set()
            if isinstance(r_spec, Mapping):
                for raw_lf in r_spec.get("leaves") or ():
                    if raw_lf:
                        lf_s = str(raw_lf)
                        for pfx_s in (f"{sname}/", f"{canon_sn}/"):
                            if lf_s.startswith(pfx_s):
                                lf_s = lf_s[len(pfx_s) :]
                                break
                        req_leaves.add(lf_s)
            if req_ts or req_leaves:
                obs_ts = {
                    str(r_t[0])
                    for r_t in con.execute(
                        "SELECT cs.test FROM test_result tr JOIN case_stage cs ON cs.id = tr.case_stage_id "
                        "WHERE cs.stage_id = ? AND cs.test != '' AND tr.outcome != 'skipped'",
                        (sid,),
                    )
                }
                if (req_ts - obs_ts) or not all(
                    any(
                        ot == lf
                        or ot.endswith((f"::{lf}", f"/{lf}"))
                        or ot.split("[", 1)[0].endswith((f"::{lf}", f"/{lf}"))
                        or (lf.endswith(".py") and (ot.startswith(f"{lf}::") or f"/{lf}::" in ot))
                        for ot in obs_ts
                    )
                    for lf in req_leaves
                ):
                    vetoed_canons.add(canon_sn)
                    continue
        if not all(
            _att_ready(ap)
            and (
                req_w <= 0
                or sum(
                    1
                    for p_w, u_w in ap
                    if "/cbts_native_spool" not in u_w
                    and not (diag_by_proc.get(p_w, {}).get("cbts_spawn_token") or "")
                    and diag_by_proc.get(p_w, {}).get("cbts_c_subproc") != "1"
                )
                >= req_w
            )
            for ap in by_att.values()
        ):
            vetoed_canons.add(canon_sn)
            continue
        is_cpu = sname.startswith("CPU-")
        if not all(
            (d := diag_by_proc.get(p, {})).get("cbts_native_final") == "1"
            and (vd := _proc_verdict(d))[4] != "1"
            and (
                ("/cbts_native_spool" in u and (is_cpu or vd[1] == "1"))
                or (is_cpu and vd[0] in ("1", "0"))
                or (vd[0] == "1" and vd[1] == "1" and (vd[3] == "1" or vd[2] == "0"))
            )
            for p, u in real_procs
        ):
            vetoed_canons.add(canon_sn)
            continue
        verified.add(sname)
    verified = {
        sn for sn in verified if re.sub(r"(?:-cbts|-attempt-\d+)+$", "", sn) not in vetoed_canons
    }
    if require_roster and expected_roster is None:
        verified = set()

    gpu_stages = [(sid, sn) for sid, sn in all_db_stages if not sn.startswith("CPU-")]
    ver_gpu_stages = [(sid, sn) for sid, sn in gpu_stages if sn in verified]
    gpu_py_procs = [
        pid
        for sid, _ in (ver_gpu_stages or gpu_stages)
        for pid, puid in procs_by_stage.get(sid, [])
        if (d := diag_by_proc.get(pid, {})).get("cbts_auxiliary") != "1"
        and ("/cbts_native_spool" not in puid or _proc_verdict(d)[1] is not None)
    ]
    dlsym_flag = (
        (
            "1"
            if all(_proc_verdict(diag_by_proc.get(p, {}))[1] == "1" for p in gpu_py_procs)
            else "0"
        )
        if gpu_py_procs
        else None
    )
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
    allow_unk_union: bool,
    unk_resolved_del: set[tuple[int, int]],
    sym_rows: Sequence[tuple[int, str]],
    sym_cache: dict[tuple[str, str], int],
    allow_hostless: bool = False,
    batch_size: int = _STREAM_BATCH_SIZE,
) -> int:
    """Stream-expand `<native_portal>` rows matching `harch` in bounded SQLite batches."""
    if not harch and not allow_hostless:
        return 0
    touch_batch: list[tuple[int, int]] = []
    del_batch: list[tuple[int, int]] = []
    unresolved_portals = 0
    del_sql = "DELETE FROM touch WHERE case_stage_id = ? AND symbol_id = ?"
    tc_facts = _graph_toolchain_facts(target_graph)

    for sym_id, pkey in sym_rows:
        cs_ids = [
            int(r[0])
            for r in con.execute("SELECT case_stage_id FROM touch WHERE symbol_id = ?", (sym_id,))
        ]
        matching = [c for c in cs_ids if cs_arch_map.get(c, "") == harch] if harch else []
        unk_matching = (
            [c for c in cs_ids if cs_arch_map.get(c, "") == ""]
            if (harch and allow_unk_union)
            else (list(cs_ids) if not harch else [])
        )
        if not matching and not unk_matching:
            continue
        is_meta_op = pkey.startswith(("torch_op_meta:", "cuda_kernel_meta:"))
        lkey = pkey.replace("_meta:", ":", 1) if is_meta_op else pkey
        tqual = NATIVE_META_TOUCH_QUALNAME if is_meta_op else NATIVE_TOUCH_QUALNAME
        fpaths = target_graph.files_for_portal(lkey, host_arch=harch)
        if not fpaths or not target_graph.is_verified_portal_match(lkey, host_arch=harch):
            if _is_potentially_in_repo_portal(pkey, tc_facts):
                unresolved_portals += len(matching)
            continue
        if missing := [(fp, tqual) for fp in fpaths if (fp, tqual) not in sym_cache]:
            _ensure_file_symbol_ids(con, missing, sym_cache)
        nsids = [sym_cache[(fp, tqual)] for fp in fpaths if (fp, tqual) in sym_cache]
        for cs_id in matching:
            touch_batch.extend((cs_id, nsid) for nsid in nsids)
            del_batch.append((cs_id, sym_id))
            if len(touch_batch) >= batch_size:
                con.executemany(_INS_TOUCH_SQL, touch_batch)
                touch_batch.clear()
        for cs_id in unk_matching:
            touch_batch.extend((cs_id, nsid) for nsid in nsids)
            unk_resolved_del.add((cs_id, sym_id))
            if len(touch_batch) >= batch_size:
                con.executemany(_INS_TOUCH_SQL, touch_batch)
                touch_batch.clear()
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
    all_stages: Iterable[str] = (),
    prior_stage_archs: Mapping[str, str] | None = None,
) -> dict[str, str]:
    mv2 = {k: sorted(v) for k, v in sorted(summary.mv2_family_files.items()) if v}
    stage_archs = {
        st: ha
        for st in sorted(set(verified_stages) | set(all_stages))
        if (ha := _resolve_stage_arch(st, groovy_stages, prior_stage_archs))
    }
    out = {
        "native_host_archs_json": json.dumps(sorted(summary.host_archs)),
        "native_graph_digests_json": json.dumps(dict(digests), sort_keys=True),
        "native_known_files_json": json.dumps(sorted(summary.known_files)),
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
    return out


def _flatten_graph_paths_streaming(
    con: sqlite3.Connection,
    graphs: GraphSource | Sequence[GraphSource],
    *,
    groovy_stages: Mapping[str, Stage] | None = None,
    write_meta: bool = True,
    spool_only: bool = False,
    diagnostic_only: bool = False,
    allow_hostless_report: bool = False,
    prior_stage_archs: Mapping[str, str] | None = None,
    expected_commit: str = "",
    require_stamped_commit: bool = True,
    expected_roster: Mapping[str, Any] | None = None,
    require_roster: bool = True,
    batch_size: int = _STREAM_BATCH_SIZE,
) -> tuple[int, int, dict[str, str], Optional[NativeBuildGraph]]:
    """Single unified engine flattening pre-loaded `NativeBuildGraph`(s) or `.json.gz` path(s)."""
    seq: Sequence[GraphSource] = (
        (graphs,) if isinstance(graphs, (NativeBuildGraph, str, os.PathLike)) else graphs
    )
    if not seq:
        return 0, 0, {}, None
    db_c_row = con.execute("SELECT value FROM meta WHERE key = 'commit'").fetchone()
    eff_exp_c = expected_commit.strip().lower() or (
        str(db_c_row[0]).strip().lower() if db_c_row and db_c_row[0] else ""
    )

    nat_cnt_sql = (
        "SELECT COUNT(*) FROM touch JOIN symbol ON symbol.id = "
        "touch.symbol_id WHERE symbol.qualname IN (?, ?)"
    )
    before_pairs = int(
        con.execute(nat_cnt_sql, (NATIVE_TOUCH_QUALNAME, NATIVE_META_TOUCH_QUALNAME)).fetchone()[0]
    )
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
        for cs_id, r in (
            (int(r[0]), str(r[1]))
            for r in con.execute(
                "SELECT case_stage.id, stage.name FROM case_stage JOIN stage ON stage.id = case_stage.stage_id"
            )
        ):
            cs_arch_map[cs_id] = _resolve_stage_arch(r, groovy_stages, prior_stage_archs)
        sym_cache = {
            (str(f), str(q)): int(i)
            for f, q, i in con.execute(
                "SELECT f.path, s.qualname, s.id FROM symbol s JOIN file f ON "
                "s.file_id = f.id WHERE s.qualname IN (?, ?)",
                (NATIVE_TOUCH_QUALNAME, NATIVE_META_TOUCH_QUALNAME),
            )
        }

    meta_summary = NativeBuildGraph()
    digests: dict[str, str] = {}
    withheld_dlopen: set[str] = set()
    withheld_gen_archs: set[str] = set()
    unresolved_portals = loaded_count = 0
    subgraphs = [
        t
        for t in _iter_host_subgraphs(
            seq,
            withheld_dlopen,
            withheld_gen_archs,
            eff_exp_c,
            require_stamped_commit and bool(expected_commit.strip()),
        )
        if not t[1].incomplete_host_reason
    ]
    all_cli_archs = {a for a, _, _ in subgraphs if a is not None}
    unk_resolved_del: set[tuple[int, int]] = set()
    for arch, sub_g, disposable in subgraphs:
        loaded_count += 1
        if arch is not None:
            digests[arch] = _compute_single_graph_digest(sub_g)
        if portal_file_id is not None and (
            arch is not None or (allow_hostless_report and not all_cli_archs)
        ):
            unresolved_portals += _stream_expand_host_graph(
                con,
                sub_g,
                harch=arch,
                cs_arch_map=cs_arch_map,
                allow_unk_union=allow_hostless_report,
                unk_resolved_del=unk_resolved_del,
                sym_rows=sym_rows,
                sym_cache=sym_cache,
                allow_hostless=(allow_hostless_report and not all_cli_archs),
                batch_size=batch_size,
            )
        if disposable:
            sub_g.portal_to_objects.clear()
            sub_g.object_files.clear()
            sub_g.object_forward_deps.clear()
        _merge_meta_summary_into(meta_summary, sub_g)
        del sub_g
        gc.collect()

    if withheld_dlopen:
        meta_summary.dlopen_initializer_files |= withheld_dlopen

    if loaded_count == 0:
        if (
            not diagnostic_only
            and not spool_only
            and not allow_hostless_report
            and (withheld_dlopen or withheld_gen_archs)
        ):
            if withheld_dlopen:
                prev_dl = (
                    _parse_json_set(str(r_dl[0]))
                    if (
                        r_dl := con.execute(
                            "SELECT value FROM meta WHERE key = 'native_dlopen_files_json'"
                        ).fetchone()
                    )
                    else None
                )
                con.execute(
                    "INSERT OR REPLACE INTO meta VALUES (?, ?)",
                    (
                        "native_dlopen_files_json",
                        json.dumps(sorted(withheld_dlopen | (prev_dl or set()))),
                    ),
                )
            if withheld_gen_archs:
                prev_ga = (
                    _parse_json_set(str(r_ga[0]))
                    if (
                        r_ga := con.execute(
                            "SELECT value FROM meta WHERE key = 'native_unverified_gen_archs_json'"
                        ).fetchone()
                    )
                    else None
                )
                con.execute(
                    "INSERT OR REPLACE INTO meta VALUES (?, ?)",
                    (
                        "native_unverified_gen_archs_json",
                        json.dumps(sorted(withheld_gen_archs | (prev_ga or set()))),
                    ),
                )
            con.commit()
        return 0, 0, {}, None

    if unk_resolved_del:
        con.executemany(
            "DELETE FROM touch WHERE case_stage_id = ? AND symbol_id = ?", sorted(unk_resolved_del)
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
    after_pairs = int(
        con.execute(nat_cnt_sql, (NATIVE_TOUCH_QUALNAME, NATIVE_META_TOUCH_QUALNAME)).fetchone()[0]
    )
    expanded = max(0, after_pairs - before_pairs)
    if write_meta and (spool_only or meta_summary.host_archs):
        final_exp_c = eff_exp_c or (
            meta_summary.commit.strip().lower() if meta_summary.commit else ""
        )
        verified_stages, dlsym_flag = _compute_native_stage_readiness(
            con,
            allowed_host_archs=set(meta_summary.host_archs),
            require_host_arch_match=True,
            groovy_stages=groovy_stages,
            spool_only=(spool_only or diagnostic_only),
            prior_stage_archs=prior_stage_archs,
            expected_commit=final_exp_c,
            expected_roster=expected_roster,
            require_roster=require_roster,
        )
        db_all_stages = [str(r[0]) for r in con.execute("SELECT name FROM stage WHERE name != ''")]
        meta = _format_native_meta_dict(
            meta_summary,
            digests,
            verified_stages,
            unresolved_portals,
            groovy_stages,
            db_all_stages,
            prior_stage_archs,
        )
        if spool_only or diagnostic_only:
            meta["spool_only" if spool_only else "diagnostic_only"] = "1"
            meta.pop("native_verified_stages_json", None)
        else:
            meta["native_schema"] = NATIVE_SCHEMA_VERSION
            if withheld_gen_archs:
                meta["native_unverified_gen_archs_json"] = json.dumps(sorted(withheld_gen_archs))
        if dlsym_flag is not None:
            meta["native_cuda_dlsym_hook"] = dlsym_flag
        con.executemany("INSERT OR REPLACE INTO meta VALUES (?, ?)", list(meta.items()))
    con.commit()
    return expanded, unresolved_portals, digests, meta_summary


def flatten_native_portals_into_sqlite(
    con: sqlite3.Connection,
    graph: GraphSource | Sequence[GraphSource],
    groovy_stages: Mapping[str, Stage] | None = None,
    *,
    expected_commit: str = "",
    expected_roster: Mapping[str, Any] | None = None,
    require_roster: bool = True,
) -> int:
    return _flatten_graph_paths_streaming(
        con,
        graph,
        groovy_stages=groovy_stages,
        write_meta=True,
        expected_commit=expected_commit,
        expected_roster=expected_roster,
        require_roster=require_roster,
    )[0]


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


def _is_raw_leaf_artifact_name(path: str) -> bool:
    bn = os.path.basename(path)
    return (bn.startswith(".cbtscov.") and bn.endswith(".sqlite")) or (
        bn.startswith(".cbtsnative.") and bn.endswith(".spool")
    )


def _safe_exclude_aggregate_output(out_path: Optional[str]) -> Optional[str]:
    if not out_path:
        return None
    if _is_raw_leaf_artifact_name(out_path):
        raise ValueError(f"Output path {out_path!r} must not use a raw leaf artifact filename")
    rp = os.path.realpath(out_path)
    if _is_raw_leaf_artifact_name(rp):
        raise ValueError(f"Output path {out_path!r} aliases raw leaf coverage input {rp!r}")
    if os.path.exists(rp):
        try:
            if not _inspect_contributor(rp).is_aggregate:
                raise ValueError(f"Output path {out_path!r} aliases raw worker leaf input {rp!r}")
        except sqlite3.DatabaseError as exc:
            raise ValueError(
                f"Output path {out_path!r} points to non-SQLite or corrupt file {rp!r}"
            ) from exc
    return rp


def _resolve_reducer_inputs(
    pattern: str, *, exclude_output: Optional[str] = None
) -> tuple[list[str], list[str]]:
    if not pattern or not pattern.strip():
        raise click.UsageError("Empty --glob pattern")
    try:
        exclude_real = _safe_exclude_aggregate_output(exclude_output)
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc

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
    elif base_pat == ".cbtscov.*.sqlite":
        sqlite_glob, spool_glob = pattern, sibling_spool
    elif base_pat == "*.sqlite":
        dot_glob = os.path.join(dir_part, ".cbtscov.*.sqlite") if dir_part else ".cbtscov.*.sqlite"
        sq_list = sorted(
            dict.fromkeys(
                [*_glob_pub(pattern, is_spool=False), *_glob_pub(dot_glob, is_spool=False)]
            )
        )
        return sq_list, _glob_pub(sibling_spool, is_spool=True)
    elif base_pat == ".cbtsnative.*.spool":
        spool_glob = pattern
    elif base_pat.endswith(".sqlite") and not base_pat.startswith(".cbts"):
        dot_chk = os.path.join(dir_part, ".cbtscov.*.sqlite") if dir_part else ".cbtscov.*.sqlite"
        if _glob_pub(sibling_spool, is_spool=True) or _glob_pub(dot_chk, is_spool=False):
            raise click.UsageError(
                f"Ambiguous mixed --glob basename filter alongside native/leaf artifacts: {pattern!r}"
            )
        sqlite_glob = pattern
    else:
        raise click.UsageError(f"Ambiguous mixed --glob basename filter: {pattern!r}")
    return _glob_pub(sqlite_glob, is_spool=False), _glob_pub(spool_glob, is_spool=True)


def _ensure_stage_proc_cs(
    con: sqlite3.Connection, stage: str, puid: str, cache: dict[tuple[object, ...], int]
) -> tuple[int, int]:
    def _gid(tag: str, ins: str, sel: str, params: tuple[object, ...]) -> int:
        ck = (tag, *params)
        if ck not in cache:
            con.execute(ins, params)
            cache[ck] = int(con.execute(sel, params).fetchone()[0])
        return cache[ck]

    st_id = _gid(
        "st",
        "INSERT OR IGNORE INTO stage(name) VALUES (?)",
        "SELECT id FROM stage WHERE name=?",
        (stage,),
    )
    pr_id = _gid(
        "pr",
        "INSERT OR IGNORE INTO process(uid, stage_id) VALUES (?, ?)",
        "SELECT id FROM process WHERE uid=? AND stage_id=?",
        (puid, st_id),
    )
    cs_id = _gid(
        "cs",
        "INSERT OR IGNORE INTO case_stage(test, stage_id) VALUES (?, ?)",
        "SELECT id FROM case_stage WHERE test=? AND stage_id=?",
        ("", st_id),
    )
    return pr_id, cs_id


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
    known_stages = {str(r[0]) for r in con.execute("SELECT name FROM stage WHERE name != ''")}

    for sp_raw in sorted(Path(p) for p in spool_files):
        is_err_sp = (".err." in sp_raw.name) and sp_raw.name.endswith(".spool")
        is_inf_sp = (".inflight." in sp_raw.name) and sp_raw.name.endswith(".spool")
        if is_err_sp or is_inf_sp:
            mk_e = ".err." if is_err_sp else ".inflight."
            parts_e = sp_raw.name.split(mk_e, 1)[1][: -len(".spool")].rsplit(".", 1)
            if err_stage := (parts_e[0] if parts_e else ""):
                ingested_files += 1
                spool_stages.add(err_stage)
                pr_e, cs_e = _ensure_stage_proc_cs(
                    con, err_stage, f"{err_stage}/cbts_native_spool/{sp_raw.name}", id_cache
                )
                con.execute(
                    taint_sql,
                    (
                        pr_e,
                        cs_e,
                        "native_spool_write_failed"
                        if is_err_sp
                        else "native_unflushed_child_spool",
                    ),
                )
            continue
        try:
            lines = sp_raw.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            continue
        line0 = lines[0] if lines else ""
        has_stage_hdr = line0.startswith("STAGE\t") or (
            len(lines) >= 2
            and ":" not in line0
            and not line0.startswith(("__CBTS_", "TEST\t", "SPAWN\t", "SUBPROCS\t"))
        )
        has_test_hdr = len(lines) > int(has_stage_hdr) and lines[int(has_stage_hdr)].startswith(
            "TEST\t"
        )
        tagged = line0.startswith("STAGE\t") and has_test_hdr
        if line0.startswith("STAGE\t"):
            stage = line0[6:].strip()
        elif has_stage_hdr:
            stage = line0.strip()
        else:
            rem_sp = (
                sp_raw.name[len(".cbtsnative.") : -len(".spool")]
                if sp_raw.name.startswith(".cbtsnative.") and sp_raw.name.endswith(".spool")
                else ""
            )
            m_st = [
                ks
                for ks in known_stages
                if rem_sp == ks or rem_sp.startswith((f"{ks}.", f"{ks}-attempt-"))
            ]
            stage = max(m_st, key=len) if m_st else (rem_sp.split(".", 1)[0] or "stage")
        if not stage:
            continue

        raw_tail = [
            ln.strip() for ln in lines[int(has_stage_hdr) + int(has_test_hdr) :] if ln.strip()
        ]
        is_complete = bool(
            tagged and raw_tail and raw_tail[-1] in ("__CBTS_FINAL__", "__CBTS_NATIVE_OK__")
        )
        spawn_tok, c_subproc, subprocs_n, sp_commit = "", False, 0, ""
        explicit_dlsym: Optional[str] = None
        clean_body: list[str] = []
        for ln in raw_tail:
            if ln.startswith("SPAWN\t"):
                if (tok_s := ln[6:].strip()) == "__cbts_c_subproc__":
                    c_subproc = True
                else:
                    spawn_tok = tok_s
            elif ln.startswith("COMMIT\t"):
                sp_commit = ln[7:].strip()
            elif ln.startswith("SUBPROCS\t"):
                with contextlib.suppress(ValueError):
                    subprocs_n = max(subprocs_n, int(ln[9:].strip()))
            elif ln.startswith("CAPS\t"):
                for tok_c in ln[5:].split():
                    if tok_c in ("dlsym=1", "dlsym=0"):
                        explicit_dlsym = tok_c[-1]
            else:
                clean_body.append(ln)
        if "__CBTS_DLSYM_0__" in clean_body:
            explicit_dlsym = "0"
        raw_body = clean_body
        had_overflow = "__CBTS_OVERFLOW__" in raw_body
        had_loss = "__CBTS_LOSS__" in raw_body or "__CBTS_REPLAY_LOSS__" in raw_body
        portals = {
            ln
            for ln in raw_body
            if ln not in _SPOOL_CONTROL_TOKENS
            and not (ln.startswith("__CBTS_") and ln.endswith("__"))
        }

        ingested_files += 1
        spool_stages.add(stage)
        proc_id, stage_cs_id = _ensure_stage_proc_cs(
            con, stage, f"{stage}/cbts_native_spool/{sp_raw.name}", id_cache
        )
        sp_diags = [(proc_id, "cbts_attempt_id", _attempt_id_for_file(sp_raw))]
        if explicit_dlsym == "0" or (is_complete and explicit_dlsym == "1"):
            sp_diags.append((proc_id, "cbts_cuda_dlsym", explicit_dlsym))
        if spawn_tok:
            sp_diags.append((proc_id, "cbts_spawn_token", spawn_tok))
        if c_subproc:
            sp_diags.append((proc_id, "cbts_c_subproc", "1"))
        if subprocs_n > 0:
            sp_diags.append((proc_id, "cbts_spool_subprocs", str(subprocs_n)))
        if sp_commit:
            sp_diags.append((proc_id, "cbts_build_commit", sp_commit))
        if not portals and not had_loss and not had_overflow and subprocs_n == 0:
            sp_diags.append((proc_id, "cbts_spool_zero_hit", "1"))
        if is_complete and not had_overflow:
            sp_diags.append((proc_id, "cbts_native_final", "1"))
        con.executemany(
            "INSERT OR IGNORE INTO process_diagnostic(process_id, key, value) VALUES (?, ?, ?)",
            sp_diags,
        )
        if not is_complete:
            con.execute(taint_sql, (proc_id, stage_cs_id, "native_spool_truncated_or_untagged"))
        if had_overflow:
            con.execute(taint_sql, (proc_id, stage_cs_id, "native_cuda_hook_overflow"))
        if had_loss or portals:
            if had_loss:
                con.execute(taint_sql, (proc_id, stage_cs_id, "native_cuda_graph_loss"))
            if portals:
                pending_portal_touches.extend((stage_cs_id, pkey) for pkey in sorted(portals))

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


def _is_loose_or_diag_inputs(pattern: str, infos: Sequence[_ContributorSummary]) -> bool:
    norm_b = os.path.basename(os.fspath(pattern).rstrip("/"))
    subset_leaf_glob = (
        glob.has_magic(pattern)
        and norm_b not in ("**", "*.sqlite", ".cbtscov.*.sqlite")
        and any(not c.is_aggregate for c in infos)
    )
    return (
        any(
            c.meta.get("diagnostic_only") == "1" or c.meta.get("cbts_provenance_conflict") == "1"
            for c in infos
        )
        or (not glob.has_magic(pattern) and (not infos or any(not c.is_aggregate for c in infos)))
        or subset_leaf_glob
        or any(
            not c.is_aggregate and not os.path.basename(c.path).startswith(".cbtscov.")
            for c in infos
        )
    )


def _has_prov_conflict(
    infos: Sequence[_ContributorSummary], env_commit: str = "", graph_commit: str = ""
) -> bool:
    commits = {c.meta["commit"].strip().lower() for c in infos if c.meta.get("commit", "").strip()}
    saw_uncom = any(
        not c.meta.get("commit", "").strip() and not c.is_spool_only
        for c in infos
        if c.has_rows or c.is_aggregate
    )
    ec = env_commit.strip().lower()
    _ = graph_commit
    return (
        any(
            c.meta.get("cbts_provenance_conflict") == "1"
            or (
                c.is_aggregate
                and not c.is_spool_only
                and c.meta.get("diagnostic_only") != "1"
                and not c.meta.get("commit", "").strip()
            )
            for c in infos
        )
        or len(commits) > 1
        or (bool(commits) and saw_uncom and not ec)
        or (bool(ec) and bool(commits) and commits != {ec})
    )


def merge_to_sqlite(
    pattern: str | os.PathLike[str], out_path: str | os.PathLike[str]
) -> tuple[sqlite3.Connection, int]:
    pat_s, out_s = os.fspath(pattern), os.fspath(out_path)
    exclude_real = _safe_exclude_aggregate_output(out_s)
    norm_pat = pat_s.rstrip("/")
    sql_pat = (
        os.path.join(norm_pat, ".cbtscov.*.sqlite") if os.path.basename(norm_pat) == "**" else pat_s
    )
    files = _collect_published(
        glob.glob(sql_pat, recursive=True), is_spool=False, exclude_real=exclude_real
    )
    if not files and out_s and os.path.exists(out_s):
        raise ValueError(
            f"No published SQLite inputs matched {pat_s!r}; refusing to overwrite {out_s!r}"
        )
    infos = [_inspect_contributor(f) for f in files]
    in_spool_only = bool(infos) and any(i.is_spool_only for i in infos)
    in_diag_only = _is_loose_or_diag_inputs(pat_s, infos)
    had_usable = bool(out_s and _is_usable_selector_db(out_s))
    if had_usable and (
        in_spool_only
        or in_diag_only
        or _has_prov_conflict(infos)
        or not any(i.has_passed_results for i in infos)
    ):
        raise ValueError(
            f"Diagnostic, loose, or spool-only SQLite inputs matched {pat_s!r}; refusing to overwrite {out_s!r}"
        )
    work_s = f"{out_s}.tmp.{os.getpid()}" if had_usable else out_s
    con_out = merge_databases(files, work_s)
    has_skippable = (
        con_out.execute(
            "SELECT 1 FROM test_case_meta WHERE test != '' AND outcome = 'passed' LIMIT 1"
        ).fetchone()
        is not None
    )
    if had_usable:
        if not has_skippable:
            con_out.close()
            with contextlib.suppress(OSError):
                os.unlink(work_s)
            raise ValueError(
                f"Merged inputs from {pat_s!r} yielded zero clean passed tests; refusing to overwrite {out_s!r}"
            )
        con_out.close()
        os.replace(work_s, out_s)
        con_out = sqlite3.connect(out_s)
    if in_spool_only or in_diag_only or not has_skippable:
        con_out.execute("DELETE FROM meta WHERE key = 'commit'")
        con_out.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES (?, '1')",
            ("spool_only" if in_spool_only else "diagnostic_only",),
        )
        con_out.commit()
    return con_out, len(files)


@dataclass
class _ContributorSummary:
    path: str
    meta: dict[str, str]
    is_aggregate: bool
    has_rows: bool
    all_stages: set[str] = field(default_factory=set)
    native_stages: set[str] = field(default_factory=set)
    raw_portal_stages: set[str] = field(default_factory=set)
    has_passed_results: bool = False
    is_spool_only: bool = False
    proc_stage_uids: list[tuple[str, str]] = field(default_factory=list)


def _inspect_contributor(sqlite_path: str) -> _ContributorSummary:
    con = sqlite3.connect(read_only_uri(sqlite_path), uri=True)
    try:
        meta = {
            str(k): str(v) for k, v in con.execute("SELECT key, value FROM meta") if v is not None
        }
        proc_pairs = [
            (str(s), str(u))
            for s, u in con.execute(
                "SELECT stage.name, process.uid FROM process JOIN stage ON stage.id=process.stage_id"
            )
        ]
        has_procs = bool(proc_pairs)
        has_passed = (
            con.execute("SELECT 1 FROM test_result WHERE outcome='passed' LIMIT 1").fetchone()
            is not None
        )
        has_nat_sym = (
            con.execute(
                "SELECT 1 FROM symbol WHERE qualname IN (?, ?, '<native_report_only>') LIMIT 1",
                (NATIVE_TOUCH_QUALNAME, NATIVE_META_TOUCH_QUALNAME),
            ).fetchone()
            is not None
        )
        has_spool_uid = any("/cbts_native_spool/" in u for _, u in proc_pairs)
        only_spool_procs = has_procs and all("/cbts_native_spool/" in u for _, u in proc_pairs)
        is_spool_only = meta.get("spool_only") == "1" or (only_spool_procs and not has_passed)
        is_agg = bool(
            (
                {
                    "tests",
                    "files",
                    "functions",
                    "native_schema",
                    "spool_only",
                    "diagnostic_only",
                    "cbts_reduced",
                    "cbts_provenance_conflict",
                }
                & set(meta)
            )
            or has_nat_sym
            or has_spool_uid
        )
        return _ContributorSummary(
            sqlite_path,
            meta,
            is_agg,
            has_procs or (con.execute("SELECT 1 FROM case_stage LIMIT 1").fetchone() is not None),
            {str(r[0]) for r in con.execute("SELECT name FROM stage WHERE name != ''")},
            {
                *(
                    s
                    for _, s in query_native_touch_stages(
                        con, require_named_test=False, include_meta=True
                    )
                ),
                *(
                    str(r[0])
                    for r in con.execute(
                        "SELECT DISTINCT stage.name FROM symbol JOIN touch ON "
                        "touch.symbol_id=symbol.id JOIN case_stage ON "
                        "case_stage.id=touch.case_stage_id JOIN stage ON "
                        "stage.id=case_stage.stage_id WHERE "
                        "symbol.qualname='<native_report_only>' AND stage.name!=''"
                    )
                ),
            },
            {
                str(r[0])
                for r in con.execute(
                    "SELECT DISTINCT stage.name, symbol.qualname FROM file JOIN symbol ON symbol.file_id=file.id "
                    "JOIN touch ON touch.symbol_id=symbol.id JOIN case_stage ON case_stage.id=touch.case_stage_id "
                    "JOIN stage ON stage.id=case_stage.stage_id WHERE file.path=? AND stage.name!=''",
                    (NATIVE_PORTAL_SENTINEL,),
                )
                if not (is_agg and meta.get("native_schema") == NATIVE_SCHEMA_VERSION)
                or _is_potentially_in_repo_portal(
                    str(r[1]),
                    ToolchainFacts.from_dict(ptf_i)
                    if (raw_tf_i := meta.get("native_toolchain_facts_json"))
                    and isinstance(ptf_i := _load_json_obj(raw_tf_i, dict), dict)
                    else ToolchainFacts(),
                )
            },
            has_passed,
            is_spool_only,
            proc_pairs,
        )
    finally:
        con.close()


def _is_usable_selector_db(path: Optional[str]) -> bool:
    if not path or not os.path.exists(path):
        return False
    with contextlib.suppress(sqlite3.DatabaseError, ValueError, OSError):
        info = _inspect_contributor(path)
        return (
            not info.is_spool_only
            and info.meta.get("diagnostic_only") != "1"
            and info.meta.get("cbts_provenance_conflict") != "1"
            and (info.has_passed_results or info.meta.get("native_schema") == NATIVE_SCHEMA_VERSION)
        )
    return False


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
    in_known, in_dlopen, in_weak = (
        _parse_json_set(meta.get("native_known_files_json")),
        _parse_json_set(meta.get("native_dlopen_files_json")),
        _parse_json_set(meta.get("native_weak_hooks_json")),
    )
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
        g.mv2_family_files = {str(k): set(v) for k, v in pmv2.items() if v}
    if raw_tf := meta.get("native_toolchain_facts_json"):
        if (ptf := _load_json_obj(raw_tf, dict)) is None:
            return None
        g.toolchain_facts = ToolchainFacts.from_dict(ptf).to_dict()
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
    expected_roster: Mapping[str, Any] | None = None,
    require_roster: bool = False,
) -> Optional[dict[str, str]]:
    """Verify and fuse `file-v3` metadata across aggregate, leaf, spool, and graph inputs."""
    env_commit_sha = env_commit_sha.strip()
    if not contributors or (env_commit_sha and not _COMMIT_SHA_RE.fullmatch(env_commit_sha)):
        return None
    cli_archs = set(cli_graph.host_archs) if cli_graph is not None else set()
    commits = {env_commit_sha.lower()} if env_commit_sha else set()
    fused_summary = NativeBuildGraph()
    if cli_graph is not None:
        _merge_meta_summary_into(fused_summary, cli_graph)
    fused_digests = dict(cli_digests)
    prior_verified: set[str] = set()
    invalidated_agg_stages: set[str] = set()
    prior_stage_archs: dict[str, str] = {}
    prior_unresolved = 0
    raw_or_leaf = set(spool_stages)
    unrostered_leaf_stages = set(spool_stages)
    dlsym_flags: list[bool] = []
    ver_dlsym_flags: list[bool] = []
    has_any_rows = False

    def _archs_ok(
        st_set: set[str],
        allowed: set[str],
        *,
        allow_unknown: bool = False,
        rec_map: Mapping[str, str] | None = None,
    ) -> bool:
        return all(
            (a in allowed)
            if (a := _resolve_stage_arch(st, groovy_stages, rec_map))
            else allow_unknown
            for st in st_set
        )

    for info in contributors:
        if (
            info.is_spool_only
            or info.meta.get("cbts_provenance_conflict") == "1"
            or info.meta.get("diagnostic_only") == "1"
        ):
            return None
        if not info.has_rows and not info.is_aggregate:
            continue
        has_any_rows = has_any_rows or info.has_rows
        if info.is_aggregate:
            if (
                not info.has_rows
                and "native_schema" not in info.meta
                and not info.meta.get("commit")
            ):
                continue
            c_sha = info.meta.get("commit", "").strip()
            if not _COMMIT_SHA_RE.fullmatch(c_sha) or (
                env_commit_sha and env_commit_sha.lower() != c_sha.lower()
            ):
                return None
            commits.add(c_sha.lower())
            raw_sa = info.meta.get("native_stage_archs_json")
            psa_in: dict[str, str] = {}
            if raw_sa is not None:
                if (psa := _load_json_obj(raw_sa, dict)) is None:
                    return None
                for sk, sv in psa.items():
                    if (
                        not isinstance(sv, str)
                        or not sv
                        or prior_stage_archs.get(str(sk), sv) != sv
                    ):
                        return None
                    psa_in[str(sk)] = prior_stage_archs[str(sk)] = sv
            if "native_schema" not in info.meta:
                if info.native_stages or info.meta.get("cbts_reduced") == "1":
                    return None
                for st_u in info.all_stages:
                    if (
                        st_u in info.raw_portal_stages
                        and _resolve_stage_arch(st_u, groovy_stages, psa_in or prior_stage_archs)
                        in cli_archs
                    ):
                        raw_or_leaf.add(st_u)
                        unrostered_leaf_stages.add(st_u)
                    else:
                        invalidated_agg_stages.add(st_u)
                continue
            in_archs, in_digests, in_ver = (
                _parse_json_set(info.meta.get("native_host_archs_json")),
                _load_json_obj(info.meta.get("native_graph_digests_json"), dict),
                _parse_json_set(info.meta.get("native_verified_stages_json")),
            )
            if (
                info.meta.get("native_schema") != NATIVE_SCHEMA_VERSION
                or not in_archs
                or in_digests is None
                or in_ver is None
                or "native_dlopen_files_json" not in info.meta
                or (raw_sa is None and bool(in_ver))
            ):
                return None
            for arch in in_archs:
                dg = in_digests.get(arch)
                if not isinstance(dg, str) or not dg or fused_digests.get(arch, dg) != dg:
                    return None
                fused_digests[arch] = dg
            kept_in_ver = {
                st_v
                for st_v in in_ver
                if not psa_in
                or _resolve_stage_arch(st_v, groovy_stages, psa_in)
                == (psa_in.get(st_v) or psa_in.get(st_v.removesuffix("-cbts")))
            }
            invalid_in_agg = (
                (in_ver - kept_in_ver)
                | (info.all_stages - in_ver)
                | {
                    st_a
                    for st_a in info.all_stages
                    if psa_in
                    and (rec_a := psa_in.get(st_a) or psa_in.get(st_a.removesuffix("-cbts")))
                    and _groovy_stage_has_arch(st_a, groovy_stages)
                    and infer_stage_host_arch(st_a, groovy_stages) != rec_a
                }
            )
            if not (
                _archs_ok(kept_in_ver, in_archs, rec_map=psa_in)
                and _archs_ok(
                    info.native_stages - invalid_in_agg,
                    in_archs,
                    allow_unknown=True,
                    rec_map=psa_in,
                )
                and (contrib_g := _parse_contrib_meta_graph(info.meta, in_archs)) is not None
            ):
                return None
            invalidated_agg_stages.update(invalid_in_agg)
            unexp_raw = {
                st_r
                for st_r in info.raw_portal_stages
                if _resolve_stage_arch(st_r, groovy_stages, psa_in) not in (in_archs | cli_archs)
            }
            invalidated_agg_stages.update(unexp_raw)
            prior_verified.update(kept_in_ver - unexp_raw)
            raw_or_leaf.update(
                st_r
                for st_r in (info.raw_portal_stages - invalid_in_agg) - unexp_raw
                if _resolve_stage_arch(st_r, groovy_stages, psa_in) in cli_archs
                or st_r not in kept_in_ver
            )
            if not (in_archs & cli_archs):
                with contextlib.suppress(ValueError):
                    prior_unresolved += max(0, int(info.meta.get("unresolved_portals", "0") or 0))
            if any(not s.startswith("CPU-") for s in (kept_in_ver - unexp_raw)):
                ver_dlsym_flags.append(info.meta.get("native_cuda_dlsym_hook") == "1")
            if (
                any(not s.startswith("CPU-") for s in kept_in_ver)
                or "native_cuda_dlsym_hook" in info.meta
            ):
                dlsym_flags.append(info.meta.get("native_cuda_dlsym_hook") == "1")
            _merge_meta_summary_into(fused_summary, contrib_g)
        else:
            if not env_commit_sha:
                return None
            for st_l in info.all_stages:
                if _resolve_stage_arch(st_l, groovy_stages, prior_stage_archs) in cli_archs:
                    raw_or_leaf.add(st_l)
                    unrostered_leaf_stages.add(st_l)
                else:
                    invalidated_agg_stages.add(st_l)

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

    veto_only_roster = (
        {"stages": None, "vetoed_stages": list(expected_roster.get("vetoed_stages", ()))}
        if isinstance(expected_roster, dict)
        else None
    )
    cur_ver_prior, _ = _compute_native_stage_readiness(
        con,
        allowed_host_archs=set(fused_summary.host_archs),
        require_host_arch_match=True,
        groovy_stages=groovy_stages,
        prior_stage_archs=prior_stage_archs,
        expected_commit="",
        expected_roster=veto_only_roster,
        require_roster=False,
    )
    cur_ver, cli_dlsym = _compute_native_stage_readiness(
        con,
        allowed_host_archs=set(fused_summary.host_archs),
        require_host_arch_match=True,
        groovy_stages=groovy_stages,
        prior_stage_archs=prior_stage_archs,
        expected_commit=(env_commit_sha or next(iter(commits))),
        expected_roster=expected_roster,
        require_roster=(expected_roster is not None),
    )
    inv_canons = {re.sub(r"(?:-cbts|-attempt-\d+)+$", "", s) for s in invalidated_agg_stages}
    cur_ver = {
        s
        for s in (cur_ver - invalidated_agg_stages)
        if re.sub(r"(?:-cbts|-attempt-\d+)+$", "", s) not in inv_canons
    }
    cur_ver_prior = {
        s
        for s in (cur_ver_prior - invalidated_agg_stages)
        if re.sub(r"(?:-cbts|-attempt-\d+)+$", "", s) not in inv_canons
    }
    eligible_new = (
        {
            st
            for st in cur_ver
            if st in raw_or_leaf
            and _resolve_stage_arch(st, groovy_stages, prior_stage_archs) in cli_archs
        }
        if (expected_roster is not None or not require_roster)
        else set()
    )
    if cli_dlsym is not None:
        dlsym_flags.append(cli_dlsym == "1")
        if any(not s.startswith("CPU-") for s in eligible_new):
            ver_dlsym_flags.append(cli_dlsym == "1")
    live_unres_non_cli = 0
    unresupplied_archs = set(fused_summary.host_archs) - cli_archs
    if unresupplied_archs:
        f_tc = _graph_toolchain_facts(fused_summary)
        for st_nm, qual_u in con.execute(
            "SELECT stage.name, symbol.qualname FROM touch "
            "JOIN symbol ON symbol.id = touch.symbol_id "
            "JOIN file ON file.id = symbol.file_id "
            "JOIN case_stage ON case_stage.id = touch.case_stage_id "
            "JOIN stage ON stage.id = case_stage.stage_id WHERE file.path = ?",
            (NATIVE_PORTAL_SENTINEL,),
        ):
            st_ha = prior_stage_archs.get(str(st_nm)) or _resolve_stage_arch(
                str(st_nm), groovy_stages, None
            )
            if st_ha in unresupplied_archs and _is_potentially_in_repo_portal(str(qual_u), f_tc):
                live_unres_non_cli += 1
    total_unres = max(prior_unresolved, live_unres_non_cli) + cli_unresolved_portals
    unrostered_canons = {
        re.sub(r"(?:-cbts|-attempt-\d+)+$", "", s_u) for s_u in unrostered_leaf_stages if s_u
    }
    prior_kept = {
        s_p
        for s_p in prior_verified
        if s_p not in unrostered_leaf_stages
        and re.sub(r"(?:-cbts|-attempt-\d+)+$", "", s_p) not in unrostered_canons
        and (s_p not in raw_or_leaf or s_p in cur_ver)
    }
    final_ver = (cur_ver_prior & prior_kept) | (cur_ver & eligible_new)
    db_all_stages = [str(r[0]) for r in con.execute("SELECT name FROM stage WHERE name != ''")]
    out_meta = {
        **_format_native_meta_dict(
            fused_summary,
            fused_digests,
            final_ver,
            total_unres,
            groovy_stages,
            db_all_stages,
            prior_stage_archs,
        ),
        "commit": next(iter(commits)),
        "native_schema": NATIVE_SCHEMA_VERSION,
        "native_cuda_dlsym_hook": "1"
        if ((eff_dl := ver_dlsym_flags or dlsym_flags) and all(eff_dl))
        else "0",
    }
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
            [f"<p class='t'>{n_native_files} native files matched by the build graph.</p>"]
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
        "WHERE test != '' AND file != ? AND qualname NOT IN (?, ?, "
        "'<native_report_only>') ORDER BY file, qualname, test",
        (NATIVE_PORTAL_SENTINEL, NATIVE_TOUCH_QUALNAME, NATIVE_META_TOUCH_QUALNAME),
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
@click.option(
    "--expected-roster",
    default=None,
    help="JSON file or inline JSON specifying independent stage/worker roster",
)
@click.option(
    "--require-roster/--allow-unrostered-stages",
    default=True,
    help="report native hits only unless an independent stage roster is supplied",
)
def main(
    glob_pattern: str,
    out_sqlite: str | None,
    out_dir: str | None,
    full_html: bool,
    out_json: str | None,
    source_root: str | None,
    native_build_graph_paths: tuple[str, ...],
    expected_roster: str | None = None,
    require_roster: bool = True,
) -> None:
    """Merge compact CBTS coverage databases into a compact touch DB and reports."""
    if full_html and not out_dir:
        raise click.UsageError("--full-html requires --out-dir")

    sqlite_files, spool_files = _resolve_reducer_inputs(glob_pattern, exclude_output=out_sqlite)
    if out_json:
        out_json_real = os.path.realpath(out_json)
        if (
            _is_raw_leaf_artifact_name(out_json)
            or _is_raw_leaf_artifact_name(out_json_real)
            or (out_sqlite and os.path.realpath(out_sqlite) == out_json_real)
            or any(
                os.path.realpath(f_in) == out_json_real for f_in in (*sqlite_files, *spool_files)
            )
        ):
            raise click.UsageError(
                f"--out-json {out_json!r} must not overwrite a matched coverage input or --out-sqlite"
            )
    if not sqlite_files and not spool_files and out_sqlite and os.path.exists(out_sqlite):
        raise click.UsageError(
            f"No published SQLite or spool inputs matched --glob {glob_pattern!r}; "
            f"refusing to overwrite existing {out_sqlite!r}"
        )
    contributors: list[_ContributorSummary] = []
    valid_sqlite_files: list[str] = []
    corrupt_sqlite_paths: list[str] = []
    for sq_p in sqlite_files:
        try:
            contributors.append(_inspect_contributor(sq_p))
            valid_sqlite_files.append(sq_p)
        except sqlite3.DatabaseError as exc:
            print(f"[cbts] warning: skipping corrupt SQLite input {sq_p}: {exc}", file=sys.stderr)
            corrupt_sqlite_paths.append(sq_p)
    sqlite_files = valid_sqlite_files
    any_inputs_spool_only = bool(contributors) and any(c.is_spool_only for c in contributors)
    is_loose_raw_input = _is_loose_or_diag_inputs(glob_pattern, contributors)
    if (
        out_sqlite
        and _is_usable_selector_db(out_sqlite)
        and (
            any_inputs_spool_only
            or is_loose_raw_input
            or not any(c.has_passed_results for c in contributors)
        )
    ):
        raise click.UsageError(
            f"Diagnostic, loose, or spool-only inputs matched --glob {glob_pattern!r}; "
            f"refusing to overwrite usable selector DB {out_sqlite!r}"
        )
    default_gf = Path(__file__).resolve().parents[6] / "L0_Test.groovy"
    gf_cands = (
        (
            Path(source_root) / "jenkins/L0_Test.groovy",
            Path(source_root).parent / "jenkins/L0_Test.groovy",
            default_gf,
        )
        if source_root
        else (default_gf,)
    )
    groovy_file = next((p for p in gf_cands if p.is_file()), default_gf)
    groovy_stages = (
        parse_stages_from_groovy(groovy_file, include_post_merge=True)
        if groovy_file.is_file()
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
    hl_rep_con: Optional[sqlite3.Connection] = None
    hl_rep_path = ""
    try:
        con = merge_databases(
            sqlite_files, work_db_path, allow_uncommitted_with_commit=env_commit or None
        )
        att_rows: list[tuple[str, str, str]] = []
        seen_proc_att: dict[tuple[str, str], str] = {}
        dup_att_stages: set[str] = set()
        for c_inf in contributors:
            att_tag = _attempt_id_for_file(c_inf.path)
            for st_n, pu_n in c_inf.proc_stage_uids:
                if (prev_a := seen_proc_att.get((st_n, pu_n))) is not None and prev_a != att_tag:
                    dup_att_stages.add(st_n)
                seen_proc_att[(st_n, pu_n)] = att_tag
                att_rows.append((att_tag, st_n, pu_n))
        if att_rows:
            con.executemany(
                "INSERT OR IGNORE INTO process_diagnostic(process_id, key, value) "
                "SELECT process.id, 'cbts_attempt_id', ? FROM process "
                "JOIN stage ON stage.id=process.stage_id WHERE stage.name=? AND process.uid=?",
                att_rows,
            )
        unmapped_corrupt_sqlite = False
        if corrupt_sqlite_paths:
            known_st_names = {str(r[0]) for r in con.execute("SELECT name FROM stage")}
            if groovy_stages:
                known_st_names.update(groovy_stages.keys())
            corrupt_sqlite_stages: set[str] = set()
            for sq_cp in corrupt_sqlite_paths:
                bn_s = os.path.basename(sq_cp)
                matched_st: list[str] = []
                if bn_s.startswith(".cbtscov."):
                    rem_s = (
                        bn_s[len(".cbtscov.") : -len(".sqlite")]
                        if bn_s.endswith(".sqlite")
                        else bn_s[len(".cbtscov.") :]
                    )
                    raw_head = rem_s.split(".", 1)[0]
                    norm_head = re.sub(r"(?:-cbts|-attempt-\d+)+$", "", raw_head)
                    matched_st = [
                        ks
                        for ks in known_st_names
                        if rem_s == ks
                        or rem_s.startswith((f"{ks}.", f"{ks}-attempt-", f"{ks}-cbts"))
                        or re.sub(r"(?:-cbts|-attempt-\d+)+$", "", ks) == norm_head
                    ]
                if not matched_st:
                    for seg_p in reversed(Path(sq_cp).parts[:-1]):
                        norm_seg = re.sub(r"(?:-cbts|-attempt-\d+)+$", "", seg_p)
                        seg_hits = [
                            ks
                            for ks in known_st_names
                            if ks == seg_p
                            or re.sub(r"(?:-cbts|-attempt-\d+)+$", "", ks) == norm_seg
                        ]
                        if seg_hits:
                            matched_st = seg_hits
                            break
                if matched_st:
                    corrupt_sqlite_stages.update(matched_st)
                elif bn_s.startswith(".cbtscov."):
                    rem_fb = (
                        bn_s[len(".cbtscov.") : -len(".sqlite")]
                        if bn_s.endswith(".sqlite")
                        else bn_s[len(".cbtscov.") :]
                    )
                    corrupt_sqlite_stages.add(
                        re.sub(r"(?:-cbts|-attempt-\d+)+$", "", rem_fb.split(".", 1)[0])
                    )
                else:
                    unmapped_corrupt_sqlite = True
            corrupt_cache: dict[tuple[object, ...], int] = {}
            for cs_st in sorted(corrupt_sqlite_stages):
                pr_c, cs_c = _ensure_stage_proc_cs(
                    con, cs_st, f"{cs_st}/__cbts_corrupt_sqlite__", corrupt_cache
                )
                con.execute(
                    "INSERT OR IGNORE INTO taint(process_id, case_stage_id, kind, "
                    "reason) VALUES (?, ?, 'incomplete', 'corrupt_leaf_sqlite')",
                    (pr_c, cs_c),
                )
        _, n_spool_files, spool_stages = _ingest_spool_files(con, spool_files)
        n_sqlite_files = len(sqlite_files)
        n_data_files = n_sqlite_files + n_spool_files
        spool_only = (n_sqlite_files == 0 and n_spool_files > 0) or any_inputs_spool_only
        prior_sa_merged: dict[str, str] = {}
        for c_sa in contributors:
            if isinstance(
                psa_c := _load_json_obj(c_sa.meta.get("native_stage_archs_json"), dict), dict
            ):
                for sk_c, sv_c in psa_c.items():
                    if isinstance(sv_c, str) and sv_c:
                        prior_sa_merged.setdefault(str(sk_c), sv_c)

        contrib_commits = {
            c.meta["commit"].strip().lower()
            for c in contributors
            if c.meta.get("commit", "").strip()
        }
        agreed_py_c = (
            env_commit.lower()
            if env_commit
            else (next(iter(contrib_commits)) if len(contrib_commits) == 1 else "")
        )
        eff_req_roster = (
            require_roster or os.environ.get("CBTS_REQUIRE_NATIVE_ROSTER", "").strip() == "1"
        )
        parsed_roster: dict[str, Any] | None = None
        if expected_roster:
            rp = Path(expected_roster)
            raw_rtxt = rp.read_text("utf-8") if rp.is_file() else expected_roster
            loaded_r = _load_json_obj(raw_rtxt, dict)
            if loaded_r is None:
                raise click.ClickException(f"Invalid --expected-roster JSON: {expected_roster}")
            parsed_roster = loaded_r
        fuse_mode = any(c.is_aggregate for c in contributors)
        use_hl_savepoint = bool(
            out_sqlite is not None and not fuse_mode and native_build_graph_paths
        )
        n_native_pairs, unresolved_portals, cli_digests, cli_meta_graph = (
            _flatten_graph_paths_streaming(
                con,
                native_build_graph_paths,
                groovy_stages=groovy_stages,
                write_meta=not fuse_mode,
                spool_only=spool_only,
                diagnostic_only=is_loose_raw_input,
                allow_hostless_report=(out_sqlite is None and not fuse_mode),
                prior_stage_archs=prior_sa_merged or None,
                expected_commit=agreed_py_c,
                require_stamped_commit=False,
                expected_roster=parsed_roster,
                require_roster=eff_req_roster,
            )
            if native_build_graph_paths
            else (0, 0, {}, None)
        )
        if (
            use_hl_savepoint
            and cli_meta_graph is not None
            and (
                not cli_meta_graph.host_archs
                or con.execute(
                    "SELECT 1 FROM file WHERE path = ? LIMIT 1", (NATIVE_PORTAL_SENTINEL,)
                ).fetchone()
                is not None
            )
        ):
            con.commit()
            hl_rep_path = f"{work_db_path}.hlrep"
            shutil.copyfile(work_db_path, hl_rep_path)
            hl_rep_con = sqlite3.connect(hl_rep_path)
            hl_pairs, _, _, _ = _flatten_graph_paths_streaming(
                hl_rep_con,
                native_build_graph_paths,
                groovy_stages=groovy_stages,
                write_meta=False,
                spool_only=spool_only,
                allow_hostless_report=True,
                prior_stage_archs=prior_sa_merged or None,
            )
            n_native_pairs = (
                hl_pairs if not cli_meta_graph.host_archs else (n_native_pairs + hl_pairs)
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
                expected_roster=parsed_roster,
                require_roster=eff_req_roster,
            )
            or {}
            if (fuse_mode and not is_loose_raw_input)
            else {}
        )
        if dup_att_stages:
            cur_vs_r = extra_native_meta.get("native_verified_stages_json") or (
                r_v[0]
                if (
                    r_v := con.execute(
                        "SELECT value FROM meta WHERE key='native_verified_stages_json'"
                    ).fetchone()
                )
                else None
            )
            if cur_vs_r is not None:
                extra_native_meta["native_verified_stages_json"] = json.dumps(
                    sorted((_parse_json_set(str(cur_vs_r)) or set()) - dup_att_stages)
                )
        all_withheld_valid = (
            bool(contributors)
            and all(
                c.meta.get("native_schema") is None
                and c.meta.get("diagnostic_only") != "1"
                and bool(c.meta.get("commit"))
                for c in contributors
            )
            and len({str(c.meta["commit"]) for c in contributors}) == 1
        )
        if fuse_mode and not extra_native_meta and not all_withheld_valid:
            con.execute(
                "DELETE FROM meta WHERE key IN ('native_dlopen_files_json', 'native_unverified_gen_archs_json')"
            )
        elif not spool_only and (not fuse_mode or extra_native_meta or all_withheld_valid):
            if all_withheld_valid and "commit" not in extra_native_meta:
                extra_native_meta["commit"] = str(contributors[0].meta["commit"])
            merged_dl = (
                (_parse_json_set(extra_native_meta.get("native_dlopen_files_json")) or set())
                | (
                    set(cli_meta_graph.dlopen_initializer_files)
                    if cli_meta_graph is not None
                    else set()
                )
                | set().union(
                    *(
                        _parse_json_set(c.meta.get("native_dlopen_files_json")) or set()
                        for c in contributors
                        if "native_dlopen_files_json" in c.meta
                    )
                )
            )
            if existing_dl_row := con.execute(
                "SELECT value FROM meta WHERE key = 'native_dlopen_files_json'"
            ).fetchone():
                merged_dl |= _parse_json_set(str(existing_dl_row[0])) or set()
            if merged_dl or "native_dlopen_files_json" in extra_native_meta:
                extra_native_meta["native_dlopen_files_json"] = json.dumps(sorted(merged_dl))
            merged_ug = (
                _parse_json_set(extra_native_meta.get("native_unverified_gen_archs_json")) or set()
            ) | set().union(
                *(
                    _parse_json_set(c.meta.get("native_unverified_gen_archs_json")) or set()
                    for c in contributors
                    if "native_unverified_gen_archs_json" in c.meta
                )
            )
            if existing_ug_row := con.execute(
                "SELECT value FROM meta WHERE key = 'native_unverified_gen_archs_json'"
            ).fetchone():
                merged_ug |= _parse_json_set(str(existing_ug_row[0])) or set()
            if merged_ug or "native_unverified_gen_archs_json" in extra_native_meta:
                extra_native_meta["native_unverified_gen_archs_json"] = json.dumps(
                    sorted(merged_ug)
                )

        py_filter = (NATIVE_PORTAL_SENTINEL, NATIVE_TOUCH_QUALNAME, NATIVE_META_TOUCH_QUALNAME)
        rep_q_con = hl_rep_con if hl_rep_con is not None else con
        n_tests = int(
            rep_q_con.execute(
                "SELECT COUNT(DISTINCT test) FROM touch_rows WHERE test != ''"
            ).fetchone()[0]
        )
        n_native_files = int(
            rep_q_con.execute(
                "SELECT COUNT(DISTINCT file) FROM touch_rows WHERE file != ? AND qualname IN (?, ?)",
                py_filter,
            ).fetchone()[0]
        )
        touched_funcs = {
            (r[0], r[1])
            for r in con.execute(
                "SELECT DISTINCT file, qualname FROM touch_rows "
                "WHERE test != '' AND file != ? AND qualname NOT IN (?, ?, '<native_report_only>')",
                py_filter,
            )
        }
        touched_py_files = {f for f, _ in touched_funcs}
        n_files, n_funcs = len(touched_py_files), len(touched_funcs)

        if cli_meta_graph is not None and (
            not fuse_mode or extra_native_meta.get("native_schema") == NATIVE_SCHEMA_VERSION
        ):
            denom_files = len(cli_meta_graph.known_files)
            if raw_kf := extra_native_meta.get("native_known_files_json"):
                with contextlib.suppress(ValueError):
                    if isinstance(pkf := json.loads(raw_kf), list):
                        denom_files = len(pkf)
            print(
                f"CBTS native {NATIVE_SCHEMA_VERSION}: fused {len(cli_digests) or 1} graph(s) "
                f"(archs={sorted(cli_meta_graph.host_archs)}) -> flattened {n_native_pairs} "
                f"(case_stage, file) pairs across {n_native_files}/{denom_files} "
                f"native files ({unresolved_portals} unresolved portal(s))"
            )
        elif extra_native_meta.get("native_schema") == NATIVE_SCHEMA_VERSION:
            archs_out = json.loads(extra_native_meta.get("native_host_archs_json", "[]"))
            print(
                f"CBTS native {NATIVE_SCHEMA_VERSION}: merged aggregate metadata (archs={archs_out}) -> "
                f"{n_native_files} native files matched by the build graph"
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
        contrib_commits = {
            c.meta["commit"].strip().lower()
            for c in contributors
            if c.meta.get("commit", "").strip()
        }
        has_prov_conflict = _has_prov_conflict(
            contributors, env_commit, cli_meta_graph.commit if cli_meta_graph is not None else ""
        )
        if has_prov_conflict:
            meta["cbts_provenance_conflict"] = "1"
            meta["diagnostic_only"] = "1"
        elif not spool_only and not is_loose_raw_input:
            if agreed_c := (
                env_commit.lower()
                if env_commit
                else (next(iter(contrib_commits)) if len(contrib_commits) == 1 else "")
            ):
                meta["commit"] = agreed_c
        if spool_only:
            meta["spool_only"] = "1"
        elif is_loose_raw_input:
            meta["diagnostic_only"] = "1"
        meta.update(extra_native_meta)
        if unmapped_corrupt_sqlite:
            has_prov_conflict = True
            meta["cbts_provenance_conflict"] = "1"
        has_new_passed = (
            con.execute(
                "SELECT 1 FROM test_case_meta WHERE test != '' AND outcome = 'passed' LIMIT 1"
            ).fetchone()
            is not None
        )
        if has_prov_conflict or is_loose_raw_input or (not spool_only and not has_new_passed):
            if not spool_only and not has_prov_conflict:
                meta["diagnostic_only"] = "1"
            for k_rm in (
                "commit",
                "native_schema",
                "native_verified_stages_json",
                "native_dlopen_files_json",
                "native_unverified_gen_archs_json",
            ):
                meta.pop(k_rm, None)
            con.execute(
                "DELETE FROM meta WHERE key IN ('commit', 'native_schema', "
                "'native_verified_stages_json', 'native_dlopen_files_json', "
                "'native_unverified_gen_archs_json')"
            )

        if (
            out_sqlite is not None
            and _is_usable_selector_db(out_sqlite)
            and (spool_only or is_loose_raw_input or has_prov_conflict or not has_new_passed)
        ):
            raise click.UsageError(
                f"Refusing to overwrite usable selector DB {out_sqlite!r} with empty or diagnostic output"
            )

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

        if hl_rep_con is not None:
            db_nat_files = int(
                con.execute(
                    "SELECT COUNT(DISTINCT file.id) FROM file "
                    "JOIN symbol ON symbol.file_id = file.id "
                    "JOIN touch ON touch.symbol_id = symbol.id "
                    "WHERE symbol.qualname IN (?, ?) AND file.path != ?",
                    (NATIVE_TOUCH_QUALNAME, NATIVE_META_TOUCH_QUALNAME, NATIVE_PORTAL_SENTINEL),
                ).fetchone()[0]
            )
            meta_db = {**meta, "native_files": str(db_nat_files)}
            con.executemany("INSERT OR REPLACE INTO meta VALUES (?, ?)", list(meta_db.items()))
            con.commit()
            if has_prov_conflict or is_loose_raw_input:
                hl_rep_con.execute(
                    "DELETE FROM meta WHERE key IN ('commit', 'native_schema', 'native_verified_stages_json')"
                )
            hl_rep_con.executemany("INSERT OR REPLACE INTO meta VALUES (?, ?)", list(meta.items()))
            hl_rep_con.commit()
        else:
            con.executemany("INSERT OR REPLACE INTO meta VALUES (?, ?)", list(meta.items()))
            con.commit()
        if out_json:
            write_json(rep_q_con, out_json)
            print(f"wrote {out_json}")
        if out_dir:
            if full_html:
                write_html_tree(
                    out_dir, rep_q_con, rate_line, n_tests, n_data_files, n_native_files
                )
            else:
                write_summary_html(
                    out_dir, rate_line, n_tests, n_files, n_data_files, n_native_files
                )
            print(f"wrote {out_dir}/index.html")
        if hl_rep_con is not None:
            hl_rep_con.close()
            hl_rep_con = None
            with contextlib.suppress(OSError):
                os.unlink(hl_rep_path)
        con.close()
        con = None
        if out_sqlite is not None:
            os.replace(work_db_path, out_sqlite)
            print(f"wrote {out_sqlite}")
    finally:
        if hl_rep_con is not None:
            hl_rep_con.close()
        if hl_rep_path:
            with contextlib.suppress(OSError):
                if os.path.exists(hl_rep_path):
                    os.unlink(hl_rep_path)
        if con is not None:
            con.close()
        with contextlib.suppress(OSError):
            if os.path.exists(work_db_path):
                os.unlink(work_db_path)


if __name__ == "__main__":
    main()
