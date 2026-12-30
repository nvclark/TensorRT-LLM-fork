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
"""Targeted regression tests for pystart-report, TouchDB caching/readiness, audit, and blocks."""

from __future__ import annotations

import gzip
import json
import sqlite3
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner, Result

__extra_import_path__ = ["~/jenkins/scripts/cbts"]

import cbts.coverage.collection.compact_db as compact_db_mod  # noqa: E402
from cbts.blocks import Stage, infer_stage_host_arch, parse_stages_from_groovy  # noqa: E402
from cbts.command.coverage.collection.pystart_report import flatten_native_portals_into_sqlite  # noqa: E402
from cbts.command.coverage.collection.pystart_report import main as pystart_report_main  # noqa: E402
from cbts.command.coverage.selection.audit import main as audit_main  # noqa: E402
from cbts.coverage.collection.compact_db import merge_databases, write_leaf_database  # noqa: E402
from cbts.coverage.collection.native_build_graph import NativeBuildGraph  # noqa: E402
from cbts.coverage.collection.native_runtime import NATIVE_PORTAL_SENTINEL  # noqa: E402
from cbts.coverage.collection.toolchain_probe import ToolchainFacts  # noqa: E402
from cbts.coverage.selection.touch_db import TouchDB, _is_potentially_in_repo_portal  # noqa: E402

pytestmark = pytest.mark.cpu_only

_SHA_A, _SHA_B = "a" * 40, "b" * 40


def _sqlite_supports_attach_uri_by_default() -> bool:
    with sqlite3.connect(":memory:") as con:
        return "USE_URI" in {r[0] for r in con.execute("PRAGMA compile_options")}


_NEEDS_URI_COMPAT = not _sqlite_supports_attach_uri_by_default()


@pytest.fixture(autouse=True)
def _compat_sqlite_uri(monkeypatch: pytest.MonkeyPatch) -> None:
    if _NEEDS_URI_COMPAT:
        real_connect = sqlite3.connect
        monkeypatch.setattr(
            compact_db_mod.sqlite3,
            "connect",
            lambda db, *a, **kw: real_connect(db, *a, **({"uri": True} | kw)),
        )


def _py_filler(count: int = 35, prefix: str = "mod") -> set[tuple[str, str]]:
    return {(f"tensorrt_llm/{prefix}_{i}.py", f"fn_{i}") for i in range(count)}


def _save_graph(
    path: Path,
    arch: str,
    known: set[str],
    objects: dict[str, set[str]],
    portals: dict[str, set[str]],
    **kw: Any,
) -> Path:
    NativeBuildGraph(
        host_archs={arch},
        known_files=known,
        object_files=objects,
        portal_to_objects=portals,
        **kw,
    ).save_json_gz(path)
    return path


def _write_leaf(
    path: Path,
    stage: str,
    touches: dict[str, set[tuple[str, str]]],
    outcomes: Mapping[str, str] | None = None,
    *,
    uid: str | None = None,
    diagnostics: Mapping[str, Mapping[str, str]] | None = None,
    repository_root: str | Path | None = None,
) -> Path:
    puid = uid or f"{stage}/p1"
    if diagnostics is None:
        diagnostics = {
            puid: {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_torch_probe": "1",
                "cbts_cuda_dlsym": "1",
            }
        }
    write_leaf_database(
        path,
        stage=stage,
        process_uid=puid,
        touches=touches,
        outcomes=dict(outcomes) if outcomes is not None else {k: "passed" for k in touches if k},
        diagnostics=dict(diagnostics) if diagnostics else None,
        repository_root=str(repository_root) if repository_root else None,
    )
    return path


def _run_report(
    glob_pat: str | Path,
    out_sqlite: str | Path | None = None,
    *,
    graphs: Sequence[str | Path] = (),
    out_dir: str | Path | None = None,
    full_html: bool = False,
    out_json: str | Path | None = None,
    source_root: str | Path | None = None,
    expected_roster: str | None = None,
    allow_unrostered: bool = True,
    expect_ok: bool = True,
) -> Result:
    args = ["--glob", str(glob_pat)]
    if out_sqlite is not None:
        args += ["--out-sqlite", str(out_sqlite)]
    if out_dir is not None:
        args += ["--out-dir", str(out_dir)]
    if full_html:
        args.append("--full-html")
    if out_json is not None:
        args += ["--out-json", str(out_json)]
    if source_root is not None:
        args += ["--source-root", str(source_root)]
    if expected_roster is not None:
        args += ["--expected-roster", expected_roster]
    elif allow_unrostered:
        args.append("--allow-unrostered-stages")
    for g in graphs:
        args += ["--native-build-graph", str(g)]
    res = CliRunner().invoke(pystart_report_main, args)
    assert (res.exit_code == 0) == expect_ok, res.output
    return res


def test_unreadable_or_unsupported_native_graph_preserves_python_and_healthy_host(
    tmp_path: Path,
) -> None:
    """Verify unreadable or unsupported build graphs never abort Python report or healthy host."""
    repo = tmp_path / "repo"
    (repo / "tensorrt_llm").mkdir(parents=True)
    (repo / "tensorrt_llm" / "py_mod.py").write_text(
        "def py_fn():\n    return 1\n", encoding="utf-8"
    )

    cov_dir = tmp_path / "cov"
    cov_dir.mkdir()
    hit = {("tensorrt_llm/py_mod.py", "py_fn"), (NATIVE_PORTAL_SENTINEL, "cuda_kernel:k_simd")}
    _write_leaf(
        cov_dir / ".cbtscov.h100.sqlite",
        "DGX_H100-PyTorch-1",
        {"t.py::test_x86": hit},
        uid="h100/p1",
        repository_root=repo,
    )
    _write_leaf(
        cov_dir / ".cbtscov.gb10.sqlite",
        "GB10-PyTorch-1",
        {"t.py::test_arm": hit},
        uid="gb10/p1",
        repository_root=repo,
    )
    gx_path = _save_graph(
        tmp_path / "native_build_graph_x86_64.json.gz",
        "x86_64",
        {"cpp/x86_simd.cu"},
        {"x86.o": {"cpp/x86_simd.cu"}},
        {"cuda_kernel:k_simd": {"x86.o"}},
    )

    bad_corrupt = tmp_path / "corrupt_arm.json.gz"
    bad_corrupt.write_bytes(b"not-a-valid-gzip-stream")
    valid_prefix = gzip.compress(
        b'{"schema":"cbts-native-build-graph-v2","host_archs":["aarch64"],"files":['
    )
    bad_truncated = tmp_path / "truncated_stream_arm.json.gz"
    bad_truncated.write_bytes(valid_prefix[:-4])
    bad_schema = tmp_path / "unsupported_schema.json.gz"
    bad_schema.write_bytes(
        gzip.compress(b'{"schema":"unsupported-future-v99","host_archs":["aarch64"]}')
    )

    for idx, bad_arm in enumerate((bad_corrupt, bad_truncated, bad_schema)):
        out_db, out_html = tmp_path / f"dual_{idx}.sqlite", tmp_path / f"html_{idx}"
        res = _run_report(
            cov_dir / ".cbtscov.*.sqlite",
            out_db,
            graphs=(gx_path, bad_arm),
            out_dir=out_html,
            source_root=repo,
        )
        assert "warning: ignoring unusable native build graph" in res.output
        assert "2 tests · 1 product files touched" in (out_html / "index.html").read_text("utf-8")
        with TouchDB.open(out_db) as db:
            assert db.has_native_file_v1()
            assert db.native_host_archs() == frozenset({"x86_64"})
            assert db.native_covered_stage_families() == frozenset({"DGX_H100-PyTorch"})
            assert db.tests_touching_file("cpp/x86_simd.cu") == {
                "DGX_H100-PyTorch-1/t.py::test_x86"
            }
            assert db.meta("unresolved_portals") == "0"
            assert db.native_unresolved_portal_cases()[0] == frozenset(
                {"GB10-PyTorch-1/t.py::test_arm"}
            )

    out_only_bad = tmp_path / "only_bad.sqlite"
    _run_report(cov_dir / ".cbtscov.*.sqlite", out_only_bad, graphs=(bad_schema,), source_root=repo)
    with TouchDB.open(out_only_bad) as db:
        assert not db.has_native_file_v1()
        assert db.native_host_archs() == frozenset()
        assert db.native_covered_stage_families() == frozenset()
        assert db.meta("files") == "1" and db.meta("functions") == "1"


def test_touchdb_roundtrip_strict_drift_guard_and_cache_mutation_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify dynamic external discovery, TouchDB roundtrip, and cache mutation safety."""
    fake_dist = tmp_path / "fake_site" / "mv2_kimi_k3_vl-0.1.dist-info"
    fake_dist.mkdir(parents=True)
    (fake_dist / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: mv2_kimi_k3_vl\nVersion: 0.1\n", "utf-8"
    )
    monkeypatch.syspath_prepend(str(fake_dist.parent))
    # Dynamic stdlib, installed site-packages, and ToolchainFacts external namespace/SO checks
    custom_facts = ToolchainFacts()
    object.__setattr__(custom_facts, "external_torch_namespaces", ("custom_ext_ns", "aten"))
    object.__setattr__(custom_facts, "external_so_prefixes", ("libcustom_ext.so", "libc.so"))
    object.__setattr__(custom_facts, "external_namespaces", ("vg_catalog", "std"))
    for ext_portal in (
        "portal:unittest.mock:MagicMock",
        "portal:collections.abc:Mapping",
        "portal:_sqlite3.cpython-312-x86_64-linux-gnu.so:connect",
        "portal:pytest:main",
        "portal:yaml:safe_load",
        "torch_op:custom_ext_ns::op",
        "portal:libcustom_ext.so.1:fn",
    ):
        assert not _is_potentially_in_repo_portal(ext_portal, custom_facts), ext_portal
    for repo_portal in (
        "portal:tensorrt_llm._utils:fn",
        "portal:libalias_symlink.so:c_fn",
        "torch_op:trtllm::op",
        "portal:mv2_kimi_k3_vl:mnnvl_allgather_split",
        "torch_op:mv2_kimi_k3_vl::mnnvl_allgather_split",
        "torch_op:vg_catalog::swiglu_block_fp8",
    ):
        assert _is_potentially_in_repo_portal(repo_portal, custom_facts), repo_portal

    cov_dir = tmp_path / "cov"
    cov_dir.mkdir()
    _write_leaf(
        cov_dir / ".cbtscov.h100.sqlite",
        "DGX_H100-PyTorch-1",
        {
            "t.py::test_full": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:k1"), *_py_filler(35)},
            "t.py::test_sparse": {
                (NATIVE_PORTAL_SENTINEL, "cuda_kernel:k1"),
                *_py_filler(5, "sp"),
            },
        },
        uid="h100/p1",
    )
    g_path = _save_graph(
        tmp_path / "g.json.gz",
        "x86_64",
        {"cpp/k1.cu", "cpp/disjoint.cu"},
        {"k1.o": {"cpp/k1.cu"}, "d.o": {"cpp/disjoint.cu"}},
        {"cuda_kernel:k1": {"k1.o"}},
    )
    out_db = tmp_path / "touchmap.sqlite"
    _run_report(cov_dir / ".cbtscov.*.sqlite", out_db, graphs=(g_path,))

    with TouchDB.open(out_db) as db:
        db.known_tests().clear()
        assert len(db.known_tests()) == 2
        db.known_by_family()["DGX_H100-PyTorch"].clear()
        assert len(db.known_by_family()["DGX_H100-PyTorch"]) == 2
        db.tests_touching_file("cpp/k1.cu").clear()
        assert len(db.tests_touching_file("cpp/k1.cu")) == 2

        assert db.untrusted_tests("w.py", (), 0) == set()
        assert db.untrusted_tests("w.py", (), 10) == {"DGX_H100-PyTorch-1/t.py::test_sparse"}
        assert db.untrusted_tests("w.py", (), 30) == {"DGX_H100-PyTorch-1/t.py::test_sparse"}
        assert db.untrusted_tests("w.py", (), 40) == {
            "DGX_H100-PyTorch-1/t.py::test_full",
            "DGX_H100-PyTorch-1/t.py::test_sparse",
        }


def test_recursive_glob_isolation_overwrite_guards_and_spool_only_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify sibling run isolation, mixed/empty glob guards, and spool-only reducer."""
    monkeypatch.chdir(tmp_path)
    run_a, run_b = tmp_path / "run-A" / "shard1", tmp_path / "run-B"
    run_a.mkdir(parents=True)
    run_b.mkdir(parents=True)

    _write_leaf(
        run_a / ".cbtscov.h100.sqlite",
        "DGX_H100-PyTorch-1",
        {"t_a.py::test_a": {("tensorrt_llm/a.py", "fa")}},
        uid="h100/p1",
    )
    (run_a / ".tmp-.cbtscov.h100.sqlite").write_bytes(b"partial")
    (run_a / "partial.tmp.1.sqlite").write_bytes(b"partial")
    (run_b / ".cbtsnative.b.99.abcd.spool").write_text(
        "STAGE\tDGX_H100-PyTorch-1\nTEST\tt_b.py::test_from_run_b\ncuda_kernel:k_b\n",
        encoding="utf-8",
    )
    g_path = _save_graph(
        tmp_path / "g.json.gz",
        "x86_64",
        {"cpp/kb.cu"},
        {"kb.o": {"cpp/kb.cu"}},
        {"cuda_kernel:k_b": {"kb.o"}},
    )

    monkeypatch.setenv("GIT_COMMIT", _SHA_A)
    out_a = tmp_path / "out_a.sqlite"
    _run_report("run-A/**/.cbtscov.*.sqlite", out_a, graphs=(g_path,))
    with TouchDB.open(out_a) as db:
        assert db.known_tests() == {"DGX_H100-PyTorch-1/t_a.py::test_a"}
        assert db.tests_touching_file("cpp/kb.cu") == set()
        assert db.collection_commit() == _SHA_A

    coloc = tmp_path / "coloc"
    coloc.mkdir()
    exact_db = coloc / "agg_existing.sqlite"
    exact_db.write_bytes(out_a.read_bytes())
    (coloc / ".cbtsnative.s.1.1234.spool").write_text(
        "STAGE\tDGX_H100-PyTorch-1\nTEST\t\nCAPS\tdlsym=1\ncuda_kernel:k_b\n__CBTS_FINAL__\n",
        encoding="utf-8",
    )
    out_exact = tmp_path / "out_exact.sqlite"
    _run_report(exact_db, out_exact)
    with TouchDB.open(out_exact) as db:
        assert db.known_tests() == {"DGX_H100-PyTorch-1/t_a.py::test_a"}
        assert db.has_native_file_v1()

    sentinel = out_exact.read_bytes()
    empty_leaf_dir = tmp_path / "only_aggregate"
    empty_leaf_dir.mkdir()
    (empty_leaf_dir / "agg.sqlite").write_bytes(sentinel)
    for bad_glob in (
        "coloc/.cbts*",
        "coloc/agg_*.sqlite",
        "run-A/partial.tmp.1.sqlite",
        "only_aggregate/**",
        str(run_a / ".cbtscov.h100.sqlite"),
    ):
        _run_report(bad_glob, out_exact, expect_ok=False)
        assert out_exact.read_bytes() == sentinel

    loose_out = tmp_path / "loose_diag.sqlite"
    _run_report(run_a / ".cbtscov.h100.sqlite", loose_out, graphs=(g_path,))
    with TouchDB.open(loose_out) as db:
        assert not db.has_native_file_v1()
        assert db.native_covered_stages() == frozenset()

    spool_dir = tmp_path / "spool_only_run"
    spool_dir.mkdir()
    (spool_dir / ".cbtsnative.h100.10.aaaa.spool").write_text(
        "STAGE\tDGX_H100-PyTorch-1\nTEST\t\nCAPS\tdlsym=1\ncuda_kernel:k_b\n__CBTS_FINAL__\n",
        encoding="utf-8",
    )
    (spool_dir / ".cbtsnative.h100.11.bbbb.spool").write_text(
        "STAGE\tDGX_H100-PyTorch-1\nTEST\t\nCAPS\tdlsym=1\n__CBTS_FINAL__\n", encoding="utf-8"
    )
    out_spool, html_spool = tmp_path / "out_spool.sqlite", tmp_path / "html_spool"
    _run_report("spool_only_run/**", out_spool, graphs=(g_path,), out_dir=html_spool)
    assert "2 data files merged" in (html_spool / "index.html").read_text(encoding="utf-8")
    with TouchDB.open(out_spool) as db:
        assert db.native_collection_time_stages(["cpp/kb.cu"]) == frozenset({"DGX_H100-PyTorch-1"})
        assert not db.has_native_file_v1()
        assert db.native_covered_stage_families() == frozenset()


def test_gb10_groovy_host_arch_terminal_cbts_lookup_and_per_host_fallback(tmp_path: Path) -> None:
    """Verify GB10 markers, Groovy `+=`, terminal-only `-cbts` strip, and per-host fallback."""
    assert infer_stage_host_arch("GB10-PyTorch-1") == "aarch64"
    assert infer_stage_host_arch("GB10-PyTorch-Post-Merge-1") == "aarch64"
    assert infer_stage_host_arch("DGX_H100-PyTorch-1") == "x86_64"
    assert infer_stage_host_arch("MysteryCustomStage-1") == ""

    groovy = tmp_path / "L0_Test.groovy"
    groovy.write_text(
        'x86TestConfigs = [\n    "GH200-SimOnX86-1": ["x86", "l0_sim", 1, 1],\n]\n'
        'SBSATestConfigs = [\n    "GB10-PyTorch-1": ["gb10x", "l0_gb10", 1, 1],\n]\n'
        'SBSATestConfigs += [\n    "GB10-PyTorch-Post-Merge-1": ["gb10x-single", "l0_gb10", 1, 1],\n]\n'
        'mysteryConfigs = [\n    "Mystery-Custom-1": ["custom", "l0_custom", 1, 1],\n]\n',
        encoding="utf-8",
    )
    stages = parse_stages_from_groovy(groovy, include_post_merge=True)
    assert stages["GH200-SimOnX86-1"].cpu_arch == "x86"
    assert stages["GH200-SimOnX86-1"].mako["cpu"] == "x86_64"
    assert infer_stage_host_arch("GH200-SimOnX86-1", stages) == "x86_64"
    assert infer_stage_host_arch("GH200-SimOnX86-1-cbts", stages) == "x86_64"
    assert infer_stage_host_arch("GH200-SimOnX86-1-retry-1", stages) == "aarch64"
    assert stages["GB10-PyTorch-1"].cpu_arch == "sbsa"
    assert stages["GB10-PyTorch-Post-Merge-1"].cpu_arch == "sbsa"
    assert stages["Mystery-Custom-1"].cpu_arch == ""
    assert "cpu" not in stages["Mystery-Custom-1"].mako

    cov = tmp_path / "cov"
    cov.mkdir()
    portal_hit = {(NATIVE_PORTAL_SENTINEL, "portal:bindings.so:Cls.method")}
    for fn, st in (
        ("h100", "DGX_H100-PyTorch-1"),
        ("gb10_pre", "GB10-PyTorch-1"),
        ("gb10_post", "GB10-PyTorch-Post-Merge-1"),
    ):
        _write_leaf(cov / f".cbtscov.{fn}.sqlite", st, {"t.py::test_op": portal_hit})

    gx_path = _save_graph(
        tmp_path / "gx.json.gz",
        "x86_64",
        {"cpp/x86_exact.cpp", "cpp/x86_other.cpp"},
        {"x86_exact.o": {"cpp/x86_exact.cpp"}, "x86_other.o": {"cpp/x86_other.cpp"}},
        {
            "so:bindings.so": {"x86_exact.o", "x86_other.o"},
            "so_sym:bindings.so:Cls.method": {"x86_exact.o"},
        },
    )
    ga_path = _save_graph(
        tmp_path / "ga.json.gz",
        "aarch64",
        {"cpp/arm_fallback.cpp"},
        {"arm_fb.o": {"cpp/arm_fallback.cpp"}},
        {"so:bindings.so": {"arm_fb.o"}},
    )
    out_dual = tmp_path / "dual.sqlite"
    _run_report(cov / ".cbtscov.*.sqlite", out_dual, graphs=(gx_path, ga_path))
    with TouchDB.open(out_dual) as db:
        assert db.tests_touching_file("cpp/x86_exact.cpp") == {"DGX_H100-PyTorch-1/t.py::test_op"}
        assert db.tests_touching_file("cpp/x86_other.cpp") == set()
        assert db.tests_touching_file("cpp/arm_fallback.cpp") == {
            "GB10-PyTorch-1/t.py::test_op",
            "GB10-PyTorch-Post-Merge-1/t.py::test_op",
        }


def test_python_summary_isolation_zero_python_completeness_and_unresolved_portals(
    tmp_path: Path,
) -> None:
    """Verify Python report/rate isolation, 0-Python-func audit/trust, in-repo misses."""
    repo = tmp_path / "repo"
    (repo / "tensorrt_llm").mkdir(parents=True)
    (repo / "tensorrt_llm" / "only_py.py").write_text(
        "def py_fn():\n    return 1\n", encoding="utf-8"
    )

    cov = tmp_path / "cov"
    cov.mkdir()
    _write_leaf(
        cov / ".cbtscov.1.sqlite",
        "DGX_H100-PyTorch-1",
        {
            "t.py::test_mixed": {
                ("tensorrt_llm/only_py.py", "py_fn"),
                (NATIVE_PORTAL_SENTINEL, "cuda_kernel:k1"),
                (NATIVE_PORTAL_SENTINEL, "cuda_kernel:k2"),
            },
            "t.py::test_native_unresolved": {
                (NATIVE_PORTAL_SENTINEL, "torch_op:trtllm::mystery_op"),
                (NATIVE_PORTAL_SENTINEL, "portal:libalias_symlink.so:c_fn"),
            },
            "t.py::test_ext_noise": {
                ("tensorrt_llm/only_py.py", "py_fn"),
                (NATIVE_PORTAL_SENTINEL, "torch_op:aten::add"),
                (NATIVE_PORTAL_SENTINEL, "portal:libc.so.6:puts"),
                (NATIVE_PORTAL_SENTINEL, "cuda_kernel:_ZN2at6native18elementwise_kernelE"),
            },
            "": {(NATIVE_PORTAL_SENTINEL, "torch_op:trtllm::collect_unresolved")},
        },
        outcomes={
            "t.py::test_mixed": "passed",
            "t.py::test_native_unresolved": "passed",
            "t.py::test_ext_noise": "passed",
            "t.py::test_outcome_only": "passed",
        },
        uid="h100/p1",
        repository_root=repo,
    )
    gp = _save_graph(
        tmp_path / "g.json.gz",
        "x86_64",
        {"cpp/k1.cu", "cpp/k2.cu"},
        {"k1.o": {"cpp/k1.cu"}, "k2.o": {"cpp/k2.cu"}},
        {"cuda_kernel:k1": {"k1.o"}, "cuda_kernel:k2": {"k2.o"}},
    )

    out_flat, html_flat, json_flat = (
        tmp_path / "flat.sqlite",
        tmp_path / "html_flat",
        tmp_path / "flat.json",
    )
    _run_report(
        cov / ".cbtscov.*.sqlite",
        out_flat,
        graphs=(gp,),
        out_dir=html_flat,
        full_html=True,
        out_json=json_flat,
        source_root=repo,
    )
    index_html = (html_flat / "index.html").read_text(encoding="utf-8")
    assert (
        "1 product files touched" in index_html
        and "2 native files matched by the build graph" in index_html
    )
    jmap = json.loads(json_flat.read_text(encoding="utf-8"))
    assert "DGX_H100-PyTorch-1/t.py::test_outcome_only" not in jmap
    assert "DGX_H100-PyTorch-1/t.py::test_native_unresolved" in jmap

    with TouchDB.open(out_flat) as db:
        assert (
            db.meta("files"),
            db.meta("functions"),
            db.meta("native_files"),
            db.meta("tests"),
        ) == (
            "1",
            "1",
            "2",
            "3",
        )
        assert db.meta("file_rate_pct") == "100.00" and db.meta("func_rate_pct") == "100.00"
        assert db.per_test_footprint() == {
            "DGX_H100-PyTorch-1/t.py::test_mixed": 1,
            "DGX_H100-PyTorch-1/t.py::test_native_unresolved": 0,
            "DGX_H100-PyTorch-1/t.py::test_ext_noise": 1,
        }
        untrusted = db.untrusted_tests("w.py", (), 2)
        assert {
            "DGX_H100-PyTorch-1/t.py::test_native_unresolved",
            "DGX_H100-PyTorch-1/t.py::test_mixed",
        } <= untrusted
        assert db.native_unresolved_portal_cases() == (
            frozenset({"DGX_H100-PyTorch-1/t.py::test_native_unresolved"}),
            frozenset({"DGX_H100-PyTorch-1"}),
        )

    audit_res = CliRunner().invoke(
        audit_main, ["--db", str(out_flat), "--list-untrusted", "--test-db", ""]
    )
    assert audit_res.exit_code == 0, audit_res.output
    assert "known tests: 3 (2 with Python hits)" in audit_res.output
    assert (
        "[    0 Python funcs] DGX_H100-PyTorch-1/t.py::test_native_unresolved" in audit_res.output
    )


def test_overflow_sibling_protection_periodic_readiness_and_aggregate_remerge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify (including lone periodic snapshot & attribution taint), and re-merge."""
    cov, periodic_only = tmp_path / "cov", tmp_path / "periodic"
    cov.mkdir()
    periodic_only.mkdir()
    full_diag = {
        "cbts_native_final": "1",
        "cbts_cuda_probe": "1",
        "cbts_torch_probe": "1",
        "cbts_cuda_dlsym": "1",
    }

    h100_uid = "DGX_H100-PyTorch-1/host.XAbCdEf12.pid101"
    _write_leaf(
        cov / ".cbtscov.s1.sqlite",
        "DGX_H100-PyTorch-1",
        {"t.py::case_a": _py_filler(35), "t.py::case_b": _py_filler(35)},
        uid=h100_uid,
        diagnostics={h100_uid: full_diag},
    )
    (cov / ".cbtsnative.s1.100.1111.spool").write_text(
        "STAGE\tDGX_H100-PyTorch-1\nTEST\t\nCAPS\tdlsym=1\n"
        "__CBTS_OVERFLOW__\ncuda_kernel:k_a\n__CBTS_FINAL__\n",
        encoding="utf-8",
    )
    _write_leaf(
        periodic_only / ".cbtscov.per.sqlite",
        "A100X-PyTorch-1",
        {"t.py::case_p": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:k_a"), *_py_filler(35)}},
        uid="A100X-PyTorch-1/node1.X12345678.pid999",
        diagnostics={},
    )
    rtx_uid = "RTXPro6000D-PyTorch-1/host.XZyXwVu98.pid102"
    _write_leaf(
        cov / ".cbtscov.s2.sqlite",
        "RTXPro6000D-PyTorch-1",
        {"t.py::case_ok": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:k_a"), *_py_filler(35)}},
        uid=rtx_uid,
        diagnostics={rtx_uid: full_diag},
    )
    gp = _save_graph(
        tmp_path / "g.json.gz",
        "x86_64",
        {"cpp/ka.cu"},
        {"ka.o": {"cpp/ka.cu"}},
        {"cuda_kernel:k_a": {"ka.o"}},
    )

    out_ov = tmp_path / "ov.sqlite"
    _run_report(cov / ".cbtscov.*.sqlite", out_ov, graphs=(gp,))
    with TouchDB.open(out_ov) as db:
        assert db.tests_touching_file("cpp/ka.cu") == {
            "RTXPro6000D-PyTorch-1/t.py::case_ok",
        }
        assert db.native_collection_time_stages(["cpp/ka.cu"]) == frozenset({"DGX_H100-PyTorch-1"})
        untrusted = db.untrusted_tests("w.py", (), 30)
        assert {
            "DGX_H100-PyTorch-1/t.py::case_a",
            "DGX_H100-PyTorch-1/t.py::case_b",
        } <= untrusted
        assert "RTXPro6000D-PyTorch-1/t.py::case_ok" not in untrusted
        assert db.native_covered_stages() == frozenset({"RTXPro6000D-PyTorch-1"})
        two_splits = {
            "RTXPro6000D-PyTorch-1": Stage("RTXPro6000D-PyTorch-1", "l0_rtx", "x86", 1, 2),
            "RTXPro6000D-PyTorch-2": Stage("RTXPro6000D-PyTorch-2", "l0_rtx", "x86", 2, 2),
        }
        assert db.native_covered_stage_families(groovy_stages=two_splits) == frozenset()

    out_per_cli = tmp_path / "per_cli.sqlite"
    _run_report(periodic_only / ".cbtscov.*.sqlite", out_per_cli, graphs=(gp,))
    with TouchDB.open(out_per_cli) as db:
        assert db.native_covered_stages() == frozenset()

    out_per_raw = tmp_path / "per_raw.sqlite"
    con_raw = merge_databases([periodic_only / ".cbtscov.per.sqlite"], out_per_raw)
    assert flatten_native_portals_into_sqlite(con_raw, gp) == 1
    con_raw.execute("DELETE FROM meta WHERE key = 'native_verified_stages_json'")
    con_raw.commit()
    con_raw.close()
    with TouchDB.open(out_per_raw) as db:
        assert db.native_covered_stages() == frozenset()

    # Two-host aggregate re-merge (0 or 1 graph re-supplied) + commit mismatch fallback
    x86_dir, arm_dir, both_dir, aggs = (
        tmp_path / "x86_l",
        tmp_path / "arm_l",
        tmp_path / "both_l",
        tmp_path / "aggs",
    )
    for d in (x86_dir, arm_dir, both_dir / "x", both_dir / "a", aggs):
        d.mkdir(parents=True)
    simd_touches = {
        "t.py::test_simd": {(NATIVE_PORTAL_SENTINEL, "torch_op:trtllm::simd"), *_py_filler(35)}
    }
    _write_leaf(x86_dir / ".cbtscov.h100.sqlite", "DGX_H100-PyTorch-1", simd_touches, uid="h100/p1")
    _write_leaf(arm_dir / ".cbtscov.gb10.sqlite", "GB10-PyTorch-1", simd_touches, uid="gb10/p1")
    (both_dir / "x" / ".cbtscov.h100.sqlite").write_bytes(
        (x86_dir / ".cbtscov.h100.sqlite").read_bytes()
    )
    (both_dir / "a" / ".cbtscov.gb10.sqlite").write_bytes(
        (arm_dir / ".cbtscov.gb10.sqlite").read_bytes()
    )

    gx_p = _save_graph(
        tmp_path / "gx.json.gz",
        "x86_64",
        {"cpp/simd.cpp", "cpp/x86.h"},
        {"simd.o": {"cpp/simd.cpp", "cpp/x86.h"}},
        {"op_name:trtllm::simd": {"simd.o"}},
    )
    ga_p = _save_graph(
        tmp_path / "ga.json.gz",
        "aarch64",
        {"cpp/simd.cpp", "cpp/arm.h"},
        {"simd.o": {"cpp/simd.cpp", "cpp/arm.h"}},
        {"op_name:trtllm::simd": {"simd.o"}},
    )

    monkeypatch.setenv("GIT_COMMIT", _SHA_A)
    direct_db, agg_x, agg_a = (
        tmp_path / "direct.sqlite",
        aggs / "agg_x86.sqlite",
        aggs / "agg_arm.sqlite",
    )
    _run_report(both_dir / "**" / ".cbtscov.*.sqlite", direct_db, graphs=(gx_p, ga_p))
    _run_report(x86_dir / ".cbtscov.*.sqlite", agg_x, graphs=(gx_p,))
    _run_report(arm_dir / ".cbtscov.*.sqlite", agg_a, graphs=(ga_p,))

    remerged_0, remerged_1 = tmp_path / "remerged_0.sqlite", tmp_path / "remerged_1.sqlite"
    _run_report(aggs / "agg_*.sqlite", remerged_0)
    _run_report(aggs / "agg_*.sqlite", remerged_1, graphs=(gx_p,))
    with TouchDB.open(direct_db) as d_ref:
        for cand in (remerged_0, remerged_1):
            with TouchDB.open(cand) as db:
                assert db.has_native_file_v1() and db.collection_commit() == _SHA_A
                assert db.native_host_archs() == d_ref.native_host_archs()
                assert db.known_native_files() == d_ref.known_native_files()
                assert db.native_covered_stage_families() == d_ref.native_covered_stage_families()
                for fp in ("cpp/simd.cpp", "cpp/x86.h", "cpp/arm.h"):
                    assert db.tests_touching_file(fp) == d_ref.tests_touching_file(fp)

    mismatch_dir = tmp_path / "mismatch"
    mismatch_dir.mkdir()
    (mismatch_dir / "a.sqlite").write_bytes(agg_x.read_bytes())
    monkeypatch.setenv("GIT_COMMIT", _SHA_B)
    _run_report(arm_dir / ".cbtscov.*.sqlite", mismatch_dir / "b.sqlite", graphs=(ga_p,))
    out_mismatch = tmp_path / "out_mismatch.sqlite"
    _run_report(mismatch_dir / "*.sqlite", out_mismatch)
    with TouchDB.open(out_mismatch) as db:
        assert not db.has_native_file_v1() and len(db.known_tests()) == 2

    # MPI pool worker roster (`cbts_expected_mpi_workers` + `cbts_mpi_worker`) rejects masked missing worker
    mpi_dir = tmp_path / "mpi_cov"
    mpi_dir.mkdir()
    fdiag = {
        "cbts_native_final": "1",
        "cbts_cuda_probe": "1",
        "cbts_torch_probe": "1",
        "cbts_cuda_dlsym": "1",
    }
    write_leaf_database(
        str(mpi_dir / ".cbtscov.mpi.sqlite"),
        stage="DGX_H100-PyTorch-1",
        process_uid="DGX_H100-PyTorch-1/outer",
        touches={"t.py::test_mpi": {(NATIVE_PORTAL_SENTINEL, "sym:f"), *_py_filler(35)}},
        outcomes={"t.py::test_mpi": "passed"},
        diagnostics={
            "DGX_H100-PyTorch-1/outer": fdiag,
            "DGX_H100-PyTorch-1/inner": {**fdiag, "cbts_expected_mpi_workers": "2"},
            "DGX_H100-PyTorch-1/w1": {**fdiag, "cbts_mpi_worker": "1"},
        },
    )
    mpi_miss_db = tmp_path / "mpi_miss.sqlite"
    _run_report(mpi_dir / ".cbtscov.*.sqlite", mpi_miss_db, graphs=(gx_p,))
    with TouchDB.open(mpi_miss_db) as mdb:
        assert "DGX_H100-PyTorch-1" not in mdb.native_covered_stages()

    # Deferred `mpi4py.futures.server` `_sync_set_data` env injection after `PyStartTracker.__init__`
    import os as _os_m
    import subprocess as _sp_m
    import sys as _sys_m

    mpi_srv_dir = tmp_path / "mpi_srv"
    mpi_srv_src = tmp_path / "mpi_srv_src"
    mpi_srv_src.mkdir()
    clean_env = {k: v for k, v in _os_m.environ.items() if not k.startswith("CBTS_")}
    cbts_outer = str(Path(__file__).resolve().parents[4] / "jenkins" / "scripts" / "cbts")
    clean_env["PYTHONPATH"] = _os_m.pathsep.join(
        [
            cbts_outer,
            *(
                p
                for p in clean_env.get("PYTHONPATH", "").split(_os_m.pathsep)
                if p
                and _os_m.path.basename(p.rstrip("/")) != "cbts_injectors"
                and _os_m.path.normpath(p) != _os_m.path.normpath(cbts_outer)
            ),
        ]
    )
    kept_pl = [
        e
        for tok in clean_env.get("LD_PRELOAD", "").split(":")
        for e in tok.split()
        if e and "libcbts_cuda_hook" not in _os_m.path.basename(e)
    ]
    if kept_pl:
        clean_env["LD_PRELOAD"] = ":".join(kept_pl)
    else:
        clean_env.pop("LD_PRELOAD", None)
    _sp_m.run(
        [
            _sys_m.executable,
            "-B",
            "-c",
            "import os, sqlite3, sys\n"
            "from cbts.coverage.collection.pystart import PyStartTracker\n"
            "tr = PyStartTracker([sys.argv[1]], sys.argv[2], stage='DGX_H100-PyTorch-1')\n"
            "os.environ['CBTS_MPI_WORKER'] = '1'\n"
            "assert tr.start()\n"
            "try:\n"
            "    assert os.environ.get('CBTS_MPI_WORKER') is None\n"
            "    lf = tr.save(final=True)\n"
            "finally:\n"
            "    tr.stop()\n"
            "assert lf is not None\n"
            "with sqlite3.connect(lf) as c:\n"
            '    assert c.execute("SELECT value FROM process_diagnostic WHERE '
            "key = 'cbts_mpi_worker'\").fetchone() == ('1',)\n",
            str(mpi_srv_src),
            str(mpi_srv_dir),
        ],
        env=clean_env,
        check=True,
    )

    # Single-step and fuse_mode=True re-merge with withheld `unverified_generated_input` CLI
    # graph preserve `dlopen_initializer_files`
    monkeypatch.setenv("GIT_COMMIT", _SHA_A)
    ga_unv_p = tmp_path / "ga_unver.json.gz"
    NativeBuildGraph(
        host_archs={"aarch64"},
        known_files={"cpp/kx.cu"},
        dlopen_initializer_files={"cpp/kx.cu", "scripts/gen_unver.py"},
        incomplete_host_reason="unverified_generated_input:unver.inc",
    ).save_json_gz(ga_unv_p)
    unv_step1 = tmp_path / "unv_step1.sqlite"
    _run_report(x86_dir / ".cbtscov.*.sqlite", unv_step1, graphs=(ga_unv_p,))
    from cbts.coverage.selection.selector import CoverageSelector

    with TouchDB.open(unv_step1) as db_u1:
        assert {"cpp/kx.cu", "scripts/gen_unver.py"} <= db_u1.native_dlopen_initializer_files()
        sel_on = CoverageSelector(db_u1, tmp_path, native_mode="enabled").decide(
            ["scripts/gen_unver.py"], {"scripts/gen_unver.py": "@@ -1 +1 @@\n-x=1\n+x=2\n"}
        )
        assert not sel_on.ok and "native_generator_input_changed" in sel_on.reason
    unv_fuse = tmp_path / "unv_fuse.sqlite"
    _run_report(agg_x, unv_fuse, graphs=(ga_unv_p,))
    with TouchDB.open(unv_fuse) as db_uf:
        assert {"cpp/kx.cu", "scripts/gen_unver.py"} <= db_uf.native_dlopen_initializer_files()
        assert "aarch64" in db_uf.native_unverified_gen_archs()
    unv_remerge = tmp_path / "unv_remerge.sqlite"
    _run_report(unv_step1, unv_remerge)
    with TouchDB.open(unv_remerge) as db_ur:
        assert {"cpp/kx.cu", "scripts/gen_unver.py"} <= db_ur.native_dlopen_initializer_files()
        assert "aarch64" in db_ur.native_unverified_gen_archs()
    unv_fuse_re = tmp_path / "unv_fuse_re.sqlite"
    _run_report(unv_fuse, unv_fuse_re)
    with TouchDB.open(unv_fuse_re) as db_ufr:
        assert "aarch64" in db_ufr.native_unverified_gen_archs()
    ga_star_p = tmp_path / "ga_star.json.gz"
    NativeBuildGraph(
        host_archs=set(),
        commit=_SHA_A,
        incomplete_host_reason="unverified_generated_input:star.inc",
    ).save_json_gz(ga_star_p)
    unv_star = tmp_path / "unv_star.sqlite"
    _run_report(x86_dir / ".cbtscov.*.sqlite", unv_star, graphs=(ga_star_p,))
    with TouchDB.open(unv_star) as db_us:
        sel_st = CoverageSelector(db_us, tmp_path, native_mode="enabled").decide(
            ["scripts/unlisted_gen.py"], {"scripts/unlisted_gen.py": "@@ -1 +1 @@\n-x=1\n+x=2\n"}
        )
        assert not sel_st.ok and "native_unverified_generator_input" in sel_st.reason
    with TouchDB.open(agg_x) as db_ax0, TouchDB.open(agg_a) as db_aa0:
        x86_st0 = next(iter(db_ax0.native_covered_stages()))
        arm_st0 = next(iter(db_aa0.native_covered_stages()))
    inc_in = tmp_path / "inc_in"
    inc_in.mkdir()
    (inc_in / ".cbtscov.agg_x86.sqlite").write_bytes(agg_x.read_bytes())
    _write_leaf(
        inc_in / ".cbtscov.gb10_c.sqlite",
        arm_st0,
        simd_touches,
        uid="gb10/p_inc",
        diagnostics={"gb10/p_inc": {**fdiag, "cbts_build_commit": _SHA_A}},
    )
    inc_roster_p = tmp_path / "inc_roster.json"
    inc_roster_p.write_text(json.dumps({"stages": [arm_st0], "vetoed_stages": []}))
    inc_fused = tmp_path / "inc_fused.sqlite"
    _run_report(
        inc_in / ".cbtscov.*.sqlite",
        inc_fused,
        graphs=(ga_p,),
        expected_roster=str(inc_roster_p),
        allow_unrostered=False,
    )
    with TouchDB.open(inc_fused) as db_if:
        assert {x86_st0, arm_st0} <= db_if.native_covered_stages()
    # Same-commit aggregate with incompatible native graph digest strips native meta while
    # keeping `native_mode="off"` Python selection usable
    gx_alt_p = _save_graph(
        tmp_path / "gx_alt.json.gz",
        "x86_64",
        {"cpp/other_simd.cpp"},
        {"o.o": {"cpp/other_simd.cpp"}},
        {"op_name:trtllm::simd": {"o.o"}},
    )
    f04_out = tmp_path / "f04_out.sqlite"
    _run_report(agg_x, f04_out, graphs=(gx_alt_p,))
    (tmp_path / "tensorrt_llm").mkdir(exist_ok=True)
    (tmp_path / "tensorrt_llm/mod_0.py").write_text("def fn_0():\n    return 2\n", encoding="utf-8")
    with TouchDB.open(f04_out) as db_f04:
        assert not db_f04.has_native_file_v1() and not db_f04.has_valid_native_veto_meta()
        assert db_f04.meta("diagnostic_only") != "1"
        assert (
            CoverageSelector(db_f04, tmp_path, native_mode="off")
            .decide(
                ["tensorrt_llm/mod_0.py"],
                {
                    "tensorrt_llm/mod_0.py": "@@ -1,2 +1,2 @@\n def fn_0():\n-    return 1\n+    return 2\n"
                },
            )
            .ok
        )

    # Python `trtllm::*` custom_op `<native_portal>` preserved across aggregate re-merge +
    # secondary `merge_databases` on `cbts_cuda_dlsym='0'` + `unverified_generated_input` on
    # `tensorrt_llm/` Python file
    pyop_dir = tmp_path / "pyop_x86"
    pyop_dir.mkdir()
    _write_leaf(
        pyop_dir / ".cbtscov.h100_pyop.sqlite",
        "DGX_H100-PyTorch-1",
        {
            "t.py::test_pyop": {
                (NATIVE_PORTAL_SENTINEL, "torch_op:trtllm::attn_custom_op_inplace"),
                (NATIVE_PORTAL_SENTINEL, "torch_op:trtllm::simd"),
                *_py_filler(35),
            }
        },
        uid="h100/pyop1",
        diagnostics={"h100/pyop1": {**fdiag, "cbts_build_commit": _SHA_A}},
    )
    agg_pyop, agg_pyop_re = tmp_path / "agg_pyop.sqlite", tmp_path / "agg_pyop_re.sqlite"
    _run_report(pyop_dir / ".cbtscov.*.sqlite", agg_pyop, graphs=(gx_p,))
    _run_report(agg_pyop, agg_pyop_re)
    with TouchDB.open(agg_pyop_re) as db_pr:
        assert "DGX_H100-PyTorch-1" in db_pr.native_covered_stages()
    with TouchDB.open(unv_fuse) as db_uf2:
        sel_ph = CoverageSelector(
            db_uf2,
            tmp_path,
            native_mode="enabled",
            groovy_stages={
                "DGX_H100-PyTorch-1": Stage("DGX_H100-PyTorch-1", "l0_h", "x86", 1, 1),
                "GB10-PyTorch-1": Stage("GB10-PyTorch-1", "l0_g", "sbsa", 1, 1),
            },
        ).decide(
            ["tensorrt_llm/mod_0.py"],
            {
                "tensorrt_llm/mod_0.py": "@@ -1,2 +1,2 @@\n def fn_0():\n-    return 1\n+    return 2\n"
            },
        )
        assert "GB10-PyTorch" not in sel_ph.skippable
    dl0_a, dl0_b = tmp_path / "dl0_a.sqlite", tmp_path / "dl0_b.sqlite"
    for p_dl0 in (dl0_a, dl0_b):
        _write_leaf(
            p_dl0,
            "DGX_H100-PyTorch-1",
            {"t.py::t1": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:k_a")}},
            uid="h100/dl0",
            diagnostics={
                "h100/dl0": {
                    "cbts_native_final": "1",
                    "cbts_cuda_probe": "1",
                    "cbts_cuda_dlsym": "0",
                    "cbts_torch_probe": "1",
                    "cbts_torch_imported": "1",
                }
            },
        )
    with merge_databases([dl0_a, dl0_b], tmp_path / "m_dl0.sqlite") as con_dl0:
        assert (
            con_dl0.execute(
                "SELECT 1 FROM process_diagnostic WHERE key = 'cbts_torch_failed'"
            ).fetchone()
            is None
        )
    # `--allow-unrostered-stages` fusion still rejects new leaf stage with mismatched `cbts_build_commit`
    bad_bc_in = tmp_path / "bad_bc_in"
    bad_bc_in.mkdir()
    (bad_bc_in / ".cbtscov.agg_x86.sqlite").write_bytes(agg_x.read_bytes())
    _write_leaf(
        bad_bc_in / ".cbtscov.gb10_dirty.sqlite",
        arm_st0,
        simd_touches,
        uid="gb10/p_dirty",
        diagnostics={"gb10/p_dirty": {**fdiag, "cbts_build_commit": _SHA_B}},
    )
    bad_bc_out = tmp_path / "bad_bc_out.sqlite"
    _run_report(bad_bc_in / ".cbtscov.*.sqlite", bad_bc_out, graphs=(ga_p,), allow_unrostered=True)
    with TouchDB.open(bad_bc_out) as db_bbc:
        assert (
            x86_st0 in db_bbc.native_covered_stages()
            and arm_st0 not in db_bbc.native_covered_stages()
        )
    # Incremental `--expected-roster` fusion preserves prior verified aggregate stage with
    # residual Python `trtllm::*` custom op
    pyop_inc_in = tmp_path / "pyop_inc_in"
    pyop_inc_in.mkdir()
    (pyop_inc_in / ".cbtscov.agg_pyop.sqlite").write_bytes(agg_pyop.read_bytes())
    (pyop_inc_in / ".cbtscov.gb10_c.sqlite").write_bytes(
        (inc_in / ".cbtscov.gb10_c.sqlite").read_bytes()
    )
    pyop_inc_out = tmp_path / "pyop_inc_out.sqlite"
    _run_report(
        pyop_inc_in / ".cbtscov.*.sqlite",
        pyop_inc_out,
        graphs=(ga_p,),
        expected_roster=str(inc_roster_p),
        allow_unrostered=False,
    )
    with TouchDB.open(pyop_inc_out) as db_pyi:
        assert db_pyi.native_covered_stages() == frozenset({x86_st0, arm_st0})


def test_v3_spool_truncation_torch_readiness_compaction_provenance_and_partial_remerge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify file-v3 spool tail check, Torch readiness, compaction provenance, and partial re-merge."""
    from cbts.coverage.collection.compact_db import SCHEMA_VERSION
    from cbts.coverage.collection.native_runtime import _wheel_matches
    from cbts.coverage.selection.touch_db import NATIVE_SCHEMA_VERSION

    assert SCHEMA_VERSION == "6" and NATIVE_SCHEMA_VERSION == "file-v3"

    # External wheel with empty expected commit fails closed (`False`)
    w_site = tmp_path / "ext_wheel_site" / "tensorrt_llm-1.0.dist-info"
    w_site.mkdir(parents=True)
    (w_site / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: tensorrt-llm\nVersion: 1.0\n"
        f"Project-URL: Source Commit, https://github.com/NVIDIA/TensorRT-LLM/commit/{_SHA_A}\n",
        "utf-8",
    )
    monkeypatch.syspath_prepend(str(w_site.parent))
    assert _wheel_matches("", "") is False
    assert _wheel_matches(_SHA_A, "") is True

    gx = _save_graph(
        tmp_path / "gx.json.gz",
        "x86_64",
        {"cpp/k1.cu"},
        {"k1.o": {"cpp/k1.cu"}},
        {"cuda_kernel:k1": {"k1.o"}},
    )

    # Truncated / untagged spools keep hits on `(stage, '')`, taint stage, and do NOT certify readiness or dlsym
    for idx, bad_spool in enumerate(
        (
            "STAGE\tDGX_H100-PyTorch-1\n",
            "STAGE\tDGX_H100-PyTorch-1\nTEST\t\nCAPS\tdlsym=1\ncuda_kernel:k1\n",
            "DGX_H100-PyTorch-1\nt.py::test_old\ncuda_kernel:k1\n",
        )
    ):
        sdir = tmp_path / f"bad_sp_{idx}"
        sdir.mkdir()
        _write_leaf(
            sdir / ".cbtscov.h100.sqlite",
            "DGX_H100-PyTorch-1",
            {"t.py::t1": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:k1"), *_py_filler(35)}},
        )
        (sdir / f".cbtsnative.DGX_H100-PyTorch-1.{idx}.abcd.spool").write_text(bad_spool, "utf-8")
        out_s = tmp_path / f"bad_sp_{idx}.sqlite"
        _run_report(sdir / ".cbtscov.*.sqlite", out_s, graphs=(gx,))
        with TouchDB.open(out_s) as db:
            assert db.native_covered_stages() == frozenset()
            if idx > 0:
                assert "DGX_H100-PyTorch-1" in db.native_collection_time_stages(["cpp/k1.cu"])

    # GPU Python leaf missing both Torch fields is rejected; explicit `cbts_torch_imported='0'` passes
    no_torch_dir, ok_notorch_dir = tmp_path / "no_torch", tmp_path / "ok_notorch"
    no_torch_dir.mkdir()
    ok_notorch_dir.mkdir()
    _write_leaf(
        no_torch_dir / ".cbtscov.h100.sqlite",
        "DGX_H100-PyTorch-1",
        {"t.py::t1": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:k1")}},
        uid="h100/p1",
        diagnostics={
            "h100/p1": {"cbts_native_final": "1", "cbts_cuda_probe": "1", "cbts_cuda_dlsym": "1"}
        },
    )
    _write_leaf(
        ok_notorch_dir / ".cbtscov.h100.sqlite",
        "DGX_H100-PyTorch-1",
        {"t.py::t1": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:k1")}},
        uid="h100/p1",
        diagnostics={
            "h100/p1": {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_cuda_dlsym": "1",
                "cbts_torch_imported": "0",
            }
        },
    )
    _run_report(no_torch_dir / ".cbtscov.*.sqlite", tmp_path / "nt.sqlite", graphs=(gx,))
    _run_report(ok_notorch_dir / ".cbtscov.*.sqlite", tmp_path / "ok_nt.sqlite", graphs=(gx,))
    with (
        TouchDB.open(tmp_path / "nt.sqlite") as db_nt,
        TouchDB.open(tmp_path / "ok_nt.sqlite") as db_ok,
    ):
        assert db_nt.native_covered_stages() == frozenset()
        assert db_ok.native_covered_stages() == frozenset({"DGX_H100-PyTorch-1"})

    # Negative diagnostic priority merge between finals + checkpoint isolation + per-attempt child check
    ck1, ck2, merged_ck = tmp_path / "ck1.sqlite", tmp_path / "ck2.sqlite", tmp_path / "mck.sqlite"
    _write_leaf(
        ck1,
        "DGX_H100-PyTorch-1",
        {"t.py::t1": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:k1")}},
        uid="h100/same",
        diagnostics={
            "h100/same": {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_torch_probe": "1",
                "cbts_cuda_dlsym": "1",
            }
        },
    )
    _write_leaf(
        ck2,
        "DGX_H100-PyTorch-1",
        {"t.py::t1": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:k1")}},
        uid="h100/same",
        diagnostics={
            "h100/same": {"cbts_native_final": "1", "cbts_cuda_probe": "0", "cbts_cuda_dlsym": "0"}
        },
    )
    merge_databases([ck1, ck2], merged_ck).close()
    with sqlite3.connect(merged_ck) as mc:
        dmap = dict(mc.execute("SELECT key, value FROM process_diagnostic_rows"))
        assert dmap["cbts_cuda_probe"] == "0" and dmap["cbts_cuda_dlsym"] == "0"

    ckpt_mask, fin_bad = tmp_path / "ckpt_mask.sqlite", tmp_path / "fin_bad.sqlite"
    _write_leaf(
        ckpt_mask,
        "L0_DGX_H100",
        {"t.py::t1": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:k1")}},
        uid="h100/v",
        diagnostics={
            "h100/v": {
                "cbts_cuda_probe": "1",
                "cbts_torch_probe": "1",
                "cbts_cuda_dlsym": "1",
                "cbts_torch_imported": "0",
            }
        },
    )
    _write_leaf(
        fin_bad,
        "L0_DGX_H100",
        {"t.py::t1": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:k1")}},
        uid="h100/v",
        diagnostics={
            "h100/v": {"cbts_native_final": "1", "cbts_cuda_probe": "1", "cbts_cuda_dlsym": "1"}
        },
    )
    for idx_m, pair_m in enumerate(([ckpt_mask, fin_bad], [fin_bad, ckpt_mask])):
        m1_db = tmp_path / f"m1_{idx_m}.sqlite"
        con_m1 = merge_databases(pair_m, m1_db)
        flatten_native_portals_into_sqlite(con_m1, gx, expected_roster={"stages": ["L0_DGX_H100"]})
        con_m1.close()
        with TouchDB.open(m1_db) as t_m1:
            assert t_m1.native_covered_stages() == frozenset()

    ckpt_pre, fin_rdy = tmp_path / "ckpt_pre.sqlite", tmp_path / "fin_rdy.sqlite"
    _write_leaf(
        ckpt_pre,
        "L0_DGX_H100",
        {"t.py::t1": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:k1")}},
        uid="h100/r",
        diagnostics={
            "h100/r": {
                "cbts_cuda_probe": "1",
                "cbts_cuda_dlsym": "1",
                "cbts_torch_imported": "0",
                "cbts_torch_probe": "0",
            }
        },
    )
    _write_leaf(
        fin_rdy,
        "L0_DGX_H100",
        {"t.py::t1": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:k1")}},
        uid="h100/r",
        diagnostics={
            "h100/r": {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_cuda_dlsym": "1",
                "cbts_torch_imported": "1",
                "cbts_torch_probe": "1",
            }
        },
    )
    for idx_r, pair_r in enumerate(([ckpt_pre, fin_rdy], [fin_rdy, ckpt_pre])):
        m2_db = tmp_path / f"m2_{idx_r}.sqlite"
        con_m2 = merge_databases(pair_r, m2_db)
        flatten_native_portals_into_sqlite(con_m2, gx, expected_roster={"stages": ["L0_DGX_H100"]})
        con_m2.close()
        with TouchDB.open(m2_db) as t_m2:
            assert t_m2.native_covered_stages() == frozenset({"L0_DGX_H100"})

    att_root = tmp_path / "att_reconcile"
    (att_root / "att1").mkdir(parents=True)
    (att_root / "att2").mkdir(parents=True)
    _write_leaf(
        att_root / "att1" / ".cbtscov.s.sqlite",
        "DGX_H100-PyTorch-1",
        {"t.py::t1": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:k1")}},
        uid="h100/a1",
        diagnostics={
            "h100/a1": {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_torch_probe": "1",
                "cbts_cuda_dlsym": "1",
                "cbts_expected_children": "1",
            }
        },
    )
    _write_leaf(
        att_root / "att2" / ".cbtscov.s.sqlite",
        "DGX_H100-PyTorch-1",
        {"t.py::t2": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:k1")}},
        uid="h100/a2",
    )
    (att_root / "att2" / ".cbtsnative.DGX_H100-PyTorch-1.2.abcd.spool").write_text(
        "STAGE\tDGX_H100-PyTorch-1\nTEST\t\nCAPS\tdlsym=1\n__CBTS_FINAL__\n", "utf-8"
    )
    _run_report(att_root / "**" / ".cbtscov.*.sqlite", tmp_path / "att_out.sqlite", graphs=(gx,))
    with TouchDB.open(tmp_path / "att_out.sqlite") as db_att:
        assert db_att.native_covered_stages() == frozenset()

    # Compaction provenance blocks cross-commit certification; graphless partial re-merge
    # preserves H100 & recorded GH200 x86 arch
    monkeypatch.setenv("GIT_COMMIT", _SHA_A)
    h100_d, gb10_d, mix_d = tmp_path / "ph_h100", tmp_path / "ph_gb10", tmp_path / "ph_mix"
    h100_d.mkdir()
    gb10_d.mkdir()
    mix_d.mkdir()
    groovy_sim = tmp_path / "repo_sim"
    (groovy_sim / "jenkins").mkdir(parents=True)
    (groovy_sim / "jenkins" / "L0_Test.groovy").write_text(
        (
            'x86TestConfigs = [\n    "DGX_H100-PyTorch-1": ["h100", "l0_h100", '
            '1, 1],\n    "GH200-SimOnX86-1": ["x86", "l0_sim", 1, 1],\n]\n'
        ),
        "utf-8",
    )
    _write_leaf(
        h100_d / ".cbtscov.h.sqlite",
        "DGX_H100-PyTorch-1",
        {"t.py::th": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:k1")}},
        uid="h/1",
    )
    _write_leaf(
        h100_d / ".cbtscov.s.sqlite",
        "GH200-SimOnX86-1",
        {"t.py::ts": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:k1")}},
        uid="s/1",
    )
    _write_leaf(
        gb10_d / ".cbtscov.g.sqlite",
        "GB10-PyTorch-1",
        {"t.py::tg": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:k1"), ("tensorrt_llm/g.py", "fg")}},
        uid="g/1",
    )
    _run_report(
        h100_d / ".cbtscov.*.sqlite",
        mix_d / "agg_h100.sqlite",
        graphs=(gx,),
        source_root=groovy_sim,
    )
    _run_report(gb10_d / ".cbtscov.*.sqlite", mix_d / "agg_gb10_unver.sqlite")
    partial_fused = tmp_path / "partial_fused.sqlite"
    _run_report(mix_d / "agg_*.sqlite", partial_fused)
    with TouchDB.open(partial_fused) as db_pf:
        assert db_pf.has_native_file_v1()
        partial_groovy = {"DGX_H100-PyTorch-1": Stage("DGX_H100-PyTorch-1", "l0_h100", "x86", 1, 1)}
        assert db_pf.native_covered_stages(groovy_stages=partial_groovy) == frozenset(
            {"DGX_H100-PyTorch-1", "GH200-SimOnX86-1"}
        )
        assert db_pf.native_covered_stage_families(groovy_stages=partial_groovy) == frozenset(
            {"DGX_H100-PyTorch"}
        )

    compacted_a = tmp_path / "compacted_a.sqlite"
    merge_databases([mix_d / "agg_h100.sqlite"], compacted_a).close()
    monkeypatch.setenv("GIT_COMMIT", _SHA_B)
    cross_b = tmp_path / "cross_b.sqlite"
    _run_report(compacted_a, cross_b, graphs=(gx,))
    with TouchDB.open(cross_b) as db_cb:
        assert not db_cb.has_native_file_v1()
        assert db_cb.collection_commit() is None
        assert db_cb.meta("diagnostic_only") == "1"


def test_meta_ops_loose_leaf_guard_mpi_unknown_and_stage_alias_veto(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify meta-tensor touch separation, loose-leaf & conflict selector rejection, and alias taints."""
    from cbts.command.coverage.collection.pystart_report import (
        _compute_single_graph_digest,
        _extract_host_subgraph,
        _iter_host_subgraphs,
        merge_to_sqlite,
    )
    from cbts.coverage.selection.native_file_selector import select_native_files
    from cbts.coverage.selection.selector import CoverageSelector
    from cbts.coverage.selection.touch_db import stage_family

    assert stage_family("L0_Single-PyTorch-cbts") == "L0_Single-PyTorch"
    assert not _is_potentially_in_repo_portal("cuda_kernel:_Z22ncclDevKernel_SendRecv4nccl")
    assert not _is_potentially_in_repo_portal("cuda_kernel:_Z19ncclKernel_AllReducev")

    # Meta-only op triggers zero-recorded-tests; real + meta op retains both real and meta tests
    meta_dir = tmp_path / "meta_cov"
    meta_dir.mkdir()
    _write_leaf(
        meta_dir / ".cbtscov.h100.sqlite",
        "DGX_H100-PyTorch-1",
        {
            "t.py::t_helix_meta_shape": {
                (NATIVE_PORTAL_SENTINEL, "torch_op_meta:trtllm::alltoall"),
                *_py_filler(35),
            },
            "t.py::t_h100_peer": _py_filler(35),
            "t.py::t_dit_gpu": {
                (NATIVE_PORTAL_SENTINEL, "torch_op:trtllm::dit_rope"),
                *_py_filler(35),
            },
            "t.py::t_dit_meta": {
                (NATIVE_PORTAL_SENTINEL, "torch_op_meta:trtllm::dit_rope"),
                *_py_filler(35),
            },
        },
        uid="h100/m1",
    )
    g_meta = _save_graph(
        tmp_path / "g_meta.json.gz",
        "x86_64",
        {"cpp/alltoallOp.cpp", "cpp/fusedDiTQKNormRopeOp.cpp"},
        {"a2a.o": {"cpp/alltoallOp.cpp"}, "dit.o": {"cpp/fusedDiTQKNormRopeOp.cpp"}},
        {"op_name:trtllm::alltoall": {"a2a.o"}, "op_name:trtllm::dit_rope": {"dit.o"}},
    )
    monkeypatch.setenv("GIT_COMMIT", _SHA_A)
    meta_db = tmp_path / "meta_out.sqlite"
    _run_report(meta_dir / ".cbtscov.*.sqlite", meta_db, graphs=(g_meta,))
    cpp_src = "int f(int x) {\n    return x + 2;\n}\n"
    cpp_diff = "@@ -1,3 +1,3 @@\n int f(int x) {\n-    return x + 1;\n+    return x + 2;\n }\n"
    with TouchDB.open(meta_db) as tdb:
        assert tdb.tests_touching_file("cpp/alltoallOp.cpp") == set()
        assert tdb.tests_touching_file_for_retention("cpp/alltoallOp.cpp") == {
            "DGX_H100-PyTorch-1/t.py::t_helix_meta_shape"
        }
        imp_a2a, dec_a2a = select_native_files(
            ["cpp/alltoallOp.cpp"],
            {"cpp/alltoallOp.cpp": cpp_diff},
            db=tdb,
            read_source=lambda _p: cpp_src,
            drift_files=set(),
        )
        assert not imp_a2a and dec_a2a == "native_zero_recorded_tests: cpp/alltoallOp.cpp"
        imp_dit, dec_dit = select_native_files(
            ["cpp/fusedDiTQKNormRopeOp.cpp"],
            {"cpp/fusedDiTQKNormRopeOp.cpp": cpp_diff},
            db=tdb,
            read_source=lambda _p: cpp_src,
            drift_files=set(),
        )
        assert dec_dit is None and imp_dit == {
            "DGX_H100-PyTorch-1/t.py::t_dit_gpu",
            "DGX_H100-PyTorch-1/t.py::t_dit_meta",
        }

    # Copied loose leaf wildcard `leaf_*.sqlite` is diagnostic_only and cannot overwrite usable DB or prune Python
    copied = tmp_path / "copied"
    copied.mkdir()
    _write_leaf(
        copied / "leaf_0.sqlite",
        "DGX_H100-PyTorch-1",
        {"t.py::ta": {("tensorrt_llm/a.py", "fa"), *_py_filler(35)}},
    )
    with pytest.raises(ValueError, match="refusing to overwrite"):
        merge_to_sqlite(copied / "leaf_*.sqlite", meta_db)
    keep_json = tmp_path / "keep.json"
    keep_json.write_text('{"sentinel":true}', "utf-8")
    _run_report(copied / "leaf_*.sqlite", meta_db, out_json=keep_json, expect_ok=False)
    assert keep_json.read_text("utf-8") == '{"sentinel":true}'

    loose_w = tmp_path / "loose_wild.sqlite"
    _run_report(copied / "leaf_*.sqlite", loose_w, graphs=(g_meta,))
    repo_py = tmp_path / "repo_py"
    (repo_py / "tensorrt_llm").mkdir(parents=True)
    (repo_py / "tensorrt_llm/a.py").write_text("def fa(x):\n    return x + 2\n", "utf-8")
    py_diff = "@@ -1,2 +1,2 @@\n def fa(x):\n-    return x + 1\n+    return x + 2\n"
    with TouchDB.open(loose_w) as ldb:
        assert not ldb.has_native_file_v1() and ldb.collection_commit() is None
        assert (
            not CoverageSelector(ldb, repo_py, native_mode="off")
            .decide(["tensorrt_llm/a.py"], {"tensorrt_llm/a.py": py_diff})
            .ok
        )

    # Subgraph incomplete_host_reason preservation across shards and digest empty-value invariance
    g_inc = NativeBuildGraph(
        host_archs={"aarch64"},
        dlopen_initializer_files={"cpp/dl.cpp"},
        incomplete_host_reason="missing_makefile_deps",
    )
    g_ok_arm = NativeBuildGraph(
        host_archs={"aarch64"},
        known_files={"cpp/arm.cpp"},
        object_files={"a.o": {"cpp/arm.cpp"}},
        portal_to_objects={"sym:fa": {"a.o"}},
    )
    subs = dict((a, sg) for a, sg, _ in _iter_host_subgraphs([g_inc, g_ok_arm]))
    assert subs["aarch64"].incomplete_host_reason == "missing_makefile_deps"
    g_d1 = NativeBuildGraph(
        host_archs={"x86_64"},
        object_files={"x.o": {"cpp/x.cpp"}, "empty.o": set()},
        mv2_family_files={"f": set()},
    )
    g_d2 = NativeBuildGraph(host_archs={"x86_64"}, object_files={"x.o": {"cpp/x.cpp"}})
    assert _compute_single_graph_digest(g_d1) == _compute_single_graph_digest(g_d2)
    assert "f" not in _extract_host_subgraph(g_d1, "x86_64").mv2_family_files


def test_torch_probe_taint_isolation_c_subproc_tag_provenance_and_dlsym_stage_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Python taint isolation, tagged C-subproc spools, provenance guards, and stage gates."""
    from cbts.command.coverage.collection.pystart_report import (
        _compute_native_stage_readiness,
        merge_to_sqlite,
    )
    from cbts.coverage.selection.native_file_selector import select_native_files

    # `native_torch_probe_unready` taints native readiness but not Python `incomplete_capture_tests`
    py_leaf = tmp_path / ".cbtscov.py_taint.sqlite"
    write_leaf_database(
        str(py_leaf),
        stage="DGX_H100-PyTorch-1",
        process_uid="h100/p1",
        touches={"t.py::t_py": _py_filler(35)},
        outcomes={"t.py::t_py": "passed"},
        taints=[("h100/p1", "t.py::t_py", "incomplete", "native_torch_probe_unready")],
    )
    py_db_p = tmp_path / "py_merged.sqlite"
    with merge_databases([py_leaf], py_db_p) as c_py:
        assert TouchDB(c_py).incomplete_capture_tests() == set()
        assert TouchDB(c_py).native_covered_stages() == frozenset()

    # Unrelated untokenized spool cannot mask SIGKILLed C subprocess; `__cbts_c_subproc__` satisfies it
    gx = _save_graph(
        tmp_path / "gx_r3.json.gz",
        "x86_64",
        {"cpp/stale.cu", "cpp/active.cu"},
        {"s.o": {"cpp/stale.cu"}, "a.o": {"cpp/active.cu"}},
        {"cuda_kernel:stale_k": {"s.o"}, "cuda_kernel:active_k": {"a.o"}},
    )
    c_dir = tmp_path / "c_sub_dir"
    c_dir.mkdir()
    _write_leaf(
        c_dir / ".cbtscov.p.sqlite",
        "DGX_H100-PyTorch-1",
        {"t.py::t1": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:active_k"), *_py_filler(35)}},
        uid="h100/p",
        diagnostics={
            "h100/p": {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_torch_probe": "1",
                "cbts_cuda_dlsym": "1",
                "cbts_expected_children": "2",
                "cbts_expected_spawns_json": json.dumps(["tok_1"]),
            }
        },
    )
    (c_dir / ".cbtsnative.1.aaaa.spool").write_text(
        "STAGE\tDGX_H100-PyTorch-1\nTEST\t\nCAPS\tdlsym=1\nSPAWN\ttok_1\n__CBTS_FINAL__\n", "utf-8"
    )
    (c_dir / ".cbtsnative.2.bbbb.spool").write_text(
        "STAGE\tDGX_H100-PyTorch-1\nTEST\t\nCAPS\tdlsym=1\n__CBTS_FINAL__\n", "utf-8"
    )
    monkeypatch.setenv("GIT_COMMIT", _SHA_A)
    c_bad_db = tmp_path / "c_bad.sqlite"
    _run_report(c_dir / ".cbtscov.*.sqlite", c_bad_db, graphs=(gx,))
    with TouchDB.open(c_bad_db) as t_cb:
        assert t_cb.native_covered_stages() == frozenset()
    (c_dir / ".cbtsnative.2.bbbb.spool").unlink()
    (c_dir / ".cbtsnative.3.cccc.spool").write_text(
        "STAGE\tDGX_H100-PyTorch-1\nTEST\t\nCAPS\tdlsym=1\nSPAWN\t__cbts_c_subproc__\n__CBTS_FINAL__\n",
        "utf-8",
    )
    c_ok_db = tmp_path / "c_ok.sqlite"
    _run_report(c_dir / ".cbtscov.*.sqlite", c_ok_db, graphs=(gx,))
    with TouchDB.open(c_ok_db) as t_co:
        assert t_co.native_covered_stages() == frozenset({"DGX_H100-PyTorch-1"})

    # Mixing committed aggregate + uncommitted leaf produces provenance conflict & `merge_to_sqlite` preserves usable DB
    mix_conf = tmp_path / "mix_conf.sqlite"
    merge_databases([c_ok_db, py_leaf], mix_conf).close()
    with TouchDB.open(mix_conf) as t_mc:
        assert t_mc.meta("cbts_provenance_conflict") == "1" and t_mc.meta("diagnostic_only") == "1"
        assert t_mc.collection_commit() is None
    usable_copy = tmp_path / "usable_keep.sqlite"
    usable_copy.write_bytes(c_ok_db.read_bytes())
    saved_bytes = usable_copy.read_bytes()
    conf_in_d = tmp_path / "conf_inputs"
    conf_in_d.mkdir()
    (conf_in_d / ".cbtscov.agg.sqlite").write_bytes(c_ok_db.read_bytes())
    (conf_in_d / ".cbtscov.leaf.sqlite").write_bytes(py_leaf.read_bytes())
    with pytest.raises(ValueError, match="refusing to overwrite"):
        merge_to_sqlite(conf_in_d / ".cbtscov.*.sqlite", usable_copy)
    assert usable_copy.read_bytes() == saved_bytes

    # Conflicting or overlapping build graphs fail closed; unidentified host misses count 0
    from cbts.coverage.collection.compact_db import _create_schema

    with sqlite3.connect(":memory:") as m_g:
        _create_schema(m_g)
        assert (
            flatten_native_portals_into_sqlite(
                m_g,
                [
                    NativeBuildGraph(
                        host_archs={"x86_64"}, known_files={"cpp/a.cu"}, commit=_SHA_A
                    ),
                    NativeBuildGraph(
                        host_archs={"x86_64"}, known_files={"cpp/b.cu"}, commit=_SHA_B
                    ),
                ],
            )
            == 0
        )
        assert (
            dict(m_g.execute("SELECT key, value FROM meta").fetchall()).get("native_schema") is None
        )
    unk_d = tmp_path / "unk_host"
    unk_d.mkdir()
    _write_leaf(
        unk_d / ".cbtscov.m.sqlite",
        "Mystery-Custom-1",
        {"t.py::tm": {(NATIVE_PORTAL_SENTINEL, "torch_op:trtllm::miss_op"), *_py_filler(35)}},
        uid="m/1",
    )
    unk_db = tmp_path / "unk_out.sqlite"
    _run_report(unk_d / ".cbtscov.*.sqlite", unk_db, graphs=(gx,))
    with TouchDB.open(unk_db) as t_uk:
        assert t_uk.meta("unresolved_portals") == "0"

    # `cuda_kernel_meta:` preserves retention without false positive hits
    # (`native_zero_recorded_tests` on never-executed kernel)
    km_dir = tmp_path / "km_dir"
    km_dir.mkdir()
    _write_leaf(
        km_dir / ".cbtscov.h.sqlite",
        "DGX_H100-PyTorch-1",
        {
            "t.py::t_replace": {
                (NATIVE_PORTAL_SENTINEL, "cuda_kernel_meta:stale_k"),
                (NATIVE_PORTAL_SENTINEL, "cuda_kernel:active_k"),
                *_py_filler(35),
            },
            "t.py::t_other": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:active_k"), *_py_filler(35)},
        },
        uid="h/km",
    )
    km_db = tmp_path / "km_out.sqlite"
    _run_report(km_dir / ".cbtscov.*.sqlite", km_db, graphs=(gx,))
    cu_s, cu_d = (
        "void k() {\n    int x = 2;\n}\n",
        "@@ -1,3 +1,3 @@\n void k() {\n-    int x = 1;\n+    int x = 2;\n }\n",
    )
    with TouchDB.open(km_db) as t_km:
        assert select_native_files(
            ["cpp/stale.cu"],
            {"cpp/stale.cu": cu_d},
            db=t_km,
            read_source=lambda _: cu_s,
            drift_files=set(),
        ) == (
            set(),
            "native_zero_recorded_tests: cpp/stale.cu",
        )
        assert select_native_files(
            ["cpp/active.cu"],
            {"cpp/active.cu": cu_d},
            db=t_km,
            read_source=lambda _: cu_s,
            drift_files=set(),
        ) == (
            {"DGX_H100-PyTorch-1/t.py::t_replace", "DGX_H100-PyTorch-1/t.py::t_other"},
            None,
        )
        assert "DGX_H100-PyTorch-1/t.py::t_replace" in t_km.tests_touching_file_for_retention(
            "cpp/stale.cu"
        )
    comp_km = tmp_path / "comp_km.sqlite"
    merge_databases([tmp_path / "km_out.sqlite"], comp_km).close()
    with sqlite3.connect(comp_km) as c_ckm:
        c_ckm.execute(
            "DELETE FROM touch WHERE symbol_id IN (SELECT id FROM symbol WHERE qualname = '<native>')"
        )
        c_ckm.commit()
    re_km = tmp_path / "re_km.sqlite"
    _run_report(
        comp_km,
        re_km,
        graphs=(
            _save_graph(
                tmp_path / "gx2.json.gz",
                "x86_64",
                {"cpp/other.cu"},
                {"o.o": {"cpp/other.cu"}},
                {"cuda_kernel:other_k": {"o.o"}},
            ),
        ),
    )
    with TouchDB.open(re_km) as t_rkm:
        assert not t_rkm.has_native_file_v1()

    # Per-stage dlsym gate (`H100(dlsym=1)` + `B200(dlsym=0)`) and unverified `-cbts` process alias veto
    dl_l1, dl_l2, dl_cbts = (
        tmp_path / "dl1.sqlite",
        tmp_path / "dl2.sqlite",
        tmp_path / "dl_cbts.sqlite",
    )
    _write_leaf(
        dl_l1,
        "DGX_H100-PyTorch-1",
        {"t.py::t1": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:active_k"), *_py_filler(35)}},
        uid="h/1",
        diagnostics={
            "h/1": {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_torch_probe": "1",
                "cbts_cuda_dlsym": "1",
            }
        },
    )
    _write_leaf(
        dl_l2,
        "DGX_B200-PyTorch-1",
        {"t.py::t1": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:active_k"), *_py_filler(35)}},
        uid="b/1",
        diagnostics={
            "b/1": {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_torch_probe": "1",
                "cbts_cuda_dlsym": "0",
            }
        },
    )
    dl_m = tmp_path / "dl_m.sqlite"
    with merge_databases([dl_l1, dl_l2], dl_m) as c_dl:
        flatten_native_portals_into_sqlite(
            c_dl,
            NativeBuildGraph.load_json_gz(gx),
            expected_roster={"stages": ["DGX_H100-PyTorch-1", "DGX_B200-PyTorch-1"]},
        )
        assert _compute_native_stage_readiness(
            c_dl,
            allowed_host_archs={"x86_64"},
            require_host_arch_match=True,
            expected_roster={"stages": ["DGX_H100-PyTorch-1", "DGX_B200-PyTorch-1"]},
        ) == ({"DGX_H100-PyTorch-1"}, "1")
    write_leaf_database(
        str(dl_cbts),
        stage="DGX_H100-PyTorch-1-cbts",
        process_uid="hc/1",
        touches={},
        outcomes={},
        diagnostics={
            "hc/1": {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_torch_probe": "1",
                "cbts_cuda_dlsym": "1",
                "cbts_expected_children": "1",
            }
        },
    )
    alias_m = tmp_path / "alias_m.sqlite"
    with merge_databases([dl_l1, dl_cbts], alias_m) as c_al:
        flatten_native_portals_into_sqlite(
            c_al,
            NativeBuildGraph.load_json_gz(gx),
            expected_roster={"stages": ["DGX_H100-PyTorch-1"]},
        )
        assert TouchDB(c_al).native_covered_stage_families() == frozenset()

    # Stage readiness invariants: (a) by default without roster (`expected_roster=None`), reports native hits only;
    # (b) --expected-roster missing worker / test vetoes stage; (c) SPMD world_size missing rank vetoes stage;
    # (d) extra orphan zero-hit spool (> root_py_leaves) vetoes stage; (e) build_commit mismatch vetoes stage
    from cbts.command.coverage.collection import pystart_report as pr_cli_mod
    from click.testing import CliRunner

    r27_dir = tmp_path / "r27_dir"
    r27_dir.mkdir()
    _write_leaf(
        r27_dir / ".cbtscov.h100.sqlite",
        "DGX_H100-PyTorch-1",
        {"t.py::t_ok": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:active_k"), *_py_filler(35)}},
        uid="h100/r1",
    )
    no_ros_db = tmp_path / "r27_no_ros.sqlite"
    res_nr = CliRunner().invoke(
        pr_cli_mod.main,
        [
            "--glob",
            str(r27_dir / ".cbtscov.*.sqlite"),
            "--out-sqlite",
            str(no_ros_db),
            "--native-build-graph",
            str(gx),
        ],
    )
    assert res_nr.exit_code == 0
    with TouchDB.open(no_ros_db) as t_nr:
        assert t_nr.has_native_file_v1()
        assert t_nr.native_covered_stages() == frozenset()

    short_ros_db = tmp_path / "r27_short_ros.sqlite"
    res_sr = CliRunner().invoke(
        pr_cli_mod.main,
        [
            "--glob",
            str(r27_dir / ".cbtscov.*.sqlite"),
            "--out-sqlite",
            str(short_ros_db),
            "--native-build-graph",
            str(gx),
            "--expected-roster",
            '{"stages": {"DGX_H100-PyTorch-1": {"workers": 2, "tests": ["t.py::t_ok"]}}}',
        ],
    )
    assert res_sr.exit_code == 0
    with TouchDB.open(short_ros_db) as t_sr:
        assert t_sr.native_covered_stages() == frozenset()

    # Under `--require-roster` with `GIT_COMMIT` set, missing `cbts_build_commit` on leaf is
    # rejected, while matching `cbts_build_commit` passes
    unstamped_ros_db = tmp_path / "r27_unstamped_ros.sqlite"
    res_ur = CliRunner().invoke(
        pr_cli_mod.main,
        [
            "--glob",
            str(r27_dir / ".cbtscov.*.sqlite"),
            "--out-sqlite",
            str(unstamped_ros_db),
            "--native-build-graph",
            str(gx),
            "--expected-roster",
            '{"stages": {"DGX_H100-PyTorch-1": {"workers": 1, "tests": ["t.py::t_ok"]}}}',
            "--require-roster",
        ],
    )
    assert res_ur.exit_code == 0
    with TouchDB.open(unstamped_ros_db) as t_ur:
        assert t_ur.native_covered_stages() == frozenset()

    r27_st_dir = tmp_path / "r27_st_dir"
    r27_st_dir.mkdir()
    _write_leaf(
        r27_st_dir / ".cbtscov.h100.sqlite",
        "DGX_H100-PyTorch-1",
        {"t.py::t_ok": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:active_k"), *_py_filler(35)}},
        uid="h100/r1",
        diagnostics={
            "h100/r1": {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_torch_probe": "1",
                "cbts_cuda_dlsym": "1",
                "cbts_build_commit": _SHA_A,
            }
        },
    )
    ok_ros_db = tmp_path / "r27_ok_ros.sqlite"
    res_or = CliRunner().invoke(
        pr_cli_mod.main,
        [
            "--glob",
            str(r27_st_dir / ".cbtscov.*.sqlite"),
            "--out-sqlite",
            str(ok_ros_db),
            "--native-build-graph",
            str(gx),
            "--expected-roster",
            '{"stages": {"DGX_H100-PyTorch-1": {"workers": 1, "tests": ["t.py::t_ok"]}}}',
            "--require-roster",
        ],
    )
    assert res_or.exit_code == 0
    with TouchDB.open(ok_ros_db) as t_or:
        assert t_or.native_covered_stages() == frozenset({"DGX_H100-PyTorch-1"})

    # Even a SINGLE orphan 0-hit untokenized spool alongside 1 or 2 root leaves vetoes stage certification
    (r27_dir / ".cbtsnative.1.aaaa.spool").write_text(
        "STAGE\tDGX_H100-PyTorch-1\nTEST\t\nCAPS\tdlsym=1\n__CBTS_FINAL__\n", "utf-8"
    )
    orph_db = tmp_path / "r27_orph.sqlite"
    _run_report(r27_dir / ".cbtscov.*.sqlite", orph_db, graphs=(gx,))
    with TouchDB.open(orph_db) as t_op:
        assert t_op.native_covered_stages() == frozenset()

    # SPMD missing rank (`outer_pytest` without `WORLD_SIZE` + `rank0` with
    # `cbts_spmd_world_size = 2`) & `cbts_build_commit` mismatch both veto
    outer_l = tmp_path / "outer_l.sqlite"
    _write_leaf(
        outer_l,
        "DGX_H100-PyTorch-1",
        {"t.py::t1": _py_filler(35)},
        uid="h/outer",
    )
    spmd_l = tmp_path / "spmd_l.sqlite"
    _write_leaf(
        spmd_l,
        "DGX_H100-PyTorch-1",
        {"t.py::t1": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:active_k"), *_py_filler(35)}},
        uid="h/spmd0",
        diagnostics={
            "h/spmd0": {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_torch_probe": "1",
                "cbts_cuda_dlsym": "1",
                "cbts_spmd_world_size": "2",
            }
        },
    )
    with merge_databases([outer_l, spmd_l], tmp_path / "spmd_m.sqlite") as c_spmd:
        assert (
            _compute_native_stage_readiness(
                c_spmd,
                allowed_host_archs={"x86_64"},
                require_host_arch_match=True,
                expected_roster={"stages": ["DGX_H100-PyTorch-1"]},
            )[0]
            == set()
        )
    # Spawned child inheriting `cbts_spmd_world_size` must not satisfy root SPMD worker count or `--expected-roster`
    spmd_ch_l = tmp_path / "spmd_ch_l.sqlite"
    _write_leaf(
        spmd_ch_l,
        "DGX_H100-PyTorch-1",
        {},
        uid="h/spmd_ch",
        diagnostics={
            "h/spmd_ch": {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_torch_probe": "1",
                "cbts_cuda_dlsym": "1",
                "cbts_spawn_token": "tok_spmd",
                "cbts_spmd_world_size": "2",
                "cbts_build_commit": _SHA_A,
            }
        },
    )
    spmd_r0_l = tmp_path / "spmd_r0_l.sqlite"
    _write_leaf(
        spmd_r0_l,
        "DGX_H100-PyTorch-1",
        {"t.py::t1": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:active_k"), *_py_filler(35)}},
        uid="h/spmd_r0",
        diagnostics={
            "h/spmd_r0": {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_torch_probe": "1",
                "cbts_cuda_dlsym": "1",
                "cbts_spmd_world_size": "2",
                "cbts_expected_children": "1",
                "cbts_expected_spawns_json": '["tok_spmd"]',
                "cbts_build_commit": _SHA_A,
            }
        },
    )
    with merge_databases([spmd_r0_l, spmd_ch_l], tmp_path / "spmd_r3_m.sqlite") as c_spmd3:
        assert (
            _compute_native_stage_readiness(
                c_spmd3,
                allowed_host_archs={"x86_64"},
                require_host_arch_match=True,
                expected_commit=_SHA_A,
                expected_roster={
                    "stages": {"DGX_H100-PyTorch-1": {"workers": 2, "tests": ["t.py::t1"]}}
                },
                require_roster=True,
            )[0]
            == set()
        )
    cm_mis_l = tmp_path / "cm_mis_l.sqlite"
    _write_leaf(
        cm_mis_l,
        "DGX_H100-PyTorch-1",
        {"t.py::t1": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:active_k"), *_py_filler(35)}},
        uid="h/cm0",
        diagnostics={
            "h/cm0": {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_torch_probe": "1",
                "cbts_cuda_dlsym": "1",
                "cbts_build_commit": "b" * 40,
            }
        },
    )
    with merge_databases([cm_mis_l], tmp_path / "cm_mis_m.sqlite") as c_cm:
        assert (
            _compute_native_stage_readiness(
                c_cm,
                allowed_host_archs={"x86_64"},
                require_host_arch_match=True,
                expected_commit="a" * 40,
                expected_roster={"stages": ["DGX_H100-PyTorch-1"]},
            )[0]
            == set()
        )
    # Two attempts each missing 1 of 2 root workers must NOT sum across attempts to satisfy `workers: 2`
    att_a1, att_a2 = tmp_path / "att_a1.sqlite", tmp_path / "att_a2.sqlite"
    for ap_f, ap_id in ((att_a1, "att1"), (att_a2, "att2")):
        _write_leaf(
            ap_f,
            "DGX_H100-PyTorch-1",
            {"t.py::t1": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:active_k"), *_py_filler(35)}},
            uid=f"h/{ap_id}_w0",
            diagnostics={
                f"h/{ap_id}_w0": {
                    "cbts_native_final": "1",
                    "cbts_cuda_probe": "1",
                    "cbts_torch_probe": "1",
                    "cbts_cuda_dlsym": "1",
                    "cbts_attempt_id": ap_id,
                    "cbts_build_commit": _SHA_A,
                }
            },
        )
    with merge_databases([att_a1, att_a2], tmp_path / "att_sum_m.sqlite") as c_asum:
        assert (
            _compute_native_stage_readiness(
                c_asum,
                allowed_host_archs={"x86_64"},
                require_host_arch_match=True,
                expected_commit=_SHA_A,
                expected_roster={
                    "stages": {"DGX_H100-PyTorch-1": {"workers": 2, "tests": ["t.py::t1"]}}
                },
                require_roster=True,
            )[0]
            == set()
        )

    # Forked child pre-exec unexeced launch taint (`native_fork_worker_unexeced`) bars entire stage family
    fk_l = tmp_path / "fk_unexec_l.sqlite"
    write_leaf_database(
        str(fk_l),
        stage="DGX_H100-PyTorch-1",
        process_uid="h/fk0",
        touches={"t.py::t1": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:active_k"), *_py_filler(35)}},
        outcomes={"t.py::t1": "passed"},
        taints={("h/fk0", "", "incomplete", "native_fork_worker_unexeced")},
        diagnostics={
            "h/fk0": {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_torch_probe": "1",
                "cbts_cuda_dlsym": "1",
            }
        },
    )
    with merge_databases([fk_l], tmp_path / "fk_unexec_m.sqlite") as c_fk:
        flatten_native_portals_into_sqlite(
            c_fk,
            NativeBuildGraph.load_json_gz(gx),
            expected_roster={"stages": ["DGX_H100-PyTorch-1"]},
        )
        assert TouchDB(c_fk).native_covered_stage_families() == frozenset()
        assert TouchDB(c_fk).incomplete_capture_tests() == set()

    # `corrupt_leaf_sqlite` protects BOTH Python `incomplete_capture_tests()` and native stage readiness
    cor_l = tmp_path / "cor_l.sqlite"
    write_leaf_database(
        str(cor_l),
        stage="DGX_H100-PyTorch-1",
        process_uid="h/cor0",
        touches={"t.py::t1": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:active_k"), *_py_filler(35)}},
        outcomes={"t.py::t1": "passed"},
        taints={("h/cor0", "", "incomplete", "corrupt_leaf_sqlite")},
        diagnostics={
            "h/cor0": {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_torch_probe": "1",
                "cbts_cuda_dlsym": "1",
            }
        },
    )
    with merge_databases([cor_l], tmp_path / "cor_m.sqlite") as c_cor:
        flatten_native_portals_into_sqlite(
            c_cor,
            NativeBuildGraph.load_json_gz(gx),
            expected_roster={"stages": ["DGX_H100-PyTorch-1"]},
        )
        assert TouchDB(c_cor).native_covered_stage_families() == frozenset()
        assert TouchDB(c_cor).incomplete_capture_tests() == {"DGX_H100-PyTorch-1/t.py::t1"}

    # Checkpoint `cbts_torch_imported=1, cbts_torch_probe=0` + final `cbts_torch_imported=0, cbts_torch_probe=0` (4i)
    # and two partial compact finals (4e) and `graph.commit` vs `cbts_build_commit` mismatch all
    # reject stage certification
    c4i_ck, c4i_fn = tmp_path / "c4i_ck.sqlite", tmp_path / "c4i_fn.sqlite"
    _write_leaf(
        c4i_ck,
        "DGX_H100-PyTorch-1",
        {"t.py::t1": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:active_k")}},
        uid="h/4i",
        diagnostics={
            "h/4i": {
                "cbts_cuda_probe": "1",
                "cbts_cuda_dlsym": "1",
                "cbts_torch_imported": "1",
                "cbts_torch_probe": "0",
            }
        },
    )
    _write_leaf(
        c4i_fn,
        "DGX_H100-PyTorch-1",
        {"t.py::t1": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:active_k")}},
        uid="h/4i",
        diagnostics={
            "h/4i": {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_cuda_dlsym": "1",
                "cbts_torch_imported": "0",
                "cbts_torch_probe": "0",
            }
        },
    )
    for idx_4i, pr_4i in enumerate(([c4i_ck, c4i_fn], [c4i_fn, c4i_ck])):
        with merge_databases(pr_4i, tmp_path / f"m4i_{idx_4i}.sqlite") as con_4i:
            flatten_native_portals_into_sqlite(
                con_4i,
                NativeBuildGraph.load_json_gz(gx),
                expected_roster={"stages": ["DGX_H100-PyTorch-1"]},
            )
            assert TouchDB(con_4i).native_covered_stages() == frozenset()
    c4e_a, c4e_b = tmp_path / "c4e_a.sqlite", tmp_path / "c4e_b.sqlite"
    _write_leaf(
        c4e_a,
        "DGX_H100-PyTorch-1",
        {"t.py::t1": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:active_k")}},
        uid="h/4e",
        diagnostics={
            "h/4e": {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_cuda_dlsym": "1",
                "cbts_torch_probe": "1",
            }
        },
    )
    _write_leaf(
        c4e_b,
        "DGX_H100-PyTorch-1",
        {"t.py::t1": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:active_k")}},
        uid="h/4e",
        diagnostics={
            "h/4e": {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_cuda_dlsym": "1",
                "cbts_torch_imported": "1",
            }
        },
    )
    with merge_databases([c4e_a, c4e_b], tmp_path / "m4e.sqlite") as con_4e:
        flatten_native_portals_into_sqlite(
            con_4e,
            NativeBuildGraph.load_json_gz(gx),
            expected_roster={"stages": ["DGX_H100-PyTorch-1"]},
        )
        assert TouchDB(con_4e).native_covered_stages() == frozenset()
    gx_stamped = NativeBuildGraph.load_json_gz(gx)
    gx_stamped.commit = "a" * 40
    with merge_databases([cm_mis_l], tmp_path / "m_gc_mis.sqlite") as con_gcm:
        flatten_native_portals_into_sqlite(
            con_gcm, gx_stamped, expected_roster={"stages": ["DGX_H100-PyTorch-1"]}
        )
        assert TouchDB(con_gcm).native_covered_stages() == frozenset()
    c_cp_a, c_cp_b = tmp_path / "c_cp_a.sqlite", tmp_path / "c_cp_b.sqlite"
    _write_leaf(
        c_cp_a,
        "DGX_H100-PyTorch-1",
        {"t.py::t1": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:active_k")}},
        uid="h/cp2",
        diagnostics={
            "h/cp2": {"cbts_native_final": "1", "cbts_cuda_dlsym": "1", "cbts_torch_imported": "0"}
        },
    )
    _write_leaf(
        c_cp_b,
        "DGX_H100-PyTorch-1",
        {"t.py::t1": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:active_k")}},
        uid="h/cp2",
        diagnostics={
            "h/cp2": {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_cuda_dlsym": "1",
                "cbts_torch_imported": "0",
            }
        },
    )
    for idx_cp, pr_cp in enumerate(([c_cp_a, c_cp_b], [c_cp_b, c_cp_a])):
        with merge_databases(pr_cp, tmp_path / f"m_cp_{idx_cp}.sqlite") as con_cp:
            flatten_native_portals_into_sqlite(
                con_cp,
                NativeBuildGraph.load_json_gz(gx),
                expected_roster={"stages": ["DGX_H100-PyTorch-1"]},
            )
            assert TouchDB(con_cp).native_covered_stages() == frozenset()
