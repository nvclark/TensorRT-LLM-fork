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
"""Targeted regression tests for pystart-report, TouchDB caching/readiness, audit, and blocks."""

from __future__ import annotations

import gzip
import json
import sqlite3
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner, Result

__extra_import_path__ = ["~/jenkins/scripts/cbts"]

import cbts.coverage.collection.compact_db as compact_db_mod  # noqa: E402
from cbts.blocks import Stage, infer_stage_host_arch, parse_stages_from_groovy  # noqa: E402
from cbts.command.coverage.collection.pystart_report import (  # noqa: E402
    flatten_native_portals_into_sqlite,
)
from cbts.command.coverage.collection.pystart_report import (  # noqa: E402
    main as pystart_report_main,
)
from cbts.command.coverage.selection.audit import main as audit_main  # noqa: E402
from cbts.coverage.collection.compact_db import merge_databases, write_leaf_database  # noqa: E402
from cbts.coverage.collection.native_build_graph import NativeBuildGraph  # noqa: E402
from cbts.coverage.collection.native_runtime import NATIVE_PORTAL_SENTINEL  # noqa: E402
from cbts.coverage.collection.toolchain_probe import ToolchainFacts  # noqa: E402
from cbts.coverage.selection.touch_db import (  # noqa: E402
    TouchDB,
    _is_potentially_in_repo_portal,
    is_harmless_native_drift_path,
)

pytestmark = pytest.mark.cpu_only

_SHA_A, _SHA_B = "a" * 40, "b" * 40


def _sqlite_supports_attach_uri_by_default() -> bool:
    with tempfile.TemporaryDirectory() as td:
        src, dst = Path(td) / "s.sqlite", Path(td) / "d.sqlite"
        cs = sqlite3.connect(src)
        cs.execute("CREATE TABLE t(x INT)")
        cs.commit()
        cs.close()
        cd = sqlite3.connect(dst)
        try:
            cd.execute("ATTACH DATABASE ? AS s", (compact_db_mod.read_only_uri(src),))
            cd.execute("DETACH DATABASE s")
            return True
        except sqlite3.OperationalError:
            return False
        finally:
            cd.close()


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
    write_leaf_database(
        path,
        stage=stage,
        process_uid=uid or f"{stage}/p1",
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
    for g in graphs:
        args += ["--native-build-graph", str(g)]
    res = CliRunner().invoke(pystart_report_main, args)
    assert (res.exit_code == 0) == expect_ok, res.output
    return res


def test_unreadable_or_unsupported_native_graph_preserves_python_and_healthy_host(
    tmp_path: Path,
) -> None:
    """Verify r4928096401: unreadable/unsupported graph never aborts Python report or healthy host."""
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
        diagnostics={
            "h100/p1": {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_torch_imported": "0",
                "cbts_cuda_dlsym": "1",
            }
        },
        repository_root=repo,
    )
    _write_leaf(
        cov_dir / ".cbtscov.gb10.sqlite",
        "GB10-PyTorch-1",
        {"t.py::test_arm": hit},
        uid="gb10/p1",
        diagnostics={
            "gb10/p1": {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_torch_imported": "0",
                "cbts_cuda_dlsym": "1",
            }
        },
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


def test_touchdb_roundtrip_strict_drift_guard_and_cache_mutation_safety(tmp_path: Path) -> None:
    """Verify #05, #66, r4928096163 drift round-trip, dynamic external discovery, and cache safety."""
    for ok_path in (
        "docs/architecture.md",
        "docs/sub/guide.rst",
        "./docs/faq.txt",
        "README.md",
        "LICENSE",
        "LICENSE-2.0.txt",
    ):
        assert is_harmless_native_drift_path(ok_path), ok_path

    for conflict_path in (
        "",
        "/abs/docs/a.md",
        "../docs/a.md",
        "docs/../cpp/a.cu",
        "docs/CMakeLists.txt",
        "docs/requirements.txt",
        "LICENSE.py",
        "scripts/build_wheel.py",
        "jenkins/Build.groovy",
        "tensorrt_llm/_torch/modules/mlp.py",
        "examples/visual_gen/configs/flux3-fp4-1gpu.yaml",
        "cpp/tensorrt_llm/flash_mla/CMakeLists.txt",
        "cpp/tensorrt_llm/kernels/sibling.cu",
        "requirements.txt",
    ):
        assert not is_harmless_native_drift_path(conflict_path), conflict_path

    # Dynamic stdlib, installed site-packages, and ToolchainFacts external namespace/SO checks
    custom_facts = ToolchainFacts()
    object.__setattr__(custom_facts, "external_torch_namespaces", ("custom_ext_ns", "aten"))
    object.__setattr__(custom_facts, "external_so_prefixes", ("libcustom_ext.so", "libc.so"))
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
        file_target_cones={
            "cpp/k1.cu": (("tgt_k1",), ("tgt_k1",)),
            "cpp/disjoint.cu": (("tgt_disjoint",), ("tgt_disjoint",)),
        },
    )
    out_db = tmp_path / "touchmap.sqlite"
    _run_report(cov_dir / ".cbtscov.*.sqlite", out_db, graphs=(g_path,))

    with TouchDB.open(out_db) as db:
        for bad_drift in (
            None,
            "",
            {},
            [None],
            ["scripts/build_wheel.py"],
            ["cpp/tensorrt_llm/flash_mla/CMakeLists.txt"],
            ["cpp/disjoint.cu"],
            ["examples/visual_gen/configs/flux3-fp4-1gpu.yaml"],
        ):
            assert db.has_target_cone_drift_conflict("cpp/k1.cu", bad_drift)  # type: ignore[arg-type]
        assert not db.has_target_cone_drift_conflict("cpp/k1.cu", [])
        assert not db.has_target_cone_drift_conflict("cpp/k1.cu", ["docs/guide.md", "README.md"])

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
    """Verify #09 & #44: sibling run isolation, mixed/empty glob guards, and spool-only reducer."""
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

    out_a = tmp_path / "out_a.sqlite"
    _run_report("run-A/**/.cbtscov.*.sqlite", out_a, graphs=(g_path,))
    with TouchDB.open(out_a) as db:
        assert db.known_tests() == {"DGX_H100-PyTorch-1/t_a.py::test_a"}
        assert db.tests_touching_file("cpp/kb.cu") == set()

    coloc = tmp_path / "coloc"
    coloc.mkdir()
    exact_db = coloc / "agg_existing.sqlite"
    exact_db.write_bytes(out_a.read_bytes())
    (coloc / ".cbtsnative.s.1.1234.spool").write_text(
        "STAGE\tDGX_H100-PyTorch-1\nTEST\tt_sp.py::test_sp\ncuda_kernel:k_b\n",
        encoding="utf-8",
    )
    out_exact = tmp_path / "out_exact.sqlite"
    _run_report(exact_db, out_exact)
    with TouchDB.open(out_exact) as db:
        assert db.known_tests() == {"DGX_H100-PyTorch-1/t_a.py::test_a"}

    sentinel = out_exact.read_bytes()
    empty_leaf_dir = tmp_path / "only_aggregate"
    empty_leaf_dir.mkdir()
    (empty_leaf_dir / "agg.sqlite").write_bytes(sentinel)
    for bad_glob in (
        "coloc/.cbts*",
        "coloc/agg_*.sqlite",
        "run-A/partial.tmp.1.sqlite",
        "only_aggregate/**",
    ):
        _run_report(bad_glob, out_exact, expect_ok=False)
        assert out_exact.read_bytes() == sentinel

    spool_dir = tmp_path / "spool_only_run"
    spool_dir.mkdir()
    (spool_dir / ".cbtsnative.h100.10.aaaa.spool").write_text(
        "STAGE\tDGX_H100-PyTorch-1\nTEST\tt_s.py::test_s1\ncuda_kernel:k_b\n", encoding="utf-8"
    )
    (spool_dir / ".cbtsnative.h100.11.bbbb.spool").write_text(
        "STAGE\tDGX_H100-PyTorch-1\nTEST\tt_s.py::test_s2\n__CBTS_FINAL__\n", encoding="utf-8"
    )
    out_spool, html_spool = tmp_path / "out_spool.sqlite", tmp_path / "html_spool"
    _run_report("spool_only_run/**", out_spool, graphs=(g_path,), out_dir=html_spool)
    assert "2 data files merged" in (html_spool / "index.html").read_text(encoding="utf-8")
    with TouchDB.open(out_spool) as db:
        assert db.tests_touching_file("cpp/kb.cu") == {"DGX_H100-PyTorch-1/t_s.py::test_s1"}
        assert not db.has_native_file_v1()
        assert db.native_covered_stage_families() == frozenset()


def test_gb10_groovy_host_arch_terminal_cbts_lookup_and_per_host_fallback(tmp_path: Path) -> None:
    """Verify #10: GB10 markers, Groovy `+=`, terminal-only `-cbts` strip, and per-host fallback."""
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
        assert db.tests_touching_file("cpp/arm_fallback.cpp") == set()
        unres_gb, _ = db.native_unresolved_portal_cases()
        assert "GB10-PyTorch-1/t.py::test_op" in unres_gb
        assert "GB10-PyTorch-Post-Merge-1/t.py::test_op" in unres_gb
        rep_gb = {
            r[0]
            for r in db._conn.execute(
                "SELECT test FROM touch_rows WHERE file = 'cpp/arm_fallback.cpp' AND qualname = '<native_report_only>'"
            ).fetchall()
        }
        assert rep_gb == {"GB10-PyTorch-1/t.py::test_op", "GB10-PyTorch-Post-Merge-1/t.py::test_op"}


def test_python_summary_isolation_zero_python_completeness_and_unresolved_portals(
    tmp_path: Path,
) -> None:
    """Verify #12, #17, #39: Python report/rate isolation, 0-Python-func audit/trust, in-repo misses."""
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
    assert "1 product files touched" in index_html and "2 native files touched" in index_html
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
    """Verify #13, #27 (including lone periodic snapshot & attribution taint), and #43 re-merge."""
    cov, periodic_only = tmp_path / "cov", tmp_path / "periodic"
    cov.mkdir()
    periodic_only.mkdir()
    full_diag = {
        "cbts_native_final": "1",
        "cbts_cuda_probe": "1",
        "cbts_torch_imported": "0",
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
        "STAGE\tDGX_H100-PyTorch-1\nTEST\tDGX_H100-PyTorch-1/t.py::case_a\n"
        "__CBTS_OVERFLOW__\ncuda_kernel:k_a\n",
        encoding="utf-8",
    )
    _write_leaf(
        periodic_only / ".cbtscov.per.sqlite",
        "A100X-PyTorch-1",
        {"t.py::case_p": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:k_a"), *_py_filler(35)}},
        uid="A100X-PyTorch-1/node1.X12345678.pid999",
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
            "DGX_H100-PyTorch-1/t.py::case_a",
            "RTXPro6000D-PyTorch-1/t.py::case_ok",
        }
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

    # #43: Two-host aggregate re-merge (0 or 1 graph re-supplied) + commit mismatch fallback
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
        assert d_ref.has_target_cone_drift_conflict("cpp/k.cpp", ["scripts/build_wheel.py"])
        assert d_ref.has_target_cone_drift_conflict("cpp/k.cpp", ["jenkins/Build.groovy"])
        assert not d_ref.has_target_cone_drift_conflict("cpp/k.cpp", ["docs/README.md"])

    mismatch_dir = tmp_path / "mismatch"
    mismatch_dir.mkdir()
    (mismatch_dir / "a.sqlite").write_bytes(agg_x.read_bytes())
    monkeypatch.setenv("GIT_COMMIT", _SHA_B)
    _run_report(arm_dir / ".cbtscov.*.sqlite", mismatch_dir / "b.sqlite", graphs=(ga_p,))
    out_mismatch = tmp_path / "out_mismatch.sqlite"
    _run_report(mismatch_dir / "*.sqlite", out_mismatch)
    with TouchDB.open(out_mismatch) as db:
        assert not db.has_native_file_v1() and len(db.known_tests()) == 2


def test_file_v2_rejects_legacy_v1_and_reconciles_pending_roster_tickets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#27 & #57: Require `file-v2` schema and disqualify stages with unreconciled roster tickets."""
    monkeypatch.setenv("GIT_COMMIT", _SHA_A)
    cov = tmp_path / "cov"
    cov.mkdir()
    final_diag = {
        "cbts_native_final": "1",
        "cbts_cuda_probe": "1",
        "cbts_torch_probe": "1",
        "cbts_cuda_dlsym": "1",
    }
    _write_leaf(
        cov / ".cbtscov.A.sqlite",
        stage="DGX_H100-PyTorch-1",
        uid="DGX_H100-PyTorch-1/h.X11111111.pid101",
        touches={"tests/t_ok.py::test_a": [("tensorrt_llm/a.py", "f"), (NATIVE_PORTAL_SENTINEL, "sym:k")]},
        outcomes={"tests/t_ok.py::test_a": "passed"},
        diagnostics={"DGX_H100-PyTorch-1/h.X11111111.pid101": final_diag},
    )
    _write_leaf(
        cov / ".cbtscov.B.sqlite",
        stage="DGX_B200-PyTorch-1",
        uid="DGX_B200-PyTorch-1/h.X22222222.pid202",
        touches={"tests/t_ok.py::test_b": [("tensorrt_llm/b.py", "g"), (NATIVE_PORTAL_SENTINEL, "sym:k")]},
        outcomes={"tests/t_ok.py::test_b": "passed"},
        diagnostics={"DGX_B200-PyTorch-1/h.X22222222.pid202": final_diag},
    )
    g = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={"cpp/k.cpp"},
        object_files={"k.o": {"cpp/k.cpp"}},
        portal_to_objects={"sym:k": {"k.o"}},
    )
    gp = tmp_path / "g.json.gz"
    g.save_json_gz(gp)

    # Unreconciled pending roster ticket for DGX_H100-PyTorch-1 disqualifies only that stage!
    ticket = cov / ".cbtsroster.DGX_H100-PyTorch-1.X99999999.pid999.pending"
    ticket.write_text(json.dumps({"stage": "DGX_H100-PyTorch-1", "pid": 999}), encoding="utf-8")
    out_db = tmp_path / "merged_v2.sqlite"
    _run_report(cov / ".cbtscov.*.sqlite", out_db, graphs=(gp,))
    with TouchDB.open(out_db) as db:
        assert db.meta("native_schema") == "file-v2"
        assert db.has_native_file_v1()
        fams = db.native_covered_stage_families()
        assert "DGX_H100-PyTorch" not in fams
        assert "DGX_B200-PyTorch" in fams
        # Python coverage for both tests remains intact
        expected_tests = {
            "DGX_H100-PyTorch-1/tests/t_ok.py::test_a",
            "DGX_B200-PyTorch-1/tests/t_ok.py::test_b",
        }
        assert db.known_tests() == expected_tests

    # Downgrading schema tag to legacy `file-v1` disqualifies native readiness while preserving Python
    legacy_db = tmp_path / "legacy_v1.sqlite"
    legacy_db.write_bytes(out_db.read_bytes())
    with sqlite3.connect(legacy_db) as con:
        con.execute("UPDATE meta SET value = 'file-v1' WHERE key = 'native_schema'")
        con.commit()
    with TouchDB.open(legacy_db) as db_old:
        assert not db_old.has_native_file_v1()
        assert db_old.known_tests() == expected_tests
