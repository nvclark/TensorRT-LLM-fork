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
"""Unit and repository-contract tests for `CppTestsRule` and `cpp/micro_benchmarks/`."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

__extra_import_path__ = ["~/jenkins/scripts/cbts"]
from cbts.blocks import YAMLIndex, _kept_entries_for_stage, parse_stages_from_groovy
from cbts.command import main as cbts_main
from cbts.coverage.tier import coverage_preflight
from cbts.rules import cpp_tests as cpp_tests_mod
from cbts.rules.base import PRInputs
from cbts.rules.out_of_scope import is_out_of_scope

pytestmark = pytest.mark.cpu_only

_REPO_ROOT = Path(__file__).resolve().parents[4]


@pytest.fixture(scope="module")
def repo_cbts():
    idx = YAMLIndex.load(_REPO_ROOT / "tests/integration/test_lists/test-db")
    stages_pre = parse_stages_from_groovy(
        _REPO_ROOT / "jenkins/L0_Test.groovy", include_post_merge=False
    )
    stages_all = parse_stages_from_groovy(
        _REPO_ROOT / "jenkins/L0_Test.groovy", include_post_merge=True
    )
    block_by_key = {(b.yaml_stem, b.block_index): b for b in idx.blocks}
    return idx, stages_pre, stages_all, block_by_key


def _run_selector_with_sel(
    repo_cbts,
    changed_files: list[str],
    *,
    post_merge: bool = False,
    repo_root: Path = _REPO_ROOT,
    idx_override: YAMLIndex | None = None,
):
    idx, stages_pre, stages_all, block_by_key = repo_cbts
    use_idx = idx_override if idx_override is not None else idx
    use_blocks = (
        {(b.yaml_stem, b.block_index): b for b in use_idx.blocks}
        if idx_override is not None
        else block_by_key
    )
    stages = stages_all if post_merge else stages_pre
    sel = cbts_main.Selector(stages)
    pr = PRInputs(
        changed_files=changed_files,
        diffs={f: "@@ -1 +1 @@\n-a\n+b\n" for f in changed_files},
    )
    res = sel.run(pr, cbts_main.build_rules(use_idx, stages, repo_root))
    kept_by_stage = {
        st: _kept_entries_for_stage(use_blocks, stages[st], res.block_filters)
        for st in sorted(res.affected_stages)
        if st in stages
    }
    return sel, pr, res, kept_by_stage


def _run_selector(repo_cbts, changed_files: list[str], *, post_merge: bool = False):
    _sel, _pr, res, kept_by_stage = _run_selector_with_sel(
        repo_cbts, changed_files, post_merge=post_merge
    )
    return res, kept_by_stage


def test_cpp_micro_benchmarks_is_out_of_scope(repo_cbts) -> None:
    assert is_out_of_scope("cpp/micro_benchmarks/gemmBenchmark.cpp")
    res, _ = _run_selector(repo_cbts, ["cpp/micro_benchmarks/gemmBenchmark.cpp"])
    assert res.scope == "noop"
    assert res.affected_stages == set()
    assert not res.sanity_required
    assert not res.perfsanity_required


_CPU_POLICY_STAGES = {f"CPU-Generic-x86-{i}" for i in range(1, 5)}
_CPU_POLICY_TEST = "unittest/_torch/modeling_v2/test_modeling_v2_ci_selection.py"


def test_cpp_tests_direct_and_bounce_groups(repo_cbts) -> None:
    res, kept = _run_selector(repo_cbts, ["cpp/tests/unit_tests/common/stringUtilsTest.cpp"])
    assert res.scope == "cpptestsonly"
    assert res.affected_stages == {"DGX_H100-CPP-1"} | _CPU_POLICY_STAGES
    assert kept["DGX_H100-CPP-1"] == ["cpp/test_unit_tests.py::test_unit_tests[common-90]"]
    assert all(kept[s] == [_CPU_POLICY_TEST] for s in _CPU_POLICY_STAGES)
    assert not res.sanity_required
    assert not res.perfsanity_required

    # `add_dependencies(packageLocationTest packageLocationProbeLib)` dlopen probe
    res_probe, kept_probe = _run_selector(
        repo_cbts, ["cpp/tests/unit_tests/common/packageLocationProbeLib.cpp"]
    )
    assert res_probe.scope == "cpptestsonly"
    assert res_probe.affected_stages == {"DGX_H100-CPP-1"} | _CPU_POLICY_STAGES
    assert kept_probe["DGX_H100-CPP-1"] == ["cpp/test_unit_tests.py::test_unit_tests[common-90]"]

    res_b, kept_b = _run_selector(
        repo_cbts, ["cpp/tests/unit_tests/executor/bounce/bounceArenaTest.cpp"]
    )
    assert res_b.scope == "cpptestsonly"
    assert res_b.affected_stages == {"DGX_H100-CPP-1"} | _CPU_POLICY_STAGES
    assert kept_b["DGX_H100-CPP-1"] == [
        "cpp/test_unit_tests.py::test_unit_tests[executor_bounce-90]"
    ]

    # Pre-merge `transferAgentTest.cpp` has no pre-merge GPU wrapper, yet still keeps the CPU
    # source-policy test because `test_modeling_v2_ci_selection.py` scans all `cpp/tests/` files.
    res_exec_pre, kept_exec_pre = _run_selector(
        repo_cbts, ["cpp/tests/unit_tests/executor/transferAgentTest.cpp"]
    )
    assert res_exec_pre.scope == "cpptestsonly"
    assert res_exec_pre.affected_stages == _CPU_POLICY_STAGES
    assert all(kept_exec_pre[s] == [_CPU_POLICY_TEST] for s in _CPU_POLICY_STAGES)

    res_exec_post, kept_post = _run_selector(
        repo_cbts,
        ["cpp/tests/unit_tests/executor/transferAgentTest.cpp"],
        post_merge=True,
    )
    assert res_exec_post.scope == "cpptestsonly"
    assert "A30-CPP-Post-Merge-1" in res_exec_post.affected_stages
    assert kept_post["A30-CPP-Post-Merge-1"] == [
        "cpp/test_unit_tests.py::test_unit_tests[executor-80]"
    ]


def test_cpp_tests_cross_target_and_standalone_kernels(repo_cbts) -> None:
    res_poison, kept_poison = _run_selector(
        repo_cbts,
        ["cpp/tests/unit_tests/batch_manager/kvCacheManagerV2PoisonCheck.cpp"],
    )
    assert res_poison.scope == "cpptestsonly"
    assert res_poison.affected_stages == {"A30-CPP-1", "DGX_H100-4_GPUs-CPP-1"} | _CPU_POLICY_STAGES
    assert kept_poison["A30-CPP-1"] == ["cpp/test_unit_tests.py::test_unit_tests[batch_manager-80]"]
    assert kept_poison["DGX_H100-4_GPUs-CPP-1"] == [
        "cpp/test_multi_gpu.py::test_kv_cache_manager_v2_numa[90]"
    ]
    # Selecting NUMA cannot open Jenkins's separate multi-GPU label gate on pre-merge PRs
    from cbts.command import report_decision

    assert not report_decision._multi_gpu_scheduled(
        "pre_merge", multi_gpu_required=True, multi_gpu_label_gate_open=False
    )

    res_fh, kept_fh = _run_selector(repo_cbts, ["cpp/tests/unit_tests/kernels/fmhaHead104Test.cpp"])
    assert res_fh.scope == "cpptestsonly"
    assert (
        res_fh.affected_stages
        == {
            "DGX_H100-CPP-1",
            "DGX_B200-CPP-1",
            "RTX5090-CPP-1",
        }
        | _CPU_POLICY_STAGES
    )
    assert kept_fh["DGX_B200-CPP-1"] == [
        "cpp/test_unit_tests.py::test_fmha_head104_unit_tests[100]"
    ]
    assert kept_fh["RTX5090-CPP-1"] == ["cpp/test_unit_tests.py::test_fmha_head104_unit_tests[120]"]

    # HALO-Q lives in sibling `unit_tests/kernels/moe/CMakeLists.txt` (not discovered by `kernels`
    # CTest directory scan), so it selects only the dedicated B200 wrapper + CPU source-policy test.
    res_halo, kept_halo = _run_selector(
        repo_cbts, ["cpp/tests/unit_tests/kernels/moe/moeRebalanceHaloQTest.cu"]
    )
    assert res_halo.scope == "cpptestsonly"
    assert res_halo.affected_stages == {"DGX_B200-CPP-1"} | _CPU_POLICY_STAGES
    assert kept_halo["DGX_B200-CPP-1"] == [
        "cpp/test_unit_tests.py::test_haloq_planner_unit_tests[100]"
    ]


def test_cpp_tests_headers_and_cmake_degrade_to_all_wrappers(repo_cbts) -> None:
    """Headers, CMake scripts, and unowned TUs under `cpp/tests/` select all C++ wrappers."""
    expected_cpp_stages = {
        "A30-CPP-1",
        "DGX_H100-CPP-1",
        "DGX_B200-CPP-1",
        "RTX5090-CPP-1",
        "DGX_H100-4_GPUs-CPP-1",
    }
    for shared_path in (
        "cpp/tests/unit_tests/common/helper.h",
        "cpp/tests/unit_tests/kernels/kernelTestUtils.cuh",
        "cpp/tests/unit_tests/batch_manager/CMakeLists.txt",
        "cpp/tests/CMakeLists.txt",
        "cpp/tests/unit_tests/multi_gpu/kernels/allReduce/moeAllReduceFusionTest.cu",
    ):
        res_hdr, _ = _run_selector(repo_cbts, [shared_path])
        assert res_hdr.scope == "cpptestsonly", shared_path
        assert expected_cpp_stages <= res_hdr.affected_stages, shared_path


def test_cpp_tests_shared_resources_force_baseline_fallback(repo_cbts, tmp_path: Path) -> None:
    """LoRA weight generator and unmapped test resources force `scope=None`."""
    lora_gen = "cpp/tests/resources/scripts/generate_test_lora_weights.py"
    lora_cfg = "cpp/tests/resources/data/test_model_lora_config.json"
    cpp_src = "cpp/tests/unit_tests/common/stringUtilsTest.cpp"

    for changed in (
        [lora_gen],
        [lora_gen, cpp_src],
        [lora_cfg],
    ):
        sel, pr, res, _ = _run_selector_with_sel(repo_cbts, changed)
        assert res.scope is None, changed
        assert res.affected_stages == set(), changed
        assert res.reasons[-1] == {
            "source": "fallback",
            "reason": "forced_by_rules",
            "rules": ["cpp_tests"],
        }
        _residual, preflight_note = coverage_preflight(pr, sel.pairs, sel.handled)
        assert "a rule forced fallback" in preflight_note

    # Verify docstring and CBTS guides document wrapper-only control requirement
    req_phrase = "wrapper-only controls require verified wrapper-only consumers"
    norm_doc = " ".join((cpp_tests_mod.__doc__ or "").lower().split())
    assert req_phrase in norm_doc
    cbts_dir = Path(cpp_tests_mod.__file__).resolve().parents[2]
    for doc_rel in (
        "README.md",
        "cbts/rules/README.md",
        "cbts/coverage/selection/SELECTION.md",
    ):
        doc_txt = " ".join((cbts_dir / doc_rel).read_text(encoding="utf-8").lower().split())
        assert req_phrase in doc_txt, doc_rel

    # Any C++ test source edit (including adding a `modeling_v2` include) automatically retains the
    # discovered CPU source-policy test (`test_modeling_v2_ci_selection.py`) without regex hardcoding,
    # while a private C++ source directly read by a CPU test forces `scope=None` fallback.
    idx, stages_pre, _stages_all, _bmap = repo_cbts
    sel_mv2 = cbts_main.Selector(stages_pre)
    mv2_inc_diff = '@@ -1 +1,2 @@\n+#include "tensorrt_llm/modeling_v2/common/op.h"\n int x;\n'
    pr_mv2 = PRInputs(changed_files=[cpp_src], diffs={cpp_src: mv2_inc_diff})
    res_mv2 = sel_mv2.run(pr_mv2, cbts_main.build_rules(idx, stages_pre, _REPO_ROOT))
    assert res_mv2.scope == "cpptestsonly"
    assert _CPU_POLICY_STAGES <= res_mv2.affected_stages

    # Synthetic private C++ source read by a CPU unit test -> NOT a valid wrapper-only control!
    fake = tmp_path / "repo_priv_cpu"
    shutil.copytree(_REPO_ROOT / "cpp/tests", fake / "cpp/tests")
    shutil.copytree(_REPO_ROOT / "tests/integration/defs/cpp", fake / "tests/integration/defs/cpp")
    cpu_reader = fake / "tests/unittest/test_cpu_reads_private_cpp.py"
    cpu_reader.parent.mkdir(parents=True, exist_ok=True)
    cpu_reader.write_text(
        'from pathlib import Path\n'
        'def test_reads():\n'
        '    return Path("cpp/tests/unit_tests/common/stringUtilsTest.cpp").read_text()\n',
        encoding="utf-8",
    )
    _s2, _p2, res_priv, _k2 = _run_selector_with_sel(repo_cbts, [cpp_src], repo_root=fake)
    assert res_priv.scope is None
    assert res_priv.reasons[-1] == {
        "source": "fallback",
        "reason": "forced_by_rules",
        "rules": ["cpp_tests"],
    }


def test_cpp_tests_dynamic_cmake_and_wrapper_mappings(repo_cbts, tmp_path: Path) -> None:
    """Verify dynamic CMake target/source & wrapper resolution from `repo_root`."""
    fake_repo = tmp_path / "repo"
    shutil.copytree(_REPO_ROOT / "cpp/tests", fake_repo / "cpp/tests")
    shutil.copytree(
        _REPO_ROOT / "tests/integration/defs/cpp",
        fake_repo / "tests/integration/defs/cpp",
    )
    test_db_copy = fake_repo / "tests/integration/test_lists/test-db"
    shutil.copytree(_REPO_ROOT / "tests/integration/test_lists/test-db", test_db_copy)

    # 1) Add a hypothetical second source to `fmhaHead104Test` in `kernels/CMakeLists.txt`
    kernels_cm = fake_repo / "cpp/tests/unit_tests/kernels/CMakeLists.txt"
    kernels_cm.write_text(
        kernels_cm.read_text(encoding="utf-8").replace(
            "SOURCES\n  fmhaHead104Test.cpp",
            "SOURCES\n  fmhaHead104Test.cpp\n  fmhaHead104SecondSource.cpp",
        ),
        encoding="utf-8",
    )
    idx_mod = YAMLIndex.load(test_db_copy)
    _sel, _pr, res_fmha2, kept_fmha2 = _run_selector_with_sel(
        repo_cbts,
        ["cpp/tests/unit_tests/kernels/fmhaHead104SecondSource.cpp"],
        repo_root=fake_repo,
        idx_override=idx_mod,
    )
    assert res_fmha2.scope == "cpptestsonly"
    assert res_fmha2.affected_stages == {
        "DGX_H100-CPP-1",
        "DGX_B200-CPP-1",
        "RTX5090-CPP-1",
    }
    assert kept_fmha2["DGX_H100-CPP-1"] == ["cpp/test_unit_tests.py::test_unit_tests[kernels-90]"]
    assert kept_fmha2["DGX_B200-CPP-1"] == [
        "cpp/test_unit_tests.py::test_fmha_head104_unit_tests[100]"
    ]
    assert kept_fmha2["RTX5090-CPP-1"] == [
        "cpp/test_unit_tests.py::test_fmha_head104_unit_tests[120]"
    ]

    _sel_pm, _pr_pm, res_fmha2_pm, _ = _run_selector_with_sel(
        repo_cbts,
        ["cpp/tests/unit_tests/kernels/fmhaHead104SecondSource.cpp"],
        post_merge=True,
        repo_root=fake_repo,
        idx_override=idx_mod,
    )
    assert res_fmha2_pm.affected_stages == {
        "DGX_H100-CPP-1",
        "DGX_B200-CPP-1",
        "RTX5090-CPP-1",
        "A30-CPP-Post-Merge-1",
        "A30-CPP-Post-Merge-2",
    }

    # 2) Rename `test_nccl_utils` -> `test_nccl_comm_renamed` in pytest, build_targets, and YAML
    for fpath in (
        fake_repo / "tests/integration/defs/cpp/test_multi_gpu.py",
        fake_repo / "tests/integration/defs/cpp/build_targets.py",
        test_db_copy / "l0_dgx_h100.yml",
    ):
        fpath.write_text(
            fpath.read_text(encoding="utf-8").replace("test_nccl_utils", "test_nccl_comm_renamed"),
            encoding="utf-8",
        )
    idx_renamed = YAMLIndex.load(test_db_copy)
    _sel_n, _pr_n, res_nccl, kept_nccl = _run_selector_with_sel(
        repo_cbts,
        ["cpp/tests/unit_tests/multi_gpu/ncclUtilsTest.cpp"],
        repo_root=fake_repo,
        idx_override=idx_renamed,
    )
    assert res_nccl.scope == "cpptestsonly"
    assert res_nccl.affected_stages == {"DGX_H100-4_GPUs-CPP-1"}
    assert kept_nccl["DGX_H100-4_GPUs-CPP-1"] == [
        "cpp/test_multi_gpu.py::test_nccl_comm_renamed[2proc-90]"
    ]

    # A nested module can call a target already covered by a different wrapper.
    extra_dir = fake_repo / "tests/integration/defs/cpp/extra"
    extra_dir.mkdir()
    (extra_dir / "test_extra.py").write_text(
        'def launch(build_dir):\n    run(build_dir / "ncclUtilsTest")\n'
        "def test_extra(build_google_tests, build_dir):\n    launch(build_dir)\n",
        encoding="utf-8",
    )
    old_entry = "cpp/test_multi_gpu.py::test_nccl_comm_renamed[2proc-90]"
    new_entry = "cpp/extra/test_extra.py::test_extra"
    block = next(block for block in idx_renamed.blocks if old_entry in block.tests)
    block.tests.extend([new_entry, "cpp/extra"])
    cm = fake_repo / "cpp/tests/unit_tests/multi_gpu/CMakeLists.txt"
    with cm.open("a", encoding="utf-8") as fp:
        fp.write(
            "\nadd_library(shared-tests STATIC bridge.cpp)\n"
            "add_library(Project::Bridge ALIAS shared-tests)\n"
            "target_link_libraries(ncclUtilsTest PRIVATE Project::Bridge)\n"
            "target_link_libraries(mpiUtilsTest PRIVATE shared-tests)\n"
        )
    _sel, _pr, extra, kept = _run_selector_with_sel(
        repo_cbts,
        ["cpp/tests/unit_tests/multi_gpu/bridge.cpp"],
        repo_root=fake_repo,
        idx_override=idx_renamed,
    )
    assert extra.affected_stages == {"DGX_H100-4_GPUs-CPP-1"}
    assert set(kept["DGX_H100-4_GPUs-CPP-1"]) == {
        old_entry,
        new_entry,
        "cpp/extra",
        "cpp/test_multi_gpu.py::test_mpi_utils[90]",
    }

    # A directory filter must retain unproven consumers even when it also runs a known target.
    for filename, declaration in (
        ("test_deferred.py", "def test_deferred(build_google_tests, request):"),
        ("test_deferred.py", "async def test_deferred(request):"),
        ("test_deferred.py", "class TestDeferred:\n    def test_deferred(self, request):"),
        ("deferred_test.py", "class TestDeferred:\n    async def test_deferred(self, request):"),
    ):
        wrapper = extra_dir / filename
        wrapper.write_text(
            f"{declaration}\n        run(choose_target(request))\n", encoding="utf-8"
        )
        _sel, _pr, result, kept = _run_selector_with_sel(
            repo_cbts,
            ["cpp/tests/unit_tests/common/stringUtilsTest.cpp"],
            repo_root=fake_repo,
            idx_override=idx_renamed,
        )
        assert set(result.block_filters[(block.yaml_stem, block.block_index)]) == {"cpp/extra"}
        assert kept["DGX_H100-4_GPUs-CPP-1"] == [new_entry, "cpp/extra"]
        wrapper.write_text("", encoding="utf-8")

    # A statically resolved async method need not retain an unrelated executable.
    wrapper.write_text(
        'class TestKnown:\n    async def test_bridge(self, build_dir):\n        run(build_dir / "ncclUtilsTest")\n',
        encoding="utf-8",
    )
    class_entry = "cpp/extra/deferred_test.py::TestKnown::test_bridge"
    block.tests.append(class_entry)
    mapping = cpp_tests_mod._build_source_map(fake_repo, idx_renamed)
    assert class_entry in mapping["cpp/tests/unit_tests/multi_gpu/bridge.cpp"]
    assert class_entry not in mapping["cpp/tests/unit_tests/common/stringUtilsTest.cpp"]

    # 3) If YAML alone drops/renames the wrapper without matching Python mapping, degrade to all `cpp`
    dgx_yml = test_db_copy / "l0_dgx_h100.yml"
    dgx_yml.write_text(
        dgx_yml.read_text(encoding="utf-8").replace(
            "test_nccl_comm_renamed", "test_unmapped_nccl_entry"
        ),
        encoding="utf-8",
    )
    idx_mismatch = YAMLIndex.load(test_db_copy)
    _sel_m, _pr_m, res_mismatch, _ = _run_selector_with_sel(
        repo_cbts,
        ["cpp/tests/unit_tests/multi_gpu/ncclUtilsTest.cpp"],
        repo_root=fake_repo,
        idx_override=idx_mismatch,
    )
    assert res_mismatch.scope == "cpptestsonly"
    assert {
        "A30-CPP-1",
        "DGX_H100-CPP-1",
        "DGX_B200-CPP-1",
        "RTX5090-CPP-1",
        "DGX_H100-4_GPUs-CPP-1",
    } <= res_mismatch.affected_stages


def test_cpp_tests_multi_gpu_and_scope_composition(repo_cbts, tmp_path: Path) -> None:
    res_mg, kept_mg = _run_selector(repo_cbts, ["cpp/tests/unit_tests/multi_gpu/mpiUtilsTest.cpp"])
    assert res_mg.scope == "cpptestsonly"
    assert res_mg.affected_stages == {"DGX_H100-4_GPUs-CPP-1"} | _CPU_POLICY_STAGES
    assert kept_mg["DGX_H100-4_GPUs-CPP-1"] == ["cpp/test_multi_gpu.py::test_mpi_utils[90]"]

    # Proven no-L0 target on a repo without whole-tree CPU policy readers yields `noop`, while on
    # the real repo it still retains the CPU source-policy test (`test_modeling_v2_ci_selection.py`).
    res_un, kept_un = _run_selector(
        repo_cbts,
        ["cpp/tests/unit_tests/multi_gpu/kernels/allReduce/allReduceKernelTest.cu"],
    )
    assert res_un.scope == "cpptestsonly"
    assert res_un.affected_stages == _CPU_POLICY_STAGES
    assert all(kept_un[s] == [_CPU_POLICY_TEST] for s in _CPU_POLICY_STAGES)

    fake_no_policy = tmp_path / "repo_no_policy"
    shutil.copytree(_REPO_ROOT / "cpp/tests", fake_no_policy / "cpp/tests")
    shutil.copytree(
        _REPO_ROOT / "tests/integration/defs/cpp", fake_no_policy / "tests/integration/defs/cpp"
    )
    _s_np, _p_np, res_noop, _k_np = _run_selector_with_sel(
        repo_cbts,
        ["cpp/tests/unit_tests/multi_gpu/kernels/allReduce/allReduceKernelTest.cu"],
        repo_root=fake_no_policy,
    )
    assert res_noop.scope == "noop"
    assert res_noop.affected_stages == set()

    res_doc, _ = _run_selector(repo_cbts, ["cpp/tests/README.md"])
    assert res_doc.scope == "docsonly"

    res_mix, _ = _run_selector(
        repo_cbts,
        ["cpp/tests/unit_tests/thop/eagerMoeWorkspaceTest.cpp", "cpp/tests/README.md"],
    )
    assert res_mix.scope == "testsonly"
    assert {"DGX_H100-CPP-1", "CPU-Build_Docs"} <= res_mix.affected_stages


def test_cpp_tests_custom_cmake_helper_and_foreach_from_tree(tmp_path: Path) -> None:
    """Custom CMake wrapper keywords, `add_custom_target`, non-`SOURCES` helpers, and `foreach` resolve."""
    tree = tmp_path / "repo"
    shutil.copytree(_REPO_ROOT / "cpp/tests", tree / "cpp/tests")
    root_cm = tree / "cpp/tests/CMakeLists.txt"
    common_cm = tree / "cpp/tests/unit_tests/common/CMakeLists.txt"
    common_cm.write_text(
        common_cm.read_text(encoding="utf-8")
        + "\nfunction(define_future_gtest tgt)\n"
        + '  cmake_parse_arguments(PARSE_ARGV 1 F "CUSTOM_FUTURE_FLAG" "" "TEST_FILES")\n'
        + "  add_executable(${tgt} ${F_TEST_FILES})\n"
        + "endfunction()\n"
        + "define_future_gtest(futureWrapTest CUSTOM_FUTURE_FLAG TEST_FILES futureWrapTest.cpp)\n"
        + "add_library(loopSupport STATIC loopSupport.cpp)\n"
        + "add_library(customStageLib STATIC customStageSupport.cpp)\n"
        + "add_custom_target(customStageStep DEPENDS customStageLib)\n"
        + "add_dependencies(futureWrapTest customStageStep)\n"
        + "foreach(t IN ITEMS futureWrapTest)\n"
        + "  target_link_libraries(${t} PRIVATE loopSupport)\n"
        + "endforeach()\n",
        encoding="utf-8",
    )
    ok, exec_u, s2e, _ = cpp_tests_mod._parse_cmake_tree(tree)
    assert ok and exec_u["futureWrapTest"] == "common"
    assert s2e["cpp/tests/unit_tests/common/futureWrapTest.cpp"] == {"futureWrapTest"}
    assert s2e["cpp/tests/unit_tests/common/loopSupport.cpp"] == {"futureWrapTest"}
    assert s2e["cpp/tests/unit_tests/common/customStageSupport.cpp"] == {"futureWrapTest"}
    root_cm.write_text(
        root_cm.read_text(encoding="utf-8").replace("cmake_parse_arguments", "cmake_ignore"),
        encoding="utf-8",
    )
    assert cpp_tests_mod.CppTestsRule.needs_diff_for == ("cpp/tests/**/*",)
    assert not cpp_tests_mod._parse_cmake_tree(tree)[0]
