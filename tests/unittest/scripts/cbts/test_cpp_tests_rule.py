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
"""Unit and repository-contract tests for Layer-5 `CppTestsRule` and `cpp/micro_benchmarks/`."""

from __future__ import annotations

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
_EXPECTED_PREMERGE_CPP_STAGES = {
    "A30-CPP-1",
    "DGX_H100-CPP-1",
    "DGX_B200-CPP-1",
    "RTX5090-CPP-1",
    "DGX_H100-4_GPUs-CPP-1",
}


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


def test_cpp_tests_layer5_all_wrappers_and_post_merge_stages(repo_cbts) -> None:
    """Pure `cpp/tests/` TUs, headers, and CMake scripts select all C++ wrappers + `l0_cpu` policy."""
    for test_path in (
        "cpp/tests/unit_tests/common/stringUtilsTest.cpp",
        "cpp/tests/unit_tests/common/packageLocationProbeLib.cpp",
        "cpp/tests/unit_tests/executor/bounce/bounceArenaTest.cpp",
        "cpp/tests/unit_tests/batch_manager/kvCacheManagerV2PoisonCheck.cpp",
        "cpp/tests/unit_tests/kernels/fmhaHead104Test.cpp",
        "cpp/tests/unit_tests/kernels/moe/moeRebalanceHaloQTest.cu",
        "cpp/tests/unit_tests/common/scopedSigchldIgnore.h",
        "cpp/tests/unit_tests/batch_manager/CMakeLists.txt",
        "cpp/tests/CMakeLists.txt",
        "cpp/tests/unit_tests/multi_gpu/mpiUtilsTest.cpp",
    ):
        res, kept = _run_selector(repo_cbts, [test_path])
        assert res.scope == "cpptestsonly", test_path
        assert _EXPECTED_PREMERGE_CPP_STAGES <= res.affected_stages, test_path
        assert any(s.startswith("CPU-Generic-") for s in res.affected_stages), test_path
        assert not res.enable_multi_gpu, test_path
        assert not res.sanity_required
        assert not res.perfsanity_required
        assert "cpp/test_unit_tests.py::test_unit_tests[common-90]" in kept["DGX_H100-CPP-1"]
        assert "cpp/test_unit_tests.py::test_fmha_head104_unit_tests[100]" in kept["DGX_B200-CPP-1"]
        assert "cpp/test_unit_tests.py::test_fmha_head104_unit_tests[120]" in kept["RTX5090-CPP-1"]
        assert (
            "cpp/test_multi_gpu.py::test_kv_cache_manager_v2_numa[90]"
            in kept["DGX_H100-4_GPUs-CPP-1"]
        )

    res_pm, kept_pm = _run_selector(
        repo_cbts,
        ["cpp/tests/unit_tests/executor/transferAgentTest.cpp"],
        post_merge=True,
    )
    assert res_pm.scope == "cpptestsonly"
    assert "A30-CPP-Post-Merge-1" in res_pm.affected_stages
    assert "cpp/test_unit_tests.py::test_unit_tests[executor-80]" in kept_pm["A30-CPP-Post-Merge-1"]


def test_cpp_tests_shared_resources_force_baseline_fallback(repo_cbts) -> None:
    """LoRA weight generator, unmapped resources, and policy regex hits force `scope=None`."""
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

    idx, stages_pre, _stages_all, _bmap = repo_cbts
    sel_mv2 = cbts_main.Selector(stages_pre)
    mv2_inc_diff = '@@ -1 +1,2 @@\n+#include "tensorrt_llm/modeling_v2/common/op.h"\n int x;\n'
    pr_mv2 = PRInputs(changed_files=[cpp_src], diffs={cpp_src: mv2_inc_diff})
    res_mv2 = sel_mv2.run(pr_mv2, cbts_main.build_rules(idx, stages_pre, _REPO_ROOT))
    assert res_mv2.scope is None
    assert res_mv2.reasons[-1] == {
        "source": "fallback",
        "reason": "forced_by_rules",
        "rules": ["cpp_tests"],
    }


def test_cpp_tests_scope_composition_and_deleted_file_guards(repo_cbts, tmp_path: Path) -> None:
    """Verify `docsonly`/`testsonly` composition, deleted-header hunk checks, and reader/regex discovery."""
    res_doc, _ = _run_selector(repo_cbts, ["cpp/tests/README.md"])
    assert res_doc.scope == "docsonly"

    res_mix, _ = _run_selector(
        repo_cbts,
        ["cpp/tests/unit_tests/thop/eagerMoeWorkspaceTest.cpp", "cpp/tests/README.md"],
    )
    assert res_mix.scope == "testsonly"
    assert {"DGX_H100-CPP-1", "CPU-Build_Docs"} <= res_mix.affected_stages
    assert cpp_tests_mod.CppTestsRule.needs_diff_for == ("cpp/tests/**/*",)

    idx, stages_pre, _stages_all, _ = repo_cbts
    sel = cbts_main.Selector(stages_pre)
    rules = cbts_main.build_rules(idx, stages_pre, _REPO_ROOT)
    del_hdr = "cpp/tests/unit_tests/common/deletedLegacyHeader.h"

    res_mv2 = sel.run(
        PRInputs(
            changed_files=[del_hdr],
            diffs={del_hdr: '@@ -1 +0,0 @@\n-#include "tensorrt_llm/modeling_v2/foo.h"\n'},
        ),
        rules,
    )
    assert res_mv2.scope is None and res_mv2.reasons[-1]["rules"] == ["cpp_tests"]

    res_empty = sel.run(PRInputs(changed_files=[del_hdr], diffs={}), rules)
    assert res_empty.scope is None and res_empty.reasons[-1]["rules"] == ["cpp_tests"]
    for bad_patch in (
        "-inline int old_helper() { return 1; }\n",
        "@@ -1,5 +0,0 @@\n-inline int old_helper() { return 1; }\n",
        "@@ -50,1 +50,1 @@\n-int a = 1;\n+int a = 2;\n",
        "@@ -50,1 +49,0 @@\n-int a = 1;\n",
        "@@ -1,2 +0,0 @@\n #pragma once\n-inline int old_helper() { return 1; }\n",
    ):
        res_bad = sel.run(PRInputs(changed_files=[del_hdr], diffs={del_hdr: bad_patch}), rules)
        assert res_bad.scope is None and res_bad.reasons[-1]["rules"] == ["cpp_tests"], bad_patch

    for clean_patch in (
        "@@ -1,2 +0,0 @@\n-#pragma once\n-inline int old_helper() { return 1; }\n",
        "@@ -1 +0,0 @@\n-inline int old_helper() { return 1; }\n",
    ):
        res_ord = sel.run(PRInputs(changed_files=[del_hdr], diffs={del_hdr: clean_patch}), rules)
        assert res_ord.scope == "cpptestsonly", clean_patch
        assert {"A30-CPP-1", "DGX_H100-CPP-1"} <= res_ord.affected_stages, clean_patch

    cpu_r = tmp_path / "cpu_reader_repo"
    (cpu_r / "cpp/tests/unit_tests/common").mkdir(parents=True)
    (cpu_r / "cpp/tests/unit_tests/common/stringUtilsTest.cpp").write_text("int t(){return 0;}\n")
    (cpu_r / "cpp/tests/unit_tests/common/otherTest.cpp").write_text("int o(){return 0;}\n")
    (cpu_r / "tests/unittest/custom").mkdir(parents=True)
    (cpu_r / "tests/unittest/custom/test_reads_cpp.py").write_text(
        "from pathlib import Path\n_R = Path(__file__).resolve().parents[3]\n"
        'def test_src():\n    assert (_R / "cpp/tests/unit_tests/common/stringUtilsTest.cpp").read_text()\n'
    )
    cpp_tests_mod._discover_cpp_test_readers_cached.cache_clear()
    rule_cr = cpp_tests_mod.CppTestsRule(idx, stages_pre, repo_root=cpu_r)
    res_read = rule_cr.apply(
        PRInputs(
            changed_files=["cpp/tests/unit_tests/common/stringUtilsTest.cpp"],
            diffs={"cpp/tests/unit_tests/common/stringUtilsTest.cpp": "+// edit\n"},
        )
    )
    assert res_read is not None and res_read.scope is None
    res_unread = rule_cr.apply(
        PRInputs(
            changed_files=["cpp/tests/unit_tests/common/otherTest.cpp"],
            diffs={"cpp/tests/unit_tests/common/otherTest.cpp": "+// edit\n"},
        )
    )
    assert res_unread is not None and res_unread.scope == "cpptestsonly"

    icase_r = tmp_path / "icase_reader_repo"
    (icase_r / "cpp/tests/unit_tests/common").mkdir(parents=True)
    (icase_r / "cpp/tests/unit_tests/common/otherTest.cpp").write_text("int o(){return 0;}\n")
    (icase_r / "tests/unittest/custom").mkdir(parents=True)
    (icase_r / "tests/unittest/custom/test_policy_flags.py").write_text(
        "import re\nfrom pathlib import Path\n"
        "_R = Path(__file__).resolve().parents[3]\n"
        '_RX_EXACT = re.compile(r"forbidden_policy_tok")\n'
        '_RX_ICASE = re.compile(r"forbidden_policy_tok", re.IGNORECASE)\n'
        "def test_policy():\n"
        '    for p in (_R / "cpp/tests").rglob("*.cpp"):\n'
        "        txt = p.read_text()\n"
        "        assert not (_RX_EXACT.search(txt) or _RX_ICASE.search(txt))\n"
    )
    cpp_tests_mod._discover_cpp_test_readers_cached.cache_clear()
    rule_ic = cpp_tests_mod.CppTestsRule(idx, stages_pre, repo_root=icase_r)
    res_upper = rule_ic.apply(
        PRInputs(
            changed_files=["cpp/tests/unit_tests/common/otherTest.cpp"],
            diffs={
                "cpp/tests/unit_tests/common/otherTest.cpp": (
                    "@@ -1 +1,2 @@\n int o(){return 0;}\n+// FORBIDDEN_POLICY_TOK\n"
                )
            },
        )
    )
    assert res_upper is not None and res_upper.scope is None
    res_del_upper = rule_ic.apply(
        PRInputs(
            changed_files=[del_hdr],
            diffs={del_hdr: "@@ -1 +0,0 @@\n-// FORBIDDEN_POLICY_TOK\n"},
        )
    )
    assert res_del_upper is not None and res_del_upper.scope is None
    res_clean = rule_ic.apply(
        PRInputs(
            changed_files=["cpp/tests/unit_tests/common/otherTest.cpp"],
            diffs={
                "cpp/tests/unit_tests/common/otherTest.cpp": "@@ -1 +1,2 @@\n int o(){return 0;}\n+// clean comment\n"
            },
        )
    )
    assert res_clean is not None and res_clean.scope == "cpptestsonly"
