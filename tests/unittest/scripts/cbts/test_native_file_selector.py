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
"""Unit tests for pre-merge mechanical native file selector (`file-v3`), Tier-2 guards, and CLI."""

from __future__ import annotations

import difflib
import json
import os
import sqlite3
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
from click.testing import CliRunner

__extra_import_path__ = ["~/jenkins/scripts/cbts"]
from cbts.blocks import Block, Stage
from cbts.command import dryrun as cbts_dryrun
from cbts.command import main as cbts_main
from cbts.command.coverage.collection.pystart_report import flatten_native_portals_into_sqlite
from cbts.command.coverage.selection import artifact as cbts_artifact
from cbts.command.coverage.selection import explain as cbts_explain
from cbts.coverage.collection.compact_db import merge_databases
from cbts.coverage.collection.compact_db import write_leaf_database as _raw_write_leaf_database
from cbts.coverage.collection.native_build_graph import NativeBuildGraph
from cbts.coverage.collection.native_runtime import NATIVE_PORTAL_SENTINEL
from cbts.coverage.collection.toolchain_probe import ToolchainFacts
from cbts.coverage.selection.native_file_selector import select_native_files
from cbts.coverage.selection.selector import CoverageSelector
from cbts.coverage.selection.touch_db import TouchDB
from cbts.coverage.tier import _forced_source_scan_targets, apply_coverage_tier
from cbts.rules.base import PRInputs

pytestmark = pytest.mark.cpu_only


@pytest.fixture(autouse=True)
def _enable_sqlite_uri_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    orig_connect = sqlite3.connect
    monkeypatch.setattr(
        sqlite3,
        "connect",
        lambda db, *a, **kw: orig_connect(str(db), *a, **{**{"uri": True}, **kw}),
    )


def _unified_diff(path: str, pre: str, post: str) -> str:
    return "".join(
        difflib.unified_diff(pre.splitlines(True), post.splitlines(True), f"a/{path}", f"b/{path}")
    )


def _write(root: Path, rel: str, text: str) -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def _decide(sel: CoverageSelector, repo: Path, rel: str, pre: str, post: str):
    _write(repo, rel, post)
    return sel.decide([rel], {rel: _unified_diff(rel, pre, post)})


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=str(repo), check=True, capture_output=True, text=True
    ).stdout.strip()


def _write_ready_leaf(
    output_path,
    *,
    stage: str,
    process_uid: str,
    touches,
    outcomes,
    taints=(),
    diagnostics=None,
    repository_root=None,
) -> None:
    eff_diag = (
        {
            process_uid: {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_torch_probe": "1",
                "cbts_cuda_dlsym": "1",
            }
        }
        if diagnostics is None
        else diagnostics
    )
    _raw_write_leaf_database(
        output_path,
        stage=stage,
        process_uid=process_uid,
        touches=touches,
        outcomes=outcomes,
        taints=taints,
        diagnostics=eff_diag,
        repository_root=repository_root,
    )


def _merge_native_db(
    out_path: Path, leaves: list[str], graph: NativeBuildGraph, groovy_stages=None, extra_sql=None
) -> Path:
    con = merge_databases(leaves, str(out_path))
    roster_st = [str(r[0]) for r in con.execute("SELECT name FROM stage WHERE name != ''")]
    flatten_native_portals_into_sqlite(
        con,
        graph,
        groovy_stages=groovy_stages,
        expected_roster={"stages": sorted(roster_st)},
    )
    if extra_sql is not None:
        extra_sql(con)
        con.commit()
    con.close()
    return out_path


def _run_native_tier(pr: PRInputs, stages: dict, yaml_index, repo: Path, db: TouchDB):
    return apply_coverage_tier(
        pr,
        [],
        set(),
        stages,
        yaml_index,
        repo,
        db,
        native_mode="enabled",
        drift_changed_files=set(),
    )[0]


def _build_file_v1_db(tmp_path: Path) -> Path:
    leaf = tmp_path / ".cbtscov.L0_GPU.leaf.sqlite"
    touches = {
        "unittest/test_kda.py": {
            ("tensorrt_llm/py_entry.py", "run_kda"),
            (NATIVE_PORTAL_SENTINEL, "cuda_kernel:kda_decode"),
        },
        "unittest/test_lora.py": {
            ("tensorrt_llm/py_entry.py", "run_lora"),
            (NATIVE_PORTAL_SENTINEL, "torch_op:trtllm::lora_op"),
        },
        "unittest/test_qwen_mv2.py": {
            ("tensorrt_llm/py_entry.py", "run_qwen"),
            (NATIVE_PORTAL_SENTINEL, "torch_op:mv2_qwen::qwen_attn"),
        },
    }
    _write_ready_leaf(
        str(leaf),
        stage="L0_GPU",
        process_uid="L0_GPU/p1",
        touches=touches,
        outcomes={k: "passed" for k in touches},
        taints=set(),
    )
    kda_f, hdr_f, math_f = (
        "cpp/tensorrt_llm/kernels/kdaDecode.cu",
        "cpp/include/tensorrt_llm/kernels/kdaCommon.h",
        "cpp/include/common/math.h",
    )
    lora_f, boot_f, zero_f = (
        "cpp/tensorrt_llm/runtime/loraCache.cpp",
        "cpp/tensorrt_llm/common/dlopenBoot.cpp",
        "cpp/tensorrt_llm/kernels/zeroTouch.cu",
    )
    mv2_f = "tensorrt_llm/_torch/modeling_v2/models/qwen/csrc/qwen_attn.cu"
    graph = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={kda_f, hdr_f, math_f, lora_f, boot_f, zero_f, mv2_f},
        object_files={
            "kda.o": {kda_f, hdr_f, math_f},
            "lora.o": {lora_f},
            "boot.o": {boot_f},
            "zero.o": {zero_f},
            "mv2_qwen.o": {mv2_f},
        },
        portal_to_objects={
            "cuda_kernel:kda_decode": {"kda.o"},
            "op_name:trtllm::lora_op": {"lora.o"},
            "op_name:mv2_qwen::qwen_attn": {"mv2_qwen.o"},
        },
        dlopen_initializer_files={boot_f},
        mv2_family_files={"qwen": {mv2_f}},
    )
    return _merge_native_db(
        tmp_path / "cbts_touchmap.sqlite",
        [str(leaf)],
        graph,
        groovy_stages={"L0_GPU": Stage("L0_GPU", "l0_gpu", "x86", 1, 1)},
    )


def test_native_file_selector_narrowing_and_five_fail_closed_gates(tmp_path: Path) -> None:
    db_path = _build_file_v1_db(tmp_path)
    repo = tmp_path / "repo"
    kda_rel = "cpp/tensorrt_llm/kernels/kdaDecode.cu"
    hdr_rel = "cpp/include/tensorrt_llm/kernels/kdaCommon.h"
    boot_rel = "cpp/tensorrt_llm/common/dlopenBoot.cpp"
    zero_rel = "cpp/tensorrt_llm/kernels/zeroTouch.cu"
    mv2_new_rel = "tensorrt_llm/_torch/_experimental/modeling_v2/models/qwen/csrc/new_kernel.cu"
    mv2_cm_rel = "tensorrt_llm/_torch/_experimental/modeling_v2/models/qwen/csrc/CMakeLists.txt"

    pre_kda = '#include "kdaCommon.h"\nint kda_step(int x) {\n    return x + 1;\n}\n'
    post_kda = '#include "kdaCommon.h"\nint kda_step(int x) {\n    return x + 2;\n}\n'
    _write(repo, kda_rel, post_kda)
    kda_diff = _unified_diff(kda_rel, pre_kda, post_kda)

    with TouchDB.open(db_path) as db:
        res_off = CoverageSelector(db, repo, min_funcs=1, native_mode="off").decide(
            [kda_rel], {kda_rel: kda_diff}
        )
        assert not res_off.ok and "non-Python residual file" in res_off.reason

        sel_unknown_drift = CoverageSelector(db, repo, min_funcs=1, native_mode="enabled")
        res_unk = sel_unknown_drift.decide([kda_rel], {kda_rel: kda_diff})
        assert not res_unk.ok and "native_db_drift_conflict" in res_unk.reason

        py_rel = "tensorrt_llm/py_entry.py"
        pre_py = "def run_kda():\n    return 1\n\ndef run_lora():\n    return 1\n"
        post_py = "def run_kda():\n    return 2\n\ndef run_lora():\n    return 1\n"
        assert _decide(sel_unknown_drift, repo, py_rel, pre_py, post_py).ok

        sel_on = CoverageSelector(
            db, repo, min_funcs=1, native_mode="enabled", drift_changed_files=set()
        )
        res_kda = sel_on.decide([kda_rel], {kda_rel: kda_diff})
        assert res_kda.ok, res_kda.reason
        assert res_kda.impacted == {"L0_GPU": {"unittest/test_kda.py"}}
        assert res_kda.skippable == {
            "L0_GPU": {"unittest/test_lora.py", "unittest/test_qwen_mv2.py"}
        }

        pre_hdr = "constexpr int kAlpha = 1, kBeta = 2;\nusing ValAlias = int;\n"
        post_hdr = "constexpr int kAlpha = 1, kBeta = 99;\nusing ValAlias = int;\n"
        res_hdr = _decide(sel_on, repo, hdr_rel, pre_hdr, post_hdr)
        assert not res_hdr.ok and "header_outside_function_body" in res_hdr.reason
        res_hdef = _decide(
            sel_on,
            repo,
            hdr_rel,
            "#define CALL_K(v) kda_step(v)\n",
            "#define CALL_K(v) kda_step((v) + 1)\n",
        )
        assert not res_hdef.ok and "native_preprocessor_changed" in res_hdef.reason

        res_cmake = sel_on.decide(["cpp/CMakeLists.txt"], {"cpp/CMakeLists.txt": kda_diff})
        assert not res_cmake.ok and "native_untracked_or_build_file" in res_cmake.reason

        res_boot = _decide(
            sel_on,
            repo,
            boot_rel,
            "int boot() {\n    return 1;\n}\n",
            "int boot() {\n    return 2;\n}\n",
        )
        assert not res_boot.ok and "native_dlopen_initializer" in res_boot.reason

        fn_tail = "int kda_step(int x) {\n    return x;\n}\n"
        fn_tail1 = "int kda_step(int x) {\n    return x + 1;\n}\n"
        for bad_inc_pre, bad_inc_post in (
            (pre_kda, f'#include "kdaCommon.h"\n#include <cmath>\n{fn_tail1}'),
            (pre_kda, f'#include "kdaCommon.h"\n#include <math.h>\n{fn_tail1}'),
            (fn_tail1, f'#include "tensorrt_llm/kernels/kdaCommon.h"\n{fn_tail1}'),
            (
                f'/* c1 */ #include "untracked_a.h"\n/* c2 */ #include "untracked_b.h"\n{fn_tail}',
                f'/* c1 */ #include "untracked_b.h"\n/* c2 */ #include "untracked_a.h"\n{fn_tail}',
            ),
            (pre_kda, f'#include "kdaCommon.h"\n#include "kdaCommon.h"\n{fn_tail1}'),
            (
                f'#define CFG_X 1\n#include "kdaCommon.h"\n{fn_tail}',
                f'#include "kdaCommon.h"\n#define CFG_X 1\n{fn_tail}',
            ),
            (
                f'#define TRTLLM_ROUTING_CUSTOM_BLOCK_GROUP 0\n#include "kdaCommon.h"\n{fn_tail}',
                f'#define TRTLLM_ROUTING_CUSTOM_BLOCK_GROUP 1\n#include "kdaCommon.h"\n{fn_tail}',
            ),
            (
                f'#define HEADER "kdaCommon.h"\n#include HEADER\n{fn_tail}',
                f"#define HEADER <external.h>\n#include HEADER\n{fn_tail}",
            ),
            (
                f'#if 1\n#endif\n#include "kdaCommon.h"\n{fn_tail}',
                f'#if 1\n#include "kdaCommon.h"\n#endif\n{fn_tail}',
            ),
            (fn_tail, f'#in\\\nclude "kda\\\nCommon.h"\n{fn_tail}'),
            (
                f'#include "kdaCommon.h"\n{fn_tail}',
                f'/* added comment */\n#include "kdaCommon.h"\n{fn_tail}',
            ),
            (
                f'/* c1\n */\n#include "kdaCommon.h"\n{fn_tail}',
                f'/* c1\n *\n */\n#include "kdaCommon.h"\n{fn_tail}',
            ),
            (
                f'// \\\nint hidden;\n#include "kdaCommon.h"\n{fn_tail}',
                f'//\nint hidden;\n#include "kdaCommon.h"\n{fn_tail}',
            ),
        ):
            res_inc = _decide(sel_on, repo, kda_rel, bad_inc_pre, bad_inc_post)
            assert not res_inc.ok and "native_include_topology_changed" in res_inc.reason

        pre_lic = f"/*\n * Copyright (c) 2022-2024, NVIDIA.\n */\n// Note 2024\n{pre_kda}"
        post_lic = f"/*\n * Copyright (c) 2022-2026, NVIDIA.\n */\n// Note 2026\n{post_kda}"
        res_lic = _decide(sel_on, repo, kda_rel, pre_lic, post_lic)
        assert not res_lic.ok and "native_include_topology_changed" in res_lic.reason

        sp_inc = '#in\\\nclude "kda\\\nCommon.h"\n'
        assert _decide(
            sel_on,
            repo,
            kda_rel,
            sp_inc + fn_tail1,
            sp_inc + "int kda_step(int x) {\n    return x + 2;\n}\n",
        ).ok

        lora_rel = "cpp/tensorrt_llm/runtime/loraCache.cpp"
        pre_lora = "int lora_op(int x, int mode = 0) {\n    return x + mode;\n}\n"
        post_lora = (
            "#define TMP_M 1\nint lora_op(int x, int mode = 0) {\n"
            "    bool const ok = (x == 1);\n    return ok ? (x + mode) : 0;\n}\n#undef TMP_M\n"
        )
        res_deg = _decide(sel_on, repo, lora_rel, pre_lora, post_lora)
        assert not res_deg.ok and "native_preprocessor_changed" in res_deg.reason
        pre_lora_undef = (
            '#include "kdaCommon.h"\n#undef TMP_M\nint lora_op(int x, int mode = 0) {\n'
            "    return x + mode;\n}\n"
        )
        post_lora_undef = (
            '#include "kdaCommon.h"\n#undef TMP_M\nint lora_op(int x, int mode = 0) {\n'
            "    return x + mode + 1;\n}\n"
        )
        res_lora_ok = _decide(sel_on, repo, lora_rel, pre_lora_undef, post_lora_undef)
        assert res_lora_ok.ok and res_lora_ok.impacted == {"L0_GPU": {"unittest/test_lora.py"}}

        for unbal_pre, unbal_post in (
            (
                pre_kda,
                '#include "kdaCommon.h"\n#if 1\nint kda_step(int x) {\n'
                "#else\nint kda_step(int x) {{\n#endif\n    return x;\n}\n",
            ),
            (
                '#include "kdaCommon.h"\n#if COND\nvoid f() {\n#endif\n    int a = 1;\n#if COND\n}\n#endif\n',
                '#include "kdaCommon.h"\n#if COND\nvoid f() {\n#endif\n    int a = puts("x");\n#if COND\n}\n#endif\n',
            ),
        ):
            res_unbal = _decide(sel_on, repo, kda_rel, unbal_pre, unbal_post)
            assert not res_unbal.ok and "native_unparsable" in res_unbal.reason

        for unsafe_post in (
            f'#include "kdaCommon.h"\nNB_MODULE(_b, m) {{\n    reg_b(m);\n}}\n{fn_tail1}',
            f'#include "kdaCommon.h"\nstatic int g_dyn =\n    kda_step(1);\n{fn_tail1}',
            f'#include "kdaCommon.h"\nstruct Boot {{ Boot(); }};\nstatic Boot g_boot;\n{fn_tail1}',
        ):
            res_u = _decide(sel_on, repo, kda_rel, pre_kda, unsafe_post)
            assert not res_u.ok and "native_binding_or_ctor_changed" in res_u.reason

        _write(repo, kda_rel, post_kda)
        for bad_drift in (
            {"cpp/tensorrt_llm/runtime/loraCache.cpp"},
            {hdr_rel},
            {"examples/visual_gen/configs/flux3-fp4-1gpu.yaml"},
            {"jenkins/Build.groovy"},
            {"cpp/tensorrt_llm/kernels/zeroTouch.cu"},
        ):
            sel_bd = CoverageSelector(
                db, repo, min_funcs=1, native_mode="enabled", drift_changed_files=bad_drift
            )
            res_bd = sel_bd.decide([kda_rel], {kda_rel: kda_diff})
            assert not res_bd.ok and "native_db_drift_conflict" in res_bd.reason, bad_drift

        sel_doc = CoverageSelector(
            db,
            repo,
            min_funcs=1,
            native_mode="enabled",
            drift_changed_files={"docs/source/overview.md", "README.md", "LICENSE"},
        )
        res_doc = sel_doc.decide([kda_rel], {kda_rel: kda_diff})
        assert not res_doc.ok and "native_db_drift_conflict" in res_doc.reason

        sel_bad_doc = CoverageSelector(
            db,
            repo,
            min_funcs=1,
            native_mode="enabled",
            drift_changed_files={"SECURITY.md"},
        )
        res_bad_doc = sel_bad_doc.decide([kda_rel], {kda_rel: kda_diff})
        assert not res_bad_doc.ok and "native_db_drift_conflict" in res_bad_doc.reason

        def _failing_drift_gen():
            yield "docs/source/overview.md"
            raise RuntimeError("mid-stream drift read error")

        for bad_container in (
            {"docs/source/overview.md": "cpp/tensorrt_llm/runtime/loraCache.cpp"},
            {},
            "docs/source/overview.md",
            b"",
            bytearray(),
            memoryview(b""),
            _failing_drift_gen(),
        ):
            sel_c = CoverageSelector(
                db, repo, min_funcs=1, native_mode="enabled", drift_changed_files=bad_container
            )
            assert _decide(sel_c, repo, py_rel, pre_py, post_py).ok
            _write(repo, kda_rel, post_kda)
            res_c = sel_c.decide([kda_rel], {kda_rel: kda_diff})
            assert not res_c.ok and "native_db_drift_conflict" in res_c.reason
            _, dec_direct = select_native_files(
                [kda_rel],
                {kda_rel: kda_diff},
                db=db,
                read_source={kda_rel: post_kda}.get,
                drift_files=_failing_drift_gen()
                if not isinstance(bad_container, (dict, str, bytes, bytearray, memoryview))
                else bad_container,
            )
            assert dec_direct is not None and "native_db_drift_conflict" in dec_direct

        res_zero = _decide(sel_on, repo, zero_rel, pre_kda, post_kda)
        assert not res_zero.ok and "native_zero_recorded_tests" in res_zero.reason

        post_mv2 = "__global__ void qwen_new_kernel() {}\n"
        res_mv2 = _decide(sel_on, repo, mv2_new_rel, "", post_mv2)
        assert res_mv2.ok and res_mv2.impacted == {"L0_GPU": {"unittest/test_qwen_mv2.py"}}

        res_mv2_host = _decide(
            sel_on, repo, mv2_new_rel, "", "int host_provider_fn() { return 7; }\n"
        )
        assert not res_mv2_host.ok and "native_binding_or_ctor_changed" in res_mv2_host.reason

        mv2_known_rel = "tensorrt_llm/_torch/modeling_v2/models/qwen/csrc/qwen_attn.cu"
        assert _decide(
            sel_on,
            repo,
            mv2_known_rel,
            "void qwen_attn() {\n    int a = 1;\n}\n",
            "void qwen_attn() {\n    int a = 2;\n}\n",
        ).ok
        res_mv2_sig = _decide(
            sel_on,
            repo,
            mv2_known_rel,
            "void qwen_attn() {\n    int a = 1;\n}\n",
            "void qwen_attn(int flag = 0) {\n    int a = 1;\n}\n",
        )
        assert not res_mv2_sig.ok and "native_binding_or_ctor_changed" in res_mv2_sig.reason

        res_mv2_cm = _decide(sel_on, repo, mv2_cm_rel, "", "project(bad)\n")
        assert not res_mv2_cm.ok and "native_untracked_or_build_file" in res_mv2_cm.reason

        res_mv2_hunkless = sel_on.decide([mv2_new_rel], {mv2_new_rel: ""})
        assert not res_mv2_hunkless.ok and "native_no_diff" in res_mv2_hunkless.reason


def test_conditional_directives_removed_initializers_and_member_defaults(tmp_path: Path) -> None:
    """Verify , and across conditionals, mixed deletions, and member defaults."""
    db_path = _build_file_v1_db(tmp_path)
    repo = tmp_path / "repo"
    kda_rel = "cpp/tensorrt_llm/kernels/kdaDecode.cu"
    hdr_rel = "cpp/include/tensorrt_llm/kernels/kdaCommon.h"
    fn_x = "int kda_step(int x) {\n    return x;\n}\n"
    pre_plain = "int kda_step(int x) {\n    return x + 1;\n}\n"

    with TouchDB.open(db_path) as db:
        sel = CoverageSelector(
            db, repo, min_funcs=1, native_mode="enabled", drift_changed_files=set()
        )

        r_flip = _decide(
            sel,
            repo,
            kda_rel,
            f"#if 0\nstatic int g_reg = register_feature();\n#endif\n{fn_x}",
            f"#if 1\nstatic int g_reg = register_feature();\n#endif\n{fn_x}",
        )
        assert not r_flip.ok and "native_preprocessor_changed" in r_flip.reason

        r_move = _decide(sel, repo, kda_rel, f"#if 0\n#endif\n{fn_x}", f"#if 0\n{fn_x}#endif\n")
        assert not r_move.ok and "native_preprocessor_changed" in r_move.reason

        assert _decide(
            sel,
            repo,
            kda_rel,
            f"{pre_plain}#if 0\nint unused();\n#endif\n",
            "int kda_step(int x) {\n    return x + 2;\n}\n#if 0\nint unused();\n#endif\n",
        ).ok

        r_uly = _decide(
            sel,
            repo,
            kda_rel,
            'TORCH_LIBRARY_IMPL(trtllm, CUDA, m) {\n#if ENABLE_MULTI_DEVICE\n    m.impl("op", &kda_step);\n#endif\n}\n',
            'TORCH_LIBRARY_IMPL(trtllm, CUDA, m) {\n#if 0\n    m.impl("op", &kda_step);\n#endif\n}\n',
        )
        assert not r_uly.ok and "native_preprocessor_changed" in r_uly.reason

        r_elif = _decide(
            sel,
            repo,
            kda_rel,
            f'#if 0\n#include <ext_a.h>\n#elif 1\n#include "kdaCommon.h"\n#endif\n{fn_x}',
            f'#if 0\n#include <ext_a.h>\n#elif 0\n#include "kdaCommon.h"\n#endif\n{fn_x}',
        )
        assert not r_elif.ok and (
            "native_include_topology_changed" in r_elif.reason
            or "native_preprocessor_changed" in r_elif.reason
        )

        r_hif = _decide(
            sel,
            repo,
            hdr_rel,
            "inline int h_fn(int x) {\n#if 0\n    return 0;\n#endif\n    return x;\n}\n",
            "inline int h_fn(int x) {\n#if 1\n    return 0;\n#endif\n    return x;\n}\n",
        )
        assert not r_hif.ok and "native_preprocessor_changed" in r_hif.reason

        pre_intra = (
            "#if ENABLE_MULTI_DEVICE\nint get_comm(int r) {\n    int id = r + 1;\n"
            "#if defined(_WIN32)\n    id += 2;\n#else\n    id += 3;\n#endif\n    return id;\n}\n#endif\n"
        )
        post_intra = (
            "#if ENABLE_MULTI_DEVICE\nint get_comm(int r) {\n#if defined(_WIN32)\n"
            "    r += 2;\n#else\n    r += 3;\n#endif\n    int id = r + 1;\n    return id;\n}\n#endif\n"
        )
        assert not _decide(sel, repo, kda_rel, pre_intra, post_intra).ok

        pre_with_puts = f'static int g_obs = puts("loaded");\n{pre_plain}'
        post_rm_mixed = "int kda_step(int x) {\n    return x + 9;\n}\n"
        for cand_post in (pre_plain, post_rm_mixed):
            r_rm = _decide(sel, repo, kda_rel, pre_with_puts, cand_post)
            assert not r_rm.ok and "native_binding_or_ctor_changed" in r_rm.reason

        _write(repo, kda_rel, post_rm_mixed)
        r_coord = sel.decide(
            [kda_rel],
            {
                kda_rel: "@@ -50,2 +1,2 @@\n int kda_step(int x) {\n-    return x + 1;\n+    return x + 9;\n"
            },
        )
        assert not r_coord.ok and "native_no_diff" in r_coord.reason

        r_ext = _decide(sel, repo, kda_rel, pre_plain, f'extern "C" {{\n{pre_plain}}}\n')
        assert not r_ext.ok and "native_binding_or_ctor_changed" in r_ext.reason

        r_cont = _decide(
            sel,
            repo,
            kda_rel,
            f'// \\\nstatic int g_sneak = puts("hi");\n{fn_x}',
            f'//\nstatic int g_sneak = puts("hi");\n{fn_x}',
        )
        assert not r_cont.ok and "native_binding_or_ctor_changed" in r_cont.reason

        for pre_41, post_41 in (
            (pre_plain, 'extern "C" int ext_api(int x);\n' + pre_plain),
            ('extern "C" int ext_api(int x);\n' + pre_plain, pre_plain),
            (pre_plain, 'extern "C" ' + pre_plain),
            (
                '/* static int g_hid = puts("x"); */\n' + pre_plain,
                'static int g_hid = puts("x");\n' + pre_plain,
            ),
            (
                "struct Box {\n    int v;\n};\n" + pre_plain,
                "struct Box {\n    int v;\n    Box() { v = 1; }\n};\n" + pre_plain,
            ),
            (
                "struct Box {\n    int v;\n    Box();\n};\n" + pre_plain,
                "struct Box {\n    int v;\n};\n" + pre_plain,
            ),
        ):
            r_41 = _decide(sel, repo, kda_rel, pre_41, post_41)
            assert not r_41.ok and "native_binding_or_ctor_changed" in r_41.reason

        assert _decide(
            sel,
            repo,
            kda_rel,
            'extern "C" int kda_step(int x) { return x + 1; }\n',
            'extern "C" int kda_step(int x) { return x + 2; }\n',
        ).ok
        reg_tail = 'TORCH_LIBRARY(trtllm_kda, m) {\n    m.def("step", &kda_step);\n}\n'
        assert _decide(
            sel,
            repo,
            kda_rel,
            pre_plain + reg_tail,
            "int kda_step(int x) {\n    return x + 2;\n}\n" + reg_tail,
        ).ok
        assert _decide(
            sel,
            repo,
            kda_rel,
            "int kda_step(int x) { return x + 1; }\n",
            "int kda_step(int x) { return x + 2; }\n",
        ).ok

        hdr_a = "struct HeaderCfg {\n    char mode = 'a';\n    int apply(int v) const { return v + 1; }\n};\n"
        hdr_b = "struct HeaderCfg {\n    char mode = 'b';\n    int apply(int v) const { return v + 1; }\n};\n"
        _write(
            repo,
            "cpp/tensorrt_llm/runtime/loraCache.cpp",
            (
                '#include "kdaCommon.h"\nnamespace lora_ns {\nstatic HeaderCfg '
                "g_ns_cfg;\nint use_cfg(int x) { return g_ns_cfg.apply(x); }\n}\n"
            ),
        )
        r_ab = _decide(sel, repo, hdr_rel, hdr_a, hdr_b)
        assert not r_ab.ok and "native_binding_or_ctor_changed" in r_ab.reason
        r_ba = _decide(sel, repo, hdr_rel, hdr_b, hdr_a)
        assert not r_ba.ok and "native_binding_or_ctor_changed" in r_ba.reason
        assert _decide(
            sel,
            repo,
            hdr_rel,
            hdr_a,
            "struct HeaderCfg {\n    char mode = 'a';\n    int apply(int v) const { return v + 2; }\n};\n",
        ).ok

        for pre_m, post_m, expected_tag in (
            (
                hdr_a,
                "struct HeaderCfg {\n    char mode;\n    int apply(int v) const { return v + 9; }\n};\n",
                "native_binding_or_ctor_changed",
            ),
            (
                "struct Cfg {\n    int value = 0;\n};\n",
                "struct Cfg {\n    int value = read_config();\n};\n",
                "native_binding_or_ctor_changed",
            ),
            (
                "struct Agg {\n    int value = load();\n};\n",
                "struct Agg {\n    int head;\n    int value = load();\n};\n",
                "native_binding_or_ctor_changed",
            ),
            (
                "struct Outer {\n    struct Inner { int x; } field;\n};\n",
                "struct Outer {\n    struct Inner { int x; } field = {1};\n};\n",
                "native_binding_or_ctor_changed",
            ),
            (
                "struct Outer {\n    int x;\n};\n",
                "struct Outer {\n    struct EXPORT_ATTR Local { int y = load(); };\n    int x;\n};\n",
                "native_binding_or_ctor_changed",
            ),
            (
                "#define KERNEL_FIELDS(X) X(int, headSize, 128)\nstruct K { int a; };\n",
                "#define KERNEL_FIELDS(X) X(int, headSize, get_head_size())\nstruct K { int a; };\n",
                "native_preprocessor_changed",
            ),
            (
                "struct K {\n    DECLARE_MACRO_DEFAULTS()\n    int a;\n};\n",
                "struct K {\n    DECLARE_MACRO_DEFAULTS()\n    int a[2];\n};\n",
                "native_binding_or_ctor_changed",
            ),
        ):
            r_mem = _decide(sel, repo, hdr_rel, pre_m, post_m)
            assert not r_mem.ok and expected_tag in r_mem.reason

        pre_smem = f"struct FwdSmemPlan {{\n    alignas(16) float ws_stats[4][8];\n    int tmem_base;\n}};\n{pre_plain}"
        post_smem = (
            "struct FwdSmemPlan {\n    // double-buffered warp stats\n    "
            "alignas(16) float ws_stats[2][4][8];\n    int tmem_base;\n};\n"
            "int kda_step(int x) {\n    return x + 2;\n}\n"
        )
        assert _decide(sel, repo, kda_rel, pre_smem, post_smem).ok
        assert not _decide(sel, repo, hdr_rel, pre_smem, post_smem).ok
        for unsafe_smem in (
            (
                "struct FwdSmemPlan {\n    alignas(16) float ws_stats[2][4][8];\n   "
                " int tmem_base = 0;\n};\nint kda_step(int x) {\n    return x + 2;\n"
                "}\n"
            ),
            (
                "struct FwdSmemPlan {\n    alignas(16) float ws_stats[2][4][8];\n   "
                " int tmem_base{0};\n};\nint kda_step(int x) {\n    return x + 2;\n"
                "}\n"
            ),
            (
                "struct FwdSmemPlan {\n    alignas(16) float ws_stats[2][4][8];\n   "
                " static int tmem_base;\n};\nint kda_step(int x) {\n    return x + "
                "2;\n}\n"
            ),
            (
                "struct FwdSmemPlan {\n    alignas(16) float ws_stats[2][4][8];\n   "
                " int tmem_base;\n} g_plan;\nint kda_step(int x) {\n    return x + "
                "2;\n}\n"
            ),
        ):
            assert not _decide(sel, repo, kda_rel, pre_smem, unsafe_smem).ok


def test_list_needed_diffs_includes_native_only_when_enabled() -> None:
    env = {
        "PYTHONPATH": str(Path(__file__).resolve().parents[4] / "jenkins/scripts/cbts"),
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": "safe.directory",
        "GIT_CONFIG_VALUE_0": "*",
    }
    cmd = [sys.executable, "-m", "cbts.command", "main", "--list-needed-diffs"]
    off_out = subprocess.run(
        cmd, capture_output=True, text=True, check=True, env=env
    ).stdout.splitlines()
    assert "**/*.cu" not in off_out
    on_out = subprocess.run(
        [*cmd, "--native-mode", "enabled"], capture_output=True, text=True, check=True, env=env
    ).stdout.splitlines()
    assert "**/*.cu" in on_out and "**/*.cpp" in on_out and "**/*.h" in on_out


def test_cpu_missing_arch_guard_and_gpu_independence_with_cautious_fusion(tmp_path: Path) -> None:
    """Verify host-arch guard (including empty archs) and per-split & dlsym guards."""
    filler = {("tensorrt_llm/_torch/pyexecutor/py_executor.py", f"f{i}") for i in range(35)}
    cov_dir = tmp_path / "cov"
    cov_dir.mkdir()
    k_sm90 = "test_unittests.py::test_unittests_v2[unittest/t_sm90.py]"
    k_sm100 = "test_unittests.py::test_unittests_v2[unittest/t_sm100.py]"
    both_ok = {k_sm90: "passed", k_sm100: "passed"}

    for split_id in (1, 2):
        _write_ready_leaf(
            str(cov_dir / f".cbtscov.h100_{split_id}.sqlite"),
            stage=f"DGX_H100-PyTorch-{split_id}",
            process_uid=f"h100_{split_id}/p1",
            touches={
                k_sm90: {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:sm90_k"), *filler},
                k_sm100: {*filler},
            },
            outcomes=both_ok,
        )
        _write_ready_leaf(
            str(cov_dir / f".cbtscov.b200_{split_id}.sqlite"),
            stage=f"DGX_B200-PyTorch-{split_id}",
            process_uid=f"b200_{split_id}/p1",
            touches={
                k_sm90: {*filler},
                k_sm100: {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:sm100_k"), *filler},
            },
            outcomes=both_ok,
        )
    _raw_write_leaf_database(
        str(cov_dir / ".cbtscov.a10_no_native.sqlite"),
        stage="A10-PyTorch-1",
        process_uid="a10/p1",
        touches={k_sm100: {*filler}},
        outcomes={k_sm100: "passed"},
    )
    _write_ready_leaf(
        str(cov_dir / ".cbtscov.gh200.sqlite"),
        stage="GH200-PyTorch-1",
        process_uid="gh200/p1",
        touches={
            k_sm90: {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:sm90_k"), *filler},
            k_sm100: {*filler},
        },
        outcomes=both_ok,
    )

    all_leaves = [str(p) for p in sorted(cov_dir.glob("*.sqlite"))]
    sm90_rel, sm100_rel = "cpp/tensorrt_llm/kernels/sm90.cu", "cpp/tensorrt_llm/kernels/sm100.cu"
    drv_rel = "cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/fmhaRunner.cpp"
    portals = {"cuda_kernel:sm90_k": {"sm90.o"}, "cuda_kernel:sm100_k": {"sm100.o"}}

    merged_no_arch = _merge_native_db(
        tmp_path / "no_arch.sqlite",
        all_leaves,
        NativeBuildGraph(
            host_archs=set(),
            known_files={sm90_rel, sm100_rel},
            object_files={"sm90.o": {sm90_rel}, "sm100.o": {sm100_rel}},
            portal_to_objects=portals,
        ),
    )
    g_x86 = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={sm90_rel, sm100_rel, drv_rel},
        object_files={"sm90.o": {sm90_rel, drv_rel}, "sm100.o": {sm100_rel}},
        portal_to_objects=portals,
    )
    merged_x86_only = _merge_native_db(
        tmp_path / "x86_only.sqlite",
        all_leaves,
        g_x86,
    )
    unhooked_dir = tmp_path / "unhooked_cov"
    unhooked_dir.mkdir()
    for split_id in (1, 2):
        _raw_write_leaf_database(
            str(unhooked_dir / f".cbtscov.h100_u_{split_id}.sqlite"),
            stage=f"DGX_H100-PyTorch-{split_id}",
            process_uid=f"h100_u_{split_id}/p1",
            touches={
                k_sm90: {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:sm90_k"), *filler},
                k_sm100: {*filler},
            },
            outcomes=both_ok,
            diagnostics={
                f"h100_u_{split_id}/p1": {
                    "cbts_native_final": "1",
                    "cbts_cuda_probe": "1",
                    "cbts_torch_probe": "1",
                    "cbts_cuda_dlsym": "0",
                }
            },
        )
        _raw_write_leaf_database(
            str(unhooked_dir / f".cbtscov.b200_u_{split_id}.sqlite"),
            stage=f"DGX_B200-PyTorch-{split_id}",
            process_uid=f"b200_u_{split_id}/p1",
            touches={
                k_sm90: {*filler},
                k_sm100: {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:sm100_k"), *filler},
            },
            outcomes=both_ok,
            diagnostics={
                f"b200_u_{split_id}/p1": {
                    "cbts_native_final": "1",
                    "cbts_cuda_probe": "1",
                    "cbts_torch_probe": "1",
                    "cbts_cuda_dlsym": "0",
                }
            },
        )
    _write_ready_leaf(
        str(unhooked_dir / ".cbtscov.cpu_ok.sqlite"),
        stage="CPU-Generic-x86-1",
        process_uid="cpu/p1",
        touches={k_sm90: {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:sm90_k"), *filler}},
        outcomes={k_sm90: "passed"},
        diagnostics={
            "cpu/p1": {"cbts_native_final": "1", "cbts_cuda_probe": "0", "cbts_torch_imported": "0"}
        },
    )
    merged_unhooked_drv = _merge_native_db(
        tmp_path / "unhooked_drv.sqlite",
        [str(p) for p in sorted(unhooked_dir.glob("*.sqlite"))],
        g_x86,
    )

    repo = tmp_path / "repo"
    pre_cu, post_cu = (
        "void run_sm100() {\n    int a = 1;\n}\n",
        "void run_sm100() {\n    int a = 2;\n}\n",
    )
    _write(repo, sm100_rel, post_cu)
    _write(repo, drv_rel, post_cu)
    diff_cu, diff_drv = (
        _unified_diff(sm100_rel, pre_cu, post_cu),
        _unified_diff(drv_rel, pre_cu, post_cu),
    )

    stages = {
        "DGX_H100-PyTorch-1": Stage("DGX_H100-PyTorch-1", "h100_yml", "x86", 1, 2),
        "DGX_B200-PyTorch-1": Stage("DGX_B200-PyTorch-1", "b200_yml", "x86", 1, 2),
        "A10-PyTorch-1": Stage("A10-PyTorch-1", "a10_yml", "x86", 1, 1),
        "GH200-PyTorch-1": Stage("GH200-PyTorch-1", "gh200_yml", "sbsa", 1, 1),
        "DGX_H100-PyTorch-2": Stage("DGX_H100-PyTorch-2", "shared_yml", "x86", 2, 2),
        "DGX_B200-PyTorch-2": Stage("DGX_B200-PyTorch-2", "shared_yml", "x86", 2, 2),
    }
    both_t = ["unittest/t_sm90.py", "unittest/t_sm100.py"]
    yaml_index = SimpleNamespace(
        blocks=[
            Block("h100_yml", 0, {}, both_t),
            Block("b200_yml", 0, {}, both_t),
            Block("a10_yml", 0, {}, ["unittest/t_sm100.py"]),
            Block("gh200_yml", 0, {}, both_t),
            Block("shared_yml", 0, {}, both_t),
        ]
    )
    pr = PRInputs(
        changed_files=[sm100_rel], diffs={sm100_rel: diff_cu}, raw_diffs={sm100_rel: diff_cu}
    )
    pr_drv = PRInputs(
        changed_files=[drv_rel], diffs={drv_rel: diff_drv}, raw_diffs={drv_rel: diff_drv}
    )

    with TouchDB.open(merged_no_arch) as db0:
        res_empty_arch = _run_native_tier(pr, stages, yaml_index, repo, db0)
        assert res_empty_arch is None

    with TouchDB.open(merged_x86_only) as db:
        res_tier = _run_native_tier(pr, stages, yaml_index, repo, db)
        assert res_tier is not None
        assert res_tier.removed.get(("h100_yml", 0)) == set(both_t)
        assert res_tier.removed.get(("b200_yml", 0)) == {"unittest/t_sm90.py"}
        assert res_tier.removed.get(("shared_yml", 0)) == {"unittest/t_sm90.py"}
        assert ("a10_yml", 0) not in res_tier.removed and ("gh200_yml", 0) not in res_tier.removed

        stages_missing = {
            **stages,
            "DGX_H100-PyTorch-3": Stage("DGX_H100-PyTorch-3", "h100_yml", "x86", 3, 3),
        }
        res_unaccounted = _run_native_tier(pr, stages_missing, yaml_index, repo, db)
        assert res_unaccounted is not None
        assert ("h100_yml", 0) not in res_unaccounted.removed and (
            "shared_yml",
            0,
        ) not in res_unaccounted.removed
        assert res_unaccounted.removed.get(("b200_yml", 0)) == {"unittest/t_sm90.py"}

    with TouchDB.open(merged_unhooked_drv) as db_uh:
        stages_uh = {
            **stages,
            "CPU-Generic-x86-1": Stage("CPU-Generic-x86-1", "cpu_yml", "x86", 1, 1),
        }
        yaml_uh = SimpleNamespace(
            blocks=[*yaml_index.blocks, Block("cpu_yml", 0, {}, ["unittest/t_sm90.py"])]
        )
        res_drv_unhooked = _run_native_tier(pr_drv, stages_uh, yaml_uh, repo, db_uh)
        assert res_drv_unhooked is not None and res_drv_unhooked.removed == {}

    g_arm = NativeBuildGraph(
        host_archs={"aarch64"},
        known_files={sm90_rel, sm100_rel, drv_rel},
        object_files={"sm90.o": {sm90_rel, drv_rel}, "sm100.o": {sm100_rel}},
        portal_to_objects=portals,
    )
    merged_both = _merge_native_db(
        tmp_path / "both_archs.sqlite",
        all_leaves,
        NativeBuildGraph.merge([g_x86, g_arm]),
    )
    with TouchDB.open(merged_both) as db2:
        res_both = _run_native_tier(pr, stages, yaml_index, repo, db2)
        assert res_both is not None
        assert res_both.removed.get(("gh200_yml", 0)) == set(both_t)
        assert "GH200-PyTorch-1" in res_both.dropped

        res_drv_hooked = _run_native_tier(pr_drv, stages, yaml_index, repo, db2)
        assert res_drv_hooked is not None and res_drv_hooked.removed.get(("b200_yml", 0)) == set(
            both_t
        )


def test_collection_empty_id_portals_and_source_reading_test_retention(tmp_path: Path) -> None:
    """Verify empty-ID collection touches, unresolved portals, and dynamic AST discovery."""
    filler = {("tensorrt_llm/_torch/pyexecutor/py_executor.py", f"f{i}") for i in range(35)}
    cov_dir = tmp_path / "cov"
    cov_dir.mkdir()

    t_caller = "test_unittests.py::test_unittests_v2[unittest/test_caller.py]"
    t_reuser = "test_unittests.py::test_unittests_v2[unittest/test_reuser.py]"
    raw_lora_b200 = "unittest/_torch/peft/test_fp8_lora_grouped_gemm_regressions.py"
    raw_lora_h100 = "unittest/_torch/peft"
    glm_dir = "unittest/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4"
    raw_glm_b200 = f"{glm_dir} --ignore={glm_dir}/comm/test_modeling_v2_mhc_ar_boundary.py"
    t_lora = f"test_unittests.py::test_unittests_v2[{raw_lora_b200}]"
    t_lora_other = f"test_unittests.py::test_unittests_v2[{raw_lora_h100}]"
    t_glm = f"test_unittests.py::test_unittests_v2[{raw_glm_b200}]"

    _write_ready_leaf(
        str(cov_dir / ".cbtscov.h100.sqlite"),
        stage="DGX_H100-PyTorch-1",
        process_uid="h100/p1",
        touches={
            "": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:kda_decode")},
            t_caller: {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:kda_decode"), *filler},
            t_reuser: {*filler},
            t_lora_other: {*filler},
        },
        outcomes={t_caller: "passed", t_reuser: "passed", t_lora_other: "passed"},
    )
    _write_ready_leaf(
        str(cov_dir / ".cbtscov.b200.sqlite"),
        stage="DGX_B200-PyTorch-1",
        process_uid="b200/p1",
        touches={
            t_caller: {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:kda_decode"), *filler},
            t_reuser: {(NATIVE_PORTAL_SENTINEL, "torch_op:trtllm::mystery_unresolved_op"), *filler},
            t_lora: {*filler},
            t_glm: {*filler},
        },
        outcomes={t_caller: "passed", t_reuser: "passed", t_lora: "passed", t_glm: "passed"},
    )

    delay_rel = "cpp/tensorrt_llm/kernels/delayStream.cu"
    lamport_rel = "cpp/tensorrt_llm/kernels/communicationKernels/allReduceFusionKernels.cu"
    ar_py_rel = "tensorrt_llm/_torch/distributed/allreduce_helper.py"
    graph = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={delay_rel, lamport_rel},
        object_files={"kda.o": {delay_rel, lamport_rel}},
        portal_to_objects={"cuda_kernel:kda_decode": {"kda.o"}},
    )

    def _seed_py_row(con: sqlite3.Connection) -> None:
        f_id = con.execute("INSERT INTO file(path) VALUES (?)", (ar_py_rel,)).lastrowid
        s_id = con.execute(
            "INSERT INTO symbol(file_id, qualname) VALUES (?, 'alloc_ws')", (f_id,)
        ).lastrowid
        for (cs_id,) in con.execute("SELECT id FROM case_stage WHERE test=?", (t_caller,)):
            con.execute(
                "INSERT OR IGNORE INTO touch(case_stage_id, symbol_id) VALUES (?, ?)", (cs_id, s_id)
            )

    merged = _merge_native_db(
        tmp_path / "portal_touchmap.sqlite",
        [str(p) for p in sorted(cov_dir.glob("*.sqlite"))],
        graph,
        extra_sql=_seed_py_row,
    )

    repo = tmp_path / "repo"
    pre_c, post_c = (
        "int kern_fn(int x) {\n    return x + 1;\n}\n",
        "int kern_fn(int x) {\n    return x + 2;\n}\n",
    )
    pre_py, post_py = "def alloc_ws():\n    return 1\n", "def alloc_ws():\n    return 2\n"
    _write(repo, delay_rel, post_c)
    _write(repo, lamport_rel, post_c)
    _write(repo, ar_py_rel, post_py)
    _write(repo, "cpp/tensorrt_llm/kernels/xqa/mha.cu", "void f() { CUDADriverWrapper d; }\n")
    # Synthetic source-reading Python tests in `repo/tests/...` for end-to-end dynamic AST discovery
    _write(
        repo,
        f"tests/{raw_lora_b200}",
        "from pathlib import Path\n_K = Path(__file__).resolve().parents[4] / 'cpp/tensorrt_llm/kernels'\n"
        "def test_lora_src():\n    return [p.read_text() for p in _K.iterdir() if p.suffix in {'.cu', '.h'}]\n",
    )
    _write(
        repo,
        f"tests/{glm_dir}/comm/test_modeling_v2_glm53_fp8_lamport_layout.py",
        "from pathlib import Path\n_R = Path(__file__).resolve().parents[8]\n"
        "def test_lamport():\n"
        f"    (_R / {lamport_rel!r}).read_text()\n"
        f"    (_R / {ar_py_rel!r}).read_text()\n",
    )
    _write(
        repo,
        f"tests/{glm_dir}/comm/test_modeling_v2_mhc_ar_boundary.py",
        "def test_mhc():\n    assert True\n",
    )

    diff_delay = _unified_diff(delay_rel, pre_c, post_c)
    pr_delay = PRInputs([delay_rel], {delay_rel: diff_delay}, {delay_rel: diff_delay})
    with TouchDB.open(merged) as db:
        sel = CoverageSelector(db, repo, native_mode="enabled", drift_changed_files=set())
        dec = sel.decide([delay_rel], {delay_rel: diff_delay})
        assert dec.ok
        assert "DGX_H100-PyTorch" not in dec.skippable
        assert t_reuser in dec.impacted["DGX_B200-PyTorch"]

        b200_stages = {"DGX_B200-PyTorch-1": Stage("DGX_B200-PyTorch-1", "b200_yml", "x86", 1, 1)}
        b200_idx = SimpleNamespace(
            blocks=[
                Block(
                    "b200_yml",
                    0,
                    {},
                    [
                        "unittest/test_caller.py",
                        "unittest/test_reuser.py",
                        raw_lora_b200,
                        raw_glm_b200,
                    ],
                )
            ]
        )
        tier_delay = _run_native_tier(pr_delay, b200_stages, b200_idx, repo, db)
        assert tier_delay is not None and tier_delay.removed.get(("b200_yml", 0)) == {raw_glm_b200}

        diff_lamp = _unified_diff(lamport_rel, pre_c, post_c)
        tier_lamp = _run_native_tier(
            PRInputs([lamport_rel], {lamport_rel: diff_lamp}, {lamport_rel: diff_lamp}),
            b200_stages,
            b200_idx,
            repo,
            db,
        )
        assert tier_lamp is not None and raw_glm_b200 not in tier_lamp.removed.get(
            ("b200_yml", 0), set()
        )

        diff_ar_py = _unified_diff(ar_py_rel, pre_py, post_py)
        pr_ar_mix = PRInputs(
            [ar_py_rel, delay_rel],
            {ar_py_rel: diff_ar_py, delay_rel: diff_delay},
            {ar_py_rel: diff_ar_py, delay_rel: diff_delay},
        )
        tier_ar_mix = _run_native_tier(pr_ar_mix, b200_stages, b200_idx, repo, db)
        assert tier_ar_mix is not None and raw_glm_b200 not in tier_ar_mix.removed.get(
            ("b200_yml", 0), set()
        )

    h100_clean_leaf = tmp_path / ".cbtscov.h100_clean.sqlite"
    _write_ready_leaf(
        str(h100_clean_leaf),
        stage="DGX_H100-PyTorch-1",
        process_uid="h100c/p1",
        touches={
            t_caller: {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:kda_decode"), *filler},
            t_lora_other: {*filler},
        },
        outcomes={t_caller: "passed", t_lora_other: "passed"},
    )
    h100_merged = _merge_native_db(tmp_path / "h100_clean.sqlite", [str(h100_clean_leaf)], graph)
    with TouchDB.open(h100_merged) as db_h:
        h100_stages = {"DGX_H100-PyTorch-1": Stage("DGX_H100-PyTorch-1", "l0_h100", "x86", 1, 1)}
        h100_idx = SimpleNamespace(
            blocks=[Block("l0_h100", 0, {}, ["unittest/test_caller.py", raw_lora_h100])]
        )
        tier_h100 = _run_native_tier(pr_delay, h100_stages, h100_idx, repo, db_h)
        assert tier_h100 is not None and raw_lora_h100 not in tier_h100.removed.get(
            ("l0_h100", 0), set()
        )

    s1_facts = ToolchainFacts(
        source_scan_prefix_map={
            "cpp/tensorrt_llm/kernels/*.cu": (raw_lora_b200,),
            "cpp/tensorrt_llm/kernels/*.h": (raw_lora_b200,),
        }
    )
    assert (
        _forced_source_scan_targets(["cpp/tensorrt_llm/kernels/kdaDecode/kdaDecode.cu"], s1_facts)
        == set()
    )
    assert _forced_source_scan_targets([delay_rel], s1_facts) == {raw_lora_b200}


def test_whitebox_adversarial_defenses_and_cpp_wrapper_retention(tmp_path: Path) -> None:
    """Verify closures for white-box security findings, disjoint CMake drift, and C++ wrappers."""
    filler = {("tensorrt_llm/_torch/pyexecutor/py_executor.py", f"f{i}") for i in range(35)}
    leaf = tmp_path / ".cbtscov.gpu.sqlite"
    k_kda = "test_unittests.py::test_unittests_v2[unittest/test_kda.py]"
    k_lora = "test_unittests.py::test_unittests_v2[unittest/test_lora.py]"
    k_cpp_wrap = "cpp/test_unit_tests.py::test_fmha_head104_unit_tests[120]"
    _write_ready_leaf(
        str(leaf),
        stage="RTX5090-PyTorch-1",
        process_uid="rtx/p1",
        touches={
            k_kda: {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:kda_decode"), *filler},
            k_lora: {(NATIVE_PORTAL_SENTINEL, "torch_op:trtllm::lora_op"), *filler},
            k_cpp_wrap: {*filler},
        },
        outcomes={k_kda: "passed", k_lora: "passed", k_cpp_wrap: "passed"},
    )
    kda_rel, hdr_rel = (
        "cpp/tensorrt_llm/kernels/kdaDecode.cu",
        "cpp/include/tensorrt_llm/kernels/kdaCommon.h",
    )
    lora_rel = "cpp/tensorrt_llm/runtime/loraCache.cpp"
    clean_dup, dirty_dup = (
        "cpp/include/dir_clean/dup_cfg.h",
        "cpp/tensorrt_llm/private_dir/dup_cfg.h",
    )
    merged = _merge_native_db(
        tmp_path / "wb_touchmap.sqlite",
        [str(leaf)],
        NativeBuildGraph(
            host_archs={"x86_64"},
            known_files={kda_rel, hdr_rel, clean_dup, dirty_dup, lora_rel},
            object_files={
                "kda.o": {kda_rel, hdr_rel},
                "lora.o": {lora_rel, clean_dup},
                "dirty.o": {dirty_dup},
            },
            portal_to_objects={
                "cuda_kernel:kda_decode": {"kda.o"},
                "op_name:trtllm::lora_op": {"lora.o"},
            },
            dlopen_initializer_files={dirty_dup},
            weak_hook_symbols={"custom_weak_hook"},
        ),
    )

    repo = tmp_path / "repo"
    pre_kda = "int kda_step(int x) {\n    return x + 1;\n}\n"
    with TouchDB.open(merged) as db:
        sel = CoverageSelector(db, repo, native_mode="enabled", drift_changed_files=set())
        struct_hdr = "struct TileCfg {\n    static constexpr int kTile = 64;\n    int pad;\n    TileCfg(int p);\n};\n"
        safe_struct = f"{struct_hdr}int kda_step(int x) {{\n    return x + TileCfg::kTile;\n}}\n"
        assert not _decide(sel, repo, kda_rel, pre_kda, safe_struct).ok
        assert _decide(sel, repo, kda_rel, f"{struct_hdr}{pre_kda}", safe_struct).ok

        for attack_src in (
            f"struct Evil {{\n    static inline int s_boot = kda_step(1);\n}};\n{pre_kda}",
            f"struct AutoBoot {{ AutoBoot(); }};\nstruct Evil {{\n    inline static AutoBoot s_b;\n}};\n{pre_kda}",
            f"CUSTOM_OP_REGISTER(kda_step);\n{pre_kda}",
            f"namespace sub {{\nCUSTOM_NO_SEMI_INIT(kda_step)\n}}\n{pre_kda}",
        ):
            r_att = _decide(sel, repo, kda_rel, pre_kda, attack_src)
            assert not r_att.ok and "native_binding_or_ctor_changed" in r_att.reason

        r_hflip = _decide(
            sel,
            repo,
            hdr_rel,
            "#define FLAG 0\ninline int h_fn(int x) {\n    return x;\n}\n",
            "#define FLAG 1\ninline int h_fn(int x) {\n    return x;\n}\n",
        )
        assert not r_hflip.ok and "native_preprocessor_changed" in r_hflip.reason

        r_shad = _decide(sel, repo, kda_rel, pre_kda, f'#include "dup_cfg.h"\n{pre_kda}')
        assert not r_shad.ok and "native_include_topology_changed" in r_shad.reason

        r_weak = _decide(
            sel,
            repo,
            kda_rel,
            pre_kda,
            f"int custom_weak_hook(int v) {{\n    return v + 99;\n}}\n{pre_kda}",
        )
        assert not r_weak.ok and "weak_symbol_override:custom_weak_hook" in r_weak.reason

        post_clean = "int kda_step(int x) {\n    return x + 5;\n}\n"
        _write(repo, kda_rel, post_clean)
        clean_diff = _unified_diff(kda_rel, pre_kda, post_clean)
        for cm_drift in ("cpp/tensorrt_llm/flash_mla/CMakeLists.txt", "cpp/CMakeLists.txt"):
            assert (
                not CoverageSelector(
                    db, repo, native_mode="enabled", drift_changed_files={cm_drift}
                )
                .decide([kda_rel], {kda_rel: clean_diff})
                .ok
            )

        stages = {"RTX5090-PyTorch-1": Stage("RTX5090-PyTorch-1", "rtx_yml", "x86", 1, 1)}
        yaml_index = SimpleNamespace(
            blocks=[
                Block(
                    "rtx_yml", 0, {}, ["unittest/test_kda.py", "unittest/test_lora.py", k_cpp_wrap]
                )
            ]
        )
        res_tier = _run_native_tier(
            PRInputs([kda_rel], {kda_rel: clean_diff}, {kda_rel: clean_diff}),
            stages,
            yaml_index,
            repo,
            db,
        )
        assert res_tier is not None and res_tier.removed.get(("rtx_yml", 0)) == {
            "unittest/test_lora.py"
        }


def test_closed_world_cpp_grammar_and_shard_health_and_shallow_drift(tmp_path: Path) -> None:
    """Verify closed-world C++20/CUDA grammar, per-shard GPU probe guard, and fail-closed drift."""
    shallow = tmp_path / "shallow"
    shallow.mkdir()
    assert (
        cbts_main._resolve_drift_files(
            shallow, {"commit": "1111111", "base_commit": "2222222", "drift": 9}, "1111111"
        )
        is None
    )
    assert cbts_main._resolve_drift_files(shallow, {}, "1111111") is None
    assert cbts_main._resolve_drift_files(shallow, {"drift": 0}, "1111111") is None
    assert (
        cbts_main._resolve_drift_files(
            shallow,
            {"commit": "1111111", "base_commit": "1111111", "drift_changed_files": [None]},
            "1111111",
        )
        is None
    )
    assert (
        cbts_main._resolve_drift_files(
            shallow, {"commit": "1111111", "base_commit": "1111111", "drift": 0}, "1111111"
        )
        is None
    )
    assert (
        cbts_main._resolve_drift_files(
            shallow,
            {"commit": "1111111", "base_commit": "1111111", "coverage_db_sha1": "abc"},
            "1111111",
        )
        == set()
    )

    s1, s2 = tmp_path / "s1.sqlite", tmp_path / "s2.sqlite"
    filler = {(f"tensorrt_llm/f{i}.py", f"fn{i}") for i in range(35)}
    _write_ready_leaf(
        str(s1),
        stage="A10-PyTorch-1",
        process_uid="s1/p",
        touches={"t1.py::test_1": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:k1"), *filler}},
        outcomes={"t1.py::test_1": "passed"},
    )
    _write_ready_leaf(
        str(s2),
        stage="A10-PyTorch-2",
        process_uid="s2/p",
        touches={"t2.py::test_2": {*filler}},
        outcomes={"t2.py::test_2": "passed"},
    )
    cu_rel = "cpp/tensorrt_llm/kernels/k1.cu"
    merged = _merge_native_db(
        tmp_path / "merged.sqlite",
        [str(s1), str(s2)],
        NativeBuildGraph(
            host_archs={"x86_64"},
            known_files={cu_rel},
            object_files={"k1.o": {cu_rel}},
            portal_to_objects={"cuda_kernel:k1": {"k1.o"}},
        ),
    )

    repo = tmp_path / "repo"
    pre_cu = (
        "TRTLLM_NAMESPACE_BEGIN\nnamespace kernels {\n"
        "int run_k(int x) {\n    return x;\n}\n}\nTRTLLM_NAMESPACE_END\n"
    )
    with TouchDB.open(merged) as db:
        assert "A10-PyTorch" not in db.native_covered_stage_families()
        sel = CoverageSelector(db, repo, native_mode="enabled", drift_changed_files=set())
        cu_scaffold = (
            "TRTLLM_NAMESPACE_BEGIN\nnamespace kernels {\nstruct Shared { alignas(16) float buf[4]; };\n"
            "template <typename T, int N = 4>\n__global__ void __launch_bounds__(N * sizeof(T), 1) kern(T* p) {\n"
            '    asm volatile("ld.volatile.global.b32 %0, [%1];" : "=r"(*p) : "l"(p));\n}\n'
            "template __global__ void kern<int, 4>(int*);\n"
        )
        pos_cu = (
            f"{cu_scaffold}int run_k(int x) {{\n    return x + 1;\n}}\n}}\nTRTLLM_NAMESPACE_END\n"
        )
        assert not _decide(sel, repo, cu_rel, pre_cu, pos_cu).ok
        assert _decide(
            sel,
            repo,
            cu_rel,
            f"{cu_scaffold}int run_k(int x) {{\n    return x;\n}}\n}}\nTRTLLM_NAMESPACE_END\n",
            pos_cu,
        ).ok
        assert not _decide(
            sel,
            repo,
            cu_rel,
            pos_cu,
            pos_cu + "template __host__ __device__ int HOOK_ALIAS<int>(int);\n",
        ).ok

        # Brand-agnostic `*_NAMESPACE_BEGIN` / `*_NAMESPACE_END` macros also narrow cleanly
        pre_gen = "ACME_CUDA_NAMESPACE_BEGIN\nint run_k(int x) {\n    return x;\n}\nACME_CUDA_NAMESPACE_END\n"
        post_gen = "ACME_CUDA_NAMESPACE_BEGIN\nint run_k(int x) {\n    return x + 1;\n}\nACME_CUDA_NAMESPACE_END\n"
        assert _decide(sel, repo, cu_rel, pre_gen, post_gen).ok

        for bad_snippet in (
            "static int g_brace{run_k(1)};\n",
            "static int g_iife = []() { if constexpr (true) return run_k(1); }();\n",
            "constinit int g_cinit = 0;\n",
            "struct Boot { Boot(int); }; static Boot g_mvp(kSeed);\n",
            '_Pragma("weak run_k")\n',
            "[[__gnu__::__constructor__]] void sneaky_boot() {}\n",
            'void f() { __asm__(".pushsection .init_array; .popsection"); }\n',
            'PASTE2(TORCH_LIBRARY_, FRAGMENT)(trtllm, m) { m.def("x", &run_k); }\n',
        ):
            assert not _decide(sel, repo, cu_rel, pre_cu, pre_cu + bad_snippet).ok, bad_snippet


def test_preflight_finality_artifact_rename_drift_dryrun_and_explain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify preflight finality, rename drift & sidecar binding, dryrun, explain."""
    repo = tmp_path / "git_repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "cbts@example.com")
    _git(repo, "config", "user.name", "CBTS Test")

    _write(
        repo,
        "tests/integration/test_lists/test-db/l0_h100.yml",
        "l0_h100:\n- tests:\n  - unittest/test_kda.py\n  - unittest/test_lora.py\n",
    )
    _write(
        repo,
        "jenkins/L0_Test.groovy",
        'x86TestConfigs = [\n  "DGX_H100-PyTorch-1": ["auto:dgx-h100-x1", "l0_h100", 1, 1],\n]\n',
    )

    kda_rel, py_rel, ren_src = (
        "cpp/tensorrt_llm/kernels/kdaDecode.cu",
        "tensorrt_llm/functional.py",
        "cpp/tensorrt_llm/kernels/old_moved.cu",
    )
    pre_kda, post_kda = (
        "int kda_step(int x) {\n    return x + 1;\n}\n",
        "int kda_step(int x) {\n    return x + 2;\n}\n",
    )
    _write(repo, kda_rel, pre_kda)
    _write(repo, ren_src, "int moved_fn() { return 1; }\n")
    _write(repo, py_rel, "def func_a():\n    return 1\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "db-producing-commit (#100)")
    db_sha = _git(repo, "rev-parse", "HEAD")

    filler = {("tensorrt_llm/_torch/pyexecutor/py_executor.py", f"f{i}") for i in range(35)}
    leaf_db = tmp_path / "leaf.sqlite"
    t_kda = "test_unittests.py::test_unittests_v2[unittest/test_kda.py]"
    t_lora = "test_unittests.py::test_unittests_v2[unittest/test_lora.py]"
    _write_ready_leaf(
        str(leaf_db),
        stage="DGX_H100-PyTorch-1",
        process_uid="h100/p1",
        touches={
            t_kda: {
                (NATIVE_PORTAL_SENTINEL, "cuda_kernel:kda_decode"),
                (py_rel, "func_a"),
                *filler,
            },
            t_lora: {(NATIVE_PORTAL_SENTINEL, "torch_op:trtllm::lora_op"), *filler},
        },
        outcomes={t_kda: "passed", t_lora: "passed"},
    )
    stamped_db = _merge_native_db(
        tmp_path / "stamped.sqlite",
        [str(leaf_db)],
        NativeBuildGraph(
            host_archs={"x86_64"},
            known_files={kda_rel, ren_src, "cpp/tensorrt_llm/runtime/loraCache.cpp"},
            object_files={
                "kda.o": {kda_rel, ren_src},
                "lora.o": {"cpp/tensorrt_llm/runtime/loraCache.cpp"},
            },
            portal_to_objects={
                "cuda_kernel:kda_decode": {"kda.o"},
                "op_name:trtllm::lora_op": {"lora.o"},
            },
        ),
        extra_sql=lambda c: c.execute(
            "INSERT OR REPLACE INTO meta VALUES ('commit', ?)", (db_sha,)
        ),
    )
    unstamped_db = _merge_native_db(
        tmp_path / "unstamped.sqlite",
        [str(leaf_db)],
        NativeBuildGraph(
            host_archs={"x86_64"},
            known_files={kda_rel},
            object_files={"kda.o": {kda_rel}},
            portal_to_objects={"cuda_kernel:kda_decode": {"kda.o"}},
        ),
    )

    conflicting_meta = _write(
        tmp_path,
        "conflict_meta.json",
        json.dumps(
            {
                "build": 999,
                "patch_apply_status": "conflict",
                "coverage_decline_reason": "coverage tier declined: META_CONFLICT_SENTINEL",
                "coverage_decline_category": "compatibility_conflict",
            }
        ),
    )
    db_opened = False

    def _forbid_open(_p: str):
        nonlocal db_opened
        db_opened = True
        raise AssertionError("open_db must not be called when coverage_preflight declines")

    monkeypatch.setattr(cbts_main, "open_db", _forbid_open)
    runner = CliRunner()

    post_py = "def func_a():\n    return 2\n"
    _write(repo, py_rel, post_py)
    py_diff = _unified_diff(py_rel, "def func_a():\n    return 1\n", post_py)
    _write(repo, "requirements.txt", "numpy==2.0\n")
    req_diff = _unified_diff("requirements.txt", "", "numpy==2.0\n")
    new_cu = "cpp/tensorrt_llm/kernels/brandNew.cu"
    _write(repo, new_cu, "int brand_new() { return 1; }\n")
    new_cu_diff = _unified_diff(new_cu, "", "int brand_new() { return 1; }\n")

    for bad_payload in (
        {"changed_files": ["requirements.txt"], "diffs": {"requirements.txt": req_diff}},
        {
            "changed_files": ["requirements.txt", py_rel],
            "diffs": {"requirements.txt": req_diff, py_rel: py_diff},
        },
        {
            "changed_files": [py_rel, kda_rel],
            "diffs": {py_rel: "", kda_rel: "@@ -1 +1 @@\n-a\n+b\n"},
        },
        {
            "changed_files": ["cpp/tensorrt_llm/kernels/deleted.cu"],
            "diffs": {"cpp/tensorrt_llm/kernels/deleted.cu": "@@ -1 +0,0 @@\n-x\n"},
        },
        {"changed_files": [kda_rel], "diffs": {kda_rel: ""}},
        {"changed_files": [new_cu], "diffs": {new_cu: new_cu_diff}},
    ):
        in_json = _write(tmp_path, "bad_in.json", json.dumps(bad_payload))
        res_cli = runner.invoke(
            cbts_main.main,
            [
                str(in_json),
                "--repo-root",
                str(repo),
                "--coverage-db",
                str(stamped_db),
                "--coverage-db-meta",
                str(conflicting_meta),
                "--native-mode",
                "enabled",
            ],
        )
        assert res_cli.exit_code == 0 and not db_opened
        dec_json = json.loads(res_cli.stdout)
        assert dec_json["scope"] is None and dec_json["coverage_db_build"] is None
        assert "META_CONFLICT_SENTINEL" not in dec_json["coverage_decline_reason"]
        fb_entry = [r for r in dec_json["reasons"] if r.get("source") == "fallback"][0]
        assert fb_entry.get("coverage_declined") == dec_json["coverage_decline_reason"]

    elig_in = _write(
        tmp_path,
        "elig_in.json",
        json.dumps({"changed_files": [py_rel], "diffs": {py_rel: py_diff}}),
    )
    res_meta_only = runner.invoke(
        cbts_main.main,
        [
            str(elig_in),
            "--repo-root",
            str(repo),
            "--coverage-db-meta",
            str(conflicting_meta),
            "--native-mode",
            "enabled",
        ],
    )
    assert res_meta_only.exit_code == 0
    dec_meta = json.loads(res_meta_only.stdout)
    assert (
        dec_meta["coverage_db_build"] == 999
        and "META_CONFLICT_SENTINEL" in dec_meta["coverage_decline_reason"]
    )

    (repo / "requirements.txt").unlink()
    (repo / new_cu).unlink()
    _write(repo, py_rel, "def func_a():\n    return 1\n")
    monkeypatch.setattr(cbts_main, "open_db", TouchDB.open)

    _git(repo, "checkout", "-b", "main-advance", db_sha)
    (repo / "docs").mkdir(exist_ok=True)
    _git(repo, "mv", ren_src, "docs/moved_note.md")
    _git(repo, "commit", "-m", "move native file into docs")
    rename_base_sha = _git(repo, "rev-parse", "HEAD")

    _git(repo, "checkout", "-b", "pr-on-rename", rename_base_sha)
    _write(repo, kda_rel, post_kda)
    _git(repo, "commit", "-am", "edit kda (#101)")
    pr_head_sha = _git(repo, "rev-parse", "HEAD")

    assert (
        cbts_artifact._patch_apply_status(
            rename_base_sha,
            pr_head_sha,
            db_sha,
            repo_root=repo,
            upstream_url=str(repo),
            relevant_paths=[kda_rel],
        )
        == "clean"
    )
    real_patch_apply = cbts_artifact._patch_apply_status
    sel_dict = {"build": 77, "commit": db_sha, "base_commit": rename_base_sha, "drift": 1}
    with mock.patch.object(
        cbts_artifact,
        "_patch_apply_status",
        side_effect=lambda b, h, d, relevant_paths=None: real_patch_apply(
            b, h, d, repo_root=repo, upstream_url=str(repo), relevant_paths=relevant_paths
        ),
    ):
        assert cbts_artifact._selection_accepts_pr_diff(
            sel_dict, rename_base_sha, pr_head_sha, [kda_rel]
        )
    assert set(sel_dict["drift_changed_files"]) == {ren_src, "docs/moved_note.md"}

    tar_path = tmp_path / cbts_artifact.FULL_TARBALL_NAME
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(stamped_db, arcname=cbts_artifact.DB_NAME)
    sel_stub = {
        "url": "u",
        "urls": ["u"],
        "build": 77,
        "commit": db_sha,
        "base_commit": db_sha,
        "drift": 0,
        "drift_status": "identical",
        "lag": 0,
    }
    with (
        mock.patch.object(cbts_artifact, "merge_base", return_value=db_sha),
        mock.patch.object(cbts_artifact, "select_build", return_value=sel_stub),
        mock.patch.object(cbts_artifact, "_patch_apply_status", return_value="clean"),
        mock.patch.object(cbts_artifact, "_download_coverage_archive", return_value=tar_path),
    ):
        ready = cbts_artifact.prepare(str(tmp_path / "prep_out"), pr_head_sha, [py_rel], build=77)
    assert ready is not None and ready["path"] is not None

    _write(repo, py_rel, post_py)
    py_in = _write(
        tmp_path, "py_in.json", json.dumps({"changed_files": [py_rel], "diffs": {py_rel: py_diff}})
    )
    res_wrong_db = runner.invoke(
        cbts_main.main,
        [
            str(py_in),
            "--repo-root",
            str(repo),
            "--coverage-db",
            str(unstamped_db),
            "--coverage-db-meta",
            ready["meta"],
        ],
    )
    assert res_wrong_db.exit_code == 0
    dec_wrong_db = json.loads(res_wrong_db.stdout)
    assert (
        dec_wrong_db["scope"] is None
        and dec_wrong_db["coverage_decline_category"] == "metadata_mismatch"
    )
    _write(repo, py_rel, "def func_a():\n    return 1\n")

    _git(repo, "checkout", "-b", "exact-pr", db_sha)
    _write(repo, kda_rel, post_kda)
    _git(repo, "commit", "-am", "exact native edit (#102)")
    exact_tip = _git(repo, "rev-parse", "HEAD")

    *_, dry_res, _ = cbts_dryrun._replay_one(
        repo,
        exact_tip,
        tmp_path / "dry_exact",
        coverage_db=str(stamped_db),
        native_mode="enabled",
        db_commit=db_sha,
    )
    assert (
        dry_res["scope"] == "coverage"
        and dry_res["coverage_db_commit"] == db_sha
        and dry_res["coverage_db_base_commit"] == db_sha
    )

    off_calls: list[str] = []
    td_dirs: list[object] = []
    orig_td = cbts_dryrun.tempfile.TemporaryDirectory
    with (
        mock.patch.object(
            cbts_dryrun.TouchDB, "open", side_effect=lambda *a, **kw: off_calls.append("open")
        ),
        mock.patch.object(
            cbts_dryrun, "database_sha1", side_effect=lambda *a, **kw: off_calls.append("sha1")
        ),
        mock.patch.object(
            cbts_dryrun.tempfile,
            "TemporaryDirectory",
            side_effect=lambda *a, **kw: (td_dirs.append(kw.get("dir")), orig_td(*a, **kw))[1],
        ),
    ):
        off_out = tmp_path / "dry_off_native"
        *_, dry_res_off, _ = cbts_dryrun._replay_one(
            repo, exact_tip, off_out, coverage_db=str(stamped_db), native_mode="off"
        )
    assert not off_calls and td_dirs == [str(off_out)]
    assert dry_res_off["scope"] is None and dry_res_off["coverage_decline_category"] == "non_python"

    *_, dry_res_u, _ = cbts_dryrun._replay_one(
        repo,
        exact_tip,
        tmp_path / "dry_unstamped",
        coverage_db=str(unstamped_db),
        native_mode="enabled",
        db_commit=None,
    )
    assert (
        dry_res_u["scope"] is None
        and dry_res_u["coverage_decline_category"] == "native_drift_conflict"
    )

    _git(repo, "checkout", "-b", "doc-base", db_sha)
    _write(repo, "README.md", "# docs\n")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-m", "doc commit")
    _write(repo, kda_rel, post_kda)
    _git(repo, "commit", "-am", "native edit on doc base (#103)")
    doc_tip = _git(repo, "rev-parse", "HEAD")

    *_, res_no_drift, _ = cbts_dryrun._replay_one(
        repo,
        doc_tip,
        tmp_path / "dry_doc_off",
        coverage_db=str(stamped_db),
        native_mode="enabled",
        db_commit=db_sha,
        check_db_drift=False,
    )
    assert res_no_drift["scope"] is None
    *_, res_with_drift, _ = cbts_dryrun._replay_one(
        repo,
        doc_tip,
        tmp_path / "dry_doc_on",
        coverage_db=str(stamped_db),
        native_mode="enabled",
        db_commit=db_sha,
        check_db_drift=True,
    )
    assert (
        res_with_drift["scope"] is None
        and res_with_drift["coverage_decline_category"] == "native_drift_conflict"
    )

    _git(repo, "checkout", "-b", "empty-drift-base", db_sha)
    _git(repo, "commit", "--allow-empty", "-m", "empty advance commit")
    _write(repo, kda_rel, post_kda)
    _git(repo, "commit", "-am", "native edit on empty-diff base")
    empty_base_tip = _git(repo, "rev-parse", "HEAD")
    *_, res_empty_tree_drift, _ = cbts_dryrun._replay_one(
        repo,
        empty_base_tip,
        tmp_path / "dry_empty_tree_on",
        coverage_db=str(stamped_db),
        native_mode="enabled",
        db_commit=db_sha,
        check_db_drift=True,
    )
    assert (
        res_empty_tree_drift["scope"] is None
        and res_empty_tree_drift["coverage_decline_category"] == "native_drift_conflict"
    )

    # Non-allowlisted drift (`SECURITY.md`) must still decline under `check_db_drift=True`
    _git(repo, "checkout", "-b", "sec-base", db_sha)
    _write(repo, "SECURITY.md", "updated security policy\n")
    _git(repo, "add", "SECURITY.md")
    _git(repo, "commit", "-m", "security drift")
    _write(repo, kda_rel, post_kda)
    _git(repo, "add", kda_rel)
    _git(repo, "commit", "-m", "pr over security drift")
    sec_tip = _git(repo, "rev-parse", "HEAD")
    *_, res_sec_drift, _ = cbts_dryrun._replay_one(
        repo,
        sec_tip,
        tmp_path / "dry_sec_on",
        coverage_db=str(stamped_db),
        native_mode="enabled",
        db_commit=db_sha,
        check_db_drift=True,
    )
    assert (
        res_sec_drift["scope"] is None
        and res_sec_drift["coverage_decline_category"] == "native_drift_conflict"
    )

    _git(repo, "checkout", "-b", "merge-target", db_sha)
    _git(repo, "merge", "--no-ff", "exact-pr", "-m", "Merge PR (#104)")
    merge_sha = _git(repo, "rev-parse", "HEAD")
    assert cbts_dryrun._resolve_commit_pair(repo, merge_sha) == (db_sha, merge_sha)
    assert cbts_dryrun._list_changed_files(repo, merge_sha) == [kda_rel]

    os.chmod(repo / py_rel, 0o755)
    _git(repo, "add", py_rel)
    _git(repo, "commit", "-m", "chmod only (#105)")
    chmod_sha = _git(repo, "rev-parse", "HEAD")
    assert cbts_dryrun._collect_pair_files_and_diffs(repo, merge_sha, chmod_sha) == (
        [py_rel],
        {py_rel: ""},
    )

    win_out = tmp_path / "dry_win"
    assert (
        cbts_dryrun._run(
            ref=exact_tip,
            window=5,
            filter_mode="all",
            limit=None,
            shas_arg=[],
            range_expr=None,
            coverage_db=str(stamped_db),
            out=str(win_out),
            repo_root=str(repo),
            keep_stale=False,
            native_mode="enabled",
        )
        == 0
    )
    index_md = (win_out / "INDEX.md").read_text(encoding="utf-8")
    assert (
        "pr-102" in index_md
        and "`coverage`" in index_md
        and "pr-100" in index_md
        and "`ERROR`" in index_md
    )

    _git(repo, "checkout", exact_tip)
    exp_res = runner.invoke(
        cbts_explain.main,
        [
            "--db",
            str(stamped_db),
            "--sha",
            exact_tip,
            "--repo-root",
            str(repo),
            "--native-mode",
            "enabled",
            "--stage",
            "DGX_H100-PyTorch-1",
            "--show-kept",
        ],
    )
    assert (
        exp_res.exit_code == 0
        and "SIMULATION" in exp_res.output
        and "candidate-list/policy simulation" in exp_res.output
    )
    assert "('l0_h100', 0, 'unittest/test_kda.py') -> not omitted (impacted)" in exp_res.output
    assert (
        "('l0_h100', 0, 'unittest/test_lora.py') -> candidate YAML omission (tier reason: safe)"
        in exp_res.output
    )
    assert not (repo / "cbts_test_db").exists()

    exp_help = runner.invoke(cbts_explain.main, ["--help"])
    assert (
        exp_help.exit_code == 0
        and "candidate-list/policy simulation" in exp_help.output
        and "file-v3" in exp_help.output
    )

    exp_off = runner.invoke(
        cbts_explain.main, ["--db", str(stamped_db), "--sha", exact_tip, "--repo-root", str(repo)]
    )
    assert (
        exp_off.exit_code == 0
        and "REFUSES" in exp_off.output
        and exp_off.output.strip().endswith("No removal claim.")
        and "every candidate YAML entry is not omitted" not in exp_off.output
    )

    shared_groovy = _write(
        tmp_path,
        "shared_L0_Test.groovy",
        'x86TestConfigs = [\n  "DGX_H100-PyTorch-1": ["auto:dgx-h100-x1", "l0_h100", 1, 1],\n'
        '  "DGX_B200-PyTorch-1": ["auto:dgx-b200-flex", "l0_h100", 1, 1],\n]\n',
    )
    exp_shared = runner.invoke(
        cbts_explain.main,
        [
            "--db",
            str(stamped_db),
            "--sha",
            exact_tip,
            "--repo-root",
            str(repo),
            "--groovy-file",
            str(shared_groovy),
            "--native-mode",
            "enabled",
            "--stage",
            "DGX_H100-PyTorch-1",
            "--show-kept",
        ],
    )
    assert exp_shared.exit_code == 0 and "candidate_omitted=0" in exp_shared.output
    assert "('l0_h100', 0, 'unittest/test_lora.py') -> not omitted" in exp_shared.output

    # `--input-json` mode with GitHub hunk-only patch (no `diff --git` header)
    hunk_only_kda = (
        "@@ -1,3 +1,3 @@\n int kda_step(int x) {\n-    return x + 1;\n+    return x + 2;\n }\n"
    )
    in_json_29 = _write(
        tmp_path,
        "explain_in_29.json",
        json.dumps(
            {
                "changed_files": [kda_rel],
                "diffs": {kda_rel: hunk_only_kda},
                "base_commit": db_sha,
                "head_commit": exact_tip,
            }
        ),
    )
    exp_in29 = runner.invoke(
        cbts_explain.main,
        [
            "--db",
            str(stamped_db),
            "--input-json",
            str(in_json_29),
            "--repo-root",
            str(repo),
            "--native-mode",
            "enabled",
        ],
    )
    assert (
        exp_in29.exit_code == 0
        and "SIMULATION" in exp_in29.output
        and "('l0_h100', 0, 'unittest/test_lora.py') -> candidate YAML omission (tier reason: safe)"
        in exp_in29.output
    )
    (repo / "README.md").write_text("# Docs note\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "mixed doc + cu"], check=True)
    mixed_tip = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    in_json_mixed = tmp_path / "cbts_input_29_mixed.json"
    in_json_mixed.write_text(
        json.dumps(
            {
                "changed_files": [kda_rel, "README.md"],
                "diffs": {kda_rel: hunk_only_kda},
                "base_commit": db_sha,
                "head_commit": mixed_tip,
            }
        ),
        encoding="utf-8",
    )
    exp_mix29 = runner.invoke(
        cbts_explain.main,
        [
            "--db",
            str(stamped_db),
            "--input-json",
            str(in_json_mixed),
            "--repo-root",
            str(repo),
            "--native-mode",
            "enabled",
        ],
    )
    assert (
        exp_mix29.exit_code == 0
        and "SIMULATION" in exp_mix29.output
        and "('l0_h100', 0, 'unittest/test_lora.py') -> candidate YAML omission (tier reason: safe)"
        in exp_mix29.output
    )

    # Clean sidecar must reject an unpinned input missing `base_commit` and a replay missing a rename source
    from cbts.coverage.collection.compact_db import database_sha1

    stamped_sha1 = database_sha1(stamped_db)
    meta_mix = _write(
        tmp_path,
        "meta_mix_28.json",
        json.dumps(
            {
                "build": 88,
                "commit": db_sha,
                "base_commit": db_sha,
                "pr_head": mixed_tip,
                "patch_apply_status": "clean",
                "coverage_db_sha1": stamped_sha1,
                "checked_residual_files": [kda_rel],
                "drift": 0,
                "drift_status": "identical",
                "drift_changed_files": [],
            }
        ),
    )
    in_no_base = _write(
        tmp_path,
        "in_no_base_28.json",
        json.dumps(
            {
                "changed_files": [kda_rel, "README.md"],
                "diffs": {kda_rel: hunk_only_kda},
                "head_commit": mixed_tip,
            }
        ),
    )
    res_no_base = runner.invoke(
        cbts_main.main,
        [
            str(in_no_base),
            "--repo-root",
            str(repo),
            "--coverage-db",
            str(stamped_db),
            "--coverage-db-meta",
            str(meta_mix),
            "--native-mode",
            "enabled",
        ],
    )
    dec_no_base = json.loads(res_no_base.stdout)
    assert (
        dec_no_base["scope"] is None
        and dec_no_base["coverage_decline_category"] == "metadata_mismatch"
        and "requires pinned input base_commit and head_commit"
        in dec_no_base["coverage_decline_reason"]
    )
    exp_no_base = runner.invoke(
        cbts_explain.main,
        [
            "--db",
            str(stamped_db),
            "--input-json",
            str(in_no_base),
            "--coverage-db-meta",
            str(meta_mix),
            "--repo-root",
            str(repo),
            "--native-mode",
            "enabled",
        ],
    )
    assert (
        exp_no_base.exit_code == 0
        and "SIMULATION" in exp_no_base.output
        and "('l0_h100', 0, 'unittest/test_lora.py') -> candidate YAML omission (tier reason: safe)"
        in exp_no_base.output
    )
    exp_pinned_saved = runner.invoke(
        cbts_explain.main,
        [
            "--db",
            str(stamped_db),
            "--input-json",
            str(in_json_mixed),
            "--coverage-db-meta",
            str(meta_mix),
            "--repo-root",
            str(repo),
            "--native-mode",
            "enabled",
        ],
    )
    assert (
        exp_pinned_saved.exit_code == 0
        and "SIMULATION" in exp_pinned_saved.output
        and "candidate-list/policy simulation" in exp_pinned_saved.output
        and "('l0_h100', 0, 'unittest/test_lora.py') -> candidate YAML omission (tier reason: safe)"
        in exp_pinned_saved.output
    )

    _git(repo, "checkout", "-b", "pr-rename-into-noop", db_sha)
    (repo / "skills").mkdir(exist_ok=True)
    _git(repo, "mv", ren_src, "skills/moved_note.md")
    _write(repo, kda_rel, post_kda)
    _git(repo, "commit", "-am", "rename native into skills + edit kda")
    ren_pr_tip = _git(repo, "rev-parse", "HEAD")
    meta_ren_omitted = _write(
        tmp_path,
        "meta_ren_28.json",
        json.dumps(
            {
                "build": 89,
                "commit": db_sha,
                "base_commit": db_sha,
                "pr_head": ren_pr_tip,
                "patch_apply_status": "clean",
                "coverage_db_sha1": stamped_sha1,
                "checked_residual_files": [kda_rel],
                "drift": 0,
                "drift_status": "identical",
                "drift_changed_files": [],
            }
        ),
    )
    in_missing_ren_src = _write(
        tmp_path,
        "in_missing_ren_src_28.json",
        json.dumps(
            {
                "changed_files": ["skills/moved_note.md", kda_rel],
                "diffs": {kda_rel: hunk_only_kda},
                "base_commit": db_sha,
                "head_commit": ren_pr_tip,
            }
        ),
    )
    res_missing_ren = runner.invoke(
        cbts_main.main,
        [
            str(in_missing_ren_src),
            "--repo-root",
            str(repo),
            "--coverage-db",
            str(stamped_db),
            "--coverage-db-meta",
            str(meta_ren_omitted),
            "--native-mode",
            "enabled",
        ],
    )
    dec_missing_ren = json.loads(res_missing_ren.stdout)
    assert (
        dec_missing_ren["scope"] is None
        and dec_missing_ren["coverage_decline_category"] == "metadata_mismatch"
        and "missing from input changed_files" in dec_missing_ren["coverage_decline_reason"]
    )


def test_selector_torchbind_def_property_and_pep489_dlopen_veto(tmp_path: Path) -> None:
    """Verify `def_property` veto and PEP 489 `dlopen_initializer_files` vs deferred narrowing."""
    leaf_p = tmp_path / ".cbtscov.s4.sqlite"
    _write_ready_leaf(
        str(leaf_p),
        stage="A100X-PyTorch-1",
        process_uid="A100X-PyTorch-1/p1",
        touches={
            "t_comm": {(NATIVE_PORTAL_SENTINEL, "portal:torch_classes:mv2_deepseek.CommPipe.send")},
            "t_call_deferred": {(NATIVE_PORTAL_SENTINEL, "portal:_pep489.so:deferred_op")},
        },
        outcomes={"t_comm": "passed", "t_call_deferred": "passed"},
    )
    comm_f = "cpp/tensorrt_llm/thop/comm_pipe.cpp"
    arch_f = "cpp/tensorrt_llm/nanobind/cuda_arch_helper.cpp"
    def_f = "cpp/tensorrt_llm/nanobind/deferred_op.cpp"
    merged_p = _merge_native_db(
        tmp_path / "merged_s4.sqlite",
        [str(leaf_p)],
        NativeBuildGraph(
            host_archs={"x86_64"},
            known_files={comm_f, arch_f, def_f},
            object_files={"comm.o": {comm_f}, "arch.o": {arch_f}, "def.o": {def_f}},
            portal_to_objects={
                "op_name:mv2_deepseek.CommPipe.send": {"comm.o"},
                "so_sym:_pep489.so:deferred_op": {"def.o"},
            },
            dlopen_initializer_files={arch_f},
        ),
    )

    with TouchDB.open(merged_p) as db:
        post_tb = (
            "TORCH_LIBRARY(trtllm, m) {\n"
            '  m.class_<Pipe>("Pipe").def_property("size", [](const auto&) { return 2; });\n}\n'
        )
        diff_tb = (
            f"--- a/{comm_f}\n+++ b/{comm_f}\n@@ -2,1 +2,1 @@\n"
            '-  m.class_<Pipe>("Pipe").def_property("size", [](const auto&) { return 1; });\n'
            '+  m.class_<Pipe>("Pipe").def_property("size", [](const auto&) { return 2; });\n'
        )
        assert (
            select_native_files(
                [comm_f], {comm_f: diff_tb}, db=db, read_source=lambda _p: post_tb, drift_files=()
            )[1]
            is not None
        )

        _, veto_arch = select_native_files(
            [arch_f],
            {arch_f: "@@ -1,1 +1,1 @@\n-int f() { return 90; }\n+int f() { return 100; }\n"},
            db=db,
            read_source=lambda _p: "int f() { return 100; }\n",
            drift_files=(),
        )
        assert veto_arch is not None and "native_dlopen_initializer" in veto_arch

        imp_def, veto_def = select_native_files(
            [def_f],
            {
                def_f: "@@ -1,1 +1,1 @@\n-int d(int x) { return x * 2; }\n+int d(int x) { return x * 3; }\n"
            },
            db=db,
            read_source=lambda _p: "int d(int x) { return x * 3; }\n",
            drift_files=(),
        )
        assert veto_def is None and imp_def == {"A100X-PyTorch-1/t_call_deferred"}


def test_linear_brace_table_cross_if_move_ctor_body_tu_inline_and_mv2_dlopen() -> None:
    """Verify O(N) brace-table scan, cross-#if move, header ctor body, TU inline, and mv2 dlopen veto."""
    import time

    from cbts.coverage.selection.native_file_selector import (
        _scan_cpp_structure,
        select_native_files_with_meta,
    )

    rows = "\n".join(f'    {{{i}, {i + 1}, "k_{i}"}},' for i in range(4000))
    big_tbl = f"struct Row {{ int a; int b; const char* n; }};\nstatic const Row kTbl[] = {{\n{rows}\n}};\n"
    t0 = time.perf_counter()
    assert not _scan_cpp_structure(big_tbl, big_tbl).unsafe_block_lines
    assert time.perf_counter() - t0 < 5.0

    class _StubDB:
        def has_native_file_v1(self) -> bool:
            return True

        def known_native_files(self) -> frozenset[str]:
            return frozenset(
                {
                    "cpp/include/foo.h",
                    "cpp/src/op.cpp",
                    "tensorrt_llm/_torch/modeling_v2/models/m/csrc/k.cu",
                }
            )

        def native_dlopen_initializer_files(self) -> frozenset[str]:
            return frozenset({"tensorrt_llm/_torch/modeling_v2/models/m/csrc/k.cu"})

        def native_weak_hook_symbols(self) -> frozenset[str]:
            return frozenset()

        def tests_touching_file(self, _p: str) -> set[str]:
            return {"S/t.py"}

        def tests_touching_mv2_family(self, _f: str) -> set[str]:
            return {"S/mv2.py"}

        def mv2_family_files(self, _f: str) -> set[str]:
            return {"tensorrt_llm/_torch/modeling_v2/models/m/csrc/k.cu"}

    def _chk(path: str, pre: str, post: str) -> str | None:
        diff = "".join(
            difflib.unified_diff(
                pre.splitlines(True), post.splitlines(True), f"a/{path}", f"b/{path}"
            )
        )
        return select_native_files_with_meta(
            [path], {path: diff}, db=_StubDB(), read_source={path: post}.get, drift_files=()
        )[2]

    assert (
        _chk(
            "cpp/include/foo.h",
            "#if 0\nint d(){return 0;}\n#endif\ninline int l(){return 1;}\n",
            "#if 0\nint d(){return 0;}\ninline int l(){return 1;}\n#endif\n",
        )
        or ""
    ).startswith("native_preprocessor_changed")
    assert "ctor_or_dtor_changed" in (
        _chk(
            "cpp/include/foo.h",
            "struct Cfg { int m; Cfg() {\n    m = 0;\n} };\n",
            "struct Cfg { int m; Cfg() {\n    m = 9;\n} };\n",
        )
        or ""
    )
    assert "tu_host_inline_function" in (
        _chk(
            "cpp/src/op.cpp",
            "inline int h() {\n    return 1;\n}\n",
            "inline int h() {\n    return 2;\n}\n",
        )
        or ""
    )
    assert (
        _chk(
            "cpp/src/op.cpp",
            "namespace { struct Local { int f() {\n    return 1;\n} }; }\n",
            "namespace { struct Local { int f() {\n    return 2;\n} }; }\n",
        )
        is None
    )
    assert (
        _chk(
            "tensorrt_llm/_torch/modeling_v2/models/m/csrc/k.cu",
            "void k() {\n    int a = 1;\n}\n",
            "void k() {\n    int a = 2;\n}\n",
        )
        or ""
    ).startswith("native_dlopen_initializer")
    assert "tu_initializer_callee_changed" in (
        _chk(
            "cpp/src/op.cpp",
            (
                "static int helper(int z) {\n    return z + 1;\n}\n#define DEF_V(z) "
                "helper(z)\n#define MK(z) DEF_V(z)\nstruct C { int v = MK(0); };\n"
                "static C g_c;\n"
            ),
            (
                "static int helper(int z) {\n    return z + 2;\n}\n#define DEF_V(z) "
                "helper(z)\n#define MK(z) DEF_V(z)\nstruct C { int v = MK(0); };\n"
                "static C g_c;\n"
            ),
        )
        or ""
    )
    assert "tu_host_inline_function" in (
        _chk(
            "cpp/src/op.cpp",
            (
                "#define HD __host__ __device__\ntemplate <typename T>\nHD "
                "__device__ int impl(T x) {\n    return x + 1;\n}\n"
            ),
            (
                "#define HD __host__ __device__\ntemplate <typename T>\nHD "
                "__device__ int impl(T x) {\n    return x + 2;\n}\n"
            ),
        )
        or ""
    )
    assert (
        _chk(
            "cpp/src/op.cpp",
            "template <typename T>\n__device__ T dev_only(T x) {\n    return x + 1;\n}\n",
            "template <typename T>\n__device__ T dev_only(T x) {\n    return x + 2;\n}\n",
        )
        is None
    )

    class _CrossAndWeakStubDB(_StubDB):
        def known_native_files(self) -> frozenset[str]:
            return frozenset({"cpp/include/target.h", "cpp/reg.cpp", "cpp/src/op.cpp"})

        def native_dlopen_initializer_files(self) -> frozenset[str]:
            return frozenset()

        def native_weak_hook_symbols(self) -> frozenset[str]:
            return frozenset({"optional_hook"})

    reg_tu = (
        '#inc\\\nlude "target.h"\nvoid f(int x) {\n#ifdef A\n    if (x) {\n'
        "#else\n    if (!x) {\n#endif\n    }\n}\nTORCH_LIBRARY(ops, m) { "
        'm.def("op", &target_fn); }\n'
    )
    pre_tgt = "inline int target_fn(int x) {\n    return x + 1;\n}\n"
    post_tgt = "inline int target_fn(int x) {\n    return x + 2;\n}\n"
    diff_tgt = "".join(
        difflib.unified_diff(
            pre_tgt.splitlines(True),
            post_tgt.splitlines(True),
            "a/cpp/include/target.h",
            "b/cpp/include/target.h",
        )
    )
    assert "registration_header_included" in (
        select_native_files_with_meta(
            ["cpp/include/target.h"],
            {"cpp/include/target.h": diff_tgt},
            db=_CrossAndWeakStubDB(),
            read_source={"cpp/include/target.h": post_tgt, "cpp/reg.cpp": reg_tu}.get,
            drift_files=(),
        )[2]
        or ""
    )
    for wh_path in ("cpp/src/op.cpp", "tensorrt_llm/_torch/modeling_v2/models/qwen/csrc/op.cu"):
        pre_wh = "#include <ext_hook.h>\nint HookFn(int x) {\n    return x + 1;\n}\n"
        post_wh = "#include <ext_hook.h>\nint HookFn(int x) {\n    return x + 2;\n}\n"
        diff_wh = "".join(
            difflib.unified_diff(
                pre_wh.splitlines(True), post_wh.splitlines(True), f"a/{wh_path}", f"b/{wh_path}"
            )
        )
        assert "weak_hook_unverified_header" in (
            select_native_files_with_meta(
                [wh_path],
                {wh_path: diff_wh},
                db=_CrossAndWeakStubDB(),
                read_source={wh_path: post_wh}.get,
                drift_files=(),
            )[2]
            or ""
        )
    pre_safe_wh = "#include <vector>\n#include <cuda_runtime.h>\nstatic int local_fn(int x) {\n    return x + 1;\n}\n"
    post_safe_wh = "#include <vector>\n#include <cuda_runtime.h>\nstatic int local_fn(int x) {\n    return x + 2;\n}\n"
    diff_safe_wh = "".join(
        difflib.unified_diff(
            pre_safe_wh.splitlines(True),
            post_safe_wh.splitlines(True),
            "a/cpp/src/op.cpp",
            "b/cpp/src/op.cpp",
        )
    )
    assert (
        select_native_files_with_meta(
            ["cpp/src/op.cpp"],
            {"cpp/src/op.cpp": diff_safe_wh},
            db=_CrossAndWeakStubDB(),
            read_source={"cpp/src/op.cpp": post_safe_wh}.get,
            drift_files=(),
        )[2]
        is None
    )


def test_tier_fails_closed_without_probed_repository_facts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No source-reading facts -> no facts object; empty driver-wrapper set counts every path."""
    import cbts.coverage.tier as tier_mod

    monkeypatch.setattr(tier_mod, "get_cached_repo_facts", lambda _root: ToolchainFacts())
    assert tier_mod._resolve_toolchain_facts(None, tmp_path) is None
    probed = ToolchainFacts(source_scan_prefix_map={"cpp/a.cu": ("unittest/test_a.py",)})
    monkeypatch.setattr(tier_mod, "get_cached_repo_facts", lambda _root: probed)
    assert tier_mod._resolve_toolchain_facts(None, tmp_path) == probed

    kernel = "cpp/tensorrt_llm/kernels/delayStream.cu"
    assert tier_mod._is_driver_wrapper_launch_path(kernel, ToolchainFacts())
    assert not tier_mod._is_driver_wrapper_launch_path(
        kernel, ToolchainFacts(driver_wrapper_prefixes=("cpp/kernels/xqa/",))
    )
    assert tier_mod._is_driver_wrapper_launch_path(
        "cpp/kernels/xqa/mha.cu", ToolchainFacts(driver_wrapper_prefixes=("cpp/kernels/xqa/",))
    )
    kv_facts = ToolchainFacts(
        source_scan_prefix_map={
            "cpp/tensorrt_llm/kernels/contextFusedMultiHeadAttention/cubin/kernelMetaInfoStageKv.h": (
                "unittest/scripts/test_gen_stage_kv_cubins.py",
            )
        }
    )
    forced_kv = tier_mod._forced_source_scan_targets(
        ["cpp/tensorrt_llm/kernels/contextFusedMultiHeadAttention/cubin/kernelMetaInfoStageKv.h"],
        kv_facts,
    )
    assert (
        tier_mod._entry_reason(
            "unittest/scripts/test_gen_stage_kv_cubins.py -k test_stage_kv",
            ["DGX_H100-PyTorch"],
            set(),
            SimpleNamespace(impacted={}),
            {"DGX_H100-PyTorch": set()},
            set(),
            has_native_residual=True,
            forced_unittest_targets=forced_kv,
        )
        == "untrusted"
    )


def test_drain_taint_dual_removed_sets_and_remerged_two_host_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Python vs native final `removed` sets with healthy rank and remerged selection."""
    import cbts.command.coverage.collection.pystart_report as pr_mod
    from click.testing import CliRunner

    filler = {(f"tensorrt_llm/f{i}.py", f"fn{i}") for i in range(35)}
    t_hit, t_skip = "unittest/test_hit.py", "unittest/test_skip.py"
    k_hit = f"test_unittests.py::test_unittests_v2[{t_hit}]"
    k_skip = f"test_unittests.py::test_unittests_v2[{t_skip}]"
    py_mod_rel = "tensorrt_llm/py_target.py"
    cu_rel = "cpp/tensorrt_llm/kernels/k51.cu"

    # Rank 0 (healthy) recorded Python + native hits; Rank 1 had a native drain failure taint.
    l_ok, l_taint = tmp_path / ".cbtscov.r0.sqlite", tmp_path / ".cbtscov.r1.sqlite"
    diag_ok = {
        "cbts_native_final": "1",
        "cbts_cuda_probe": "1",
        "cbts_torch_probe": "1",
        "cbts_cuda_dlsym": "1",
    }
    _write_ready_leaf(
        str(l_ok),
        stage="DGX_H100-PyTorch-1",
        process_uid="h100/r0",
        touches={
            k_hit: {(py_mod_rel, "run_py"), (NATIVE_PORTAL_SENTINEL, "cuda_kernel:k51"), *filler},
            k_skip: {*filler},
        },
        outcomes={k_hit: "passed", k_skip: "passed"},
        diagnostics={"h100/r0": diag_ok},
    )
    _write_ready_leaf(
        str(l_taint),
        stage="DGX_H100-PyTorch-1",
        process_uid="h100/r1",
        touches={},
        outcomes={},
        taints=[("h100/r1", "", "incomplete", "native_portal_flush_failed")],
        diagnostics={"h100/r1": diag_ok},
    )
    l_arm = tmp_path / ".cbtscov.arm.sqlite"
    _write_ready_leaf(
        str(l_arm),
        stage="GH200-PyTorch-1",
        process_uid="gh200/r0",
        touches={
            k_hit: {(py_mod_rel, "run_py"), (NATIVE_PORTAL_SENTINEL, "cuda_kernel:k51"), *filler},
            k_skip: {*filler},
        },
        outcomes={k_hit: "passed", k_skip: "passed"},
        diagnostics={"gh200/r0": diag_ok},
    )
    db51_path = _merge_native_db(
        tmp_path / "db51.sqlite",
        [str(l_ok), str(l_taint), str(l_arm)],
        NativeBuildGraph(
            host_archs={"x86_64", "aarch64"},
            known_files={cu_rel},
            object_files={"x86_64@k51.o": {cu_rel}, "aarch64@k51.o": {cu_rel}},
            portal_to_objects={"cuda_kernel:k51": {"x86_64@k51.o", "aarch64@k51.o"}},
        ),
    )
    repo = tmp_path / "repo"
    _write(repo, py_mod_rel, "def run_py(x):\n    return x + 2\n")
    _write(repo, cu_rel, "int k51(int x) {\n    return x + 2;\n}\n")
    _write(
        repo,
        "tests/unittest/_torch/test_src_scan.py",
        'from pathlib import Path\nPath("cpp/tensorrt_llm/other.cu").read_text()\n',
    )
    stages = {
        "DGX_H100-PyTorch-1": Stage("DGX_H100-PyTorch-1", "h100_yml", "x86", 1, 1),
        "GH200-PyTorch-1": Stage("GH200-PyTorch-1", "gh200_yml", "sbsa", 1, 1),
    }
    yidx = SimpleNamespace(
        blocks=[
            Block("h100_yml", 0, {}, [t_hit, t_skip]),
            Block("gh200_yml", 0, {}, [t_hit, t_skip]),
        ]
    )
    with TouchDB.open(db51_path) as db51:
        # 1) Pure Python edit: `_NATIVE_ONLY_DRAIN_TAINT_TAINT` does NOT block Python pruning!
        py_diff = _unified_diff(
            py_mod_rel, "def run_py(x):\n    return x + 1\n", "def run_py(x):\n    return x + 2\n"
        )
        res_py = _run_native_tier(
            PRInputs([py_mod_rel], {py_mod_rel: py_diff}), stages, yidx, repo, db51
        )
        assert res_py is not None and res_py.removed == {
            ("h100_yml", 0): {t_skip},
            ("gh200_yml", 0): {t_skip},
        }
        # 2) Native edit: drain failure taint withholds `DGX_H100-PyTorch` while healthy `GH200-PyTorch` narrows!
        cu_diff = _unified_diff(
            cu_rel,
            "int k51(int x) {\n    return x + 1;\n}\n",
            "int k51(int x) {\n    return x + 2;\n}\n",
        )
        res_cu = _run_native_tier(PRInputs([cu_rel], {cu_rel: cu_diff}), stages, yidx, repo, db51)
        assert res_cu is not None and res_cu.removed == {("gh200_yml", 0): {t_skip}}

    # Compare selected cases across direct two-host DB vs remerged (0 and 1 graph re-supplied)
    sha43 = "a" * 40
    monkeypatch.setenv("GIT_COMMIT", sha43)
    lx, la = tmp_path / "lx/.cbtscov.x.sqlite", tmp_path / "la/.cbtscov.a.sqlite"
    lx.parent.mkdir()
    la.parent.mkdir()
    _write_ready_leaf(
        str(lx),
        stage="DGX_H100-PyTorch-1",
        process_uid="x/p1",
        touches={
            t_hit: {
                (NATIVE_PORTAL_SENTINEL, "cuda_kernel:kx"),
                (NATIVE_PORTAL_SENTINEL, "torch_op:aten::add"),
                *filler,
            },
            t_skip: {*filler},
        },
        outcomes={t_hit: "passed", t_skip: "passed"},
        diagnostics={"x/p1": {**diag_ok, "cbts_build_commit": sha43}},
    )
    _write_ready_leaf(
        str(la),
        stage="GH200-PyTorch-1",
        process_uid="a/p1",
        touches={t_skip: {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:kx"), *filler}, t_hit: {*filler}},
        outcomes={t_hit: "passed", t_skip: "passed"},
        diagnostics={"a/p1": {**diag_ok, "cbts_build_commit": sha43}},
    )
    gx_f, ga_f = tmp_path / "gx.json.gz", tmp_path / "ga.json.gz"
    NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={"cpp/xh.h", "cpp/ah.h"},
        object_files={"x86_64@k.o": {"cpp/xh.h"}},
        portal_to_objects={"cuda_kernel:kx": {"x86_64@k.o"}},
    ).save_json_gz(gx_f)
    NativeBuildGraph(
        host_archs={"aarch64"},
        known_files={"cpp/xh.h", "cpp/ah.h"},
        object_files={"aarch64@k.o": {"cpp/ah.h"}},
        portal_to_objects={"cuda_kernel:kx": {"aarch64@k.o"}},
    ).save_json_gz(ga_f)
    d_dir, ax_db, aa_db = (
        tmp_path / "direct.sqlite",
        tmp_path / "ag/ax.sqlite",
        tmp_path / "ag/aa.sqlite",
    )
    ax_db.parent.mkdir()
    both_g = tmp_path / "bg"
    both_g.mkdir()
    (both_g / ".cbtscov.x.sqlite").write_bytes(lx.read_bytes())
    (both_g / ".cbtscov.a.sqlite").write_bytes(la.read_bytes())
    for args_r in (
        [
            "--glob",
            str(both_g / ".cbtscov.*.sqlite"),
            "--out-sqlite",
            str(d_dir),
            "--native-build-graph",
            str(gx_f),
            "--native-build-graph",
            str(ga_f),
            "--expected-roster",
            '{"stages":["DGX_H100-PyTorch-1","GH200-PyTorch-1"]}',
        ],
        [
            "--glob",
            str(lx.parent / ".cbtscov.*.sqlite"),
            "--out-sqlite",
            str(ax_db),
            "--native-build-graph",
            str(gx_f),
            "--expected-roster",
            '{"stages":["DGX_H100-PyTorch-1"]}',
        ],
        [
            "--glob",
            str(la.parent / ".cbtscov.*.sqlite"),
            "--out-sqlite",
            str(aa_db),
            "--native-build-graph",
            str(ga_f),
            "--expected-roster",
            '{"stages":["GH200-PyTorch-1"]}',
        ],
    ):
        assert CliRunner().invoke(pr_mod.main, args_r).exit_code == 0
    rem0, rem1 = tmp_path / "rem0.sqlite", tmp_path / "rem1.sqlite"
    assert (
        CliRunner()
        .invoke(pr_mod.main, ["--glob", str(ax_db.parent / "*.sqlite"), "--out-sqlite", str(rem0)])
        .exit_code
        == 0
    )
    assert (
        CliRunner()
        .invoke(
            pr_mod.main,
            [
                "--glob",
                str(ax_db.parent / "*.sqlite"),
                "--out-sqlite",
                str(rem1),
                "--native-build-graph",
                str(gx_f),
            ],
        )
        .exit_code
        == 0
    )
    for h_edit in ("cpp/xh.h", "cpp/ah.h"):
        _write(repo, h_edit, "inline int hf(int v) {\n    return v + 2;\n}\n")
        hd = _unified_diff(
            h_edit,
            "inline int hf(int v) {\n    return v + 1;\n}\n",
            "inline int hf(int v) {\n    return v + 2;\n}\n",
        )
        with (
            TouchDB.open(d_dir) as ref_db,
            TouchDB.open(rem0) as r0_db,
            TouchDB.open(rem1) as r1_db,
        ):
            ref_sel = CoverageSelector(
                ref_db, repo, native_mode="enabled", drift_changed_files=set()
            ).decide([h_edit], {h_edit: hd})
            r0_sel = CoverageSelector(
                r0_db, repo, native_mode="enabled", drift_changed_files=set()
            ).decide([h_edit], {h_edit: hd})
            r1_sel = CoverageSelector(
                r1_db, repo, native_mode="enabled", drift_changed_files=set()
            ).decide([h_edit], {h_edit: hd})
            assert (
                ref_sel.ok
                and r0_sel.impacted == ref_sel.impacted
                and r1_sel.impacted == ref_sel.impacted
            )


def test_real_cpp_torchbind_property_getter_and_method_isolation(tmp_path: Path) -> None:
    """Compile & link real C++20 `torch::class_` TUs and verify `select_native_files` & `dlopen` gates."""
    import difflib
    import shutil

    from cbts.command.coverage.collection import pystart_report as pr_mod
    from cbts.coverage.collection.native_build_graph import build_native_graph
    from cbts.coverage.collection.native_runtime import NATIVE_PORTAL_SENTINEL
    from click.testing import CliRunner

    torch = pytest.importorskip("torch")
    from torch.utils import cpp_extension

    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        pytest.skip("No C++ compiler available")
    chk = subprocess.run(
        [cxx, "-std=c++20", "-x", "c++", "-", "-fsyntax-only"],
        input="#include <compare>\n",
        text=True,
        capture_output=True,
    )
    if chk.returncode != 0:
        pytest.skip("C++20 <compare> unavailable on active CXX")

    py_inc = [f"-I{p}" for p in cpp_extension.include_paths()]
    py_lib = [f"-L{p}" for p in cpp_extension.library_paths()] + [
        f"-Wl,-rpath,{p}" for p in cpp_extension.library_paths()
    ]
    abi_f = f"-D_GLIBCXX_USE_CXX11_ABI={int(getattr(torch._C, '_GLIBCXX_USE_CXX11_ABI', 1))}"
    py35 = {(f"tensorrt_llm/m{i}.py", f"f{i}") for i in range(35)}
    fdiag = {
        "cbts_native_final": "1",
        "cbts_cuda_probe": "1",
        "cbts_torch_probe": "1",
        "cbts_cuda_dlsym": "1",
        "cbts_build_commit": "4" * 40,
    }

    tb_d = tmp_path / "tb_split"
    (tb_d / "cpp/include").mkdir(parents=True)
    (tb_d / "cpp/src").mkdir(parents=True)
    (tb_d / "cpp/build").mkdir(parents=True)
    hdr_s = (
        "#pragma once\n#include <torch/custom_class.h>\n"
        "struct CommPipe : torch::CustomClassHolder { int64_t v = 3; "
        "CommPipe(); int64_t send(int64_t x); int64_t get_prop() const; };\n"
        "struct OtherPipe : torch::CustomClassHolder { int64_t u = 5; int64_t ping(); };\n"
    )
    comm_v1 = '#include "pipe.h"\nCommPipe::CommPipe() : v(3) {}\nint64_t CommPipe::send(int64_t x) { return x + v; }\n'
    comm_v2 = comm_v1.replace("x + v", "x + v + 1")
    prop_v1 = '#include "pipe.h"\nint64_t CommPipe::get_prop() const { return v; }\n'
    prop_v2 = prop_v1.replace("return v;", "return v + 10;")
    reg_s = (
        '#include "pipe.h"\nTORCH_LIBRARY(cbts_tb20_s, m) { '
        'm.class_<CommPipe>("CommPipe").def(torch::init<>()).def("send", '
        '&CommPipe::send).def_property("prop", &CommPipe::get_prop); }\n'
    )
    oth_s = (
        '#include "pipe.h"\nint64_t OtherPipe::ping() { return u; }\n'
        "TORCH_LIBRARY_FRAGMENT(cbts_tb20_s, m) { "
        'm.class_<OtherPipe>("OtherPipe").def(torch::init<>()).def("ping", '
        "&OtherPipe::ping); }\n"
    )
    (tb_d / "cpp/include/pipe.h").write_text(hdr_s, encoding="utf-8")
    (tb_d / "cpp/src/comm_impl.cpp").write_text(comm_v1, encoding="utf-8")
    (tb_d / "cpp/src/prop_impl.cpp").write_text(prop_v1, encoding="utf-8")
    (tb_d / "cpp/src/comm_reg.cpp").write_text(reg_s, encoding="utf-8")
    (tb_d / "cpp/src/other_pipe.cpp").write_text(oth_s, encoding="utf-8")
    objs = []
    for s in ("comm_impl", "prop_impl", "comm_reg", "other_pipe"):
        out_o = tb_d / f"cpp/build/{s}.o"
        subprocess.run(
            [
                cxx,
                "-std=c++20",
                "-O2",
                "-fPIC",
                abi_f,
                f"-I{tb_d / 'cpp/include'}",
                *py_inc,
                "-c",
                str(tb_d / f"cpp/src/{s}.cpp"),
                "-o",
                str(out_o),
            ],
            check=True,
        )
        objs.append(str(out_o))
    so_out = tb_d / "cpp/build/libcbts_tb20_s.so"
    subprocess.run(
        [cxx, "-shared", "-o", str(so_out), *objs, *py_lib, "-ltorch", "-lc10"], check=True
    )
    torch.ops.load_library(str(so_out))
    inst = torch.classes.cbts_tb20_s.CommPipe()
    assert inst.prop == 3 and inst.send(4) == 7

    nd = (
        "\n".join(
            f"{s}.o: #deps 2, deps mtime 1 (VALID)\n    ../src/{s}.cpp\n    ../include/pipe.h"
            for s in ("comm_impl", "prop_impl", "comm_reg", "other_pipe")
        )
        + "\n"
    )
    g = build_native_graph(tb_d / "cpp/build", tb_d, ninja_deps_text=nd)
    assert g.incomplete_host_reason == ""
    stg_tb = "GH200-PyTorch-1" if "aarch64" in g.host_archs else "DGX_H100-PyTorch-1"
    gp = tb_d / "g.json.gz"
    g.save_json_gz(gp)
    _write_ready_leaf(
        str(tb_d / ".cbtscov.l.sqlite"),
        stage=stg_tb,
        process_uid="p1",
        touches={
            "t_prop_only": py35
            | {(NATIVE_PORTAL_SENTINEL, "portal:torch_classes:cbts_tb20_s.CommPipe.__init__")},
            "t_send": py35
            | {(NATIVE_PORTAL_SENTINEL, "portal:torch_classes:cbts_tb20_s.CommPipe.send")},
            "t_other": py35
            | {(NATIVE_PORTAL_SENTINEL, "portal:torch_classes:cbts_tb20_s.OtherPipe.ping")},
        },
        outcomes={"t_prop_only": "passed", "t_send": "passed", "t_other": "passed"},
        diagnostics={"p1": fdiag},
    )
    odb = tb_d / "db.sqlite"
    c_env = {k: v for k, v in os.environ.items() if k != "gitlabCommit"}
    c_env["GIT_COMMIT"] = "4" * 40
    assert (
        CliRunner()
        .invoke(
            pr_mod.main,
            [
                "--glob",
                str(tb_d / ".cbtscov.*.sqlite"),
                "--out-sqlite",
                str(odb),
                "--native-build-graph",
                str(gp),
                "--expected-roster",
                json.dumps({"stages": [stg_tb]}),
            ],
            env=c_env,
        )
        .exit_code
        == 0
    )
    ud_prop = "".join(
        difflib.unified_diff(
            prop_v1.splitlines(True),
            prop_v2.splitlines(True),
            "a/cpp/src/prop_impl.cpp",
            "b/cpp/src/prop_impl.cpp",
        )
    )
    ud_send = "".join(
        difflib.unified_diff(
            comm_v1.splitlines(True),
            comm_v2.splitlines(True),
            "a/cpp/src/comm_impl.cpp",
            "b/cpp/src/comm_impl.cpp",
        )
    )
    srcs_prop = {
        "cpp/include/pipe.h": hdr_s,
        "cpp/src/comm_impl.cpp": comm_v1,
        "cpp/src/prop_impl.cpp": prop_v2,
        "cpp/src/comm_reg.cpp": reg_s,
        "cpp/src/other_pipe.cpp": oth_s,
    }
    srcs_send = {
        "cpp/include/pipe.h": hdr_s,
        "cpp/src/comm_impl.cpp": comm_v2,
        "cpp/src/prop_impl.cpp": prop_v1,
        "cpp/src/comm_reg.cpp": reg_s,
        "cpp/src/other_pipe.cpp": oth_s,
    }
    with TouchDB.open(odb) as tdb:
        _, dec_p = select_native_files(
            ["cpp/src/prop_impl.cpp"],
            {"cpp/src/prop_impl.cpp": ud_prop},
            db=tdb,
            read_source=srcs_prop.get,
            drift_files=set(),
        )
        assert dec_p is not None and "native_dlopen_initializer" in dec_p
        imp_s, dec_s = select_native_files(
            ["cpp/src/comm_impl.cpp"],
            {"cpp/src/comm_impl.cpp": ud_send},
            db=tdb,
            read_source=srcs_send.get,
            drift_files=set(),
        )
        assert dec_s is None and imp_s == {f"{stg_tb}/t_send", f"{stg_tb}/t_prop_only"}
        assert f"{stg_tb}/t_other" not in tdb.tests_touching_file("cpp/src/comm_reg.cpp")


def test_c_invoked_hash_eq_state_slot_veto_and_shared_getter_retention(tmp_path: Path) -> None:
    """Verify selector retention when C-invoked hash/eq/state or shared property getter changes."""
    import json
    import shutil
    import sysconfig

    from cbts.command.coverage.collection import pystart_report as pr_mod
    from cbts.coverage.collection.native_build_graph import build_native_graph
    from cbts.coverage.collection.native_runtime import NATIVE_PORTAL_SENTINEL
    from click.testing import CliRunner

    cxx = shutil.which("g++") or "/opt/rh/gcc-toolset-13/root/usr/bin/g++"
    py_inc = sysconfig.get_paths().get("include") or ""
    if not (Path(cxx).is_file() and Path(py_inc, "Python.h").is_file()):
        pytest.skip("C++ compiler + Python.h required")
    d = tmp_path / "bk58"
    (d / "repo/cpp/src").mkdir(parents=True)
    (d / "build/CMakeFiles/bk.dir").mkdir(parents=True)
    (d / "build/.cmake/api/v1/reply").mkdir(parents=True)
    bk_v1 = "long compute_block_hash(long x) {\n    return x * 31 + 1;\n}\n"
    bk_v2 = "long compute_block_hash(long x) {\n    return x * 31 + 9;\n}\n"
    nb_s = (
        "#define PY_SSIZE_T_CLEAN\n#include <Python.h>\n"
        "namespace nanobind { void detail_noop() {} }\n"
        "long compute_block_hash(long);\n"
        "typedef struct { PyObject_HEAD long v; } BkObj;\n"
        "static Py_hash_t Bk_hash(BkObj* s) { return (Py_hash_t)compute_block_hash(s->v); }\n"
        "static PyObject* Bk_direct(PyObject*, PyObject*) { return PyLong_FromLong(compute_block_hash(3)); }\n"
        "static PyType_Slot Bk_slots[] = {{Py_tp_new, "
        "(void*)PyType_GenericNew}, {Py_tp_hash, (void*)Bk_hash}, {0, "
        "NULL}};\n"
        'static PyType_Spec Bk_spec = {"_bk58u.BlockKey", sizeof(BkObj), 0, Py_TPFLAGS_DEFAULT, Bk_slots};\n'
        'static PyMethodDef bk_m[] = {{"direct_bk", Bk_direct, METH_NOARGS, NULL}, {NULL, NULL, 0, NULL}};\n'
        'static struct PyModuleDef bk_def = {PyModuleDef_HEAD_INIT, "_bk58u", NULL, -1, bk_m};\n'
        "PyMODINIT_FUNC PyInit__bk58u(void) { nanobind::detail_noop(); "
        "PyObject* m = PyModule_Create(&bk_def); PyModule_AddObject(m, "
        '"BlockKey", PyType_FromSpec(&Bk_spec)); return m; }\n'
    )
    (d / "repo/cpp/src/block_key.cpp").write_text(bk_v1)
    (d / "repo/cpp/src/nb_bind.cpp").write_text(nb_s)
    obk = d / "build/CMakeFiles/bk.dir/block_key.cpp.o"
    onb = d / "build/CMakeFiles/bk.dir/nb_bind.cpp.o"
    subprocess.run(
        [
            cxx,
            "-O2",
            "-fPIC",
            f"-I{py_inc}",
            "-c",
            str(d / "repo/cpp/src/block_key.cpp"),
            "-o",
            str(obk),
        ],
        check=True,
    )
    subprocess.run(
        [
            cxx,
            "-O2",
            "-fPIC",
            f"-I{py_inc}",
            "-c",
            str(d / "repo/cpp/src/nb_bind.cpp"),
            "-o",
            str(onb),
        ],
        check=True,
    )
    subprocess.run(
        [cxx, "-shared", "-fPIC", str(obk), str(onb), "-o", str(d / "build/_bk58u.so")], check=True
    )
    rep = d / "build/.cmake/api/v1/reply"
    (rep / "target-bk.json").write_text(
        json.dumps(
            {
                "id": "bk::@1",
                "name": "bk",
                "type": "MODULE_LIBRARY",
                "paths": {"source": ".", "build": "."},
                "artifacts": [{"path": "_bk58u.so"}],
                "objects": [
                    {"path": "CMakeFiles/bk.dir/block_key.cpp.o"},
                    {"path": "CMakeFiles/bk.dir/nb_bind.cpp.o"},
                ],
                "sources": [{"path": "cpp/src/block_key.cpp"}, {"path": "cpp/src/nb_bind.cpp"}],
            }
        )
    )
    (rep / "codemodel-v2-000.json").write_text(
        json.dumps(
            {
                "version": {"major": 2, "minor": 6},
                "paths": {"source": str(d / "repo"), "build": str(d / "build")},
                "configurations": [
                    {
                        "name": "Release",
                        "targets": [{"id": "bk::@1", "name": "bk", "jsonFile": "target-bk.json"}],
                    }
                ],
            }
        )
    )
    g = build_native_graph(
        d / "build",
        d / "repo",
        ninja_deps_text=(
            "CMakeFiles/bk.dir/block_key.cpp.o: #deps 1, deps mtime 9999999999 (VALID)\n"
            f"    {(d / 'repo/cpp/src/block_key.cpp').as_posix()}\n"
            "CMakeFiles/bk.dir/nb_bind.cpp.o: #deps 1, deps mtime 9999999999 (VALID)\n"
            f"    {(d / 'repo/cpp/src/nb_bind.cpp').as_posix()}\n"
        ),
    )
    assert "cpp/src/block_key.cpp" in g.dlopen_initializer_files
    stg58 = "GH200-PyTorch-1" if "aarch64" in g.host_archs else "DGX_H100-PyTorch-1"
    gp = d / "g.json.gz"
    g.save_json_gz(gp)
    py35 = {(f"tensorrt_llm/m{i}.py", f"f{i}") for i in range(35)}
    _write_ready_leaf(
        str(d / ".cbtscov.l.sqlite"),
        stage=stg58,
        process_uid="p1",
        touches={
            "t_direct": py35 | {(NATIVE_PORTAL_SENTINEL, "portal:_bk58u.so:direct_bk")},
            "t_set_lookup": py35,
        },
        outcomes={"t_direct": "passed", "t_set_lookup": "passed"},
        diagnostics={
            "p1": {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_cuda_dlsym": "1",
                "cbts_torch_imported": "0",
                "cbts_build_commit": "5" * 40,
            }
        },
    )
    odb = d / "db.sqlite"
    c_env = {k: v for k, v in os.environ.items() if k != "gitlabCommit"}
    c_env["GIT_COMMIT"] = "5" * 40
    assert (
        CliRunner()
        .invoke(
            pr_mod.main,
            [
                "--glob",
                str(d / ".cbtscov.*.sqlite"),
                "--out-sqlite",
                str(odb),
                "--native-build-graph",
                str(gp),
                "--expected-roster",
                json.dumps({"stages": [stg58]}),
            ],
            env=c_env,
        )
        .exit_code
        == 0
    )
    ud = "".join(
        difflib.unified_diff(
            bk_v1.splitlines(True),
            bk_v2.splitlines(True),
            "a/cpp/src/block_key.cpp",
            "b/cpp/src/block_key.cpp",
        )
    )
    with TouchDB.open(odb) as tdb:
        imp, dec = select_native_files(
            ["cpp/src/block_key.cpp"],
            {"cpp/src/block_key.cpp": ud},
            db=tdb,
            read_source={"cpp/src/block_key.cpp": bk_v2, "cpp/src/nb_bind.cpp": nb_s}.get,
            drift_files=set(),
        )
        assert dec is not None and "native_dlopen_initializer" in dec and not imp


def test_two_shared_libs_dlsym_wrapper_fno_plt_and_touchdb_drift_selector(tmp_path: Path) -> None:
    """Two SHARED_LIBRARY targets (`-fno-plt` wrapper `.o`) + TouchDB selector & drift."""
    import difflib
    import shutil

    from cbts.command.coverage.collection import pystart_report as pr_mod
    from cbts.coverage.collection.native_build_graph import (
        build_native_graph,
        prepare_cmake_file_api,
    )
    from cbts.coverage.collection.native_runtime import NATIVE_PORTAL_SENTINEL
    from click.testing import CliRunner

    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        pytest.skip("No C++ compiler available")
    d = tmp_path / "dlsym_plugin"
    (d / "cpp/src").mkdir(parents=True)
    bdir = d / "cpp/build"
    prepare_cmake_file_api(bdir)
    rep = bdir / ".cmake/api/v1/reply"
    rep.mkdir(parents=True, exist_ok=True)
    wrap_s = (
        '#include <string>\nextern "C" void* dlsym(void*, const char*);\n'
        "void* wrap_dlsym(void* h, std::string const& s) { return dlsym(h, "
        "s.c_str()); }\n"
    )
    caller_s = (
        "#include <string>\nvoid* wrap_dlsym(void*, std::string const&);\n"
        'extern "C" int run_plugin(void* h) { return '
        "reinterpret_cast<int(*)()>(wrap_dlsym(h, "
        '"createNixlTransferAgent"))(); }\n'
        'extern "C" const char* run_plain() { return "createNixlTransferAgent ok"; }\n'
    )
    leaf_v1 = "int nixl_leaf() { return 41; }\n"
    leaf_v2 = "int nixl_leaf() { return 42; }\n"
    fac_s = 'int nixl_leaf();\nextern "C" int createNixlTransferAgent() { return nixl_leaf(); }\n'
    fac_v2 = (
        'int nixl_leaf();\nextern "C" int createNixlTransferAgent() { return nixl_leaf() + 1; }\n'
    )
    (bdir / "CMakeFiles/caller.dir").mkdir(parents=True, exist_ok=True)
    (bdir / "CMakeFiles/plugin.dir").mkdir(parents=True, exist_ok=True)
    for nm, body, tdir in (
        ("dl_wrap.cpp", wrap_s, "caller"),
        ("caller.cpp", caller_s, "caller"),
        ("nixl_leaf.cpp", leaf_v1, "plugin"),
        ("nixl_fac.cpp", fac_s, "plugin"),
    ):
        (d / "cpp/src" / nm).write_text(body, encoding="utf-8")
        subprocess.run(
            [
                cxx,
                "-O2",
                "-fPIC",
                "-fno-plt",
                "-ffunction-sections",
                "-c",
                str(d / "cpp/src" / nm),
                "-o",
                str(bdir / f"CMakeFiles/{tdir}.dir/{nm}.o"),
            ],
            check=True,
        )
    subprocess.run(
        [
            cxx,
            "-shared",
            "-o",
            str(bdir / "libcaller.so"),
            str(bdir / "CMakeFiles/caller.dir/dl_wrap.cpp.o"),
            str(bdir / "CMakeFiles/caller.dir/caller.cpp.o"),
            "-ldl",
        ],
        check=True,
    )
    subprocess.run(
        [
            cxx,
            "-shared",
            "-o",
            str(bdir / "libnixl_plugin.so"),
            str(bdir / "CMakeFiles/plugin.dir/nixl_leaf.cpp.o"),
            str(bdir / "CMakeFiles/plugin.dir/nixl_fac.cpp.o"),
        ],
        check=True,
    )
    (rep / "t_caller.json").write_text(
        json.dumps(
            {
                "id": "caller::@1",
                "name": "caller",
                "type": "SHARED_LIBRARY",
                "artifacts": [{"path": "libcaller.so"}],
                "sources": [{"path": "cpp/src/dl_wrap.cpp"}, {"path": "cpp/src/caller.cpp"}],
            }
        )
    )
    (rep / "t_plugin.json").write_text(
        json.dumps(
            {
                "id": "plugin::@2",
                "name": "plugin",
                "type": "SHARED_LIBRARY",
                "artifacts": [{"path": "libnixl_plugin.so"}],
                "sources": [{"path": "cpp/src/nixl_leaf.cpp"}, {"path": "cpp/src/nixl_fac.cpp"}],
            }
        )
    )
    (rep / "codemodel-v2-0.json").write_text(
        json.dumps(
            {
                "configurations": [
                    {
                        "name": "Release",
                        "targets": [
                            {"id": "caller::@1", "name": "caller", "jsonFile": "t_caller.json"},
                            {"id": "plugin::@2", "name": "plugin", "jsonFile": "t_plugin.json"},
                        ],
                    }
                ],
                "paths": {"source": str(d), "build": str(bdir)},
            }
        )
    )
    nd = "".join(
        f"CMakeFiles/{td}.dir/{nm}.o: #deps 1, deps mtime 1 (VALID)\n    {d / 'cpp/src' / nm}\n"
        for td, nm in (
            ("caller", "dl_wrap.cpp"),
            ("caller", "caller.cpp"),
            ("plugin", "nixl_leaf.cpp"),
            ("plugin", "nixl_fac.cpp"),
        )
    )
    g = build_native_graph(bdir, d, ninja_deps_text=nd)
    stg_dlsym = "GH200-PyTorch-1" if "aarch64" in g.host_archs else "DGX_H100-PyTorch-1"
    gp = d / "graph_dlsym.json.gz"
    g.save_json_gz(gp)
    py_a = {(f"tensorrt_llm/pa{i}.py", f"f{i}") for i in range(35)}
    py_b = {(f"tensorrt_llm/pb{i}.py", f"f{i}") for i in range(35)}
    py_c = {(f"tensorrt_llm/pc{i}.py", f"f{i}") for i in range(35)}
    _write_ready_leaf(
        str(d / ".cbtscov.leaf_dlsym.sqlite"),
        stage=stg_dlsym,
        process_uid="proc_dlsym",
        touches={
            "t_plugin": py_a | {(NATIVE_PORTAL_SENTINEL, "portal:libcaller.so:run_plugin")},
            "t_direct": py_b
            | {(NATIVE_PORTAL_SENTINEL, "portal:libnixl_plugin.so:createNixlTransferAgent")},
            "t_plain": py_c | {(NATIVE_PORTAL_SENTINEL, "portal:libcaller.so:run_plain")},
        },
        outcomes={"t_plugin": "passed", "t_direct": "passed", "t_plain": "passed"},
        diagnostics={
            "proc_dlsym": {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_cuda_dlsym": "1",
                "cbts_torch_imported": "0",
                "cbts_build_commit": "7" * 40,
            }
        },
    )
    odb = d / "db_dlsym.sqlite"
    c_env = {k: v for k, v in os.environ.items() if k != "gitlabCommit"}
    c_env["GIT_COMMIT"] = "7" * 40
    assert (
        CliRunner()
        .invoke(
            pr_mod.main,
            [
                "--glob",
                str(d / ".cbtscov.*.sqlite"),
                "--out-sqlite",
                str(odb),
                "--native-build-graph",
                str(gp),
                "--expected-roster",
                json.dumps({"stages": [stg_dlsym]}),
            ],
            env=c_env,
        )
        .exit_code
        == 0
    )
    ud = "".join(
        difflib.unified_diff(
            leaf_v1.splitlines(True),
            leaf_v2.splitlines(True),
            "a/cpp/src/nixl_leaf.cpp",
            "b/cpp/src/nixl_leaf.cpp",
        )
    )
    ud_fac = "".join(
        difflib.unified_diff(
            fac_s.splitlines(True),
            fac_v2.splitlines(True),
            "a/cpp/src/nixl_fac.cpp",
            "b/cpp/src/nixl_fac.cpp",
        )
    )
    src_map = {"cpp/src/nixl_leaf.cpp": leaf_v2, "cpp/src/nixl_fac.cpp": fac_v2}
    with TouchDB.open(odb) as tdb:
        imp_ok, dec_ok = select_native_files(
            ["cpp/src/nixl_leaf.cpp"],
            {"cpp/src/nixl_leaf.cpp": ud},
            db=tdb,
            read_source=src_map.get,
            drift_files={"README.md", "docs/guide.md"},
        )
        assert dec_ok is not None and "native_db_drift_conflict" in dec_ok and not imp_ok
        imp_clean, dec_clean = select_native_files(
            ["cpp/src/nixl_leaf.cpp"],
            {"cpp/src/nixl_leaf.cpp": ud},
            db=tdb,
            read_source=src_map.get,
            drift_files=set(),
        )
        assert dec_clean is None and imp_clean == {f"{stg_dlsym}/t_plugin", f"{stg_dlsym}/t_direct"}
        imp_fac, dec_fac = select_native_files(
            ["cpp/src/nixl_fac.cpp"],
            {"cpp/src/nixl_fac.cpp": ud_fac},
            db=tdb,
            read_source=src_map.get,
            drift_files=set(),
        )
        assert dec_fac is None and imp_fac == {f"{stg_dlsym}/t_plugin", f"{stg_dlsym}/t_direct"}
        imp_bad, dec_bad = select_native_files(
            ["cpp/src/nixl_leaf.cpp"],
            {"cpp/src/nixl_leaf.cpp": ud},
            db=tdb,
            read_source=src_map.get,
            drift_files={"cpp/CMakeLists.txt"},
        )
        assert dec_bad is not None and "native_db_drift_conflict" in dec_bad and not imp_bad

        # closed-world global-object TU gate: file-scope base/field/typedef/constexpr edits
        # beside global objects decline
        tu_hdr = (
            "int puts(const char*);\nstruct Quiet {};\nstruct Loud { Loud() { "
            'puts("x"); } };\nstruct Boot { Boot(int on) { if (on) puts("x"); } '
            "};\nint leaf_helper(int v) {\n    return v + 1;\n}\n"
        )
        for pre_tu, post_tu in (
            (
                tu_hdr + "struct D : Quiet { int x; };\nstatic D g_d;\n",
                tu_hdr + "struct D : Loud { int x; };\nstatic D g_d;\n",
            ),
            (
                tu_hdr + "struct B { Quiet m; };\nstatic B g_b;\n",
                tu_hdr + "struct B { Loud m; };\nstatic B g_b;\n",
            ),
            (
                tu_hdr + "typedef struct { Quiet m; } B;\nstatic B g_b = {};\n",
                tu_hdr + "typedef struct { Loud m; } B;\nstatic B g_b = {};\n",
            ),
            (
                tu_hdr + "typedef Quiet A[2], Alias;\nstatic Alias g_a;\n",
                tu_hdr + "typedef Loud A[2], Alias;\nstatic Alias g_a;\n",
            ),
            (
                tu_hdr + "constexpr int kOn = 0;\nstatic Boot g_bt(kOn);\n",
                tu_hdr + "constexpr int kOn = 1;\nstatic Boot g_bt(kOn);\n",
            ),
            (
                tu_hdr + "constexpr int kN = 0;\nstatic Loud g_ar[kN];\n",
                tu_hdr + "constexpr int kN = 1;\nstatic Loud g_ar[kN];\n",
            ),
            (
                tu_hdr + "static int g_b = 0;\n",
                tu_hdr + 'static int adl_hook(int) { return puts("x"); }\nstatic int g_b = 0;\n',
            ),
            (
                tu_hdr + "static int g_b = 0;\n",
                tu_hdr + "namespace sub_ns {\nstatic int g_b = 0;\n}\n",
            ),
            (
                tu_hdr
                + "struct alignas(4) B {}; int one_ln(int x) { return x + 1; }\nstatic B g_b;\n",
                tu_hdr
                + "struct alignas(64) B {}; int one_ln(int x) { return x + 1; }\nstatic B g_b;\n",
            ),
        ):
            d_tu = "".join(
                difflib.unified_diff(
                    pre_tu.splitlines(True),
                    post_tu.splitlines(True),
                    "a/cpp/src/nixl_leaf.cpp",
                    "b/cpp/src/nixl_leaf.cpp",
                )
            )
            _, dec_tu = select_native_files(
                ["cpp/src/nixl_leaf.cpp"],
                {"cpp/src/nixl_leaf.cpp": d_tu},
                db=tdb,
                read_source={"cpp/src/nixl_leaf.cpp": post_tu}.get,
                drift_files=set(),
            )
            assert dec_tu is not None and "native_binding_or_ctor_changed" in dec_tu

        _, dec_crlf = select_native_files(
            ["cpp/src/nixl_leaf.cpp"],
            {
                "cpp/src/nixl_leaf.cpp": (
                    '@@ -1,3 +1,3 @@\n-/* c */\r\n+/* c */\n #include "a.h"\n int f() { '
                    "return 1; }\n"
                )
            },
            db=tdb,
            read_source={
                "cpp/src/nixl_leaf.cpp": '/* c */\n#include "a.h"\nint f() { return 1; }\n'
            }.get,
            drift_files=set(),
        )
        assert dec_crlf is not None and "native_include_topology_changed" in dec_crlf
        _, dec_eof = select_native_files(
            ["cpp/src/nixl_leaf.cpp"],
            {
                "cpp/src/nixl_leaf.cpp": '@@ -1 +1 @@\n-#include "a.h"\n\\ No newline at end of file\n+#include "a.h"\n'
            },
            db=tdb,
            read_source={"cpp/src/nixl_leaf.cpp": '#include "a.h"\n'}.get,
            drift_files=set(),
        )
        assert dec_eof is not None and "native_include_topology_changed" in dec_eof

    from cbts.command.coverage.collection.pystart_report import (
        _compute_single_graph_digest,
        _extract_host_subgraph,
    )

    gx_empty_mv2 = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={"cpp/src/nixl_leaf.cpp"},
        object_files={"leaf.o": {"cpp/src/nixl_leaf.cpp"}},
        portal_to_objects={"sym:nixl_leaf": {"leaf.o"}},
        mv2_family_files={"empty_fam": set()},
    )
    ga_empty_mv2 = NativeBuildGraph(
        host_archs={"aarch64"},
        known_files={"cpp/src/arm_only.cpp"},
        object_files={"arm.o": {"cpp/src/arm_only.cpp"}},
        portal_to_objects={"sym:arm_only": {"arm.o"}},
    )
    merged_mv2 = NativeBuildGraph.from_dict(
        NativeBuildGraph.merge([gx_empty_mv2, ga_empty_mv2]).to_dict()
    )
    standalone_mv2 = NativeBuildGraph.from_dict(gx_empty_mv2.to_dict())
    assert _compute_single_graph_digest(gx_empty_mv2) == _compute_single_graph_digest(
        standalone_mv2
    )
    assert _compute_single_graph_digest(standalone_mv2) == _compute_single_graph_digest(
        merged_mv2.extract_host_subgraph("x86_64")
    )
    assert _compute_single_graph_digest(standalone_mv2) == _compute_single_graph_digest(
        _extract_host_subgraph(merged_mv2, "x86_64")
    )

    ar_tool = shutil.which("ar")
    if ar_tool:
        wh_d = tmp_path / "weak_prov"
        (wh_d / "ext_inc").mkdir(parents=True)
        (wh_d / "cpp/src").mkdir(parents=True)
        (wh_d / "cpp/build/CMakeFiles/main.dir").mkdir(parents=True)
        (wh_d / "ext_inc/ext_hook.h").write_text("#define HookFn optional_hook\n", encoding="utf-8")
        (wh_d / "cpp/src/prov_body.h").write_text(
            'extern "C" int HookFn() { return 7; }\n', encoding="utf-8"
        )
        (wh_d / "cpp/src/prov.cpp").write_text(
            '#include <ext_hook.h>\n#include "prov_body.h"\nextern "C" int prov_direct() { return 1; }\n',
            encoding="utf-8",
        )
        (wh_d / "cpp/src/wcall.cpp").write_text(
            (
                'extern "C" __attribute__((weak)) int optional_hook() { return 1; }\n'
                'extern "C" int run_wcall() { return optional_hook(); }\n'
            ),
            encoding="utf-8",
        )
        (wh_d / "cpp/src/other.cpp").write_text(
            'extern "C" int run_other() { return 2; }\n', encoding="utf-8"
        )
        (wh_d / "cpp/src/ar_mem.cpp").write_text(
            'extern "C" int optional_hook() { return 9; }\nextern "C" int helper_export() { return 5; }\n',
            encoding="utf-8",
        )
        for nm_w in ("prov.cpp", "wcall.cpp", "other.cpp"):
            subprocess.run(
                [
                    cxx,
                    "-O2",
                    "-fPIC",
                    f"-I{wh_d / 'ext_inc'}",
                    f"-I{wh_d / 'cpp/src'}",
                    "-c",
                    str(wh_d / "cpp/src" / nm_w),
                    "-o",
                    str(wh_d / f"cpp/build/CMakeFiles/main.dir/{nm_w}.o"),
                ],
                check=True,
            )
        ar_m_o = tmp_path / "ar_mem.o"
        subprocess.run(
            [cxx, "-O2", "-fPIC", "-c", str(wh_d / "cpp/src/ar_mem.cpp"), "-o", str(ar_m_o)],
            check=True,
        )
        (wh_d / "cpp/tensorrt_llm").mkdir(parents=True)
        subprocess.run(
            [ar_tool, "rcs", str(wh_d / "cpp/tensorrt_llm/libdormant_hook.a"), str(ar_m_o)],
            check=True,
        )
        nd_w = (
            "CMakeFiles/main.dir/prov.cpp.o: #deps 2, deps mtime 1 (VALID)\n"
            f"    {wh_d / 'cpp/src/prov.cpp'}\n    {wh_d / 'cpp/src/prov_body.h'}\n"
            f"CMakeFiles/main.dir/wcall.cpp.o: #deps 1, deps mtime 1 (VALID)\n    {wh_d / 'cpp/src/wcall.cpp'}\n"
            f"CMakeFiles/main.dir/other.cpp.o: #deps 1, deps mtime 1 (VALID)\n    {wh_d / 'cpp/src/other.cpp'}\n"
        )
        gw = build_native_graph(wh_d / "cpp/build", wh_d, ninja_deps_text=nd_w)
        assert {
            "cpp/src/prov.cpp",
            "cpp/src/prov_body.h",
            "cpp/src/wcall.cpp",
        } <= gw.dlopen_initializer_files
        assert "cpp/src/other.cpp" not in gw.dlopen_initializer_files
        assert gw.files_for_portal("sym:run_wcall", host_arch=next(iter(gw.host_archs))) == set()
        assert gw.files_for_portal("sym:run_other", host_arch=next(iter(gw.host_archs))) == {
            "cpp/src/other.cpp"
        }

    # Cross-header macro-to-TU initializer callee closure, transitive unverified header
    # weak-hook guard, and nested pyproject.toml
    assert (
        cbts_dryrun._declines_off_preflight(
            ["examples/apps/pyproject.toml", "tensorrt_llm/core.py"]
        )
        is False
    )
    l_r3 = tmp_path / "leaf_r3.sqlite"
    _write_ready_leaf(
        str(l_r3),
        stage="DGX_H100-PyTorch-1",
        process_uid="p_r3",
        touches={"t.py::t1": {(NATIVE_PORTAL_SENTINEL, "sym:f_r3")}},
        outcomes={"t.py::t1": "passed"},
    )
    g_r3 = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={"cpp/a.h", "cpp/a.cpp", "cpp/prov.cpp", "cpp/include/sub.h"},
        object_files={"a.o": {"cpp/a.h", "cpp/a.cpp", "cpp/prov.cpp", "cpp/include/sub.h"}},
        portal_to_objects={"sym:f_r3": {"a.o"}},
        weak_hook_symbols={"optional_hook"},
    )
    db_r3_p = _merge_native_db(tmp_path / "db_r3.sqlite", [str(l_r3)], g_r3)
    a_cpp_pre = (
        '#include "a.h"\nint helper(int z) {\n    return z + 1;\n}\n#define '
        "DEF_V(z) helper(z)\nstruct C { int v = MK(0); };\nstatic C g_c;\n"
    )
    a_cpp_post = a_cpp_pre.replace("z + 1", "z + 2")
    a_h_pre = (
        "inline int h_helper(int z) {\n    return z + 1;\n}\n#define MK(z) "
        "(DEF_V(z) + h_helper(z))\ninline int h_plain(int z) {\n    return "
        "z + 3;\n}\n"
    )
    a_h_nsdmi = a_h_pre.replace("z + 1", "z + 2")
    a_h_plain = a_h_pre.replace("z + 3", "z + 4")
    sub_h_pre = "inline int HookFn(int x) {\n    return x + 1;\n}\n"
    sub_h_post = sub_h_pre.replace("x + 1", "x + 2")
    srcs_r3 = {
        "cpp/a.h": a_h_pre,
        "cpp/a.cpp": a_cpp_post,
        "cpp/prov.cpp": '#include <ext_hook.h>\n#include "sub.h"\nint prov() { return HookFn(1); }\n',
        "cpp/include/sub.h": sub_h_post,
    }
    with TouchDB.open(db_r3_p) as t_r3:
        assert select_native_files(
            ["cpp/a.h"],
            {"cpp/a.h": _unified_diff("cpp/a.h", a_h_pre, a_h_nsdmi)},
            db=t_r3,
            read_source=dict(srcs_r3, **{"cpp/a.h": a_h_nsdmi, "cpp/a.cpp": a_cpp_pre}).get,
            drift_files=set(),
        ) == (set(), "native_binding_or_ctor_changed: cpp/a.h (header_nsdmi_callee_changed)")
        assert select_native_files(
            ["cpp/a.h"],
            {"cpp/a.h": _unified_diff("cpp/a.h", a_h_pre, a_h_plain)},
            db=t_r3,
            read_source=dict(srcs_r3, **{"cpp/a.h": a_h_plain, "cpp/a.cpp": a_cpp_pre}).get,
            drift_files=set(),
        ) == ({"DGX_H100-PyTorch-1/t.py::t1"}, None)
        assert select_native_files(
            ["cpp/a.cpp"],
            {"cpp/a.cpp": _unified_diff("cpp/a.cpp", a_cpp_pre, a_cpp_post)},
            db=t_r3,
            read_source=srcs_r3.get,
            drift_files=set(),
        ) == (set(), "native_binding_or_ctor_changed: cpp/a.cpp (tu_initializer_callee_changed)")
        assert select_native_files(
            ["cpp/include/sub.h"],
            {"cpp/include/sub.h": _unified_diff("cpp/include/sub.h", sub_h_pre, sub_h_post)},
            db=t_r3,
            read_source=srcs_r3.get,
            drift_files=set(),
        ) == (
            set(),
            "native_binding_or_ctor_changed: cpp/include/sub.h (weak_hook_unverified_header)",
        )

    # Raw leaf without pre-merge probe receipts is never post-hoc certified by `_merge_native_db`
    unprobed_leaf = tmp_path / "unprobed_leaf.sqlite"
    _raw_write_leaf_database(
        str(unprobed_leaf),
        stage="DGX_H100-PyTorch-1",
        process_uid="DGX_H100-PyTorch-1/p_unprobed",
        touches={"t.py::t1": {(NATIVE_PORTAL_SENTINEL, "sym:f_r3")}},
        outcomes={"t.py::t1": "passed"},
        taints=set(),
    )
    unprobed_db = _merge_native_db(tmp_path / "unprobed_merged.sqlite", [str(unprobed_leaf)], g_r3)
    with TouchDB.open(unprobed_db) as t_up:
        assert t_up.native_covered_stages() == frozenset()

    # Standalone launcher `.cpp` associated by kernel-name literal impacts its case and skips unrelated control
    import importlib.util as _ilu60
    import shutil as _sh60

    from cbts.coverage.collection.native_build_graph import build_native_graph as _bng60

    _nbg_test_p = Path(__file__).with_name("test_native_build_graph.py")
    _nbg_spec = _ilu60.spec_from_file_location("_cbts_nbg_test_helper", _nbg_test_p)
    assert _nbg_spec is not None and _nbg_spec.loader is not None
    _nbg_mod = _ilu60.module_from_spec(_nbg_spec)
    _nbg_spec.loader.exec_module(_nbg_mod)
    _patch_cb60 = _nbg_mod._patch_elf_as_cuda_cubin

    cxx60 = os.environ.get("CXX") or _sh60.which("g++") or _sh60.which("clang++")
    if cxx60:
        for order_tag, cubin_first in (("cubin_first", True), ("launcher_first", False)):
            r_l60 = tmp_path / f"l60_{order_tag}"
            b_l60 = r_l60 / "build"
            (r_l60 / "cpp/tensorrt_llm/kernels").mkdir(parents=True)
            b_l60.mkdir(parents=True)
            k_src = _write(r_l60, "tmp_k.cpp", 'extern "C" void fmha_launch_kern() {}\n')
            k_obj = tmp_path / f"k60_{order_tag}.o"
            subprocess.run([cxx60, "-O1", "-c", str(k_src), "-o", str(k_obj)], check=True)
            cb_p = r_l60 / "cpp/tensorrt_llm/kernels/fmha_k.cubin"
            cb_p.write_bytes(_patch_cb60(k_obj.read_bytes(), {"fmha_launch_kern"}))
            ln_pre = (
                'const char* get_k() {\n    return "fmha_launch_kern";\n}\nint '
                "launch_it(int x) {\n    return x + 1;\n}\n"
            )
            ln_post = ln_pre.replace("x + 1", "x + 2")
            ln_s = _write(r_l60, "cpp/fmha_launcher.cpp", ln_pre)
            ct_s = _write(
                r_l60, "cpp/ctrl_op.cpp", 'extern "C" int ctrl_op(int x) { return x + 5; }\n'
            )
            a_nm, b_nm = ("a_ln.o", "z_ct.o") if not cubin_first else ("z_ln.o", "a_ct.o")
            subprocess.run(
                [cxx60, "-O1", "-fPIC", "-c", str(ln_s), "-o", str(b_l60 / a_nm)], check=True
            )
            subprocess.run(
                [cxx60, "-O1", "-fPIC", "-c", str(ct_s), "-o", str(b_l60 / b_nm)], check=True
            )
            nd_txt = (
                f"{a_nm}: #deps 1, deps mtime 1 (VALID)\n    {ln_s}\n\n"
                f"{b_nm}: #deps 1, deps mtime 1 (VALID)\n    {ct_s}\n\n"
            )
            g60_l = _bng60(b_l60, r_l60, ninja_deps_text=nd_txt)
            lf60 = tmp_path / f"lf60_{order_tag}.sqlite"
            py_pad = {(f"tensorrt_llm/p{i}.py", f"f{i}") for i in range(32)}
            _write_ready_leaf(
                str(lf60),
                stage="DGX_H100-PyTorch-1",
                process_uid=f"DGX_H100-PyTorch-1/{order_tag}",
                touches={
                    "t_fmha.py::test_case": {
                        (NATIVE_PORTAL_SENTINEL, "cuda_kernel:fmha_launch_kern"),
                        *py_pad,
                    },
                    "t_ctrl.py::test_unrelated": {(NATIVE_PORTAL_SENTINEL, "sym:ctrl_op"), *py_pad},
                },
                outcomes={"t_fmha.py::test_case": "passed", "t_ctrl.py::test_unrelated": "passed"},
                taints=set(),
            )
            db60_p = _merge_native_db(tmp_path / f"db60_{order_tag}.sqlite", [str(lf60)], g60_l)
            _write(r_l60, "cpp/fmha_launcher.cpp", ln_post)
            with TouchDB.open(db60_p) as tdb60:
                dec60 = CoverageSelector(
                    tdb60, r_l60, native_mode="enabled", drift_changed_files=set()
                ).decide(
                    ["cpp/fmha_launcher.cpp"],
                    {
                        "cpp/fmha_launcher.cpp": _unified_diff(
                            "cpp/fmha_launcher.cpp", ln_pre, ln_post
                        )
                    },
                )
                assert dec60.ok
                assert dec60.impacted == {"DGX_H100-PyTorch": {"t_fmha.py::test_case"}}
                assert dec60.skippable == {"DGX_H100-PyTorch": {"t_ctrl.py::test_unrelated"}}

    # `native_unverified_gen_archs` excludes stages with unknown (`""`) host arch from `skippable`
    lf_unk = tmp_path / "lf_unk.sqlite"
    py_pre = "def fn():\n    return 1\n"
    py_post = "def fn():\n    return 2\n"
    r_unk = tmp_path / "r_unk"
    _write(r_unk, "tensorrt_llm/mod_u.py", py_post)
    pad_u = {(f"tensorrt_llm/pu{i}.py", f"f{i}") for i in range(32)}
    _write_ready_leaf(
        str(lf_unk),
        stage="L0_CustomArch-PyTorch-1",
        process_uid="unk/p1",
        touches={
            "t_hit.py::test_1": {("tensorrt_llm/mod_u.py", "fn"), *pad_u},
            "t_other.py::test_2": {("tensorrt_llm/other.py", "g"), *pad_u},
        },
        outcomes={"t_hit.py::test_1": "passed", "t_other.py::test_2": "passed"},
        taints=set(),
    )
    with sqlite3.connect(lf_unk) as con_u0:
        con_u0.executemany(
            "INSERT OR REPLACE INTO meta VALUES (?, ?)",
            [
                ("native_schema", "file-v3"),
                ("native_host_archs_json", '["x86_64"]'),
                ("native_dlopen_files_json", "[]"),
                ("native_verified_stages_json", "[]"),
                ("native_unverified_gen_archs_json", '["aarch64"]'),
            ],
        )
        con_u0.commit()
    with TouchDB.open(lf_unk) as db_u1:
        dec_u = CoverageSelector(
            db_u1, r_unk, native_mode="enabled", drift_changed_files=set()
        ).decide(
            ["tensorrt_llm/mod_u.py"],
            {"tensorrt_llm/mod_u.py": _unified_diff("tensorrt_llm/mod_u.py", py_pre, py_post)},
        )
        assert dec_u.ok and "L0_CustomArch-PyTorch" not in dec_u.skippable
