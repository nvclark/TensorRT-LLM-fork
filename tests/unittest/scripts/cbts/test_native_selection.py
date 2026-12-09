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
"""Unit and repository-contract tests for the simplified 7-stage CBTS Native implementation."""

from __future__ import annotations

from pathlib import Path

import pytest

__extra_import_path__ = ["~/jenkins/scripts/cbts"]
from cbts.coverage.collection.compact_db import merge_databases, write_leaf_database
from cbts.coverage.selection.native_boxes import (
    BindingModule,
    BoundClass,
    CMakeDirectory,
    Fallbacks,
    Generated,
    Macro,
    TemplateSite,
    ToolFile,
)
from cbts.coverage.selection.native_modeling_v2 import (
    SHARED,
    Mv2Owner,
    identifier,
    loader_namespace,
    native_owner,
    python_owner,
)
from cbts.coverage.selection.python_change_analysis import (
    deferred_lines,
    import_time_qualnames,
    local_call_graph,
    qualname_source,
)
from cbts.coverage.selection.python_receivers import HOLE, Module, ReceiverIndex
from cbts.coverage.selection.touch_db import (
    NATIVE_ENTRIES_CASE_SUFFIX,
    NATIVE_ENTRIES_FILE,
    TouchDB,
)

pytestmark = pytest.mark.cpu_only

_REPO_ROOT = Path(__file__).resolve().parents[4]


def test_pre1_boxes_and_modeling_v2_owners() -> None:
    fb = Fallbacks()
    fb.add(BoundClass("Runner"), "ctor")
    fb.add(BoundClass("Runner"), "ctor")
    fb.add(BindingModule("cpp/b.cpp"), "init")
    fb.add(CMakeDirectory("cpp/k"), "cmake")
    fb.add(TemplateSite("cutlass::Gemm", "cpp/g.cu", 12), "tmpl")
    fb.add(Macro("REG_OP"), "macro")
    fb.add(Generated("cpp/gen.py"), "gen")
    fb.add(ToolFile("tests/helper.py"), "tool")
    fb.add(Mv2Owner("qwen", "tp2"), "mv2")
    assert len(fb.lines()) == 8
    assert fb.lines()[0] == "binding_module:cpp/b.cpp: init"

    assert identifier("x_") == "x_"
    assert identifier("x__y_") == "x_y_"
    assert Mv2Owner("fam", "x_").torch_namespace == "mv2_fam_x_"
    assert (
        loader_namespace("load_target_ops", "tensorrt_llm._torch.modeling_v2.models.fam.x_.m")
        == "mv2_fam_x_"
    )
    assert native_owner("tensorrt_llm/_torch/modeling_v2/models/fam/csrc/k.cu") == Mv2Owner("fam")
    assert native_owner("tensorrt_llm/_torch/modeling_v2/models/fam/tp2/csrc/k.cu") == Mv2Owner(
        "fam", "tp2"
    )
    assert python_owner("tensorrt_llm/_torch/modeling_v2/common.py", lambda _: set()) == SHARED


def test_pre1_touch_db_slot_a_and_unpassed_queries(tmp_path: Path) -> None:
    leaf = tmp_path / "leaf.sqlite"
    merged = tmp_path / "merged.sqlite"
    write_leaf_database(
        leaf,
        stage="A10-PyTorch-1",
        process_uid="p1",
        touches={
            "t_ok.py::test_a": {("tensorrt_llm/m.py", "<module>"), ("tensorrt_llm/m.py", "run")},
            f"t_ok.py::test_a{NATIVE_ENTRIES_CASE_SUFFIX}": {
                (NATIVE_ENTRIES_FILE, "torch_op:trtllm::op_a")
            },
            "t_fail.py::test_b": {("tensorrt_llm/m.py", "run")},
        },
        outcomes={
            "t_ok.py::test_a": "passed",
            "t_fail.py::test_b": "failed",
        },
    )
    merge_databases([leaf], merged)
    db = TouchDB.open(merged)
    assert db.records_native_entries
    assert db.tests_touching_native_entries(["torch_op:trtllm::op_a"]) == {
        "A10-PyTorch-1/t_ok.py::test_a"
    }
    assert db.known_tests() == {
        "A10-PyTorch-1/t_ok.py::test_a",
        "A10-PyTorch-1/t_fail.py::test_b",
    }
    assert db.tests_touching_functions("tensorrt_llm/m.py", exclude=["<module>"]) == {
        "A10-PyTorch-1/t_ok.py::test_a",
        "A10-PyTorch-1/t_fail.py::test_b",
    }
    assert db.unpassed_tests() == {"A10-PyTorch-1/t_fail.py::test_b"}


def test_pre1_python_ast_queries_and_receivers() -> None:
    src = (
        "def _leaf():\n"
        "    return 1\n"
        "def _mid():\n"
        "    return _leaf()\n"
        "X = sum(_mid() for _ in (1,))\n"
        "class Worker:\n"
        "    def inspect(self):\n"
        "        return 1\n"
        "def invoke(w):\n"
        "    return Worker.inspect(w)\n"
    )
    imp = import_time_qualnames(src)
    assert {"<module>", "_mid", "_leaf"} <= imp
    cg = local_call_graph(src)
    assert cg is not None
    callers, escapes = cg
    assert callers["Worker.inspect"] == {"invoke"}
    assert "Worker.inspect" not in escapes
    assert not deferred_lines(src)
    assert qualname_source(src, "_leaf") == "def _leaf():\n    return 1"

    mod = Module.parse(
        "tensorrt_llm/r.py",
        "class Runner:\n    pass\nif True:\n    Runner = object\ns = f'{x}_op'\n",
    )
    assert mod is not None
    assert "Runner" not in mod.classes
    val = mod.single_binding(mod.tree, "s")
    assert mod.expression_text(val) == f"{HOLE}_op"
    ri = ReceiverIndex(lambda p: "class Local:\n    def run(self): pass\nx = Local()\nx.run()\n")
    m2 = ri.module("tensorrt_llm/loc.py")
    assert m2 is not None
    call_attr = m2.load_attrs["run"][0]
    assert ri.classify("tensorrt_llm/loc.py", call_attr.value) == {
        "pymethod:tensorrt_llm/loc.py:Local"
    }
