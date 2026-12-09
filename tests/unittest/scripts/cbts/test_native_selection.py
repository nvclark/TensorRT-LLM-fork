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

import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

__extra_import_path__ = ["~/jenkins/scripts/cbts"]
from cbts.blocks import Block, Stage
from cbts.command.report_decision import _native_fields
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
from cbts.coverage.selection.native_bridge import PythonBridge
from cbts.coverage.selection.native_change_analysis import (
    EXTERN_C,
    NANOBIND,
    SEED_FUNCTION,
    SEED_MACRO,
    SEED_TYPE,
    TORCH_CLASS,
    TORCH_OP,
    BindingEntry,
    check_nanobind_submodules,
    decompose_native_diff,
    parse_cpp,
)
from cbts.coverage.selection.native_checkout import NativeCheckout
from cbts.coverage.selection.native_generators import written_includes
from cbts.coverage.selection.native_jit import check_jit_contract
from cbts.coverage.selection.native_modeling_v2 import (
    SHARED,
    Mv2Owner,
    identifier,
    loader_namespace,
    native_owner,
    python_owner,
)
from cbts.coverage.selection.native_python_jit import find_python_compile_sites
from cbts.coverage.selection.native_reference_index import NativeReferenceIndex
from cbts.coverage.selection.native_scopes import is_digit_separator, split_items
from cbts.coverage.selection.native_selection import (
    COMPILE_TRACED_ANCHOR,
    NATIVE_ENABLED,
    NATIVE_ENHANCED,
    NATIVE_OFF,
    BorrowedCaptureDB,
    default_no_data_policy,
)
from cbts.coverage.selection.python_change_analysis import (
    deferred_lines,
    import_time_qualnames,
    local_call_graph,
    qualname_source,
)
from cbts.coverage.selection.python_receivers import HOLE, Module, ReceiverIndex
from cbts.coverage.selection.selector import CoverageSelector
from cbts.coverage.selection.touch_db import (
    NATIVE_ENTRIES_CASE_SUFFIX,
    NATIVE_ENTRIES_FILE,
    TouchDB,
)
from cbts.coverage.tier import apply_coverage_tier
from cbts.rules.base import PRInputs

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


def _single_file_diff(path: str, pre: str, post: str) -> str:
    import difflib

    return "".join(
        difflib.unified_diff(
            pre.splitlines(keepends=True),
            post.splitlines(keepends=True),
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
        )
    )


def test_step1_scopes_and_header_aliases() -> None:
    lit = "0x1'abc'def"
    assert is_digit_separator(lit, 3)
    assert is_digit_separator(lit, 7)
    assert not is_digit_separator("'a'", 0)
    bases = split_items("BaseAllocator<MemoryPool<TAllocator>, TAllocator::kMemoryType, false>")
    assert len(bases) == 1

    cf = parse_cpp(
        "void run(int s) {\n"
        "  switch (s) { case c10::ScalarType::BFloat16: break; }\n"
        "  std::shared_ptr<kernels::CutlassMoeFCRunnerInterface> runner;\n"
        "  const MyWorker* __restrict__ w = nullptr;\n"
        "}\n",
        path="cpp/tensorrt_llm/kernels/k.cpp",
    )
    assert cf.scope_index.local_type_at(3, "BFloat16") is None
    assert cf.scope_index.local_type_at(3, "runner") == "CutlassMoeFCRunnerInterface"
    assert cf.scope_index.local_type_at(4, "w") == "MyWorker"

    hdr = "using AliasA = int;\ntypedef int (*FnPtr)(int);\ntypedef struct { int x; } Box;\n"
    hdr_cf = parse_cpp(hdr, path="cpp/include/tensorrt_llm/a.h")
    by_name = {r.name: r for r in hdr_cf.regions}
    for name in ("AliasA", "FnPtr", "Box"):
        assert by_name[name].kind == SEED_TYPE
        assert by_name[name].no_linkage is True
        assert by_name[name].internal is False

    tu_cf = parse_cpp("using LocalAlias = int;\n", path="cpp/tensorrt_llm/a.cpp")
    assert tu_cf.regions[0].internal is True
    assert tu_cf.regions[0].no_linkage is True


def test_step1_register_operators_and_strict_torch_library() -> None:
    src = (
        "static auto reg = torch::RegisterOperators(\n"
        '    "trtllm::op_one", &op_one)\n'
        '    .op(torch::RegisterOperators::options().schema("trtllm::op_two(Tensor x) -> Tensor"));\n'
        'extern "C" void c_entry(int x) {}\n'
    )
    cf = parse_cpp(src, path="cpp/tensorrt_llm/thop/op.cpp")
    assert cf.statements[0].entries() == {
        BindingEntry(TORCH_OP, "trtllm", "", "op_one"),
        BindingEntry(TORCH_OP, "trtllm", "", "op_two"),
    }
    assert any(r.name == "c_entry" and r.extern_c for r in cf.regions)

    # Verify all real repository RegisterOperators files parse cleanly without unparsed_binding
    for rel in (
        "cpp/tensorrt_llm/thop/weightOnlyQuantOp.cpp",
        "cpp/tensorrt_llm/thop/fp4Op.cpp",
        "cpp/tensorrt_llm/thop/fp8Op.cpp",
    ):
        real_cf = parse_cpp((_REPO_ROOT / rel).read_text(encoding="utf-8"), path=rel)
        assert not real_cf.limitation
        assert not any(r.kind == "unparsed_binding" for r in real_cf.regions)
        assert real_cf.statements

    # Dynamic TORCH_LIBRARY statement fails closed
    pre = "TORCH_LIBRARY(trtllm, m) {\n  m.def(dynamic_schema(), &fn);\n}\n"
    post = "TORCH_LIBRARY(trtllm, m) {\n  m.def(dynamic_schema(1), &fn);\n}\n"
    facts = decompose_native_diff(
        "cpp/tensorrt_llm/thop/dyn.cpp",
        post,
        _single_file_diff("cpp/tensorrt_llm/thop/dyn.cpp", pre, post),
    )
    assert facts.category == "native_unattributed"


def test_step1_diff_decomposition_and_nanobind_contract() -> None:
    assert check_nanobind_submodules(_REPO_ROOT) is None

    # Same-line multi-function attribution
    p = "cpp/tensorrt_llm/common/u.h"
    pre = "inline int f() { return 1; } inline int g() { return 2; }\n"
    post = "inline int f() { return 1; } inline int g() { return 3; }\n"
    facts = decompose_native_diff(p, post, _single_file_diff(p, pre, post))
    assert {s.name for s in facts.seeds} == {"f", "g"}
    assert all(s.kind == SEED_FUNCTION for s in facts.seeds)

    # Line-shift sensitivity for __LINE__ even on comment insertion
    p_ln = "cpp/tensorrt_llm/common/ln.cpp"
    pre_ln = "int anchor() { return __LINE__; }\n"
    post_ln = "// added comment\nint anchor() { return __LINE__; }\n"
    f_ln = decompose_native_diff(p_ln, post_ln, _single_file_diff(p_ln, pre_ln, post_ln))
    assert [s.name for s in f_ln.seeds] == ["anchor"]

    # Continued #define and std_includes_noop vs #pragma pack decline
    p_inc = "cpp/tensorrt_llm/common/inc.h"
    pre_inc = "#pragma once\nint keep() { return 1; }\n"
    post_inc = "#pragma once\n#include <vector>\n#define \\\n  MY_MAC 1\nint keep() { return 1; }\n"
    f_inc = decompose_native_diff(
        p_inc, post_inc, _single_file_diff(p_inc, pre_inc, post_inc), std_includes_noop=True
    )
    assert not f_inc.include_changes
    assert [s.name for s in f_inc.seeds if s.kind == SEED_MACRO] == ["MY_MAC"]

    p_pragma = "cpp/tensorrt_llm/common/pk.h"
    f_pk = decompose_native_diff(
        p_pragma,
        "#pragma pack(push, 1)\nstruct S { int x; };\n",
        _single_file_diff(
            p_pragma, "struct S { int x; };\n", "#pragma pack(push, 1)\nstruct S { int x; };\n"
        ),
    )
    assert f_pk.category == "native_preprocessor"

    # CUDA #pragma unroll inside kernel attributes to enclosing kernel without declining
    p_cu = "cpp/tensorrt_llm/kernels/unroll.cu"
    pre_cu = "__global__ void kern() {\n  for (int i = 0; i < 4; ++i) {}\n}\n"
    post_cu = "__global__ void kern() {\n  #pragma unroll\n  for (int i = 0; i < 4; ++i) {}\n}\n"
    f_cu = decompose_native_diff(p_cu, post_cu, _single_file_diff(p_cu, pre_cu, post_cu))
    assert not f_cu.limitation
    assert [s.name for s in f_cu.seeds] == ["kern"]
    assert EXTERN_C == "extern_c"


def test_step2_checkout_include_graph_jit_and_generators(tmp_path: Path) -> None:
    assert check_jit_contract(_REPO_ROOT) is None

    # Live checkout generator view & configure_file resolution
    live = NativeCheckout(_REPO_ROOT, enhanced=True)
    assert not live.forced_includes
    gen_script = "cpp/tensorrt_llm/kernels/cutlass_kernels/python/generate_kernels.py"
    assert gen_script in live.generated.scripts
    assert "scripts/generate_fmha_params.py" in live.generated.scripts
    gview = live.generated_view(gen_script)
    assert gview is not None and len(gview) > 0
    assert live.resolve_include("", "tensorrt_llm/executor/version.h") == [
        "cpp/cmake/templates/version.h"
    ]

    # Synthetic checkout Slot B facade + Python JIT discovery
    files = {
        "cpp/include/tensorrt_llm/base.h": "#pragma once\nint base_fn();\n",
        "cpp/tensorrt_llm/mid.h": '#pragma once\n#include "tensorrt_llm/base.h"\nint mid_fn();\n',
        "cpp/tensorrt_llm/leaf.cpp": '#include "mid.h"\nint leaf_fn() { return base_fn(); }\n',
        "cpp/tensorrt_llm/lfs.h": "version https://git-lfs.github.com/spec/v1\noid sha256:"
        + "0" * 64
        + "\n",
        "tensorrt_llm/jit_mod.py": (
            "from torch.utils import cpp_extension\n"
            "cpp_extension.load_inline('m', '#include <vector>\\n#include \"tensorrt_llm/base.h\"\\n')\n"
        ),
    }
    for rel, txt in files.items():
        full = tmp_path / rel
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(txt, encoding="utf-8")

    co = NativeCheckout(tmp_path)
    assert co.includers_of(["cpp/include/tensorrt_llm/base.h"]) == {
        "cpp/include/tensorrt_llm/base.h",
        "cpp/tensorrt_llm/mid.h",
        "cpp/tensorrt_llm/leaf.cpp",
    }
    assert co.private_source("cpp/tensorrt_llm/leaf.cpp")
    assert not co.private_source("cpp/tensorrt_llm/mid.h")
    vis = co.visible_from(["cpp/include/tensorrt_llm/base.h"])
    assert vis is not None and "cpp/tensorrt_llm/lfs.h" not in vis
    # Unbounded grep includes unindexed LFS C++ sources for fail-closed safety
    assert "cpp/tensorrt_llm/lfs.h" in co.git_grep(["base_fn"])["base_fn"]

    sites = co.python_compilers_of("cpp/include/tensorrt_llm/base.h")
    assert len(sites) == 1 and sites[0].bounded
    assert find_python_compile_sites(
        ["tensorrt_llm/jit_mod.py"], co.read, resolve_include=co.resolve_include
    )
    assert written_includes('f"#include \\"{hdr}\\""\nHEADER = "cutlass_type.h"\n') == [
        ('"', "cutlass_type.h")
    ]


def test_step3_reverse_reach_aliases_dead_code_and_mv2_escape(tmp_path: Path) -> None:
    files = {
        "cpp/include/tensorrt_llm/alias.h": (
            "#pragma once\n"
            "namespace tensorrt_llm {\n"
            "using ComputeScalar = float;\n"
            "void launch_kern(ComputeScalar x);\n"
            "}\n"
        ),
        "cpp/tensorrt_llm/kernels/k.cu": (
            '#include "tensorrt_llm/alias.h"\n'
            "namespace tensorrt_llm {\n"
            "static __device__ float dev_helper(float x) { return x + 1.0f; }\n"
            "void launch_kern(ComputeScalar x) { (void)dev_helper(x); }\n"
            "}\n"
        ),
        "cpp/tensorrt_llm/kernels/leaf/CMakeLists.txt": "add_library(leaf_k STATIC leaf.cu)\n",
        "cpp/tensorrt_llm/kernels/leaf/leaf.cu": (
            '#include "tensorrt_llm/alias.h"\n'
            "namespace tensorrt_llm {\n"
            "void unused_ext() {}\n"
            "static void unused_static() {}\n"
            "}\n"
        ),
        "cpp/tensorrt_llm/thop/myOp.cpp": (
            '#include "tensorrt_llm/alias.h"\n'
            "void my_op() { tensorrt_llm::launch_kern(1.0f); }\n"
            'TORCH_LIBRARY_FRAGMENT(trtllm, m) { m.def("my_op", &my_op); }\n'
        ),
        "tensorrt_llm/_torch/modeling_v2/models/qwen/csrc/op.h": "#pragma once\nint mv2_ leaked();\n".replace(
            "mv2_ leaked", "mv2_leaked"
        ),
        "cpp/tensorrt_llm/thop/escape.cpp": (
            '#include "tensorrt_llm/_torch/modeling_v2/models/qwen/csrc/op.h"\n'
            "int call_escape() { return mv2_leaked(); }\n"
        ),
    }
    for rel, txt in files.items():
        full = tmp_path / rel
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(txt, encoding="utf-8")

    co = NativeCheckout(tmp_path)
    idx_en = NativeReferenceIndex(co, enhanced=False)
    idx_eh = NativeReferenceIndex(co, enhanced=True, std_includes_noop=True)

    # 1. Header `using` alias propagates to includer and reaches TORCH_OP
    h_path = "cpp/include/tensorrt_llm/alias.h"
    h_pre = files[h_path].replace("using ComputeScalar = float;", "using ComputeScalar = double;")
    h_fc = idx_en.file_change_facts(h_path, _single_file_diff(h_path, h_pre, files[h_path]))
    h_reach = idx_en.reach(h_fc.facts)
    assert not h_reach.limitation
    assert h_reach.entries == {BindingEntry(TORCH_OP, "trtllm", "", "my_op")}

    # 2. .cu static helper reaches TORCH_OP via kernel_only()
    cu_path = "cpp/tensorrt_llm/kernels/k.cu"
    cu_pre = files[cu_path].replace("x + 1.0f", "x + 2.0f")
    cu_reach = idx_en.reach(
        idx_en.file_change_facts(cu_path, _single_file_diff(cu_path, cu_pre, files[cu_path])).facts
    )
    assert cu_reach.kernel_only() == {BindingEntry(TORCH_OP, "trtllm", "", "my_op")}

    # 3. Dead code: TU-private static allowed in enabled; external-linkage declines in enabled, allowed in enhanced
    lf_path = "cpp/tensorrt_llm/kernels/leaf/leaf.cu"
    lf_static_pre = files[lf_path].replace(
        "static void unused_static() {}", "static void unused_static() { int a = 0; }"
    )
    r_st = idx_en.reach(
        idx_en.file_change_facts(
            lf_path, _single_file_diff(lf_path, lf_static_pre, files[lf_path])
        ).facts
    )
    assert not r_st.limitation and {s.name for s in r_st.dead} == {"unused_static"}

    lf_ext_pre = files[lf_path].replace("void unused_ext() {}", "void unused_ext() { int a = 0; }")
    ext_diff = _single_file_diff(lf_path, lf_ext_pre, files[lf_path])
    assert (
        idx_en.reach(idx_en.file_change_facts(lf_path, ext_diff).facts).category
        == "native_unreachable"
    )
    r_eh = idx_eh.reach(idx_eh.file_change_facts(lf_path, ext_diff).facts)
    assert not r_eh.limitation and {s.name for s in r_eh.dead} == {"unused_ext"}

    # 4. Leaf CMakeLists.txt declines in enabled, boxes into CMakeDirectory in enhanced
    cm_path = "cpp/tensorrt_llm/kernels/leaf/CMakeLists.txt"
    cm_diff = _single_file_diff(cm_path, "# old\nadd_library(leaf_k STATIC)\n", files[cm_path])
    assert idx_en.file_change_facts(cm_path, cm_diff).facts.category == "native_unsupported_file"
    cm_fc = idx_eh.file_change_facts(cm_path, cm_diff)
    assert not cm_fc.facts.limitation
    assert CMakeDirectory("cpp/tensorrt_llm/kernels/leaf") in cm_fc.facts.fallbacks.ordered()

    # 5. Modeling v2 escape outside owner scope declines instead of silently boxing
    mv_path = "tensorrt_llm/_torch/modeling_v2/models/qwen/csrc/op.h"
    mv_diff = _single_file_diff(mv_path, "#pragma once\n", files[mv_path])
    mv_reach = idx_en.reach(idx_en.file_change_facts(mv_path, mv_diff).facts)
    assert mv_reach.category == "native_unreachable"
    assert "escapes" in mv_reach.limitation


def test_step4_python_bridge_ops_classes_and_tool_files(tmp_path: Path) -> None:
    files = {
        "tensorrt_llm/_torch/compilation/utils.py": (
            "import torch\n"
            "def inplace_info():\n"
            "    return {torch.ops.trtllm.my_op.default: {1: 'x'}}\n"
        ),
        "tensorrt_llm/_torch/caller.py": (
            "import torch\n"
            "from torch.library import register_fake\n"
            "@register_fake('trtllm::my_op')\n"
            "def _fake(x): return x\n"
            "def invoke(x):\n"
            "    if x is torch.ops.trtllm.my_op.default:\n"
            "        return x\n"
            "    return torch.ops.trtllm.my_op(x)\n"
        ),
        "tensorrt_llm/_torch/entry_mod.py": (
            "from tensorrt_llm._torch import caller as cmod\ndef top(x): return cmod.invoke(x)\n"
        ),
        "tensorrt_llm/_torch/holder.py": (
            "import torch\n"
            "class Wrapper:\n"
            "    def __init__(self):\n"
            "        self.engine = torch.classes.trtllm.MyEngine()\n"
            "    def go(self):\n"
            "        return self.engine.advance()\n"
            "def unrelated(other):\n"
            "    return other.advance()\n"
        ),
        "tensorrt_llm/nb_user.py": (
            "from tensorrt_llm.bindings.executor import MyConfig\n"
            "def make_cfg(): return MyConfig()\n"
        ),
        "tests/unittest/_torch/helpers/sub_helper.py": (
            "import torch\ndef run_op(x): return torch.ops.trtllm.my_op(x)\n"
        ),
        "tests/unittest/_torch/helpers/mid_helper.py": "from _torch.helpers.sub_helper import run_op\n",
        "tests/unittest/_torch/test_my_op.py": (
            "import torch\n"
            "from _torch.helpers.mid_helper import run_op\n"
            "def test_schema():\n"
            "    return [s for s in torch._C._jit_get_all_schemas()]\n"
            "def test_call(x):\n"
            "    return run_op(x)\n"
        ),
    }
    for rel, txt in files.items():
        full = tmp_path / rel
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(txt, encoding="utf-8")

    br_en = PythonBridge(tmp_path, exclude_untyped=False, members_by_class=False)
    op_entry = BindingEntry(TORCH_OP, "trtllm", "", "my_op")
    op_res = br_en.resolve([op_entry])
    assert not op_res.limitation
    kinds_by_loc = {(r.path, r.line): r.kind for r in op_res.consumers}
    assert kinds_by_loc[("tensorrt_llm/_torch/compilation/utils.py", 3)] == "registration"
    assert kinds_by_loc[("tensorrt_llm/_torch/caller.py", 6)] == "registration"
    assert kinds_by_loc[("tensorrt_llm/_torch/caller.py", 8)] == "call"
    assert op_res.listing_test_paths[op_entry] == {"tests/unittest/_torch/test_my_op.py"}

    # Transitive ToolFile resolution across pytest-root-stripped imports
    tool_boxes = [b for b in op_res.fallbacks.ordered() if isinstance(b, ToolFile)]
    assert len(tool_boxes) == 1
    assert br_en.tool_tests(tool_boxes[0], op_res) == {"tests/unittest/_torch/test_my_op.py"}
    assert not op_res.limitation

    # Cross-file callers via mod.load_attrs (`cmod.invoke`)
    assert br_en.cross_file_callers_of("tensorrt_llm/_torch/caller.py", {"invoke"}) == [
        ("tensorrt_llm/_torch/entry_mod.py", {2}, {"top"})
    ]

    # TORCH_CLASS: enabled keeps untyped `other.advance()`, enhanced excludes it via `held` + BoundClass
    adv_entry = BindingEntry(TORCH_CLASS, "trtllm", "MyEngine", "advance")
    assert len(br_en.resolve([adv_entry]).consumers) == 2
    br_eh = PythonBridge(tmp_path, exclude_untyped=True, members_by_class=True)
    eh_adv = br_eh.resolve([adv_entry])
    assert [r.line for r in eh_adv.consumers] == [6]

    run_entry = BindingEntry(TORCH_CLASS, "trtllm", "MyEngine", "run")
    assert br_en.resolve([run_entry]).category == "native_member_too_generic"
    eh_run = br_eh.resolve([run_entry])
    assert not eh_run.limitation
    assert BoundClass("trtllm.MyEngine") in eh_run.fallbacks.ordered()

    # NANOBIND class resolution
    nb_res = br_en.resolve([BindingEntry(NANOBIND, "executor", "MyConfig", "")])
    assert [r.path for r in nb_res.consumers] == ["tensorrt_llm/nb_user.py"]


def test_step5_end_to_end_selector_borrowing_slot_a_and_witness(tmp_path: Path) -> None:
    # 1. Pure-Python default no_data_policy stays 'file' across off/enabled/enhanced
    assert default_no_data_policy(NATIVE_OFF, analyzed_native=False) == "file"
    assert default_no_data_policy(NATIVE_ENABLED, analyzed_native=False) == "file"
    assert default_no_data_policy(NATIVE_ENHANCED, analyzed_native=False) == "file"
    assert default_no_data_policy(NATIVE_ENABLED, analyzed_native=True) == "functions"
    assert default_no_data_policy(NATIVE_ENHANCED, analyzed_native=True) == "functions"

    repo = tmp_path / "repo"
    files = {
        "cpp/tensorrt_llm/thop/op.cpp": (
            'void my_op() {}\nTORCH_LIBRARY_FRAGMENT(trtllm, m) { m.def("my_op", &my_op); }\n'
        ),
        "tensorrt_llm/mod.py": (
            "import torch\n"
            "def call_op():\n"
            "    return torch.ops.trtllm.my_op()\n"
            "def untouched():\n"
            "    return 1\n"
        ),
    }
    for rel, txt in files.items():
        full = repo / rel
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(txt, encoding="utf-8")

    # Build multi-stage TouchDB testing BorrowedCaptureDB same-backend/GPU-count lending
    sentinel = "tensorrt_llm/w.py"
    filler = {(sentinel, f"f{i}") for i in range(35)}
    l_a10 = tmp_path / "a10.sqlite"
    l_h100 = tmp_path / "h100.sqlite"
    l_trt = tmp_path / "trt.sqlite"
    l_4gpu = tmp_path / "4gpu.sqlite"
    write_leaf_database(
        l_a10,
        stage="A10-PyTorch-1",
        process_uid="u1",
        touches={
            "t.py::test_hit": {("tensorrt_llm/mod.py", "call_op"), COMPILE_TRACED_ANCHOR, *filler},
            "t.py::test_safe": {("tensorrt_llm/mod.py", "untouched"), *filler},
        },
        outcomes={"t.py::test_hit": "passed", "t.py::test_safe": "passed"},
    )
    # H100-PyTorch-1 has <30 funcs (incomplete capture) -> borrows from A10-PyTorch-1!
    write_leaf_database(
        l_h100,
        stage="H100-PyTorch-1",
        process_uid="u2",
        touches={"t.py::test_safe": {("tensorrt_llm/mod.py", "<module>")}},
        outcomes={"t.py::test_safe": "passed"},
    )
    # A10-TRT-1 (different backend) and A10-PyTorch-4_GPUs-1 (different GPU count) must NOT borrow!
    write_leaf_database(
        l_trt,
        stage="A10-TRT-1",
        process_uid="u3",
        touches={"t.py::test_safe": {("tensorrt_llm/mod.py", "<module>")}},
        outcomes={"t.py::test_safe": "passed"},
    )
    write_leaf_database(
        l_4gpu,
        stage="A10-PyTorch-4_GPUs-1",
        process_uid="u4",
        touches={"t.py::test_safe": {("tensorrt_llm/mod.py", "<module>")}},
        outcomes={"t.py::test_safe": "passed"},
    )
    merged_path = tmp_path / "merged.sqlite"
    merge_databases([l_a10, l_h100, l_trt, l_4gpu], merged_path)
    raw_db = TouchDB.open(merged_path)
    bdb = BorrowedCaptureDB(raw_db, sentinel, (), 30, ())
    untrusted_after = bdb.untrusted_tests(sentinel, (), 30, ())
    assert "H100-PyTorch-1/t.py::test_safe" not in untrusted_after
    assert "A10-TRT-1/t.py::test_safe" in untrusted_after
    assert "A10-PyTorch-4_GPUs-1/t.py::test_safe" in untrusted_after

    # End-to-end C++ narrowing in enabled mode
    cpp_path = "cpp/tensorrt_llm/thop/op.cpp"
    cpp_pre = "void my_op() { int old_v = 1; }\n" + files[cpp_path].splitlines()[1] + "\n"
    cpp_diff = _single_file_diff(cpp_path, cpp_pre, files[cpp_path])
    sel = CoverageSelector(raw_db, repo, worker_sentinel=sentinel, native_mode=NATIVE_ENABLED)
    cov = sel.decide([cpp_path], {cpp_path: cpp_diff})
    assert cov.ok
    assert cov.skippable["A10-PyTorch"] == {"t.py::test_safe"}

    # Pre-merge GPU witness check in apply_coverage_tier: Post-Merge-only witness declines library_load_changed
    reg_pre = 'void my_op() {}\nTORCH_LIBRARY_FRAGMENT(trtllm, m) { m.def("other_op", &my_op); }\n'
    reg_diff = _single_file_diff(cpp_path, reg_pre, files[cpp_path])
    pm_leaf = tmp_path / "pm.sqlite"
    write_leaf_database(
        pm_leaf,
        stage="A10-Post-Merge-1",
        process_uid="upm",
        touches={
            "t.py::test_hit": {("tensorrt_llm/mod.py", "call_op"), COMPILE_TRACED_ANCHOR, *filler},
            "t.py::test_safe": {("tensorrt_llm/mod.py", "untouched"), *filler},
        },
        outcomes={"t.py::test_hit": "passed", "t.py::test_safe": "passed"},
    )
    pm_only_path = tmp_path / "pm_only.sqlite"
    merge_databases([pm_leaf], pm_only_path)
    pm_db = TouchDB.open(pm_only_path)
    pm_stage = Stage("A10-Post-Merge-1", "a10", "x86", 1, 1)
    y_idx = SimpleNamespace(blocks=[Block("a10", 0, {}, ["t.py::test_hit", "t.py::test_safe"])])
    pr_in = PRInputs(
        changed_files=[cpp_path], diffs={cpp_path: reg_diff}, raw_diffs={cpp_path: reg_diff}
    )
    tier_pm, note_pm = apply_coverage_tier(
        pr_in,
        [],
        set(),
        {"A10-Post-Merge-1": pm_stage},
        y_idx,
        repo,
        pm_db,
        native_mode=NATIVE_ENABLED,
    )
    assert tier_pm is None and "native_library_load" in note_pm

    # Slot A short-circuit + OpenSearch telemetry
    slot_a_leaf = tmp_path / "slot_a.sqlite"
    write_leaf_database(
        slot_a_leaf,
        stage="A10-PyTorch-1",
        process_uid="usa",
        touches={
            "t.py::test_hit": {("tensorrt_llm/mod.py", "untouched"), *filler},
            f"t.py::test_hit{NATIVE_ENTRIES_CASE_SUFFIX}": {
                (NATIVE_ENTRIES_FILE, "torch_op:trtllm::my_op")
            },
            "t.py::test_safe": {("tensorrt_llm/mod.py", "untouched"), *filler},
        },
        outcomes={"t.py::test_hit": "passed", "t.py::test_safe": "passed"},
    )
    slot_a_merged = tmp_path / "slot_a_m.sqlite"
    merge_databases([slot_a_leaf], slot_a_merged)
    sa_sel = CoverageSelector(
        TouchDB.open(slot_a_merged), repo, worker_sentinel=sentinel, native_mode=NATIVE_ENABLED
    )
    sa_cov = sa_sel.decide([cpp_path], {cpp_path: cpp_diff})
    assert sa_cov.ok and sa_cov.skippable["A10-PyTorch"] == {"t.py::test_safe"}
    nf = _native_fields(
        {
            "native_mode": "enabled",
            "native_impact": [sa_cov.native_files[cpp_path].to_json()],
            "native_impacted_cases": 1,
        }
    )
    assert nf["s_native_status"] == "mapped" and nf["l_native_impacted_cases"] == 1


def test_post5_groovy_native_mode_switch_and_needed_diffs() -> None:
    groovy = (_REPO_ROOT / "jenkins/L0_MergeRequest.groovy").read_text(encoding="utf-8")
    assert re.search(r'@Field\s*\n\s*def\s+CBTS_NATIVE_MODE\s*=\s*"off"', groovy)
    assert "--list-needed-diffs${nativeArgs}" in groovy
    assert "python3 -m cbts.command main cbts_input.json${nativeArgs}" in groovy

    env = dict(os.environ, PYTHONPATH=str(_REPO_ROOT / "jenkins/scripts/cbts"))
    off_out = subprocess.run(
        [sys.executable, "-B", "-m", "cbts.command", "main", "--list-needed-diffs"],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    ).stdout.splitlines()
    en_out = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "cbts.command",
            "main",
            "--list-needed-diffs",
            "--native-mode",
            "enabled",
        ],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    ).stdout.splitlines()
    assert "cpp/**/*" not in off_out
    assert "cpp/**/*" in en_out
    assert "tensorrt_llm/_torch/**/csrc/**/*" in en_out
