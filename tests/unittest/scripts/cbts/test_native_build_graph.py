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
"""Unit tests for `cbts.coverage.collection.native_build_graph` using real ELF builds."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from click.testing import CliRunner

__extra_import_path__ = ["~/jenkins/scripts/cbts"]
from cbts.command.coverage.collection import group as collection_group
from cbts.coverage.collection.native_build_graph import (
    NativeBuildGraph,
    build_native_graph,
    prepare_cmake_file_api,
    restore_symbol,
)

pytestmark = pytest.mark.cpu_only


def _require_cxx() -> tuple[str, str]:
    cxx = shutil.which("g++") or shutil.which("c++")
    ar = shutil.which("ar")
    if not cxx or not ar:
        pytest.skip("g++ and ar are required for native ELF build-graph tests")
    return cxx, ar


def test_build_graph_real_elf_polymorphism_archive_and_init_array(tmp_path: Path) -> None:
    cxx, ar = _require_cxx()
    repo = tmp_path / "repo"
    bdir = repo / "cpp" / "build"
    (repo / "cpp" / "include").mkdir(parents=True)
    (repo / "cpp" / "tensorrt_llm" / "kernels").mkdir(parents=True)
    (repo / "cpp" / "tensorrt_llm" / "thop").mkdir(parents=True)
    (repo / "cpp" / "tensorrt_llm" / "runtime").mkdir(parents=True)
    (repo / "tensorrt_llm" / "_torch" / "modeling_v2" / "models" / "qwen" / "csrc").mkdir(
        parents=True
    )

    qfile = prepare_cmake_file_api(bdir)
    assert qfile.is_file()

    # 1. Polymorphic base header + computed `#include MACRO_HDR`
    base_h = repo / "cpp" / "include" / "base_runner.h"
    base_h.write_text(
        "struct BaseRunner {\n"
        "    virtual ~BaseRunner() = default;\n"
        "    virtual int step(int x) = 0;\n"
        "};\n"
        "BaseRunner* create_runner();\n",
        encoding="utf-8",
    )
    secret_h = repo / "cpp" / "include" / "secret_math.h"
    secret_h.write_text("inline int add_secret(int x) { return x + 7; }\n", encoding="utf-8")

    # 2. Derived class in `derived.cpp` implementing `BaseRunner::step`, plus static `.a` leaf
    archive_leaf_cpp = repo / "cpp" / "tensorrt_llm" / "kernels" / "archive_leaf.cpp"
    archive_leaf_cpp.write_text(
        "int archive_compute(int v) { return v * 3; }\n"
        "void __device_stub__kda_decode_kernel(int* p) { if (p) *p = 1; }\n",
        encoding="utf-8",
    )
    derived_cpp = repo / "cpp" / "tensorrt_llm" / "kernels" / "derived_runner.cpp"
    derived_cpp.write_text(
        '#define TARGET_HDR "secret_math.h"\n'
        '#include "base_runner.h"\n'
        "#include TARGET_HDR\n"
        "int archive_compute(int v);\n"
        "struct DerivedRunner : BaseRunner {\n"
        "    int step(int x) override { return archive_compute(add_secret(x)); }\n"
        "};\n"
        "BaseRunner* create_runner() { return new DerivedRunner(); }\n",
        encoding="utf-8",
    )

    # 3. `op_entry.cpp` registering `"helix_" "op"` via macro concatenation + TorchLibraryInit
    op_entry_cpp = repo / "cpp" / "tensorrt_llm" / "thop" / "op_entry.cpp"
    op_entry_cpp.write_text(
        '#include "base_runner.h"\n'
        "namespace torch {\n"
        "struct Library {\n"
        "    void _def(const char* schema, int (*fn)(int));\n"
        "};\n"
        "namespace detail {\n"
        "struct TorchLibraryInit {\n"
        "    TorchLibraryInit(const char*, void (*fn)(Library&));\n"
        "};\n"
        "}} // namespace torch\n"
        "int run_helix_op(int x) {\n"
        "    BaseRunner* r = create_runner();\n"
        "    int out = r->step(x);\n"
        "    delete r;\n"
        "    return out;\n"
        "}\n"
        '#define OP_PREFIX "helix_"\n'
        "static void TORCH_LIBRARY_init_trtllm(torch::Library& m) {\n"
        '    m._def(OP_PREFIX "op(Tensor x) -> Tensor", &run_helix_op);\n'
        "}\n"
        'static torch::detail::TorchLibraryInit g_reg("trtllm", &TORCH_LIBRARY_init_trtllm);\n',
        encoding="utf-8",
    )

    # 4. Separate sibling target `lora_cache.cpp` WITH a real user static constructor (`C58`)
    lora_cpp = repo / "cpp" / "tensorrt_llm" / "runtime" / "lora_cache.cpp"
    lora_cpp.write_text(
        "int lora_boot_hook() { return 42; }\n"
        "static int g_boot = lora_boot_hook();\n"
        "int get_boot() { return g_boot; }\n",
        encoding="utf-8",
    )

    # 5. Modeling V2 isolated `.so` source
    mv2_cpp = (
        repo
        / "tensorrt_llm"
        / "_torch"
        / "modeling_v2"
        / "models"
        / "qwen"
        / "csrc"
        / "qwen_op.cpp"
    )
    mv2_cpp.write_text('extern "C" int qwen_entry(int x) { return x + 1; }\n', encoding="utf-8")

    # Compile objects into CMake-style `.dir` paths + static `.a`
    obj_derived = bdir / "CMakeFiles" / "kernels_src.dir" / "derived_runner.cpp.o"
    obj_op = bdir / "CMakeFiles" / "th_common.dir" / "op_entry.cpp.o"
    obj_lora = bdir / "CMakeFiles" / "lora_src.dir" / "lora_cache.cpp.o"
    obj_mv2 = bdir / "CMakeFiles" / "mv2_qwen.dir" / "qwen_op.cpp.o"
    obj_leaf_tmp = tmp_path / "archive_leaf.o"
    lib_archive = repo / "cpp" / "tensorrt_llm" / "kernels" / "libprecompiled_leaf.a"
    for p in (obj_derived, obj_op, obj_lora, obj_mv2):
        p.parent.mkdir(parents=True, exist_ok=True)

    inc = f"-I{repo / 'cpp' / 'include'}"
    subprocess.run(
        [cxx, "-std=c++17", "-O1", "-fPIC", "-c", str(archive_leaf_cpp), "-o", str(obj_leaf_tmp)],
        check=True,
    )
    subprocess.run([ar, "rcs", str(lib_archive), str(obj_leaf_tmp)], check=True)
    shutil.copy2(lib_archive, bdir / "libprecompiled_leaf.a")

    subprocess.run(
        [cxx, "-std=c++17", "-O1", "-fPIC", inc, "-c", str(derived_cpp), "-o", str(obj_derived)],
        check=True,
    )
    subprocess.run(
        [cxx, "-std=c++17", "-O1", "-fPIC", inc, "-c", str(op_entry_cpp), "-o", str(obj_op)],
        check=True,
    )
    subprocess.run(
        [cxx, "-std=c++17", "-O1", "-fPIC", "-c", str(lora_cpp), "-o", str(obj_lora)], check=True
    )
    subprocess.run(
        [cxx, "-std=c++17", "-O1", "-fPIC", "-c", str(mv2_cpp), "-o", str(obj_mv2)], check=True
    )

    # Emit CMake File API `codemodel-v2` reply JSONs
    reply = bdir / ".cmake" / "api" / "v1" / "reply"
    reply.mkdir(parents=True, exist_ok=True)
    target_specs = [
        (
            "kernels_src::@1",
            "kernels_src",
            "OBJECT_LIBRARY",
            ["cpp/tensorrt_llm/kernels/derived_runner.cpp"],
            [str(obj_derived.relative_to(bdir))],
            [],
        ),
        (
            "th_common::@2",
            "th_common",
            "SHARED_LIBRARY",
            ["cpp/tensorrt_llm/thop/op_entry.cpp"],
            [str(obj_op.relative_to(bdir)), "libth_common.so"],
            ["kernels_src::@1"],
        ),
        (
            "lora_src::@3",
            "lora_src",
            "OBJECT_LIBRARY",
            ["cpp/tensorrt_llm/runtime/lora_cache.cpp"],
            [str(obj_lora.relative_to(bdir))],
            [],
        ),
        (
            "mv2_qwen::@4",
            "mv2_qwen",
            "SHARED_LIBRARY",
            ["tensorrt_llm/_torch/modeling_v2/models/qwen/csrc/qwen_op.cpp"],
            [str(obj_mv2.relative_to(bdir)), "libtrtllm_mv2_qwen.so"],
            [],
        ),
    ]
    tgt_refs = []
    for tid, name, ttype, srcs, arts, deps in target_specs:
        jname = f"target-{name}.json"
        (reply / jname).write_text(
            json.dumps(
                {
                    "id": tid,
                    "name": name,
                    "type": ttype,
                    "sources": [{"path": s} for s in srcs],
                    "artifacts": [{"path": a} for a in arts],
                    "dependencies": [{"id": d} for d in deps],
                }
            ),
            encoding="utf-8",
        )
        tgt_refs.append({"id": tid, "name": name, "jsonFile": jname})

    (reply / "codemodel-v2-test.json").write_text(
        json.dumps({"configurations": [{"name": "Release", "targets": tgt_refs}]}),
        encoding="utf-8",
    )

    ninja_deps = (
        f"{obj_derived.relative_to(bdir)}: #deps 3, deps mtime 1 (VALID)\n"
        f"    {derived_cpp}\n"
        f"    {base_h}\n"
        f"    {secret_h}\n"
        f"{obj_op.relative_to(bdir)}: #deps 2, deps mtime 1 (VALID)\n"
        f"    {op_entry_cpp}\n"
        f"    {base_h}\n"
        f"{obj_lora.relative_to(bdir)}: #deps 1, deps mtime 1 (VALID)\n"
        f"    {lora_cpp}\n"
        f"{obj_mv2.relative_to(bdir)}: #deps 1, deps mtime 1 (VALID)\n"
        f"    {mv2_cpp}\n"
    )

    graph = build_native_graph(bdir, repo, ninja_deps_text=ninja_deps)

    # Round-trip through `.json.gz`
    gz_path = tmp_path / "native_build_graph.json.gz"
    graph.save_json_gz(gz_path)
    reloaded = NativeBuildGraph.load_json_gz(gz_path)

    # 1) `torch_op:trtllm::helix_op` resolves macro-concatenated `.rodata` string -> `op_entry.cpp`
    #    -> polymorphic `DerivedRunner` (`derived_runner.cpp` + computed `secret_math.h`)!
    touched = reloaded.files_for_portal("torch_op:trtllm::helix_op")
    assert "cpp/tensorrt_llm/thop/op_entry.cpp" in touched
    assert "cpp/include/base_runner.h" in touched
    assert "cpp/tensorrt_llm/kernels/derived_runner.cpp" in touched
    assert "cpp/include/secret_math.h" in touched
    assert "cpp/tensorrt_llm/runtime/lora_cache.cpp" not in touched

    # 2) CUDA kernel stub `__device_stub__kda_decode_kernel` resolves `cuda_kernel:kda_decode_kernel`
    assert reloaded.portal_to_objects.get("cuda_kernel:kda_decode_kernel")

    # 3) `.init_array` static constructor detection:
    #    `lora_cache.cpp` (`static int g_boot = lora_boot_hook()`) IS flagged,
    #    whereas `op_entry.cpp` (`TorchLibraryInit` registration only) is NOT flagged!
    assert "cpp/tensorrt_llm/runtime/lora_cache.cpp" in reloaded.dlopen_initializer_files
    assert "cpp/tensorrt_llm/thop/op_entry.cpp" not in reloaded.dlopen_initializer_files

    # 4) Directed CMake target cone drift checks:
    #    Sibling `lora_cache.cpp` does NOT conflict with `derived_runner.cpp`,
    #    while downstream consumer `op_entry.cpp` (`th_common` -> `kernels_src`) DOES conflict!
    assert not reloaded.has_target_cone_conflict(
        "cpp/tensorrt_llm/kernels/derived_runner.cpp",
        ["cpp/tensorrt_llm/runtime/lora_cache.cpp"],
    )
    assert reloaded.has_target_cone_conflict(
        "cpp/tensorrt_llm/kernels/derived_runner.cpp",
        ["cpp/tensorrt_llm/thop/op_entry.cpp"],
    )
    assert reloaded.has_target_cone_conflict(
        "cpp/tensorrt_llm/kernels/derived_runner.cpp",
        ["cpp/tensorrt_llm/kernels/CMakeLists.txt"],
    )

    # 5) Modeling V2 family isolation & ELF host_arch auto-detection
    assert reloaded.host_archs in ({"x86_64"}, {"aarch64"})
    assert reloaded.mv2_family_files == {
        "qwen": {"tensorrt_llm/_torch/modeling_v2/models/qwen/csrc/qwen_op.cpp"}
    }

    # 6) CLI `--prepare-query` smoke check
    runner = CliRunner()
    cli_bdir = tmp_path / "cli_build"
    res = runner.invoke(
        collection_group,
        [
            "native-build-graph",
            "--build-dir",
            str(cli_bdir),
            "--repo-root",
            str(repo),
            "--prepare-query",
        ],
    )
    assert res.exit_code == 0, res.output
    assert (cli_bdir / ".cmake" / "api" / "v1" / "query" / "codemodel-v2").is_file()


def test_cpu_arch_fusion_with_per_arch_auxiliary_subgraphs() -> None:
    """Verify CPU fusion-first spine (`merge`) + per-CPU-arch `.o` subgraph resolution."""
    g_x86 = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={
            "cpp/tensorrt_llm/thop/shared_op.cpp",
            "cpp/include/avx_simd.h",
        },
        object_files={
            "shared.o": {
                "cpp/tensorrt_llm/thop/shared_op.cpp",
                "cpp/include/avx_simd.h",
            }
        },
        portal_to_objects={"op_name:trtllm::simd_op": {"shared.o"}},
        file_target_cones={"cpp/tensorrt_llm/thop/shared_op.cpp": (("t_x86",), ("t_x86", "t_th"))},
    )
    g_arm = NativeBuildGraph(
        host_archs={"aarch64"},
        known_files={
            "cpp/tensorrt_llm/thop/shared_op.cpp",
            "cpp/include/neon_simd.h",
            "cpp/tensorrt_llm/kernels/sm121_only.cu",
        },
        object_files={
            "shared.o": {
                "cpp/tensorrt_llm/thop/shared_op.cpp",
                "cpp/include/neon_simd.h",
            },
            "sm121.o": {"cpp/tensorrt_llm/kernels/sm121_only.cu"},
        },
        portal_to_objects={
            "op_name:trtllm::simd_op": {"shared.o"},
            "cuda_kernel:sm121_gemm": {"sm121.o"},
        },
        file_target_cones={"cpp/tensorrt_llm/thop/shared_op.cpp": (("t_arm",), ("t_arm", "t_th"))},
        dlopen_initializer_files={"cpp/tensorrt_llm/kernels/sm121_only.cu"},
    )

    fused = NativeBuildGraph.merge([g_x86, g_arm])
    assert fused.host_archs == {"x86_64", "aarch64"}
    # Primary fusion: `known_files`, `dlopen_initializer_files`, and `file_target_cones` unioned!
    assert "cpp/include/avx_simd.h" in fused.known_files
    assert "cpp/include/neon_simd.h" in fused.known_files
    assert "cpp/tensorrt_llm/kernels/sm121_only.cu" in fused.dlopen_initializer_files
    assert fused.file_target_cones["cpp/tensorrt_llm/thop/shared_op.cpp"] == (
        ("t_arm", "t_x86"),
        ("t_arm", "t_th", "t_x86"),
    )

    # Auxiliary per-arch `.o` subgraphs: x86_64 stage sees `avx_simd.h` (not `neon_simd.h`),
    # aarch64 stage sees `neon_simd.h` (not `avx_simd.h`), while arch-only `sm121_gemm` resolves cleanly!
    assert fused.files_for_portal("torch_op:trtllm::simd_op", host_arch="x86_64") == {
        "cpp/tensorrt_llm/thop/shared_op.cpp",
        "cpp/include/avx_simd.h",
    }
    assert fused.files_for_portal("torch_op:trtllm::simd_op", host_arch="aarch64") == {
        "cpp/tensorrt_llm/thop/shared_op.cpp",
        "cpp/include/neon_simd.h",
    }
    assert fused.files_for_portal("cuda_kernel:sm121_gemm", host_arch="aarch64") == {
        "cpp/tensorrt_llm/kernels/sm121_only.cu"
    }
    # Without `host_arch`, falls back to the conservative fused union across both CPU architectures
    assert fused.files_for_portal("torch_op:trtllm::simd_op") == {
        "cpp/tensorrt_llm/thop/shared_op.cpp",
        "cpp/include/avx_simd.h",
        "cpp/include/neon_simd.h",
    }


def test_general_symbol_self_repair_and_sub_tu_function_isolation(tmp_path: Path) -> None:
    """Verify zero-hardcoded symbol self-repair and sub-TU `obj#sym` call-graph precision."""
    # 1) Generic wrapper + ABI tag + compiler clone + ELF version self-repair (zero hardcoded names)
    p1 = restore_symbol(
        "_ZN12tensorrt_llm7kernels31__any_vendor_stub__my_gemm_kernB5cxx11EPf.isra.0@@VERS_1"
    )
    assert p1.had_stub_wrapper
    assert p1.repaired_mangled == "_ZN12tensorrt_llm7kernels12my_gemm_kernEPf"
    assert p1.qualified_name == "tensorrt_llm::kernels::my_gemm_kern"
    assert p1.leaf_name == "my_gemm_kern"

    # 2) Sub-TU function-level isolation on real `g++`-compiled `.o`s:
    #    `shared_util.cpp` defines BOTH `used_helper()` (-> `leaf_a.cpp`) AND
    #    `unused_helper()` (-> `leaf_b.cpp`). Calling `entry_c` (-> `used_helper()`)
    #    must reach `shared_util.cpp` + `leaf_a.cpp`, WITHOUT falsely pulling in `leaf_b.cpp`!
    cxx, _ar = _require_cxx()
    repo = tmp_path / "repo"
    bdir = repo / "cpp" / "build"
    src_dir = repo / "cpp" / "tensorrt_llm" / "common"
    src_dir.mkdir(parents=True)
    obj_dir = bdir / "CMakeFiles" / "common_src.dir"
    obj_dir.mkdir(parents=True)

    leaf_a = src_dir / "leaf_a.cpp"
    leaf_b = src_dir / "leaf_b.cpp"
    util_cpp = src_dir / "shared_util.cpp"
    entry_cpp = src_dir / "entry.cpp"

    leaf_a.write_text("int leaf_a_fn(int x) { return x + 10; }\n", encoding="utf-8")
    leaf_b.write_text("int leaf_b_fn(int x) { return x + 20; }\n", encoding="utf-8")
    util_cpp.write_text(
        "int leaf_a_fn(int);\nint leaf_b_fn(int);\n"
        "int used_helper(int x) { return leaf_a_fn(x); }\n"
        "int unused_helper(int x) { return leaf_b_fn(x); }\n",
        encoding="utf-8",
    )
    entry_cpp.write_text(
        'int used_helper(int);\nextern "C" int entry_portal(int x) { return used_helper(x); }\n',
        encoding="utf-8",
    )

    deps_lines: list[str] = []
    for sp in (leaf_a, leaf_b, util_cpp, entry_cpp):
        op = obj_dir / f"{sp.name}.o"
        subprocess.run(
            [cxx, "-std=c++17", "-O1", "-fPIC", "-c", str(sp), "-o", str(op)], check=True
        )
        deps_lines.append(f"{op.relative_to(bdir)}: #deps 1, deps mtime 1 (VALID)\n    {sp}")

    graph = build_native_graph(bdir, repo, ninja_deps_text="\n".join(deps_lines))
    reached = graph.files_for_portal("portal:libcommon.so:entry_portal")
    assert "cpp/tensorrt_llm/common/entry.cpp" in reached
    assert "cpp/tensorrt_llm/common/shared_util.cpp" in reached
    assert "cpp/tensorrt_llm/common/leaf_a.cpp" in reached
    assert "cpp/tensorrt_llm/common/leaf_b.cpp" not in reached


def test_codemodel_backtrace_graph_drift_isolation_and_weak_hook_detection(tmp_path: Path) -> None:
    """Verify `backtraceGraph` CMake target-cone scoping and non-COMDAT `STB_WEAK` hook extraction."""
    cxx, _ar = _require_cxx()
    repo = tmp_path / "repo"
    cpp_root = repo / "cpp"
    bdir = cpp_root / "build"
    reply_dir = bdir / ".cmake" / "api" / "v1" / "reply"
    reply_dir.mkdir(parents=True)

    kda_dir = cpp_root / "tensorrt_llm" / "kernels" / "kda"
    mla_dir = cpp_root / "tensorrt_llm" / "flash_mla"
    cmake_mod_dir = cpp_root / "cmake" / "modules"
    kda_dir.mkdir(parents=True)
    mla_dir.mkdir(parents=True)
    cmake_mod_dir.mkdir(parents=True)

    for script_p in (
        cpp_root / "CMakeLists.txt",
        cpp_root / "tensorrt_llm" / "kernels" / "CMakeLists.txt",
        kda_dir / "CMakeLists.txt",
        mla_dir / "CMakeLists.txt",
        cmake_mod_dir / "cuda_configuration.cmake",
        cmake_mod_dir / "visual_gen.cmake",
    ):
        script_p.parent.mkdir(parents=True, exist_ok=True)
        script_p.write_text("# cmake\n", encoding="utf-8")

    kda_cpp = kda_dir / "kdaDecode.cpp"
    mla_cpp = mla_dir / "flashMla.cpp"
    kda_cpp.write_text(
        "inline int comdat_inline_helper(int v) { return v + 1; }\n"
        "__attribute__((weak)) int custom_weak_hook(int v) { return v; }\n"
        "int run_kda(int v) { return comdat_inline_helper(v) + custom_weak_hook(v); }\n",
        encoding="utf-8",
    )
    mla_cpp.write_text("int run_mla(int v) { return v * 2; }\n", encoding="utf-8")

    kda_obj = bdir / "CMakeFiles" / "kda_src.dir" / "kdaDecode.cpp.o"
    mla_obj = bdir / "CMakeFiles" / "flash_mla_mod.dir" / "flashMla.cpp.o"
    kda_obj.parent.mkdir(parents=True)
    mla_obj.parent.mkdir(parents=True)
    subprocess.run(
        [cxx, "-std=c++17", "-O1", "-fPIC", "-c", str(kda_cpp), "-o", str(kda_obj)], check=True
    )
    subprocess.run(
        [cxx, "-std=c++17", "-O1", "-fPIC", "-c", str(mla_cpp), "-o", str(mla_obj)], check=True
    )

    (reply_dir / "codemodel-v2-test.json").write_text(
        json.dumps(
            {
                "paths": {"source": str(cpp_root), "build": str(bdir)},
                "configurations": [
                    {
                        "name": "Release",
                        "targets": [
                            {"id": "kda_src::@1", "jsonFile": "target-kda_src.json"},
                            {"id": "th_common::@2", "jsonFile": "target-th_common.json"},
                            {"id": "flash_mla_mod::@3", "jsonFile": "target-flash_mla.json"},
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (reply_dir / "target-kda_src.json").write_text(
        json.dumps(
            {
                "id": "kda_src::@1",
                "name": "kda_src",
                "type": "OBJECT_LIBRARY",
                "paths": {
                    "source": "tensorrt_llm/kernels/kda",
                    "build": "tensorrt_llm/kernels/kda",
                },
                "sources": [{"path": "tensorrt_llm/kernels/kda/kdaDecode.cpp"}],
                "artifacts": [{"path": str(kda_obj.relative_to(bdir))}],
                "backtraceGraph": {
                    "files": [
                        "tensorrt_llm/kernels/kda/CMakeLists.txt",
                        "cmake/modules/cuda_configuration.cmake",
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    (reply_dir / "target-th_common.json").write_text(
        json.dumps(
            {
                "id": "th_common::@2",
                "name": "th_common",
                "type": "SHARED_LIBRARY",
                "paths": {"source": "tensorrt_llm/thop", "build": "tensorrt_llm/thop"},
                "dependencies": [{"id": "kda_src::@1"}],
                "artifacts": [{"path": "libth_common.so"}],
                "backtraceGraph": {"files": ["CMakeLists.txt"]},
            }
        ),
        encoding="utf-8",
    )
    (reply_dir / "target-flash_mla.json").write_text(
        json.dumps(
            {
                "id": "flash_mla_mod::@3",
                "name": "flash_mla_mod",
                "type": "MODULE_LIBRARY",
                "paths": {"source": "tensorrt_llm/flash_mla", "build": "tensorrt_llm/flash_mla"},
                "sources": [{"path": "tensorrt_llm/flash_mla/flashMla.cpp"}],
                "artifacts": [{"path": str(mla_obj.relative_to(bdir))}],
                "backtraceGraph": {
                    "files": [
                        "tensorrt_llm/flash_mla/CMakeLists.txt",
                        "cmake/modules/visual_gen.cmake",
                    ]
                },
            }
        ),
        encoding="utf-8",
    )

    deps_txt = (
        f"{kda_obj.relative_to(bdir)}: #deps 1, deps mtime 1 (VALID)\n    {kda_cpp}\n"
        f"{mla_obj.relative_to(bdir)}: #deps 1, deps mtime 1 (VALID)\n    {mla_cpp}\n"
    )
    graph = build_native_graph(bdir, repo, ninja_deps_text=deps_txt)
    kda_rel = "cpp/tensorrt_llm/kernels/kda/kdaDecode.cpp"

    # CMake scripts stay out of `known_files` (Gate 1 still declines direct PR CMake edits)
    assert "cpp/tensorrt_llm/flash_mla/CMakeLists.txt" not in graph.known_files
    assert "cpp/tensorrt_llm/flash_mla/CMakeLists.txt" in graph.file_target_cones

    # Unrelated sibling `flash_mla/CMakeLists.txt`, `visual_gen.cmake`, and out-of-scope Makefiles do NOT conflict!
    assert not graph.has_target_cone_conflict(
        kda_rel,
        [
            "cpp/tensorrt_llm/flash_mla/CMakeLists.txt",
            "cpp/cmake/modules/visual_gen.cmake",
            "docs/Makefile",
            "cpp/micro_benchmarks/CMakeLists.txt",
        ],
    )
    # Parent directory `CMakeLists.txt`, own `kda/CMakeLists.txt`, shared `.cmake`, and untracked new CMake DO conflict!
    assert graph.has_target_cone_conflict(kda_rel, ["cpp/CMakeLists.txt"])
    assert graph.has_target_cone_conflict(kda_rel, ["cpp/tensorrt_llm/kernels/CMakeLists.txt"])
    assert graph.has_target_cone_conflict(kda_rel, ["cpp/tensorrt_llm/kernels/kda/CMakeLists.txt"])
    assert graph.has_target_cone_conflict(kda_rel, ["cpp/cmake/modules/cuda_configuration.cmake"])
    assert graph.has_target_cone_conflict(kda_rel, ["cpp/tensorrt_llm/brand_new/CMakeLists.txt"])

    # Non-COMDAT `__attribute__((weak))` hook is captured, while ODR COMDAT `inline` helper is excluded!
    assert "custom_weak_hook" in graph.weak_hook_symbols
    assert "comdat_inline_helper" not in graph.weak_hook_symbols


def test_indirect_init_array_ifunc_and_portal_disambiguation(tmp_path: Path) -> None:
    """Verify `.init_array` indirect pointer/vtable traversal, 1-char strings, and `owner_cls | leaf`."""
    from cbts.coverage.collection.native_build_graph import parse_elf_bytes

    cxx, _ar = _require_cxx()
    repo = tmp_path / "repo"
    bdir = repo / "cpp" / "build"
    src_dir = repo / "cpp" / "tensorrt_llm" / "thop"
    src_dir.mkdir(parents=True)
    obj_dir = bdir / "CMakeFiles" / "th_common.dir"
    obj_dir.mkdir(parents=True)

    # 1) Indirect `static` function-pointer + virtual dispatch inside `.init_array` + 1-char `"x"` registration
    ind_cpp = src_dir / "indirect_boot.cpp"
    ind_obj = obj_dir / "indirect_boot.cpp.o"
    ind_cpp.write_text(
        "int hidden_boot_fn() { return 42; }\n"
        "static int (* volatile g_fp)() = &hidden_boot_fn;\n"
        "struct BaseInit { virtual int vboot() = 0; };\n"
        "struct DerivedInit : BaseInit { int vboot() override { return g_fp(); } };\n"
        "static int run_v(BaseInit* b) { return b->vboot(); }\n"
        "static DerivedInit g_der;\n"
        "static int g_run = run_v(&g_der);\n"
        'extern "C" const char* single_char_reg() { return "z"; }\n',
        encoding="utf-8",
    )
    subprocess.run(
        [cxx, "-std=c++17", "-O2", "-fPIC", "-c", str(ind_cpp), "-o", str(ind_obj)], check=True
    )
    facts = parse_elf_bytes(ind_obj.read_bytes(), "indirect_boot.o")
    assert facts is not None
    assert any("hidden_boot_fn" in s for s in facts.init_called_symbols)
    assert "z" in facts.registration_strings

    # 2) `owner_cls | leaf` union in `files_for_portal`: renamed class `PyAlias` with inlined `.f()`
    #    must not stop early on an unrelated `leaf='f'` in another TU!
    g = NativeBuildGraph(
        known_files={"cpp/a_unrel.cpp", "cpp/b_alias.cpp"},
        object_files={
            "a.o": {"cpp/a_unrel.cpp"},
            "b.o": {"cpp/b_alias.cpp"},
        },
        portal_to_objects={
            "sym:f": {"a.o"},
            "op_name:PyAlias": {"b.o"},
        },
    )
    assert g.files_for_portal("portal:bindings.cpython-312-x86_64-linux-gnu.so:PyAlias.f") == {
        "cpp/a_unrel.cpp",
        "cpp/b_alias.cpp",
    }
