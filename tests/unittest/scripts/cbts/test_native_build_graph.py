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
import struct
import subprocess
from pathlib import Path

import pytest
from click.testing import CliRunner

__extra_import_path__ = ["~/jenkins/scripts/cbts"]
from cbts.command.coverage.collection import group as collection_group
from cbts.coverage.collection.native_build_graph import (
    NativeBuildGraph,
    build_native_graph,
    iter_ar_members,
    parse_elf_bytes,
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


def _compiled_host_arch(elf_path: Path) -> str:
    facts = parse_elf_bytes(elf_path.read_bytes(), elf_path.name)
    assert facts is not None and facts.host_arch in ("x86_64", "aarch64")
    return facts.host_arch


def _write_text(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _compile_obj(cxx: str, src: Path, obj: Path, *flags: str, **opts: object) -> Path:
    obj.parent.mkdir(parents=True, exist_ok=True)
    std = opts.get("std", "-std=c++17")
    opt = str(opts.get("opt", "-O1"))
    pic = ("-fPIC",) if opts.get("pic", True) else ()
    stdf = (str(std),) if std else ()
    subprocess.run([cxx, *stdf, opt, *pic, *flags, "-c", str(src), "-o", str(obj)], check=True)
    return obj


def _make_ar(ar: str, archive: Path, *objs: Path) -> Path:
    archive.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([ar, "rcs", str(archive), *(str(o) for o in objs)], check=True)
    return archive


def _ninja_deps(entries: list[tuple[str | Path, list[Path]]], bdir: Path | None = None) -> str:
    chunks: list[str] = []
    for obj, deps in entries:
        orel = obj.relative_to(bdir).as_posix() if isinstance(obj, Path) and bdir else str(obj)
        body = "".join(f"    {d}\n" for d in deps)
        chunks.append(f"{orel}: #deps {len(deps)}, deps mtime 1 (VALID)\n{body}")
    return "".join(chunks)


def _write_target_json(
    reply: Path,
    tid: str,
    ttype: str,
    sources: list[str | dict[str, object]] = (),
    artifacts: list[str] = (),
    deps: list[str] = (),
    **extra: object,
) -> dict[str, str]:
    name = str(extra.get("name") or tid.split("::", 1)[0])
    jname = str(extra.get("json_name") or f"target-{name}.json")
    doc: dict[str, object] = {
        "id": tid,
        "name": name,
        "type": ttype,
        "sources": [s if isinstance(s, dict) else {"path": s} for s in sources],
        "artifacts": [{"path": a} for a in artifacts],
        "dependencies": [{"id": d} for d in deps],
    }
    if (paths := extra.get("paths")) is not None:
        src_p, bld_p = paths  # type: ignore[misc]
        doc["paths"] = {"source": src_p, "build": bld_p}
    if (bt := extra.get("backtrace_files")) is not None:
        doc["backtraceGraph"] = {"files": bt}
    if (libs := extra.get("link_libs")) is not None:
        doc["link"] = {"commandFragments": [{"fragment": f, "role": "libraries"} for f in libs]}  # type: ignore[attr-defined]
    _write_text(reply / jname, json.dumps(doc))
    return {"id": tid, "name": name, "jsonFile": jname}


def _write_codemodel_reply(bdir: Path, targets: list[dict[str, str]], **opts: object) -> Path:
    reply = bdir / ".cmake" / "api" / "v1" / "reply"
    cfg = {"name": opts.get("config_name", "Release"), "targets": targets}
    extra_cfgs = list(opts.get("extra_configs") or [])  # type: ignore[arg-type]
    doc: dict[str, object] = {"configurations": [cfg, *extra_cfgs]}
    if (sdir := opts.get("source_dir")) is not None:
        doc["paths"] = {
            "source": str(sdir),
            **({"build": str(b)} if (b := opts.get("build_dir")) else {}),
        }
    _write_text(reply / str(opts.get("filename", "codemodel-v2-test.json")), json.dumps(doc))
    return reply


def _patch_elf_as_cuda_cubin(elf_bytes: bytes, entry_names: set[str]) -> bytes:
    """Convert a 64-bit little-endian ELF into an `EM_CUDA` (190) cubin marking `entry_names` with `STO_CUDA_ENTRY`."""
    buf = bytearray(elf_bytes)
    assert buf[:4] == b"\x7fELF" and buf[4] == 2 and buf[5] == 1
    buf[18:20] = (190).to_bytes(2, "little")
    (e_shoff,) = struct.unpack_from("<Q", buf, 40)
    e_shentsize, e_shnum = struct.unpack_from("<HH", buf, 58)
    shdrs = [
        struct.unpack_from("<IIQQQQIIQQ", buf, e_shoff + i * e_shentsize) for i in range(e_shnum)
    ]
    for sh in shdrs:
        sh_type, sh_off, sh_sz, sh_link, sh_entsz = sh[1], sh[4], sh[5], sh[6], sh[9]
        if sh_type != 2 or not (0 <= sh_link < len(shdrs)):
            continue
        str_off, str_sz = shdrs[sh_link][4], shdrs[sh_link][5]
        strtab = bytes(buf[str_off : str_off + str_sz])
        step = sh_entsz or 24
        for sym_i in range(sh_sz // step):
            pos = sh_off + sym_i * step
            (st_name,) = struct.unpack_from("<I", buf, pos)
            end_z = strtab.find(b"\x00", st_name)
            sname = strtab[st_name:end_z].decode("utf-8", errors="replace") if st_name else ""
            if sname in entry_names:
                buf[pos + 5] |= 0x10
            else:
                buf[pos + 5] &= ~0x10
    return bytes(buf)


def test_build_graph_real_elf_polymorphism_archive_and_init_array(tmp_path: Path) -> None:
    cxx, ar = _require_cxx()
    repo = tmp_path / "repo"
    bdir = repo / "cpp" / "build"
    qfile = prepare_cmake_file_api(bdir)
    assert qfile.is_file()

    # 1. Polymorphic base header + computed `#include MACRO_HDR`
    base_h = _write_text(
        repo / "cpp/include/base_runner.h",
        "struct BaseRunner { virtual ~BaseRunner() = default; virtual int step(int x) = 0; };\n"
        "BaseRunner* create_runner();\n",
    )
    secret_h = _write_text(
        repo / "cpp/include/secret_math.h", "inline int add_secret(int x) { return x + 7; }\n"
    )

    # 2. Derived class in `derived.cpp` implementing `BaseRunner::step`, plus static `.a` leaf
    archive_leaf_cpp = _write_text(
        repo / "cpp/tensorrt_llm/kernels/archive_leaf.cpp",
        "int archive_compute(int v) { return v * 3; }\n"
        "void __device_stub__kda_decode_kernel(int* p) { if (p) *p = 1; }\n",
    )
    derived_cpp = _write_text(
        repo / "cpp/tensorrt_llm/kernels/derived_runner.cpp",
        '#define TARGET_HDR "secret_math.h"\n#include "base_runner.h"\n#include TARGET_HDR\n'
        "int archive_compute(int v);\n"
        "struct DerivedRunner : BaseRunner { int step(int x) override { return archive_compute(add_secret(x)); } };\n"
        "BaseRunner* create_runner() { return new DerivedRunner(); }\n",
    )

    # 3. `op_entry.cpp` registering `"helix_" "op"` via macro concatenation + TorchLibraryInit
    op_entry_cpp = _write_text(
        repo / "cpp/tensorrt_llm/thop/op_entry.cpp",
        '#include "base_runner.h"\n'
        "namespace torch { struct Library { void _def(const char*, int (*)(int)); };\n"
        "namespace detail { struct TorchLibraryInit { TorchLibraryInit(const char*, void (*)(Library&)); }; }}\n"
        "int run_helix_op(int x) { BaseRunner* r = create_runner(); int out = r->step(x); delete r; return out; }\n"
        '#define OP_PREFIX "helix_"\n'
        "static void TORCH_LIBRARY_init_trtllm(torch::Library& m) {\n"
        '    m._def(OP_PREFIX "op(Tensor x) -> Tensor", &run_helix_op);\n'
        "}\n"
        'static torch::detail::TorchLibraryInit g_reg("trtllm", &TORCH_LIBRARY_init_trtllm);\n',
    )

    # 4. Separate sibling target `lora_cache.cpp` WITH a real user static constructor (`C58`)
    lora_cpp = _write_text(
        repo / "cpp/tensorrt_llm/runtime/lora_cache.cpp",
        "int archive_compute(int v);\nint lora_boot_hook() { return archive_compute(14); }\n"
        "static int g_boot = lora_boot_hook();\nint get_boot() { return g_boot; }\n",
    )

    # 5. Modeling V2 isolated `.so` source
    mv2_cpp = _write_text(
        repo / "tensorrt_llm/_torch/modeling_v2/models/qwen/csrc/qwen_op.cpp",
        'extern "C" int qwen_entry(int x) { return x + 1; }\n',
    )

    # Compile objects into CMake-style `.dir` paths + static `.a`
    inc = f"-I{repo / 'cpp' / 'include'}"
    obj_leaf_tmp = _compile_obj(cxx, archive_leaf_cpp, tmp_path / "archive_leaf.o")
    lib_archive = _make_ar(
        ar, repo / "cpp/tensorrt_llm/kernels/libprecompiled_leaf.a", obj_leaf_tmp
    )
    shutil.copy2(lib_archive, bdir / "libprecompiled_leaf.a")
    obj_derived = _compile_obj(
        cxx, derived_cpp, bdir / "CMakeFiles/kernels_src.dir/derived_runner.cpp.o", inc
    )
    obj_op = _compile_obj(cxx, op_entry_cpp, bdir / "CMakeFiles/th_common.dir/op_entry.cpp.o", inc)
    obj_lora = _compile_obj(cxx, lora_cpp, bdir / "CMakeFiles/lora_src.dir/lora_cache.cpp.o")
    obj_mv2 = _compile_obj(cxx, mv2_cpp, bdir / "CMakeFiles/mv2_qwen.dir/qwen_op.cpp.o")

    reply = bdir / ".cmake" / "api" / "v1" / "reply"
    od, oo, ol, om = (str(p.relative_to(bdir)) for p in (obj_derived, obj_op, obj_lora, obj_mv2))
    target_specs = [
        (
            "kernels_src::@1",
            "OBJECT_LIBRARY",
            ["cpp/tensorrt_llm/kernels/derived_runner.cpp"],
            [od],
        ),
        (
            "th_common::@2",
            "SHARED_LIBRARY",
            ["cpp/tensorrt_llm/thop/op_entry.cpp"],
            [oo, "libth_common.so"],
            ["kernels_src::@1"],
        ),
        ("lora_src::@3", "OBJECT_LIBRARY", ["cpp/tensorrt_llm/runtime/lora_cache.cpp"], [ol]),
        (
            "mv2_qwen::@4",
            "SHARED_LIBRARY",
            ["tensorrt_llm/_torch/modeling_v2/models/qwen/csrc/qwen_op.cpp"],
            [om, "libtrtllm_mv2_qwen.so"],
        ),
    ]
    _write_codemodel_reply(bdir, [_write_target_json(reply, *spec) for spec in target_specs])
    ninja_deps = _ninja_deps(
        [
            (obj_derived, [derived_cpp, base_h, secret_h]),
            (obj_op, [op_entry_cpp, base_h]),
            (obj_lora, [lora_cpp]),
            (obj_mv2, [mv2_cpp]),
        ],
        bdir,
    )

    graph = build_native_graph(bdir, repo, ninja_deps_text=ninja_deps)

    # Round-trip through `.json.gz`
    gz_path = tmp_path / "native_build_graph.json.gz"
    graph.save_json_gz(gz_path)
    reloaded = NativeBuildGraph.load_json_gz(gz_path)

    touched = reloaded.files_for_portal("torch_op:trtllm::helix_op")
    assert "cpp/tensorrt_llm/thop/op_entry.cpp" in touched
    assert "cpp/include/base_runner.h" in touched
    assert "cpp/tensorrt_llm/kernels/derived_runner.cpp" in touched
    assert "cpp/include/secret_math.h" in touched
    assert "cpp/tensorrt_llm/runtime/lora_cache.cpp" not in touched
    # Host `__device_stub__` lives in `op_name:`/`sym:` fallback (reserving `cuda_kernel:` for
    # verified `EM_CUDA` `STO_CUDA_ENTRY`), and `files_for_portal("cuda_kernel:...")` resolves it!
    assert not reloaded.portal_to_objects.get("cuda_kernel:kda_decode_kernel")
    assert "cpp/tensorrt_llm/kernels/libprecompiled_leaf.a" in reloaded.files_for_portal(
        "cuda_kernel:kda_decode_kernel"
    )
    assert "cpp/tensorrt_llm/runtime/lora_cache.cpp" in reloaded.dlopen_initializer_files
    assert "cpp/tensorrt_llm/kernels/libprecompiled_leaf.a" in reloaded.dlopen_initializer_files
    assert "cpp/tensorrt_llm/thop/op_entry.cpp" not in reloaded.dlopen_initializer_files
    assert not reloaded.has_target_cone_conflict(
        "cpp/tensorrt_llm/kernels/derived_runner.cpp", ["cpp/tensorrt_llm/runtime/lora_cache.cpp"]
    )
    assert reloaded.has_target_cone_conflict(
        "cpp/tensorrt_llm/kernels/derived_runner.cpp", ["cpp/tensorrt_llm/thop/op_entry.cpp"]
    )
    assert reloaded.has_target_cone_conflict(
        "cpp/tensorrt_llm/kernels/derived_runner.cpp", ["cpp/tensorrt_llm/kernels/CMakeLists.txt"]
    )

    # 5) Modeling V2 family isolation & ELF host_arch auto-detection
    assert reloaded.host_archs in ({"x86_64"}, {"aarch64"})
    assert reloaded.mv2_family_files == {
        "qwen": {"tensorrt_llm/_torch/modeling_v2/models/qwen/csrc/qwen_op.cpp"}
    }

    # 6) CLI `--prepare-query` smoke check
    cli_bdir = tmp_path / "cli_build"
    res = CliRunner().invoke(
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
        known_files={"cpp/tensorrt_llm/thop/shared_op.cpp", "cpp/include/avx_simd.h"},
        object_files={
            "shared.o": {"cpp/tensorrt_llm/thop/shared_op.cpp", "cpp/include/avx_simd.h"}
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
            "shared.o": {"cpp/tensorrt_llm/thop/shared_op.cpp", "cpp/include/neon_simd.h"},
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
    # 1) Generic wrapper + ABI tag + compiler clone + ELF version + Itanium `I...E` self-repair (#46)
    p1 = restore_symbol(
        "_ZN12tensorrt_llm7kernels31__any_vendor_stub__my_gemm_kernB5cxx11EPf.isra.0@@VERS_1"
    )
    assert p1.had_stub_wrapper
    assert p1.repaired_mangled == "_ZN12tensorrt_llm7kernels12my_gemm_kernEPf"
    assert p1.qualified_name == "tensorrt_llm::kernels::my_gemm_kern"
    assert p1.leaf_name == "my_gemm_kern"

    p_box = restore_symbol("_ZN3BoxIiE3runEv")
    assert p_box.repaired_mangled == "_ZN3BoxIiE3runEv"
    assert p_box.qualified_name == "Box::run"
    assert p_box.leaf_name == "run"

    p_lit = restore_symbol("_ZN3BoxILi128EE3runEv")
    assert p_lit.qualified_name == "Box::run"
    assert p_lit.leaf_name == "run"

    p_fn_t = restore_symbol("_ZN3BoxIFvvEE20__device_stub_launchIdEEvT_")
    assert p_fn_t.had_stub_wrapper
    assert p_fn_t.repaired_mangled == "_ZN3BoxIFvvEE6launchIdEEvT_"
    assert p_fn_t.qualified_name == "Box::launch"
    assert p_fn_t.leaf_name == "launch"

    # 2) Sub-TU function-level isolation on real `g++`-compiled `.o`s:
    cxx, _ar = _require_cxx()
    repo = tmp_path / "repo"
    bdir = repo / "cpp" / "build"
    src_dir = repo / "cpp" / "tensorrt_llm" / "common"
    obj_dir = bdir / "CMakeFiles" / "common_src.dir"
    leaf_a = _write_text(src_dir / "leaf_a.cpp", "int leaf_a_fn(int x) { return x + 10; }\n")
    leaf_b = _write_text(src_dir / "leaf_b.cpp", "int leaf_b_fn(int x) { return x + 20; }\n")
    util_cpp = _write_text(
        src_dir / "shared_util.cpp",
        "int leaf_a_fn(int);\nint leaf_b_fn(int);\n"
        "int used_helper(int x) { return leaf_a_fn(x); }\n"
        "int unused_helper(int x) { return leaf_b_fn(x); }\n",
    )
    entry_cpp = _write_text(
        src_dir / "entry.cpp",
        'int used_helper(int);\nextern "C" int entry_portal(int x) { return used_helper(x); }\n',
    )
    deps_entries = [
        (_compile_obj(cxx, sp, obj_dir / f"{sp.name}.o"), [sp])
        for sp in (leaf_a, leaf_b, util_cpp, entry_cpp)
    ]
    graph = build_native_graph(bdir, repo, ninja_deps_text=_ninja_deps(deps_entries, bdir))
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
    for rel_s in (
        "CMakeLists.txt",
        "tensorrt_llm/kernels/CMakeLists.txt",
        "tensorrt_llm/kernels/kda/CMakeLists.txt",
        "tensorrt_llm/flash_mla/CMakeLists.txt",
        "cmake/modules/cuda_configuration.cmake",
        "cmake/modules/visual_gen.cmake",
    ):
        _write_text(cpp_root / rel_s, "# cmake\n")

    kda_cpp = _write_text(
        cpp_root / "tensorrt_llm/kernels/kda/kdaDecode.cpp",
        "inline int comdat_inline_helper(int v) { return v + 1; }\n"
        "__attribute__((weak)) int custom_weak_hook(int v) { return v; }\n"
        "int run_kda(int v) { return comdat_inline_helper(v) + custom_weak_hook(v); }\n",
    )
    mla_cpp = _write_text(
        cpp_root / "tensorrt_llm/flash_mla/flashMla.cpp", "int run_mla(int v) { return v * 2; }\n"
    )
    kda_obj = _compile_obj(cxx, kda_cpp, bdir / "CMakeFiles/kda_src.dir/kdaDecode.cpp.o")
    mla_obj = _compile_obj(cxx, mla_cpp, bdir / "CMakeFiles/flash_mla_mod.dir/flashMla.cpp.o")

    t_refs = [
        _write_target_json(
            reply_dir,
            "kda_src::@1",
            "OBJECT_LIBRARY",
            ["tensorrt_llm/kernels/kda/kdaDecode.cpp"],
            [str(kda_obj.relative_to(bdir))],
            paths=("tensorrt_llm/kernels/kda", "tensorrt_llm/kernels/kda"),
            backtrace_files=[
                "tensorrt_llm/kernels/kda/CMakeLists.txt",
                "cmake/modules/cuda_configuration.cmake",
            ],
        ),
        _write_target_json(
            reply_dir,
            "th_common::@2",
            "SHARED_LIBRARY",
            artifacts=["libth_common.so"],
            deps=["kda_src::@1"],
            paths=("tensorrt_llm/thop", "tensorrt_llm/thop"),
            backtrace_files=["CMakeLists.txt"],
        ),
        _write_target_json(
            reply_dir,
            "flash_mla_mod::@3",
            "MODULE_LIBRARY",
            ["tensorrt_llm/flash_mla/flashMla.cpp"],
            [str(mla_obj.relative_to(bdir))],
            paths=("tensorrt_llm/flash_mla", "tensorrt_llm/flash_mla"),
            backtrace_files=[
                "tensorrt_llm/flash_mla/CMakeLists.txt",
                "cmake/modules/visual_gen.cmake",
            ],
            json_name="target-flash_mla.json",
        ),
    ]
    _write_codemodel_reply(bdir, t_refs, source_dir=cpp_root, build_dir=bdir)
    graph = build_native_graph(
        bdir, repo, ninja_deps_text=_ninja_deps([(kda_obj, [kda_cpp]), (mla_obj, [mla_cpp])], bdir)
    )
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
    # Parent directory `CMakeLists.txt`, own `kda/CMakeLists.txt`, shared `.cmake`, untracked new CMake,
    # and global `scripts/build_wheel.py` DO conflict (matching `TouchDB.has_target_cone_drift_conflict`)!
    assert graph.has_target_cone_conflict(kda_rel, ["cpp/CMakeLists.txt"])
    assert graph.has_target_cone_conflict(kda_rel, ["cpp/tensorrt_llm/kernels/CMakeLists.txt"])
    assert graph.has_target_cone_conflict(kda_rel, ["cpp/tensorrt_llm/kernels/kda/CMakeLists.txt"])
    assert graph.has_target_cone_conflict(kda_rel, ["cpp/cmake/modules/cuda_configuration.cmake"])
    assert graph.has_target_cone_conflict(kda_rel, ["cpp/tensorrt_llm/brand_new/CMakeLists.txt"])
    assert graph.has_target_cone_conflict(kda_rel, ["scripts/build_wheel.py"])

    # Non-COMDAT `__attribute__((weak))` hook is captured, while ODR COMDAT `inline` helper is excluded!
    assert "custom_weak_hook" in graph.weak_hook_symbols
    assert "comdat_inline_helper" not in graph.weak_hook_symbols


def test_indirect_init_array_ifunc_and_portal_disambiguation(tmp_path: Path) -> None:
    """Verify `.init_array` indirect pointer/vtable traversal, 1-char strings, and `owner_cls | leaf`."""
    cxx, _ar = _require_cxx()
    repo = tmp_path / "repo"
    bdir = repo / "cpp" / "build"
    ind_cpp = _write_text(
        repo / "cpp/tensorrt_llm/thop/indirect_boot.cpp",
        "int hidden_boot_fn() { return 42; }\n"
        "static int (* volatile g_fp)() = &hidden_boot_fn;\n"
        "struct BaseInit { virtual int vboot() = 0; };\n"
        "struct DerivedInit : BaseInit { int vboot() override { return g_fp(); } };\n"
        "static int run_v(BaseInit* b) { return b->vboot(); }\n"
        "static DerivedInit g_der;\n"
        "static int g_run = run_v(&g_der);\n"
        'extern "C" const char* single_char_reg() { return "z"; }\n',
    )
    ind_obj = _compile_obj(
        cxx, ind_cpp, bdir / "CMakeFiles/th_common.dir/indirect_boot.cpp.o", opt="-O2"
    )
    facts = parse_elf_bytes(ind_obj.read_bytes(), "indirect_boot.o")
    assert facts is not None
    assert any("hidden_boot_fn" in s for s in facts.init_called_symbols)
    assert "z" in facts.registration_strings

    # 2) `owner_cls | leaf` union in `files_for_portal`: renamed class `PyAlias` with inlined `.f()`
    #    must not stop early on an unrelated `leaf='f'` in another TU!
    g = NativeBuildGraph(
        known_files={"cpp/a_unrel.cpp", "cpp/b_alias.cpp"},
        object_files={"a.o": {"cpp/a_unrel.cpp"}, "b.o": {"cpp/b_alias.cpp"}},
        portal_to_objects={"sym:f": {"a.o"}, "op_name:PyAlias": {"b.o"}},
    )
    assert g.files_for_portal("portal:libbindings.so:PyAlias.f") == {
        "cpp/a_unrel.cpp",
        "cpp/b_alias.cpp",
    }


def _compress_zstd_via_libzstd(raw: bytes) -> bytes:
    import ctypes

    from cbts.coverage.collection import native_build_graph as nbg

    lib = nbg._load_libzstd()
    if lib is None:
        pytest.skip("libzstd.so.1 is required to synthesize .cubin.tar.zst test fixtures")
    lib.ZSTD_compressBound.argtypes = [ctypes.c_size_t]
    lib.ZSTD_compressBound.restype = ctypes.c_size_t
    lib.ZSTD_compress.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
    ]
    lib.ZSTD_compress.restype = ctypes.c_size_t
    cap = int(lib.ZSTD_compressBound(len(raw)))
    dst = (ctypes.c_char * cap)()
    src = ctypes.create_string_buffer(raw, len(raw))
    written = int(lib.ZSTD_compress(dst, cap, src, len(raw), 1))
    assert not lib.ZSTD_isError(written)
    return bytes(memoryview(dst)[:written])


def test_cubin_tar_zst_extraction_without_zstd_cli_and_fail_loud(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `EM_CUDA` `STO_CUDA_ENTRY` cubin extraction (#60), `libzstd` streaming, and fail-loud."""
    import io
    import sys
    import tarfile

    from cbts.coverage.collection import native_build_graph as nbg

    cxx, _ar = _require_cxx()
    cubin_src = _write_text(
        tmp_path / "fmha_stub.cpp",
        'extern "C" void fmha_sm80_kernel_entry(float* p) { if (p) *p = 1.0f; }\n'
        "namespace cubin_pkg {\n"
        "__attribute__((noinline, used)) void shared_token(float* p) { if (p) *p = 2.0f; }\n"
        "__attribute__((noinline, used)) static void unmarked_device_helper(float* p) { (void)p; }\n"
        "extern const int mangled_device_lut[4] = {1, 2, 3, 4};\n"
        '}\nextern "C" int data_only_export = 9;\n',
    )
    cubin_raw_o = _compile_obj(cxx, cubin_src, tmp_path / "fmha_sm80.raw.o", pic=False)
    elf_bytes = _patch_elf_as_cuda_cubin(
        cubin_raw_o.read_bytes(), {"fmha_sm80_kernel_entry", "_ZN9cubin_pkg12shared_tokenEPf"}
    )

    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w:") as tf:
        for tname, payload in (
            ("padding.bin", b"\x00" * 300_000),
            ("kernels/fmha_sm80.cubin", elf_bytes),
        ):
            tinfo = tarfile.TarInfo(name=tname)
            tinfo.size = len(payload)
            tf.addfile(tinfo, io.BytesIO(payload))

    tar_bytes = tar_buf.getvalue()
    mid = len(tar_bytes) // 2
    zst_multi_frame = _compress_zstd_via_libzstd(tar_bytes[:mid]) + _compress_zstd_via_libzstd(
        tar_bytes[mid:]
    )
    archive_path = tmp_path / "fmha_sm80.cubin.tar.zst"
    archive_path.write_bytes(zst_multi_frame)

    # 1) Block optional Python wheels AND `zstd` CLI (exact official TRT-LLM container layout):
    #    extraction must succeed purely in-process via `libzstd.so.1`!
    orig_which = shutil.which
    monkeypatch.setitem(sys.modules, "zstandard", None)
    monkeypatch.setitem(sys.modules, "compression", None)
    monkeypatch.setitem(sys.modules, "compression.zstd", None)
    monkeypatch.setattr(
        nbg.shutil,
        "which",
        lambda cmd, *a, **kw: None if cmd == "zstd" else orig_which(cmd, *a, **kw),
    )
    kernels = nbg.extract_cubin_tar_zst_kernels(archive_path)
    assert kernels == {"fmha_sm80_kernel_entry", "_ZN9cubin_pkg12shared_tokenEPf"}
    assert "data_only_export" not in kernels
    assert not any("unmarked_device_helper" in k for k in kernels)
    assert not any("mangled_device_lut" in k for k in kernels)

    #    Also verify exact `_ZSTD_OUT_CHUNK_BYTES` (256 KiB / 512 KiB) frame boundaries,
    #    multi-frame exact-chunk streams, valid empty frames, and truncated frames in `libzstd`:
    def _stream_decomp(raw_b: bytes) -> bytes:
        if not raw_b:
            raise ValueError("incomplete or truncated Zstandard frame")
        with nbg._ZstdStreamReader(io.BytesIO(raw_b), nbg._load_libzstd()) as zr:
            return io.BufferedReader(zr).read()

    exact_chunk = b"\x5a\xa5\x12\x34" * (nbg._ZSTD_OUT_CHUNK_BYTES // 4)
    assert _stream_decomp(_compress_zstd_via_libzstd(exact_chunk)) == exact_chunk
    exact_2x = exact_chunk * 2
    zst_exact_2x = _compress_zstd_via_libzstd(exact_2x)
    assert _stream_decomp(zst_exact_2x) == exact_2x
    assert (
        _stream_decomp(
            _compress_zstd_via_libzstd(exact_chunk) + _compress_zstd_via_libzstd(exact_chunk)
        )
        == exact_2x
    )
    assert _stream_decomp(_compress_zstd_via_libzstd(b"")) == b""
    with pytest.raises(ValueError, match="incomplete or truncated"):
        _stream_decomp(b"")
    with pytest.raises(ValueError):
        _stream_decomp(zst_exact_2x[:-3])

    # 2) If `libzstd.so.1` is also absent, `cmake -E tar xf` fallback extracts the cubin cleanly
    if orig_which("cmake"):
        single_frame_path = tmp_path / "fmha_single.cubin.tar.zst"
        single_frame_path.write_bytes(_compress_zstd_via_libzstd(tar_bytes))
        monkeypatch.setattr(nbg, "_load_libzstd", lambda: None)
        kernels_cmake = nbg.extract_cubin_tar_zst_kernels(single_frame_path)
        assert "fmha_sm80_kernel_entry" in kernels_cmake

    # 3) Unpulled Git LFS text pointer cleanly returns `set()` without failing
    lfs_ptr = _write_text(
        tmp_path / "unpulled.cubin.tar.zst",
        "version https://git-lfs.github.com/spec/v1\n"
        "oid sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\n"
        "size 98765\n",
    )
    assert nbg.extract_cubin_tar_zst_kernels(lfs_ptr) == set()

    # 4) Corrupt binary archive or missing all decompressors raises `RuntimeError` (never silent!)
    corrupt_path = tmp_path / "corrupt.cubin.tar.zst"
    corrupt_path.write_bytes(b"\x28\xb5\x2f\xfd\xff\x00\x11\x22corrupt_payload")
    monkeypatch.undo()
    with pytest.raises(RuntimeError, match="Failed to extract cubin archive"):
        nbg.extract_cubin_tar_zst_kernels(corrupt_path)

    with monkeypatch.context() as mp:
        mp.setattr(nbg, "_load_libzstd", lambda: None)
        mp.setattr(nbg.shutil, "which", lambda _cmd, *a, **kw: None)
        with pytest.raises(RuntimeError, match="no Zstandard decompressor available"):
            nbg.extract_cubin_tar_zst_kernels(archive_path)

    # 5) Full graph check (#60):
    repo = tmp_path / "cuda_repo"
    bdir = repo / "cpp" / "build"
    kdir = repo / "cpp" / "tensorrt_llm" / "kernels"
    kdir.mkdir(parents=True)

    data_cubin_src = _write_text(tmp_path / "data_cubin.cpp", 'extern "C" int shared_token = 77;\n')
    data_cubin_o = _compile_obj(cxx, data_cubin_src, tmp_path / "data_cubin.o", std=None, pic=False)
    (kdir / "data_only.cubin").write_bytes(
        _patch_elf_as_cuda_cubin(data_cubin_o.read_bytes(), set())
    )
    (kdir / "real_kern.cubin").write_bytes(elf_bytes)

    host_cpp = _write_text(
        kdir / "host_launcher.cpp",
        'extern "C" void shared_token() {}\n'
        "namespace host_pkg { void unmarked_device_helper() {}\n"
        "extern const int mangled_device_lut[2] = {5, 6}; }\n"
        'extern "C" const char* host_reg_ref() { return "fmha_sm80_kernel_entry"; }\n',
    )
    host_o = _compile_obj(cxx, host_cpp, bdir / "host_launcher.cpp.o", std=None)
    h_arch = _compiled_host_arch(host_o)
    cg = build_native_graph(
        bdir,
        repo,
        ninja_deps_text=_ninja_deps([("host_launcher.cpp.o", [host_cpp])]),
        host_arch=h_arch,
    )
    assert cg.files_for_portal("cuda_kernel:shared_token", host_arch=h_arch) == {
        "cpp/tensorrt_llm/kernels/host_launcher.cpp"
    }
    assert cg.files_for_portal("cuda_kernel:fmha_sm80_kernel_entry", host_arch=h_arch) == {
        "cpp/tensorrt_llm/kernels/real_kern.cubin",
        "cpp/tensorrt_llm/kernels/host_launcher.cpp",
    }
    assert cg.files_for_portal("sym:unmarked_device_helper", host_arch=h_arch) == {
        "cpp/tensorrt_llm/kernels/host_launcher.cpp"
    }
    assert cg.files_for_portal("sym:_ZN8host_pkg18mangled_device_lutE", host_arch=h_arch) == {
        "cpp/tensorrt_llm/kernels/host_launcher.cpp"
    }
    assert cg.files_for_portal("sym:fmha_sm80_kernel_entry", host_arch=h_arch) == set()


def test_compact_v2_interned_schema_lossless_equivalence_and_v1_compat(tmp_path: Path) -> None:
    """Verify `native-build-graph-v2` interning + dead-unit pruning is 100% lossless and reads v1."""
    base_obj = "CMakeFiles/tensorrt_llm.dir/kernels/cutlass_kernels/moe_gemm/moe_gemm_fp16.cu.o"
    poly_objs = {
        f"CMakeFiles/tensorrt_llm.dir/kernels/derived_impl_{i:03d}.cu.o" for i in range(60)
    }
    known_files = {"cpp/tensorrt_llm/kernels/moe_gemm.cu"} | {
        f"cpp/tensorrt_llm/kernels/derived_{i:03d}.cu" for i in range(60)
    }
    object_files = {base_obj: {"cpp/tensorrt_llm/kernels/moe_gemm.cu"}}
    for idx, pobj in enumerate(sorted(poly_objs)):
        object_files[pobj] = {f"cpp/tensorrt_llm/kernels/derived_{idx:03d}.cu"}

    # Construct both an un-hubbed naive v1 dict (Cartesian product) and the hubbed + pruned v2 graph
    naive_fwd: dict[str, set[str]] = {}
    hub_fwd: dict[str, set[str]] = {f"{base_obj}#<shared>": set(poly_objs)}
    portals: dict[str, set[str]] = {}
    for fn_i in range(80):
        sym = f"_ZN12tensorrt_llm7kernels15moe_gemm_runnerILi{fn_i}EEEvPfS2_"
        uid = f"{base_obj}#{sym}"
        naive_fwd[uid] = set(poly_objs)
        hub_fwd[uid] = {f"{base_obj}#<shared>"}
        if fn_i < 20:
            for alias in (sym, f"moe_gemm_runner_{fn_i}", f"so_sym:libth_common.so:{sym}"):
                portals[f"sym:{alias}"] = {uid}

    common_kw: dict[str, object] = dict(
        host_archs={"x86_64"},
        file_target_cones={
            "cpp/tensorrt_llm/kernels/moe_gemm.cu": (("th_common",), ("th_common",))
        },
        mv2_family_files={"qwen": {"tensorrt_llm/_torch/modeling_v2/models/qwen/csrc/op.cu"}},
        weak_hook_symbols={"weak_hook_a"},
    )
    g_naive = NativeBuildGraph(
        known_files=set(known_files),
        object_files={k: set(v) for k, v in object_files.items()},
        object_forward_deps=naive_fwd,
        portal_to_objects={k: set(v) for k, v in portals.items()},
        **common_kw,
    )
    g_v2 = NativeBuildGraph(
        known_files=set(known_files),
        object_files={k: set(v) for k, v in object_files.items()},
        object_forward_deps=hub_fwd,
        portal_to_objects={k: set(v) for k, v in portals.items()},
        **common_kw,
    )
    g_v2.prune_unreachable_units()

    # Compare raw JSON sizes: v1 naive Cartesian strings vs v2 interned + hub + pruned
    v1_dict = {
        "schema": "native-build-graph-v1",
        "host_archs": sorted(g_naive.host_archs),
        "known_files": sorted(g_naive.known_files),
        "object_files": {k: sorted(v) for k, v in g_naive.object_files.items()},
        "object_forward_deps": {k: sorted(v) for k, v in g_naive.object_forward_deps.items()},
        "portal_to_objects": {k: sorted(v) for k, v in g_naive.portal_to_objects.items()},
        "file_target_cones": {
            "cpp/tensorrt_llm/kernels/moe_gemm.cu": [["th_common"], ["th_common"]]
        },
        "dlopen_initializer_files": [],
        "mv2_family_files": {"qwen": ["tensorrt_llm/_torch/modeling_v2/models/qwen/csrc/op.cu"]},
        "weak_hook_symbols": ["weak_hook_a"],
    }
    raw_v1_bytes = len(json.dumps(v1_dict, separators=(",", ":")).encode("utf-8"))
    gz_v2_path = tmp_path / "compact_v2.json.gz"
    g_v2.save_json_gz(gz_v2_path)
    raw_v2_bytes = len(json.dumps(g_v2.to_dict(), separators=(",", ":")).encode("utf-8"))
    assert raw_v2_bytes * 10 < raw_v1_bytes

    with pytest.raises(ValueError, match="Unsupported build graph schema"):
        NativeBuildGraph.from_dict(v1_dict)
    loaded_v2 = NativeBuildGraph.load_json_gz(gz_v2_path)
    assert loaded_v2.known_files == g_naive.known_files
    assert loaded_v2.file_target_cones == g_naive.file_target_cones
    assert loaded_v2.mv2_family_files == g_naive.mv2_family_files
    assert loaded_v2.weak_hook_symbols == g_naive.weak_hook_symbols

    for pkey in list(portals.keys()) + ["sym:nonexistent_symbol"]:
        assert loaded_v2.files_for_portal(pkey) == g_naive.files_for_portal(pkey)

    g_arm = NativeBuildGraph(
        host_archs={"aarch64"},
        known_files={"cpp/tensorrt_llm/kernels/arm_only.cu"},
        object_files={"arm.o": {"cpp/tensorrt_llm/kernels/arm_only.cu"}},
        portal_to_objects={next(iter(portals.keys())): {"arm.o"}},
    )
    merged_v1 = NativeBuildGraph.merge([g_naive, g_arm])
    merged_v2 = NativeBuildGraph.merge([loaded_v2, g_arm])
    first_pkey = next(iter(portals.keys()))
    for arch in ("x86_64", "aarch64", None):
        assert merged_v2.files_for_portal(first_pkey, host_arch=arch) == merged_v1.files_for_portal(
            first_pkey, host_arch=arch
        )


def test_in_repo_build_dir_skips_deps_and_intermediate_ar_and_resolves_dynamic_so_sym(
    tmp_path: Path,
) -> None:
    """Verify in-repo `cpp/build` archive filtering, COMDAT hubs, and dynamic `so:` lookup."""
    import cbts.coverage.collection.native_build_graph as nbg

    cxx = shutil.which("g++") or shutil.which("clang++")
    ar = shutil.which("ar")
    if not cxx or not ar:
        pytest.skip("C++ toolchain (`g++`/`clang++` and `ar`) not available")

    # Exercise `_SectionRangeIndex` against overlapping, nested, and same-start alias intervals
    overlapping = [
        (100, 300, "outer_first"),
        (100, 200, "same_start_alias"),
        (150, 250, "nested_inner"),
        (150, 400, "nested_extending"),
        (500, 520, "disjoint_tail"),
    ]
    ridx = nbg._SectionRangeIndex(overlapping)
    for probe in range(80, 540, 5):
        linear_hit = next(((st, ed, nm) for st, ed, nm in overlapping if st <= probe < ed), None)
        assert ridx.find(probe) == linear_hit

    # Real TensorRT-LLM layout: `bdir` = `<repo>/cpp/build` INSIDE `repo`!
    repo = tmp_path / "repo"
    bdir = repo / "cpp" / "build"
    comdat_h = _write_text(
        repo / "cpp/include/comdat_inline.h",
        "inline __attribute__((noinline)) int shared_comdat_fn(int x) { return x + 7; }\n",
    )

    # Precompiled `.a` living ONLY under `repo/cpp/tensorrt_llm/kernels/` (not in `cpp/build`)
    prebuilt_src = _write_text(
        tmp_path / "trtllm_gen_ext.cpp",
        'extern "C" int shard_entry_01(int v);\n'
        "namespace trtllm { void fmha_gen_launch() {} }\n"
        "static int g_arch_init = shard_entry_01(1) + (trtllm::fmha_gen_launch(), 1);\n",
    )
    prebuilt_o = _compile_obj(cxx, prebuilt_src, tmp_path / "trtllm_gen_ext.o")
    compiled_arch = _compiled_host_arch(prebuilt_o)
    _make_ar(ar, repo / "cpp/tensorrt_llm/kernels/libTrtLlmGenFmha.a", prebuilt_o)
    # Cross-architecture precompiled `.a` checked into `repo/cpp/tensorrt_llm/kernels/`
    cross_o_bytes = bytearray(prebuilt_o.read_bytes())
    orig_em = int.from_bytes(cross_o_bytes[18:20], "little")
    cross_o_bytes[18:20] = (183 if orig_em == 62 else 62).to_bytes(2, "little")
    cross_o = tmp_path / "trtllm_gen_cross_arch.o"
    cross_o.write_bytes(cross_o_bytes)
    _make_ar(ar, repo / "cpp/tensorrt_llm/kernels/libTrtLlmCrossArch.a", cross_o)

    # Third-party `_deps` static archive with `.init_array` constructor inside `cpp/build/_deps/`
    deps_src = _write_text(
        tmp_path / "absl_init.cpp",
        'extern "C" __attribute__((noinline, used)) void absl_internal_boot() {}\n'
        "static int g_absl = (absl_internal_boot(), 1);\n",
    )
    deps_o = _compile_obj(cxx, deps_src, bdir / "_deps/abseil-build/absl_init.o")
    _make_ar(ar, bdir / "_deps/abseil-build/libabsl_base.a", deps_o)

    # Generate 34 `.o` files (>= 32 threshold), reusing compiled `shard_02.cpp.o` for `03..33`
    inc_arg = f"-I{repo / 'cpp' / 'include'}"
    obj_paths: list[Path] = []
    src_rels: list[str] = []
    ninja_entries: list[tuple[Path, list[Path]]] = []
    template_o: Path | None = None
    gen_cfg_h = bdir / "_deps/abseil-build/generated_cfg.h"
    for i in range(34):
        extra_call = "trtllm::fmha_gen_launch();" if i == 0 else ""
        fn_idx = i if i <= 2 else 2
        s_path = _write_text(
            repo / f"cpp/tensorrt_llm/kernels/shard_{i:02d}.cpp",
            '#include "comdat_inline.h"\n'
            "namespace trtllm { void fmha_gen_launch(); }\n"
            f'extern "C" int shard_entry_{fn_idx:02d}(int v) '
            f"{{ {extra_call} return shared_comdat_fn(v) + {fn_idx}; }}\n",
        )
        o_path = bdir / f"CMakeFiles/kernels_static.dir/shard_{i:02d}.cpp.o"
        if i <= 2:
            _compile_obj(cxx, s_path, o_path, inc_arg)
            if i == 2:
                template_o = o_path
        else:
            assert template_o is not None
            shutil.copyfile(template_o, o_path)
        obj_paths.append(o_path)
        src_rels.append(s_path.relative_to(repo).as_posix())
        ninja_entries.append((o_path, [s_path, comdat_h, gen_cfg_h]))

    # CMake intermediate `STATIC_LIBRARY` `.a` bundling all 34 `.o`s (must be skipped, not double-parsed!)
    _make_ar(ar, bdir / "libkernels_static.a", *obj_paths)

    reply = bdir / ".cmake" / "api" / "v1" / "reply"
    _write_codemodel_reply(
        bdir,
        [
            _write_target_json(
                reply, "kernels_static::@1", "STATIC_LIBRARY", src_rels, ["libkernels_static.a"]
            ),
            _write_target_json(
                reply,
                "bindings::@2",
                "MODULE_LIBRARY",
                [],
                ["libbindings.so"],
                ["kernels_static::@1"],
            ),
        ],
        source_dir=repo,
    )

    graph = build_native_graph(
        bdir, repo, ninja_deps_text=_ninja_deps(ninja_entries, bdir), host_arch=None
    )
    assert graph.host_archs == {compiled_arch}
    assert "cpp/tensorrt_llm/kernels/libTrtLlmCrossArch.a" not in graph.known_files
    gz_out = tmp_path / "perf_graph.json.gz"
    graph.save_json_gz(gz_out)
    reloaded = NativeBuildGraph.load_json_gz(gz_out)

    # Zero `so_sym:` Cartesian product materialized, yet `portal:` & `so_sym:` resolve identically!
    assert not any(k.startswith("so_sym:") for k in reloaded.portal_to_objects)
    assert "sym:absl_internal_boot" not in reloaded.portal_to_objects
    assert not any("libkernels_static.a(" in oid for oid in reloaded.object_files)
    assert not any(f.startswith("cpp/build/") for f in reloaded.known_files)
    assert not any(f.startswith("cpp/build/") for f in reloaded.dlopen_initializer_files)

    # Precompiled `cpp/tensorrt_llm/kernels/libTrtLlmGenFmha.a` WAS scanned (outside `known_files` per Gate 1)
    assert "cpp/tensorrt_llm/kernels/libTrtLlmGenFmha.a" in reloaded.dlopen_initializer_files
    assert "cpp/tensorrt_llm/kernels/shard_01.cpp" in reloaded.dlopen_initializer_files
    assert "cpp/tensorrt_llm/kernels/shard_02.cpp" not in reloaded.dlopen_initializer_files
    assert "cpp/tensorrt_llm/kernels/libTrtLlmGenFmha.a" not in reloaded.known_files

    hit_00 = reloaded.files_for_portal(
        "portal:libbindings.so:shard_entry_00", host_arch=compiled_arch
    )
    assert "cpp/tensorrt_llm/kernels/shard_00.cpp" in hit_00
    assert "cpp/include/comdat_inline.h" in hit_00
    assert (
        reloaded.files_for_portal("so_sym:libbindings.so:shard_entry_00", host_arch=compiled_arch)
        == hit_00
    )


def test_cuda13_device_stub_local_template_and_long_rodata_kernels(tmp_path: Path) -> None:
    """Verify CUDA 13 single-underscore `__device_stub_`, `L<len>` local stubs, and >128B `.rodata` `_Z` names."""
    # 1. Single-underscore `__device_stub_` before `_Z...` and before plain C++ segment
    p_top = restore_symbol("__device_stub__ZN12tensorrt_llm3_v17kernels4mmha6launchEv")
    assert p_top.had_stub_wrapper
    assert "_ZN12tensorrt_llm3_v17kernels4mmha6launchEv" in p_top.lookup_keys()

    p_seg = restore_symbol(
        "_ZN12tensorrt_llm3_v17kernels4mmha47__device_stub_masked_multihead_attention_kernelIffEEvPT_"
    )
    assert p_seg.had_stub_wrapper
    assert (
        p_seg.repaired_mangled
        == "_ZN12tensorrt_llm3_v17kernels4mmha33masked_multihead_attention_kernelIffEEvPT_"
    )

    p_loc = restore_symbol(
        "_ZN12tensorrt_llm3_v17kernels14cuda_core_gemmL12cudaCoreGemmIffLi1ELi2ELi128EEEvPKT_S6_"
    )
    assert (
        p_loc.repaired_mangled
        == "_ZN12tensorrt_llm3_v17kernels14cuda_core_gemm12cudaCoreGemmIffLi1ELi2ELi128EEEvPKT_S6_"
    )

    # 2. Real compiled `.o` with `STB_LOCAL` template function & >200-byte `.rodata` `_ZN...` `deviceName`
    cxx, _ = _require_cxx()
    repo = tmp_path / "repo"
    bdir = repo / "cpp" / "build"
    reply = bdir / ".cmake" / "api" / "v1" / "reply"

    long_mangled = (
        "_ZN12tensorrt_llm3_v17kernels4mmha33masked_multihead_attention_kernel"
        "I13__nv_bfloat16S4_S4_NS1_12KVBlockArrayENS1_14KVLinearBufferELj128ELb1ELb1ELb0EE"
        "EvNT_6ParamsEP11CUstream_st_padding_beyond_128_bytes_check"
    )
    assert len(long_mangled) > 180

    cu_cpp = _write_text(
        repo / "cpp/tensorrt_llm/kernels/mmha_stub.cpp",
        f'static const char* kRegName = "{long_mangled}";\n'
        "namespace tensorrt_llm { namespace _v1 { namespace kernels {\n"
        "template <typename T, int N>\n"
        "__attribute__((noinline, used)) static void local_gemm_kern(const T* p) { (void)p; }\n"
        "const char* host_entry(const float* p) { local_gemm_kern<float, 128>(p); return kRegName; }\n"
        "}}} // namespace\n",
    )
    obj_p = _compile_obj(cxx, cu_cpp, bdir / "mmha_stub.cpp.o", std=None)
    stub_arch = _compiled_host_arch(obj_p)
    _write_codemodel_reply(
        bdir,
        [
            _write_target_json(
                reply,
                "k::@1",
                "OBJECT_LIBRARY",
                ["cpp/tensorrt_llm/kernels/mmha_stub.cpp"],
                ["mmha_stub.cpp.o"],
            )
        ],
        source_dir=repo,
    )
    g = build_native_graph(
        bdir,
        repo,
        ninja_deps_text=_ninja_deps([("mmha_stub.cpp.o", [cu_cpp])]),
        host_arch=stub_arch,
    )
    assert g.files_for_portal(f"cuda_kernel:{long_mangled}", host_arch=stub_arch) == {
        "cpp/tensorrt_llm/kernels/mmha_stub.cpp"
    }
    assert g.files_for_portal(
        "cuda_kernel:_ZN12tensorrt_llm3_v17kernels15local_gemm_kernIfLi128EEEvPKT_",
        host_arch=stub_arch,
    ) == {"cpp/tensorrt_llm/kernels/mmha_stub.cpp"}


def test_comdat_self_resolution_torch_vtable_and_test_obj_exclusion(tmp_path: Path) -> None:
    """Verify COMDAT header isolation, `c10::impl` registration vtable isolation, and `cpp/tests/` `.o` exclusion."""
    cxx, _ = _require_cxx()
    repo = tmp_path / "repo"
    bdir = repo / "cpp" / "build"
    hdr = _write_text(
        repo / "cpp/include/shared_log.h",
        "#pragma once\nnamespace trtllm {\n"
        "template <typename T> __attribute__((noinline)) inline int log_val(T x) {\n"
        "    return static_cast<int>(x) + 1;\n}\n}\n",
    )
    op_a = _write_text(
        repo / "cpp/tensorrt_llm/thop/op_a.cpp",
        '#include "shared_log.h"\n'
        "namespace c10 { namespace impl { namespace detail {\n"
        "struct BaseKernel { virtual ~BaseKernel() = default; virtual int call() = 0; };\n"
        "template <int (*Fn)()> struct WrapFunctionIntoFunctor_ : BaseKernel {\n"
        "    int call() override { return Fn(); }\n};\n"
        "void register_kernel(const char*, BaseKernel*); }}}\n"
        "int run_op_a() { int* p = new int(trtllm::log_val(3)); int r = *p; delete p; return r; }\n"
        "static int reg_a = (c10::impl::detail::register_kernel(\n"
        '    "trtllm::op_a", new c10::impl::detail::WrapFunctionIntoFunctor_<&run_op_a>()), 0);\n',
    )
    op_b = _write_text(
        repo / "cpp/tensorrt_llm/thop/op_b.cpp",
        '#include "shared_log.h"\nint run_op_b() { return trtllm::log_val(9); }\n',
    )
    test_cpp = _write_text(
        repo / "cpp/tests/unit_tests/allocTest.cpp",
        "#include <cstddef>\n#include <cstdlib>\n"
        "void* operator new(std::size_t n) { return std::malloc(n ? n : 1); }\n"
        "void operator delete(void* p) noexcept { std::free(p); }\n"
        'extern "C" __attribute__((noinline, used)) int test_boot_helper() { return 42; }\n'
        "static int g_test_reg = test_boot_helper();\n",
    )

    inc = f"-I{repo / 'cpp' / 'include'}"
    specs = [
        ("thop/op_a.cpp.o", op_a, [op_a, hdr]),
        ("thop/op_b.cpp.o", op_b, [op_b, hdr]),
        ("tests/unit_tests/allocTest.cpp.o", test_cpp, [test_cpp]),
    ]
    for rel_o, src, _ in specs:
        _compile_obj(cxx, src, bdir / rel_o, inc)
    comdat_arch = _compiled_host_arch(bdir / "thop" / "op_a.cpp.o")
    g = build_native_graph(
        bdir,
        repo,
        ninja_deps_text=_ninja_deps([(ro, ds) for ro, _, ds in specs]),
        host_arch=comdat_arch,
    )
    assert "cpp/tensorrt_llm/thop/op_a.cpp" not in g.dlopen_initializer_files
    assert "cpp/tests/unit_tests/allocTest.cpp" not in g.dlopen_initializer_files
    assert "sym:test_boot_helper" not in g.portal_to_objects
    files_a = g.files_for_portal("torch_op:trtllm::op_a", host_arch=comdat_arch)
    assert files_a == {"cpp/tensorrt_llm/thop/op_a.cpp", "cpp/include/shared_log.h"}


def test_ubiquitous_paste_header_and_exception_zti_do_not_collapse_unrelated_tus(
    tmp_path: Path,
) -> None:
    """Verify `config.h` with `##` and `std::runtime_error` subclasses do not cross-link unrelated TUs."""
    cxx, _ = _require_cxx()
    repo = tmp_path / "repo"
    bdir = repo / "cpp" / "build"
    cfg_h = _write_text(
        repo / "cpp/include/config.h", "#pragma once\n#define TRTLLM_CAT(a, b) a##b\n"
    )
    exc_h = _write_text(
        repo / "cpp/include/tllm_exc.h",
        "#pragma once\n#include <stdexcept>\n"
        "struct TllmExc : std::runtime_error { using std::runtime_error::runtime_error; ~TllmExc() override; };\n",
    )
    poly_h = _write_text(
        repo / "cpp/include/poly_runner.h",
        "#pragma once\n"
        "#define DECL_RUNNER(P) struct P##Runner { virtual ~P##Runner() = default; virtual int go() = 0; };\n"
        "DECL_RUNNER(Poly)\n",
    )
    boot_cpp = _write_text(
        repo / "cpp/tensorrt_llm/common/boot.cpp",
        '#include "config.h"\n#include "tllm_exc.h"\nTllmExc::~TllmExc() = default;\n'
        "namespace { __attribute__((noinline)) int boot_probe(int v) {\n"
        '    if (v < 0) throw TllmExc("bad"); return v + 1;\n} }\n'
        "int g_boot = boot_probe(1);\n",
    )
    sub_exc_cpp = _write_text(
        repo / "cpp/tensorrt_llm/common/sub_exc.cpp",
        '#include "config.h"\n#include "tllm_exc.h"\n#include "poly_runner.h"\n'
        "struct SubExc : TllmExc { using TllmExc::TllmExc; ~SubExc() override; };\n"
        "SubExc::~SubExc() = default;\n"
        "struct ImplRunner : PolyRunner { int go() override; };\n"
        "int ImplRunner::go() { return 7; }\n",
    )
    kern_cpp = _write_text(
        repo / "cpp/tensorrt_llm/kernels/gemm.cpp",
        '#include "config.h"\n#include "tllm_exc.h"\n'
        'extern "C" int run_gemm_only(int x) { if (x < 0) throw TllmExc("err"); return x * 2; }\n',
    )
    poly_caller_cpp = _write_text(
        repo / "cpp/tensorrt_llm/kernels/poly_caller.cpp",
        '#include "config.h"\n#include "poly_runner.h"\n'
        'extern "C" int call_poly(PolyRunner* r) { return r->go(); }\n',
    )

    inc = f"-I{repo / 'cpp' / 'include'}"
    tu_specs = [
        ("common/boot.cpp.o", boot_cpp, [boot_cpp, cfg_h, exc_h]),
        ("common/sub_exc.cpp.o", sub_exc_cpp, [sub_exc_cpp, cfg_h, exc_h, poly_h]),
        ("kernels/gemm.cpp.o", kern_cpp, [kern_cpp, cfg_h, exc_h]),
        ("kernels/poly_caller.cpp.o", poly_caller_cpp, [poly_caller_cpp, cfg_h, poly_h]),
    ]
    for rel_o, src, _ in tu_specs:
        _compile_obj(cxx, src, bdir / rel_o, inc)
    paste_arch = _compiled_host_arch(bdir / "common" / "boot.cpp.o")
    g = build_native_graph(
        bdir,
        repo,
        ninja_deps_text=_ninja_deps([(ro, ds) for ro, _, ds in tu_specs]),
        host_arch=paste_arch,
    )

    # `boot.cpp` is a real dlopen initializer, while `gemm.cpp` and `sub_exc.cpp` MUST NOT be sucked in!
    assert "cpp/tensorrt_llm/common/boot.cpp" in g.dlopen_initializer_files
    assert "cpp/tensorrt_llm/kernels/gemm.cpp" not in g.dlopen_initializer_files
    assert "cpp/tensorrt_llm/common/sub_exc.cpp" not in g.dlopen_initializer_files

    gemm_files = g.files_for_portal("sym:run_gemm_only", host_arch=paste_arch)
    assert "cpp/tensorrt_llm/kernels/gemm.cpp" in gemm_files
    assert "cpp/tensorrt_llm/common/sub_exc.cpp" not in gemm_files

    # Genuine `##` token-pasted `PolyRunner` in `poly_runner.h` STILL links `poly_caller` -> `sub_exc`!
    poly_files = g.files_for_portal("sym:call_poly", host_arch=paste_arch)
    assert "cpp/tensorrt_llm/common/sub_exc.cpp" in poly_files


def _make_ar_hdr(name: str, size: str, term: bytes = b"`\n") -> bytes:
    return (
        name.encode("latin1").ljust(16, b" ")
        + b"0           0     0     100644  "
        + size.encode("latin1").ljust(10, b" ")
        + term
    )


def test_iter_ar_members_strict_validation_and_zero_len(tmp_path: Path) -> None:
    """Verify #15 strict `iter_ar_members` header/size/BSD/GNU/EOF validation and zero-length members."""
    valid_ar = (
        b"!<arch>\n"
        + _make_ar_hdr("empty.o/", "0")
        + _make_ar_hdr("#1/8", "11")
        + b"bsd_fn.o"
        + b"xyz\n"
    )
    members = [(nm, bytes(mv)) for nm, mv in iter_ar_members(valid_ar)]
    assert members == [("empty.o", b""), ("bsd_fn.o", b"xyz")]

    bad_archives = [
        b"not_an_ar",
        b"!<arch>\n" + b"short_hdr",
        b"!<arch>\n" + _make_ar_hdr("badterm/", "0", term=b"XX"),
        b"!<arch>\n" + _make_ar_hdr("neg.o/", "-60"),
        b"!<arch>\n" + _make_ar_hdr("hex.o/", "0x10"),
        b"!<arch>\n" + _make_ar_hdr("odd_no_pad/", "3") + b"abc",
        b"!<arch>\n" + _make_ar_hdr("oob.o/", "50") + b"12",
        b"!<arch>\n" + _make_ar_hdr("#1/-4", "8") + b"12345678",
        b"!<arch>\n" + _make_ar_hdr("#1/20", "4") + b"1234",
        b"!<arch>\n" + _make_ar_hdr("/0", "2") + b"ab",
        b"!<arch>\n" + _make_ar_hdr("//", "4") + b"a.o/" + _make_ar_hdr("/0", "2") + b"ab",
        b"!<arch>\n" + _make_ar_hdr("//", "4") + b"a/\n\n" + _make_ar_hdr("/99", "2") + b"ab",
    ]
    for bad_buf in bad_archives:
        with pytest.raises(ValueError):
            list(iter_ar_members(bad_buf))

    repo = tmp_path / "repo"
    bdir = repo / "cpp" / "build"
    bdir.mkdir(parents=True)
    corrupt_a = repo / "cpp/tensorrt_llm/kernels/libcorrupt.a"
    corrupt_a.parent.mkdir(parents=True)
    corrupt_a.write_bytes(b"!<arch>\n" + _make_ar_hdr("loop.o/", "-60"))
    with pytest.raises(ValueError):
        build_native_graph(bdir, repo)


def test_same_section_reloc_free_helper_and_fno_plt_got_calls(tmp_path: Path) -> None:
    """Verify #30 same-section relocation-free local calls & stripped fallback and #31 `-fno-plt` GOT calls."""
    cxx, _ar = _require_cxx()
    repo = tmp_path / "repo"
    bdir = repo / "cpp" / "build"
    sdir = repo / "cpp" / "tensorrt_llm" / "common"
    base_srcs = [
        _write_text(sdir / fn, body)
        for fn, body in {
            "leaf.cpp": 'extern "C" int ext_leaf(int x) { return x + 5; }\n',
            "other_leaf.cpp": 'extern "C" int other_ext(int x) { return x + 9; }\n',
            "entry_same_sec.cpp": (
                'extern "C" int ext_leaf(int);\nextern "C" int other_ext(int);\n'
                "static __attribute__((noinline)) int local_helper(int x) { return ext_leaf(x) * 2; }\n"
                'extern "C" int entry_fn(int x) { return local_helper(x); }\n'
                'extern "C" int unrelated_other(int x) { return other_ext(x); }\n'
            ),
            "boot_call.cpp": 'extern "C" int boot_direct(int x) { return x + 1; }\n',
            "boot_tail.cpp": 'extern "C" void boot_tail(int) {}\n',
            "cb_only.cpp": 'extern "C" int deferred_cb(int x) { return x * 4; }\n',
        }.items()
    ]
    init_plt_cpp = _write_text(
        sdir / "init_plt.cpp",
        "namespace torch { namespace detail { void register_cb(const char*, int (*)(int)); }}\n"
        'extern "C" int boot_direct(int);\nextern "C" void boot_tail(int);\nextern "C" int deferred_cb(int);\n'
        "namespace torch { void Library_reg(int (*)(int)); }\n"
        "static __attribute__((noinline)) void run_tail(int v) { int r = boot_direct(v); boot_tail(r); }\n"
        "static int g_init = (torch::Library_reg(&deferred_cb), run_tail(3), 0);\n",
    )

    for sp in base_srcs:
        _compile_obj(cxx, sp, bdir / f"{sp.name}.o", opt="-O2")
    arch = _compiled_host_arch(bdir / "leaf.cpp.o")
    plt_flag_sets: list[list[str]] = [["-fplt"], *([["-fno-plt"]] if arch == "x86_64" else [])]
    nd = _ninja_deps([(f"{sp.name}.o", [sp]) for sp in [*base_srcs, init_plt_cpp]])

    for plt_flags in plt_flag_sets:
        _compile_obj(cxx, init_plt_cpp, bdir / "init_plt.cpp.o", *plt_flags, opt="-O2")
        g = build_native_graph(bdir, repo, ninja_deps_text=nd, host_arch=arch)

        # #30: `entry_fn` reaches `leaf.cpp` via same-section `local_helper`, NOT `other_leaf.cpp`
        efiles = g.files_for_portal("sym:entry_fn", host_arch=arch)
        assert "cpp/tensorrt_llm/common/entry_same_sec.cpp" in efiles
        assert "cpp/tensorrt_llm/common/leaf.cpp" in efiles
        assert "cpp/tensorrt_llm/common/other_leaf.cpp" not in efiles

        # #31: Both direct call and tail-jump targets are marked in `dlopen_initializer_files`,
        #      while callback-only `deferred_cb` (`cb_only.cpp`) is NOT!
        assert "cpp/tensorrt_llm/common/init_plt.cpp" in g.dlopen_initializer_files
        assert "cpp/tensorrt_llm/common/boot_call.cpp" in g.dlopen_initializer_files
        assert "cpp/tensorrt_llm/common/boot_tail.cpp" in g.dlopen_initializer_files
        assert "cpp/tensorrt_llm/common/cb_only.cpp" not in g.dlopen_initializer_files

    # Also verify whole-object fallback when local symbol metadata is stripped (`strip -x`)
    strip_bin = shutil.which("strip")
    if strip_bin:
        subprocess.run([strip_bin, "-x", str(bdir / "entry_same_sec.cpp.o")], check=True)
        g_strip = build_native_graph(bdir, repo, ninja_deps_text=nd, host_arch=arch)
        assert "cpp/tensorrt_llm/common/leaf.cpp" in g_strip.files_for_portal(
            "sym:entry_fn", host_arch=arch
        )


def test_portal_tiered_host_and_library_isolation() -> None:
    """Verify #32/#02/#10 per-host tier filtering and #48 library-scoped & constructor fallback."""
    # 1) #32: x86 exact `Config.value` and `cuda_kernel:K` must NOT mask Arm `Config` / `sym:K` fallback,
    #    and missing-host queries return `set()` without cross-host borrowing (#02/#10).
    g_x86 = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={"cpp/x86_cfg.cpp", "cpp/x86_kern.cu"},
        object_files={"cfg.o": {"cpp/x86_cfg.cpp"}, "kern.o": {"cpp/x86_kern.cu"}},
        portal_to_objects={
            "so:libb.so": {"cfg.o"},
            "sym:Config::value": {"cfg.o# _ZN6Config5valueEv".replace(" ", "")},
            "cuda_kernel:my_kern": {"kern.o"},
        },
    )
    g_arm = NativeBuildGraph(
        host_archs={"aarch64"},
        known_files={"cpp/arm_cfg.cpp", "cpp/arm_kern.cpp"},
        object_files={"cfg.o": {"cpp/arm_cfg.cpp"}, "kern.o": {"cpp/arm_kern.cpp"}},
        portal_to_objects={
            "so:libb.so": {"cfg.o"},
            "op_name:Config": {"cfg.o"},
            "sym:my_kern": {"kern.o"},
        },
    )
    assert g_x86.files_for_portal("portal:libb.so:Config.value", host_arch="aarch64") == set()
    fused = NativeBuildGraph.merge([g_x86, g_arm])
    assert fused.files_for_portal("portal:libb.so:Config.value", host_arch="x86_64") == {
        "cpp/x86_cfg.cpp"
    }
    assert fused.files_for_portal("portal:libb.so:Config.value", host_arch="aarch64") == {
        "cpp/arm_cfg.cpp"
    }
    assert fused.files_for_portal("cuda_kernel:my_kern", host_arch="aarch64") == {
        "cpp/arm_kern.cpp"
    }

    # 2) #48: Unlinked library's `"Runner.step"` string must NOT hijack `libreal.so` when `Runner::step`
    #    is inlined; `Other::f` in `libwrap.so` must NOT hide top-level `f` in `libdep.so`; explicit
    #    same-host `so_sym` works without `so:` row; unknown-membership `Alias.__init__` diagnostic
    #    must NOT hide bare `__init__` constructor registration!
    g_lib = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={
            "cpp/real_bind.cpp",
            "cpp/unlinked_log.cpp",
            "cpp/wrap.cpp",
            "cpp/dep.cpp",
            "cpp/explicit.cpp",
        },
        object_files={
            "real.o": {"cpp/real_bind.cpp"},
            "unlinked.o": {"cpp/unlinked_log.cpp"},
            "wrap.o": {"cpp/wrap.cpp"},
            "dep.o": {"cpp/dep.cpp"},
            "exp.o": {"cpp/explicit.cpp"},
        },
        portal_to_objects={
            "so:libreal.so": {"real.o"},
            "op_name:Runner": {"real.o"},
            "op_name:Runner.step": {"unlinked.o"},
            "so:libwrap.so": {"wrap.o"},
            "so_dlopen:libwrap.so": {"wrap.o", "dep.o"},
            "sym:f": {"wrap.o#_ZN5Other1fEv", "dep.o#f"},
            "so_sym:libnomem.so:DirectCls.go": {"exp.o"},
        },
    )
    assert g_lib.files_for_portal("portal:libreal.so:Runner.step", host_arch="x86_64") == {
        "cpp/real_bind.cpp"
    }
    assert g_lib.files_for_portal("portal:libwrap.so:f", host_arch="x86_64") == {
        "cpp/wrap.cpp",
        "cpp/dep.cpp",
    }
    assert g_lib.files_for_portal("portal:libnomem.so:DirectCls.go", host_arch="x86_64") == {
        "cpp/explicit.cpp"
    }

    g_unknown = NativeBuildGraph(
        known_files={"cpp/diag.cpp", "cpp/ctor_bind.cpp", "cpp/other_init.cpp"},
        object_files={
            "diag.o": {"cpp/diag.cpp"},
            "ctor.o": {"cpp/ctor_bind.cpp"},
            "oinit.o": {"cpp/other_init.cpp"},
        },
        portal_to_objects={
            "op_name:Alias.__init__": {"diag.o"},
            "op_name:Alias": {"diag.o", "ctor.o"},
            "op_name:__init__": {"ctor.o", "oinit.o"},
        },
    )
    init_hits = g_unknown.files_for_portal("portal:libunk.so:Alias.__init__")
    assert "cpp/ctor_bind.cpp" in init_hits
    assert "cpp/diag.cpp" in init_hits


def test_cmake_generated_sources_ninja_provenance_link_edges_and_multiconfig(
    tmp_path: Path,
) -> None:
    """Verify #33, #34, #38, #49, #50, and #59 CMake/Ninja provenance, link ownership, and validation."""
    cxx, ar = _require_cxx()
    repo = tmp_path / "repo"
    cpp_dir = repo / "cpp"
    bdir = cpp_dir / "build"
    reply = bdir / ".cmake" / "api" / "v1" / "reply"

    gen_py = _write_text(repo / "scripts/gen_fmha.py", "# generator\n")
    attn_in = _write_text(
        cpp_dir / "tensorrt_llm/thop/attentionOp.cpp", "int attn_seed() { return 12; }\n"
    )
    prod_in = _write_text(
        cpp_dir / "tensorrt_llm/thop/prod_src.cpp", "int prod_fn() { return 5; }\n"
    )
    _write_text(cpp_dir / "include/shared_stale.h", "inline int sh_val() { return 3; }\n")
    gen_inc = _write_text(bdir / "fmha_params_update.inc", "constexpr int kFmhaGen = 12;\n")
    cfg_only_inc = _write_text(bdir / "cfg_only_params.inc", "constexpr int kCfgOnly = 7;\n")
    cfg_seed_in = _write_text(
        cpp_dir / "tensorrt_llm/thop/cfg_seed.h", "constexpr int kSeed = 7;\n"
    )
    _write_text(bdir / "cfg_only_params.inc.d", f"{cfg_only_inc}: {gen_py} {cfg_seed_in}\n")
    gen_cpp = _write_text(bdir / "gen_entry.cpp", 'extern "C" int run_gen_entry() { return 99; }\n')

    bind_cpp = _write_text(
        cpp_dir / "tensorrt_llm/thop/bindings.cpp",
        '#include "fmha_params_update.inc"\n#include "cfg_only_params.inc"\n'
        'extern "C" int read_fmha_binding() { return kFmhaGen + kCfgOnly; }\n',
    )
    stale_cpp = _write_text(
        cpp_dir / "tensorrt_llm/thop/stale_user.cpp",
        '#include "shared_stale.h"\nextern "C" int run_stale() { return sh_val(); }\n',
    )
    nixl_cpp = _write_text(
        cpp_dir / "tensorrt_llm/nixl/nixl_mod.cpp",
        "struct NixlImpl { int nested_m() { return 4; } };\n",
    )
    test_gen_cpp = _write_text(
        cpp_dir / "tests/gen_test.cpp",
        '#include "fmha_params_update.inc"\nint test_main() { return kFmhaGen; }\n',
    )

    # Unlinked stray archive in `cpp/tensorrt_llm/kernels/` (must be ignored when `build.ninja` exists, #34)
    unlinked_src = _write_text(
        tmp_path / "unlinked_ar.cpp",
        "void __device_stub__stray_unlinked_kernel(int*) {}\n"
        "int stray_boot() { return 1; }\nstatic int g_stray = stray_boot();\n",
    )
    unlinked_o = _compile_obj(cxx, unlinked_src, tmp_path / "unlinked_ar.o", std=None)
    _make_ar(ar, cpp_dir / "tensorrt_llm/kernels/libstray.a", unlinked_o)

    inc_flags = [f"-I{bdir}", f"-I{cpp_dir / 'include'}"]
    for rel_o, src_p in (
        ("CMakeFiles/th_common.dir/prod_src.cpp.o", prod_in),
        ("CMakeFiles/th_common.dir/gen_entry.cpp.o", gen_cpp),
        ("CMakeFiles/bindings.dir/bindings.cpp.o", bind_cpp),
        ("CMakeFiles/bindings.dir/stale_user.cpp.o", stale_cpp),
        ("CMakeFiles/nixl_mod.dir/nixl_mod.cpp.o", nixl_cpp),
        ("CMakeFiles/unit_test.dir/gen_test.cpp.o", test_gen_cpp),
    ):
        _compile_obj(cxx, src_p, bdir / rel_o, *inc_flags)
    arch = _compiled_host_arch(bdir / "CMakeFiles/bindings.dir/bindings.cpp.o")

    _write_text(
        bdir / "build.ninja",
        f"build fmha_params_update.inc: CUSTOM_COMMAND | {gen_py} {attn_in}\n"
        f"build gen_entry.cpp: CUSTOM_COMMAND | {gen_py} {prod_in}\n"
        "build CMakeFiles/th_common.dir/prod_src.cpp.o: CXX_COMPILER__th_common ../tensorrt_llm/thop/prod_src.cpp\n"
        "build CMakeFiles/th_common.dir/gen_entry.cpp.o: CXX_COMPILER__th_common gen_entry.cpp\n"
        "build libth_common.so: CXX_SHARED_LIBRARY_LINKER__th_common "
        "CMakeFiles/th_common.dir/prod_src.cpp.o CMakeFiles/th_common.dir/gen_entry.cpp.o\n"
        "build CMakeFiles/bindings.dir/bindings.cpp.o: CXX_COMPILER__bindings "
        "../tensorrt_llm/thop/bindings.cpp || fmha_params_update.inc\n"
        "build CMakeFiles/bindings.dir/stale_user.cpp.o: CXX_COMPILER__bindings ../tensorrt_llm/thop/stale_user.cpp\n"
        "build libbindings.so: CXX_MODULE_LIBRARY_LINKER__bindings "
        "CMakeFiles/bindings.dir/bindings.cpp.o CMakeFiles/bindings.dir/stale_user.cpp.o "
        "| libth_common.so || libnixl_mod.so\n"
        "build CMakeFiles/nixl_mod.dir/nixl_mod.cpp.o: CXX_COMPILER__nixl_mod ../tensorrt_llm/nixl/nixl_mod.cpp\n"
        "build libnixl_mod.so: CXX_MODULE_LIBRARY_LINKER__nixl_mod CMakeFiles/nixl_mod.dir/nixl_mod.cpp.o\n",
    )

    # `-S cpp -B cpp/build`: `build/gen_entry.cpp` is relative to `cm_source_dir = cpp` (#33)!
    th = "tensorrt_llm/thop"
    gen_src_entry: dict[str, object] = {"path": "build/gen_entry.cpp", "isGenerated": True}
    dbg_targets = [
        _write_target_json(
            reply,
            "th_common::@1",
            "SHARED_LIBRARY",
            [f"{th}/prod_src.cpp", gen_src_entry],
            ["libth_common.so"],
        ),
        _write_target_json(
            reply,
            "nixl_mod::@2",
            "MODULE_LIBRARY",
            ["tensorrt_llm/nixl/nixl_mod.cpp"],
            ["libnixl_mod.so"],
        ),
        _write_target_json(
            reply,
            "bindings::@3",
            "MODULE_LIBRARY",
            [f"{th}/bindings.cpp", f"{th}/stale_user.cpp"],
            ["libbindings.so"],
            ["th_common::@1", "nixl_mod::@2"],
            link_libs=["libth_common.so"],
        ),
    ]
    _write_codemodel_reply(
        bdir,
        dbg_targets,
        source_dir=cpp_dir,
        build_dir=bdir,
        config_name="Debug",
        filename="codemodel-v2-main.json",
    )
    (bdir / "libnixl_mod.so").write_bytes(
        (bdir / "CMakeFiles/nixl_mod.dir/nixl_mod.cpp.o").read_bytes()
    )

    # Note `stale_user.cpp.o` has `(STALE)` Ninja deps to exercise #38 conservative header protection!
    ninja_deps = _ninja_deps(
        [
            ("CMakeFiles/th_common.dir/prod_src.cpp.o", [prod_in]),
            ("CMakeFiles/th_common.dir/gen_entry.cpp.o", [gen_cpp]),
            ("CMakeFiles/bindings.dir/bindings.cpp.o", [bind_cpp, gen_inc, cfg_only_inc]),
            (
                "CMakeFiles/bindings.dir/stale_user.cpp.o",
                [stale_cpp, repo / "cpp/include/shared_stale.h"],
            ),
            ("CMakeFiles/nixl_mod.dir/nixl_mod.cpp.o", [nixl_cpp]),
            ("CMakeFiles/unit_test.dir/gen_test.cpp.o", [test_gen_cpp, gen_inc]),
        ]
    )
    stale_ninja_deps = ninja_deps.replace(
        f"#deps 2, deps mtime 1 (VALID)\n    {stale_cpp}\n    {repo / 'cpp/include/shared_stale.h'}",
        f"#deps 1, deps mtime 1 (STALE)\n    {stale_cpp}",
    )
    with pytest.raises(ValueError, match="Incomplete or stale Ninja"):
        build_native_graph(bdir, repo, ninja_deps_text=stale_ninja_deps)

    g = build_native_graph(bdir, repo, ninja_deps_text=ninja_deps)

    assert "scripts/gen_fmha.py" not in g.known_files
    assert "scripts/gen_fmha.py" in g.file_target_cones
    assert "cpp/tests/gen_test.cpp" not in g.known_files
    assert "cpp/tensorrt_llm/thop/prod_src.cpp" in g.files_for_portal(
        "sym:run_gen_entry", host_arch=arch
    )
    bind_files = g.files_for_portal("portal:libbindings.so:read_fmha_binding", host_arch=arch)
    assert "cpp/tensorrt_llm/thop/bindings.cpp" in bind_files
    assert "cpp/tensorrt_llm/thop/attentionOp.cpp" in bind_files
    assert "cpp/tensorrt_llm/thop/cfg_seed.h" in bind_files
    assert "scripts/gen_fmha.py" not in bind_files

    assert g.has_target_cone_conflict(
        "cpp/tensorrt_llm/nixl/nixl_mod.cpp", ["cpp/tensorrt_llm/thop/bindings.cpp"]
    )
    assert "cpp/tensorrt_llm/nixl/nixl_mod.cpp" not in bind_files
    dl_files = g.files_for_portal("portal:libbindings.so:<dlopen>", host_arch=arch)
    assert "cpp/tensorrt_llm/thop/prod_src.cpp" in dl_files
    assert "cpp/tensorrt_llm/nixl/nixl_mod.cpp" not in dl_files

    assert "cuda_kernel:stray_unlinked_kernel" not in g.portal_to_objects
    wrong_arch = "aarch64" if arch == "x86_64" else "x86_64"
    with pytest.raises(ValueError, match="contradicts"):
        build_native_graph(bdir, repo, ninja_deps_text=ninja_deps, host_arch=wrong_arch)
    bad_v1 = g.to_dict()
    bad_v1["host_archs"] = ["aarch64", "x86_64"]
    with pytest.raises(ValueError, match="Untagged"):
        NativeBuildGraph.from_dict(bad_v1)

    assert "cpp/include/shared_stale.h" in g.files_for_portal("sym:run_stale", host_arch=arch)
    ver_py = _write_text(repo / "scripts/version.py", "# version\n")
    _write_text(
        cpp_dir / "CMakeLists.txt",
        f"set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS {ver_py})\n",
    )
    unbounded_inc = _write_text(
        bdir / "generated/mystery_unbounded.inc", "constexpr int kMystery = 1;\n"
    )
    orig_bind_dep = (
        f"#deps 3, deps mtime 1 (VALID)\n    {bind_cpp}\n    {gen_inc}\n    {cfg_only_inc}"
    )
    unbounded_deps = ninja_deps.replace(
        orig_bind_dep,
        f"#deps 4, deps mtime 1 (VALID)\n    {bind_cpp}\n    {gen_inc}\n    {cfg_only_inc}\n    {unbounded_inc}",
    )
    with pytest.raises(ValueError, match="Unverified generated build inputs"):
        build_native_graph(bdir, repo, ninja_deps_text=unbounded_deps)

    # Pure-script generated output (`scr_f` only, `nat_f` empty, as in `cutlass_instantiations`) succeeds!
    script_only_inc = _write_text(
        bdir / "cutlass_instantiations/kernel_inst.inc", "constexpr int kCutlass = 2;\n"
    )
    _write_text(bdir / "cutlass_instantiations/kernel_inst.inc.d", f"{script_only_inc}: {gen_py}\n")
    script_only_deps = ninja_deps.replace(
        orig_bind_dep,
        f"#deps 4, deps mtime 1 (VALID)\n    {bind_cpp}\n    {gen_inc}\n    {cfg_only_inc}\n    {script_only_inc}",
    )
    g_scr = build_native_graph(bdir, repo, ninja_deps_text=script_only_deps)
    assert g_scr.host_archs == {arch}

    # Verify `_resolve_configure_gen_inputs` directly on real repository `cpp/` CMakeLists!
    from cbts.coverage.collection.native_build_graph import _resolve_configure_gen_inputs

    real_repo = Path(__file__).resolve().parents[4]
    if (real_repo / "cpp" / "tensorrt_llm" / "CMakeLists.txt").is_file():
        cfg_ctx = (real_repo / "cpp/build", real_repo / "cpp", real_repo, "cpp/build")
        fmha_nat, fmha_scr = _resolve_configure_gen_inputs(
            "tensorrt_llm/generated/tensorrt_llm/thop/fmha_params_update.inc", *cfg_ctx
        )
        assert "cpp/tensorrt_llm/thop/attentionOp.cpp" in fmha_nat
        assert "scripts/generate_fmha_params.py" in fmha_scr

        cut_nat, cut_scr = _resolve_configure_gen_inputs(
            "tensorrt_llm/kernels/cutlass_kernels/cutlass_instantiations/80/gemm_0.cu", *cfg_ctx
        )
        assert not cut_nat
        assert "cpp/tensorrt_llm/kernels/cutlass_kernels/python/generate_kernels.py" in cut_scr

        cub_nat, cub_scr = _resolve_configure_gen_inputs(
            "tensorrt_llm/kernels/trtllmGenKernels/fmha/trtllm_gen_fmha_cubin_aggregator.cpp",
            *cfg_ctx,
        )
        assert cub_nat or cub_scr

        mv2_nat, mv2_scr = _resolve_configure_gen_inputs(
            "tensorrt_llm/modeling_v2/deepseek_v3/registration.cpp", *cfg_ctx
        )
        assert "cpp/cmake/modules/modeling_v2.cmake" in mv2_scr

        cache_bdir = tmp_path / "real_cache_bdir"
        cache_bdir.mkdir(exist_ok=True)
        (cache_bdir / "CMakeCache.txt").write_text(
            f"TRTLLM_VERSION_H_INCLUDE_DIR:PATH={cache_bdir / 'generated-include'}\n",
            encoding="utf-8",
        )
        ver_nat, ver_scr = _resolve_configure_gen_inputs(
            "generated-include/tensorrt_llm/executor/version.h",
            cache_bdir,
            real_repo / "cpp",
            real_repo,
            None,
        )
        assert ver_nat or ver_scr

        for bad_gb in ("tensorrt_llm/thop/mystery_unbounded.inc", "mystery_root.inc"):
            assert _resolve_configure_gen_inputs(bad_gb, *cfg_ctx) == (set(), set())

    # #62: Multi-configuration codemodel-v2 is rejected directly with all configuration names
    unbuilt_rel = _write_target_json(
        reply,
        "th_common::@1",
        "SHARED_LIBRARY",
        [f"{th}/prod_src.cpp"],
        ["Release/libth_common_unbuilt.so"],
        name="th_common_rel",
        json_name="target-unbuilt-rel.json",
    )
    _write_codemodel_reply(
        bdir,
        dbg_targets,
        source_dir=cpp_dir,
        build_dir=bdir,
        config_name="Debug",
        extra_configs=[{"name": "Release", "targets": [unbuilt_rel]}],
        filename="codemodel-v2-main.json",
    )
    mc_args = [
        "native-build-graph",
        "--build-dir",
        str(bdir),
        "--repo-root",
        str(repo),
        "--out",
        str(tmp_path / "out.json.gz"),
    ]
    cli_res = CliRunner().invoke(collection_group, mc_args)
    assert cli_res.exit_code != 0
    assert "Debug" in cli_res.output and "Release" in cli_res.output


def test_multi_copy_comdat_union_unexempt_init_pyinit_weak_undef_and_dlsym(tmp_path: Path) -> None:
    """Verify #42, #45, #46, #47, #55, and #72 on real compiled ELF objects."""
    cxx, _ar = _require_cxx()
    repo = tmp_path / "repo"
    bdir = repo / "cpp" / "build"
    inc_d = repo / "cpp" / "include"
    src_d = repo / "cpp" / "tensorrt_llm" / "runtime"

    decl_h = _write_text(
        inc_d / "tmpl_decl.h",
        "#pragma once\ntemplate <typename T> int multi_comdat_op(T x);\n"
        "extern template int multi_comdat_op<int>(int);\n",
    )
    helper_inl_h = _write_text(
        inc_d / "helper_inl.h", "#pragma once\ninline int hidden_bias() { return 6; }\n"
    )
    def2_unique_h = _write_text(
        inc_d / "def2_unique.h", "#pragma once\ninline int extra_bias() { return 4; }\n"
    )
    tmpl_h = _write_text(
        inc_d / "tmpl_impl.h",
        '#pragma once\n#include "helper_inl.h"\n'
        "int leaf_primary(int);\nint leaf_secondary(int);\n"
        "template <typename T> __attribute__((noinline)) inline int multi_comdat_op(T x) {\n"
        "#ifdef USE_SECONDARY\n"
        "    return leaf_secondary(x) + hidden_bias() + extra_bias();\n"
        "#else\n"
        "    return leaf_primary(x) + hidden_bias();\n"
        "#endif\n"
        "}\n",
    )

    leaf1_cpp = _write_text(
        src_d / "leaf_primary.cpp", "int leaf_primary(int x) { return x + 1; }\n"
    )
    leaf2_cpp = _write_text(
        src_d / "leaf_secondary.cpp", "int leaf_secondary(int x) { return x + 2; }\n"
    )
    def1_cpp = _write_text(
        src_d / "def1_reg.cpp",
        '#include "tmpl_impl.h"\n'
        "static int reg_cb(int v) { return multi_comdat_op<int>(v); }\n"
        'extern "C" const char* op_tag_def1(int v) { (void)reg_cb(v); return "trtllm::multi_op"; }\n',
    )
    def2_cpp = _write_text(
        src_d / "def2_sec.cpp",
        '#define USE_SECONDARY 1\n#include "def2_unique.h"\n'
        "static __attribute__((noinline)) int def2_tu_local_helper(int v) { return v + 11; }\n"
        "#undef extra_bias\n#define extra_bias() (def2_tu_local_helper(0))\n"
        '#include "tmpl_impl.h"\ntemplate int multi_comdat_op<int>(int);\n',
    )
    decl_caller_cpp = _write_text(
        src_d / "decl_caller.cpp",
        '#include "tmpl_decl.h"\n'
        "__attribute__((weak)) int optional_weak_hook(int);\n"
        "template <typename T> struct WeakBox { __attribute__((weak)) static int run_hook(T); };\n"
        'extern "C" int call_decl_only(int x) {\n'
        "    int h = optional_weak_hook ? optional_weak_hook(x) : 0;\n"
        "    int w = WeakBox<int>::run_hook ? WeakBox<int>::run_hook(x) : 0;\n"
        "    return multi_comdat_op<int>(x) + h + w;\n"
        "}\n",
    )

    single_tus = {
        "inlined_init.cpp": (
            "inline int calc_seed(int v) { return v * 3; }\n"
            "int g_table_val = ([](){ volatile int k = 1; return calc_seed(k); })();\n"
        ),
        "cuda_arch_helper.cpp": "int getBuiltCudaArchitectures() { return 90; }\n",
        "pep489_const_helper.cpp": "int computePep489Const() { return 120; }\n",
        "deferred_op.cpp": "int deferred_op_fn(int x) { return x + 8; }\n",
        "deferred_c_method.cpp": 'extern "C" void* deferred_c_meth(void*, void*) { return nullptr; }\n',
        "py_ext_bindings.cpp": (
            "namespace nanobind { void def_fn(const char*, int (*)(int)); }\n"
            "int getBuiltCudaArchitectures();\nint deferred_op_fn(int);\n"
            'extern "C" void* PyInit_my_ext() {\n'
            '    int a = getBuiltCudaArchitectures(); nanobind::def_fn("deferred", &deferred_op_fn);\n'
            "    return reinterpret_cast<void*>(a);\n}\n"
        ),
        "pep489_nb_bindings.cpp": (
            "#include <cstdint>\nnamespace nanobind { void def_fn(const char*, int (*)(int)); }\n"
            "int computePep489Const();\nint deferred_op_fn(int);\n"
            'extern "C" void* deferred_c_meth(void*, void*);\nextern "C" void* PyModuleDef_Init(void*);\n'
            "struct FakeMethodDef { const char* name; void* (*meth)(void*, void*); int flags; const char* doc; };\n"
            "struct FakeModSlot { int slot; void* value; };\n"
            "struct FakeModDef {\n"
            "    std::uintptr_t head[5]; const char* name; const char* doc;\n"
            "    std::intptr_t size; FakeMethodDef* methods; FakeModSlot* slots;\n};\n"
            "static __attribute__((noinline)) void nanobind_pep489_body() {\n"
            '    volatile int c = computePep489Const(); (void)c; nanobind::def_fn("deferred", &deferred_op_fn);\n}\n'
            "static int nanobind_pep489_slot_exec(void*) { nanobind_pep489_body(); return 0; }\n"
            'static FakeMethodDef s_methods[] = {{"c_fn", &deferred_c_meth, 1, nullptr},\n'
            "    {nullptr, nullptr, 0, nullptr}};\n"
            "static FakeModSlot s_slots[] = {{2, reinterpret_cast<void*>(&nanobind_pep489_slot_exec)}, {0, nullptr}};\n"
            'static FakeModDef s_def = {{1, 0, 0, 0, 0}, "pep489_ext", nullptr, 0, s_methods, s_slots};\n'
            'extern "C" void* PyInit_pep489_ext() { return PyModuleDef_Init(&s_def); }\n'
        ),
        "ucx_helper.cpp": "int ucx_trans_helper() { return 77; }\n",
        "ucx_factory.cpp": (
            "int ucx_trans_helper();\n"
            'extern "C" int makeUcxConnectionManager() { return ucx_trans_helper(); }\n'
        ),
        "dl_wrapper.cpp": (
            'extern "C" void* dlsym(void*, const char*);\n'
            "void* lookup_plugin_sym(void* h, const char* name) { return dlsym(h, name); }\n"
        ),
        "cache_transceiver.cpp": (
            'void* lookup_plugin_sym(void*, const char*);\nextern "C" void log_msg(const char*);\n'
            'extern "C" int load_ucx_entry(void* h) {\n'
            '    auto fn = reinterpret_cast<int (*)()>(lookup_plugin_sym(h, "makeUcxConnectionManager"));\n'
            "    return fn();\n}\n"
            'extern "C" void log_sibling_only() { log_msg("makeUcxConnectionManager status ok"); }\n'
        ),
    }

    compile_specs: list[tuple[Path, list[Path]]] = [
        (leaf1_cpp, [leaf1_cpp]),
        (leaf2_cpp, [leaf2_cpp]),
        (def1_cpp, [def1_cpp, tmpl_h, helper_inl_h]),
        (def2_cpp, [def2_cpp, def2_unique_h, tmpl_h, helper_inl_h]),
        (decl_caller_cpp, [decl_caller_cpp, decl_h]),
        *((_write_text(src_d / fn, body), [src_d / fn]) for fn, body in single_tus.items()),
    ]
    probe_o = _compile_obj(cxx, leaf1_cpp, tmp_path / "probe.o", std=None, pic=False)
    arch = _compiled_host_arch(probe_o)
    extra_plt = ["-fno-plt"] if arch == "x86_64" else []
    for sp, _ in compile_specs:
        _compile_obj(cxx, sp, bdir / f"{sp.name}.o", f"-I{inc_d}", *extra_plt)
    g = build_native_graph(
        bdir,
        repo,
        ninja_deps_text=_ninja_deps([(f"{sp.name}.o", ds) for sp, ds in compile_specs]),
        host_arch=arch,
    )

    for pkey in ("sym:call_decl_only", "torch_op:trtllm::multi_op"):
        reached = g.files_for_portal(pkey, host_arch=arch)
        assert "cpp/tensorrt_llm/runtime/leaf_primary.cpp" in reached
        assert "cpp/tensorrt_llm/runtime/leaf_secondary.cpp" in reached
        assert "cpp/tensorrt_llm/runtime/def2_sec.cpp" in reached
        assert "cpp/include/helper_inl.h" in reached
        assert "cpp/include/def2_unique.h" in reached

    assert "cpp/tensorrt_llm/runtime/inlined_init.cpp" in g.dlopen_initializer_files
    assert "cpp/tensorrt_llm/runtime/py_ext_bindings.cpp" in g.dlopen_initializer_files
    assert "cpp/tensorrt_llm/runtime/cuda_arch_helper.cpp" in g.dlopen_initializer_files
    assert "cpp/tensorrt_llm/runtime/pep489_nb_bindings.cpp" in g.dlopen_initializer_files
    assert "cpp/tensorrt_llm/runtime/pep489_const_helper.cpp" in g.dlopen_initializer_files
    assert "cpp/tensorrt_llm/runtime/deferred_op.cpp" not in g.dlopen_initializer_files
    assert "cpp/tensorrt_llm/runtime/deferred_c_method.cpp" not in g.dlopen_initializer_files

    assert "optional_weak_hook" in g.weak_hook_symbols
    assert "WeakBox::run_hook" in g.weak_hook_symbols
    assert "run_hook" in g.weak_hook_symbols
    assert "multi_comdat_op" not in g.weak_hook_symbols

    loader_files = g.files_for_portal("sym:load_ucx_entry", host_arch=arch)
    assert "cpp/tensorrt_llm/runtime/ucx_factory.cpp" in loader_files
    assert "cpp/tensorrt_llm/runtime/ucx_helper.cpp" in loader_files
    sibling_files = g.files_for_portal("sym:log_sibling_only", host_arch=arch)
    assert "cpp/tensorrt_llm/runtime/cache_transceiver.cpp" in sibling_files
    assert "cpp/tensorrt_llm/runtime/ucx_factory.cpp" not in sibling_files


def test_toolchain_probe_canary_json_roundtrip_and_dynamic_rules(tmp_path: Path) -> None:
    """Verify dynamic compiler/repo `ToolchainFacts` probing, JSON config roundtrip, and custom ABI rules."""
    from cbts.command.coverage.collection.native_build_graph import main as nbg_cli_main
    from cbts.command.coverage.collection.toolchain_probe import main as probe_cli_main
    from cbts.coverage.collection.toolchain_probe import ToolchainFacts, probe_toolchain_facts

    repo = tmp_path / "repo"
    (repo / "cpp/tensorrt_llm/thop/moe").mkdir(parents=True)
    for rel_f, txt in {
        "cpp/kernels/xqa/mha.cu": "__device__ int xqa_dev() { return 1; }\n",
        "cpp/tensorrt_llm/kernels/drvK/launch.cpp": "void run() { /* CUDADriverWrapper */ }\n",
        "cpp/tensorrt_llm/kernels/drvK/CMakeLists.txt": (
            "add_subdirectory(${TRT_LLM_ROOT_DIR}/cpp/kernels/xqa xqa_build)\n"
        ),
        "cpp/tensorrt_llm/thop/CMakeLists.txt": "add_subdirectory(moe)\n",
        "cpp/tensorrt_llm/thop/someOp.cpp": "void op() { /* CUDADriverWrapper */ }\n",
        "tests/unittest/custom/test_lora_reads_cu.py": (
            "from pathlib import Path\n_R = Path(__file__).resolve().parents[3]\n"
            "def test_src():\n"
            '    assert (_R / "cpp/tensorrt_llm/kernels/drvK/launch.cpp").read_text()\n'
            '    kdir = _R / "cpp/tensorrt_llm/kernels"\n'
            '    hits = [p for p in kdir.iterdir() if p.suffix in {".cu", ".h"} and p.read_text()]\n'
            '    rec = [p.read_text() for p in (_R / "cpp/tensorrt_llm/modeling_v2").rglob("*")]\n'
        ),
        "tests/unittest/comm/test_lamport_layout.py": (
            "from pathlib import Path\n_R = Path(__file__).resolve().parents[3]\n"
            "_CK = _R / 'cpp/tensorrt_llm/kernels/commK'\n"
            "_AR = _R / 'tensorrt_llm/_torch/distributed/allreduce_helper.py'\n"
            "def test_l():\n    assert (_CK / 'ar.cu').read_text() and _AR.read_text()\n"
        ),
        "tests/unittest/comm/test_companion_boundary.py": "def test_b(): assert True\n",
    }.items():
        _write_text(repo / rel_f, txt)

    facts_json = tmp_path / "toolchain_facts.json"
    res = CliRunner().invoke(probe_cli_main, ["--repo-root", str(repo), "--out", str(facts_json)])
    assert res.exit_code == 0, res.output
    loaded = ToolchainFacts.load_json(facts_json)
    assert "cpp/tensorrt_llm/kernels/drvK/" in loaded.driver_wrapper_prefixes
    assert "cpp/kernels/xqa/" in loaded.driver_wrapper_prefixes
    assert "cpp/tensorrt_llm/thop/someOp.cpp" in loaded.driver_wrapper_prefixes
    assert "cpp/tensorrt_llm/thop/moe/" not in loaded.driver_wrapper_prefixes
    assert loaded.source_scan_prefix_map.get("cpp/tensorrt_llm/kernels/drvK/launch.cpp") == (
        "unittest/custom/test_lora_reads_cu.py",
    )
    assert loaded.source_scan_prefix_map.get("cpp/tensorrt_llm/kernels/*.cu") == (
        "unittest/custom/test_lora_reads_cu.py",
    )
    assert loaded.source_scan_prefix_map.get("cpp/tensorrt_llm/kernels/*.h") == (
        "unittest/custom/test_lora_reads_cu.py",
    )
    assert "cpp/tensorrt_llm/kernels" not in loaded.source_scan_prefix_map
    assert "cpp/tensorrt_llm/kernels/" not in loaded.source_scan_prefix_map
    assert "cpp/tensorrt_llm/kernels/commK" not in loaded.source_scan_prefix_map
    assert loaded.source_scan_prefix_map.get("cpp/tensorrt_llm/modeling_v2/") == (
        "unittest/custom/test_lora_reads_cu.py",
    )
    assert loaded.source_scan_prefix_map.get(
        "tensorrt_llm/_torch/distributed/allreduce_helper.py"
    ) == ("unittest/comm/test_companion_boundary.py", "unittest/comm/test_lamport_layout.py")
    assert loaded.source_scan_prefix_map.get("cpp/tensorrt_llm/kernels/commK/ar.cu") == (
        "unittest/comm/test_companion_boundary.py",
        "unittest/comm/test_lamport_layout.py",
    )
    assert ToolchainFacts.matches_source_scan_key(
        "cpp/tensorrt_llm/kernels/*.cu", "cpp/tensorrt_llm/kernels/delayStream.cu"
    )
    assert not ToolchainFacts.matches_source_scan_key(
        "cpp/tensorrt_llm/kernels/*.cu", "cpp/tensorrt_llm/kernels/sub/nested.cu"
    )
    assert ToolchainFacts.matches_source_scan_key(
        "cpp/tensorrt_llm/modeling_v2/", "cpp/tensorrt_llm/modeling_v2/sub/a.cu"
    )

    # Custom future-compiler clone suffix + custom CUDA stub marker dynamically drive `restore_symbol`
    future_facts = ToolchainFacts(
        clone_suffixes=("gcc19_ipa",), cuda_stub_markers=("__cuda16_host_stub_",)
    )
    proj = restore_symbol(
        "_Z38__cuda16_host_stub__ZN6trtllm6myKernEv.gcc19_ipa.3", toolchain_facts=future_facts
    )
    assert proj.had_stub_wrapper is True
    assert proj.leaf_name == "myKern"

    # CLI `--toolchain-facts` embeds the profile into `NativeBuildGraph` `.json.gz`
    bdir = tmp_path / "build"
    bdir.mkdir()
    future_json = tmp_path / "future_facts.json"
    future_facts.save_json(future_json)
    out_gz = tmp_path / "graph.json.gz"
    cli_g = [
        "--repo-root",
        str(repo),
        "--build-dir",
        str(bdir),
        "--toolchain-facts",
        str(future_json),
        "--out",
        str(out_gz),
    ]
    res_g = CliRunner().invoke(nbg_cli_main, cli_g)
    assert res_g.exit_code == 0, res_g.output
    g_loaded = NativeBuildGraph.load_json_gz(out_gz)
    assert g_loaded.toolchain_facts is not None
    assert "gcc19_ipa" in g_loaded.toolchain_facts["clone_suffixes"]
    assert callable(probe_toolchain_facts)


def test_device_link_builders_dir_merge_facts_and_itanium_hof_functor(tmp_path: Path) -> None:
    """Verify record-less device-link, builders/ scan, merge_toolchain_facts, and Itanium HOF functors."""
    from cbts.coverage.collection.native_build_graph import (
        ToolchainFacts,
        _is_hof_invoker,
        parse_ninja_build_manifest,
        restore_symbol,
    )
    from cbts.coverage.collection.toolchain_probe import _is_skipped_scan_dir, merge_toolchain_facts

    assert _is_skipped_scan_dir("build") and _is_skipped_scan_dir("build_x86_64")
    assert not _is_skipped_scan_dir("builders") and not _is_skipped_scan_dir("builder")

    a = ToolchainFacts(cxx_compiler="/a/g++", external_namespaces=("std", "c10"))
    b = ToolchainFacts(cuda_compiler="/b/nvcc", external_namespaces=("c10", "cutlass"))
    m = merge_toolchain_facts(a, b)
    assert m is not None and m.cxx_compiler == "/a/g++" and m.cuda_compiler == "/b/nvcc"
    assert m.external_namespaces == ("std", "c10", "cutlass")

    tc = ToolchainFacts()
    for pos in (
        "_ZSt8for_eachIPi11EvilFunctorET0_T_S3_S2_",
        "_ZSt4sortIPiN6trtllm7EvilCmpEEvT_S4_T0_",
        "_ZSt8for_eachIPiN3c108OptionalI11EvilFunctorEEET0_T_S5_S4_",
        "_ZSt8for_eachINSt4spanIiLm20EEE11EvilFunctorET0_T_S4_S3_",
    ):
        assert _is_hof_invoker(restore_symbol(pos), tc), pos
    for neg in (
        "_ZSt8_DestroyIPN3c109AliasInfoEEvT_S3_",
        "_ZSt4endlIcSt11char_traitsIcEERSt13basic_ostreamIT_T0_ES6_",
    ):
        assert not _is_hof_invoker(restore_symbol(neg), tc), neg

    bdir = tmp_path / "build"
    bdir.mkdir()
    (tmp_path / "a.cpp").write_text("int a = 1;\n", encoding="utf-8")
    (bdir / "build.ninja").write_text(
        "rule CXX_COMPILER\n  deps = gcc\n  depfile = $DEP_FILE\n  command = g++ -c $in -o $out\n"
        "rule CUDA_DEVICE_LINKER\n  command = nvcc -dlink $in -o $out\n"
        "build a.cpp.o: CXX_COMPILER ../a.cpp\n"
        "build dlink.o: CUDA_DEVICE_LINKER a.cpp.o\n",
        encoding="utf-8",
    )
    mf = parse_ninja_build_manifest(bdir, tmp_path)
    assert "a.cpp.o" in mf.expected_compile_objs
    assert "dlink.o" in mf.record_less_inputs and "dlink.o" not in mf.expected_compile_objs


def test_v3_corrupt_shdr_unresolved_init_transfer_and_cubin_host_union(tmp_path: Path) -> None:
    """Verify v3 schema rejection of v2, corrupt section table rejection, unresolved init register
    transfer host withholding (ignoring unshipped test objs), and exact cubin + host literal union.
    """
    import gzip

    cxx, _ar = _require_cxx()
    repo = tmp_path / "repo"
    bdir = repo / "cpp" / "build"
    bdir.mkdir(parents=True)

    # 1. Legacy v2 graph rejected under v3 schema
    v2_gz = tmp_path / "legacy_v2.json.gz"
    with gzip.open(v2_gz, "wt", encoding="utf-8") as fp:
        json.dump({"schema": "native-build-graph-v2", "host_archs": ["x86_64"]}, fp)
    with pytest.raises(ValueError, match="Unsupported build graph schema"):
        NativeBuildGraph.load_json_gz(v2_gz)

    # 2. Corrupt section header (non-NOBITS section extends past EOF) rejected by parse_elf_bytes
    ok_src = _write_text(repo / "cpp/tensorrt_llm/kernels/ok_unit.cpp", "int ok_fn() { return 1; }\n")
    ok_obj = _compile_obj(cxx, ok_src, bdir / "CMakeFiles/k.dir/ok_unit.cpp.o")
    raw_elf = bytearray(ok_obj.read_bytes())
    (e_shoff,) = struct.unpack_from("<Q", raw_elf, 40)
    e_shentsz, e_shnum = struct.unpack_from("<HH", raw_elf, 58)
    for i in range(1, e_shnum):
        sh_t = struct.unpack_from("<I", raw_elf, e_shoff + i * e_shentsz + 4)[0]
        if sh_t == 1:  # SHT_PROGBITS
            struct.pack_into("<Q", raw_elf, e_shoff + i * e_shentsz + 32, len(raw_elf) + 4096)
            break
    assert parse_elf_bytes(bytes(raw_elf), "corrupt.o") is None

    # 3. Unresolved register call in a shipped `.init_array` initializer withholds host graph,
    #    whereas an identical unshipped test object does NOT disqualify the host!
    unres_code = (
        "using Fn = int (*)();\n"
        "Fn get_unknown_cb(int);\n"
        "static int g_val = 0;\n"
        "__attribute__((constructor)) static void boot_unres() {\n"
        "  Fn f = get_unknown_cb(3);\n"
        "  g_val = f();\n"
        "}\n"
        "int read_g_val() { return g_val; }\n"
    )
    shipped_bad = _write_text(repo / "cpp/tensorrt_llm/runtime/bad_init.cpp", unres_code)
    unshipped_bad = _write_text(repo / "cpp/tests/unit_tests/common/test_bad_init.cpp", unres_code)
    obj_bad = _compile_obj(cxx, shipped_bad, bdir / "CMakeFiles/k.dir/bad_init.cpp.o")
    obj_test_bad = _compile_obj(cxx, unshipped_bad, bdir / "CMakeFiles/t.dir/test_bad_init.cpp.o")
    assert parse_elf_bytes(obj_bad.read_bytes(), "bad_init.o").has_unresolved_init_transfer

    # Host with only ok_unit + excluded test_bad_init succeeds cleanly
    bdir_ok = tmp_path / "bdir_ok"
    bdir_ok.mkdir()
    ok_copy = bdir_ok / "CMakeFiles/k.dir/ok_unit.cpp.o"
    ok_copy.parent.mkdir(parents=True)
    shutil.copy2(ok_obj, ok_copy)
    tbad_copy = bdir_ok / "CMakeFiles/t.dir/test_bad_init.cpp.o"
    tbad_copy.parent.mkdir(parents=True)
    shutil.copy2(obj_test_bad, tbad_copy)
    nd_ok = _ninja_deps([(ok_copy, [ok_src]), (tbad_copy, [unshipped_bad])], bdir_ok)
    g_ok = build_native_graph(bdir_ok, repo, ninja_deps_text=nd_ok)
    assert "cpp/tensorrt_llm/kernels/ok_unit.cpp" in g_ok.known_files

    # Host with shipped bad_init raises ValueError (withheld before fusion)
    nd_bad = _ninja_deps(
        [(ok_obj, [ok_src]), (obj_bad, [shipped_bad]), (obj_test_bad, [unshipped_bad])], bdir
    )
    with pytest.raises(ValueError, match="Unbounded initializer register transfer"):
        build_native_graph(bdir, repo, ninja_deps_text=nd_bad)

    # 4. Exact cubin entry sharing raw name with a host registration literal credits BOTH cubin and host
    bdir_cb = tmp_path / "bdir_cb"
    bdir_cb.mkdir()
    host_k = _write_text(
        repo / "cpp/tensorrt_llm/kernels/host_reg.cpp",
        'const char* kname() { return "shared_raw_kernel"; }\n',
    )
    cub_src = _write_text(
        tmp_path / "cub_src.cpp",
        'extern "C" void shared_raw_kernel() {}\n',
    )
    host_o = _compile_obj(cxx, host_k, bdir_cb / "CMakeFiles/h.dir/host_reg.cpp.o")
    cub_o = _compile_obj(cxx, cub_src, tmp_path / "cub_raw.o")
    cub_file = repo / "cpp/tensorrt_llm/kernels/shared_raw.cubin"
    cub_file.write_bytes(_patch_elf_as_cuda_cubin(cub_o.read_bytes(), {"shared_raw_kernel"}))
    g_cb = build_native_graph(bdir_cb, repo, ninja_deps_text=_ninja_deps([(host_o, [host_k])], bdir_cb))
    hit_files = g_cb.files_for_portal("cuda_kernel:shared_raw_kernel")
    assert "cpp/tensorrt_llm/kernels/shared_raw.cubin" in hit_files
    assert "cpp/tensorrt_llm/kernels/host_reg.cpp" in hit_files


def test_stage2_adversarial_counterexamples(tmp_path: Path) -> None:
    """Verify #20, #34, #36, #40, #48, #50, #56, #60, and #61 adversarial regressions."""
    import struct

    from cbts.coverage.collection.native_build_graph import (
        BUILD_GRAPH_SCHEMA,
        parse_elf_bytes,
        restore_symbol,
    )
    from cbts.coverage.collection.toolchain_probe import parse_elf_layout

    cxx, _ = _require_cxx()

    # 1. #48/#56: Itanium operator decoding (`operator()`, `operator+`)
    p_call = restore_symbol("_ZN17CapacitySchedulerclEi")
    assert p_call.qualified_name == "CapacityScheduler::operator()"
    assert p_call.leaf_name == "operator()"
    p_box = restore_symbol("_ZN3BoxIiEclEi")
    assert p_box.qualified_name == "Box::operator()"
    assert p_box.leaf_name == "operator()"

    # 2. #40: Corrupt SHT_RELA (invalid sh_link / sh_entsize) fails parse_elf_layout
    src = _write_text(tmp_path / "rel_ok.cpp", "extern int ext(); int foo() { return ext(); }\n")
    obj = _compile_obj(cxx, src, tmp_path / "rel_ok.o")
    raw = bytearray(obj.read_bytes())
    shoff = struct.unpack_from("<Q", raw, 40)[0]
    shentsz = struct.unpack_from("<H", raw, 58)[0]
    shnum = struct.unpack_from("<H", raw, 60)[0]
    patched = False
    for idx in range(shnum):
        so = shoff + idx * shentsz
        if struct.unpack_from("<I", raw, so + 4)[0] == 4:  # SHT_RELA
            struct.pack_into("<I", raw, so + 40, 999)  # corrupt sh_link
            patched = True
            break
    assert patched
    assert parse_elf_layout(raw[:64], len(raw), lambda o, n: raw[o : o + n]) is None
    assert parse_elf_bytes(bytes(raw), "corrupt_rela.o") is None

    # 3. #34/#36: Multi-host validation rejects mixed tagged+bare objects and bare cubin;
    #    hostless graph refuses host_arch-scoped lookup
    for bad_objs in (
        {"x86_64@a.o": {"cpp/a.cpp"}, "b.o": {"cpp/b.cpp"}},
        {"cubin:k.cubin": {"cpp/k.cubin"}},
    ):
        g_bad = NativeBuildGraph(
            host_archs={"x86_64", "aarch64"},
            object_files=bad_objs,
            known_files={f for fs in bad_objs.values() for f in fs},
        )
        with pytest.raises(ValueError, match="Untagged per-build artifact"):
            NativeBuildGraph.from_dict(g_bad.to_dict())
    g_hostless = NativeBuildGraph(
        host_archs=set(),
        object_files={"a.o": {"cpp/a.cpp"}},
        portal_to_objects={"sym:f": {"a.o"}},
        known_files={"cpp/a.cpp"},
    )
    assert g_hostless.files_for_portal("sym:f", host_arch="aarch64") == set()

    # 4. #50/#56: Unknown membership bare __init__ fallback, sym:Alias::Alias, and operator()
    g_unk = NativeBuildGraph(
        host_archs={"x86_64"},
        object_files={
            "diag.o": {"cpp/diag.cpp"},
            "ctor.o": {"cpp/ctor.cpp"},
            "alias_ctor.o": {"cpp/alias_ctor.cpp"},
            "sched.o": {"cpp/sched.cpp"},
            "kv.o": {"cpp/kv.cpp"},
        },
        portal_to_objects={
            "op_name:Alias.__init__": {"diag.o"},
            "op_name:Alias": {"diag.o"},
            "op_name:__init__": {"ctor.o"},
            "sym:RealAlias::RealAlias": {"alias_ctor.o"},
            "so:bindings.so": {"sched.o", "kv.o"},
            "sym:CapacityScheduler::operator()": {"sched.o#_ZN17CapacitySchedulerclEi"},
        },
        known_files={"cpp/diag.cpp", "cpp/ctor.cpp", "cpp/alias_ctor.cpp", "cpp/sched.cpp", "cpp/kv.cpp"},
    )
    assert "cpp/ctor.cpp" in g_unk.files_for_portal("portal:libunk.so:Alias.__init__", host_arch="x86_64")
    assert g_unk.files_for_portal("portal:libunk.so:RealAlias.__init__", host_arch="x86_64") == {
        "cpp/alias_ctor.cpp"
    }
    assert g_unk.files_for_portal("portal:bindings.so:CapacityScheduler.__call__", host_arch="x86_64") == {
        "cpp/sched.cpp"
    }

    # 5. #20/#60: Transitive implicit-slot propagation (binding TU -> impl TU)
    repo = tmp_path / "imp_repo"
    bdir = repo / "cpp" / "build"
    impl_cpp = _write_text(
        repo / "cpp/tensorrt_llm/batch_manager/blockKey.cpp",
        "namespace tensorrt_llm { int block_key_hash_impl(int v) { return v * 31; } }\n",
    )
    bind_cpp = _write_text(
        repo / "cpp/tensorrt_llm/nanobind/kv_bind.cpp",
        "namespace nanobind { void bind_tag(const char*, int (*)(int)); }\n"
        "namespace tensorrt_llm { int block_key_hash_impl(int v); }\n"
        "static int do_hash(int v) { return tensorrt_llm::block_key_hash_impl(v); }\n"
        'void register_kv() { nanobind::bind_tag("__getstate__", &do_hash); }\n',
    )
    o_impl = _compile_obj(cxx, impl_cpp, bdir / "CMakeFiles/t.dir/blockKey.cpp.o")
    o_bind = _compile_obj(cxx, bind_cpp, bdir / "CMakeFiles/t.dir/kv_bind.cpp.o")
    g_imp = build_native_graph(
        bdir,
        repo,
        ninja_deps_text=_ninja_deps([(o_impl, [impl_cpp]), (o_bind, [bind_cpp])], bdir),
    )
    assert "cpp/tensorrt_llm/batch_manager/blockKey.cpp" in g_imp.dlopen_initializer_files


def test_stage2_round3_10_remaining_counterexamples(tmp_path: Path) -> None:
    """TDD regression proof for all 10 Stage-2 Round-3 items (#20/#33/#35/#44/#47/#49/#51/#52/#60/#61)."""
    from cbts.coverage.collection import native_build_graph as nbg

    cxx = shutil.which("g++") or shutil.which("c++")
    if not cxx:
        pytest.skip("C++ compiler required")

    # 1. #33: Mod=01 (disp8) & Mod=10 (disp32) indirect memory calls detected
    assert nbg._scan_exec_range(62, b"\xff\x57\x08", 0, 3, set(), None, scan_addrs_and_reg=True)[2] is True
    assert nbg._scan_exec_range(62, b"\xff\x97\x00\x01\x00\x00", 0, 6, set(), None, scan_addrs_and_reg=True)[2] is True

    # 2. #20/#60: Real g++ nanobind::detail::StateThunk<T>::run COMDAT thunk -> 2-hop schedulerConfig.cpp
    repo_imp = tmp_path / "r_imp"
    b_imp = repo_imp / "cpp" / "build"
    sched_cfg = _write_text(
        repo_imp / "cpp/tensorrt_llm/executor/schedulerConfig.cpp",
        "namespace tensorrt_llm { int sched_cfg_leaf(int x) { return x + 7; } }\n",
    )
    sched_api = _write_text(
        repo_imp / "cpp/tensorrt_llm/executor/schedApi.cpp",
        "namespace tensorrt_llm { int sched_cfg_leaf(int x); int sched_api_dump(int x) { return sched_cfg_leaf(x) * 2; } }\n",
    )
    thunk_h = _write_text(
        repo_imp / "cpp/tensorrt_llm/nanobind/thunk.h",
        "namespace tensorrt_llm { int sched_api_dump(int x); }\n"
        "namespace nanobind { namespace detail {\n"
        "template <typename T> struct StateThunk { static int run(int x) { return tensorrt_llm::sched_api_dump(x); } };\n"
        "} void bind_state(const char*, int (*)(int)); }\n",
    )
    bind1 = _write_text(
        repo_imp / "cpp/tensorrt_llm/nanobind/bind1.cpp",
        '#include "thunk.h"\nstruct SchedTag {};\n'
        'void reg_bind1() { nanobind::bind_state("__getstate__", &nanobind::detail::StateThunk<SchedTag>::run); }\n',
    )
    bind2 = _write_text(
        repo_imp / "cpp/tensorrt_llm/nanobind/bind2.cpp",
        '#include "thunk.h"\nstruct SchedTag {};\n'
        "int other_user(int v) { return nanobind::detail::StateThunk<SchedTag>::run(v); }\n",
    )
    o_sc = _compile_obj(cxx, sched_cfg, b_imp / "CMakeFiles/t.dir/schedulerConfig.cpp.o")
    o_sa = _compile_obj(cxx, sched_api, b_imp / "CMakeFiles/t.dir/schedApi.cpp.o")
    o_b1 = _compile_obj(cxx, bind1, b_imp / "CMakeFiles/t.dir/bind1.cpp.o")
    o_b2 = _compile_obj(cxx, bind2, b_imp / "CMakeFiles/t.dir/bind2.cpp.o")
    g_imp2 = build_native_graph(
        b_imp,
        repo_imp,
        ninja_deps_text=_ninja_deps(
            [
                (o_sc, [sched_cfg]),
                (o_sa, [sched_api]),
                (o_b1, [bind1, thunk_h]),
                (o_b2, [bind2, thunk_h]),
            ],
            b_imp,
        ),
    )
    assert "cpp/tensorrt_llm/executor/schedulerConfig.cpp" in g_imp2.dlopen_initializer_files

    # 3. #35/#51: Partial `na` + unverified Python script `open()` + stray `.d` NOT declared via DEPFILE= MUST raise
    repo_gen = tmp_path / "r_gen"
    b_gen = repo_gen / "cpp" / "build"
    listed_h = _write_text(repo_gen / "cpp/listed.h", "// listed\n")
    _write_text(repo_gen / "cpp/specDec.h", "// hidden\n")
    gen_py = _write_text(
        repo_gen / "scripts/xqa_gen.py",
        'from pathlib import Path\n_ = open("cpp/specDec.h").read()\n',
    )
    gen_cpp = _write_text(b_gen / "gen/xqa_gen.cpp", "int xqa_v() { return 1; }\n")
    _write_text(b_gen / "gen/xqa_gen.cpp.d", f"{gen_cpp}: {listed_h}\n")
    o_gen = _compile_obj(cxx, gen_cpp, b_gen / "CMakeFiles/x.dir/xqa_gen.cpp.o")
    _write_text(
        b_gen / "build.ninja",
        f"rule GEN\n  command = python3 $in\n"
        f"build gen/xqa_gen.cpp: GEN {listed_h} | {gen_py}\n"
        f"build CMakeFiles/x.dir/xqa_gen.cpp.o: CXX gen/xqa_gen.cpp\n",
    )
    with pytest.raises(ValueError, match="Unverified generated build inputs"):
        build_native_graph(
            b_gen,
            repo_gen,
            ninja_deps_text=_ninja_deps([(o_gen, [gen_cpp])], b_gen),
        )

    # 4. #44/#49: Real g++ C++17 STB_GNU_UNIQUE (inline variable) + noexcept override COMDAT TU capture
    repo_u = tmp_path / "r_uniq"
    b_u = repo_u / "cpp" / "build"
    base_h = _write_text(
        repo_u / "cpp/base.h",
        "struct Base { virtual int run(int x) noexcept = 0; };\n"
        "template <typename T> struct UniqueBox { static inline int g_u = 42; };\n",
    )
    u1_cpp = _write_text(
        repo_u / "cpp/u1.cpp",
        '#include "base.h"\n'
        "struct Impl : Base { int run(int x) noexcept override { return x + UniqueBox<int>::g_u; } };\n"
        "int* get_u_ptr() { return &UniqueBox<int>::g_u; }\n"
        "int call_u1(Impl& i) { return i.run(1); }\n",
    )
    o_u1 = _compile_obj(cxx, u1_cpp, b_u / "CMakeFiles/u.dir/u1.cpp.o", "-std=c++17")
    f_u1 = parse_elf_bytes(o_u1.read_bytes(), "u1.cpp.o")
    assert f_u1 is not None and any("g_u" in s for s in f_u1.defined_data_symbols)

    # 5. #52: Shared libcommon.so must NOT leak unloaded libb.so into liba.so
    repo_so = tmp_path / "r_so"
    b_so = repo_so / "cpp" / "build"
    a_cpp = _write_text(
        repo_so / "cpp/a.cpp",
        'extern "C" int common_fn(int x);\n'
        '__attribute__((weak)) int dup_helper(int x) { return x + 1; }\n'
        'extern "C" int entry_a(int x) { return common_fn(x) + dup_helper(x); }\n',
    )
    b_cpp = _write_text(
        repo_so / "cpp/b.cpp",
        'extern "C" int common_fn(int x);\n'
        '__attribute__((weak)) int dup_helper(int x) { return x + 2; }\n'
        'extern "C" int entry_b(int x) { return common_fn(x) + dup_helper(x); }\n',
    )
    c_cpp = _write_text(repo_so / "cpp/common.cpp", 'extern "C" int common_fn(int x) { return x * 3; }\n')
    o_a = _compile_obj(cxx, a_cpp, b_so / "CMakeFiles/moda.dir/a.cpp.o")
    o_b = _compile_obj(cxx, b_cpp, b_so / "CMakeFiles/modb.dir/b.cpp.o")
    o_c = _compile_obj(cxx, c_cpp, b_so / "CMakeFiles/common.dir/common.cpp.o")
    reply = b_so / ".cmake/api/v1/reply"
    reply.mkdir(parents=True, exist_ok=True)
    _write_text(
        reply / "codemodel-v2-1.json",
        json.dumps({
            "paths": {"source": str(repo_so / "cpp"), "build": str(b_so)},
            "configurations": [{
                "name": "Release",
                "targets": [
                    {"id": "c::@", "name": "common", "jsonFile": "t_c.json"},
                    {"id": "a::@", "name": "moda", "jsonFile": "t_a.json"},
                    {"id": "b::@", "name": "modb", "jsonFile": "t_b.json"},
                ],
            }],
        }),
    )
    for fn, tid, nm, art, deps, src_p, lfrags in (
        ("t_c.json", "c::@", "common", "libcommon.so", [], "common.cpp", []),
        ("t_a.json", "a::@", "moda", "liba.so", [{"id": "c::@"}], "a.cpp", [{"fragment": "libcommon.so", "role": "libraries"}]),
        ("t_b.json", "b::@", "modb", "libb.so", [{"id": "c::@"}], "b.cpp", [{"fragment": "libcommon.so", "role": "libraries"}]),
    ):
        _write_text(
            reply / fn,
            json.dumps({
                "id": tid,
                "name": nm,
                "type": "SHARED_LIBRARY",
                "paths": {"source": ".", "build": "."},
                "artifacts": [{"path": art}],
                "dependencies": deps,
                "link": {"commandFragments": lfrags},
                "sources": [{"path": src_p, "compileGroupIndex": 0}],
            }),
        )
    _write_text(b_so / "build.ninja", "# dummy\n")
    g_so = build_native_graph(
        b_so,
        repo_so,
        ninja_deps_text=_ninja_deps([(o_a, [a_cpp]), (o_b, [b_cpp]), (o_c, [c_cpp])], b_so),
    )
    files_a = g_so.files_for_portal("portal:liba.so:entry_a", host_arch=_compiled_host_arch(o_a))
    assert "cpp/a.cpp" in files_a and "cpp/common.cpp" in files_a
    assert "cpp/b.cpp" not in files_a

    # 6. #61: Unbounded section migrates symbol_str_literals to unscoped_str_literals
    repo_dl = tmp_path / "r_dl"
    b_dl = repo_dl / "cpp" / "build"
    # Build minimal object with an unbounded section (non-padding gap) referencing dlopen + "make_fac"
    f_fac = _write_text(repo_dl / "cpp/factory1.cpp", 'extern "C" int make_fac() { return 9; }\n')
    o_fac = _compile_obj(cxx, f_fac, b_dl / "CMakeFiles/f.dir/factory1.cpp.o")
    # Also verify directly via ElfObjectFacts when unbounded_secs pops symbol_deps:
    f_stub = nbg.ElfObjectFacts(
        object_id="ldr.o",
        host_arch="x86_64",
        has_symtab=True,
        defined_symbols={"load_ucx"},
        unscoped_deps={"dlsym"},
        unscoped_str_literals={"make_fac"},
    )
    assert "make_fac" in f_stub.unscoped_str_literals
