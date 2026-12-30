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
"""Unit tests for `cbts.coverage.collection.native_build_graph` using real ELF builds."""

from __future__ import annotations

import json
import os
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
    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++")
    ar = shutil.which("ar")
    if not cxx or not ar:
        if os.environ.get("CBTS_REQUIRE_NATIVE_PROBES") == "1":
            pytest.fail("g++ and ar are required when CBTS_REQUIRE_NATIVE_PROBES=1")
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

    # 4. Separate sibling target `lora_cache.cpp` WITH a real user static constructor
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
    assert reloaded.portal_to_objects.get("cuda_kernel_alias:kda_decode_kernel")
    assert "cpp/tensorrt_llm/runtime/lora_cache.cpp" in reloaded.dlopen_initializer_files
    assert "cpp/tensorrt_llm/kernels/libprecompiled_leaf.a" in reloaded.dlopen_initializer_files
    assert "cpp/tensorrt_llm/thop/op_entry.cpp" not in reloaded.dlopen_initializer_files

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
        dlopen_initializer_files={"cpp/tensorrt_llm/kernels/sm121_only.cu"},
    )

    fused = NativeBuildGraph.merge([g_x86, g_arm])
    assert fused.host_archs == {"x86_64", "aarch64"}
    assert "cpp/include/avx_simd.h" in fused.known_files
    assert "cpp/include/neon_simd.h" in fused.known_files
    assert "cpp/tensorrt_llm/kernels/sm121_only.cu" in fused.dlopen_initializer_files

    # Incomplete host graph is withheld before fusion so it cannot borrow sibling host touches
    g_bad = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={"cpp/bad.cpp"},
        incomplete_host_reason="unresolved_init_indirect:bad.o",
    )
    fused_withheld = NativeBuildGraph.merge([g_bad, g_arm])
    assert fused_withheld.host_archs == {"aarch64"}
    assert fused_withheld.files_for_portal("torch_op:trtllm::simd_op", host_arch="x86_64") == set()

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
    # 1) Generic wrapper + ABI tag + compiler clone + ELF version + Itanium `I...E` self-repair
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
        (_compile_obj(cxx, sp, obj_dir / f"{sp.name}.o", "-ffunction-sections"), [sp])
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
    assert kda_rel in graph.known_files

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
    # must not stop early on an unrelated `leaf='f'` in another TU!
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
        if os.environ.get("CBTS_REQUIRE_NATIVE_PROBES") == "1":
            pytest.fail("libzstd.so.1 is required when CBTS_REQUIRE_NATIVE_PROBES=1")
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
    """Verify `EM_CUDA` `STO_CUDA_ENTRY` cubin extraction , `libzstd` streaming, and fail-loud."""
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
    # extraction must succeed purely in-process via `libzstd.so.1`!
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

    # Also verify exact `_ZSTD_OUT_CHUNK_BYTES` (256 KiB / 512 KiB) frame boundaries,
    # multi-frame exact-chunk streams, valid empty frames, and truncated frames in `libzstd`:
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

    # 5) Full graph check :
    repo = tmp_path / "cuda_repo"
    bdir = repo / "cpp" / "build"
    kdir = repo / "cpp" / "tensorrt_llm" / "kernels"
    kdir.mkdir(parents=True)

    data_cubin_src = _write_text(tmp_path / "data_cubin.cpp", 'extern "C" int shared_token = 77;\n')
    data_cubin_o = _compile_obj(cxx, data_cubin_src, tmp_path / "data_cubin.o", std=None, pic=False)
    (kdir / "data_only.cubin").write_bytes(
        _patch_elf_as_cuda_cubin(data_cubin_o.read_bytes(), set())
    )
    ar_cu_src = _write_text(
        tmp_path / "ar_cu.cpp",
        'extern "C" void ar_cubin_entry() {}\nextern "C" int shared_token = 88;\n',
    )
    ar_cu_o = _compile_obj(cxx, ar_cu_src, tmp_path / "ar_cu.o", std=None, pic=False)
    ar_cu_patched = tmp_path / "ar_cu_patched.o"
    ar_cu_patched.write_bytes(_patch_elf_as_cuda_cubin(ar_cu_o.read_bytes(), {"ar_cubin_entry"}))
    subprocess.run([_ar, "rcs", str(kdir / "libdev_cubin.a"), str(ar_cu_patched)], check=True)
    (kdir / "real_kern.cubin").write_bytes(elf_bytes)

    host_cpp = _write_text(
        kdir / "host_launcher.cpp",
        "namespace host_ns { void shared_token(int) {} }\n"
        "namespace host_pkg { static __attribute__((noinline, used)) void "
        "unmarked_device_helper() {} void use_h() { "
        "unmarked_device_helper(); }\n"
        "extern const int mangled_device_lut[2] = {5, 6}; }\n"
        'extern "C" const char* host_reg_ref() { return "fmha_sm80_kernel_entry"; }\n',
    )
    host_o = _compile_obj(cxx, host_cpp, bdir / "host_launcher.cpp.o", std=None)
    emb_cubin_src = _write_text(
        tmp_path / "emb_cubin.cpp",
        'extern "C" void emb_fatbin_entry() {}\n'
        "static __attribute__((used)) void local_dev_helper() {}\n",
    )
    emb_cubin_o = _compile_obj(cxx, emb_cubin_src, tmp_path / "emb_cubin.o", std=None, pic=False)
    emb_cubin_bytes = _patch_elf_as_cuda_cubin(emb_cubin_o.read_bytes(), {"emb_fatbin_entry"})
    fatbin_bin = tmp_path / "emb.fatbin"
    rem_l = len(emb_cubin_bytes) - 15
    lz4_hdr = bytes([0xF0, *([255] * (rem_l // 255)), rem_l % 255])
    lz4_pay = lz4_hdr + emb_cubin_bytes
    lz4_pad = lz4_pay + b"\x00" * ((-len(lz4_pay)) & 7)
    fb_ent = struct.pack(
        "<HHIQIIHHIIIQQQ",
        2,
        0x0101,
        64,
        len(lz4_pad),
        len(lz4_pay),
        0,
        4,
        1,
        90,
        0,
        0,
        0x2011,
        0,
        len(emb_cubin_bytes),
    )
    fatbin_bin.write_bytes(
        struct.pack("<IHHQ", 0xBA55ED50, 1, 16, len(fb_ent) + len(lz4_pad)) + fb_ent + lz4_pad
    )
    subprocess.run(
        ["objcopy", "--add-section", f".nv_fatbin={fatbin_bin}", str(host_o)],
        check=True,
    )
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
    assert cg.files_for_portal("cuda_kernel:emb_fatbin_entry", host_arch=h_arch) == {
        "cpp/tensorrt_llm/kernels/host_launcher.cpp"
    }
    assert cg.files_for_portal("cuda_kernel:local_dev_helper", host_arch=h_arch) == set()
    assert cg.files_for_portal("cuda_kernel:fmha_sm80_kernel_entry", host_arch=h_arch) == {
        "cpp/tensorrt_llm/kernels/real_kern.cubin",
        "cpp/tensorrt_llm/kernels/host_launcher.cpp",
    }
    assert cg.files_for_portal("sym:_ZN8host_pkg18mangled_device_lutE", host_arch=h_arch) == {
        "cpp/tensorrt_llm/kernels/host_launcher.cpp"
    }
    assert cg.files_for_portal("sym:unmarked_device_helper", host_arch=h_arch) == {
        "cpp/tensorrt_llm/kernels/host_launcher.cpp"
    }
    assert cg.files_for_portal("sym:fmha_sm80_kernel_entry", host_arch=h_arch) == set()
    assert cg.files_for_portal("cuda_kernel:ar_cubin_entry", host_arch=h_arch) == {
        "cpp/tensorrt_llm/kernels/libdev_cubin.a"
    }
    assert cg.files_for_portal("sym:ar_cubin_entry", host_arch=h_arch) == set()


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
        if os.environ.get("CBTS_REQUIRE_NATIVE_PROBES") == "1":
            pytest.fail("C++ toolchain required when CBTS_REQUIRE_NATIVE_PROBES=1")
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
        "sym:_ZN12tensorrt_llm3_v17kernels15local_gemm_kernIfLi128EEEvPKT_",
        host_arch=stub_arch,
    ) == {"cpp/tensorrt_llm/kernels/mmha_stub.cpp"}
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
    """Verify strict `iter_ar_members` header/size/BSD/GNU/EOF validation and zero-length members."""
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
    """Verify same-section relocation-free local calls & stripped fallback and `-fno-plt` GOT calls."""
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
            "prov_cb.cpp": 'extern "C" int provider_cb(int x) { return x * 2; }\n',
            "cb_only.cpp": 'extern "C" int deferred_cb(int x) { return x * 4; }\n',
        }.items()
    ]
    init_plt_cpp = _write_text(
        sdir / "init_plt.cpp",
        'extern "C" int boot_direct(int);\nextern "C" void boot_tail(int);\nextern "C" int provider_cb(int);\n'
        "struct Holder {\n"
        "    int (*cb)(int);\n"
        "    __attribute__((noinline)) Holder() { cb = &provider_cb; int r = boot_direct(3); boot_tail(r); }\n"
        "};\n"
        "static Holder g_holder;\n",
    )
    reg_plt_cpp = _write_text(
        sdir / "reg_plt.cpp",
        'extern "C" int deferred_cb(int);\n'
        "namespace torch { struct Library { void _def(const char*, int (*)(int)); };\n"
        "namespace detail { struct TorchLibraryInit { TorchLibraryInit(const char*, void (*)(Library&)); }; }}\n"
        "static void TORCH_LIBRARY_init_plt(torch::Library& m) { "
        'm._def("plt_op(Tensor x) -> Tensor", &deferred_cb); }\n'
        'static torch::detail::TorchLibraryInit g_reg_plt("trtllm", &TORCH_LIBRARY_init_plt);\n',
    )

    for sp in base_srcs:
        _compile_obj(cxx, sp, bdir / f"{sp.name}.o", opt="-O2")
    arch = _compiled_host_arch(bdir / "leaf.cpp.o")
    can_no_plt = (
        subprocess.run(
            [cxx, "-fno-plt", "-x", "c++", "-", "-fsyntax-only"],
            input="int f();\n",
            text=True,
            capture_output=True,
        ).returncode
        == 0
    )
    plt_flag_sets: list[list[str]] = [["-fplt"], *([["-fno-plt"]] if can_no_plt else [])]
    nd = _ninja_deps([(f"{sp.name}.o", [sp]) for sp in [*base_srcs, init_plt_cpp, reg_plt_cpp]])

    for plt_flags in plt_flag_sets:
        _compile_obj(cxx, init_plt_cpp, bdir / "init_plt.cpp.o", *plt_flags, opt="-O2")
        _compile_obj(cxx, reg_plt_cpp, bdir / "reg_plt.cpp.o", *plt_flags, opt="-O2")
        g = build_native_graph(bdir, repo, ninja_deps_text=nd, host_arch=arch)

        # `entry_fn` reaches `leaf.cpp` via same-section `local_helper` (merged monotonically at
        # section level when `-ffunction-sections` is off)
        efiles = g.files_for_portal("sym:entry_fn", host_arch=arch)
        assert "cpp/tensorrt_llm/common/entry_same_sec.cpp" in efiles
        assert "cpp/tensorrt_llm/common/leaf.cpp" in efiles

        # Direct call, tail-jump, and unexempt GOT provider are marked in `dlopen_initializer_files`,
        # while exempt `TORCH_LIBRARY` callback `deferred_cb` (`cb_only.cpp`) is NOT!
        assert "cpp/tensorrt_llm/common/init_plt.cpp" in g.dlopen_initializer_files
        assert "cpp/tensorrt_llm/common/boot_call.cpp" in g.dlopen_initializer_files
        assert "cpp/tensorrt_llm/common/boot_tail.cpp" in g.dlopen_initializer_files
        assert "cpp/tensorrt_llm/common/prov_cb.cpp" in g.dlopen_initializer_files
        assert "cpp/tensorrt_llm/common/cb_only.cpp" not in g.dlopen_initializer_files

    ind_dir = tmp_path / "ind_repo"
    ind_cpp = _write_text(
        ind_dir / "cpp/tensorrt_llm/common/unres_ind_init.cpp",
        "extern void (*volatile g_fp)(void);\n"
        "static __attribute__((constructor)) void run_ind() { void (*p)(void) = g_fp; p(); }\n",
    )
    ind_o = _compile_obj(cxx, ind_cpp, ind_dir / "cpp/build/unres_ind_init.cpp.o")
    g_ind = build_native_graph(
        ind_dir / "cpp/build",
        ind_dir,
        ninja_deps_text=_ninja_deps([("unres_ind_init.cpp.o", [ind_cpp])]),
        host_arch=_compiled_host_arch(ind_o),
    )
    assert "unresolved_init" in g_ind.incomplete_host_reason

    # Also verify whole-object fallback when local symbol metadata is stripped (`strip -x`)
    strip_bin = shutil.which("strip")
    if strip_bin:
        subprocess.run([strip_bin, "-x", str(bdir / "entry_same_sec.cpp.o")], check=True)
        g_strip = build_native_graph(bdir, repo, ninja_deps_text=nd, host_arch=arch)
        assert "cpp/tensorrt_llm/common/leaf.cpp" in g_strip.files_for_portal(
            "sym:entry_fn", host_arch=arch
        )


def test_portal_tiered_host_and_library_isolation() -> None:
    """Verify per-host tier filtering and library-scoped & constructor fallback."""
    # 1) x86 exact `Config.value` and `cuda_kernel:K` must NOT mask Arm `Config` / `sym:K` fallback,
    # and missing-host queries return `set()` without cross-host borrowing .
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

    # 2) Unlinked library's `"Runner.step"` string must NOT hijack `libreal.so` when `Runner::step`
    # is inlined; `Other::f` in `libwrap.so` must NOT hide top-level `f` in `libdep.so`; explicit
    # same-host `so_sym` works without `so:` row; unknown-membership `Alias.__init__` diagnostic
    # must NOT hide bare `__init__` constructor registration!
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
    """Verify , and CMake/Ninja provenance, link ownership, and validation."""
    cxx, ar = _require_cxx()
    repo = tmp_path / "repo"
    cpp_dir = repo / "cpp"
    bdir = cpp_dir / "build"
    reply = bdir / ".cmake" / "api" / "v1" / "reply"

    gen_py = _write_text(repo / "scripts/gen_fmha.py", "import sys\n")
    attn_in = _write_text(
        cpp_dir / "tensorrt_llm/thop/attentionOp.cpp", "int attn_seed() { return 12; }\n"
    )
    prod_in = _write_text(
        cpp_dir / "tensorrt_llm/thop/prod_src.cpp", "int prod_fn() { return 5; }\n"
    )
    _write_text(cpp_dir / "include/shared_stale.h", "inline int sh_val() { return 3; }\n")
    gen_inc = _write_text(bdir / "fmha_params_update.inc", "constexpr int kFmhaGen = 12;\n")
    _write_text(bdir / "fmha_params_update.inc.d", f"{gen_inc}: {gen_py} {attn_in}\n")
    cfg_only_inc = _write_text(bdir / "cfg_only_params.inc", "constexpr int kCfgOnly = 7;\n")
    cfg_seed_in = _write_text(
        cpp_dir / "tensorrt_llm/thop/cfg_seed.h", "constexpr int kSeed = 7;\n"
    )
    _write_text(bdir / "cfg_only_params.inc.d", f"{cfg_only_inc}: {gen_py} {cfg_seed_in}\n")
    gen_cpp = _write_text(bdir / "gen_entry.cpp", 'extern "C" int run_gen_entry() { return 99; }\n')
    _write_text(bdir / "gen_entry.cpp.d", f"{gen_cpp}: {gen_py} {prod_in}\n")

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

    # Unlinked stray archive & cubin in `cpp/tensorrt_llm/kernels/` (must be ignored when `build.ninja` exists)
    unlinked_src = _write_text(
        tmp_path / "unlinked_ar.cpp",
        'extern "C" void stray_unlinked_kernel(int*) {}\n'
        "void __device_stub__stray_unlinked_kernel(int*) {}\n"
        "int stray_boot() { return 1; }\nstatic int g_stray = stray_boot();\n",
    )
    unlinked_o = _compile_obj(cxx, unlinked_src, tmp_path / "unlinked_ar.o", std=None)
    unlinked_cubin = tmp_path / "unlinked_stray.cubin.o"
    unlinked_cubin.write_bytes(
        _patch_elf_as_cuda_cubin(unlinked_o.read_bytes(), {"stray_unlinked_kernel"})
    )
    _make_ar(ar, cpp_dir / "tensorrt_llm/kernels/libstray.a", unlinked_o, unlinked_cubin)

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

    # `-S cpp -B cpp/build`: `build/gen_entry.cpp` is relative to `cm_source_dir = cpp` !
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
    # Materialize `libnixl_mod.so` artifact so multi-config Debug is uniquely detected as built
    (bdir / "libnixl_mod.so").write_bytes(
        (bdir / "CMakeFiles/nixl_mod.dir/nixl_mod.cpp.o").read_bytes()
    )

    # Note `stale_user.cpp.o` has `(STALE)` Ninja deps to exercise conservative header protection!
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
    assert "scripts/gen_fmha.py" in g.dlopen_initializer_files
    assert "cpp/tensorrt_llm/thop/attentionOp.cpp" in g.dlopen_initializer_files
    assert "cpp/tests/gen_test.cpp" not in g.known_files
    assert "cpp/tensorrt_llm/thop/prod_src.cpp" in g.files_for_portal(
        "sym:run_gen_entry", host_arch=arch
    )
    bind_files = g.files_for_portal("portal:libbindings.so:read_fmha_binding", host_arch=arch)
    assert "cpp/tensorrt_llm/thop/bindings.cpp" in bind_files
    assert "cpp/tensorrt_llm/thop/attentionOp.cpp" not in bind_files
    assert "cpp/tensorrt_llm/thop/cfg_seed.h" in bind_files
    assert "scripts/gen_fmha.py" not in bind_files

    assert "cpp/tensorrt_llm/nixl/nixl_mod.cpp" not in bind_files
    dl_files = g.files_for_portal("portal:libbindings.so:<dlopen>", host_arch=arch)
    assert "cpp/tensorrt_llm/thop/prod_src.cpp" in dl_files
    assert "cpp/tensorrt_llm/nixl/nixl_mod.cpp" not in dl_files

    assert "cuda_kernel:stray_unlinked_kernel" not in g.portal_to_objects
    assert "cuda_kernel_alias:stray_unlinked_kernel" not in g.portal_to_objects
    assert "sym:stray_boot" not in g.portal_to_objects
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
    g_unb = build_native_graph(bdir, repo, ninja_deps_text=unbounded_deps)
    assert (
        g_unb.incomplete_host_reason == "unverified_generated_input:generated/mystery_unbounded.inc"
    )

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

    from cbts.coverage.collection.native_build_graph import _resolve_depfile_or_cubin_gen_inputs

    real_repo = Path(__file__).resolve().parents[4]
    if (real_repo / "contracts/engine/v1/request.proto").is_file():
        cfg_ctx = (real_repo / "cpp/build", real_repo / "cpp", real_repo, "cpp/build")
        _, ew_scr, ew_ver = _resolve_depfile_or_cubin_gen_inputs(
            "tensorrt_llm/nanobind/engine_wire/generated/engine/v1/request.pb.h", *cfg_ctx
        )
        assert ew_ver and "contracts/engine/v1/request.proto" in ew_scr
        for bad_gb in ("tensorrt_llm/thop/mystery_unbounded.inc", "mystery_root.inc"):
            assert _resolve_depfile_or_cubin_gen_inputs(bad_gb, *cfg_ctx) == (set(), set(), False)

    # Ambiguous multi-config (when both Debug and Release artifacts exist) fails with config names
    (bdir / "Release").mkdir(exist_ok=True)
    (bdir / "Release" / "libth_common_unbuilt.so").write_bytes(b"placeholder")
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
    """Verify , and on real compiled ELF objects."""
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
        "static int def2_tu_local_helper(int v) { return v + 11; }\n"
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
        "init_fac_helper.cpp": "int init_fac_leaf() { return 55; }\n",
        "init_fac.cpp": (
            "int init_fac_leaf();\n"
            'extern "C" int makeInitPluginFactory() { return init_fac_leaf(); }\n'
        ),
        "init_loader_boot.cpp": (
            "void* lookup_plugin_sym(void*, const char*);\n"
            'static void* s_boot_dl = lookup_plugin_sym(nullptr, "makeInitPluginFactory");\n'
            'extern "C" void* use_boot_dl() { return s_boot_dl; }\n'
        ),
    }

    excl_test_h = _write_text(
        inc_d / "test_only_comdat.h", "inline int test_comdat_bias() { return 999; }\n"
    )
    excl_test_cpp = _write_text(
        repo / "cpp/tests/unit_tests/excluded_comdat_test.cpp",
        (
            '#include "test_only_comdat.h"\n#include "tmpl_impl.h"\ntemplate '
            "int multi_comdat_op<int>(int);\nint run_test_copy() { return "
            "multi_comdat_op<int>(1) + test_comdat_bias(); }\n"
        ),
    )

    compile_specs: list[tuple[Path, list[Path]]] = [
        (leaf1_cpp, [leaf1_cpp]),
        (leaf2_cpp, [leaf2_cpp]),
        (def1_cpp, [def1_cpp, tmpl_h, helper_inl_h]),
        (def2_cpp, [def2_cpp, def2_unique_h, tmpl_h, helper_inl_h]),
        (decl_caller_cpp, [decl_caller_cpp, decl_h]),
        (excl_test_cpp, [excl_test_cpp, excl_test_h, tmpl_h, helper_inl_h]),
        *((_write_text(src_d / fn, body), [src_d / fn]) for fn, body in single_tus.items()),
    ]
    probe_o = _compile_obj(cxx, leaf1_cpp, tmp_path / "probe.o", std=None, pic=False)
    arch = _compiled_host_arch(probe_o)
    extra_plt = ["-ffunction-sections", *(["-fno-plt"] if arch == "x86_64" else [])]
    for sp, _ in compile_specs:
        _compile_obj(cxx, sp, bdir / f"{sp.name}.o", f"-I{inc_d}", *extra_plt)
    g = build_native_graph(
        bdir,
        repo,
        ninja_deps_text=_ninja_deps([(f"{sp.name}.o", ds) for sp, ds in compile_specs]),
        host_arch=arch,
    )

    for pkey in ("sym:call_decl_only", "sym:op_tag_def1", "torch_op:trtllm::multi_op"):
        reached = g.files_for_portal(pkey, host_arch=arch)
        assert "cpp/tensorrt_llm/runtime/leaf_primary.cpp" in reached
        assert "cpp/tensorrt_llm/runtime/leaf_secondary.cpp" in reached
        assert "cpp/tensorrt_llm/runtime/def2_sec.cpp" in reached
        assert "cpp/include/helper_inl.h" in reached
        assert "cpp/include/def2_unique.h" in reached
        assert "cpp/tests/unit_tests/excluded_comdat_test.cpp" not in reached
        assert "cpp/include/test_only_comdat.h" not in reached

    # Unmapped archive member in `so:` or reachable closure declines narrowing (`set()`), never
    # returning mapped sibling only
    g_um = NativeBuildGraph(
        host_archs={arch},
        known_files={"cpp/mapped_sib.cpp"},
        object_files={"mapped_sib.o": {"cpp/mapped_sib.cpp"}},
        portal_to_objects={
            "so:libfoo.so": {"mapped_sib.o", "libhelper.a(unmapped.o)"},
            "sym:call_um": {"mapped_sib.o"},
        },
        object_forward_deps={"mapped_sib.o": {"libhelper.a(unmapped.o)"}},
    )
    assert g_um.files_for_portal("portal:libfoo.so:<dlopen>", host_arch=arch) == set()
    assert g_um.files_for_portal("sym:call_um", host_arch=arch) == set()

    # build_native_graph path: clean WHOLE_ARCHIVE static lib stays mapped, while cross-target
    # same-basename unmapped .a member fails closed!
    _, ar_tool = _require_cxx()
    ar50_d = tmp_path / "ar50"
    ar50_b = ar50_d / "cpp/build"
    (ar50_d / "cpp/src").mkdir(parents=True)
    (ar50_b / "CMakeFiles/wa_st.dir").mkdir(parents=True)
    (ar50_b / "CMakeFiles/sh_ok.dir").mkdir(parents=True)
    wa_cpp = _write_text(ar50_d / "cpp/src/op.cpp", 'extern "C" int wa_fn() { return 7; }\n')
    sh_cpp = _write_text(
        ar50_d / "cpp/src/sh.cpp",
        'extern "C" int wa_fn();\nextern "C" int sh_entry() { return wa_fn(); }\n',
    )
    um_cpp = _write_text(tmp_path / "ext_um_op.cpp", 'extern "C" int um_fn() { return 9; }\n')
    sh_um_cpp = _write_text(
        ar50_d / "cpp/src/sh_um.cpp",
        'extern "C" int um_fn();\nextern "C" int sh_um_entry() { return um_fn(); }\n',
    )
    (ar50_b / "CMakeFiles/sh_bad.dir").mkdir(parents=True)
    wa_o = _compile_obj(cxx, wa_cpp, ar50_b / "CMakeFiles/wa_st.dir/op.cpp.o")
    sh_o = _compile_obj(cxx, sh_cpp, ar50_b / "CMakeFiles/sh_ok.dir/sh.cpp.o")
    sh_um_o = _compile_obj(cxx, sh_um_cpp, ar50_b / "CMakeFiles/sh_bad.dir/sh_um.cpp.o")
    um_tmp_d = tmp_path / "um_same_bn"
    um_tmp_d.mkdir(exist_ok=True)
    um_o = _compile_obj(cxx, um_cpp, um_tmp_d / "op.cpp.o")
    _make_ar(ar_tool, ar50_b / "libwa_st.a", wa_o)
    _make_ar(ar_tool, ar50_b / "libum_st.a", um_o)
    subprocess.run(
        [
            cxx,
            "-shared",
            "-o",
            str(ar50_b / "libsh_ok.so"),
            str(sh_o),
            "-Wl,--whole-archive",
            str(ar50_b / "libwa_st.a"),
            "-Wl,--no-whole-archive",
        ],
        check=True,
    )
    subprocess.run(
        [
            cxx,
            "-shared",
            "-o",
            str(ar50_b / "libsh_bad.so"),
            str(sh_um_o),
            str(ar50_b / "libwa_st.a"),
            str(ar50_b / "libum_st.a"),
        ],
        check=True,
    )
    rep50 = ar50_b / ".cmake/api/v1/reply"
    t50 = [
        _write_target_json(
            rep50,
            "wa_st::@1",
            "STATIC_LIBRARY",
            ["cpp/src/op.cpp"],
            ["libwa_st.a"],
            name="wa_st",
            json_name="t_wa.json",
        ),
        _write_target_json(
            rep50,
            "um_st::@2",
            "STATIC_LIBRARY",
            [],
            ["libum_st.a"],
            name="um_st",
            json_name="t_um.json",
        ),
        _write_target_json(
            rep50,
            "sh_ok::@3",
            "SHARED_LIBRARY",
            ["cpp/src/sh.cpp"],
            ["libsh_ok.so"],
            ["wa_st::@1"],
            link_libs=["-Wl,--whole-archive", "libwa_st.a", "-Wl,--no-whole-archive"],
            name="sh_ok",
            json_name="t_ok.json",
        ),
        _write_target_json(
            rep50,
            "sh_bad::@4",
            "SHARED_LIBRARY",
            ["cpp/src/sh_um.cpp"],
            ["libsh_bad.so"],
            ["wa_st::@1", "um_st::@2"],
            link_libs=["libwa_st.a", "libum_st.a"],
            name="sh_bad",
            json_name="t_bad.json",
        ),
    ]
    _write_codemodel_reply(ar50_b, t50, source_dir=ar50_d, build_dir=ar50_b)
    nd50 = _ninja_deps(
        [
            ("CMakeFiles/wa_st.dir/op.cpp.o", [wa_cpp]),
            ("CMakeFiles/sh_ok.dir/sh.cpp.o", [sh_cpp]),
            ("CMakeFiles/sh_bad.dir/sh_um.cpp.o", [sh_um_cpp]),
        ]
    )
    g50_b = build_native_graph(ar50_b, ar50_d, ninja_deps_text=nd50, host_arch=arch)
    assert g50_b.files_for_portal("portal:libsh_ok.so:sh_entry", host_arch=arch) == {
        "cpp/src/sh.cpp",
        "cpp/src/op.cpp",
    }
    assert g50_b.files_for_portal("portal:libsh_bad.so:sh_um_entry", host_arch=arch) == set()
    assert g50_b.files_for_portal("portal:libsh_bad.so:<dlopen>", host_arch=arch) == set()

    assert "cpp/tensorrt_llm/runtime/inlined_init.cpp" in g.dlopen_initializer_files
    assert "cpp/tensorrt_llm/runtime/py_ext_bindings.cpp" in g.dlopen_initializer_files
    assert "cpp/tensorrt_llm/runtime/cuda_arch_helper.cpp" in g.dlopen_initializer_files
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
    assert "cpp/tensorrt_llm/runtime/init_loader_boot.cpp" in g.dlopen_initializer_files
    assert "cpp/tensorrt_llm/runtime/init_fac.cpp" in g.dlopen_initializer_files
    assert "cpp/tensorrt_llm/runtime/init_fac_helper.cpp" in g.dlopen_initializer_files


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
    assert loaded.source_scan_prefix_map.get("cpp/tensorrt_llm/kernels/") == (
        "unittest/custom/test_lora_reads_cu.py",
    )
    assert "cpp/tensorrt_llm/kernels" not in loaded.source_scan_prefix_map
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
        _has_user_template_arg,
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
        assert _has_user_template_arg(restore_symbol(pos), tc), pos
    for neg in (
        "_ZSt8_DestroyIPN3c109AliasInfoEEvT_S3_",
        "_ZSt4endlIcSt11char_traitsIcEERSt13basic_ostreamIT_T0_ES6_",
    ):
        assert not _has_user_template_arg(restore_symbol(neg), tc), neg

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

    # , (AArch64), multi-section unscoped local closure, Arm64 stored-vs-heap callback, and merge withheld_dlopen
    gm49 = NativeBuildGraph.merge(
        [
            NativeBuildGraph(host_archs={"x86_64"}, known_files={"cpp/a.cpp"}),
            NativeBuildGraph(
                host_archs={"aarch64"},
                dlopen_initializer_files={"scripts/gen_unver.py"},
                incomplete_host_reason="unverified_generated_input:x.inc",
            ),
        ]
    )
    assert gm49.dlopen_initializer_files == {"scripts/gen_unver.py"}
    from cbts.coverage.collection import native_build_graph as _nbg_mod

    for _forbidden_fn in (
        "_scan_exec_range",
        "_decode_x86_64_insn",
        "_x86_modrm_len",
        "_extract_x86_sso_lits",
        "_extract_aarch64_sso_lits",
        "_is_exec_gap_padding",
    ):
        assert not hasattr(_nbg_mod, _forbidden_fn), _forbidden_fn
    p_arr = restore_symbol("_ZN3BoxIA3_iE3runERKi")
    assert p_arr.qualified_name == "Box::run" and p_arr.leaf_name == "run"
    assert _has_user_template_arg(restore_symbol("_ZNKSt8functionIFivEEclEv"), tc)

    # Transitive initializer helper indirect-call veto, dlsym <dlopen> plugin expansion, and
    # exact-vs-fallback cuda_kernel tier
    cxx, _ = _require_cxx()
    bdir_ind = tmp_path / "build_ind"
    bdir_ind.mkdir()
    h_ind = _compile_obj(
        cxx,
        _write_text(
            tmp_path / "ind_h.cpp",
            "int (*volatile g_fp)() = nullptr; int init_h() { return g_fp(); }\n",
        ),
        bdir_ind / "ind_h.o",
    )
    m_ind = _compile_obj(
        cxx,
        _write_text(
            tmp_path / "ind_m.cpp",
            "int init_h(); static int g_v = init_h(); int ex() { return g_v; }\n",
        ),
        bdir_ind / "ind_m.o",
    )
    g_ind = build_native_graph(
        bdir_ind,
        tmp_path,
        ninja_deps_text=_ninja_deps(
            [(h_ind, [tmp_path / "ind_h.cpp"]), (m_ind, [tmp_path / "ind_m.cpp"])], bdir_ind
        ),
        toolchain_facts=tc,
    )
    assert "unresolved_init_helper_indirect" in g_ind.incomplete_host_reason
    g_dl72 = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={"cpp/caller_init.cpp", "cpp/plugin_fac.cpp"},
        object_files={
            "caller_init.o": {"cpp/caller_init.cpp"},
            "plugin_fac.o#makeInitPluginFactory": {"cpp/plugin_fac.cpp"},
        },
        portal_to_objects={
            "so:libcaller.so": {"caller_init.o"},
            "so:libplugin.so": {"plugin_fac.o"},
        },
        object_forward_deps={
            "caller_init.o": {"<dlsym>#0"},
            "<dlsym>#0": {"plugin_fac.o#makeInitPluginFactory"},
        },
    )
    assert g_dl72.files_for_portal("portal:libcaller.so:<dlopen>", host_arch="x86_64") == {
        "cpp/caller_init.cpp",
        "cpp/plugin_fac.cpp",
    }
    g_ck60 = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={"cpp/kern.cubin", "cpp/log.cpp", "cpp/host.cpp"},
        object_files={
            "cubin:cpp/kern.cubin": {"cpp/kern.cubin"},
            "log.o": {"cpp/log.cpp"},
            "host.o#_ZN7host_ns12shared_tokenEi": {"cpp/host.cpp"},
            "host.o#_ZN9cubin_pkg12shared_tokenEi": {"cpp/host.cpp"},
        },
        portal_to_objects={
            "cuda_kernel:_ZN9cubin_pkg12shared_tokenEPf": {"cubin:cpp/kern.cubin"},
            "cuda_kernel_alias:cubin_pkg::shared_token": {"cubin:cpp/kern.cubin"},
            "op_name:shared_token": {"log.o"},
            "sym:shared_token": {"host.o#_ZN7host_ns12shared_tokenEi"},
            "sym:cubin_pkg::shared_token": {"host.o#_ZN9cubin_pkg12shared_tokenEi"},
        },
    )
    assert "cpp/host.cpp" in g_ck60.files_for_portal("cuda_kernel:shared_token", host_arch="x86_64")
    assert "cpp/host.cpp" in g_ck60.files_for_portal(
        "cuda_kernel:cubin_pkg::shared_token", host_arch="x86_64"
    )
    assert not g_ck60.is_verified_portal_match(
        "cuda_kernel:cubin_pkg::shared_token", host_arch="x86_64"
    )


def test_stage2_closed_world_destructors_got_branches_cubin_provenance_and_cross_tu_slots(
    tmp_path: Path,
) -> None:
    """Verify destructor/atexit closure, multi-branch GOT sets, cubin ownership, and cross-TU slots."""
    from cbts.coverage.collection.toolchain_probe import (
        ToolchainFacts,
        _discover_compilers_from_build,
        discover_source_reading_tests,
        merge_toolchain_facts,
        probe_toolchain_facts,
    )

    cxx, _ = _require_cxx()

    # 1. `.fini_array` destructor attributes & `__cxa_atexit` cross-TU destructor leaf closure
    dtor_repo = tmp_path / "dtor_repo"
    dtor_bdir = tmp_path / "dtor_build"
    fini_leaf_cpp = _write_text(dtor_repo / "cpp/fini_leaf.cpp", "void fini_leaf() {}\n")
    attr_leaf_cpp = _write_text(dtor_repo / "cpp/attr_leaf.cpp", "void attr_fini_leaf() {}\n")
    foo_tu_cpp = _write_text(
        dtor_repo / "cpp/foo_dtor.cpp",
        "void fini_leaf();\nstruct Bar { Bar(int); ~Bar(); };\nBar::Bar(int) {}\nBar::~Bar() { fini_leaf(); }\n",
    )
    init_bar_cpp = _write_text(
        dtor_repo / "cpp/init_bar.cpp",
        "void attr_fini_leaf();\nstruct Bar { Bar(int); ~Bar(); };\nBar g_bar(5);\n"
        "__attribute__((destructor)) static void on_unload() { attr_fini_leaf(); }\n",
    )
    dtor_objs = []
    for sp in (fini_leaf_cpp, attr_leaf_cpp, foo_tu_cpp, init_bar_cpp):
        op = _compile_obj(cxx, sp, dtor_bdir / f"{sp.stem}.o", "-fno-plt")
        dtor_objs.append((op, [sp]))
    g_dtor = build_native_graph(
        dtor_bdir, dtor_repo, ninja_deps_text=_ninja_deps(dtor_objs, dtor_bdir)
    )
    assert {
        "cpp/init_bar.cpp",
        "cpp/foo_dtor.cpp",
        "cpp/fini_leaf.cpp",
        "cpp/attr_leaf.cpp",
    } <= g_dtor.dlopen_initializer_files

    # 2. Multi-branch GOT register union `(sel ? d4a : d4b)(x)` under `-Os`/`-O2 -fno-plt` & zero `eff_ind_ok` exemption
    tern_repo = tmp_path / "tern_repo"
    tern_bdir = tmp_path / "tern_build"
    d4a_cpp = _write_text(tern_repo / "cpp/d4a.cpp", "int d4a(int x) { return x + 1; }\n")
    d4b_cpp = _write_text(tern_repo / "cpp/d4b.cpp", "int d4b(int x) { return x + 2; }\n")
    m4_cpp = _write_text(
        tern_repo / "cpp/m4.cpp",
        "int sel = 1;\nint d4a(int);\nint d4b(int);\nint m4(int x) { return (sel ? d4a : d4b)(x); }\n",
    )
    init_m4_cpp = _write_text(tern_repo / "cpp/init_m4.cpp", "int m4(int);\nint g_m4 = m4(4);\n")
    for opt_flag in ("-Os", "-O2"):
        sub_b = tern_bdir / opt_flag.lstrip("-")
        t_objs = [
            (_compile_obj(cxx, sp, sub_b / f"{sp.stem}.o", opt_flag, "-fno-plt"), [sp])
            for sp in (d4a_cpp, d4b_cpp, m4_cpp, init_m4_cpp)
        ]
        g_t = build_native_graph(sub_b, tern_repo, ninja_deps_text=_ninja_deps(t_objs, sub_b))
        assert g_t.incomplete_host_reason == ""
        assert {
            "cpp/init_m4.cpp",
            "cpp/m4.cpp",
            "cpp/d4a.cpp",
            "cpp/d4b.cpp",
        } <= g_t.dlopen_initializer_files

    tb_hook_cpp = _write_text(
        tmp_path / "tb_hook.cpp",
        "namespace torch { struct Library {}; namespace detail { struct "
        "TorchLibraryInit { TorchLibraryInit(const char*, "
        "void(*)(Library&)); }; class class_base { public: virtual "
        "~class_base() = default; }; } template<class T> struct class_ : "
        "detail::class_base {}; }\n"
        "struct Holder { virtual ~Holder() = default; };\nextern int (*s_hook)(int);\n"
        "static void TORCH_LIBRARY_init_ns(torch::Library&) { torch::class_<Holder> c; if (s_hook) s_hook(3); }\n"
        'static torch::detail::TorchLibraryInit g_tb("ns", &TORCH_LIBRARY_init_ns);\n',
    )
    tb_hook_o = _compile_obj(cxx, tb_hook_cpp, tmp_path / "tb_hook.o", "-fno-plt")
    assert parse_elf_bytes(tb_hook_o.read_bytes(), "tb_hook.o").has_unresolved_init_indirect

    # 3. Unproven cubin / named `.cubin.tar.zst` member isolation
    import io
    import tarfile

    def _mk_cubin_elf(sym_name: str) -> bytes:
        sp = _write_text(tmp_path / f"{sym_name}.cpp", f'extern "C" void {sym_name}() {{}}\n')
        op = _compile_obj(cxx, sp, tmp_path / f"{sym_name}.raw.o", std=None, pic=False)
        return _patch_elf_as_cuda_cubin(op.read_bytes(), {sym_name})

    def _mk_tar_zst(dst: Path, members: list[tuple[str, bytes]]) -> None:
        tbuf = io.BytesIO()
        with tarfile.open(fileobj=tbuf, mode="w:") as tf:
            for mname, mbytes in members:
                ti = tarfile.TarInfo(name=mname)
                ti.size = len(mbytes)
                tf.addfile(ti, io.BytesIO(mbytes))
        dst.write_bytes(_compress_zstd_via_libzstd(tbuf.getvalue()))

    cb_repo = tmp_path / "cb_repo"
    cb_bdir = tmp_path / "cb_build"
    cb_dir = cb_repo / "cpp/tensorrt_llm/kernels/fmha/cubin"
    cb_dir.mkdir(parents=True)
    sm90_elf = _mk_cubin_elf("sm90_live_kern")
    rogue_elf = _mk_cubin_elf("rogue_extra_kern")
    sm80_elf = _mk_cubin_elf("sm80_excl_kern")
    unlinked_elf = _mk_cubin_elf("unlinked_extra_kern")
    _mk_tar_zst(
        cb_dir / "sm90_live.cubin.tar.zst",
        [("sm90_live.cubin", sm90_elf), ("rogue_extra.cubin", rogue_elf)],
    )
    _mk_tar_zst(cb_dir / "sm80_only.cubin.tar.zst", [("sm80_only.cubin", sm80_elf)])
    unlinked_cb_dir = cb_repo / "cpp/tensorrt_llm/kernels/unused"
    unlinked_cb_dir.mkdir(parents=True)
    (unlinked_cb_dir / "extra_not_linked.cubin").write_bytes(unlinked_elf)
    _write_text(
        cb_repo / "cpp/CMakeLists.txt",
        "project(trtllm)\nadd_subdirectory(tensorrt_llm/kernels/fmha)\n",
    )
    _write_text(cb_repo / "cpp/tensorrt_llm/kernels/fmha/CMakeLists.txt", "# fmha\n")
    _write_text(unlinked_cb_dir / "CMakeLists.txt", "# unused\n")
    agg_cpp = _write_text(
        cb_bdir / "tensorrt_llm/kernels/fmha/fmha_obj_cubin_aggregator.cpp",
        f"// AUTO-GENERATED by tllm_cubin_archive.cmake\n//   {cb_dir}\n"
        "#define TLLM_INCBIN_NS(...) /**/\n"
        'TLLM_INCBIN_NS(sm90, "a", "b", "c", "sm90_live.cubin");\n'
        'extern "C" const unsigned char kSm90[] = {' + ",".join(map(str, sm90_elf)) + "};\n",
    )
    agg_cb_o = _compile_obj(
        cxx, agg_cpp, cb_bdir / "CMakeFiles/fmha_obj.dir/fmha_obj_cubin_aggregator.cpp.o"
    )
    host_cb_cpp = _write_text(
        cb_repo / "cpp/tensorrt_llm/kernels/fmha/runner.cpp", "int run_cb() { return 1; }\n"
    )
    host_cb_o = _compile_obj(cxx, host_cb_cpp, cb_bdir / "CMakeFiles/fmha_obj.dir/runner.cpp.o")
    cb_arch = _compiled_host_arch(host_cb_o)
    cb_rep = cb_bdir / ".cmake/api/v1/reply"
    _write_codemodel_reply(
        cb_bdir,
        [
            _write_target_json(
                cb_rep,
                "fmha_obj::@1",
                "OBJECT_LIBRARY",
                [
                    "tensorrt_llm/kernels/fmha/runner.cpp",
                    {"path": str(agg_cpp), "isGenerated": True},
                ],
                [
                    "CMakeFiles/fmha_obj.dir/runner.cpp.o",
                    "CMakeFiles/fmha_obj.dir/fmha_obj_cubin_aggregator.cpp.o",
                ],
                paths=("tensorrt_llm/kernels/fmha", "tensorrt_llm/kernels/fmha"),
                backtrace_files=["tensorrt_llm/kernels/fmha/CMakeLists.txt"],
            ),
            _write_target_json(
                cb_rep,
                "unused_obj::@2",
                "OBJECT_LIBRARY",
                ["tensorrt_llm/kernels/unused/extra_not_linked.cubin"],
                [],
                paths=("tensorrt_llm/kernels/unused", "tensorrt_llm/kernels/unused"),
                backtrace_files=["tensorrt_llm/kernels/unused/CMakeLists.txt"],
            ),
            _write_target_json(
                cb_rep,
                "main_so::@3",
                "SHARED_LIBRARY",
                [],
                ["libmain.so"],
                ["fmha_obj::@1"],
                paths=(".", "."),
                backtrace_files=["CMakeLists.txt"],
            ),
        ],
        source_dir=cb_repo / "cpp",
        build_dir=cb_bdir,
    )
    g_cb = build_native_graph(
        cb_bdir,
        cb_repo,
        ninja_deps_text=_ninja_deps([(host_cb_o, [host_cb_cpp]), (agg_cb_o, [agg_cpp])], cb_bdir),
        host_arch=cb_arch,
    )
    assert g_cb.incomplete_host_reason == ""
    assert g_cb.files_for_portal("cuda_kernel:sm90_live_kern", host_arch=cb_arch) == {
        "cpp/tensorrt_llm/kernels/fmha/cubin/sm90_live.cubin.tar.zst"
    }
    assert g_cb.files_for_portal("cuda_kernel:rogue_extra_kern", host_arch=cb_arch) == set()
    assert g_cb.files_for_portal("cuda_kernel:sm80_excl_kern", host_arch=cb_arch) == set()
    assert g_cb.files_for_portal("cuda_kernel:unlinked_extra_kern", host_arch=cb_arch) == set()

    # 4. `toolchain_probe` broken quote recovery, fixed trusted Torch namespaces, intersection, and portal verification
    cc_bdir = tmp_path / "cc_probe"
    cc_bdir.mkdir()
    _write_text(
        cc_bdir / "compile_commands.json",
        json.dumps(
            [
                {"command": '/bad/cxx -DFOO="unterminated -c a.cpp', "file": "a.cpp"},
                {"command": "/good/nvcc -isystem /opt/cutlass/include -c k.cu", "file": "k.cu"},
            ]
        ),
    )
    _, disc_nvcc, _ = _discover_compilers_from_build(cc_bdir)
    assert disc_nvcc == "/good/nvcc"
    tf_p = probe_toolchain_facts(None, None, run_compiler_canaries=False)
    assert "vg_catalog" not in tf_p.external_torch_namespaces
    tf_m = merge_toolchain_facts(
        ToolchainFacts(external_torch_namespaces=("aten", "vg_catalog")),
        ToolchainFacts(external_torch_namespaces=("aten", "prim")),
    )
    assert tf_m is not None and tf_m.external_torch_namespaces == ("aten",)
    sr_repo = tmp_path / "sr_repo"
    _write_text(
        sr_repo / "scripts/gen_kv.py",
        "from pathlib import Path\nREPO = Path(__file__).resolve().parents[1]\n"
        'FMHA_DIR = REPO / "cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha"\n'
        'META_HEADER = FMHA_DIR / "cubin/kernelMetaInfoStageKv.h"\n',
    )
    _write_text(
        sr_repo / "tests/unittest/scripts/test_gen_kv.py",
        "import importlib.util\nfrom pathlib import Path\n"
        "def _load():\n    p = Path(__file__).resolve().parents[3] / 'scripts/gen_kv.py'\n"
        "    s = importlib.util.spec_from_file_location('g', p)\n    m = importlib.util.module_from_spec(s); return m\n"
        "def test_m():\n    g = _load(); assert g.META_HEADER.read_text()\n",
    )
    sr_map = discover_source_reading_tests(sr_repo)
    assert "unittest/scripts/test_gen_kv.py" in sr_map.get(
        "cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/", ()
    )

    g_unver_op = NativeBuildGraph(
        host_archs={"x86_64"},
        portal_to_objects={
            "torch_reg_obj": {"r.o"},
            "op_name:vg_catalog": {"r.o"},
            "op_name:swiglu_block_fp8": {"r.o"},
            "sym:swiglu_block_fp8": {"r.o#_Z16swiglu_block_fp8v"},
        },
    )
    assert not g_unver_op.is_verified_portal_match(
        "torch_op:vg_catalog::swiglu_block_fp8", host_arch="x86_64"
    )

    # 5. Sequential `configure_file`, `.d` intermediate `stage.h`, `||` order-only header, and `stub_ok` exclusion
    pr_repo = tmp_path / "pr_repo"
    pr_bdir = tmp_path / "pr_build"
    _write_text(pr_repo / "cpp/input.h", "constexpr int kIn = 7;\n")
    decoy_h = _write_text(pr_repo / "cpp/decoy.h", "constexpr int kDecoy = 0;\n")
    _write_text(
        pr_repo / "cpp/CMakeLists.txt",
        "configure_file(${SRC_HDR} ${CMAKE_CURRENT_BINARY_DIR}/ambig.h COPYONLY)\nset(SRC_HDR decoy.h)\n",
    )
    ambig_h = _write_text(pr_bdir / "ambig.h", "constexpr int kA = 1;\n")
    ambig_u_cpp = _write_text(
        pr_repo / "cpp/use_ambig.cpp", '#include "ambig.h"\nint f_a() { return kA; }\n'
    )
    ambig_o = _compile_obj(cxx, ambig_u_cpp, pr_bdir / "use_ambig.o", f"-I{pr_bdir}")
    g_ambig = build_native_graph(
        pr_bdir, pr_repo, ninja_deps_text=_ninja_deps([(ambig_o, [ambig_u_cpp, ambig_h])], pr_bdir)
    )
    assert "unverified_generated_input:ambig.h" in g_ambig.incomplete_host_reason
    assert decoy_h.relative_to(pr_repo).as_posix() not in g_ambig.known_files

    st_repo = tmp_path / "st_repo"
    st_bdir = tmp_path / "st_build"
    st_in_h = _write_text(st_repo / "cpp/input.h", "constexpr int kSt = 9;\n")
    st_py = _write_text(st_repo / "scripts/gen_st.py", "import sys\n")
    stub_py = _write_text(
        st_repo / "scripts/pure_stub.py",
        'with open("stub.h", "w") as f:\n    f.write("constexpr int kStub = 1;\\n")\n',
    )
    stage_h = _write_text(st_bdir / "stage.h", "constexpr int kSt = 9;\n")
    stub_h = _write_text(st_bdir / "stub.h", "constexpr int kStub = 1;\n")
    gen_st_cpp = _write_text(
        st_bdir / "generated.cpp", '#include "stub.h"\nint run_st() { return kStub; }\n'
    )
    _write_text(st_bdir / "generated.cpp.d", f"{gen_st_cpp}: {st_py} {stage_h}\n")
    _write_text(
        st_bdir / "build.ninja",
        f"build stage.h: CUSTOM_COMMAND | {st_py}\n"
        f"build stub.h: CUSTOM_COMMAND | {stub_py}\n"
        f"build generated.cpp: CUSTOM_COMMAND | {st_py} || stage.h\n"
        "build generated.cpp.o: CXX_COMPILER generated.cpp || stub.h\n",
    )
    gen_st_o = _compile_obj(cxx, gen_st_cpp, st_bdir / "generated.cpp.o", f"-I{st_bdir}")
    g_st_unver = build_native_graph(
        st_bdir, st_repo, ninja_deps_text=_ninja_deps([(gen_st_o, [gen_st_cpp, stub_h])], st_bdir)
    )
    assert "unverified_generated_input" in g_st_unver.incomplete_host_reason
    _write_text(st_bdir / "stage.h.d", f"{stage_h}: {st_in_h}\n")
    _write_text(st_bdir / "stub.h.d", f"{stub_h}: {stub_py}\n")
    g_st_ok = build_native_graph(
        st_bdir, st_repo, ninja_deps_text=_ninja_deps([(gen_st_o, [gen_st_cpp, stub_h])], st_bdir)
    )
    assert g_st_ok.incomplete_host_reason == ""
    assert "cpp/input.h" in g_st_ok.files_for_portal(
        "sym:run_st", host_arch=_compiled_host_arch(gen_st_o)
    )
    assert "scripts/pure_stub.py" in g_st_ok.dlopen_initializer_files
    assert "scripts/gen_st.py" in g_st_ok.dlopen_initializer_files

    # 6. Cross-TU `STT_NOTYPE` `PyModuleDef`/`PyModuleDef_Slot`/`PyMethodDef`, nested
    # `OBJECT_LIBRARY`, and `merge()` `incomplete_host_reason`
    py_repo = tmp_path / "py_repo"
    py_bdir = tmp_path / "py_build"
    py_hdr = (
        "#include <cstdint>\n"
        "struct FakeMeth { const char* ml_name; void* (*ml_meth)(void*, void*); int ml_flags; const char* ml_doc; };\n"
        "struct FakeSlot { int slot; void* value; };\n"
        "struct FakeMod { std::uintptr_t head[5]; const char* name; const "
        "char* doc; std::intptr_t sz; FakeMeth* m; FakeSlot* slots; };\n"
        "struct FakeTypeSpec { const char* name; int bsz; int isz; unsigned int flags; FakeSlot* slots; };\n"
        'extern "C" void* PyModuleDef_Init(void*);\nextern "C" void* PyType_FromSpec(void*);\n'
    )
    exec_leaf_cpp = _write_text(py_repo / "cpp/exec_leaf.cpp", "int exec_leaf() { return 37; }\n")
    state_leaf_cpp = _write_text(
        py_repo / "cpp/state_leaf.cpp", "int state_leaf() { return 42; }\n"
    )
    norm_leaf_cpp = _write_text(py_repo / "cpp/norm_leaf.cpp", "int norm_leaf() { return 1; }\n")
    slots_cpp = _write_text(
        py_repo / "cpp/slots.cpp",
        py_hdr + "int exec_leaf();\nstatic int my_exec(void*) { return exec_leaf(); }\n"
        "FakeSlot ext_slots[] = {{2, reinterpret_cast<void*>(&my_exec)}, {0, nullptr}};\n",
    )
    desc_cpp = _write_text(
        py_repo / "cpp/desc.cpp",
        py_hdr
        + 'extern FakeSlot ext_slots[];\nFakeMod ext_def = {{1,0,0,0,0}, "m", nullptr, 0, nullptr, ext_slots};\n',
    )
    meth_cpp = _write_text(
        py_repo / "cpp/meth.cpp",
        py_hdr + "int state_leaf();\nint norm_leaf();\n"
        "static void* gs_cb(void*, void*) { return reinterpret_cast<void*>(state_leaf()); }\n"
        "static void* nm_cb(void*, void*) { return reinterpret_cast<void*>(norm_leaf()); }\n"
        'FakeMeth ext_meths[] = {{"__getstate__", &gs_cb, 4, nullptr}, '
        '{"plain", &nm_cb, 4, nullptr}, {nullptr, nullptr, 0, nullptr}};\n',
    )
    spec_cpp = _write_text(
        py_repo / "cpp/spec.cpp",
        py_hdr
        + "extern FakeMeth ext_meths[];\nstatic FakeSlot tp_s[] = {{64, ext_meths}, {0, nullptr}};\n"
        'static FakeTypeSpec tp_sp = {"m.Req", 16, 0, 0, tp_s};\nvoid* make_tp() { return PyType_FromSpec(&tp_sp); }\n',
    )
    mod_hlp_cpp = _write_text(
        py_repo / "cpp/mod_hlp.cpp",
        py_hdr
        + (
            "extern FakeMod ext_def;\nvoid* make_ tp();\nvoid* init_helper() { "
            "return PyModuleDef_Init(&ext_def); }\n"
        ).replace("make_ tp", "make_tp"),
    )
    py_init_cpp = _write_text(
        py_repo / "cpp/init.cpp",
        (
            'void* init_helper();\nvoid* make_tp();\nextern "C" void* '
            "PyInit__m() { (void)make_tp(); return init_helper(); }\n"
        ),
    )
    py_tus = [
        exec_leaf_cpp,
        state_leaf_cpp,
        norm_leaf_cpp,
        slots_cpp,
        desc_cpp,
        meth_cpp,
        spec_cpp,
        mod_hlp_cpp,
        py_init_cpp,
    ]
    py_objs = {
        sp.stem: _compile_obj(cxx, sp, py_bdir / f"{sp.stem}.o", "-fno-plt") for sp in py_tus
    }
    py_arch = _compiled_host_arch(py_objs["init"])
    py_rep = py_bdir / ".cmake/api/v1/reply"
    _write_codemodel_reply(
        py_bdir,
        [
            _write_target_json(
                py_rep,
                "obj_leaf::@1",
                "OBJECT_LIBRARY",
                ["cpp/exec_leaf.cpp", "cpp/state_leaf.cpp", "cpp/norm_leaf.cpp"],
                [f"{n}.o" for n in ("exec_leaf", "state_leaf", "norm_leaf")],
            ),
            _write_target_json(
                py_rep,
                "obj_mid::@2",
                "OBJECT_LIBRARY",
                [
                    "cpp/slots.cpp",
                    "cpp/desc.cpp",
                    "cpp/meth.cpp",
                    "cpp/spec.cpp",
                    "cpp/mod_hlp.cpp",
                ],
                [f"{n}.o" for n in ("slots", "desc", "meth", "spec", "mod_hlp")],
                ["obj_leaf::@1"],
            ),
            _write_target_json(
                py_rep,
                "ext_so::@3",
                "MODULE_LIBRARY",
                ["cpp/init.cpp"],
                ["init.o", "_m.so"],
                ["obj_mid::@2"],
            ),
        ],
        source_dir=py_repo,
        build_dir=py_bdir,
    )
    g_py = build_native_graph(
        py_bdir,
        py_repo,
        ninja_deps_text=_ninja_deps([(py_objs[sp.stem], [sp]) for sp in py_tus], py_bdir),
        host_arch=py_arch,
    )
    assert g_py.incomplete_host_reason == ""
    assert {
        "cpp/init.cpp",
        "cpp/mod_hlp.cpp",
        "cpp/desc.cpp",
        "cpp/slots.cpp",
        "cpp/exec_leaf.cpp",
        "cpp/spec.cpp",
        "cpp/meth.cpp",
        "cpp/state_leaf.cpp",
        "cpp/norm_leaf.cpp",
    } <= g_py.dlopen_initializer_files

    gm_keep = NativeBuildGraph.merge(
        [
            NativeBuildGraph(host_archs={"x86_64"}, known_files={"cpp/ok.cpp"}),
            NativeBuildGraph(
                host_archs={"aarch64"}, incomplete_host_reason="unresolved_init_indirect:arm.o"
            ),
        ]
    )
    assert (
        gm_keep.extract_host_subgraph("aarch64").incomplete_host_reason
        == "unresolved_init_indirect:arm.o"
    )
    assert gm_keep.extract_host_subgraph("x86_64").incomplete_host_reason == ""
    gm_all_bad = NativeBuildGraph.merge(
        [
            NativeBuildGraph(
                host_archs={"aarch64"}, incomplete_host_reason="unresolved_init_indirect:arm.o"
            ),
        ]
    )
    assert gm_all_bad.incomplete_host_reason == "unresolved_init_indirect:arm.o"

    # 7 & 8. Plain-name 140B `cubin:` launcher, standalone stub, no `::` split, `dlsym` with
    # `log_trace` & CXX11_ABI=0, and GOT init provider
    dl_repo = tmp_path / "dl_repo"
    dl_bdir = tmp_path / "dl_build"
    fac_cpp = _write_text(
        dl_repo / "cpp/nixl_fac.cpp", 'extern "C" int createNixlTransferAgent() { return 7; }\n'
    )
    prov_hlp_cpp = _write_text(dl_repo / "cpp/prov_hlp.cpp", "int prov_hlp() { return 3; }\n")
    prov_cpp = _write_text(
        dl_repo / "cpp/prov.cpp",
        "int prov_hlp();\nint init_got_provider() { return prov_hlp(); }\n",
    )
    wrap_cpp = _write_text(
        dl_repo / "cpp/wrap.cpp",
        'extern "C" void* dlsym(void*, const char*);\nvoid* load_nixl(const char* s) { return dlsym(nullptr, s); }\n',
    )
    caller_cpp = _write_text(
        dl_repo / "cpp/caller.cpp",
        '#include <string>\nextern "C" void log_trace(const char*);\nvoid* load_nixl(const char*);\n'
        'extern "C" int run_nixl() { log_trace("createNixlTransferAgent"); '
        'std::string k("createNixlTransferAgent"); return '
        "reinterpret_cast<int(*)()>(load_nixl(k.c_str()))(); }\n"
        'extern "C" int run_plain() { log_trace("createNixlTransferAgent"); return 0; }\n'
        'const char* diag_str() { return "diag::launch"; }\n',
    )
    boot_got_cpp = _write_text(
        dl_repo / "cpp/boot_got.cpp",
        "int init_got_provider();\nstruct Reg { int (*fp)(); };\nvoid ext_reg(const Reg&);\n"
        "static int boot_r() { Reg r{&init_got_provider}; ext_reg(r); return 1; }\nint g_r = boot_r();\n",
    )
    for abi_v in ("0", "1"):
        ab_b = dl_bdir / f"abi{abi_v}"
        dl_tus = [fac_cpp, prov_hlp_cpp, prov_cpp, wrap_cpp, caller_cpp, boot_got_cpp]
        dl_os = [
            (
                _compile_obj(
                    cxx,
                    sp,
                    ab_b / f"{sp.stem}.o",
                    f"-D_GLIBCXX_USE_CXX11_ABI={abi_v}",
                    "-ffunction-sections",
                    "-fno-plt",
                ),
                [sp],
            )
            for sp in dl_tus
        ]
        g_dl = build_native_graph(ab_b, dl_repo, ninja_deps_text=_ninja_deps(dl_os, ab_b))
        dl_arch = next(iter(g_dl.host_archs))
        assert "cpp/nixl_fac.cpp" in g_dl.files_for_portal("sym:run_nixl", host_arch=dl_arch)
        assert "cpp/nixl_fac.cpp" not in g_dl.files_for_portal("sym:run_plain", host_arch=dl_arch)
        assert "op_name:launch" not in g_dl.portal_to_objects
        assert {
            "cpp/boot_got.cpp",
            "cpp/prov.cpp",
            "cpp/prov_hlp.cpp",
        } <= g_dl.dlopen_initializer_files

    k140 = "fmha_sm100_e4m3_bf16_paged_causal_ctx_h32_kv2_d256_s256_" + ("x" * 84)
    g_k140 = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={"cpp/k.cubin.tar.zst", "cpp/launcher.cpp", "cpp/stub.cpp", "cpp/other_ns.cpp"},
        object_files={
            "cubin:cpp/k.cubin.tar.zst": {"cpp/k.cubin.tar.zst"},
            "launcher.o": {"cpp/launcher.cpp"},
            "stub.o#__device_stub__launch": {"cpp/stub.cpp"},
            "ns.o#_ZN7host_ns6launchEi": {"cpp/other_ns.cpp"},
        },
        portal_to_objects={
            f"cubin:{k140}": {"cubin:cpp/k.cubin.tar.zst"},
            f"op_name:{k140}": {"launcher.o"},
            "cuda_kernel:launch": {"cubin:cpp/k.cubin.tar.zst"},
            "sym:launch": {"stub.o#__device_stub__launch", "ns.o#_ZN7host_ns6launchEi"},
        },
    )
    assert g_k140.files_for_portal(f"cubin:{k140}", host_arch="x86_64") == {
        "cpp/k.cubin.tar.zst",
        "cpp/launcher.cpp",
    }
    assert g_k140.files_for_portal("cuda_kernel:launch", host_arch="x86_64") == {
        "cpp/k.cubin.tar.zst",
        "cpp/stub.cpp",
    }


def test_non_pic_dtors_conditional_got_cubin_stamps_active_cmake_and_slot_tables(
    tmp_path: Path,
) -> None:
    """Verify non-PIC destructors, conditional GOT merges, cubin SHA stamps, and COMDAT isolation."""
    import io
    import tarfile

    import cbts.coverage.collection.native_build_graph as nbg

    cxx, _ar = _require_cxx()
    clangxx = shutil.which("clang++")
    compilers = [("gxx", cxx), *([("clangxx", clangxx)] if clangxx and clangxx != cxx else [])]

    def _mk_cubin_bytes(sym_nm: str) -> bytes:
        c_src = _write_text(tmp_path / f"_cb_{sym_nm}.cpp", f'extern "C" void {sym_nm}() {{}}\n')
        c_obj = _compile_obj(cxx, c_src, tmp_path / f"_cb_{sym_nm}.o", opt="-O1", pic=False)
        return _patch_elf_as_cuda_cubin(c_obj.read_bytes(), {sym_nm})

    def _mk_zst_archive(dst: Path, members: list[tuple[str, bytes]]) -> Path:
        raw_tar = io.BytesIO()
        with tarfile.open(fileobj=raw_tar, mode="w:") as tf:
            for m_nm, m_bytes in members:
                ti = tarfile.TarInfo(name=m_nm)
                ti.size = len(m_bytes)
                tf.addfile(ti, io.BytesIO(m_bytes))
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(_compress_zstd_via_libzstd(raw_tar.getvalue()))
        return dst

    # 1. Non-PIC `-O2` `Foo g(5)` passes `_ZN3FooD1Ev` via immediate relocation into `jmp __cxa_atexit`
    for ctag, comp in compilers:
        np_repo, np_bdir = tmp_path / f"np_{ctag}_repo", tmp_path / f"np_{ctag}_bdir"
        s_fini = _write_text(np_repo / "cpp/fini.cpp", "void fini_leaf() {}\n")
        s_foo = _write_text(
            np_repo / "cpp/foo.cpp",
            "void fini_leaf();\nstruct Foo { Foo(int); ~Foo(); };\nFoo::Foo(int) {}\nFoo::~Foo() { fini_leaf(); }\n",
        )
        s_init = _write_text(
            np_repo / "cpp/init.cpp", "struct Foo { Foo(int); ~Foo(); };\nFoo g(5);\n"
        )
        np_os = [
            (
                _compile_obj(
                    comp, sp, np_bdir / f"{sp.stem}.o", "-fno-pic", "-fno-pie", opt="-O2", pic=False
                ),
                [sp],
            )
            for sp in (s_fini, s_foo, s_init)
        ]
        g_np = build_native_graph(np_bdir, np_repo, ninja_deps_text=_ninja_deps(np_os, np_bdir))
        assert {"cpp/init.cpp", "cpp/foo.cpp", "cpp/fini.cpp"} <= g_np.dlopen_initializer_files

    # 2. Pure ELF multi-branch GOT calls, AArch64 `csel`, static `.bss` `s_hook`, and `PyInit_*` virtual calls
    assert not hasattr(nbg, "_scan_exec_range") and not hasattr(nbg, "_decode_x86_64_insn")

    if (
        clangxx
        and subprocess.run(
            [clangxx, "--target=aarch64-linux-gnu", "-x", "c++", "-", "-fsyntax-only"],
            input="int f();\n",
            text=True,
            capture_output=True,
        ).returncode
        == 0
    ):
        for opt_a in ("-Os", "-O2"):
            ar_r, ar_b = tmp_path / f"arm_csel_{opt_a}_r", tmp_path / f"arm_csel_{opt_a}_b"
            sa = _write_text(ar_r / "cpp/d4a.cpp", "int d4a(int x) { return x + 1; }\n")
            sb = _write_text(ar_r / "cpp/d4b.cpp", "int d4b(int x) { return x + 2; }\n")
            sm = _write_text(
                ar_r / "cpp/m4.cpp",
                "int sel = 1; int d4a(int); int d4b(int); int m4(int x) { return (sel ? d4a : d4b)(x); }\n",
            )
            si = _write_text(ar_r / "cpp/init.cpp", "int m4(int); int g = m4(3);\n")
            ar_os = [
                (
                    _compile_obj(
                        clangxx,
                        sp,
                        ar_b / f"{sp.stem}.o",
                        "--target=aarch64-linux-gnu",
                        "-fno-plt",
                        opt=opt_a,
                    ),
                    [sp],
                )
                for sp in (sa, sb, sm, si)
            ]
            g_arm = build_native_graph(
                ar_b, ar_r, ninja_deps_text=_ninja_deps(ar_os, ar_b), host_arch="aarch64"
            )
            assert g_arm.incomplete_host_reason == ""
            assert {
                "cpp/init.cpp",
                "cpp/m4.cpp",
                "cpp/d4a.cpp",
                "cpp/d4b.cpp",
            } <= g_arm.dlopen_initializer_files

    shook_cpp = _write_text(
        tmp_path / "shook_repo/cpp/shook.cpp",
        "namespace torch { struct Library {}; namespace detail { struct "
        "TorchLibraryInit { TorchLibraryInit(const char*, "
        "void(*)(Library&)); };"
        " class class_base { public: virtual ~class_base() = default; }; } "
        "template<class T> struct class_ : detail::class_base {}; }\n"
        "struct Holder { virtual ~Holder() = default; };\n"
        "static int hidden_target(int x) { return x + 7; }\nstatic int (*s_hook)(int) = nullptr;\n"
        "static void TORCH_LIBRARY_init_a(torch::Library&) { s_hook = &hidden_target; }\n"
        "static void TORCH_LIBRARY_init_b(torch::Library&) { torch::class_<Holder> c; if (s_hook) s_hook(3); }\n"
        'static torch::detail::TorchLibraryInit g_a("a", &TORCH_LIBRARY_init_a);\n'
        'static torch::detail::TorchLibraryInit g_b("b", &TORCH_LIBRARY_init_b);\n',
    )
    shook_o = _compile_obj(cxx, shook_cpp, tmp_path / "shook_bdir/shook.o", "-fno-plt", opt="-O2")
    assert parse_elf_bytes(shook_o.read_bytes(), "shook.o").has_unresolved_init_indirect

    pure_tl_cpp = _write_text(
        tmp_path / "pure_tl_repo/cpp/pure_tl.cpp",
        "namespace torch { struct Library; namespace detail { class "
        "class_base { public: virtual ~class_base() = default; };"
        " struct TorchLibraryInit { TorchLibraryInit(const char*, void(*)(Library&)); }; }\n"
        "template<class T> struct class_ : detail::class_base { "
        "class_(const char*, const char*); class_& def(const char*, void "
        "(T::*)()); };\n"
        "struct Library { template<class T> torch::class_<T> class_(const "
        'char* n) { return torch::class_<T>("t", n); } }; }\n'
        "struct CommPipe { virtual ~CommPipe(); void send(); };\n"
        "static void TORCH_LIBRARY_init_trtllm(torch::Library& m) { "
        'm.class_<CommPipe>("CommPipe").def("send", &CommPipe::send); '
        "CommPipe* volatile p = nullptr; if (p) delete p; }\n"
        'static torch::detail::TorchLibraryInit g_reg("trtllm", &TORCH_LIBRARY_init_trtllm);\n',
    )
    pure_tl_o = _compile_obj(
        cxx, pure_tl_cpp, tmp_path / "pure_tl_bdir/pure_tl.o", "-fno-plt", opt="-O2"
    )
    assert not parse_elf_bytes(pure_tl_o.read_bytes(), "pure_tl.o").has_unresolved_init_indirect

    pyi_r, pyi_b = tmp_path / "pyi_r", tmp_path / "pyi_b"
    s_pr = _write_text(pyi_r / "cpp/parse_r.cpp", "void parse_r() {}\n")
    s_prof = _write_text(
        pyi_r / "cpp/prof.cpp",
        (
            "#include <stdexcept>\nvoid parse_r();\nint "
            "initializeProfilerRegions() { try { parse_r(); return 0; } catch "
            "(const std::exception& e) { return e.what()[0]; } }\n"
        ),
    )
    s_pyb = _write_text(
        pyi_r / "cpp/bind.cpp",
        (
            'int initializeProfilerRegions();\nextern "C" void* '
            "PyInit_bindings() { (void)initializeProfilerRegions(); return "
            "nullptr; }\n"
        ),
    )
    pyi_os = [
        (_compile_obj(cxx, sp, pyi_b / f"{sp.stem}.o", opt="-O2"), [sp])
        for sp in (s_pr, s_prof, s_pyb)
    ]
    g_pyi = build_native_graph(pyi_b, pyi_r, ninja_deps_text=_ninja_deps(pyi_os, pyi_b))
    assert (
        g_pyi.incomplete_host_reason == ""
        and {"cpp/bind.cpp", "cpp/prof.cpp", "cpp/parse_r.cpp"} <= g_pyi.dlopen_initializer_files
    )

    # 3. Order-only cubin exclusion, shared-stamp SHA-256 matching, non-`.cu` `.nv_fatbin`,
    # Makefiles `.d`, and `merge()` checks
    cb_r, cb_b = tmp_path / "cb_stamp_r", tmp_path / "cb_stamp_b"
    sm90_bytes = _mk_cubin_bytes("sm90_stamp_kern")
    rogue_bytes = _mk_cubin_bytes("rogue_stamp_kern")
    sm80_bytes = _mk_cubin_bytes("sm80_stamp_kern")
    z90 = _mk_zst_archive(
        cb_r / "cpp/tensorrt_llm/kernels/fmha/cubin/sm90_live.cubin.tar.zst",
        [("sm90_live.cubin", sm90_bytes), ("rogue_extra.cubin", rogue_bytes)],
    )
    z80 = _mk_zst_archive(
        cb_r / "cpp/tensorrt_llm/kernels/fmha/cubin/sm80_only.cubin.tar.zst",
        [("sm80_only.cubin", sm80_bytes)],
    )
    arr_vals = ",".join(str(v) for v in sm90_bytes)
    s_emb = _write_text(
        cb_r / "cpp/tensorrt_llm/kernels/fmha/runner.cpp",
        f'extern "C" const unsigned char kImg[] = {{{arr_vals}}};\nint u() {{ return kImg[0]; }}\n',
    )
    o_emb = _compile_obj(cxx, s_emb, cb_b / "runner.cpp.o", opt="-O2")
    _write_text(
        cb_b / "build.ninja",
        (
            f"build fmha.stamp: CUSTOM_COMMAND {z90} {z80}\nbuild runner.cpp.o: "
            f"CXX_COMPILER {s_emb} || fmha.stamp\nbuild libmain.so: CXX_SHARED_LIBRARY_LINKER "
            f"runner.cpp.o\n"
        ),
    )
    g_stamp_ok = build_native_graph(
        cb_b, cb_r, ninja_deps_text=_ninja_deps([(o_emb, [s_emb])], cb_b)
    )
    assert g_stamp_ok.incomplete_host_reason == ""
    assert (
        "cpp/tensorrt_llm/kernels/fmha/cubin/sm90_live.cubin.tar.zst"
        in g_stamp_ok.files_for_portal("cuda_kernel:sm90_stamp_kern")
    )
    assert g_stamp_ok.files_for_portal("cuda_kernel:rogue_stamp_kern") == set()
    assert g_stamp_ok.files_for_portal("cuda_kernel:sm80_stamp_kern") == set()
    assert (
        "cpp/tensorrt_llm/kernels/fmha/cubin/sm80_only.cubin.tar.zst" not in g_stamp_ok.known_files
    )

    cb_b2 = tmp_path / "cb_stamp_noemb_b"
    s_noemb = _write_text(
        cb_r / "cpp/tensorrt_llm/kernels/fmha/plain.cpp", "int p() { return 1; }\n"
    )
    o_noemb = _compile_obj(cxx, s_noemb, cb_b2 / "plain.cpp.o", opt="-O2")
    _write_text(
        cb_b2 / "build.ninja",
        (
            f"build fmha.stamp: CUSTOM_COMMAND {z90} {z80}\nbuild plain.cpp.o: "
            f"CXX_COMPILER {s_noemb} || fmha.stamp\nbuild libmain.so: CXX_SHARED_LIBRARY_LINKER "
            f"plain.cpp.o\n"
        ),
    )
    g_stamp_bad = build_native_graph(
        cb_b2, cb_r, ninja_deps_text=_ninja_deps([(o_noemb, [s_noemb])], cb_b2)
    )
    assert "unproven_cubin_ownership" in g_stamp_bad.incomplete_host_reason
    assert g_stamp_bad.files_for_portal("cuda_kernel:rogue_stamp_kern") == set()

    mk_r, mk_b = tmp_path / "mk_r", tmp_path / "mk_b"
    mk_h = _write_text(mk_r / "cpp/inc.h", "inline int hv() { return 3; }\n")
    mk_s = _write_text(
        mk_r / "cpp/a.cpp", '#include "inc.h"\nextern "C" int mk_fn() { return hv(); }\n'
    )
    _write_text(mk_b / "CMakeCache.txt", "CMAKE_GENERATOR:INTERNAL=Unix Makefiles\n")
    _compile_obj(cxx, mk_s, mk_b / "CMakeFiles/m.dir/a.cpp.o", f"-I{mk_r / 'cpp'}", opt="-O1")
    assert build_native_graph(mk_b, mk_r).incomplete_host_reason == "missing_makefile_deps"
    _write_text(
        mk_b / "CMakeFiles/m.dir/compiler_depend.make",
        f"CMakeFiles/m.dir/a.cpp.o: {mk_s} \\\n  {mk_h}\n",
    )
    g_mk = build_native_graph(mk_b, mk_r)
    assert g_mk.incomplete_host_reason == "" and g_mk.files_for_portal("sym:mk_fn") == {
        "cpp/a.cpp",
        "cpp/inc.h",
    }

    with pytest.raises(ValueError):
        NativeBuildGraph.merge(
            [NativeBuildGraph(host_archs={"x86_64"}), NativeBuildGraph(host_archs={"x86_64"})]
        )
    with pytest.raises(ValueError):
        NativeBuildGraph.merge(
            [
                NativeBuildGraph(host_archs={"x86_64"}, commit="c1"),
                NativeBuildGraph(host_archs={"aarch64"}, commit="c2"),
            ]
        )
    gm_full = NativeBuildGraph.merge(
        [
            NativeBuildGraph(
                host_archs={"x86_64"},
                known_files={"cpp/x.cpp"},
                object_files={"x.o": {"cpp/x.cpp"}},
                portal_to_objects={"sym:fx": {"x.o"}},
                commit="c1",
            ),
            NativeBuildGraph(
                host_archs={"aarch64"},
                known_files={"cpp/a.cpp"},
                object_files={"a.o": {"cpp/a.cpp"}},
                portal_to_objects={"sym:fa": {"a.o"}},
                commit="c1",
            ),
        ]
    )
    gm_part = NativeBuildGraph.merge(
        [
            gm_full,
            NativeBuildGraph(host_archs={"aarch64"}, incomplete_host_reason="bad_arm", commit="c1"),
        ]
    )
    assert gm_part.host_archs == {"x86_64"} and gm_part.files_for_portal(
        "sym:fx", host_arch="x86_64"
    ) == {"cpp/x.cpp"}
    assert gm_part.files_for_portal("sym:fa", host_arch="aarch64") == set()
    assert gm_part.per_host_meta["aarch64"]["incomplete_host_reason"] == "bad_arm"

    # 4. Static `_deps/` headers, sequential `add_subdirectory` snapshot, `||
    # CMakeFiles/<phony>`, and dead subdir `COPYONLY`
    cm_r, cm_b = tmp_path / "cm_walk_r", tmp_path / "cm_walk_b"
    real_in = _write_text(cm_r / "cpp/real_in.h", "constexpr int kV = 5;\n")
    _write_text(cm_r / "cpp/later_decoy.h", "constexpr int kV = 0;\n")
    live_hdr = _write_text(cm_r / "cpp/include/live.h", "constexpr int kL = 2;\n")
    _write_text(cm_r / "cpp/dead_sub/decoy.h", "constexpr int kD = 0;\n")
    _write_text(
        cm_r / "cpp/CMakeLists.txt",
        "set(H real_in.h)\nadd_subdirectory(sub)\nset(H later_decoy.h)\n",
    )
    _write_text(
        cm_r / "cpp/sub/CMakeLists.txt",
        "configure_file(${CMAKE_SOURCE_DIR}/${H} ${CMAKE_CURRENT_BINARY_DIR}/gen.h COPYONLY)\n",
    )
    _write_text(
        cm_r / "cpp/dead_sub/CMakeLists.txt",
        (
            "configure_file(decoy.h ${CMAKE_SOURCE_DIR}/include/live.h "
            "COPYONLY)\nconfigure_file(${UNDEF_V} ${CMAKE_SOURCE_DIR}/include/"
            "live.h COPYONLY)\n"
        ),
    )
    gen_sub_h = _write_text(cm_b / "sub/gen.h", real_in.read_text())
    nb_static_h = _write_text(
        cm_b / "_deps/nanobind-src/include/nanobind/nanobind.h", "#pragma once\n"
    )
    cm_u_cpp = _write_text(
        cm_r / "cpp/u.cpp",
        '#include "sub/gen.h"\n#include "include/live.h"\nextern "C" int u() { return kV + kL; }\n',
    )
    cm_u_o = _compile_obj(cxx, cm_u_cpp, cm_b / "u.o", f"-I{cm_b}", f"-I{cm_r / 'cpp'}", opt="-O1")
    _write_text(cm_b / "build.ninja", f"build u.o: CXX_COMPILER {cm_u_cpp}\n")
    g_cm = build_native_graph(
        cm_b,
        cm_r,
        ninja_deps_text=_ninja_deps([(cm_u_o, [cm_u_cpp, gen_sub_h, live_hdr, nb_static_h])], cm_b),
    )
    assert "unverified_generated_input:sub/gen.h" in g_cm.incomplete_host_reason
    _write_text(cm_b / "sub/gen.h.d", f"{gen_sub_h}: {real_in}\n")
    g_cm_ok = build_native_graph(
        cm_b,
        cm_r,
        ninja_deps_text=_ninja_deps([(cm_u_o, [cm_u_cpp, gen_sub_h, live_hdr, nb_static_h])], cm_b),
    )
    assert g_cm_ok.incomplete_host_reason == ""
    assert g_cm_ok.files_for_portal("sym:u") == {"cpp/u.cpp", "cpp/real_in.h", "cpp/include/live.h"}
    assert "cpp/later_decoy.h" not in g_cm_ok.known_files

    ph_r, ph_b = tmp_path / "ph_r", tmp_path / "ph_b"
    ph_in = _write_text(ph_r / "cpp/input.h", "constexpr int kP = 9;\n")
    ph_py = _write_text(ph_r / "scripts/gen.py", "import sys\n")
    ph_st = _write_text(ph_b / "stage.h", "constexpr int kP = 9;\n")
    ph_gn = _write_text(ph_b / "gen.cpp", 'extern "C" int gfn() { return 9; }\n')
    _write_text(ph_b / "gen.cpp.d", f"{ph_gn}: {ph_py}\n")
    _write_text(
        ph_b / "build.ninja",
        (
            f"build stage.h: CUSTOM_COMMAND | {ph_py}\nbuild CMakeFiles/gen_stage: "
            f"phony || stage.h\nbuild gen.cpp: CUSTOM_COMMAND | {ph_py} || "
            f"CMakeFiles/gen_stage\nbuild gen.o: CXX_COMPILER gen.cpp\n"
        ),
    )
    ph_o = _compile_obj(cxx, ph_gn, ph_b / "gen.o", opt="-O1")
    assert (
        "unverified_generated_input"
        in build_native_graph(
            ph_b, ph_r, ninja_deps_text=_ninja_deps([(ph_o, [ph_gn])], ph_b)
        ).incomplete_host_reason
    )
    _write_text(ph_b / "stage.h.d", f"{ph_st}: {ph_in}\n")
    g_ph_ok = build_native_graph(ph_b, ph_r, ninja_deps_text=_ninja_deps([(ph_o, [ph_gn])], ph_b))
    assert g_ph_ok.incomplete_host_reason == "" and "cpp/input.h" in g_ph_ok.files_for_portal(
        "sym:gfn"
    )

    # 5. `OBJECT_LIBRARY -> OBJECT_LIBRARY` order-only filtering and unloaded `SHARED_LIBRARY` COMDAT hub isolation
    oo_r, oo_b = tmp_path / "oo_r", tmp_path / "oo_b"
    s_ob = _write_text(
        oo_r / "cpp/bindings.cpp", 'int lnk(); extern "C" int b_ent() { return lnk(); }\n'
    )
    s_ol = _write_text(oo_r / "cpp/linked.cpp", "int lnk() { return 1; }\n")
    s_oo = _write_text(oo_r / "cpp/other.cpp", "int oth() { return 2; }\n")
    oo_os = [
        (_compile_obj(cxx, sp, oo_b / f"{sp.name}.o", opt="-O1"), [sp]) for sp in (s_ob, s_ol, s_oo)
    ]
    _write_text(
        oo_b / "build.ninja",
        (
            f"build bindings.cpp.o: CXX_COMPILER {s_ob}\nbuild linked.cpp.o: "
            f"CXX_COMPILER {s_ol}\nbuild other.cpp.o: CXX_COMPILER {s_oo}\nbuild "
            f"libbindings.so: CXX_MODULE_LIBRARY_LINKER bindings.cpp.o linked.cpp.o\n"
        ),
    )
    oo_rep = oo_b / ".cmake/api/v1/reply"
    _write_codemodel_reply(
        oo_b,
        [
            _write_target_json(
                oo_rep, "obj_other::@1", "OBJECT_LIBRARY", ["cpp/other.cpp"], ["other.cpp.o"]
            ),
            _write_target_json(
                oo_rep,
                "obj_linked::@2",
                "OBJECT_LIBRARY",
                ["cpp/linked.cpp"],
                ["linked.cpp.o"],
                ["obj_other::@1"],
            ),
            _write_target_json(
                oo_rep,
                "bindings::@3",
                "MODULE_LIBRARY",
                ["cpp/bindings.cpp"],
                ["bindings.cpp.o", "libbindings.so"],
                ["obj_linked::@2"],
            ),
        ],
        source_dir=oo_r,
        build_dir=oo_b,
    )
    g_oo = build_native_graph(oo_b, oo_r, ninja_deps_text=_ninja_deps(oo_os, oo_b))
    assert "cpp/other.cpp" not in g_oo.known_files

    cd_r, cd_b = tmp_path / "cd_iso_r", tmp_path / "cd_iso_b"
    cd_h = _write_text(
        cd_r / "cpp/cd.h",
        (
            "template<class T> __attribute__((noinline)) inline int vcd(T x) {\n"
            "#ifdef VAR_B\nreturn x + 99;\n#else\nreturn x + 1;\n#endif\n}\n"
        ),
    )
    s_sha = _write_text(
        cd_r / "cpp/sh_a.cpp",
        '#include "cd.h"\ntemplate int vcd<int>(int);\nint fa(int x) { return vcd(x); }\n',
    )
    s_shb = _write_text(
        cd_r / "cpp/sh_b.cpp",
        '#define VAR_B 1\n#include "cd.h"\ntemplate int vcd<int>(int);\nint fb(int x) { return vcd(x); }\n',
    )
    s_ma = _write_text(
        cd_r / "cpp/mod_a.cpp",
        '#include "cd.h"\nint fa(int);\nextern "C" int run_a(int x) { return fa(x) + vcd(x); }\n',
    )
    s_mb = _write_text(
        cd_r / "cpp/mod_b.cpp",
        '#define VAR_B 1\n#include "cd.h"\nint fb(int);\nextern "C" int run_b(int x) { return fb(x) + vcd(x); }\n',
    )
    cd_os = [
        (_compile_obj(cxx, sp, cd_b / f"{sp.stem}.o", f"-I{cd_r / 'cpp'}", opt="-O1"), [sp, cd_h])
        for sp in (s_sha, s_shb, s_ma, s_mb)
    ]
    cd_rep = cd_b / ".cmake/api/v1/reply"
    _write_codemodel_reply(
        cd_b,
        [
            _write_target_json(
                cd_rep, "sh_a::@1", "SHARED_LIBRARY", ["cpp/sh_a.cpp"], ["sh_a.o", "libsh_a.so"]
            ),
            _write_target_json(
                cd_rep, "sh_b::@2", "SHARED_LIBRARY", ["cpp/sh_b.cpp"], ["sh_b.o", "libsh_b.so"]
            ),
            _write_target_json(
                cd_rep,
                "mod_a::@3",
                "MODULE_LIBRARY",
                ["cpp/mod_a.cpp"],
                ["mod_a.o", "mod_a.so"],
                ["sh_a::@1"],
                link_libs=["libsh_a.so"],
            ),
            _write_target_json(
                cd_rep,
                "mod_b::@4",
                "MODULE_LIBRARY",
                ["cpp/mod_b.cpp"],
                ["mod_b.o", "mod_b.so"],
                ["sh_b::@2"],
                link_libs=["libsh_b.so"],
            ),
        ],
        source_dir=cd_r,
        build_dir=cd_b,
    )
    g_cd = build_native_graph(cd_b, cd_r, ninja_deps_text=_ninja_deps(cd_os, cd_b))
    assert "cpp/sh_a.cpp" in g_cd.files_for_portal("portal:mod_a.so:run_a")
    assert "cpp/sh_b.cpp" not in g_cd.files_for_portal("portal:mod_a.so:run_a")

    # 6. `STT_NOTYPE` descriptors, `get_def()` static table, writable reserved slots, cross-TU
    # `PyType_Slot[]`, whole-string NULs, `cubin:` launcher, and `.init_array` helper providers
    py_hdr = (
        "#include <cstdint>\nstruct FakeMeth { const char* n; void* (*fn)(void*, void*); int f; const char* d; };\n"
        "struct FakeSlot { int s; void* v; };\n"
        "struct FakeMod { std::uintptr_t h[5]; const char* n; const char* "
        "d; std::intptr_t sz; FakeMeth* m; FakeSlot* sl; };\n"
        "struct FakeSpec { const char* n; int b; int i; unsigned f; FakeSlot* sl; };\n"
        'extern "C" void* PyModuleDef_Init(void*);\nextern "C" void* PyType_FromSpec(void*);\n'
    )
    st_r, st_b = tmp_path / "slot_r", tmp_path / "slot_b"
    st_lf = _write_text(st_r / "cpp/asm_leaf.cpp", 'extern "C" int asm_leaf() { return 1; }\n')
    st_gd_lf = _write_text(st_r / "cpp/gd_leaf.cpp", "int gd_leaf() { return 2; }\n")
    st_h_lf = _write_text(st_r / "cpp/h_leaf.cpp", "long h_leaf() { return 3; }\n")
    st_n_lf = _write_text(st_r / "cpp/n_leaf.cpp", "void* n_leaf() { return nullptr; }\n")
    st_asm_s = _write_text(
        st_r / "cpp/asm_slots.cpp",
        (
            'extern "C" int asm_leaf();\nextern "C" int asm_ex(void*) { return '
            'asm_leaf(); }\n__asm__(".pushsection .data\\n.globl '
            "ext_slots\\next_slots:\\n.long 2, 0\\n.quad asm_ex\\n.long 0, "
            '0\\n.quad 0\\n.popsection\\n");\n'
        ),
    )
    st_asm_d = _write_text(
        st_r / "cpp/asm_desc.cpp",
        (
            '__asm__(".pushsection .data\\n.globl ext_def\\next_def:\\n.quad 1,'
            '0,0,0,0,0,0,0,0\\n.quad ext_slots\\n.popsection\\n");\n'
        ),
    )
    st_gd = _write_text(
        st_r / "cpp/get_def.cpp",
        py_hdr
        + (
            "int gd_leaf();\nstatic int gd_ex(void*) { return gd_leaf(); }\n"
            "static FakeSlot s_sl[] = {{2, reinterpret_cast<void*>(&gd_ex)}, {0,"
            ' nullptr}};\nstatic FakeMod static_df = {{1,0,0,0,0}, "m", nullptr,'
            " 0, nullptr, s_sl};\nFakeMod* get_def() { return &static_df; }\n"
        ),
    )
    st_tp = _write_text(
        st_r / "cpp/tp_slots.cpp",
        py_hdr
        + (
            "long h_leaf(); void* n_leaf();\nstatic long my_h(void*) { return "
            "h_leaf(); }\nstatic void* nm(void*, void*) { return n_leaf(); }\n"
            'FakeMeth tp_m[] = {{"norm", &nm, 4, nullptr}, {nullptr, nullptr, 0,'
            " nullptr}};\nFakeSlot ext_tp[] = {{59, "
            "reinterpret_cast<void*>(&my_h)}, {64, tp_m}, {0, nullptr}};\n"
        ),
    )
    st_in = _write_text(
        st_r / "cpp/init.cpp",
        py_hdr
        + (
            'extern "C" FakeMod ext_def;\nFakeMod* get_def();\nextern FakeSlot '
            'ext_tp[];\nstatic FakeSpec sp = {"m.T", 16, 0, 0, ext_tp};\nextern '
            '"C" void* PyInit__m() { (void)PyType_FromSpec(&sp); '
            "(void)PyModuleDef_Init(get_def()); return "
            "PyModuleDef_Init(&ext_def); }\n"
        ),
    )
    st_tus = [st_lf, st_gd_lf, st_h_lf, st_n_lf, st_asm_s, st_asm_d, st_gd, st_tp, st_in]
    st_os = [(_compile_obj(cxx, sp, st_b / f"{sp.stem}.o", opt="-O1"), [sp]) for sp in st_tus]
    st_rep = st_b / ".cmake/api/v1/reply"
    _write_codemodel_reply(
        st_b,
        [
            _write_target_json(
                st_rep,
                "obj_leaf::@1",
                "OBJECT_LIBRARY",
                ["cpp/asm_leaf.cpp", "cpp/gd_leaf.cpp", "cpp/h_leaf.cpp", "cpp/n_leaf.cpp"],
                ["asm_leaf.o", "gd_leaf.o", "h_leaf.o", "n_leaf.o"],
            ),
            _write_target_json(
                st_rep,
                "obj_mid::@2",
                "OBJECT_LIBRARY",
                ["cpp/asm_slots.cpp", "cpp/asm_desc.cpp", "cpp/get_def.cpp", "cpp/tp_slots.cpp"],
                ["asm_slots.o", "asm_desc.o", "get_def.o", "tp_slots.o"],
                ["obj_leaf::@1"],
            ),
            _write_target_json(
                st_rep,
                "ext_so::@3",
                "MODULE_LIBRARY",
                ["cpp/init.cpp"],
                ["init.o", "_m.so"],
                ["obj_mid::@2"],
                link_libs=["-ldl"],
            ),
        ],
        source_dir=st_r,
        build_dir=st_b,
    )
    g_st = build_native_graph(st_b, st_r, ninja_deps_text=_ninja_deps(st_os, st_b))
    assert g_st.incomplete_host_reason == ""
    assert {
        "cpp/asm_leaf.cpp",
        "cpp/gd_leaf.cpp",
        "cpp/h_leaf.cpp",
        "cpp/n_leaf.cpp",
    } <= g_st.dlopen_initializer_files

    lg_r, lg_b = tmp_path / "lg_r", tmp_path / "lg_b"
    (lg_r / "cpp/tensorrt_llm/kernels").mkdir(parents=True, exist_ok=True)
    (lg_r / "cpp/tensorrt_llm/kernels/k.cubin").write_bytes(_mk_cubin_bytes("launch"))
    s_lg = _write_text(
        lg_r / "cpp/log.cpp", 'extern "C" const char* lg() { return "launch(failed)"; }\n'
    )
    s_ph = _write_text(lg_r / "cpp/plain_host.cpp", 'extern "C" void launch() {}\n')
    s_pr_h = _write_text(lg_r / "cpp/helper.cpp", "int hlp() { return 3; }\n")
    s_pr = _write_text(lg_r / "cpp/provider.cpp", "int hlp(); int provider() { return hlp(); }\n")
    s_ins = _write_text(
        lg_r / "cpp/installer.cpp",
        "int provider(); int (*g_p)() = nullptr; void install_provider() { g_p = &provider; }\n",
    )
    s_bt = _write_text(
        lg_r / "cpp/boot.cpp", "void install_provider(); static int g = (install_provider(), 0);\n"
    )
    lg_os = [
        (_compile_obj(cxx, sp, lg_b / f"{sp.stem}.o", "-fno-plt", opt="-O2"), [sp])
        for sp in (s_lg, s_ph, s_pr_h, s_pr, s_ins, s_bt)
    ]
    g_lg = build_native_graph(lg_b, lg_r, ninja_deps_text=_ninja_deps(lg_os, lg_b))
    assert "op_name:launch" not in g_lg.portal_to_objects
    assert g_lg.files_for_portal("cubin:launch") == {
        "cpp/tensorrt_llm/kernels/k.cubin",
        "cpp/plain_host.cpp",
    }
    assert {
        "cpp/boot.cpp",
        "cpp/installer.cpp",
        "cpp/provider.cpp",
        "cpp/helper.cpp",
    } <= g_lg.dlopen_initializer_files


def test_meyers_hooks_got_providers_cubin_shnum_nested_archives_writable_slots_and_ninja_vars(
    tmp_path: Path,
) -> None:
    """Verify Meyers static hooks, GOT providers, cubin provenance, archives, and writable slots."""
    import io
    import tarfile

    from cbts.coverage.collection.native_build_graph import _iter_fatbin_elf_payloads
    from cbts.coverage.collection.toolchain_probe import probe_toolchain_facts

    cxx, ar = _require_cxx()

    # 1. Meyers singleton local static hook (`_ZZ...`) inside `TORCH_LIBRARY_init` vs pure `torch::class_`
    mz_r, mz_b = tmp_path / "mz_r", tmp_path / "mz_b"
    s_mz = _write_text(
        mz_r / "cpp/meyers.cpp",
        "namespace torch { struct Library {}; namespace detail { struct "
        "TorchLibraryInit { TorchLibraryInit(const char*, "
        "void(*)(Library&)); };"
        " class class_base { public: virtual ~class_base() = default; }; } "
        "template<class T> struct class_ : detail::class_base {}; }\n"
        "struct Holder { virtual ~Holder() = default; };\nint ext_sink(int);\n"
        "static int hidden_target(int x) { return ext_sink(x); }\nusing HookFn = int(*)(int);\n"
        "__attribute__((noinline)) static HookFn& get_hook() { static HookFn s_hook = nullptr; return s_hook; }\n"
        "static void TORCH_LIBRARY_init_a(torch::Library&) { get_hook() = &hidden_target; }\n"
        "static void TORCH_LIBRARY_init_b(torch::Library&) { "
        "torch::class_<Holder> c; if (get_hook()) get_hook()(3); }\n"
        'static torch::detail::TorchLibraryInit g_a("a", &TORCH_LIBRARY_init_a);\n'
        'static torch::detail::TorchLibraryInit g_b("b", &TORCH_LIBRARY_init_b);\n',
    )
    o_mz = _compile_obj(cxx, s_mz, mz_b / "meyers.o", "-fno-plt", opt="-O2")
    assert parse_elf_bytes(o_mz.read_bytes(), "meyers.o").has_unresolved_init_indirect
    g_mz = build_native_graph(mz_b, mz_r, ninja_deps_text=_ninja_deps([(o_mz, [s_mz])], mz_b))
    assert g_mz.incomplete_host_reason.startswith("unresolved_init_indirect:")

    # 2. Same-TU external and multi-TU inline COMDAT `.init_array` GOT providers (without tainting pure `TORCH_LIBRARY`)
    gp_a_r, gp_a_b = tmp_path / "gp_a_r", tmp_path / "gp_a_b"
    s_hlp_a = _write_text(
        gp_a_r / "cpp/helper.cpp",
        "int (*volatile g_fp)() = nullptr; int hlp() { return g_fp(); }\n",
    )
    s_bt_a = _write_text(
        gp_a_r / "cpp/boot.cpp",
        (
            "int hlp(); int provider_fn() { return hlp(); } extern int "
            "(*g_p)(); struct R { R() { g_p = &provider_fn; } }; static R g_r;\n"
        ),
    )
    oa_h = _compile_obj(cxx, s_hlp_a, gp_a_b / "helper.o", "-fno-plt", opt="-O2")
    oa_b = _compile_obj(cxx, s_bt_a, gp_a_b / "boot.o", "-fno-plt", opt="-O2")
    g_gpa = build_native_graph(
        gp_a_b, gp_a_r, ninja_deps_text=_ninja_deps([(oa_h, [s_hlp_a]), (oa_b, [s_bt_a])], gp_a_b)
    )
    assert "cpp/helper.cpp" in g_gpa.dlopen_initializer_files
    assert "unresolved_init_helper_indirect" in g_gpa.incomplete_host_reason

    gp_b_r, gp_b_b = tmp_path / "gp_b_r", tmp_path / "gp_b_b"
    h_pr_b = _write_text(
        gp_b_r / "cpp/prov.h", "int hlp(); inline int provider_fn() { return hlp(); }\n"
    )
    s_hlp_b = _write_text(
        gp_b_r / "cpp/helper.cpp",
        "int (*volatile g_fp)() = nullptr; int hlp() { return g_fp(); }\n",
    )
    s_oth_b = _write_text(
        gp_b_r / "cpp/other.cpp", '#include "prov.h"\nint use_p() { return provider_fn(); }\n'
    )
    s_bt_b = _write_text(
        gp_b_r / "cpp/boot.cpp",
        '#include "prov.h"\nextern int (*g_p)(); struct R { R() { g_p = &provider_fn; } }; static R g_r;\n',
    )
    ob_specs = [
        (
            _compile_obj(
                cxx, s, gp_b_b / f"{s.stem}.o", f"-I{gp_b_r / 'cpp'}", "-fno-plt", opt="-O2"
            ),
            [s, *([h_pr_b] if s != s_hlp_b else [])],
        )
        for s in (s_hlp_b, s_oth_b, s_bt_b)
    ]
    g_gpb = build_native_graph(gp_b_b, gp_b_r, ninja_deps_text=_ninja_deps(ob_specs, gp_b_b))
    assert "cpp/helper.cpp" in g_gpb.dlopen_initializer_files
    assert "unresolved_init_helper_indirect" in g_gpb.incomplete_host_reason

    tl_c_r, tl_c_b = tmp_path / "tl_c_r", tmp_path / "tl_c_b"
    s_tl_c = _write_text(
        tl_c_r / "cpp/op.cpp",
        "namespace torch { struct Library { void _def(const char*, "
        "int(*)(int)); }; namespace detail { struct TorchLibraryInit { "
        "TorchLibraryInit(const char*, void(*)(Library&)); }; } }\n"
        "int fn(int x) { return x + 1; }\nstatic void "
        'TORCH_LIBRARY_init_t(torch::Library& m) { m._def("op(Tensor x) -> '
        'Tensor", &fn); }\n'
        'static torch::detail::TorchLibraryInit g_t("t", &TORCH_LIBRARY_init_t);\n',
    )
    o_tl_c = _compile_obj(cxx, s_tl_c, tl_c_b / "op.o", "-fno-plt", opt="-O2")
    g_tl_c = build_native_graph(
        tl_c_b, tl_c_r, ninja_deps_text=_ninja_deps([(o_tl_c, [s_tl_c])], tl_c_b)
    )
    assert (
        "cpp/op.cpp" not in g_tl_c.dlopen_initializer_files and g_tl_c.incomplete_host_reason == ""
    )

    # 3. Extended ELF section numbering (`e_shnum == 0`) & shared stamp cubin SHA-256 verification
    def _mk_cb(nm: str) -> bytes:
        o = _compile_obj(
            cxx,
            _write_text(tmp_path / f"_c_{nm}.cpp", f'extern "C" void {nm}() {{}}\n'),
            tmp_path / f"_c_{nm}.o",
            std=None,
            pic=False,
        )
        return _patch_elf_as_cuda_cubin(o.read_bytes(), {nm})

    def _mk_zst(dst: Path, mems: list[tuple[str, bytes]]) -> Path:
        tb = io.BytesIO()
        with tarfile.open(fileobj=tb, mode="w:") as tf:
            for mn, mb in mems:
                ti = tarfile.TarInfo(mn)
                ti.size = len(mb)
                tf.addfile(ti, io.BytesIO(mb))
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(_compress_zstd_via_libzstd(tb.getvalue()))
        return dst

    raw_ext = bytearray(_mk_cb("ext_shnum_kern"))
    (shoff,) = struct.unpack_from("<Q", raw_ext, 40)
    shentsz, shnum = struct.unpack_from("<HH", raw_ext, 58)
    sh_tbl = bytearray(raw_ext[shoff : shoff + shnum * shentsz]) + b"\x00" * (
        (65281 - shnum) * shentsz
    )
    struct.pack_into("<Q", sh_tbl, 32, 65281)
    new_shoff = len(raw_ext)
    raw_ext.extend(sh_tbl)
    struct.pack_into("<Q", raw_ext, 40, new_shoff)
    struct.pack_into("<H", raw_ext, 60, 0)
    ext_payloads = list(_iter_fatbin_elf_payloads(bytes(raw_ext) + b"\x00\x00\x00\x00"))
    assert len(ext_payloads) == 1 and bytes(ext_payloads[0]) == bytes(raw_ext)

    cs_r, cs_b = tmp_path / "cs_r", tmp_path / "cs_b"
    cb90, cb80, cb_loose, cb_rog = (
        _mk_cb("sm90_live_kern"),
        _mk_cb("sm80_excl_kern"),
        _mk_cb("loose_kern"),
        _mk_cb("rogue_extra_kern"),
    )
    z90 = _mk_zst(
        cs_r / "cpp/tensorrt_llm/kernels/fmha/sm90_live.cubin.tar.zst",
        [("sm90_live.cubin", cb90), ("rogue_extra.cubin", cb_rog)],
    )
    z80 = _mk_zst(
        cs_r / "cpp/tensorrt_llm/kernels/fmha/sm80_only.cubin.tar.zst", [("sm80_only.cubin", cb80)]
    )
    loose_cb = cs_r / "cpp/tensorrt_llm/kernels/fmha/loose_unembedded.cubin"
    loose_cb.write_bytes(cb_loose)
    s_cs_h = _write_text(
        cs_r / "cpp/tensorrt_llm/kernels/fmha/host.cpp",
        'extern "C" const unsigned char kI[] = {'
        + ",".join(map(str, cb90))
        + "};\nint u() { return kI[0]; }\n",
    )
    o_cs_h = _compile_obj(cxx, s_cs_h, cs_b / "host.o", opt="-O2")
    _write_text(
        cs_b / "build.ninja",
        (
            f"build fmha.stamp cubins/sm90_live.cubin cubins/sm80_only.cubin: "
            f"CUSTOM_COMMAND {z90} {z80} {loose_cb}\nbuild host.o: CXX_COMPILER "
            f"{s_cs_h} | fmha.stamp\nbuild libm.so: CXX_SHARED_LIBRARY_LINKER "
            f"host.o\n"
        ),
    )
    g_cs = build_native_graph(cs_b, cs_r, ninja_deps_text=_ninja_deps([(o_cs_h, [s_cs_h])], cs_b))
    assert g_cs.incomplete_host_reason == ""
    assert g_cs.files_for_portal("cuda_kernel:sm90_live_kern") == {
        "cpp/tensorrt_llm/kernels/fmha/sm90_live.cubin.tar.zst",
        "cpp/tensorrt_llm/kernels/fmha/host.cpp",
    }
    assert g_cs.files_for_portal("cuda_kernel:rogue_extra_kern") == set()
    assert g_cs.files_for_portal("cuda_kernel:sm80_excl_kern") == set()
    assert g_cs.files_for_portal("cuda_kernel:loose_kern") == set()
    assert "cpp/tensorrt_llm/kernels/fmha/loose_unembedded.cubin" not in g_cs.known_files
    cs_b0 = tmp_path / "cs_b0"
    s_cs_p = _write_text(
        cs_r / "cpp/tensorrt_llm/kernels/fmha/plain.cpp", "int p() { return 1; }\n"
    )
    o_cs_p = _compile_obj(cxx, s_cs_p, cs_b0 / "plain.o", opt="-O2")
    _write_text(
        cs_b0 / "build.ninja",
        (
            f"build fmha.stamp cubins/sm90_live.cubin cubins/sm80_only.cubin: "
            f"CUSTOM_COMMAND {z90} {z80} {loose_cb}\nbuild plain.o: CXX_COMPILER "
            f"{s_cs_p} | fmha.stamp\nbuild libm.so: CXX_SHARED_LIBRARY_LINKER "
            f"plain.o\n"
        ),
    )
    g_cs0 = build_native_graph(
        cs_b0, cs_r, ninja_deps_text=_ninja_deps([(o_cs_p, [s_cs_p])], cs_b0)
    )
    assert (
        g_cs0.incomplete_host_reason.startswith("unproven_cubin_ownership:")
        and "cpp/tensorrt_llm/kernels/fmha/sm80_only.cubin.tar.zst" not in g_cs0.known_files
    )

    # 4. `STATIC_LIBRARY -> OBJECT_LIBRARY` (demand-extracted vs whole-archive) & `<dlsym>` hub revisit
    for wa in (False, True):
        r50, b50 = tmp_path / f"st_obj_{wa}_r", tmp_path / f"st_obj_{wa}_b"
        sc = _write_text(r50 / "cpp/core.cpp", 'extern "C" int core_fn() { return 1; }\n')
        sd = _write_text(r50 / "cpp/dead.cpp", 'extern "C" int dead_fn() { return 2; }\n')
        sm = _write_text(
            r50 / "cpp/main.cpp",
            'extern "C" int core_fn(); extern "C" int entry() { return core_fn(); }\n',
        )
        oc, od, om = (
            _compile_obj(cxx, sc, b50 / "core.o"),
            _compile_obj(cxx, sd, b50 / "dead.o"),
            _compile_obj(cxx, sm, b50 / "main.o"),
        )
        _make_ar(ar, b50 / "libmid.a", oc, od)
        wa_fl = (
            ["-Wl,--whole-archive", str(b50 / "libmid.a"), "-Wl,--no-whole-archive"]
            if wa
            else [str(b50 / "libmid.a")]
        )
        subprocess.run([cxx, "-shared", "-o", str(b50 / "libmain.so"), str(om), *wa_fl], check=True)
        wa_n = "-Wl,--whole-archive libmid.a -Wl,--no-whole-archive" if wa else "libmid.a"
        _write_text(
            b50 / "build.ninja",
            (
                f"build core.o: CXX_COMPILER {sc}\nbuild dead.o: CXX_COMPILER {sd}\nbuild "
                f"main.o: CXX_COMPILER {sm}\nbuild libmid.a: CXX_STATIC_LIBRARY_LINKER "
                f"core.o dead.o\nbuild libmain.so: CXX_SHARED_LIBRARY_LINKER main.o "
                f"{wa_n}\n  LINK_LIBRARIES = {wa_n}\n"
            ),
        )
        rep50 = b50 / ".cmake/api/v1/reply"
        _write_codemodel_reply(
            b50,
            [
                _write_target_json(
                    rep50,
                    "obj_core::@1",
                    "OBJECT_LIBRARY",
                    ["cpp/core.cpp", "cpp/dead.cpp"],
                    ["core.o", "dead.o"],
                ),
                _write_target_json(
                    rep50, "mid::@2", "STATIC_LIBRARY", [], ["libmid.a"], ["obj_core::@1"]
                ),
                _write_target_json(
                    rep50,
                    "main::@3",
                    "SHARED_LIBRARY",
                    ["cpp/main.cpp"],
                    ["main.o", "libmain.so"],
                    ["mid::@2"],
                    link_libs=(
                        ["-Wl,--whole-archive", "libmid.a", "-Wl,--no-whole-archive"]
                        if wa
                        else ["libmid.a"]
                    ),
                ),
            ],
            source_dir=r50,
            build_dir=b50,
        )
        g50 = build_native_graph(
            b50, r50, ninja_deps_text=_ninja_deps([(oc, [sc]), (od, [sd]), (om, [sm])], b50)
        )
        assert g50.files_for_portal("portal:libmain.so:entry") == {"cpp/main.cpp", "cpp/core.cpp"}
        assert ("cpp/dead.cpp" in g50.files_for_portal("portal:libmain.so:<dlopen>")) is wa

    g_revis = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={
            "cpp/main.cpp",
            "cpp/mid.cpp",
            "cpp/main_h.cpp",
            "cpp/ext_entry.cpp",
            "cpp/ext_helper.cpp",
        },
        object_files={
            "main.o": {"cpp/main.cpp"},
            "mid.o": {"cpp/mid.cpp"},
            "main_h.o": {"cpp/main_h.cpp"},
            "ext_entry.o": {"cpp/ext_entry.cpp"},
            "ext_helper.o": {"cpp/ext_helper.cpp"},
        },
        portal_to_objects={
            "so:libmain.so": {"main.o", "mid.o", "main_h.o"},
            "so:libext.so": {"ext_entry.o", "ext_helper.o"},
            "sym:entry": {"main.o#entry"},
        },
        object_forward_deps={
            "main.o#entry": {"<sym>#0", "mid.o#go"},
            "mid.o#go": {"<dlsym>#0"},
            "<sym>#0": {"main_h.o#sh", "ext_helper.o#sh"},
            "<dlsym>#0": {"ext_entry.o#plug"},
            "ext_entry.o#plug": {"<sym>#0"},
        },
    )
    assert "cpp/ext_helper.cpp" in g_revis.files_for_portal(
        "portal:libmain.so:entry", host_arch="x86_64"
    )

    # 5. Multi-hop `get_def() -> get_impl()`, runtime-mutated & leading-zero writable tables,
    # nested generated-`.o` `OBJECT_LIBRARY`, and `PyType_Ready` sub-structs
    py_h = (
        "#include <cstdint>\nstruct FakeMeth { const char* n; void* (*fn)(void*, void*); int f; const char* d; };\n"
        "struct FakeSlot { int s; void* v; };\nstruct FakeMod { "
        "std::uintptr_t h[5]; const char* n; const char* d; std::intptr_t "
        "sz; FakeMeth* m; FakeSlot* sl; };\n"
        "struct FakeSpec { const char* n; int b; int i; unsigned f; FakeSlot* sl; };\n"
        'extern "C" void* PyModuleDef_Init(void*); extern "C" void* '
        'PyType_FromSpec(void*); extern "C" int PyType_Ready(void*);\n'
    )
    mh_r, mh_b = tmp_path / "mh_r", tmp_path / "mh_b"
    s_mh_l = _write_text(mh_r / "cpp/exec_leaf.cpp", "int exec_leaf() { return 1; }\n")
    s_mh_d = _write_text(
        mh_r / "cpp/get_def.cpp",
        py_h
        + (
            "int exec_leaf(); static int ex(void*) { return exec_leaf(); }\n"
            "static FakeSlot sl[] = {{2, reinterpret_cast<void*>(&ex)}, {0, "
            'nullptr}};\nstatic FakeMod df = {{1,0,0,0,0}, "m", nullptr, 0, '
            "nullptr, sl};\n__attribute__((noinline)) static FakeMod* "
            "get_impl() { return &df; }\nFakeMod* get_def() { return "
            "get_impl(); }\n"
        ),
    )
    s_mh_i = _write_text(
        mh_r / "cpp/init.cpp",
        py_h
        + 'FakeMod* get_def(); extern "C" void* PyInit__m() { return PyModuleDef_Init(get_def()); }\n',
    )
    mh_os = [
        (_compile_obj(cxx, s, mh_b / f"{s.stem}.o", opt="-O1"), [s])
        for s in (s_mh_l, s_mh_d, s_mh_i)
    ]
    assert (
        "cpp/exec_leaf.cpp"
        in build_native_graph(
            mh_b, mh_r, ninja_deps_text=_ninja_deps(mh_os, mh_b)
        ).dlopen_initializer_files
    )

    ov_r, ov_b = tmp_path / "ov_r", tmp_path / "ov_b"
    s_ov_l = _write_text(ov_r / "cpp/exec_leaf.cpp", "int exec_leaf() { return 9; }\n")
    s_ov_c = _write_text(
        ov_r / "cpp/cb.cpp",
        (
            "int exec_leaf(); static int real_cb(void*) { return exec_leaf(); } "
            "void* get_cb() { return reinterpret_cast<void*>(&real_cb); }\n"
        ),
    )
    s_ov_i = _write_text(
        ov_r / "cpp/init.cpp",
        py_h
        + (
            "void* get_cb(); static int dummy(void*) { return 0; }\nstatic "
            "FakeSlot sl[] = {{2, reinterpret_cast<void*>(&dummy)}, {0, "
            'nullptr}};\nstatic FakeMod df = {{1,0,0,0,0}, "m", nullptr, 0, '
            'nullptr, sl};\nextern "C" void* PyInit__m() { sl[0].v = get_cb(); '
            "return PyModuleDef_Init(&df); }\n"
        ),
    )
    ov_os = [
        (_compile_obj(cxx, s, ov_b / f"{s.stem}.o", opt="-O1"), [s])
        for s in (s_ov_l, s_ov_c, s_ov_i)
    ]
    assert (
        "cpp/exec_leaf.cpp"
        in build_native_graph(
            ov_b, ov_r, ninja_deps_text=_ninja_deps(ov_os, ov_b)
        ).dlopen_initializer_files
    )

    no_r, no_b = tmp_path / "no_r", tmp_path / "no_b"
    s_no_l = _write_text(no_r / "cpp/exec_leaf.cpp", "int exec_leaf() { return 5; }\n")
    s_no_d = _write_text(
        no_r / "cpp/desc.cpp",
        py_h
        + (
            "int exec_leaf(); static int ex(void*) { return exec_leaf(); }\n"
            "static FakeSlot sl[] = {{2, reinterpret_cast<void*>(&ex)}, {0, "
            'nullptr}};\nFakeMod ext_df = {{1,0,0,0,0}, "m", nullptr, 0, '
            "nullptr, sl};\n"
        ),
    )
    s_no_i = _write_text(
        no_r / "cpp/init.cpp",
        py_h
        + 'extern FakeMod ext_df; extern "C" void* PyInit__m() { return PyModuleDef_Init(&ext_df); }\n',
    )
    no_objs = {
        s.stem: _compile_obj(cxx, s, no_b / f"{s.stem}.o", opt="-O1")
        for s in (s_no_l, s_no_d, s_no_i)
    }
    rep_no = no_b / ".cmake/api/v1/reply"
    _write_codemodel_reply(
        no_b,
        [
            _write_target_json(
                rep_no, "l::@1", "OBJECT_LIBRARY", ["cpp/exec_leaf.cpp"], ["exec_leaf.o"]
            ),
            _write_target_json(
                rep_no, "m::@2", "OBJECT_LIBRARY", ["cpp/desc.cpp"], ["desc.o"], ["l::@1"]
            ),
            _write_target_json(
                rep_no,
                "e::@3",
                "MODULE_LIBRARY",
                ["cpp/init.cpp", {"path": str(no_b / "desc.o"), "isGenerated": True}],
                ["init.o", "_m.so"],
                ["m::@2"],
                link_libs=["-ldl"],
            ),
        ],
        source_dir=no_r,
        build_dir=no_b,
    )
    assert (
        "cpp/exec_leaf.cpp"
        in build_native_graph(
            no_b,
            no_r,
            ninja_deps_text=_ninja_deps(
                [(no_objs[s.stem], [s]) for s in (s_no_l, s_no_d, s_no_i)], no_b
            ),
        ).dlopen_initializer_files
    )

    lz_r, lz_b = tmp_path / "lz_r", tmp_path / "lz_b"
    s_lz_g = _write_text(lz_r / "cpp/gs_leaf.cpp", "int gs_leaf() { return 11; }\n")
    s_lz_p = _write_text(
        lz_r / "cpp/patch.cpp",
        py_h
        + (
            "int gs_leaf(); static void* gs(void*, void*) { return "
            "reinterpret_cast<void*>(gs_leaf()); }\nextern FakeMeth ext_m[]; "
            'void fill_m() { ext_m[0] = {"__getstate__", &gs, 4, nullptr}; }\n'
        ),
    )
    s_lz_m = _write_text(
        lz_r / "cpp/meth.cpp",
        py_h
        + (
            "static void* nm(void*, void*) { return nullptr; }\nFakeMeth "
            'ext_m[] = {{nullptr, nullptr, 0, nullptr}, {"plain", &nm, 4, '
            "nullptr}, {nullptr, nullptr, 0, nullptr}};\n"
        ),
    )
    s_lz_i = _write_text(
        lz_r / "cpp/init.cpp",
        py_h
        + (
            "void fill_m(); extern FakeMeth ext_m[]; static FakeSlot tp_s[] = "
            '{{64, ext_m}, {0, nullptr}}; static FakeSpec sp = {"m.T", 16, 0, 0,'
            ' tp_s};\nextern "C" void* PyInit__m() { fill_m(); return '
            "PyType_FromSpec(&sp); }\n"
        ),
    )
    lz_tus = [s_lz_g, s_lz_p, s_lz_m, s_lz_i]
    lz_objs = {s.stem: _compile_obj(cxx, s, lz_b / f"{s.stem}.o", opt="-O1") for s in lz_tus}
    rep_lz = lz_b / ".cmake/api/v1/reply"
    _write_codemodel_reply(
        lz_b,
        [
            _write_target_json(
                rep_lz,
                "e::@1",
                "MODULE_LIBRARY",
                [f"cpp/{s.name}" for s in lz_tus],
                [*(f"{s.stem}.o" for s in lz_tus), "_m.so"],
            )
        ],
        source_dir=lz_r,
        build_dir=lz_b,
    )
    assert (
        "cpp/gs_leaf.cpp"
        in build_native_graph(
            lz_b, lz_r, ninja_deps_text=_ninja_deps([(lz_objs[s.stem], [s]) for s in lz_tus], lz_b)
        ).dlopen_initializer_files
    )

    sq_r, sq_b = tmp_path / "sq_r", tmp_path / "sq_b"
    s_sq_k = _write_text(sq_r / "cpp/block_key.cpp", "int block_key() { return 1; }\n")
    s_sq_b = _write_text(
        sq_r / "cpp/seq_bind.cpp",
        py_h
        + (
            "namespace nanobind { void init(); }\nint block_key();\nstatic int "
            "my_contains(void*, void*) { return block_key(); }\nstruct FakeSeq "
            "{ void* len; void* cat; void* rep; void* item; void* ass; int "
            "(*contains)(void*, void*); };\nstatic FakeSeq loc_seq = {nullptr, "
            "nullptr, nullptr, nullptr, nullptr, &my_contains};\nstruct "
            "FakeTypeObj { std::uintptr_t hdr[12]; FakeSeq* as_seq; "
            "std::uintptr_t tail[28]; };\nstatic FakeTypeObj MySeq_Type = {{}, "
            '&loc_seq, {}};\nextern "C" void* PyInit__m() { nanobind::init(); '
            "(void)PyType_Ready(&MySeq_Type); return nullptr; }\n"
        ),
    )
    sq_os = [(_compile_obj(cxx, s, sq_b / f"{s.stem}.o", opt="-O1"), [s]) for s in (s_sq_k, s_sq_b)]
    assert (
        "cpp/block_key.cpp"
        in build_native_graph(
            sq_b, sq_r, ninja_deps_text=_ninja_deps(sq_os, sq_b)
        ).dlopen_initializer_files
    )

    # 6. `static __global__` (`_ZL...`) and `B5cxx11` ABI-tagged cubin symbols matching separated host stubs
    g_abi_cb = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={"cpp/k.cubin", "cpp/stub.cpp"},
        object_files={"cubin:cpp/k.cubin": {"cpp/k.cubin"}, "stub.o": {"cpp/stub.cpp"}},
        portal_to_objects={
            "cuda_kernel:_ZL6launchPf": {"cubin:cpp/k.cubin"},
            "cubin:_ZL6launchPf": {"cubin:cpp/k.cubin"},
            "cuda_kernel_alias:_Z6launchPf": {"stub.o"},
            "cuda_kernel:_Z6launchB5cxx11i": {"cubin:cpp/k.cubin"},
            "cubin:_Z6launchB5cxx11i": {"cubin:cpp/k.cubin"},
            "sym_exact:_Z6launchi": {"stub.o"},
        },
    )
    for pk_cb in (
        "cuda_kernel:_ZL6launchPf",
        "cuda_kernel:_Z6launchB5cxx11i",
        "cubin:_Z6launchB5cxx11i",
    ):
        assert g_abi_cb.files_for_portal(pk_cb, host_arch="x86_64") == {
            "cpp/k.cubin",
            "cpp/stub.cpp",
        }
    assert restore_symbol("_ZL26__device_stub__ZL6launchPfPf").repaired_mangled == "_Z6launchPf"

    # 7. CMake `PARENT_SCOPE` & custom macro taint, Ninja `$stage` expansion, `execute_process`
    # side effects, and generator local `import`s
    ps_r, ps_b = tmp_path / "ps_r", tmp_path / "ps_b"
    _write_text(ps_r / "cpp/old.h", "constexpr int kP = 1;\n")
    _write_text(ps_r / "cpp/from_sub.h", "constexpr int kP = 2;\n")
    _write_text(
        ps_r / "cpp/CMakeLists.txt",
        "set(H old.h)\nadd_subdirectory(sub)\nconfigure_file(${H} ${CMAKE_CURRENT_BINARY_DIR}/gen.h COPYONLY)\n",
    )
    _write_text(ps_r / "cpp/sub/CMakeLists.txt", "set(H from_sub.h PARENT_SCOPE)\n")
    gen_ps = _write_text(ps_b / "gen.h", "constexpr int kP = 2;\n")
    s_ps_u = _write_text(
        ps_r / "cpp/u.cpp", '#include "gen.h"\nextern "C" int u() { return kP; }\n'
    )
    o_ps_u = _compile_obj(cxx, s_ps_u, ps_b / "u.o", f"-I{ps_b}")
    g_ps = build_native_graph(
        ps_b, ps_r, ninja_deps_text=_ninja_deps([(o_ps_u, [s_ps_u, gen_ps])], ps_b)
    )
    assert "unverified_generated_input:gen.h" in g_ps.incomplete_host_reason

    mc_r, mc_b = tmp_path / "mc_r", tmp_path / "mc_b"
    _write_text(mc_r / "cpp/stale.h", "constexpr int kM = 1;\n")
    _write_text(
        mc_r / "cpp/CMakeLists.txt",
        (
            "macro(override_h)\n  set(H real.h)\nendmacro()\nset(H stale.h)\n"
            "override_h()\nconfigure_file(${H} ${CMAKE_CURRENT_BINARY_DIR}/"
            "gen.h COPYONLY)\n"
        ),
    )
    gen_mc = _write_text(mc_b / "gen.h", "constexpr int kM = 2;\n")
    s_mc_u = _write_text(mc_r / "cpp/u.cpp", '#include "gen.h"\nint u() { return kM; }\n')
    o_mc_u = _compile_obj(cxx, s_mc_u, mc_b / "u.o", f"-I{mc_b}")
    assert (
        "unverified_generated_input:gen.h"
        in build_native_graph(
            mc_b, mc_r, ninja_deps_text=_ninja_deps([(o_mc_u, [s_mc_u, gen_mc])], mc_b)
        ).incomplete_host_reason
    )

    nv_r, nv_b = tmp_path / "nv_r", tmp_path / "nv_b"
    nv_in = _write_text(nv_r / "cpp/in.h", "constexpr int kS = 1;\n")
    nv_py = _write_text(nv_r / "scripts/gen.py", "import sys\n")
    nv_st = _write_text(nv_b / "stage.h", "constexpr int kS = 1;\n")
    nv_gn = _write_text(nv_b / "gen.cpp", 'extern "C" int g() { return 1; }\n')
    _write_text(nv_b / "gen.cpp.d", f"{nv_gn}: {nv_py}\n")
    _write_text(
        nv_b / "build.ninja",
        (
            f"stage = stage.h\nbuild stage.h: CUSTOM_COMMAND | {nv_py}\nbuild "
            f"gen.cpp: CUSTOM_COMMAND $stage | {nv_py}\nbuild gen.o: CXX_COMPILER "
            f"gen.cpp\n"
        ),
    )
    o_nv = _compile_obj(cxx, nv_gn, nv_b / "gen.o")
    assert (
        "unverified_generated_input"
        in build_native_graph(
            nv_b, nv_r, ninja_deps_text=_ninja_deps([(o_nv, [nv_gn])], nv_b)
        ).incomplete_host_reason
    )
    _write_text(nv_b / "stage.h.d", f"{nv_st}: {nv_in}\n")
    g_nv_ok = build_native_graph(nv_b, nv_r, ninja_deps_text=_ninja_deps([(o_nv, [nv_gn])], nv_b))
    assert g_nv_ok.incomplete_host_reason == "" and "cpp/in.h" in g_nv_ok.files_for_portal("sym:g")

    ep_r, ep_b = tmp_path / "ep_r", tmp_path / "ep_b"
    _write_text(ep_r / "scripts/helper_mod.py", "VAL = 3\n")
    _write_text(ep_r / "tensorrt_llm/rt_mod.py", "import tensorrt_llm.other_rt\n")
    _write_text(ep_r / "tensorrt_llm/other_rt.py", "X = 1\n")
    _write_text(ep_r / "scripts/gen_ep.py", "import helper_mod\nimport tensorrt_llm.rt_mod\n")
    _write_text(
        ep_r / "cpp/CMakeLists.txt",
        'execute_process(COMMAND python3 -c "assert 1" RESULT_VARIABLE _OK)\n',
    )
    ep_h = _write_text(ep_r / "cpp/ep_gen.h", "constexpr int kE = 3;\n")
    s_ep_u = _write_text(ep_r / "cpp/u.cpp", '#include "ep_gen.h"\nint u() { return kE; }\n')
    o_ep_u = _compile_obj(cxx, s_ep_u, ep_b / "u.o", f"-I{ep_r / 'cpp'}")
    assert (
        build_native_graph(
            ep_b, ep_r, ninja_deps_text=_ninja_deps([(o_ep_u, [s_ep_u, ep_h])], ep_b)
        ).incomplete_host_reason
        == ""
    )
    _write_text(
        ep_r / "cpp/CMakeLists.txt",
        (
            "set(S ${TRTLLM_REPO_ROOT_DIR}/tensorrt_llm/rt_mod.py)\n"
            "execute_process(COMMAND python3 ${CMAKE_SOURCE_DIR}/../scripts/"
            "gen_ep.py OUTPUT_FILE ${CMAKE_CURRENT_SOURCE_DIR}/ep_gen.h)\n"
        ),
    )
    tf_ep = probe_toolchain_facts(ep_r, ep_b, run_compiler_canaries=False)
    g_ep = build_native_graph(
        ep_b,
        ep_r,
        ninja_deps_text=_ninja_deps([(o_ep_u, [s_ep_u, ep_h])], ep_b),
        toolchain_facts=tf_ep,
    )
    assert "unverified_generated_input:" in g_ep.incomplete_host_reason
    assert {"scripts/gen_ep.py", "scripts/helper_mod.py"} <= set(tf_ep.generator_script_inputs)
    assert "tensorrt_llm/other_rt.py" not in set(tf_ep.generator_script_inputs)
    assert {"scripts/gen_ep.py", "scripts/helper_mod.py"} <= g_ep.dlopen_initializer_files

    # 8. Cross-TU `get_hook_slot()`, indirect writable slot table, `STATIC -> OBJECT`
    # pass-through, and shared-object `<dlsym>` re-queue
    th31 = (
        "namespace torch { struct Library {}; namespace detail { struct "
        "TorchLibraryInit { TorchLibraryInit(const char*, "
        "void(*)(Library&)); }; class class_base { public: virtual "
        "~class_base() = default; }; } template<class T> struct class_ : "
        "detail::class_base {}; }\n"
    )
    r31, b31 = tmp_path / "r31", tmp_path / "b31"
    s31_s = _write_text(
        r31 / "cpp/slot.cpp",
        "using H = int(*)(int); static H g_h = nullptr; H* get_hook_slot() { return &g_h; }\n",
    )
    s31_i = _write_text(
        r31 / "cpp/init.cpp",
        th31
        + (
            "using H = int(*)(int); H* get_hook_slot();\nstatic void "
            "TORCH_LIBRARY_init_b(torch::Library&) { if (auto f = "
            "*get_hook_slot()) f(3); }\nstatic torch::detail::TorchLibraryInit "
            'g_b("b", &TORCH_LIBRARY_init_b);\n'
        ),
    )
    o31_s, o31_i = (
        _compile_obj(cxx, s31_s, b31 / "slot.o", "-fno-plt", opt="-O2"),
        _compile_obj(cxx, s31_i, b31 / "init.o", "-fno-plt", opt="-O2"),
    )
    assert (
        build_native_graph(
            b31, r31, ninja_deps_text=_ninja_deps([(o31_s, [s31_s]), (o31_i, [s31_i])], b31)
        ).incomplete_host_reason
        == "unresolved_init_indirect:init.o"
    )

    r55a, b55a = tmp_path / "r55a", tmp_path / "b55a"
    s55_l = _write_text(r55a / "cpp/exec_leaf.cpp", "int exec_leaf() { return 9; }\n")
    s55_c = _write_text(
        r55a / "cpp/cb.cpp",
        (
            "int exec_leaf(); static int real_cb(void*) { return exec_leaf(); } "
            "void* get_cb() { return reinterpret_cast<void*>(&real_cb); }\n"
        ),
    )
    s55_d = _write_text(
        r55a / "cpp/desc.cpp",
        py_h
        + (
            "static int dummy(void*) { return 0; }\nstatic FakeSlot sl[2] = {{2,"
            " reinterpret_cast<void*>(&dummy)}, {0, nullptr}};\nFakeMod ext_def "
            '= {{1,0,0,0,0}, "m", nullptr, 0, nullptr, sl};\n'
        ),
    )
    s55_i = _write_text(
        r55a / "cpp/init.cpp",
        py_h
        + (
            'void* get_cb(); extern FakeMod ext_def;\nextern "C" void* '
            "PyInit__m() { ext_def.sl[0].v = get_cb(); return "
            "PyModuleDef_Init(&ext_def); }\n"
        ),
    )
    assert (
        "cpp/exec_leaf.cpp"
        in build_native_graph(
            b55a,
            r55a,
            ninja_deps_text=_ninja_deps(
                [
                    (_compile_obj(cxx, s, b55a / f"{s.stem}.o", opt="-O1"), [s])
                    for s in (s55_l, s55_c, s55_d, s55_i)
                ],
                b55a,
            ),
        ).dlopen_initializer_files
    )

    r55b, b55b = tmp_path / "r55b", tmp_path / "b55b"
    s55b_l = _write_text(
        r55b / "cpp/exec_leaf.cpp",
        "int exec_leaf(); static int g_i = exec_leaf();\nint exec_leaf() { return 5; }\n",
    )
    s55b_m = _write_text(r55b / "cpp/mid.cpp", "int mid_fn() { return 1; }\n")
    s55b_e = _write_text(
        r55b / "cpp/init.cpp",
        py_h
        + 'int mid_fn(); extern "C" void* PyInit__m() { return reinterpret_cast<void*>(mid_fn()); }\n',
    )
    ob55 = {
        s.stem: _compile_obj(cxx, s, b55b / f"{s.stem}.o", opt="-O1")
        for s in (s55b_l, s55b_m, s55b_e)
    }
    _make_ar(ar, b55b / "libm.a", ob55["mid"])
    rep55b = b55b / ".cmake/api/v1/reply"
    _write_codemodel_reply(
        b55b,
        [
            _write_target_json(
                rep55b, "l::@1", "OBJECT_LIBRARY", ["cpp/exec_leaf.cpp"], ["exec_leaf.o"]
            ),
            _write_target_json(
                rep55b,
                "m::@2",
                "STATIC_LIBRARY",
                ["cpp/mid.cpp"],
                ["mid.o", "libm.a"],
                ["l::@1"],
                link_libs=["mid.o"],
            ),
            _write_target_json(
                rep55b,
                "e::@3",
                "MODULE_LIBRARY",
                ["cpp/init.cpp"],
                ["init.o", "_m.so"],
                ["m::@2"],
                link_libs=["libm.a"],
            ),
        ],
        source_dir=r55b,
        build_dir=b55b,
    )
    assert (
        "cpp/exec_leaf.cpp"
        in build_native_graph(
            b55b,
            r55b,
            ninja_deps_text=_ninja_deps(
                [(ob55[s.stem], [s]) for s in (s55b_l, s55b_m, s55b_e)], b55b
            ),
        ).dlopen_initializer_files
    )

    r50e, b50e = tmp_path / "r50e", tmp_path / "b50e"
    hb50 = _write_text(
        r50e / "cpp/base.h",
        "struct Base { virtual ~Base(); virtual int step() = 0; }; int call_base(Base*);\n",
    )
    sb50 = _write_text(
        r50e / "cpp/base.cpp",
        '#include "base.h"\nBase::~Base() = default;\nint call_base(Base* b) { return b ? b->step() : 0; }\n',
    )
    sh50 = _write_text(
        r50e / "cpp/hop.cpp",
        'extern "C" void* dlsym(void*, const char*);\nvoid* get_nixl() { return dlsym(nullptr, "create_nixl"); }\n',
    )
    sa50 = _write_text(
        r50e / "cpp/a.cpp",
        (
            '#include "base.h"\nvoid* get_nixl();\nextern "C" int run_a() { int '
            "x = call_base(nullptr); return x + "
            "call_base(reinterpret_cast<Base*(*)()>(get_nixl())()); }\n"
        ),
    )
    sd50 = _write_text(
        r50e / "cpp/nixl_derived.cpp",
        (
            '#include "base.h"\nstruct NixlDerived : Base { int step() override '
            "{ return 42; } };\nBase* mk_d() { return new NixlDerived(); }\n"
        ),
    )
    sf50 = _write_text(
        r50e / "cpp/nixl_fac.cpp",
        '#include "base.h"\nBase* mk_d();\nextern "C" Base* create_nixl() { return mk_d(); }\n',
    )
    o50e = {
        s.stem: _compile_obj(cxx, s, b50e / f"{s.stem}.cpp.o", f"-I{r50e / 'cpp'}")
        for s in (sb50, sh50, sa50, sd50, sf50)
    }
    rep50e = b50e / ".cmake/api/v1/reply"
    _write_codemodel_reply(
        b50e,
        [
            _write_target_json(
                rep50e,
                "a::@1",
                "SHARED_LIBRARY",
                ["cpp/base.cpp", "cpp/hop.cpp", "cpp/a.cpp"],
                ["base.cpp.o", "hop.cpp.o", "a.cpp.o", "liba.so"],
            ),
            _write_target_json(
                rep50e,
                "n::@2",
                "MODULE_LIBRARY",
                ["cpp/base.cpp", "cpp/nixl_derived.cpp", "cpp/nixl_fac.cpp"],
                ["base.cpp.o", "nixl_derived.cpp.o", "nixl_fac.cpp.o", "libnixl.so"],
            ),
        ],
        source_dir=r50e,
        build_dir=b50e,
    )
    g50e = build_native_graph(
        b50e,
        r50e,
        ninja_deps_text=_ninja_deps(
            [
                (o50e["base"], [sb50, hb50]),
                (o50e["hop"], [sh50]),
                (o50e["a"], [sa50, hb50]),
                (o50e["nixl_derived"], [sd50, hb50]),
                (o50e["nixl_fac"], [sf50, hb50]),
            ],
            b50e,
        ),
    )
    assert sorted(
        f for f in g50e.files_for_portal("portal:liba.so:run_a") if f.endswith(".cpp")
    ) == ["cpp/a.cpp", "cpp/base.cpp", "cpp/hop.cpp", "cpp/nixl_derived.cpp", "cpp/nixl_fac.cpp"]

    # 9. Three-TU slot table write vs read-only descriptor, `local_bridge()` init wrapper,
    # unowned `.nv_fatbin` isolation, and `execute_process --out` / 1-hop leaf imports
    for wr_slot, tag_s in ((True, "wr"), (False, "ro")):
        r3t, b3t = tmp_path / f"r3t_{tag_s}", tmp_path / f"b3t_{tag_s}"
        s3_l = _write_text(r3t / "cpp/exec_leaf.cpp", "int exec_leaf() { return 9; }\n")
        s3_u = _write_text(r3t / "cpp/unrelated.cpp", "int unrelated() { return 42; }\n")
        s3_c = _write_text(
            r3t / "cpp/cb.cpp",
            (
                "int exec_leaf(); static int real_cb(void*) { return exec_leaf(); } "
                "void* get_cb() { return reinterpret_cast<void*>(&real_cb); }\n"
            ),
        )
        cb_fn = "0" if wr_slot else "exec_leaf()"
        s3_s = _write_text(
            r3t / "cpp/slots.cpp",
            py_h
            + (
                f"int exec_leaf(); static int dummy(void*) {{ return {cb_fn}; }}\nFakeSlot "
                f"ext_slots[2] = {{{{2, reinterpret_cast<void*>(&dummy)}}, {{0, "
                f"nullptr}}}};\n"
            ),
        )
        s3_d = _write_text(
            r3t / "cpp/desc.cpp",
            py_h
            + 'extern FakeSlot ext_slots[2]; FakeMod ext_def = {{1,0,0,0,0}, "m", nullptr, 0, nullptr, ext_slots};\n',
        )
        init_bd = (
            "ext_def.sl[0].v = get_cb(); return PyModuleDef_Init(&ext_def);"
            if wr_slot
            else "return PyModuleDef_Init(&ext_def);"
        )
        s3_i = _write_text(
            r3t / "cpp/init.cpp",
            py_h
            + f'void* get_cb(); extern FakeMod ext_def; extern "C" void* PyInit__m() {{ {init_bd} }}\n',
        )
        tus3 = [s3_l, s3_u, *([s3_c] if wr_slot else []), s3_s, s3_d, s3_i]
        objs3 = {s.stem: _compile_obj(cxx, s, b3t / f"{s.stem}.o", opt="-O1") for s in tus3}
        rep3 = b3t / ".cmake/api/v1/reply"
        _write_codemodel_reply(
            b3t,
            [
                _write_target_json(
                    rep3,
                    "e::@1",
                    "MODULE_LIBRARY",
                    [f"cpp/{s.name}" for s in tus3],
                    [*(f"{s.stem}.o" for s in tus3), "_m.so"],
                )
            ],
            source_dir=r3t,
            build_dir=b3t,
        )
        g3t = build_native_graph(
            b3t, r3t, ninja_deps_text=_ninja_deps([(objs3[s.stem], [s]) for s in tus3], b3t)
        )
        assert "cpp/exec_leaf.cpp" in g3t.dlopen_initializer_files
        assert "cpp/unrelated.cpp" in g3t.dlopen_initializer_files

    r31w, b31w = tmp_path / "r31w", tmp_path / "b31w"
    s31w_s = _write_text(
        r31w / "cpp/slot.cpp",
        "using H = int(*)(int); static H g_h = nullptr; H* get_hook_slot() { return &g_h; }\n",
    )
    s31w_i = _write_text(
        r31w / "cpp/init.cpp",
        th31
        + (
            "using H = int(*)(int); H* get_hook_slot();\n"
            "__attribute__((noinline)) static H local_bridge() { return "
            "*get_hook_slot(); }\nstatic void "
            "TORCH_LIBRARY_init_b(torch::Library&) { if (auto f = "
            "local_bridge()) f(3); }\nstatic torch::detail::TorchLibraryInit "
            'g_b("b", &TORCH_LIBRARY_init_b);\n'
        ),
    )
    o31w_s, o31w_i = (
        _compile_obj(cxx, s31w_s, b31w / "slot.o", "-fno-plt", opt="-O2"),
        _compile_obj(cxx, s31w_i, b31w / "init.o", "-fno-plt", opt="-O2"),
    )
    assert parse_elf_bytes(o31w_i.read_bytes(), "init.o").has_unresolved_init_indirect
    assert (
        build_native_graph(
            b31w, r31w, ninja_deps_text=_ninja_deps([(o31w_s, [s31w_s]), (o31w_i, [s31w_i])], b31w)
        ).incomplete_host_reason
        == "unresolved_init_indirect:init.o"
    )

    r_q2, b_q2 = tmp_path / "r_q2", tmp_path / "b_q2"
    cb_mys = _mk_cb("mystery_fatbin_no_cu_kern")
    z_q2 = _mk_zst(
        r_q2 / "cpp/tensorrt_llm/kernels/fmha/sm90_live.cubin.tar.zst", [("sm90_live.cubin", cb90)]
    )
    sh1 = _write_text(
        r_q2 / "cpp/tensorrt_llm/kernels/fmha/host1.cpp",
        'extern "C" const unsigned char kI[] = {'
        + ",".join(map(str, cb90))
        + "};\nint u1() { return kI[0]; }\n",
    )
    sh2 = _write_text(
        r_q2 / "cpp/tensorrt_llm/kernels/fmha/host2.cpp",
        'extern "C" __attribute__((section(".nv_fatbin"))) const unsigned char kM[] = {'
        + ",".join(map(str, cb_mys))
        + "};\nint u2() { return kM[0]; }\n",
    )
    oh1, oh2 = (
        _compile_obj(cxx, sh1, b_q2 / "host1.cpp.o", opt="-O2"),
        _compile_obj(cxx, sh2, b_q2 / "host2.cpp.o", opt="-O2"),
    )
    _write_text(
        b_q2 / "build.ninja",
        (
            f"build fmha.stamp cubins/sm90_live.cubin: CUSTOM_COMMAND {z_q2}\nbuild "
            f"host1.cpp.o: CXX_COMPILER {sh1} | fmha.stamp\nbuild host2.cpp.o: "
            f"CXX_COMPILER {sh2}\nbuild libm.so: CXX_SHARED_LIBRARY_LINKER "
            f"host1.cpp.o host2.cpp.o\n"
        ),
    )
    g_q2 = build_native_graph(
        b_q2, r_q2, ninja_deps_text=_ninja_deps([(oh1, [sh1]), (oh2, [sh2])], b_q2)
    )
    assert (
        g_q2.incomplete_host_reason == "unproven_cubin_ownership:host2.cpp.o"
        and not g_q2.files_for_portal("cuda_kernel:mystery_fatbin_no_cu_kern")
    )

    ep2_r, ep2_b = tmp_path / "ep2_r", tmp_path / "ep2_r/cpp/build"
    _write_text(ep2_r / "tensorrt_llm/__init__.py", "import tensorrt_llm.heavy\n")
    _write_text(ep2_r / "tensorrt_llm/_torch/__init__.py", "import tensorrt_llm.heavy\n")
    _write_text(
        ep2_r / "tensorrt_llm/_torch/my_schema.py",
        "import tensorrt_llm.heavy\nclass SchemaDef: pass\n",
    )
    _write_text(ep2_r / "tensorrt_llm/heavy.py", "X = 1\n")
    _write_text(ep2_r / "scripts/gen.py", "from tensorrt_llm._torch.my_schema import SchemaDef\n")
    _write_text(
        ep2_r / "cpp/CMakeLists.txt",
        (
            "execute_process(COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/../"
            "scripts/gen.py --out ${CMAKE_CURRENT_SOURCE_DIR}/include/"
            "gen_in_tree.h)\n"
        ),
    )
    gh_ep2 = _write_text(ep2_r / "cpp/include/gen_in_tree.h", "constexpr int kG = 7;\n")
    su_ep2 = _write_text(
        ep2_r / "cpp/u.cpp", '#include "include/gen_in_tree.h"\nint u() { return kG; }\n'
    )
    ou_ep2 = _compile_obj(cxx, su_ep2, ep2_b / "u.o", f"-I{ep2_r / 'cpp'}")
    tf_ep2 = probe_toolchain_facts(ep2_r, ep2_b, run_compiler_canaries=False)
    assert sorted(tf_ep2.generator_script_inputs) == [
        "scripts/gen.py",
        "tensorrt_llm/__init__.py",
        "tensorrt_llm/_torch/__init__.py",
        "tensorrt_llm/_torch/my_schema.py",
    ]
    assert "tensorrt_llm/heavy.py" not in tf_ep2.generator_script_inputs
    assert build_native_graph(
        ep2_b,
        ep2_r,
        ninja_deps_text=_ninja_deps([(ou_ep2, [su_ep2, gh_ep2])], ep2_b),
        toolchain_facts=tf_ep2,
    ).incomplete_host_reason.startswith("unverified_generated_input:")

    r_uc, b_uc = tmp_path / "r_uc", tmp_path / "b_uc"
    s_uc_c = _write_text(
        r_uc / "cpp/cb.cpp",
        "struct Base { virtual int run(int) = 0; };\nint deferred_cb(Base* b) { return b->run(4); }\n",
    )
    s_uc_i = _write_text(
        r_uc / "cpp/init.cpp",
        (
            "struct Base;\nint deferred_cb(Base*);\nstruct Holder { int "
            "(*cb)(Base*); __attribute__((noinline)) Holder() { cb = "
            "&deferred_cb; } };\nstatic Holder g_h;\n"
        ),
    )
    for flg_u in ("-fno-plt", "-fplt"):
        o_uc_c = _compile_obj(cxx, s_uc_c, b_uc / f"cb_{flg_u[1:]}.o", flg_u, opt="-O2")
        o_uc_i = _compile_obj(cxx, s_uc_i, b_uc / f"init_{flg_u[1:]}.o", flg_u, opt="-O2")
        g_uc = build_native_graph(
            b_uc, r_uc, ninja_deps_text=_ninja_deps([(o_uc_c, [s_uc_c]), (o_uc_i, [s_uc_i])], b_uc)
        )
        assert g_uc.incomplete_host_reason == "" and sorted(g_uc.dlopen_initializer_files) == [
            "cpp/cb.cpp",
            "cpp/init.cpp",
        ]
        o_uc_c.unlink()
        o_uc_i.unlink()

    s_gfp_h = _write_text(
        r_uc / "cpp/h_gfp.cpp",
        (
            "using Fn = int (*)();\nstatic Fn volatile g_fp = nullptr;\n"
            "__attribute__((noinline)) static Fn get_fp() { return g_fp; }\nint "
            "transitive_helper() { return get_fp()(); }\n"
        ),
    )
    s_gfp_p = _write_text(
        r_uc / "cpp/p_gfp.cpp",
        "int transitive_helper();\nint provider_fn() { return transitive_helper(); }\n",
    )
    s_gfp_i = _write_text(
        r_uc / "cpp/i_gfp.cpp",
        (
            "int provider_fn();\nstatic int (*g_p)() = nullptr;\nstruct R { R() "
            '{ g_p = &provider_fn; } };\nstatic R g_r;\nextern "C" int run_r() '
            "{ return g_p ? g_p() : 0; }\n"
        ),
    )
    oh_g, op_g, oi_g = (
        _compile_obj(cxx, s_gfp_h, b_uc / "hg.o", "-fno-plt", opt="-O2"),
        _compile_obj(cxx, s_gfp_p, b_uc / "pg.o", "-fno-plt", opt="-O2"),
        _compile_obj(cxx, s_gfp_i, b_uc / "ig.o", "-fno-plt", opt="-O2"),
    )
    assert build_native_graph(
        b_uc,
        r_uc,
        ninja_deps_text=_ninja_deps(
            [(oh_g, [s_gfp_h]), (op_g, [s_gfp_p]), (oi_g, [s_gfp_i])], b_uc
        ),
    ).incomplete_host_reason.startswith("unresolved_init")

    # Verify (a) Elf64_Phdr p_filesz@+32 with p_vaddr!=p_filesz + trailing bytes & mixed fatbin+raw cubin;
    # (b) PyInit_* -fno-plt GOT tail-jump & std::function global hook; (c) in-source
    # configure_file guard & /build/ parent path;
    # (d) real TensorRT-LLM cpp/ build_native_graph non-withholding & multi-hop ${VAR} version.py probe
    raw_cb = bytearray(_mk_cb("r15_cub_kern"))
    ph_off_t = len(raw_cb)
    raw_cb.extend(
        struct.pack("<IIQQQQQQ", 1, 5, 0, 0x400000, 0x400000, ph_off_t + 56, ph_off_t + 56, 0x1000)
    )
    struct.pack_into("<Q", raw_cb, 32, ph_off_t)
    struct.pack_into("<HH", raw_cb, 54, 56, 1)
    cub_exact = bytes(raw_cb)
    fb_ent = struct.pack("<HHIQ", 2, 0, 64, len(cub_exact)).ljust(64, b"\x00")
    fb_hdr = struct.pack("<IHHQ", 0xBA55ED50, 1, 16, 64 + len(cub_exact)) + fb_ent + cub_exact
    mixed_pays = list(
        _iter_fatbin_elf_payloads(
            fb_hdr + b"\xaa\xbb\xcc\xdd" + cub_exact + struct.pack("<I", len(cub_exact))
        )
    )
    assert (
        len(mixed_pays) == 2
        and bytes(mixed_pays[0]) == cub_exact
        and bytes(mixed_pays[1]) == cub_exact
    )

    r_31, b_31 = tmp_path / "build_parent_ws/r31", tmp_path / "build_parent_ws/b31"
    s_d4a = _write_text(r_31 / "cpp/d4a.cpp", 'extern "C" int d4a(int x) { return x + 10; }\n')
    s_d4b = _write_text(r_31 / "cpp/d4b.cpp", 'extern "C" int d4b(int x) { return x + 20; }\n')
    s_hm4 = _write_text(
        r_31 / "cpp/hm4.cpp",
        (
            'extern "C" int d4a(int);\nextern "C" int d4b(int);\nvolatile int '
            'g_sel = 1;\nextern "C" int helper_m4(int x) { return (g_sel ? d4a '
            ": d4b)(x); }\n"
        ),
    )
    s_pym = _write_text(
        r_31 / "cpp/pym.cpp",
        'extern "C" int helper_m4(int);\nextern "C" void* PyInit_m31() { return helper_m4(1) ? nullptr : nullptr; }\n',
    )
    od4a = _compile_obj(cxx, s_d4a, b_31 / "d4a.o", "-fno-plt", opt="-O2")
    od4b = _compile_obj(cxx, s_d4b, b_31 / "d4b.o", "-fno-plt", opt="-O2")
    ohm4 = _compile_obj(cxx, s_hm4, b_31 / "hm4.o", "-fno-plt", opt="-O2")
    opym = _compile_obj(cxx, s_pym, b_31 / "pym.o", "-fno-plt", opt="-O2")
    g_m31 = build_native_graph(
        b_31,
        r_31,
        ninja_deps_text=_ninja_deps(
            [(od4a, [s_d4a]), (od4b, [s_d4b]), (ohm4, [s_hm4]), (opym, [s_pym])], b_31
        ),
    )
    assert {"cpp/d4a.cpp", "cpp/d4b.cpp"} <= g_m31.dlopen_initializer_files

    b_sf = tmp_path / "build_parent_ws/bsf"
    s_sf_h = _write_text(
        r_31 / "cpp/sf_h.cpp", "#include <functional>\nstd::function<int(int)> g_sf_hook;\n"
    )
    s_sf_c = _write_text(
        r_31 / "cpp/sf_c.cpp",
        (
            "#include <functional>\nextern std::function<int(int)> g_sf_hook;\n"
            "int g_sf_v = g_sf_hook ? g_sf_hook(3) : 0;\n"
        ),
    )
    osf_h = _compile_obj(cxx, s_sf_h, b_sf / "sf_h.o", "-fno-plt", opt="-O2")
    osf_c = _compile_obj(cxx, s_sf_c, b_sf / "sf_c.o", "-fno-plt", opt="-O2")
    assert build_native_graph(
        b_sf, r_31, ninja_deps_text=_ninja_deps([(osf_h, [s_sf_h]), (osf_c, [s_sf_c])], b_sf)
    ).incomplete_host_reason.startswith("unresolved_init")

    # In-source configure_file without sidecar & execute_process under `/build_parent_ws/`
    # parent directory both fail closed
    b_ep_chk = tmp_path / "build_parent_ws/bep_chk"
    od4a_ep = _compile_obj(cxx, s_d4a, b_ep_chk / "d4a.o", "-fno-plt", opt="-O2")
    _write_text(r_31 / "scripts/unver_ep.py", "print(1)\n")
    _write_text(
        r_31 / "cpp/cmake/sub.cmake",
        "execute_process(COMMAND python3 ${CMAKE_SOURCE_DIR}/../scripts/unver_ep.py)\n",
    )
    _write_text(r_31 / "cpp/CMakeLists.txt", "include(cmake/sub.cmake)\n")
    assert build_native_graph(
        b_ep_chk, r_31, ninja_deps_text=_ninja_deps([(od4a_ep, [s_d4a])], b_ep_chk)
    ).incomplete_host_reason.startswith("unverified_generated_input:")

    r_cf, b_cf = tmp_path / "build_parent_ws/rcf", tmp_path / "build_parent_ws/bcf"
    s_cf_a = _write_text(r_cf / "cpp/src_a.h", "inline int fa() { return 1; }\n")
    s_cf_b = _write_text(r_cf / "cpp/gen_b.h", "inline int fa() { return 1; }\n")
    s_cf_ua = _write_text(
        r_cf / "cpp/user_a.cpp", '#include "src_a.h"\nint ua() { return fa(); }\n'
    )
    s_cf_ub = _write_text(
        r_cf / "cpp/user_b.cpp", '#include "gen_b.h"\nint ub() { return fa(); }\n'
    )
    _write_text(
        r_cf / "cpp/CMakeLists.txt",
        "configure_file(src_a.h ${CMAKE_CURRENT_SOURCE_DIR}/gen_b.h COPYONLY)\n",
    )
    ocf_ua = _compile_obj(cxx, s_cf_ua, b_cf / "user_a.o", f"-I{r_cf / 'cpp'}")
    ocf_ub = _compile_obj(cxx, s_cf_ub, b_cf / "user_b.o", f"-I{r_cf / 'cpp'}")
    assert build_native_graph(
        b_cf,
        r_cf,
        ninja_deps_text=_ninja_deps(
            [(ocf_ua, [s_cf_ua, s_cf_a]), (ocf_ub, [s_cf_ub, s_cf_b])], b_cf
        ),
    ).incomplete_host_reason.startswith("unverified_generated_input:")

    real_wt = Path(__file__).resolve().parents[4]
    if (real_wt / "cpp/CMakeLists.txt").is_file() and (
        real_wt / "tensorrt_llm/version.py"
    ).is_file():
        tf_real = probe_toolchain_facts(real_wt, None, run_compiler_canaries=False)
        assert "tensorrt_llm/version.py" in tf_real.generator_script_inputs
        b_real_sim = tmp_path / "real_cpp_sim_build"
        ver_gen_h = _write_text(
            b_real_sim / "generated-include/tensorrt_llm/executor/version.h",
            '#pragma once\n#define TRTLLM_VERSION "1.0"\n',
        )
        _write_text(
            Path(f"{ver_gen_h}.cbts_inputs.json"),
            '{"inputs": ["cpp/cmake/templates/version.h", "tensorrt_llm/version.py"]}\n',
        )
        real_cfg_h = real_wt / "cpp/include/tensorrt_llm/common/config.h"
        if real_cfg_h.is_file():
            ver_u_src = _write_text(
                b_real_sim / "ver_u.cpp",
                '#include "tensorrt_llm/executor/version.h"\nextern "C" int ver_u() { return 1; }\n',
            )
            o_real = _compile_obj(
                cxx, ver_u_src, b_real_sim / "ver_u.o", f"-I{b_real_sim / 'generated-include'}"
            )
            g_real_sim = build_native_graph(
                b_real_sim,
                real_wt,
                ninja_deps_text=_ninja_deps([(o_real, [real_cfg_h, ver_gen_h])], b_real_sim),
                toolchain_facts=tf_real,
            )
            assert g_real_sim.incomplete_host_reason == ""
            assert {
                "cpp/include/tensorrt_llm/common/config.h",
                "cpp/cmake/templates/version.h",
            } <= g_real_sim.files_for_portal("sym:ver_u")

    # Verify -O1 Boot() -> startup_helper() with &startup_helper in data table;
    # TORCH_LIBRARY conditional GOT call; (#31-B) nanobind PyInit_* conditional GOT tail-jump;
    # .rodata.tllm_incbin non-entry device symbol isolation & dual-order launcher association
    r30_r, r30_b = tmp_path / "r30_r", tmp_path / "r30_b"
    s30_lf = _write_text(
        r30_r / "cpp/leaf.cpp", 'extern "C" int hidden_init_leaf() { return 7; }\n'
    )
    s30_bt = _write_text(
        r30_r / "cpp/boot.cpp",
        'extern "C" int hidden_init_leaf();\n'
        "__attribute__((noinline)) static int startup_helper() { return hidden_init_leaf(); }\n"
        "using Fn30 = int(*)();\n"
        "extern const Fn30 kUnrelatedTable[1] = { &startup_helper };\n"
        "struct Boot30 { Boot30() { (void)startup_helper(); } };\n"
        "static Boot30 g_boot30;\n",
    )
    o30_lf = _compile_obj(cxx, s30_lf, r30_b / "leaf.o", opt="-O1")
    o30_bt = _compile_obj(cxx, s30_bt, r30_b / "boot.o", opt="-O1")
    g30_o1 = build_native_graph(
        r30_b, r30_r, ninja_deps_text=_ninja_deps([(o30_lf, [s30_lf]), (o30_bt, [s30_bt])], r30_b)
    )
    assert {"cpp/boot.cpp", "cpp/leaf.cpp"} <= g30_o1.dlopen_initializer_files

    r31a_r, r31a_b = tmp_path / "r31a_r", tmp_path / "r31a_b"
    s31a_g = _write_text(
        r31a_r / "cpp/boot_gpu.cpp", "int boot_gpu_init(int x) { return x + 10; }\n"
    )
    s31a_c = _write_text(
        r31a_r / "cpp/boot_cpu.cpp", "int boot_cpu_init(int x) { return x + 20; }\n"
    )
    s31a_r = _write_text(
        r31a_r / "cpp/reg.cpp",
        "namespace at { bool hasCUDA(); }\n"
        "namespace torch { struct Library { void _def(const char*, "
        "int(*)(int)); }; namespace detail { struct TorchLibraryInit { "
        "TorchLibraryInit(const char*, void(*)(Library&)); }; } }\n"
        "int boot_gpu_init(int); int boot_cpu_init(int);\n"
        "static int op_fn(int x) { return x + 1; }\n"
        "static void TORCH_LIBRARY_init_tl(torch::Library& m) { "
        'm._def("tl::op(Tensor x) -> Tensor", &op_fn); (void)(at::hasCUDA() '
        "? boot_gpu_init : boot_cpu_init)(0); }\n"
        'static torch::detail::TorchLibraryInit g_tl("tl", &TORCH_LIBRARY_init_tl);\n',
    )
    o31a = [
        (_compile_obj(cxx, s, r31a_b / f"{s.stem}.o", "-fno-plt", opt="-O2"), [s])
        for s in (s31a_g, s31a_c, s31a_r)
    ]
    g31a = build_native_graph(r31a_b, r31a_r, ninja_deps_text=_ninja_deps(o31a, r31a_b))
    assert {"cpp/boot_gpu.cpp", "cpp/boot_cpu.cpp"} <= g31a.dlopen_initializer_files

    r31b_r, r31b_b = tmp_path / "r31b_r", tmp_path / "r31b_b"
    s31b_lf = _write_text(
        r31b_r / "cpp/leaf.cpp", "int direct_only_entry(int x) { return x + 100; }\n"
    )
    s31b_a = _write_text(
        r31b_r / "cpp/branch_a.cpp",
        "int direct_only_entry(int); void* init_branch_a() { return direct_only_entry(7) ? nullptr : nullptr; }\n",
    )
    s31b_b = _write_text(r31b_r / "cpp/branch_b.cpp", "void* init_branch_b() { return nullptr; }\n")
    s31b_m = _write_text(
        r31b_r / "cpp/pym.cpp",
        "#include <cstdlib>\nnamespace nanobind::detail { void init(const char*); }\n"
        "void* init_branch_a(); void* init_branch_b();\n"
        'extern "C" void* PyInit_my_ext_tail() { '
        'nanobind::detail::init("m"); return (std::getenv("USE_B") ? '
        "init_branch_b : init_branch_a)(); }\n",
    )
    o31b = [
        (_compile_obj(cxx, s, r31b_b / f"{s.stem}.o", "-fno-plt", opt="-O2"), [s])
        for s in (s31b_lf, s31b_a, s31b_b, s31b_m)
    ]
    g31b = build_native_graph(r31b_b, r31b_r, ninja_deps_text=_ninja_deps(o31b, r31b_b))
    assert {"cpp/branch_a.cpp", "cpp/branch_b.cpp", "cpp/leaf.cpp"} <= g31b.dlopen_initializer_files

    # `.rodata.tllm_incbin.*` embedded cubin with non-entry GLOBAL STT_OBJECT does NOT leak into `registration_strings`
    r60_r, r60_b = tmp_path / "r60_r", tmp_path / "r60_b"
    c60_nonentry_o = _compile_obj(
        cxx,
        _write_text(
            tmp_path / "_c60_ne.cpp",
            'extern "C" { int dev_nonentry_sym = 42; void real_entry_k() {} }\n',
        ),
        tmp_path / "_c60_ne.o",
        std=None,
        pic=False,
    )
    cb60_bytes = _patch_elf_as_cuda_cubin(c60_nonentry_o.read_bytes(), {"real_entry_k"})
    z60 = _mk_zst(
        r60_r / "cpp/tensorrt_llm/kernels/fmha/k60.cubin.tar.zst", [("k60.cubin", cb60_bytes)]
    )
    s60_agg = _write_text(
        r60_r / "cpp/agg_embed.cpp",
        'extern "C" __attribute__((section(".rodata.tllm_incbin.cb_data"))) const unsigned char kInc[] = {'
        + ",".join(map(str, cb60_bytes))
        + "};\nint use_inc() { return kInc[0]; }\n",
    )
    o60_agg = _compile_obj(cxx, s60_agg, r60_b / "agg.o", opt="-O2")
    _write_text(
        r60_b / "build.ninja",
        (
            f"build k60.stamp: CUSTOM_COMMAND {z60}\nbuild agg.o: CXX_COMPILER "
            f"{s60_agg} | k60.stamp\nbuild libm.so: CXX_SHARED_LIBRARY_LINKER "
            f"agg.o\n"
        ),
    )
    g60 = build_native_graph(
        r60_b, r60_r, ninja_deps_text=_ninja_deps([(o60_agg, [s60_agg])], r60_b)
    )
    assert "op_name:dev_nonentry_sym" not in g60.portal_to_objects
    assert g60.files_for_portal("cuda_kernel:real_entry_k") == {
        "cpp/agg_embed.cpp",
        "cpp/tensorrt_llm/kernels/fmha/k60.cubin.tar.zst",
    }

    # CMake set() variable expansion in execute_process & configure_file, stale in-source
    # version.h, and dual-call script
    r49_v, b49_v = tmp_path / "r49_v", tmp_path / "b49_v"
    _write_text(r49_v / "scripts/gen_dual.py", "print(1)\n")
    _write_text(r49_v / "cpp/cmake/templates/version.h", "#pragma once\n")
    vh49 = _write_text(r49_v / "cpp/include/tensorrt_llm/executor/version.h", "#pragma once\n")
    s49_u = _write_text(
        r49_v / "cpp/u.cpp",
        '#include "include/tensorrt_llm/executor/version.h"\nint u() { return 1; }\n',
    )
    _write_text(
        r49_v / "cpp/CMakeLists.txt",
        'set(TRTLLM_VERSION_H_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include" CACHE PATH "inc")\n'
        'configure_file(cmake/templates/version.h "${TRTLLM_VERSION_H_INCLUDE_DIR}/tensorrt_llm/executor/version.h")\n',
    )
    o49_u = _compile_obj(cxx, s49_u, b49_v / "u.o", f"-I{r49_v / 'cpp'}")
    assert build_native_graph(
        b49_v, r49_v, ninja_deps_text=_ninja_deps([(o49_u, [s49_u, vh49])], b49_v)
    ).incomplete_host_reason.startswith("unverified_generated_input:")
    _write_text(Path(f"{vh49}.cbts_inputs.json"), '{"inputs": ["cpp/cmake/templates/version.h"]}\n')
    assert (
        build_native_graph(
            b49_v, r49_v, ninja_deps_text=_ninja_deps([(o49_u, [s49_u, vh49])], b49_v)
        ).incomplete_host_reason
        == ""
    )

    # Variable-indirect execute_process & dual-call script where 2nd call writes unsidecared in-source header
    gh49_2 = _write_text(r49_v / "cpp/include/unver_second.h", "#pragma once\n")
    _write_text(b49_v / "ver_first.h.cbts_inputs.json", '{"inputs": ["scripts/gen_dual.py"]}\n')
    _write_text(
        r49_v / "cpp/CMakeLists.txt",
        "set(MY_GEN ${CMAKE_SOURCE_DIR}/../scripts/gen_dual.py)\n"
        "set(OUT2 ${CMAKE_CURRENT_SOURCE_DIR}/include/unver_second.h)\n"
        "execute_process(COMMAND python3 ${MY_GEN} --out ${OUT2})\n",
    )
    assert build_native_graph(
        b49_v, r49_v, ninja_deps_text=_ninja_deps([(o49_u, [s49_u, gh49_2])], b49_v)
    ).incomplete_host_reason.startswith("unverified_generated_input:")

    _write_text(
        r49_v / "cpp/CMakeLists.txt",
        "set(OUT_CF ${CMAKE_CURRENT_SOURCE_DIR}/include/unver_second.h)\n"
        "configure_file(cmake/templates/version.h ${OUT_CF} COPYONLY)\n",
    )
    assert build_native_graph(
        b49_v, r49_v, ninja_deps_text=_ninja_deps([(o49_u, [s49_u, gh49_2])], b49_v)
    ).incomplete_host_reason.startswith("unverified_generated_input:")

    # `--out-dir` directory arg & stale in-source `version.h` despite build-tree `version.h.cbts_inputs.json`
    Path(f"{vh49}.cbts_inputs.json").unlink()
    b_vh49 = _write_text(
        b49_v / "generated-include/tensorrt_llm/executor/version.h", "#pragma once\n"
    )
    _write_text(
        Path(f"{b_vh49}.cbts_inputs.json"), '{"inputs": ["cpp/cmake/templates/version.h"]}\n'
    )
    _write_text(
        r49_v / "cpp/CMakeLists.txt",
        (
            "configure_file(cmake/templates/version.h "
            '"${CMAKE_CURRENT_SOURCE_DIR}/include/tensorrt_llm/executor/'
            'version.h")\n'
        ),
    )
    assert build_native_graph(
        b49_v, r49_v, ninja_deps_text=_ninja_deps([(o49_u, [s49_u, vh49])], b49_v)
    ).incomplete_host_reason.startswith("unverified_generated_input:")
    _write_text(
        r49_v / "cpp/CMakeLists.txt",
        (
            "execute_process(COMMAND python3 ../scripts/gen_dual.py --out-dir "
            "${CMAKE_CURRENT_SOURCE_DIR}/include/tensorrt_llm/executor)\n"
        ),
    )
    assert build_native_graph(
        b49_v, r49_v, ninja_deps_text=_ninja_deps([(o49_u, [s49_u, vh49])], b49_v)
    ).incomplete_host_reason.startswith("unverified_generated_input:")

    # 2-op local `TORCH_LIBRARY` + conditional GOT call & `nanobind` `add_object`+`def_static` + GOT tail-jump
    r31_2, b31_2 = tmp_path / "r31_2", tmp_path / "b31_2"
    s31_2g = _write_text(
        r31_2 / "cpp/boot_gpu.cpp", "int boot_gpu_init(int x) { return x + 10; }\n"
    )
    s31_2c = _write_text(
        r31_2 / "cpp/boot_cpu.cpp", "int boot_cpu_init(int x) { return x + 20; }\n"
    )
    s31_2r = _write_text(
        r31_2 / "cpp/reg2.cpp",
        "namespace at { bool hasCUDA(); }\n"
        "namespace torch { struct Library { void _def(const char*, "
        "int(*)(int)); }; namespace detail { struct TorchLibraryInit { "
        "TorchLibraryInit(const char*, void(*)(Library&)); }; } }\n"
        "int boot_gpu_init(int); int boot_cpu_init(int);\n"
        "static int op_1(int x) { return x + 1; }\nstatic int op_2(int x) { return x + 2; }\n"
        "static void TORCH_LIBRARY_init_tl(torch::Library& m) { "
        'm._def("tl::op1(Tensor x) -> Tensor", &op_1); '
        'm._def("tl::op2(Tensor x) -> Tensor", &op_2); (void)(at::hasCUDA() '
        "? boot_gpu_init : boot_cpu_init)(0); }\n"
        'static torch::detail::TorchLibraryInit g_tl("tl", &TORCH_LIBRARY_init_tl);\n',
    )
    o31_2 = [
        (_compile_obj(cxx, s, b31_2 / f"{s.stem}.o", "-fno-plt", opt="-O2"), [s])
        for s in (s31_2g, s31_2c, s31_2r)
    ]
    assert {"cpp/boot_gpu.cpp", "cpp/boot_cpu.cpp"} <= build_native_graph(
        b31_2, r31_2, ninja_deps_text=_ninja_deps(o31_2, b31_2)
    ).dlopen_initializer_files

    r31_nb2, b31_nb2 = tmp_path / "r31_nb2", tmp_path / "b31_nb2"
    s31_nbl = _write_text(
        r31_nb2 / "cpp/leaf.cpp", "int direct_only_entry(int x) { return x + 100; }\n"
    )
    s31_nba = _write_text(
        r31_nb2 / "cpp/branch_a.cpp",
        "int direct_only_entry(int); void* init_branch_a() { return direct_only_entry(7) ? nullptr : nullptr; }\n",
    )
    s31_nbb = _write_text(
        r31_nb2 / "cpp/branch_b.cpp", "void* init_branch_b() { return nullptr; }\n"
    )
    s31_nbm = _write_text(
        r31_nb2 / "cpp/pym2.cpp",
        "#include <cstdlib>\nnamespace nanobind::detail { void init(const "
        "char*); void add_object(const char*, void*); void def_static(const "
        "char*, int(*)(int)); }\n"
        "static int loc_op(int x) { return x + 1; }\nvoid* init_branch_a(); void* init_branch_b();\n"
        'extern "C" void* PyInit_my_ext_tail2() { '
        'nanobind::detail::init("m"); nanobind::detail::add_object("V", '
        'nullptr); nanobind::detail::def_static("h", &loc_op); return '
        '(std::getenv("USE_B") ? init_branch_b : init_branch_a)(); }\n',
    )
    o31_nb2 = [
        (_compile_obj(cxx, s, b31_nb2 / f"{s.stem}.o", "-fno-plt", opt="-O2"), [s])
        for s in (s31_nbl, s31_nba, s31_nbb, s31_nbm)
    ]
    assert {"cpp/branch_a.cpp", "cpp/branch_b.cpp", "cpp/leaf.cpp"} <= build_native_graph(
        b31_nb2, r31_nb2, ninja_deps_text=_ninja_deps(o31_nb2, b31_nb2)
    ).dlopen_initializer_files

    # Hot/cold BB split before `def_fn(&noop_cb)` & schema-only `Library::def(const char*)` +
    # AArch64 `-fno-plt` 2-op + hasCUDA
    r31_bb, b31_bb = tmp_path / "r31_bb", tmp_path / "b31_bb"
    s_bb_lf = _write_text(r31_bb / "cpp/leaf.cpp", "int bb_leaf(int x) { return x + 99; }\n")
    s_bb_a = _write_text(
        r31_bb / "cpp/branch_a.cpp",
        (
            "int bb_leaf(int); void* init_branch_a(int a, int b, int c, int d, "
            "int e) { return bb_leaf(a + b + c + d + e) ? nullptr : nullptr; }\n"
        ),
    )
    s_bb_b = _write_text(
        r31_bb / "cpp/branch_b.cpp",
        "void* init_branch_b(int, int, int, int, int) { return nullptr; }\n",
    )
    s_bb_m = _write_text(
        r31_bb / "cpp/pym.cpp",
        "#include <cstdlib>\nnamespace nanobind { namespace detail { void "
        "noop_cb(); } void def_fn(void*, const char*, void(*)()); }\n"
        "void* init_branch_a(int, int, int, int, int); void* init_branch_b(int, int, int, int, int);\n"
        'extern "C" void* PyInit_my_ext_r3p() { auto fn = '
        'std::getenv("PATH") ? init_branch_a : init_branch_b; void* m = '
        'fn(1, 2, 3, 4, 5); nanobind::def_fn(m, "noop", '
        "&nanobind::detail::noop_cb); return m; }\n",
    )
    o_bb = [
        (_compile_obj(cxx, s, b31_bb / f"{s.stem}.o", "-fno-plt", opt="-O2"), [s])
        for s in (s_bb_lf, s_bb_a, s_bb_b, s_bb_m)
    ]
    assert {"cpp/branch_a.cpp", "cpp/branch_b.cpp", "cpp/leaf.cpp"} <= build_native_graph(
        b31_bb, r31_bb, ninja_deps_text=_ninja_deps(o_bb, b31_bb)
    ).dlopen_initializer_files

    r31_sd, b31_sd = tmp_path / "r31_sd", tmp_path / "b31_sd"
    s_sd_g = _write_text(
        r31_sd / "cpp/boot_gpu.cpp",
        "int boot_gpu_init(int a, int b, int c, int d, int e) { return a + b + c + d + e; }\n",
    )
    s_sd_r = _write_text(
        r31_sd / "cpp/reg_sd.cpp",
        "namespace at { bool hasCUDA(); }\nnamespace c10::detail { int noop(int, int, int, int, int); }\n"
        "namespace torch { struct Library { void def(const char*); }; "
        "namespace detail { struct TorchLibraryInit { "
        "TorchLibraryInit(const char*, void(*)(Library&)); }; } }\n"
        "int boot_gpu_init(int, int, int, int, int);\n"
        "static void TORCH_LIBRARY_init_sd(torch::Library& m) { "
        "(void)(__builtin_expect(at::hasCUDA(), 1) ? boot_gpu_init : "
        'c10::detail::noop)(1, 2, 3, 4, 5); m.def("trtllm::my_op(Tensor x) '
        '-> Tensor"); }\n'
        'static torch::detail::TorchLibraryInit g_sd("t", &TORCH_LIBRARY_init_sd);\n',
    )
    o_sd = [
        (_compile_obj(cxx, s, b31_sd / f"{s.stem}.o", "-fno-plt", opt="-O2"), [s])
        for s in (s_sd_g, s_sd_r)
    ]
    assert (
        "cpp/boot_gpu.cpp"
        in build_native_graph(
            b31_sd, r31_sd, ninja_deps_text=_ninja_deps(o_sd, b31_sd)
        ).dlopen_initializer_files
    )

    # Positive-whitelist upward-containment invariants
    r31_vt, b31_vt = tmp_path / "r31_vt", tmp_path / "b31_vt"
    h31_vt = _write_text(
        r31_vt / "cpp/base.h",
        (
            "struct Base { virtual int step(int x) = 0; }; struct Impl : Base { "
            "int step(int x) override; }; int run_v(Base*);\n"
        ),
    )
    s31_vr = _write_text(
        r31_vt / "cpp/runner.cpp", '#include "base.h"\nint run_v(Base* b) { return b->step(3); }\n'
    )
    s31_vs = _write_text(
        r31_vt / "cpp/step.cpp",
        '#include "base.h"\nextern "C" int leaf_fn(int); int Impl::step(int x) { return leaf_fn(x); }\n',
    )
    s31_vl = _write_text(
        r31_vt / "cpp/leaf.cpp", 'extern "C" int leaf_fn(int x) { return x + 100; }\n'
    )
    s31_vi = _write_text(
        r31_vt / "cpp/init.cpp",
        '#include "base.h"\nstatic Impl s_impl; int g_d = run_v(&s_impl);\n',
    )
    o31_vt = [
        (
            _compile_obj(
                cxx, s, b31_vt / f"{s.stem}.o", f"-I{r31_vt / 'cpp'}", "-fno-plt", opt="-O2"
            ),
            deps,
        )
        for s, deps in (
            (s31_vr, [s31_vr, h31_vt]),
            (s31_vs, [s31_vs, h31_vt]),
            (s31_vl, [s31_vl]),
            (s31_vi, [s31_vi, h31_vt]),
        )
    ]
    assert {"cpp/step.cpp", "cpp/leaf.cpp"} <= build_native_graph(
        b31_vt, r31_vt, ninja_deps_text=_ninja_deps(o31_vt, b31_vt)
    ).dlopen_initializer_files

    r39_w, b39_w = tmp_path / "r39_w", tmp_path / "b39_w"
    s39_w = _write_text(
        r39_w / "cpp/reg.cpp",
        "namespace torch { struct Library { void _def(const char*, "
        "int(*)(int)); }; namespace detail { struct TorchLibraryInit { "
        "TorchLibraryInit(const char*, void(*)(Library&)); }; } }\n"
        'static int op_f(int x) { return x; }\nconst char* cat() { return "vg_catalog"; }\n'
        "static void TORCH_LIBRARY_init_trtllm(torch::Library& m) { "
        'm._def("swiglu_block_fp8(Tensor x) -> Tensor", &op_f); }\n'
        'static torch::detail::TorchLibraryInit g_t("trtllm", &TORCH_LIBRARY_init_trtllm);\n',
    )
    o39_w = _compile_obj(cxx, s39_w, b39_w / "reg.o", opt="-O2")
    g39_w = build_native_graph(b39_w, r39_w, ninja_deps_text=_ninja_deps([(o39_w, [s39_w])], b39_w))
    assert g39_w.is_verified_portal_match(
        "torch_op:trtllm::swiglu_block_fp8"
    ) and not g39_w.is_verified_portal_match("torch_op:vg_catalog::swiglu_block_fp8")
    assert not g39_w.is_verified_portal_match("portal:libunmapped.so:Foo.step")

    # Global `std::unique_ptr<Base>` / `>8B` `cxx11` struct read via cross-TU helper withholds host graph
    r31_up, b31_up = tmp_path / "r31_up", tmp_path / "b31_up"
    h31_up = _write_text(
        r31_up / "cpp/up.h",
        (
            "#include <memory>\nstruct BaseU { virtual ~BaseU() = default; "
            "virtual int run(int) = 0; };\nextern std::unique_ptr<BaseU> "
            "g_u_backend;\n"
        ),
    )
    s31_ul = _write_text(r31_up / "cpp/leaf_boot.cpp", "int boot_work(int x) { return x + 7; }\n")
    s31_ud = _write_text(
        r31_up / "cpp/derived.cpp",
        (
            '#include "up.h"\nint boot_work(int);\nstruct DerivedU : BaseU { '
            "int run(int x) override { return boot_work(x); } };\nvoid "
            "install_u() { g_u_backend = std::make_unique<DerivedU>(); }\n"
        ),
    )
    s31_ub = _write_text(
        r31_up / "cpp/backend_def.cpp",
        (
            '#include <vector>\n#include <string>\n#include "up.h"\n'
            "std::vector<int> g_vec;\nstd::string g_str;\n"
            "std::unique_ptr<BaseU> g_u_backend;\n"
        ),
    )
    s31_ui = _write_text(
        r31_up / "cpp/init_consumer.cpp",
        '#include "up.h"\nint run_u() { return g_u_backend ? g_u_backend->run(3) : 0; }\nint g_val = run_u();\n',
    )
    o31_up = [
        (
            _compile_obj(
                cxx, s, b31_up / f"{s.stem}.o", f"-I{r31_up / 'cpp'}", "-fno-plt", opt="-O2"
            ),
            deps,
        )
        for s, deps in (
            (s31_ul, [s31_ul]),
            (s31_ud, [s31_ud, h31_up]),
            (s31_ub, [s31_ub, h31_up]),
            (s31_ui, [s31_ui, h31_up]),
        )
    ]
    assert (
        build_native_graph(
            b31_up, r31_up, ninja_deps_text=_ninja_deps(o31_up, b31_up)
        ).incomplete_host_reason
        != ""
    )

    # PEP 489 `PyModuleDef_Init` + `Py_mod_exec` separates executed helpers from deferred
    # callbacks & ignores sibling POSIX calls
    r55_wd, b55_wd = tmp_path / "r55_wd", tmp_path / "b55_wd"
    s55_wd = _write_text(
        r55_wd / "cpp/watchdog.cpp",
        "#include <poll.h>\n#include <pthread.h>\n#include <signal.h>\n#include <time.h>\n#include <unistd.h>\n"
        "int wd_step(int fd) { struct pollfd p = {fd, POLLIN, 0}; struct "
        "timespec ts = {0, 1}; nanosleep(&ts, nullptr); "
        "(void)pthread_self(); return poll(&p, 1, 0) + close(-1) + kill(-1, "
        "0); }\n",
    )
    s55_ex = _write_text(r55_wd / "cpp/exec_leaf.cpp", "int exec_leaf_fn() { return 42; }\n")
    s55_df = _write_text(
        r55_wd / "cpp/deferred_op.cpp", "int deferred_op_fn(int x) { return x + 1; }\n"
    )
    s55_bd = _write_text(
        r55_wd / "cpp/bindings.cpp",
        "namespace nanobind { void def_fn(const char*, int(*)(int)); }\n"
        "int exec_leaf_fn(); int deferred_op_fn(int); int wd_step(int);\n"
        'extern "C" void* PyModuleDef_Init(void*);\n'
        "struct Slot { int slot; void* val; };\n"
        'static int mod_exec(void*) { nanobind::def_fn("def_op", '
        '&deferred_op_fn); nanobind::def_fn("wd", &wd_step); return '
        "exec_leaf_fn(); }\n"
        "static Slot s_slots[] = {{2, reinterpret_cast<void*>(&mod_exec)}, {0, nullptr}};\n"
        "struct ModDef { long a[8]; void* m_methods; Slot* m_slots; };\n"
        "static ModDef s_def = {{0}, nullptr, s_slots};\n"
        'extern "C" void* PyInit__bindings() { return PyModuleDef_Init(&s_def); }\n',
    )
    o55_wd = [
        (_compile_obj(cxx, s, b55_wd / f"{s.stem}.o", "-ffunction-sections", opt="-O2"), [s])
        for s in (s55_wd, s55_ex, s55_df, s55_bd)
    ]
    rep55 = b55_wd / ".cmake/api/v1/reply"
    _write_codemodel_reply(
        b55_wd,
        [
            _write_target_json(
                rep55,
                "bd::@1",
                "MODULE_LIBRARY",
                [f"cpp/{s.name}" for s in (s55_wd, s55_ex, s55_df, s55_bd)],
                [*(f"{s.stem}.o" for s in (s55_wd, s55_ex, s55_df, s55_bd)), "_bindings.so"],
            )
        ],
        src_root=r55_wd,
    )
    g55_wd = build_native_graph(b55_wd, r55_wd, ninja_deps_text=_ninja_deps(o55_wd, b55_wd))
    assert g55_wd.incomplete_host_reason == ""
    assert {"cpp/bindings.cpp", "cpp/exec_leaf.cpp"} <= g55_wd.dlopen_initializer_files
    assert (
        "cpp/deferred_op.cpp" not in g55_wd.dlopen_initializer_files
        and "cpp/watchdog.cpp" not in g55_wd.dlopen_initializer_files
    )

    # Submodule `def_property` trampoline retains cross-TU `prop.cpp`; `.data` writable hook in
    # PEP 489 TU & unresolved `extern "C"` init call withhold
    r_pr, b_pr = tmp_path / "r_pr", tmp_path / "b_pr"
    s_pr_p = _write_text(r_pr / "cpp/prop.cpp", "int get_prop_impl() { return 9; }\n")
    s_pr_r = _write_text(
        r_pr / "cpp/reg.cpp",
        (
            "namespace pybind11 { void def_property(const char*, int(*)()); }\n"
            "int get_prop_impl();\nstatic int prop_tramp() { return "
            "get_prop_impl(); }\nvoid reg_pipe() { "
            'pybind11::def_property("prop", &prop_tramp); }\n'
        ),
    )
    s_pr_b = _write_text(
        r_pr / "cpp/bind.cpp",
        (
            'void reg_pipe();\nextern "C" void* PyModuleDef_Init(void*);\n'
            'static long s_d[10] = {0};\nextern "C" void* PyInit__p() { '
            "reg_pipe(); return PyModuleDef_Init(s_d); }\n"
        ),
    )
    o_pr = [
        (_compile_obj(cxx, s, b_pr / f"{s.stem}.o", opt="-O2"), [s])
        for s in (s_pr_p, s_pr_r, s_pr_b)
    ]
    assert (
        "cpp/prop.cpp"
        in build_native_graph(
            b_pr, r_pr, ninja_deps_text=_ninja_deps(o_pr, b_pr)
        ).dlopen_initializer_files
    )

    r_dh, b_dh = tmp_path / "r_dh", tmp_path / "b_dh"
    s_dh_d = _write_text(r_dh / "cpp/def.cpp", "int default_h(int x) { return x; }\n")
    s_dh_l = _write_text(r_dh / "cpp/leaf.cpp", "int alt_leaf(int x) { return x + 5; }\n")
    s_dh_s = _write_text(
        r_dh / "cpp/setter.cpp",
        (
            "int alt_leaf(int); extern int (*g_hk)(int); static int alt_h(int "
            "x) { return alt_leaf(x); } void set_h() { g_hk = &alt_h; }\n"
        ),
    )
    s_dh_p = _write_text(
        r_dh / "cpp/pep.cpp",
        'int default_h(int); int (*g_hk)(int) = &default_h;\nextern "C" '
        "void* PyModuleDef_Init(void*);\nstruct S { int s; void* v; };\n"
        "static int m_ex(void*) { return g_hk(1); }\nstatic S sl[] = {{2, "
        "reinterpret_cast<void*>(&m_ex)}, {0, nullptr}};\n"
        "struct MD { long a[8]; void* m; S* s; }; static MD md = {{0}, "
        'nullptr, sl};\nextern "C" void* PyInit__dh() { (void)g_hk(1); '
        "return PyModuleDef_Init(&md); }\n",
    )
    o_dh = [
        (_compile_obj(cxx, s, b_dh / f"{s.stem}.o", opt="-O2"), [s])
        for s in (s_dh_d, s_dh_l, s_dh_s, s_dh_p)
    ]
    rep_dh = b_dh / ".cmake/api/v1/reply"
    _write_codemodel_reply(
        b_dh,
        [
            _write_target_json(
                rep_dh,
                "dh::@1",
                "MODULE_LIBRARY",
                [f"cpp/{s.name}" for s in (s_dh_d, s_dh_l, s_dh_s, s_dh_p)],
                [*(f"{s.stem}.o" for s in (s_dh_d, s_dh_l, s_dh_s, s_dh_p)), "_dh.so"],
            )
        ],
        src_root=r_dh,
    )
    g_dh = build_native_graph(b_dh, r_dh, ninja_deps_text=_ninja_deps(o_dh, b_dh))
    assert (
        g_dh.incomplete_host_reason != ""
        or {"cpp/setter.cpp", "cpp/leaf.cpp"} <= g_dh.dlopen_initializer_files
    )

    # Cross-TU data table read + `execute_now(&boot_fn)` + `def_static` + external `PyModuleDef`
    r_at, b_at = tmp_path / "r_at", tmp_path / "b_at"
    s_at_t = _write_text(
        r_at / "cpp/arch_table.cpp", "extern const int g_arch_tbl[4] = {80, 90, 100, 120};\n"
    )
    s_at_b = _write_text(r_at / "cpp/boot.cpp", "int boot_fn() { return 7; }\n")
    s_at_r = _write_text(r_at / "cpp/runner.cpp", "int execute_now(int(*)()) { return 1; }\n")
    s_at_d = _write_text(r_at / "cpp/deferred.cpp", "int deferred_fn(int x) { return x; }\n")
    s_at_m = _write_text(
        r_at / "cpp/bindings.cpp",
        "namespace nanobind { void def_fn(const char*, int(*)(int)); void def_static(const char*, int); }\n"
        "extern const int g_arch_tbl[4]; int boot_fn(); int execute_now(int(*)()); int deferred_fn(int);\n"
        'extern "C" void* PyModuleDef_Init(void*);\nstruct S { int s; void* v; };\n'
        "static int m_ex(void*) { int r = execute_now(&boot_fn) + "
        'g_arch_tbl[0]; nanobind::def_static("c", r); nanobind::def_fn("op",'
        " &deferred_fn); return 0; }\n"
        "static S sl[] = {{2, reinterpret_cast<void*>(&m_ex)}, {0, "
        "nullptr}};\nstruct MD { long a[8]; void* m; S* s; }; static MD md "
        "= {{0}, nullptr, sl};\n"
        'extern "C" void* PyInit__at() { return PyModuleDef_Init(&md); }\n',
    )
    o_at = [
        (_compile_obj(cxx, s, b_at / f"{s.stem}.o", opt="-O2"), [s])
        for s in (s_at_t, s_at_b, s_at_r, s_at_d, s_at_m)
    ]
    rep_at = b_at / ".cmake/api/v1/reply"
    _write_codemodel_reply(
        b_at,
        [
            _write_target_json(
                rep_at,
                "at::@1",
                "MODULE_LIBRARY",
                [f"cpp/{s.name}" for s in (s_at_t, s_at_b, s_at_r, s_at_d, s_at_m)],
                [*(f"{s.stem}.o" for s in (s_at_t, s_at_b, s_at_r, s_at_d, s_at_m)), "_at.so"],
            )
        ],
        src_root=r_at,
    )
    g_at = build_native_graph(b_at, r_at, ninja_deps_text=_ninja_deps(o_at, b_at))
    assert {
        "cpp/arch_table.cpp",
        "cpp/boot.cpp",
        "cpp/runner.cpp",
        "cpp/bindings.cpp",
    } <= g_at.dlopen_initializer_files
    assert "cpp/deferred.cpp" not in g_at.dlopen_initializer_files

    # `std::vector<void*>`, `>8B` `g_hooks[2]`, `g_arch_tbl` + `PyModule_AddFunctions` / functor
    # `cpp_function` + virtual `exec(&boot_fn)`, `nanobind::def_prop_ro`
    r_vp, b_vp = tmp_path / "r_vp", tmp_path / "b_vp"
    s_vp_l = _write_text(r_vp / "cpp/leaf.cpp", "int vp_leaf(int x) { return x + 3; }\n")
    s_vp_d = _write_text(r_vp / "cpp/def.cpp", "#include <vector>\nstd::vector<void*> g_vp;\n")
    s_vp_s = _write_text(
        r_vp / "cpp/setter.cpp",
        (
            "#include <vector>\nint vp_leaf(int); extern std::vector<void*> "
            "g_vp; static int wrap(int x) { return vp_leaf(x); } void reg_vp() "
            "{ g_vp.push_back(reinterpret_cast<void*>(&wrap)); }\n"
        ),
    )
    s_vp_c = _write_text(
        r_vp / "cpp/cons.cpp",
        (
            "#include <vector>\nextern std::vector<void*> g_vp; int run_vp() { "
            "return g_vp.empty() ? 0 : "
            "reinterpret_cast<int(*)(int)>(g_vp[0])(3); } int g_v = run_vp();\n"
        ),
    )
    o_vp = [
        (_compile_obj(cxx, s, b_vp / f"{s.stem}.o", "-fno-plt", opt="-O2"), [s])
        for s in (s_vp_l, s_vp_d, s_vp_s, s_vp_c)
    ]
    assert (
        build_native_graph(
            b_vp, r_vp, ninja_deps_text=_ninja_deps(o_vp, b_vp)
        ).incomplete_host_reason
        != ""
    )

    r_hk2, b_hk2 = tmp_path / "r_hk2", tmp_path / "b_hk2"
    s_hk_d = _write_text(r_hk2 / "cpp/def.cpp", "int d_hk(int x) { return x; }\n")
    s_hk_l = _write_text(r_hk2 / "cpp/leaf.cpp", "int a_lf(int x) { return x + 9; }\n")
    s_hk_s = _write_text(
        r_hk2 / "cpp/setter.cpp",
        (
            "int a_lf(int); extern int (*g_hks[2])(int); static int a_hk(int x) "
            "{ return a_lf(x); } void set_hks() { g_hks[0] = &a_hk; }\n"
        ),
    )
    s_hk_p = _write_text(
        r_hk2 / "cpp/pep.cpp",
        (
            "int d_hk(int); int (*g_hks[2])(int) = {&d_hk, nullptr};\nextern "
            '"C" void* PyModuleDef_Init(void*); static long md_h[10] = {0};\n'
            'extern "C" void* PyInit__hk() { (void)g_hks[0](1); return '
            "PyModuleDef_Init(md_h); }\n"
        ),
    )
    o_hk2 = [
        (_compile_obj(cxx, s, b_hk2 / f"{s.stem}.o", opt="-O2"), [s])
        for s in (s_hk_d, s_hk_l, s_hk_s, s_hk_p)
    ]
    rep_hk2 = b_hk2 / ".cmake/api/v1/reply"
    _write_codemodel_reply(
        b_hk2,
        [
            _write_target_json(
                rep_hk2,
                "hk::@1",
                "MODULE_LIBRARY",
                [f"cpp/{s.name}" for s in (s_hk_d, s_hk_l, s_hk_s, s_hk_p)],
                [*(f"{s.stem}.o" for s in (s_hk_d, s_hk_l, s_hk_s, s_hk_p)), "_hk.so"],
            )
        ],
        src_root=r_hk2,
    )
    g_hk2 = build_native_graph(b_hk2, r_hk2, ninja_deps_text=_ninja_deps(o_hk2, b_hk2))
    assert (
        g_hk2.incomplete_host_reason != ""
        or {"cpp/setter.cpp", "cpp/leaf.cpp"} <= g_hk2.dlopen_initializer_files
    )

    r_af, b_af = tmp_path / "r_af", tmp_path / "b_af"
    s_af_t = _write_text(
        r_af / "cpp/arch_table.cpp", "extern const int g_arch_tbl[4] = {80, 90, 100, 120};\n"
    )
    s_af_b = _write_text(r_af / "cpp/boot.cpp", "int boot_fn() { return 7; }\n")
    s_af_d = _write_text(
        r_af / "cpp/deferred.cpp", "void* deferred_c(void*, void*) { return nullptr; }\n"
    )
    s_af_p = _write_text(r_af / "cpp/prop.cpp", "int nb_prop_impl() { return 3; }\n")
    s_af_r = _write_text(
        r_af / "cpp/nb_reg.cpp",
        (
            "namespace nanobind { void def_prop_ro(const char*, int(*)()); }\n"
            "int nb_prop_impl(); static int tr() { return nb_prop_impl(); } "
            'void reg_nb() { nanobind::def_prop_ro("p", &tr); }\n'
        ),
    )
    s_af_m = _write_text(
        r_af / "cpp/bindings.cpp",
        "struct F {}; namespace nanobind { void cpp_function(const char*, F); }\n"
        "struct Runner { virtual void exec(int(*)()) = 0; };\n"
        "extern const int g_arch_tbl[4]; int boot_fn(); void reg_nb(); void* deferred_c(void*, void*);\n"
        'extern "C" int PyModule_AddFunctions(void*, const void*); extern "C" void* PyModuleDef_Init(void*);\n'
        "struct MDef { const char* n; void* (*f)(void*, void*); int fl; const char* d; };\n"
        'static const MDef s_m[] = {{"op", &deferred_c, 1, nullptr}, {nullptr, nullptr, 0, nullptr}};\n'
        "struct S { int s; void* v; };\n"
        "static int m_ex(void* r) { if (r) "
        "static_cast<Runner*>(r)->exec(&boot_fn); int v = g_arch_tbl[0]; "
        'nanobind::cpp_function("f", F{}); return PyModule_AddFunctions(r, '
        "s_m) + v; }\n"
        "static S sl[] = {{2, reinterpret_cast<void*>(&m_ex)}, {0, "
        "nullptr}}; struct MD { long a[8]; void* m; S* s; }; static MD md = "
        "{{0}, nullptr, sl};\n"
        'extern "C" void* PyInit__af() { reg_nb(); return PyModuleDef_Init(&md); }\n',
    )
    tus_af = (s_af_t, s_af_b, s_af_d, s_af_p, s_af_r, s_af_m)
    o_af = [(_compile_obj(cxx, s, b_af / f"{s.stem}.o", opt="-O2"), [s]) for s in tus_af]
    rep_af = b_af / ".cmake/api/v1/reply"
    _write_codemodel_reply(
        b_af,
        [
            _write_target_json(
                rep_af,
                "af::@1",
                "MODULE_LIBRARY",
                [f"cpp/{s.name}" for s in tus_af],
                [*(f"{s.stem}.o" for s in tus_af), "_af.so"],
            )
        ],
        src_root=r_af,
    )
    g_af = build_native_graph(b_af, r_af, ninja_deps_text=_ninja_deps(o_af, b_af))
    assert {
        "cpp/arch_table.cpp",
        "cpp/boot.cpp",
        "cpp/prop.cpp",
        "cpp/nb_reg.cpp",
        "cpp/bindings.cpp",
    } <= g_af.dlopen_initializer_files
    assert "cpp/deferred.cpp" not in g_af.dlopen_initializer_files

    # `initializer_list` `vector<string>` / `vector<uint32_t*>` / `list<int>` /
    # `filesystem::path` clean; `call_once`/`thread_local` in `mod_exec`; `property_install`;
    # cross-`.so` `g_hk` withholds
    o_vs = _compile_obj(
        cxx,
        _write_text(
            tmp_path / "vs.cpp",
            "#include <cstdint>\n#include <filesystem>\n#include <list>\n"
            "#include <optional>\n#include <regex>\n#include <sstream>\n"
            "#include <string>\n#include <unordered_map>\n#include <vector>\n"
            'std::vector<std::string> g_vs = {"a", "b"};\nstd::unordered_map<std::string, int> g_um = {{"k", 1}};\n'
            'inline std::vector<uint32_t*> synclog_buf_list;\nstd::vector<const char*> g_vc = {"x", "y"};\n'
            'std::list<int> g_li = {1, 2, 3};\nstd::filesystem::path g_fp = "/tmp/foo";\nstd::regex g_re("abc+");\n'
            'std::optional<std::string> g_opt = "opt";\nstd::ostringstream g_oss;\n',
        ),
        tmp_path / "vs.o",
        "-fno-plt",
        opt="-O2",
    )
    assert not parse_elf_bytes(o_vs.read_bytes(), "vs.o").has_unresolved_init_indirect

    r_tl, b_tl = tmp_path / "r_tl", tmp_path / "b_tl"
    s_tl_e = _write_text(
        r_tl / "cpp/exc.cpp",
        (
            'extern "C" int backtrace(void**, int); extern "C" int '
            "cuMulticastCreate(void*, const void*);\nint dump_bt() { void* "
            "b[4]; return backtrace(b, 4) + cuMulticastCreate(nullptr, "
            "nullptr); }\n"
        ),
    )
    s_tl_c = _write_text(
        r_tl / "cpp/cuda_arch.cpp",
        (
            '#include <string>\nextern "C" int cudaDeviceGetAttribute(int*, int,'
            ' int); int dump_bt();\nthread_local std::string g_tls = "t";\nint '
            "get_tls() { return static_cast<int>(g_tls.size()); }\nint "
            "check_arch() { int v = 0; return cudaDeviceGetAttribute(&v, 75, 0) "
            "? dump_bt() : v; }\n"
        ),
    )
    s_tl_m = _write_text(
        r_tl / "cpp/tl.cpp",
        "#include <cstdlib>\n#include <string>\n"
        "namespace nanobind { namespace detail { void nb_func_new(const "
        "void*); static int nb_tramp() { return 0; } } void "
        "def_prop_ro(const char*, int(*)()); }\n"
        'int check_arch(); int get_tls(); extern "C" void* PyModuleDef_Init(void*);\n'
        "static int p_get() { return 1; }\nstruct S { int s; void* v; };\n"
        'static int m_ex(void* sc) { (void)std::getenv("TLLM_X"); '
        'nanobind::def_prop_ro("p", &p_get); const void* d1[3] = {sc, '
        "reinterpret_cast<const void*>(&check_arch), reinterpret_cast<const "
        "void*>(&nanobind::detail::nb_tramp)}; "
        "nanobind::detail::nb_func_new(d1); return get_tls(); }\n"
        "static S sl[] = {{2, reinterpret_cast<void*>(&m_ex)}, {0, "
        "nullptr}}; struct MD { long a[8]; void* m; S* s; }; static MD md = "
        "{{0}, nullptr, sl};\n"
        'extern "C" void* PyInit__tl() { return PyModuleDef_Init(&md); }\n',
    )
    tus_tl = (s_tl_e, s_tl_c, s_tl_m)
    o_tl = {
        s.stem: _compile_obj(cxx, s, b_tl / f"{s.stem}.o", "-ffunction-sections", opt="-O2")
        for s in tus_tl
    }
    rep_tl = b_tl / ".cmake/api/v1/reply"
    _write_codemodel_reply(
        b_tl,
        [
            _write_target_json(
                rep_tl,
                "tllm::@1",
                "SHARED_LIBRARY",
                ["cpp/exc.cpp", "cpp/cuda_arch.cpp"],
                ["exc.o", "cuda_arch.o", "libtllm.so"],
            ),
            _write_target_json(
                rep_tl, "tl::@2", "MODULE_LIBRARY", ["cpp/tl.cpp"], ["tl.o", "_tl.so"], ["tllm::@1"]
            ),
        ],
        src_root=r_tl,
    )
    g_tl = build_native_graph(
        b_tl, r_tl, ninja_deps_text=_ninja_deps([(o_tl[s.stem], [s]) for s in tus_tl], b_tl)
    )
    assert (
        g_tl.incomplete_host_reason == ""
        and {"cpp/cuda_arch.cpp", "cpp/tl.cpp"} <= g_tl.dlopen_initializer_files
    )
    assert "cpp/exc.cpp" not in g_tl.dlopen_initializer_files

    r_mx, b_mx = tmp_path / "r_mx", tmp_path / "b_mx"
    s_mx_c = _write_text(
        r_mx / "cpp/mtx.cpp",
        "#include <mutex>\nstd::mutex g_mtx;\nint lock_it() { std::lock_guard<std::mutex> lk(g_mtx); return 1; }\n",
    )
    s_mx_u = _write_text(r_mx / "cpp/unrel.cpp", "int unrel_op() { return 2; }\n")
    s_mx_m = _write_text(
        r_mx / "cpp/m.cpp",
        (
            'int lock_it(); extern "C" void* PyModuleDef_Init(void*);\nstruct S '
            "{ int s; void* v; }; static int ex(void*) { return lock_it(); }\n"
            "static S sl[] = {{2, reinterpret_cast<void*>(&ex)}, {0, nullptr}}; "
            "struct MD { long a[8]; void* m; S* s; }; static MD md = {{0}, "
            'nullptr, sl};\nextern "C" void* PyInit__mx() { return '
            "PyModuleDef_Init(&md); }\n"
        ),
    )
    tus_mx = (s_mx_c, s_mx_u, s_mx_m)
    o_mx = {s.stem: _compile_obj(cxx, s, b_mx / f"{s.stem}.o", opt="-O2") for s in tus_mx}
    rep_mx = b_mx / ".cmake/api/v1/reply"
    _write_codemodel_reply(
        b_mx,
        [
            _write_target_json(
                rep_mx,
                "t::@1",
                "SHARED_LIBRARY",
                ["cpp/mtx.cpp", "cpp/unrel.cpp"],
                ["mtx.o", "unrel.o", "libt.so"],
            ),
            _write_target_json(
                rep_mx, "m::@2", "MODULE_LIBRARY", ["cpp/m.cpp"], ["m.o", "_mx.so"], ["t::@1"]
            ),
        ],
        src_root=r_mx,
    )
    g_mx = build_native_graph(
        b_mx, r_mx, ninja_deps_text=_ninja_deps([(o_mx[s.stem], [s]) for s in tus_mx], b_mx)
    )
    assert (
        g_mx.incomplete_host_reason == ""
        and {"cpp/mtx.cpp", "cpp/unrel.cpp", "cpp/m.cpp"} <= g_mx.dlopen_initializer_files
    )

    # Dual-use function (`call_once` / `run_two` / `extern "C"` + `nb_func_new`) and mutex-guarded `.bss` `g_hook`
    for tag_du, call_du in (
        ("co", "static std::once_flag of; std::call_once(of, &boot_dual); return 0;"),
        ("r2", "return run_two(&other_fn, &boot_dual);"),
        ("rc", "return run_c(&boot_dual);"),
        (
            "dc",
            'int a = boot_dual(); PyObject_SetAttrString(p, "A", reinterpret_cast<void*>(a)); return 0;',
        ),
        ("vc", "return p ? static_cast<Runner*>(p)->exec(&boot_dual) : 0;"),
        (
            "vn",
            "if (p) static_cast<Runner*>(p)->exec(&boot_dual); nanobind::detail::nb_func_new(p); return 0;",
        ),
    ):
        r_du, b_du = tmp_path / f"r_du_{tag_du}", tmp_path / f"b_du_{tag_du}"
        s_du_b = _write_text(r_du / "cpp/boot_dual.cpp", "int boot_dual() { return 5; }\n")
        s_du_o = _write_text(r_du / "cpp/other.cpp", "int other_fn() { return 2; }\n")
        s_du_r = _write_text(
            r_du / "cpp/run_dual.cpp",
            'int run_two(int(*)(), int(*)()) { return 1; }\nextern "C" int run_c(int(*)()) { return 1; }\n',
        )
        s_du_m = _write_text(
            r_du / "cpp/du.cpp",
            "#include <mutex>\nstruct Runner { virtual int exec(int(*)()); };\n"
            "namespace nanobind { namespace detail { void nb_func_new(const "
            "void*); } void def_fn(const char*, int(*)()); void "
            "def_static(const char*, int); }\n"
            "int boot_dual(); int other_fn(); int run_two(int(*)(), int(*)()); "
            'extern "C" int run_c(int(*)()); extern "C" int '
            'PyObject_SetAttrString(void*, const char*, void*); extern "C" '
            "void* PyModuleDef_Init(void*);\n"
            "struct S { int s; void* v; }; "
            f'static int m_ex(void* p) {{ (void)p; nanobind::def_fn("b", &boot_dual); {call_du} }}\n'
            "static S sl[] = {{2, reinterpret_cast<void*>(&m_ex)}, {0, "
            "nullptr}}; struct MD { long a[8]; void* m; S* s; }; static MD md = "
            "{{0}, nullptr, sl};\n"
            'extern "C" void* PyInit__du() { return PyModuleDef_Init(&md); }\n',
        )
        tus_du = (s_du_b, s_du_o, s_du_r, s_du_m)
        for flg_du in ((), ("-fno-plt",)):
            b_sub = b_du / ("noplt" if flg_du else "plt")
            o_du = [
                (
                    _compile_obj(
                        cxx, s, b_sub / f"{s.stem}.o", *flg_du, "-ffunction-sections", opt="-O2"
                    ),
                    [s],
                )
                for s in tus_du
            ]
            rep_du = b_sub / ".cmake/api/v1/reply"
            _write_codemodel_reply(
                b_sub,
                [
                    _write_target_json(
                        rep_du,
                        "du::@1",
                        "MODULE_LIBRARY",
                        [f"cpp/{s.name}" for s in tus_du],
                        [*(f"{s.stem}.o" for s in tus_du), "_du.so"],
                    )
                ],
                src_root=r_du,
            )
            g_du = build_native_graph(b_sub, r_du, ninja_deps_text=_ninja_deps(o_du, b_sub))
            assert (
                g_du.incomplete_host_reason != ""
                or "cpp/boot_dual.cpp" in g_du.dlopen_initializer_files
            )

    o_mh = _compile_obj(
        cxx,
        _write_text(
            tmp_path / "mh.cpp",
            "#include <mutex>\nstd::mutex g_mu; int (*g_hk)(int) = nullptr;\n"
            "struct HookState { std::mutex mu; int (*hk)(int) = nullptr; } g_st;\n"
            "int (*g_hk5[5])(int) = {};\nstruct MBox { std::mutex m_; int "
            "call5(int x) { int (*f)(int); { std::lock_guard<std::mutex> "
            "lk(m_); f = g_hk5[0]; } return f ? f(x) : 0; } };\n"
            "int invoke_st(int x) { int (*f)(int); { "
            "std::lock_guard<std::mutex> lk(g_st.mu); f = g_st.hk; } return f ? "
            "f(x) : 0; }\n"
            "int invoke_box(MBox* b, int x) { return b->call5(x); }\n"
            "int invoke_hk(int x) { int (*f)(int); { "
            "std::lock_guard<std::mutex> lk(g_mu); f = g_hk; } return f ? f(x) "
            ": 0; }\n",
        ),
        tmp_path / "mh.o",
        "-fno-plt",
        opt="-O2",
    )
    f_mh = parse_elf_bytes(o_mh.read_bytes(), "mh.o")
    assert {
        "_Z9invoke_hki",
        "__wptr__:g_hk",
        "_Z9invoke_sti",
        "__wptr__:g_st",
        "__wptr__:g_hk5",
    } <= f_mh.unresolved_indirect_syms

    r_pdl, b_pdl = tmp_path / "r_pdl", tmp_path / "b_pdl"
    s_pdl = _write_text(
        r_pdl / "cpp/pdl.cpp",
        '#include <cstdlib>\nextern "C" void* dlsym(void*, const char*); extern "C" void* PyModuleDef_Init(void*);\n'
        "struct S { int s; void* v; }; static int m_ex(void*) { auto f = "
        'reinterpret_cast<int(*)()>(dlsym(nullptr, std::getenv("SYM"))); '
        "return f ? f() : 0; }\n"
        "static S sl[] = {{2, reinterpret_cast<void*>(&m_ex)}, {0, "
        "nullptr}}; struct MD { long a[8]; void* m; S* s; }; static MD md = "
        "{{0}, nullptr, sl};\n"
        'extern "C" void* PyInit__pdl() { return PyModuleDef_Init(&md); }\n',
    )
    o_pdl = _compile_obj(cxx, s_pdl, b_pdl / "pdl.o", opt="-O2")
    rep_pdl = b_pdl / ".cmake/api/v1/reply"
    _write_codemodel_reply(
        b_pdl,
        [
            _write_target_json(
                rep_pdl, "pdl::@1", "MODULE_LIBRARY", ["cpp/pdl.cpp"], ["pdl.o", "_pdl.so"]
            )
        ],
        src_root=r_pdl,
    )
    assert (
        build_native_graph(
            b_pdl, r_pdl, ninja_deps_text=_ninja_deps([(o_pdl, [s_pdl])], b_pdl)
        ).incomplete_host_reason
        != ""
    )

    r_pi, b_pi = tmp_path / "r_pi", tmp_path / "b_pi"
    s_pi_p1 = _write_text(
        r_pi / "cpp/p1.cpp", 'extern "C" int __custom_prop_getter() { return 1; }\n'
    )
    s_pi_p2 = _write_text(r_pi / "cpp/p2.cpp", "int nb_prop_impl1() { return 2; }\n")
    s_pi_d = _write_text(r_pi / "cpp/def.cpp", "int def_op(int x) { return x; }\n")
    s_pi_b = _write_text(
        r_pi / "cpp/b.cpp",
        "namespace nanobind { void* cpp_function(int(*)()); void "
        "def_fn(const char*, int(*)(int)); namespace detail { void "
        "property_install(const char*, void*); } void def_prop_ro(const "
        "char*, int(*)()); }\n"
        'extern "C" int __custom_prop_getter(); int nb_prop_impl1(); int '
        'def_op(int); extern "C" void* PyModuleDef_Init(void*);\n'
        "struct S { int s; void* v; }; static int m_ex(void*) { "
        'nanobind::detail::property_install("p2", '
        "nanobind::cpp_function(&nb_prop_impl1)); "
        'nanobind::def_prop_ro("p1", &__custom_prop_getter); '
        'nanobind::def_fn("op", &def_op); return 0; }\n'
        "static S sl[] = {{2, reinterpret_cast<void*>(&m_ex)}, {0, "
        "nullptr}}; struct MD { long a[8]; void* m; S* s; }; static MD md = "
        "{{0}, nullptr, sl};\n"
        'extern "C" void* PyInit__pi() { return PyModuleDef_Init(&md); }\n',
    )
    tus_pi = (s_pi_p1, s_pi_p2, s_pi_d, s_pi_b)
    o_pi = [(_compile_obj(cxx, s, b_pi / f"{s.stem}.o", opt="-O2"), [s]) for s in tus_pi]
    rep_pi = b_pi / ".cmake/api/v1/reply"
    _write_codemodel_reply(
        b_pi,
        [
            _write_target_json(
                rep_pi,
                "pi::@1",
                "MODULE_LIBRARY",
                [f"cpp/{s.name}" for s in tus_pi],
                [*(f"{s.stem}.o" for s in tus_pi), "_pi.so"],
            )
        ],
        src_root=r_pi,
    )
    g_pi = build_native_graph(b_pi, r_pi, ninja_deps_text=_ninja_deps(o_pi, b_pi))
    assert {"cpp/p1.cpp", "cpp/p2.cpp", "cpp/b.cpp"} <= g_pi.dlopen_initializer_files
    assert "cpp/def.cpp" not in g_pi.dlopen_initializer_files

    r_xso, b_xso = tmp_path / "r_xso", tmp_path / "b_xso"
    for fn_nm in ("def.cpp", "leaf.cpp", "setter.cpp", "pep.cpp"):
        _write_text(r_xso / f"cpp/{fn_nm}", (r_dh / f"cpp/{fn_nm}").read_text("utf-8"))
    o_xso = {
        nm: _compile_obj(cxx, r_xso / f"cpp/{nm}.cpp", b_xso / f"{nm}.o", opt="-O2")
        for nm in ("def", "leaf", "setter", "pep")
    }
    rep_xso = b_xso / ".cmake/api/v1/reply"
    _write_codemodel_reply(
        b_xso,
        [
            _write_target_json(
                rep_xso,
                "bk::@1",
                "SHARED_LIBRARY",
                ["cpp/def.cpp", "cpp/leaf.cpp", "cpp/setter.cpp"],
                ["def.o", "leaf.o", "setter.o", "libbackend.so"],
            ),
            _write_target_json(
                rep_xso, "dh::@2", "MODULE_LIBRARY", ["cpp/pep.cpp"], ["pep.o", "_dh.so"]
            ),
        ],
        src_root=r_xso,
    )
    assert (
        build_native_graph(
            b_xso,
            r_xso,
            ninja_deps_text=_ninja_deps(
                [(o_xso[k], [r_xso / f"cpp/{k}.cpp"]) for k in ("def", "leaf", "setter", "pep")],
                b_xso,
            ),
        ).incomplete_host_reason
        != ""
    )

    # Cross-TU external `PyModuleDef` (`a.cpp -> b.cpp`) calling `dlsym` / `g_hk` / unresolved
    # `extern "C"` must withhold
    for tag_xt, body_xt in (
        (
            "dl",
            (
                'extern "C" void* dlsym(void*, const char*); static int ex(void*) { '
                'auto f = reinterpret_cast<int(*)()>(dlsym(nullptr, "x")); return f '
                "? f() : 0; }"
            ),
        ),
        (
            "uc",
            'extern "C" int custom_plugin_boot(); static int ex(void*) { return custom_plugin_boot(); }',
        ),
        ("hk", "extern int (*g_hk)(int); static int ex(void*) { return g_hk(1); }"),
    ):
        r_xt, b_xt = tmp_path / f"r_xt_{tag_xt}", tmp_path / f"b_xt_{tag_xt}"
        s_xt_d = _write_text(
            r_xt / "cpp/def.cpp", "int d_f(int x) { return x; }\nint (*g_hk)(int) = &d_f;\n"
        )
        s_xt_s = _write_text(
            r_xt / "cpp/setter.cpp",
            "extern int (*g_hk)(int); static int a_f(int x) { return x + 1; } void set_f() { g_hk = &a_f; }\n",
        )
        s_xt_b = _write_text(
            r_xt / "cpp/b.cpp",
            (
                f"{body_xt}\nstruct S {{ int s; void* v; }}; static S sl[] = {{{{2, "
                f"reinterpret_cast<void*>(&ex)}}, {{0, nullptr}}}};\nstruct MD "
                f"{{ long a[8]; void* m; S* s; }}; extern const MD g_md = {{{{0}}, "
                f"nullptr, sl}};\n"
            ),
        )
        s_xt_a = _write_text(
            r_xt / "cpp/a.cpp",
            (
                'struct MD; extern const MD g_md; extern "C" void* '
                'PyModuleDef_Init(const void*);\nextern "C" void* PyInit__xt() { '
                "return PyModuleDef_Init(&g_md); }\n"
            ),
        )
        tus_xt = (s_xt_d, s_xt_s, s_xt_b, s_xt_a)
        o_xt = {s.stem: _compile_obj(cxx, s, b_xt / f"{s.stem}.o", opt="-O2") for s in tus_xt}
        rep_xt = b_xt / ".cmake/api/v1/reply"
        _write_codemodel_reply(
            b_xt,
            [
                _write_target_json(
                    rep_xt,
                    "bk::@1",
                    "SHARED_LIBRARY",
                    ["cpp/def.cpp", "cpp/setter.cpp"],
                    ["def.o", "setter.o", "libbk.so"],
                ),
                _write_target_json(
                    rep_xt,
                    "xt::@2",
                    "MODULE_LIBRARY",
                    ["cpp/a.cpp", "cpp/b.cpp"],
                    ["a.o", "b.o", "_xt.so"],
                ),
            ],
            src_root=r_xt,
        )
        assert (
            build_native_graph(
                b_xt, r_xt, ninja_deps_text=_ninja_deps([(o_xt[s.stem], [s]) for s in tus_xt], b_xt)
            ).incomplete_host_reason
            != ""
        )

    # Same-TU polymorphic `Derived::boot()`, submodule `s_boot_tbl[]`, `PyTrt_Module`, same-TU
    # `PyCapsule_Import`, and `PyInit`+`mod_exec` dual-use callback
    r_vt, b_vt = tmp_path / "r_vt", tmp_path / "b_vt"
    s_vt_b = _write_text(r_vt / "cpp/boot.cpp", "int boot_init_work() { return 11; }\n")
    s_vt_r = _write_text(
        r_vt / "cpp/runner.cpp",
        (
            "struct Base { virtual ~Base() = default; virtual int boot() = 0; "
            "};\nstruct Entry { const char* n; int(*f)(); };\nint "
            "run_boot(Base* b) { return b->boot(); }\nint run_entries(const "
            "Entry* e) { return e->f(); }\n"
        ),
    )
    s_vt_d = _write_text(r_vt / "cpp/def.cpp", "int deferred_op(int x) { return x; }\n")
    s_vt_s = _write_text(
        r_vt / "cpp/sub.cpp",
        (
            "namespace nanobind { void def_fn(const char*, int(*)(int)); }\n"
            "struct Entry { const char* n; int(*f)(); }; int boot_init_work(); "
            "int deferred_op(int); int run_entries(const Entry*);\nstatic const "
            'Entry s_tbl[] = {{"b", &boot_init_work}, {nullptr, nullptr}};\n'
            'void reg_sub() { (void)run_entries(s_tbl); nanobind::def_fn("op", '
            "&deferred_op); }\n"
        ),
    )
    s_vt_m = _write_text(
        r_vt / "cpp/m.cpp",
        "namespace nanobind { void def_fn(const char*, int(*)(int)); }\n"
        "struct Base { virtual ~Base() = default; virtual int boot() = 0; };\n"
        "int boot_init_work(); int deferred_op(int); int run_boot(Base*); "
        'void reg_sub(); extern "C" void* PyModuleDef_Init(void*);\n'
        "namespace { struct Derived : Base { int boot() override { return boot_init_work(); } }; }\n"
        "struct S { int s; void* v; }; static int ex(void*) { Derived d; "
        'nanobind::def_fn("op", &deferred_op); return run_boot(&d); }\n'
        "static const S sl[] = {{2, reinterpret_cast<void*>(&ex)}, {0, "
        "nullptr}}; struct MD { long a[8]; void* m; const S* s; }; static "
        "MD PyTrt_Mod = {{0}, nullptr, sl};\n"
        'extern "C" void* PyInit__vt() { return PyModuleDef_Init(&PyTrt_Mod); }\n',
    )
    tus_vt = (s_vt_b, s_vt_r, s_vt_d, s_vt_s, s_vt_m)
    o_vt = [
        (_compile_obj(cxx, s, b_vt / f"{s.stem}.o", "-ffunction-sections", opt="-O2"), [s])
        for s in tus_vt
    ]
    rep_vt = b_vt / ".cmake/api/v1/reply"
    _write_codemodel_reply(
        b_vt,
        [
            _write_target_json(
                rep_vt,
                "vt::@1",
                "MODULE_LIBRARY",
                [f"cpp/{s.name}" for s in tus_vt],
                [*(f"{s.stem}.o" for s in tus_vt), "_vt.so"],
            )
        ],
        src_root=r_vt,
    )
    g_vt = build_native_graph(b_vt, r_vt, ninja_deps_text=_ninja_deps(o_vt, b_vt))
    assert {
        "cpp/boot.cpp",
        "cpp/runner.cpp",
        "cpp/m.cpp",
    } <= g_vt.dlopen_initializer_files and "cpp/def.cpp" not in g_vt.dlopen_initializer_files
    s_vt_m2 = _write_text(
        r_vt / "cpp/m.cpp",
        (
            'void reg_sub(); extern "C" void* PyModuleDef_Init(void*); static '
            'long md2[10] = {0};\nextern "C" void* PyInit__vt() { reg_sub(); '
            "return PyModuleDef_Init(md2); }\n"
        ),
    )
    o_vt2 = [
        *o_vt[:-1],
        (_compile_obj(cxx, s_vt_m2, b_vt / "m.o", "-ffunction-sections", opt="-O2"), [s_vt_m2]),
    ]
    assert {"cpp/boot.cpp", "cpp/sub.cpp"} <= build_native_graph(
        b_vt, r_vt, ninja_deps_text=_ninja_deps(o_vt2, b_vt)
    ).dlopen_initializer_files

    r_py, b_py = tmp_path / "r_py", tmp_path / "b_py"
    s_py_l = _write_text(r_py / "cpp/dual.cpp", "int dual_fn() { return 3; }\n")
    s_py_r = _write_text(r_py / "cpp/run.cpp", "int exec_now(int(*)()) { return 1; }\n")
    s_py_d = _write_text(
        r_py / "cpp/desc.cpp",
        (
            "#include <cstdlib>\nnamespace nanobind { void def_fn(const char*, "
            "int(*)()); }\nint dual_fn(); __attribute__((noinline)) static int "
            "hlp_s() { return dual_fn(); }\nvoid reg_sub_h() { (void)hlp_s(); "
            '(void)std::getenv("X"); nanobind::def_fn("d", &dual_fn); }\nstatic '
            'int ex(void*) { nanobind::def_fn("d", &dual_fn); return 0; }\n'
            "struct S { int s; void* v; }; static S sl[] = {{2, "
            "reinterpret_cast<void*>(&ex)}, {0, nullptr}};\nstruct MD { long "
            "a[8]; void* m; S* s; }; extern const MD PyTrt_Ext = {{0}, nullptr, "
            "sl};\n"
        ),
    )
    s_py_i = _write_text(
        r_py / "cpp/init.cpp",
        (
            "struct MD; extern const MD PyTrt_Ext; int dual_fn(); void "
            'reg_sub_h(); extern "C" void* PyModuleDef_Init(const void*);\n'
            "__attribute__((noinline)) static int boot_hlp() { return "
            "dual_fn(); }\nstruct S { int s; void* v; }; static int "
            "loc_ex(void*) { return 0; }\nstatic S lsl[] = {{2, "
            "reinterpret_cast<void*>(&loc_ex)}, {0, nullptr}}; struct LMD { "
            "long a[8]; void* m; S* s; }; static LMD s_lmd = {{0}, nullptr, "
            'lsl};\nextern "C" void* PyInit__py() { (void)boot_hlp(); '
            "reg_sub_h(); (void)PyModuleDef_Init(&s_lmd); return "
            "PyModuleDef_Init(&PyTrt_Ext); }\n"
        ),
    )
    tus_py = (s_py_l, s_py_r, s_py_d, s_py_i)
    o_py = [
        (_compile_obj(cxx, s, b_py / f"{s.stem}.o", "-ffunction-sections", opt="-O2"), [s])
        for s in tus_py
    ]
    rep_py = b_py / ".cmake/api/v1/reply"
    _write_codemodel_reply(
        b_py,
        [
            _write_target_json(
                rep_py,
                "py::@1",
                "MODULE_LIBRARY",
                [f"cpp/{s.name}" for s in tus_py],
                [*(f"{s.stem}.o" for s in tus_py), "_py.so"],
            )
        ],
        src_root=r_py,
    )
    g_py2 = build_native_graph(b_py, r_py, ninja_deps_text=_ninja_deps(o_py, b_py))
    assert {"cpp/dual.cpp", "cpp/desc.cpp", "cpp/init.cpp"} <= g_py2.dlopen_initializer_files

    r_cp, b_cp = tmp_path / "r_cp", tmp_path / "b_cp"
    s_cp = _write_text(
        r_cp / "cpp/cap.cpp",
        (
            "struct B { virtual ~B() = default; virtual int f() { return 0; } "
            "}; namespace { struct D : B { int f() override { return 1; } }; }\n"
            'extern "C" void* PyCapsule_Import(const char*, int); extern "C" '
            "void* PyModuleDef_Init(const void*);\nstruct S { int s; void* v; "
            "}; static int ex(void*) { D d; auto p = "
            'reinterpret_cast<int(*)()>(PyCapsule_Import("p._C", 0)); return '
            "d.f() + (p ? p() : 0); }\nstatic const S sl[] = {{2, "
            "reinterpret_cast<void*>(&ex)}, {0, nullptr}}; struct MD { long "
            "a[8]; void* m; const S* s; }; MD PyTrt_Cap = {{0}, nullptr, sl};\n"
            'extern "C" void* PyInit__cap() { return '
            "PyModuleDef_Init(&PyTrt_Cap); }\n"
        ),
    )
    o_cp = _compile_obj(cxx, s_cp, b_cp / "cap.o", opt="-O2")
    rep_cp = b_cp / ".cmake/api/v1/reply"
    _write_codemodel_reply(
        b_cp,
        [
            _write_target_json(
                rep_cp, "cp::@1", "MODULE_LIBRARY", ["cpp/cap.cpp"], ["cap.o", "_cap.so"]
            )
        ],
        src_root=r_cp,
    )
    assert (
        build_native_graph(
            b_cp, r_cp, ninja_deps_text=_ninja_deps([(o_cp, [s_cp])], b_cp)
        ).incomplete_host_reason
        != ""
    )

    # Production patterns: static `shared_ptr` (`virtualMemory.cpp`), coarsened `.so` with
    # `dlsym` in sibling `.o`, `nanobind::detail` lambda trampoline (`PyCapsule_GetPointer` +
    # `def_prop_ro`), and same-TU `s_tbl[]`
    r_pr, b_pr = tmp_path / "r_pr", tmp_path / "b_pr"
    s_pr_vm = _write_text(
        r_pr / "cpp/vmem.cpp",
        (
            "#include <memory>\nstruct Cfg { int x = 1; } g_bg;\nstatic "
            "std::shared_ptr<Cfg> s_conf{std::shared_ptr<Cfg>{}, &g_bg};\n"
            "std::shared_ptr<Cfg> get_c() { return s_conf; }\nvoid "
            "set_c(std::shared_ptr<Cfg> c) { s_conf = c; }\n"
        ),
    )
    s_pr_dl = _write_text(
        r_pr / "cpp/drv.cpp",
        'extern "C" void* dlsym(void*, const char*); void* get_cu() { return dlsym(nullptr, "cuInit"); }\n',
    )
    s_pr_pf = _write_text(
        r_pr / "cpp/prof.cpp",
        (
            "#include <string>\n#include <vector>\nvoid init_prof() { static "
            'std::vector<std::string> s_sel = {"a"}; (void)s_sel.size(); }\n'
        ),
    )
    s_pr_op = _write_text(
        r_pr / "cpp/op.cpp", "int deferred_lam_op(long x) { return static_cast<int>(x); }\n"
    )
    s_pr_bt = _write_text(
        r_pr / "cpp/boot.cpp",
        (
            "struct Entry { virtual ~Entry() = default; virtual int f() const = "
            "0; };\nint boot_tbl_fn() { return 5; }\nint run_e(const Entry* e) "
            "{ return e->f(); }\n"
        ),
    )
    s_pr_sb = _write_text(
        r_pr / "cpp/sub_nb.cpp",
        'extern "C" void* PyCapsule_GetPointer(void*, const char*); extern "C" void* PyLong_AsVoidPtr(void*);\n'
        "int deferred_lam_op(long); int boot_tbl_fn();\n"
        "namespace nanobind { namespace detail { void nb_func_new(const "
        "void*); template<class F> static int tramp(void* p) { return "
        "(*reinterpret_cast<F*>(p))(p); } } "
        "template<class F> void def_lam(const char*, F) { const void* d[2] "
        "= {nullptr, reinterpret_cast<const void*>(&detail::tramp<F>)}; "
        "detail::nb_func_new(d); } "
        "void def_prop_ro(const char*, int(*)()); }\n"
        'void init_sub_nb() { nanobind::def_prop_ro("p", &boot_tbl_fn); '
        'nanobind::def_lam("op", [](void* o) { auto p = '
        'PyCapsule_GetPointer(o, "c"); auto v = '
        "reinterpret_cast<long>(PyLong_AsVoidPtr(p)); return "
        "deferred_lam_op(v); }); }\n",
    )
    s_pr_m = _write_text(
        r_pr / "cpp/main_nb.cpp",
        "struct Entry { virtual ~Entry() = default; virtual int f() const = "
        "0; }; int boot_tbl_fn(); int run_e(const Entry*); void "
        'init_prof(); void init_sub_nb(); extern "C" void* '
        "PyModuleDef_Init(void*);\n"
        "namespace { struct ImplE : Entry { int f() const override { return boot_tbl_fn(); } }; }\n"
        "struct S { int s; void* v; }; static int ex(void*) { init_prof(); "
        "init_sub_nb(); ImplE ie; return run_e(&ie); }\n"
        "static const S sl[] = {{2, reinterpret_cast<void*>(&ex)}, {0, "
        "nullptr}}; struct MD { long a[8]; void* m; const S* s; }; static "
        "MD md = {{0}, nullptr, sl};\n"
        'extern "C" void* PyInit__pr() { return PyModuleDef_Init(&md); }\n',
    )
    tus_pr = (s_pr_vm, s_pr_dl, s_pr_pf, s_pr_op, s_pr_bt, s_pr_sb, s_pr_m)
    o_pr = [
        (_compile_obj(cxx, s, b_pr / f"{s.stem}.o", "-ffunction-sections", opt="-O2"), [s])
        for s in tus_pr
    ]
    rep_pr = b_pr / ".cmake/api/v1/reply"
    _write_codemodel_reply(
        b_pr,
        [
            _write_target_json(
                rep_pr,
                "t::@1",
                "SHARED_LIBRARY",
                ["cpp/vmem.cpp", "cpp/drv.cpp", "cpp/prof.cpp", "cpp/op.cpp", "cpp/boot.cpp"],
                ["vmem.o", "drv.o", "prof.o", "op.o", "boot.o", "libt.so"],
            ),
            _write_target_json(
                rep_pr,
                "m::@2",
                "MODULE_LIBRARY",
                ["cpp/sub_nb.cpp", "cpp/main_nb.cpp"],
                ["sub_nb.o", "main_nb.o", "_pr.so"],
                ["t::@1"],
            ),
        ],
        src_root=r_pr,
    )
    g_pr = build_native_graph(b_pr, r_pr, ninja_deps_text=_ninja_deps(o_pr, b_pr))
    assert g_pr.incomplete_host_reason == ""
    assert {
        "cpp/boot.cpp",
        "cpp/prof.cpp",
        "cpp/sub_nb.cpp",
        "cpp/main_nb.cpp",
    } <= g_pr.dlopen_initializer_files
    s_pr_m2 = _write_text(
        r_pr / "cpp/main_nb.cpp",
        "struct Entry { virtual ~Entry() = default; virtual int f() const = "
        "0; }; int boot_tbl_fn(); int run_e(const Entry*); void "
        'init_sub_nb(); extern "C" int PyObject_SetAttrString(void*, const '
        'char*, void*); extern "C" void* PyModuleDef_Init(void*);\n'
        "namespace { struct ImplE : Entry { int f() const override { return boot_tbl_fn(); } }; }\n"
        "struct S { int s; void* v; }; static int ex(void* m) { "
        'init_sub_nb(); ImplE ie; (void)PyObject_SetAttrString(m, "X", m); '
        "return run_e(&ie); }\n"
        "static const S sl[] = {{2, reinterpret_cast<void*>(&ex)}, {0, "
        "nullptr}}; struct MD { long a[8]; void* m; const S* s; }; static "
        "MD md = {{0}, nullptr, sl};\n"
        'extern "C" void* PyInit__pr() { return PyModuleDef_Init(&md); }\n',
    )
    o_pr2 = [
        *o_pr[:-1],
        (
            _compile_obj(cxx, s_pr_m2, b_pr / "main_nb.o", "-ffunction-sections", opt="-O2"),
            [s_pr_m2],
        ),
    ]
    g_pr2 = build_native_graph(b_pr, r_pr, ninja_deps_text=_ninja_deps(o_pr2, b_pr))
    assert g_pr2.incomplete_host_reason == ""
    assert {"cpp/boot.cpp", "cpp/sub_nb.cpp", "cpp/main_nb.cpp"} <= g_pr2.dlopen_initializer_files
    assert "cpp/op.cpp" not in g_pr2.dlopen_initializer_files

    # `#31` `getenv && g_hook ? g_hook(3) : 0`, `#34` `--gc-sections` `STATIC_LIBRARY`
    # aggregator + `.d` cubin exclusion, `#55` `func_create` 2-ptr pair + shared `_loc_ext_deps`
    # + `cudaArchitectures` local `static vector<int>`
    o_ghk = _compile_obj(
        cxx,
        _write_text(
            tmp_path / "ghk.cpp",
            (
                'extern "C" char* getenv(const char*); int (*g_hook)(int) = '
                'nullptr; int g_v = (getenv("R") && g_hook) ? g_hook(3) : 0;\n'
            ),
        ),
        tmp_path / "ghk.o",
        "-fno-plt",
        opt="-O2",
    )
    assert parse_elf_bytes(o_ghk.read_bytes(), "ghk.o").has_unresolved_init_indirect

    r_gc, b_gc = tmp_path / "r_gc", tmp_path / "b_gc"
    z_gc90 = _mk_zst(r_gc / "cpp/k/sm90_live.cubin.tar.zst", [("sm90_live.cubin", cb90)])
    z_gc80 = _mk_zst(r_gc / "cpp/k/sm80_only.cubin.tar.zst", [("sm80_only.cubin", cb80)])
    s_gc_a = _write_text(
        r_gc / "cpp/k/agg_cubin_aggregator.cpp",
        (
            '__attribute__((visibility("hidden"), '
            'section(".rodata.tllm_incbin.sm90"))) extern const unsigned char '
            "k90[] = {"
        )
        + ",".join(map(str, cb90))
        + (
            '};\n__attribute__((visibility("hidden"), '
            'section(".rodata.tllm_incbin.sm80"))) extern const unsigned char '
            "k80[] = {"
        )
        + ",".join(map(str, cb80))
        + "};\n",
    )
    s_gc_r = _write_text(
        r_gc / "cpp/k/run.cpp",
        (
            '__attribute__((visibility("hidden"))) extern const unsigned char '
            'k90[]; extern "C" int run_k() { return k90[0]; }\n'
        ),
    )
    oa_gc = _compile_obj(cxx, s_gc_a, b_gc / "agg.o", "-fdata-sections", opt="-O2")
    or_gc = _compile_obj(cxx, s_gc_r, b_gc / "run.o", "-fdata-sections", opt="-O2")
    _make_ar(ar, b_gc / "libk.a", oa_gc)
    subprocess.run(
        [
            cxx,
            "-shared",
            "-Wl,--gc-sections",
            "-o",
            str(b_gc / "libm.so"),
            str(or_gc),
            str(b_gc / "libk.a"),
        ],
        check=True,
    )
    _write_text(
        b_gc / "build.ninja",
        (
            f"build s.stamp: CUSTOM_COMMAND {z_gc90} {z_gc80}\nbuild agg.o: "
            f"CXX_COMPILER {s_gc_a} | s.stamp\nbuild run.o: CXX_COMPILER {s_gc_r} "
            f"| s.stamp\nbuild libk.a: CXX_STATIC_LIBRARY_LINKER agg.o\nbuild "
            f"libm.so: CXX_SHARED_LIBRARY_LINKER run.o libk.a\n"
        ),
    )
    rep_gc = b_gc / ".cmake/api/v1/reply"
    _write_codemodel_reply(
        b_gc,
        [
            _write_target_json(
                rep_gc,
                "k::@1",
                "STATIC_LIBRARY",
                ["cpp/k/agg_cubin_aggregator.cpp"],
                ["agg.o", "libk.a"],
            ),
            _write_target_json(
                rep_gc,
                "m::@2",
                "SHARED_LIBRARY",
                ["cpp/k/run.cpp"],
                ["run.o", "libm.so"],
                ["k::@1"],
            ),
        ],
        src_root=r_gc,
    )
    g_gc = build_native_graph(
        b_gc,
        r_gc,
        ninja_deps_text=_ninja_deps([(oa_gc, [s_gc_a, z_gc80]), (or_gc, [s_gc_r, z_gc80])], b_gc),
    )
    assert "cpp/k/sm90_live.cubin.tar.zst" in g_gc.files_for_portal("cuda_kernel:sm90_live_kern")
    assert (
        g_gc.files_for_portal("cuda_kernel:sm80_excl_kern") == set()
        and "cpp/k/sm80_only.cubin.tar.zst" not in g_gc.known_files
    )

    r_fc, b_fc = tmp_path / "r_fc", tmp_path / "b_fc"
    s_fc_ca = _write_text(
        r_fc / "cpp/arch.cpp",
        (
            "#include <vector>\nconst std::vector<int>& get_archs() { static "
            "const std::vector<int> a = {80, 90}; return a; }\n"
        ),
    )
    s_fc_dr = _write_text(
        r_fc / "cpp/xagent.cpp",
        (
            'extern "C" void* dlsym(void*, const char*); struct MDesc { '
            "MDesc(); ~MDesc(); }; MDesc::MDesc() {} MDesc::~MDesc() {}\nint "
            'xfer_op(MDesc) { return dlsym(nullptr, "x") ? 1 : 0; }\n'
        ),
    )
    s_fc_bt = _write_text(
        r_fc / "cpp/boot2.cpp",
        (
            "struct Base { virtual ~Base() = default; virtual int boot() = 0; "
            "};\nint boot_hlp2() { return 7; }\nint run_b2(Base* b) { return "
            "b->boot(); }\n"
        ),
    )
    s_fc_m = _write_text(
        r_fc / "cpp/bind2.cpp",
        "#include <vector>\nstruct Base { virtual ~Base() = default; "
        "virtual int boot() = 0; };\nstruct MDesc { MDesc(); ~MDesc(); }; "
        "int xfer_op(MDesc); int boot_hlp2(); int run_b2(Base*); const "
        "std::vector<int>& get_archs();\n"
        'extern "C" void* PyCapsule_GetPointer(void*, const char*); extern '
        '"C" int zmq_init(int); extern "C" void* PyModuleDef_Init(void*);\n'
        "namespace nanobind { namespace detail { void init(const char* n) { "
        "(void)PyCapsule_GetPointer(nullptr, n); } void nb_func_new(const "
        "void*); "
        "template<class R, class A> void func_create(R(*fn)(A)) { auto tr = "
        "[](void* c) -> int { A a; return reinterpret_cast<R(*)(A)>(c)(a); "
        "}; int(*fp)(void*) = tr; const void* d[2] = "
        "{reinterpret_cast<const void*>(fn), reinterpret_cast<const "
        "void*>(fp)}; nb_func_new(d); } "
        "template<class F> static int ltr(void* p) { return (*reinterpret_cast<F*>(p))(); } } "
        "template<class R, class A> void def(const char*, R(*fn)(A)) { detail::func_create(fn); } "
        "template<class F> void def_l(const char*, F) { const void* d[1] = "
        "{reinterpret_cast<const void*>(&detail::ltr<F>)}; "
        "detail::nb_func_new(d); } }\n"
        "namespace { struct D2 : Base { int boot() override { return boot_hlp2(); } }; }\n"
        "struct S { int s; void* v; }; static int ex(void*) { "
        'nanobind::detail::init("nb"); D2 d; (void)zmq_init(1); '
        'nanobind::def("xf", &xfer_op); nanobind::def_l("sh", []() { return '
        "boot_hlp2(); }); return run_b2(&d) + "
        "static_cast<int>(get_archs().size()); }\n"
        "static const S sl[] = {{2, reinterpret_cast<void*>(&ex)}, {0, "
        "nullptr}}; struct MD { long a[8]; void* m; const S* s; }; static "
        "MD md = {{0}, nullptr, sl};\n"
        'extern "C" void* PyInit__fc() { return PyModuleDef_Init(&md); }\n',
    )
    tus_fc = (s_fc_ca, s_fc_dr, s_fc_bt, s_fc_m)
    o_fc = [
        (_compile_obj(cxx, s, b_fc / f"{s.stem}.o", "-ffunction-sections", opt="-O2"), [s])
        for s in tus_fc
    ]
    rep_fc = b_fc / ".cmake/api/v1/reply"
    _write_codemodel_reply(
        b_fc,
        [
            _write_target_json(
                rep_fc,
                "t::@1",
                "SHARED_LIBRARY",
                ["cpp/arch.cpp", "cpp/xagent.cpp", "cpp/boot2.cpp"],
                ["arch.o", "xagent.o", "boot2.o", "libt.so"],
            ),
            _write_target_json(
                rep_fc,
                "m::@2",
                "MODULE_LIBRARY",
                ["cpp/bind2.cpp"],
                ["bind2.o", "_fc.so"],
                ["t::@1"],
            ),
        ],
        src_root=r_fc,
    )
    g_fc = build_native_graph(b_fc, r_fc, ninja_deps_text=_ninja_deps(o_fc, b_fc))
    assert g_fc.incomplete_host_reason == ""
    assert {"cpp/arch.cpp", "cpp/boot2.cpp", "cpp/bind2.cpp"} <= g_fc.dlopen_initializer_files
    assert "cpp/xagent.cpp" not in g_fc.dlopen_initializer_files

    # `nb::class_<T>` (`nb_type_new`), `#31` TLS/const-slot indirect vs defined `extern
    # "C"`/RAII/`constructor` `boot()`, `#34` `.a` `EM_CUDA` filtering, and `#55`
    # `g_mod_def`/`SubBindings::kTbl` `STB_LOCAL` slots
    r_nb_c, b_nb_c = tmp_path / "r_nb_c", tmp_path / "b_nb_c"
    s_nbc_d = _write_text(
        r_nb_c / "cpp/ct_impl.cpp",
        (
            '#include <cstdio>\nextern "C" void* dlsym(void*, const char*);\n'
            "struct CT { ~CT(); int dump(); };\nCT::~CT() {}\nint CT::dump() { "
            'FILE* f = std::fopen("/dev/null", "r"); if (f) std::fclose(f); '
            'return dlsym(nullptr, "x") ? 1 : 0; }\n'
        ),
    )
    s_nbc_s = _write_text(
        r_nb_c / "cpp/ct_bind.cpp",
        'struct CT { ~CT(); int dump(); }; extern "C" void _Py_Dealloc(void*);\n'
        "namespace nanobind { struct object { void* p = nullptr; ~object() "
        "{ if (p) _Py_Dealloc(p); } }; namespace detail { void "
        "nb_type_new(const void*); void nb_func_new(const void*); "
        "template<class T> static void wrap_dtor(void* p) { "
        "static_cast<T*>(p)->~T(); } "
        "template<class R, class C> void m_create(R(C::*pm)()) { auto tr = "
        "[](void* c) -> int { return "
        "((*reinterpret_cast<C**>(c))->*(*reinterpret_cast<R(C::**)()>(c)))"
        "(); }; int(*fp)(void*) = tr; const void* d[2] = {nullptr, "
        "reinterpret_cast<const void*>(fp)}; nb_func_new(d); } } "
        "template<class T> struct class_ { class_() { const void* td[1] = "
        "{reinterpret_cast<const void*>(&detail::wrap_dtor<T>)}; "
        "detail::nb_type_new(td); } template<class M> class_& def(const "
        "char*, M m) { detail::m_create(m); return *this; } }; "
        "template<class E> object exc(const char*) { return object{reinterpret_cast<void*>(1)}; } }\n"
        "struct MyErr {};\nvoid init_ct() { static nanobind::object s_e = "
        'nanobind::exc<MyErr>("E"); (void)s_e; '
        'nanobind::class_<CT>().def("dump", &CT::dump); }\n',
    )
    s_nbc_m = _write_text(
        r_nb_c / "cpp/main_ct.cpp",
        (
            'void init_ct(); extern "C" void* PyModuleDef_Init(void*);\nstruct '
            "S { int s; void* v; }; static int ex(void*) { init_ct(); return 0; "
            "}\nstatic const S sl[] = {{2, reinterpret_cast<void*>(&ex)}, {0, "
            "nullptr}}; struct MD { long a[8]; void* m; const S* s; }; static "
            'MD md = {{0}, nullptr, sl};\nextern "C" void* PyInit__ct() { '
            "return PyModuleDef_Init(&md); }\n"
        ),
    )
    tus_nbc = (s_nbc_d, s_nbc_s, s_nbc_m)
    o_nbc = [
        (_compile_obj(cxx, s, b_nb_c / f"{s.stem}.o", "-ffunction-sections", opt="-O2"), [s])
        for s in tus_nbc
    ]
    rep_nbc = b_nb_c / ".cmake/api/v1/reply"
    _write_codemodel_reply(
        b_nb_c,
        [
            _write_target_json(
                rep_nbc, "t::@1", "SHARED_LIBRARY", ["cpp/ct_impl.cpp"], ["ct_impl.o", "libt.so"]
            ),
            _write_target_json(
                rep_nbc,
                "m::@2",
                "MODULE_LIBRARY",
                ["cpp/ct_bind.cpp", "cpp/main_ct.cpp"],
                ["ct_bind.o", "main_ct.o", "_ct.so"],
                ["t::@1"],
            ),
        ],
        src_root=r_nb_c,
    )
    g_nbc = build_native_graph(b_nb_c, r_nb_c, ninja_deps_text=_ninja_deps(o_nbc, b_nb_c))
    assert (
        g_nbc.incomplete_host_reason == ""
        and "cpp/ct_impl.cpp" not in g_nbc.dlopen_initializer_files
    )

    r_tls_h, b_tls_h = tmp_path / "r_tls_h", tmp_path / "b_tls_h"
    s_th_p = _write_text(
        r_tls_h / "cpp/prov.cpp",
        (
            "using F = int(*)(int); static thread_local F s_tls = nullptr; void "
            "set_t(F f) { s_tls = f; } F get_t() { return s_tls; }\n"
        ),
    )
    s_th_i = _write_text(
        r_tls_h / "cpp/init.cpp",
        "using F = int(*)(int); F get_t(); int g_v = [](){ auto f = get_t(); return f ? f(3) : 0; }();\n",
    )
    o_th = [
        (_compile_obj(cxx, s, b_tls_h / f"{s.stem}.o", "-fno-plt", opt="-O2"), [s])
        for s in (s_th_p, s_th_i)
    ]
    assert (
        build_native_graph(
            b_tls_h, r_tls_h, ninja_deps_text=_ninja_deps(o_th, b_tls_h)
        ).incomplete_host_reason
        != ""
    )
    o_cs_hk = _compile_obj(
        cxx,
        _write_text(
            tmp_path / "cslot.cpp",
            (
                "using F = int(*)(int); static F s_hk = nullptr; extern F* const "
                "g_slot = &s_hk; int g_v = s_hk ? s_hk(3) : 0;\n"
            ),
        ),
        tmp_path / "cslot.o",
        "-fno-plt",
        opt="-O2",
    )
    assert parse_elf_bytes(o_cs_hk.read_bytes(), "cslot.o").has_unresolved_init_indirect

    for tag_b, boot_init_src in (
        ("ec", 'extern "C" int c_boot(int); int g_b = c_boot(1);\n'),
        (
            "es",
            'extern "C" int c_boot(int); struct B { B() { (void)c_boot(1); } }; static B s_b;\n',
        ),
        (
            "ac",
            'extern "C" int c_boot(int); __attribute__((constructor)) static void my_i() { (void)c_boot(1); }\n',
        ),
    ):
        r_db, b_db = tmp_path / f"r_db_{tag_b}", tmp_path / f"b_db_{tag_b}"
        s_db_b = _write_text(
            r_db / "cpp/boot.cpp", 'extern "C" int c_boot(int x) { return x + 1; }\n'
        )
        s_db_i = _write_text(r_db / "cpp/init.cpp", boot_init_src)
        o_db = [
            (_compile_obj(cxx, s, b_db / f"{s.stem}.o", "-fno-plt", opt="-O2"), [s])
            for s in (s_db_b, s_db_i)
        ]
        g_db = build_native_graph(b_db, r_db, ninja_deps_text=_ninja_deps(o_db, b_db))
        assert g_db.incomplete_host_reason == "" and g_db.dlopen_initializer_files == {
            "cpp/boot.cpp",
            "cpp/init.cpp",
        }

    r_ar_cu, b_ar_cu = tmp_path / "r_ar_cu", tmp_path / "b_ar_cu"
    s_arc_h = _write_text(r_ar_cu / "cpp/h.cpp", "int host_entry() { return 1; }\n")
    s_arc_u = _write_text(r_ar_cu / "cpp/u.cpp", "int unused_ar_host() { return 2; }\n")
    o_arc_h = _compile_obj(cxx, s_arc_h, b_ar_cu / "h.o", opt="-O2")
    o_arc_u = _compile_obj(cxx, s_arc_u, tmp_path / "u_ar.o", opt="-O2")
    dead_cb = tmp_path / "dead_cu.o"
    dead_cb.write_bytes(_mk_cb("dead_unselected_kern"))
    _make_ar(ar, r_ar_cu / "cpp/libpre.a", o_arc_u, dead_cb)
    g_arc = build_native_graph(
        b_ar_cu, r_ar_cu, ninja_deps_text=_ninja_deps([(o_arc_h, [s_arc_h])], b_ar_cu)
    )
    assert g_arc.files_for_portal("cuda_kernel:dead_unselected_kern") == set()

    r_gd, b_gd = tmp_path / "r_gd", tmp_path / "b_gd"
    s_gd_l = _write_text(r_gd / "cpp/exec_leaf.cpp", "int exec_leaf() { return 9; }\n")
    s_gd_d = _write_text(r_gd / "cpp/def_op.cpp", "int def_op(int x) { return x; }\n")
    s_gd_s = _write_text(
        r_gd / "cpp/slots.cpp",
        (
            "int exec_leaf(); struct S { int s; void* v; }; static int "
            "my_ex(void*) { return exec_leaf(); }\nextern const S ext_sl[] = "
            "{{2, reinterpret_cast<void*>(&my_ex)}, {0, nullptr}};\n"
        ),
    )
    s_gd_g = _write_text(
        r_gd / "cpp/get_def.cpp",
        (
            "namespace nanobind { void def_fn(const char*, int(*)(int)); }\nint "
            "def_op(int); struct S { int s; void* v; }; extern const S "
            "ext_sl[]; struct MD { long a[8]; void* m; const S* s; };\nextern "
            "const MD g_mod_def = {{0}, nullptr, ext_sl};\nconst MD* get_def() "
            '{ nanobind::def_fn("d", &def_op); return &g_mod_def; }\n'
        ),
    )
    s_gd_i = _write_text(
        r_gd / "cpp/init.cpp",
        (
            'struct MD; const MD* get_def(); extern "C" void* '
            'PyModuleDef_Init(const void*);\nextern "C" void* PyInit__gd() { '
            "return PyModuleDef_Init(get_def()); }\n"
        ),
    )
    tus_gd = (s_gd_l, s_gd_d, s_gd_s, s_gd_g, s_gd_i)
    o_gd = [
        (_compile_obj(cxx, s, b_gd / f"{s.stem}.o", "-ffunction-sections", opt="-O2"), [s])
        for s in tus_gd
    ]
    rep_gd = b_gd / ".cmake/api/v1/reply"
    _write_codemodel_reply(
        b_gd,
        [
            _write_target_json(
                rep_gd,
                "gd::@1",
                "MODULE_LIBRARY",
                [f"cpp/{s.name}" for s in tus_gd],
                [*(f"{s.stem}.o" for s in tus_gd), "_gd.so"],
            )
        ],
        src_root=r_gd,
    )
    g_gd = build_native_graph(b_gd, r_gd, ninja_deps_text=_ninja_deps(o_gd, b_gd))
    assert (
        g_gd.incomplete_host_reason == ""
        and "cpp/exec_leaf.cpp" in g_gd.dlopen_initializer_files
        and "cpp/def_op.cpp" not in g_gd.dlopen_initializer_files
    )

    # Real `virtualMemory.cpp` + `profiler.cpp` (`Selection` lambda), `83 ff 15`/`83 ff 14`
    # (`cmp $0x15, %edi`), `vector<uintptr_t>` hook, and `PyMethodDef` + `execute_now` dual-use
    r_vmp, b_vmp = tmp_path / "r_vmp", tmp_path / "b_vmp"
    s_vm_r = _write_text(
        r_vmp / "cpp/virtualMemory.cpp",
        "#include <memory>\n#include <mutex>\n#include <shared_mutex>\n#include <string>\n#include <vector>\n"
        "struct Mgr {}; struct St {}; struct AC { enum M { N }; std::string "
        "tg; AC(Mgr&, const std::string& s, M, std::shared_ptr<St>, bool = "
        "false) : tg(s) {} ~AC() {} static AC bg; };\n"
        'Mgr& getMgr() { static Mgr m; return m; }\nAC AC::bg{getMgr(), "", AC::N, nullptr, true};\n'
        "static std::shared_mutex sMx; static std::shared_ptr<AC> "
        "sCur{std::shared_ptr<AC>{}, &AC::bg}; static "
        "std::vector<std::shared_ptr<AC>> sStk;\n"
        "AC* getVMA() { std::shared_lock lk(sMx); return sCur.get(); }\n"
        "void pushVMA(const std::string& t, AC::M m, std::shared_ptr<St> b) "
        "{ std::unique_lock lk(sMx); "
        "sCur.swap(sStk.emplace_back(std::make_shared<AC>(getMgr(), t, m, "
        "b))); }\n",
    )
    s_pf_r = _write_text(
        r_vmp / "cpp/profiler.cpp",
        "#include <atomic>\n#include <cstdint>\n#include <cstdlib>\n"
        "#include <cstring>\n#include <optional>\n#include <stdexcept>\n"
        "#include <string>\n"
        "namespace { std::atomic<int>& reg() { static std::atomic<int> r{-1}; return r; } "
        "__attribute__((noinline)) std::uint8_t parseR() { const char* s = "
        'std::getenv("TRTLLM_PROF"); if (!s) return 3; std::uint8_t m = 0; '
        "for (const char* p = s; *p; ++p) { if (*p == 'X') throw "
        'std::invalid_argument("bad region"); m |= 1; } return m; } '
        "struct Sel { std::uint8_t r{0}; std::string e; }; }\n"
        "std::optional<std::string> initProfR() { static const Sel s = [] { "
        "Sel x; try { x.r = parseR(); } catch (const std::invalid_argument& "
        'e) { x.r = 1; x.e = std::string{e.what()} + "; def"; } return x; '
        "}(); reg().store(s.r); return s.e.empty() ? std::nullopt : "
        "std::make_optional(s.e); }\n",
    )
    s_cmp_r = _write_text(
        r_vmp / "cpp/cmp15.cpp",
        (
            "int ext_v(); int chk15(int x) { if (x == 0x15 || x == 0x14 || x == "
            "80 || x == 100) return ext_v(); return 0; } int ext_v() { return "
            "1; } int g_c15 = chk15(80);\n"
        ),
    )
    s_op_r = _write_text(r_vmp / "cpp/op_only.cpp", "int op_only(int x) { return x + 3; }\n")
    s_bd_r = _write_text(
        r_vmp / "cpp/bind_vmp.cpp",
        "#include <optional>\n#include <string>\nstd::optional<std::string> "
        'initProfR(); int op_only(int); extern "C" void* '
        "PyModuleDef_Init(void*);\n"
        "namespace nanobind { namespace detail { void nb_func_new(const "
        "void*); template<class R, class A> void fc(R(*fn)(A)) { auto tr = "
        "[](void* c) -> int { return reinterpret_cast<R(*)(A)>(c)(1); }; "
        "int(*fp)(void*) = tr; const void* d[2] = {reinterpret_cast<const "
        "void*>(fn), reinterpret_cast<const void*>(fp)}; nb_func_new(d); } "
        "} template<class R, class A> void def(const char*, R(*fn)(A)) { "
        "detail::fc(fn); } }\n"
        "struct S { int s; void* v; }; static int ex(void*) { "
        '(void)initProfR(); nanobind::def("op", &op_only); return 0; }\n'
        "static const S sl[] = {{2, reinterpret_cast<void*>(&ex)}, {0, "
        "nullptr}}; struct MD { long a[8]; void* m; const S* s; }; static "
        'MD md = {{0}, nullptr, sl};\nextern "C" void* PyInit__vmp() { '
        "return PyModuleDef_Init(&md); }\n",
    )
    tus_vmp = (s_vm_r, s_pf_r, s_cmp_r, s_op_r, s_bd_r)
    o_vmp = [
        (
            _compile_obj(
                cxx, s, b_vmp / f"{s.stem}.o", "-fno-plt", "-ffunction-sections", opt="-O2"
            ),
            [s],
        )
        for s in tus_vmp
    ]
    rep_vmp = b_vmp / ".cmake/api/v1/reply"
    _write_codemodel_reply(
        b_vmp,
        [
            _write_target_json(
                rep_vmp,
                "c::@1",
                "SHARED_LIBRARY",
                ["cpp/virtualMemory.cpp", "cpp/profiler.cpp", "cpp/cmp15.cpp", "cpp/op_only.cpp"],
                ["virtualMemory.o", "profiler.o", "cmp15.o", "op_only.o", "libc.so"],
            ),
            _write_target_json(
                rep_vmp,
                "m::@2",
                "MODULE_LIBRARY",
                ["cpp/bind_vmp.cpp"],
                ["bind_vmp.o", "_vmp.so"],
                ["c::@1"],
            ),
        ],
        src_root=r_vmp,
    )
    g_vmp = build_native_graph(b_vmp, r_vmp, ninja_deps_text=_ninja_deps(o_vmp, b_vmp))
    assert (
        g_vmp.incomplete_host_reason == ""
        and {"cpp/virtualMemory.cpp", "cpp/profiler.cpp", "cpp/cmp15.cpp"}
        <= g_vmp.dlopen_initializer_files
        and "cpp/op_only.cpp" not in g_vmp.dlopen_initializer_files
    )

    r_vu, b_vu = tmp_path / "r_vu", tmp_path / "b_vu"
    s_vu_d = _write_text(
        r_vu / "cpp/def.cpp",
        "#include <cstdint>\n#include <vector>\nstd::vector<std::uintptr_t> g_fna;\n",
    )
    s_vu_i = _write_text(
        r_vu / "cpp/init.cpp",
        (
            "#include <cstdint>\n#include <vector>\nextern "
            "std::vector<std::uintptr_t> g_fna; int fb(int x) { return x; }\n"
            "int g_r = (g_fna.empty() ? &fb : "
            "reinterpret_cast<int(*)(int)>(g_fna[0]))(3);\n"
        ),
    )
    o_vu = [
        (_compile_obj(cxx, s, b_vu / f"{s.stem}.o", "-fno-plt", opt="-O2"), [s])
        for s in (s_vu_d, s_vu_i)
    ]
    assert (
        build_native_graph(
            b_vu, r_vu, ninja_deps_text=_ninja_deps(o_vu, b_vu)
        ).incomplete_host_reason
        != ""
    )

    r_pm_d, b_pm_d = tmp_path / "r_pm_d", tmp_path / "b_pm_d"
    s_pmd_c = _write_text(
        r_pm_d / "cpp/dual_c.cpp", "void* dual_c_fn(void* a, void*) { return a; }\n"
    )
    s_pmd_m = _write_text(
        r_pm_d / "cpp/pmd_m.cpp",
        "void* dual_c_fn(void*, void*); int exec_now(void*(*)(void*, void*)) { return 1; }\n"
        "namespace nanobind { void def_fn(const char*, int(*)()); }\nextern "
        '"C" int PyModule_AddFunctions(void*, const void*); extern "C" '
        "void* PyModuleDef_Init(void*);\n"
        "struct PM { const char* n; void* f; int fl; const char* d; }; "
        'static const PM s_pm[] = {{"op", '
        "reinterpret_cast<void*>(&dual_c_fn), 1, nullptr}, {nullptr, "
        "nullptr, 0, nullptr}};\n"
        "struct S { int s; void* v; }; static int ex(void* m) { "
        "(void)exec_now(&dual_c_fn); return PyModule_AddFunctions(m, s_pm); "
        "}\n"
        "static const S sl[] = {{2, reinterpret_cast<void*>(&ex)}, {0, "
        "nullptr}}; struct MD { long a[8]; void* m; const S* s; }; static "
        'MD md = {{0}, nullptr, sl};\nextern "C" void* PyInit__pmd() { '
        "return PyModuleDef_Init(&md); }\n",
    )
    tus_pmd = (s_pmd_c, s_pmd_m)
    o_pmd = [
        (
            _compile_obj(
                cxx, s, b_pm_d / f"{s.stem}.o", "-fno-plt", "-ffunction-sections", opt="-O2"
            ),
            [s],
        )
        for s in tus_pmd
    ]
    rep_pmd = b_pm_d / ".cmake/api/v1/reply"
    _write_codemodel_reply(
        b_pm_d,
        [
            _write_target_json(
                rep_pmd,
                "pm::@1",
                "MODULE_LIBRARY",
                ["cpp/dual_c.cpp", "cpp/pmd_m.cpp"],
                ["dual_c.o", "pmd_m.o", "_pmd.so"],
            )
        ],
        src_root=r_pm_d,
    )
    g_pmd = build_native_graph(b_pm_d, r_pm_d, ninja_deps_text=_ninja_deps(o_pmd, b_pm_d))
    assert g_pmd.incomplete_host_reason == "" and "cpp/dual_c.cpp" in g_pmd.dlopen_initializer_files

    # `0xE8` imm32 before `call *%rax`, `LocalPoly`/`try-catch` + `get_hook()`, `lock cmpxchg` +
    # GOT fallback, `invoke_ops(const Ops&)`, and `STB_LOCAL` writable `get_slots()`
    for nm_e8, src_e8 in (
        (
            "e8a",
            "using F = int(*)(int); F get_h(); int g_s = [](){ F f = get_h(); return f(-24); }();\n",
        ),
        (
            "e8b",
            (
                "int (*g_hk)(int) = nullptr; int ch1000(int x) { int (*f)(int) = "
                "g_hk; return f ? f(x ^ 0xe8000000) : 0; } int g_iv = ch1000(1);\n"
            ),
        ),
        (
            "vt_hk",
            (
                "using F = int(*)(int); F get_h(); struct LP { virtual ~LP() = "
                "default; virtual int v() { return 1; } }; void tp(LP&); int g_vh = "
                "[](){ LP p; tp(p); F h = get_h(); return h ? h(3) : 0; }();\n"
            ),
        ),
        (
            "tc_hk",
            (
                "using F = int(*)(int); F get_h(); int g_tc = [](){ try { if (F h = "
                "get_h()) return h(3); } catch (...) {} return 0; }();\n"
            ),
        ),
        (
            "cas_hk",
            (
                "#include <atomic>\nusing F = int(*)(int); int fb(int x) { return "
                "x; } __attribute__((noinline)) static std::atomic<F>& sref() { "
                "static std::atomic<F> s{nullptr}; return s; } int g_cs = [](){ F e "
                "= nullptr; sref().compare_exchange_strong(e, &fb); return e ? e(3) "
                ": 0; }();\n"
            ),
        ),
    ):
        o_e8 = _compile_obj(
            cxx,
            _write_text(tmp_path / f"{nm_e8}.cpp", src_e8),
            tmp_path / f"{nm_e8}.o",
            "-fno-plt",
            opt="-Os" if nm_e8 == "tc_hk" else "-O2",
        )
        assert parse_elf_bytes(o_e8.read_bytes(), f"{nm_e8}.o").has_unresolved_init_indirect
    o_iop = _compile_obj(
        cxx,
        _write_text(
            tmp_path / "iops.cpp",
            "struct Ops { int (*fn)(int); }; int invoke_ops(const Ops& o, int x) { return o.fn ? o.fn(x) : 0; }\n",
        ),
        tmp_path / "iops.o",
        "-fno-plt",
        opt="-O2",
    )
    assert (
        "_Z10invoke_opsRK3Opsi"
        in parse_elf_bytes(o_iop.read_bytes(), "iops.o").unresolved_indirect_syms
    )

    r_w55, b_w55 = tmp_path / "r_w55", tmp_path / "b_w55"
    s_w55_c = _write_text(r_w55 / "cpp/cb_exec.cpp", "int cb_exec(void*) { return 0; }\n")
    s_w55_d = _write_text(r_w55 / "cpp/unrel.cpp", "int unrel_fn(int x) { return x; }\n")
    s_w55_s = _write_text(
        r_w55 / "cpp/slots_w.cpp",
        (
            "int cb_exec(void*); struct S { int s; void* v; }; static S s_sl[2] "
            "= {{2, nullptr}, {0, nullptr}}; void set_cb() { s_sl[0].v = "
            "reinterpret_cast<void*>(&cb_exec); } S* get_slots() { return s_sl; "
            "}\n"
        ),
    )
    s_w55_i = _write_text(
        r_w55 / "cpp/init_w.cpp",
        (
            'struct S { int s; void* v; }; S* get_slots(); extern "C" void* '
            "PyModuleDef_Init(void*);\nstruct MD { long a[8]; void* m; S* s; }; "
            'extern "C" void* PyInit__w55() { static MD md = {{0}, nullptr, '
            "nullptr}; md.s = get_slots(); return PyModuleDef_Init(&md); }\n"
        ),
    )
    tus_w55 = (s_w55_c, s_w55_d, s_w55_s, s_w55_i)
    o_w55 = [
        (
            _compile_obj(
                cxx, s, b_w55 / f"{s.stem}.o", "-fno-plt", "-ffunction-sections", opt="-O2"
            ),
            [s],
        )
        for s in tus_w55
    ]
    rep_w55 = b_w55 / ".cmake/api/v1/reply"
    _write_codemodel_reply(
        b_w55,
        [
            _write_target_json(
                rep_w55,
                "w::@1",
                "MODULE_LIBRARY",
                [f"cpp/{s.name}" for s in tus_w55],
                [*(f"{s.stem}.o" for s in tus_w55), "_w55.so"],
            )
        ],
        src_root=r_w55,
    )
    g_w55 = build_native_graph(b_w55, r_w55, ninja_deps_text=_ninja_deps(o_w55, b_w55))
    assert (
        g_w55.incomplete_host_reason != ""
        or {"cpp/cb_exec.cpp", "cpp/unrel.cpp", "cpp/slots_w.cpp", "cpp/init_w.cpp"}
        <= g_w55.dlopen_initializer_files
    )

    # Real `agentTree.cpp` `NodeFactory` `REGISTER_NODE_TYPE`, 2-field `Ops2` / `Holder` /
    # `invoke_with_fb` / `bf..83;ff 14` / `xchg`, `tensorrt_llm::nanobind` local boot, and
    # `NB_MODULE` `nanobind_exec_*`
    s_agt = _write_text(
        tmp_path / "agentTree.cpp",
        "#include <functional>\n#include <memory>\n#include <string>\n#include <unordered_map>\n"
        "struct Node { virtual ~Node() = default; }; struct N1 : Node {}; struct N2 : Node {};\n"
        "class NF { public: using C = "
        "std::function<std::shared_ptr<Node>(int)>; static NF& inst() { "
        "static NF f; return f; } void reg(const std::string& n, int t, C "
        "c) { m_[n] = t; c_[t] = std::move(c); } private: "
        "std::unordered_map<std::string, int> m_; std::unordered_map<int, "
        "C> c_; };\n"
        'namespace { struct R1 { R1() { NF::inst().reg("A", 0, [](int) -> '
        "std::shared_ptr<Node> { return std::make_shared<N1>(); }); } } g1; "
        'struct R2 { R2() { NF::inst().reg("B", 1, [](int) -> '
        "std::shared_ptr<Node> { return std::make_shared<N2>(); }); } } g2; "
        "}\n",
    )
    o_agt = _compile_obj(
        cxx,
        s_agt,
        tmp_path / "agentTree.o",
        "-fno-plt",
        "-ffunction-sections",
        "-fdata-sections",
        opt="-O2",
    )
    assert not parse_elf_bytes(o_agt.read_bytes(), "agentTree.o").has_unresolved_init_indirect

    for nm_i2, src_i2, sym_i2 in (
        (
            "ops2",
            (
                "struct Ops2 { int (*fn)(long); long ctx; }; int invoke_ops2(const "
                "Ops2& o) { return o.fn ? o.fn(o.ctx) : 0; }\n"
            ),
            "_Z11invoke_ops2RK4Ops2",
        ),
        (
            "hld",
            (
                "struct Ops { int (*fn)(int); }; struct Holder { Ops* ops; }; int "
                "invoke_h(const Holder& h, int x) { return h.ops->fn ? h.ops->fn(x) "
                ": 0; }\n"
            ),
            "_Z8invoke_hRK6Holderi",
        ),
        (
            "ifb",
            (
                "int fb(int); struct Ops { int (*fn)(int); }; int invoke_fb(const "
                "Ops& o, int x) { auto f = o.fn ? o.fn : &fb; return f(x); }\n"
            ),
            "_Z9invoke_fbRK3Opsi",
        ),
        (
            "sib83",
            "using F = int(*)(int); int csib(F* t, long i) { return t[i](-2097152000) + 1; }\n",
            "_Z4csibPPFiil",
        ),
        (
            "xchg",
            (
                "#include <atomic>\nusing F = int(*)(int); int fb(int); int "
                "swc(std::atomic<F>& a, int x) { F o = a.exchange(&fb); return o ? "
                "o(x) : 0; }\n"
            ),
            "_Z3swcRSt6atomicIPFiiEEi",
        ),
    ):
        o_i2 = _compile_obj(
            cxx,
            _write_text(tmp_path / f"{nm_i2}.cpp", src_i2),
            tmp_path / f"{nm_i2}.o",
            "-fno-plt",
            opt="-O2",
        )
        assert any(
            s.startswith(sym_i2[:10])
            for s in parse_elf_bytes(o_i2.read_bytes(), f"{nm_i2}.o").unresolved_indirect_syms
        )

    r_tnb, b_tnb = tmp_path / "r_tnb", tmp_path / "b_tnb"
    s_tnb_s = _write_text(r_tnb / "cpp/secret_boot.cpp", "int secret_boot() { return 7; }\n")
    s_tnb_d = _write_text(r_tnb / "cpp/def_arch.cpp", "int is_arch_built(int x) { return x; }\n")
    s_tnb_r = _write_text(
        r_tnb / "cpp/runner_t.cpp",
        "struct BT { int(*cb)(); }; int exec_bt(BT b) { return b.cb(); }\n",
    )
    s_tnb_m = _write_text(
        r_tnb / "cpp/thop_b.cpp",
        "int secret_boot(); int is_arch_built(int); struct BT { int(*cb)(); "
        '}; int exec_bt(BT); extern "C" void* PyModuleDef_Init(void*);\n'
        "namespace nanobind { namespace detail { void nb_func_new(const "
        "void*); template<class R, class A> void fc(R(*fn)(A)) { auto tr = "
        "[](void* c) -> int { return reinterpret_cast<R(*)(A)>(c)(1); }; "
        "int(*fp)(void*) = tr; const void* d[2] = {reinterpret_cast<const "
        "void*>(fn), reinterpret_cast<const void*>(fp)}; nb_func_new(d); } "
        "} template<class R, class A> void def(const char*, R(*fn)(A)) { "
        "detail::fc(fn); } }\n"
        "namespace tensorrt_llm { namespace nanobind { namespace thop { "
        "static int loc_boot_cb() { return secret_boot(); } void initB() { "
        '(void)exec_bt(BT{&loc_boot_cb}); ::nanobind::def("op", '
        "&is_arch_built); } } } }\n"
        "struct S { int s; void* v; }; static int "
        "nanobind_exec_nb_bindings(void*) { "
        "tensorrt_llm::nanobind::thop::initB(); return 0; }\n"
        "static S nanobind_slots_nb_bindings[] = {{2, "
        "reinterpret_cast<void*>(&nanobind_exec_nb_bindings)}, {0, "
        "nullptr}};\n"
        "struct MD { long a[8]; void* m; S* s; }; static MD "
        "nanobind_module_def_nb_bindings = {{0}, nullptr, "
        "nanobind_slots_nb_bindings};\n"
        'extern "C" void* PyInit_bindings() { return PyModuleDef_Init(&nanobind_module_def_nb_bindings); }\n',
    )
    tus_tnb = (s_tnb_s, s_tnb_d, s_tnb_r, s_tnb_m)
    o_tnb = [
        (
            _compile_obj(
                cxx, s, b_tnb / f"{s.stem}.o", "-fno-plt", "-ffunction-sections", opt="-O2"
            ),
            [s],
        )
        for s in tus_tnb
    ]
    rep_tnb = b_tnb / ".cmake/api/v1/reply"
    _write_codemodel_reply(
        b_tnb,
        [
            _write_target_json(
                rep_tnb,
                "c::@1",
                "SHARED_LIBRARY",
                ["cpp/secret_boot.cpp", "cpp/def_arch.cpp", "cpp/runner_t.cpp"],
                ["secret_boot.o", "def_arch.o", "runner_t.o", "libc.so"],
            ),
            _write_target_json(
                rep_tnb,
                "m::@2",
                "MODULE_LIBRARY",
                ["cpp/thop_b.cpp"],
                ["thop_b.o", "bindings.so"],
                ["c::@1"],
            ),
        ],
        src_root=r_tnb,
    )
    f_tnb = parse_elf_bytes((b_tnb / "thop_b.o").read_bytes(), "thop_b.o")
    assert (
        "_Z11secret_bootv" in f_tnb.py_called_symbols
        and "_Z13is_arch_builti" not in f_tnb.py_called_symbols
    )
    g_tnb = build_native_graph(b_tnb, r_tnb, ninja_deps_text=_ninja_deps(o_tnb, b_tnb))
    assert "cpp/secret_boot.cpp" in g_tnb.dlopen_initializer_files

    s_nbm = _write_text(
        r_tnb / "cpp/nb_mod.cpp",
        'int secret_boot(); int is_arch_built(int); extern "C" void* PyModuleDef_Init(void*);\n'
        "namespace nanobind { namespace detail { void nb_func_new(const "
        "void*); template<class R, class A> void fc(R(*fn)(A)) { auto tr = "
        "[](void* c) -> int { return reinterpret_cast<R(*)(A)>(c)(1); }; "
        "int(*fp)(void*) = tr; const void* d[2] = {reinterpret_cast<const "
        "void*>(fn), reinterpret_cast<const void*>(fp)}; nb_func_new(d); } "
        "} template<class R, class A> void def(const char*, R(*fn)(A)) { "
        "detail::fc(fn); } }\n"
        "struct S { int s; void* v; }; static int "
        "nanobind_exec_nb_bindings(void*) { int a = secret_boot(); "
        '::nanobind::def("op", &is_arch_built); return a; }\n'
        "static S nanobind_slots_nb_bindings[] = {{2, "
        "reinterpret_cast<void*>(&nanobind_exec_nb_bindings)}, {0, "
        "nullptr}};\n"
        "struct MD { long a[8]; void* m; S* s; }; static MD "
        "nanobind_module_def_nb_bindings = {{0}, nullptr, "
        "nanobind_slots_nb_bindings};\n"
        'extern "C" void* PyInit_bindings() { return PyModuleDef_Init(&nanobind_module_def_nb_bindings); }\n',
    )
    b_nbm = tmp_path / "b_nbm"
    o_nbm2 = [
        (
            _compile_obj(
                cxx, s, b_nbm / f"{s.stem}.o", "-fno-plt", "-ffunction-sections", opt="-O2"
            ),
            [s],
        )
        for s in (s_tnb_s, s_tnb_d, s_nbm)
    ]
    rep_nbm = b_nbm / ".cmake/api/v1/reply"
    _write_codemodel_reply(
        b_nbm,
        [
            _write_target_json(
                rep_nbm,
                "c::@1",
                "SHARED_LIBRARY",
                ["cpp/secret_boot.cpp", "cpp/def_arch.cpp"],
                ["secret_boot.o", "def_arch.o", "libc.so"],
            ),
            _write_target_json(
                rep_nbm,
                "m::@2",
                "MODULE_LIBRARY",
                ["cpp/nb_mod.cpp"],
                ["nb_mod.o", "bindings.so"],
                ["c::@1"],
            ),
        ],
        src_root=r_tnb,
    )
    g_nbm = build_native_graph(b_nbm, r_tnb, ninja_deps_text=_ninja_deps(o_nbm2, b_nbm))
    assert (
        g_nbm.incomplete_host_reason == ""
        and "cpp/secret_boot.cpp" in g_nbm.dlopen_initializer_files
        and "cpp/def_arch.cpp" not in g_nbm.dlopen_initializer_files
    )
    clang_arm = shutil.which("clang++")
    if (
        clang_arm
        and subprocess.run(
            [clang_arm, "--target=aarch64-linux-gnu", "-x", "c++", "-", "-fsyntax-only"],
            input="int f();\n",
            text=True,
            capture_output=True,
        ).returncode
        == 0
    ):
        b_nbm_a = tmp_path / "b_nbm_a"
        o_nbm_a = [
            (
                _compile_obj(
                    clang_arm,
                    s,
                    b_nbm_a / f"{s.stem}.o",
                    "--target=aarch64-linux-gnu",
                    "-fno-plt",
                    "-ffunction-sections",
                    opt="-O2",
                ),
                [s],
            )
            for s in (s_tnb_s, s_tnb_d, s_nbm)
        ]
        rep_nbm_a = b_nbm_a / ".cmake/api/v1/reply"
        _write_codemodel_reply(
            b_nbm_a,
            [
                _write_target_json(
                    rep_nbm_a,
                    "c::@1",
                    "SHARED_LIBRARY",
                    ["cpp/secret_boot.cpp", "cpp/def_arch.cpp"],
                    ["secret_boot.o", "def_arch.o", "libc.so"],
                ),
                _write_target_json(
                    rep_nbm_a,
                    "m::@2",
                    "MODULE_LIBRARY",
                    ["cpp/nb_mod.cpp"],
                    ["nb_mod.o", "bindings.so"],
                    ["c::@1"],
                ),
            ],
            src_root=r_tnb,
        )
        g_nbm_a = build_native_graph(
            b_nbm_a, r_tnb, ninja_deps_text=_ninja_deps(o_nbm_a, b_nbm_a), host_arch="aarch64"
        )
        assert (
            g_nbm_a.incomplete_host_reason == ""
            and "cpp/secret_boot.cpp" in g_nbm_a.dlopen_initializer_files
            and "cpp/def_arch.cpp" not in g_nbm_a.dlopen_initializer_files
        )

    r_hkr, b_hkr = tmp_path / "r_hkr", tmp_path / "b_hkr"
    s_hkr_s = _write_text(
        r_hkr / "cpp/hook_store.cpp",
        (
            "#include <mutex>\nusing HF = int(*)(int); static std::mutex s_m; "
            "static HF s_h = nullptr; void set_h(HF h) { "
            "std::lock_guard<std::mutex> l(s_m); s_h = h; } struct HookReader { "
            "HF fn; HookReader() { std::lock_guard<std::mutex> l(s_m); fn = "
            "s_h; } }; HookReader make_hr() { return HookReader{}; }\n"
        ),
    )
    s_hkr_i = _write_text(
        r_hkr / "cpp/init_hr.cpp",
        (
            "using HF = int(*)(int); struct HookReader { HF fn; HookReader(); "
            "}; HookReader make_hr(); struct LP { virtual ~LP() = default; "
            "virtual int v() { return 1; } }; int g_hr = [](){ LP p; LP* q = "
            "&p; HookReader hr = make_hr(); return (hr.fn ? hr.fn(3) : 0) + "
            "q->v(); }();\n"
        ),
    )
    o_hkr = [
        (_compile_obj(cxx, s, b_hkr / f"{s.stem}.o", "-fno-plt", opt="-O2"), [s])
        for s in (s_hkr_s, s_hkr_i)
    ]
    assert (
        build_native_graph(
            b_hkr, r_hkr, ninja_deps_text=_ninja_deps(o_hkr, b_hkr)
        ).incomplete_host_reason
        != ""
    )
    o_xad = _compile_obj(
        cxx,
        _write_text(
            tmp_path / "xadd_h.cpp",
            (
                "#include <cstdint>\nint f1(int); int f2(int); int "
                "xadd_h(std::uintptr_t* p, int s, int x) { auto r = "
                "__atomic_fetch_add(p, 0, __ATOMIC_SEQ_CST); auto fn = r ? "
                "reinterpret_cast<int(*)(int)>(r) : (s ? &f1 : &f2); return fn(x); "
                "}\n"
            ),
        ),
        tmp_path / "xadd_h.o",
        "-fno-plt",
        opt="-O2",
    )
    assert parse_elf_bytes(o_xad.read_bytes(), "xadd_h.o").unresolved_indirect_syms
    o_endl = _compile_obj(
        cxx,
        _write_text(
            tmp_path / "endl_ts.cpp",
            (
                "#include <ctime>\n#include <iomanip>\n#include <sstream>\n"
                "std::string fmt_err() { std::ostringstream ss; std::time_t t = 0; "
                'std::tm tm{}; ss << std::put_time(&tm, "%F") << std::endl; return '
                "ss.str(); }\n"
            ),
        ),
        tmp_path / "endl_ts.o",
        "-fno-plt",
        "-ffunction-sections",
        opt="-O2",
    )
    assert not any(
        "fmt_err" in u
        for u in parse_elf_bytes(o_endl.read_bytes(), "endl_ts.o").unresolved_indirect_syms
    )

    # 48B `{std::mutex, Base*}` `get_backend()` + cross-TU `run_b2arg(Base*, int)` + template
    # `invoke_holder<Base*>(const Holder&, int)`
    r_hs48, b_hs48 = tmp_path / "r_hs48", tmp_path / "b_hs48"
    s_hs_l = _write_text(r_hs48 / "cpp/leaf_b.cpp", "int leaf_boot(int x) { return x + 5; }\n")
    s_hs_d = _write_text(
        r_hs48 / "cpp/derived_b.cpp",
        (
            "int leaf_boot(int); struct Base { virtual ~Base() = default; "
            "virtual int boot(int) = 0; }; struct Der : Base { int boot(int x) "
            "override { return leaf_boot(x); } }; Base* mk_der() { static Der "
            "d; return &d; }\n"
        ),
    )
    s_hs_v = _write_text(
        r_hs48 / "cpp/vdisp_b.cpp",
        (
            "struct Base { virtual ~Base() = default; virtual int boot(int) = "
            "0; }; int run_b2arg(Base* b, int x) { return b->boot(x); }\n"
        ),
    )
    s_hs_s = _write_text(
        r_hs48 / "cpp/store48.cpp",
        (
            "#include <mutex>\nstruct Base; struct HS48 { std::mutex mu; Base* "
            "b = nullptr; }; static HS48 s_st; void set_b(Base* p) { "
            "std::lock_guard<std::mutex> l(s_st.mu); s_st.b = p; } Base* "
            "get_b() { std::lock_guard<std::mutex> l(s_st.mu); return s_st.b; }\n"
        ),
    )
    s_hs_i = _write_text(
        r_hs48 / "cpp/init48.cpp",
        (
            "struct Base; Base* get_b(); int run_b2arg(Base*, int); int g_v48 = "
            "[](){ if (Base* b = get_b()) return run_b2arg(b, 3); return 0; "
            "}();\n"
        ),
    )
    o_hs48 = [
        (_compile_obj(cxx, s, b_hs48 / f"{s.stem}.o", "-fno-plt", opt="-O2"), [s])
        for s in (s_hs_l, s_hs_d, s_hs_v, s_hs_s, s_hs_i)
    ]
    g_hs48 = build_native_graph(b_hs48, r_hs48, ninja_deps_text=_ninja_deps(o_hs48, b_hs48))
    assert (
        g_hs48.incomplete_host_reason != ""
        and {"cpp/derived_b.cpp", "cpp/leaf_b.cpp"} <= g_hs48.dlopen_initializer_files
    )
    o_tvh = _compile_obj(
        cxx,
        _write_text(
            tmp_path / "tvh.cpp",
            (
                "struct Base { virtual ~Base() = default; }; struct Ops { "
                "int(*fn)(int); }; struct Holder { Ops* ops; }; template<class T> "
                "int invoke_h_t(const Holder& h, int x) { return h.ops->fn(x); } "
                "template int invoke_h_t<Base*>(const Holder&, int);\n"
            ),
        ),
        tmp_path / "tvh.o",
        "-fno-plt",
        opt="-O2",
    )
    assert "_Z10invoke_h_tIP4BaseEiRK6Holderi" in parse_elf_bytes(
        o_tvh.read_bytes(), "tvh.o"
    ).unresolved_indirect_syms and not any(
        ":4Base" in u for u in parse_elf_bytes(o_tvh.read_bytes(), "tvh.o").unresolved_indirect_syms
    )

    # `OBJECT_LIBRARY` `.cu` with `--gc-sections` preserves live `.so` fatbin kernel while dropping dead fatbin
    r_f01, b_f01 = tmp_path / "r_f01", tmp_path / "b_f01"
    live_cu_cb = _patch_elf_as_cuda_cubin(
        _compile_obj(
            cxx,
            _write_text(tmp_path / "live_cu_k.cpp", 'extern "C" void live_cu_kernel() {}\n'),
            tmp_path / "live_cu_k.o",
            opt="-O2",
        ).read_bytes(),
        "live_cu_kernel",
    )
    dead_cu_cb = _patch_elf_as_cuda_cubin(
        _compile_obj(
            cxx,
            _write_text(tmp_path / "dead_cu_k.cpp", 'extern "C" void dead_cu_kernel() {}\n'),
            tmp_path / "dead_cu_k.o",
            opt="-O2",
        ).read_bytes(),
        "dead_cu_kernel",
    )
    fb_live_b = (
        struct.pack("<IHHQ", 0xBA55ED50, 1, 16, 64 + len(live_cu_cb))
        + struct.pack("<HHIQ", 2, 0, 64, len(live_cu_cb)).ljust(64, b"\x00")
        + live_cu_cb
    )
    fb_dead_b = (
        struct.pack("<IHHQ", 0xBA55ED50, 1, 16, 64 + len(dead_cu_cb))
        + struct.pack("<HHIQ", 2, 0, 64, len(dead_cu_cb)).ljust(64, b"\x00")
        + dead_cu_cb
    )
    s_f01_cu = _write_text(
        r_f01 / "cpp/k.cu",
        '__attribute__((section(".nv_fatbin.live"), used, aligned(8))) '
        f"static const unsigned char fb_l[] = {{{','.join(str(x) for x in fb_live_b)}}};\n"
        '__attribute__((section(".nv_fatbin.dead"), aligned(8))) '
        f"static const unsigned char fb_d[] = {{{','.join(str(x) for x in fb_dead_b)}}};\n"
        'extern "C" const void* keep_live_fb() { return fb_l; }\n',
    )
    o_f01 = _compile_obj(
        cxx,
        s_f01_cu,
        b_f01 / "k.cu.o",
        "-x",
        "c++",
        "-fdata-sections",
        "-ffunction-sections",
        opt="-O2",
    )
    subprocess.run(
        [cxx, "-shared", "-Wl,--gc-sections", str(o_f01), "-o", str(b_f01 / "libm.so")], check=True
    )
    rep_f01 = b_f01 / ".cmake/api/v1/reply"
    _write_codemodel_reply(
        b_f01,
        [
            _write_target_json(rep_f01, "ks::@1", "OBJECT_LIBRARY", ["cpp/k.cu"], ["k.cu.o"]),
            _write_target_json(
                rep_f01, "m::@2", "SHARED_LIBRARY", [], ["k.cu.o", "libm.so"], ["ks::@1"]
            ),
        ],
        src_root=r_f01,
    )
    g_f01 = build_native_graph(
        b_f01, r_f01, ninja_deps_text=_ninja_deps([(o_f01, [s_f01_cu])], b_f01)
    )
    assert (
        g_f01.incomplete_host_reason == ""
        and g_f01.files_for_portal("cuda_kernel:live_cu_kernel") == {"cpp/k.cu"}
        and g_f01.files_for_portal("cuda_kernel:dead_cu_kernel") == set()
    )

    # Submodule helper forwarding & `kv::setGilHooks` pure store does NOT coarsen `libtensorrt_llm.so`)
    r_f02a, b_f02a = tmp_path / "r_f02a", tmp_path / "b_f02a"
    s_2a_s = _write_text(
        r_f02a / "cpp/secret_boot.cpp", "int secret_boot(int x) { return x + 7; }\n"
    )
    s_2a_r = _write_text(
        r_f02a / "cpp/runner.cpp",
        (
            "struct Runner { int(*cb_)(int) = nullptr; virtual ~Runner() = "
            "default; virtual int prepare(int x) { return x + 1; } int "
            "execute(int x); }; int Runner::execute(int x) { int y = "
            "this->prepare(x); return cb_ ? this->cb_(y) : 0; } int "
            "run_exec(int(*f)(int)) { Runner r; r.cb_ = f; return r.execute(3); "
            "}\n"
        ),
    )
    s_2a_b = _write_text(
        r_f02a / "cpp/bind2a.cpp",
        py_h
        + (
            "namespace nanobind { void def_fn(const char*, int(*)(int)); } int "
            "secret_boot(int); int run_exec(int(*)(int)); static int "
            'nb_ex2a(void*) { nanobind::def_fn("op", &secret_boot); return '
            "run_exec(&secret_boot); } static FakeSlot sl[] = {{2, "
            "reinterpret_cast<void*>(&nb_ex2a)}, {0, nullptr}}; static FakeMod "
            'df = {{1,0,0,0,0}, "m", nullptr, 0, nullptr, sl}; extern "C" void* '
            "PyInit_m() { return PyModuleDef_Init(&df); }\n"
        ),
    )
    o_2a = [
        (
            _compile_obj(
                cxx, s, b_f02a / f"{s.stem}.o", "-fno-plt", "-ffunction-sections", opt="-O2"
            ),
            [s],
        )
        for s in (s_2a_s, s_2a_r, s_2a_b)
    ]
    rep_2a = b_f02a / ".cmake/api/v1/reply"
    _write_codemodel_reply(
        b_f02a,
        [
            _write_target_json(
                rep_2a,
                "c::@1",
                "SHARED_LIBRARY",
                ["cpp/secret_boot.cpp", "cpp/runner.cpp"],
                ["secret_boot.o", "runner.o", "libc.so"],
            ),
            _write_target_json(
                rep_2a,
                "m::@2",
                "MODULE_LIBRARY",
                ["cpp/bind2a.cpp"],
                ["bind2a.o", "m.so"],
                ["c::@1"],
            ),
        ],
        src_root=r_f02a,
    )
    g_2a = build_native_graph(b_f02a, r_f02a, ninja_deps_text=_ninja_deps(o_2a, b_f02a))
    assert (
        "cpp/secret_boot.cpp" in g_2a.dlopen_initializer_files or g_2a.incomplete_host_reason != ""
    )

    r_f02b, b_f02b = tmp_path / "r_f02b", tmp_path / "b_f02b"
    s_2b_s = _write_text(
        r_f02b / "cpp/secret_boot.cpp", "int secret_boot(int x) { return x + 9; }\n"
    )
    s_2b_d = _write_text(
        r_f02b / "cpp/disp.cpp",
        (
            "struct Poly { virtual ~Poly() = default; virtual int tag() = 0; }; "
            "struct Ops { int(*fn)(int); }; int dispatch_po(Poly* p, const Ops& "
            "o) { int t = p->tag(); return o.fn(t); }\n"
        ),
    )
    s_2b_b = _write_text(
        r_f02b / "cpp/bind2b.cpp",
        py_h
        + (
            "namespace nanobind { namespace detail { void nb_type_new(const "
            "void*); static void wrap_d(void*) {} } } struct Poly { virtual "
            "~Poly() = default; virtual int tag() = 0; }; struct Imp : Poly { "
            "int tag() override { return 1; } }; struct Ops { int(*fn)(int); }; "
            "int secret_boot(int); int dispatch_po(Poly*, const Ops&); static "
            "int nb_ex2b(void*) { Imp im; Ops op{&secret_boot}; void* td = "
            "reinterpret_cast<void*>(&nanobind::detail::wrap_d); "
            "nanobind::detail::nb_type_new(&td); return dispatch_po(&im, op); } "
            "static FakeSlot sl[] = {{2, reinterpret_cast<void*>(&nb_ex2b)}, {0,"
            ' nullptr}}; static FakeMod df = {{1,0,0,0,0}, "m", nullptr, 0, '
            'nullptr, sl}; extern "C" void* PyInit_m() { return '
            "PyModuleDef_Init(&df); }\n"
        ),
    )
    o_2b = [
        (
            _compile_obj(
                cxx, s, b_f02b / f"{s.stem}.o", "-fno-plt", "-ffunction-sections", opt="-O2"
            ),
            [s],
        )
        for s in (s_2b_s, s_2b_d, s_2b_b)
    ]
    rep_2b = b_f02b / ".cmake/api/v1/reply"
    _write_codemodel_reply(
        b_f02b,
        [
            _write_target_json(
                rep_2b,
                "c::@1",
                "SHARED_LIBRARY",
                ["cpp/secret_boot.cpp", "cpp/disp.cpp"],
                ["secret_boot.o", "disp.o", "libc.so"],
            ),
            _write_target_json(
                rep_2b,
                "m::@2",
                "MODULE_LIBRARY",
                ["cpp/bind2b.cpp"],
                ["bind2b.o", "m.so"],
                ["c::@1"],
            ),
        ],
        src_root=r_f02b,
    )
    g_2b = build_native_graph(b_f02b, r_f02b, ninja_deps_text=_ninja_deps(o_2b, b_f02b))
    assert "cpp/secret_boot.cpp" in g_2b.dlopen_initializer_files

    r_gil, b_gil = tmp_path / "r_gil", tmp_path / "b_gil"
    s_gil_k = _write_text(r_gil / "cpp/kda.cpp", "int kda_op(int x) { return x * 3; }\n")
    s_gil_o = _write_text(
        r_gil / "cpp/opt_gil.cpp",
        (
            "struct GilHooks { void(*acq)(); void(*rel)(); }; static const "
            "GilHooks* gGil = nullptr; void setGilHooks(const GilHooks* h) { "
            "gGil = h; }\n"
        ),
    )
    s_gil_b = _write_text(
        r_gil / "cpp/kv_bind.cpp",
        py_h
        + (
            "namespace nanobind { void def_fn(const char*, int(*)(int)); } "
            "struct GilHooks { void(*acq)(); void(*rel)(); }; void "
            "setGilHooks(const GilHooks*); int kda_op(int); static void acq_g() "
            "{} static void rel_g() {} static const GilHooks kH{&acq_g, "
            "&rel_g}; static int nb_exg(void*) { setGilHooks(&kH); "
            'nanobind::def_fn("kda", &kda_op); return 0; } static FakeSlot sl[] '
            "= {{2, reinterpret_cast<void*>(&nb_exg)}, {0, nullptr}}; static "
            'FakeMod df = {{1,0,0,0,0}, "m", nullptr, 0, nullptr, sl}; extern '
            '"C" void* PyInit_m() { return PyModuleDef_Init(&df); }\n'
        ),
    )
    o_gil = [
        (
            _compile_obj(
                cxx, s, b_gil / f"{s.stem}.o", "-fno-plt", "-ffunction-sections", opt="-O2"
            ),
            [s],
        )
        for s in (s_gil_k, s_gil_o, s_gil_b)
    ]
    rep_gil = b_gil / ".cmake/api/v1/reply"
    _write_codemodel_reply(
        b_gil,
        [
            _write_target_json(
                rep_gil,
                "tllm::@1",
                "SHARED_LIBRARY",
                ["cpp/kda.cpp", "cpp/opt_gil.cpp"],
                ["kda.o", "opt_gil.o", "libtllm.so"],
            ),
            _write_target_json(
                rep_gil,
                "b::@2",
                "MODULE_LIBRARY",
                ["cpp/kv_bind.cpp"],
                ["kv_bind.o", "bindings.so"],
                ["tllm::@1"],
            ),
        ],
        src_root=r_gil,
    )
    g_gil = build_native_graph(b_gil, r_gil, ninja_deps_text=_ninja_deps(o_gil, b_gil))
    assert (
        g_gil.incomplete_host_reason == ""
        and "cpp/opt_gil.cpp" in g_gil.dlopen_initializer_files
        and "cpp/kda.cpp" not in g_gil.dlopen_initializer_files
    )

    # Member `Helper::run(Poly*)` + `get_ops()`, non-polymorphic `typeid(Context)`,
    # `run_if_set(std::function)`, `try/catch`, and `sub::initWithHook(module_&, fn)`
    for nm_x, src_x in (
        (
            "hlp_m",
            (
                "struct Poly { virtual ~Poly() = default; virtual int v() = 0; }; "
                "struct Ops { int(*fn)(int); }; struct Helper { const Ops* ops; int "
                "run(Poly*); }; int Helper::run(Poly*) { return ops->fn(1); }\n"
            ),
        ),
        (
            "stdfn_i",
            "#include <functional>\nint run_if_set(const std::function<int(int)>& f, int x) { return f ? f(x) : 0; }\n",
        ),
        (
            "try_c",
            (
                "struct Ops { int(*fn)(int); }; int run_try(const Ops* o) { try { "
                "return o->fn(1); } catch (...) { return 0; } }\n"
            ),
        ),
        (
            "plk_r",
            (
                "#include <mutex>\nstruct Ops { int(*fn)(int); }; static std::mutex "
                "s_mu; static Ops s_ops; const Ops& get_ops() { "
                "std::lock_guard<std::mutex> lk(s_mu); return s_ops; }\n"
            ),
        ),
    ):
        o_x = _compile_obj(
            cxx,
            _write_text(tmp_path / f"{nm_x}.cpp", src_x),
            tmp_path / f"{nm_x}.o",
            "-fno-plt",
            "-ffunction-sections",
            opt="-O2",
        )
        fx_o = parse_elf_bytes(o_x.read_bytes(), f"{nm_x}.o")
        assert fx_o.unresolved_indirect_syms and not any(
            "__vptr_cls__" in u for u in fx_o.unresolved_indirect_syms
        )
    r_ctx, b_ctx = tmp_path / "r_ctx", tmp_path / "b_ctx"
    s_ctx_d = _write_text(
        r_ctx / "cpp/ctx.cpp",
        (
            "#include <typeinfo>\nstruct Ops { int(*fn)(int); }; struct Context "
            "{ const Ops* ops; }; const std::type_info& ti() { return "
            "typeid(Context); } int run_ctx(const Context& c) { return "
            "c.ops->fn(1); }\n"
        ),
    )
    s_ctx_i = _write_text(
        r_ctx / "cpp/init_c.cpp",
        (
            "struct Ops; struct Context { const Ops* ops; }; Context get_c(); "
            "int run_ctx(const Context&); int g_cv = [](){ Context c = get_c(); "
            "return c.ops ? run_ctx(c) : 0; }();\n"
        ),
    )
    o_ctx = [
        (
            _compile_obj(
                cxx, s, b_ctx / f"{s.stem}.o", "-fno-plt", "-ffunction-sections", opt="-O2"
            ),
            [s],
        )
        for s in (s_ctx_d, s_ctx_i)
    ]
    assert (
        build_native_graph(
            b_ctx, r_ctx, ninja_deps_text=_ninja_deps(o_ctx, b_ctx)
        ).incomplete_host_reason
        != ""
    )

    r_iwh, b_iwh = tmp_path / "r_iwh", tmp_path / "b_iwh"
    s_iwh_bt = _write_text(r_iwh / "cpp/boot.cpp", "int secret_boot(int x) { return x + 11; }\n")
    s_iwh_sb = _write_text(
        r_iwh / "cpp/sub_impl.cpp",
        (
            "namespace nanobind { struct module_ {}; } namespace sub { int "
            "initWithHook(nanobind::module_&, int(*fn)(int)) { return fn(2); } "
            "}\n"
        ),
    )
    s_iwh_md = _write_text(
        r_iwh / "cpp/mod.cpp",
        py_h
        + (
            "namespace nanobind { struct module_ {}; void def_fn(module_&, "
            "const char*, int(*)(int)); } namespace sub { int "
            "initWithHook(nanobind::module_&, int(*)(int)); } int "
            "secret_boot(int); static int wrap_b(int x) { return "
            "secret_boot(x); } static int nb_exi(void*) { nanobind::module_ "
            'm{}; int(*fn)(int) = &wrap_b; nanobind::def_fn(m, "boot", fn); '
            "return sub::initWithHook(m, fn); } static FakeSlot sl[] = {{2, "
            "reinterpret_cast<void*>(&nb_exi)}, {0, nullptr}}; static FakeMod "
            'df = {{1,0,0,0,0}, "m", nullptr, 0, nullptr, sl}; extern "C" void* '
            "PyInit_m() { return PyModuleDef_Init(&df); }\n"
        ),
    )
    o_iwh = [
        (
            _compile_obj(
                cxx, s, b_iwh / f"{s.stem}.o", "-fno-plt", "-ffunction-sections", opt="-O2"
            ),
            [s],
        )
        for s in (s_iwh_bt, s_iwh_sb, s_iwh_md)
    ]
    rep_iwh = b_iwh / ".cmake/api/v1/reply"
    _write_codemodel_reply(
        b_iwh,
        [
            _write_target_json(
                rep_iwh,
                "c::@1",
                "SHARED_LIBRARY",
                ["cpp/boot.cpp", "cpp/sub_impl.cpp"],
                ["boot.o", "sub_impl.o", "libc.so"],
            ),
            _write_target_json(
                rep_iwh, "m::@2", "MODULE_LIBRARY", ["cpp/mod.cpp"], ["mod.o", "m.so"], ["c::@1"]
            ),
        ],
        src_root=r_iwh,
    )
    g_iwh = build_native_graph(b_iwh, r_iwh, ninja_deps_text=_ninja_deps(o_iwh, b_iwh))
    assert "cpp/boot.cpp" in g_iwh.dlopen_initializer_files

    # Verify `g++ -Os` (`func_create`) + `clang++ -O2/-Os -fno-plt` hoisted GOT `%r14`
    # multi-`m.def` + `CUDADriverWrapper` `dlsym` + AArch64 `r_hs48`
    r_mdef, b_mdef = tmp_path / "r_mdef", tmp_path / "b_mdef"
    s_md_b = _write_text(r_mdef / "cpp/boot.cpp", "void boot_init() {}\n")
    s_md_x = _write_text(
        r_mdef / "cpp/xagent.cpp",
        (
            'extern "C" void* dlsym(void*, const char*); int op1(int x) { '
            'return dlsym(nullptr, "cuLaunchKernelEx") ? x : 0; } int op2(int '
            "x) { return x + 1; } int op3(int x) { return x + 2; } int op4(int "
            "x) { return x + 3; }\n"
        ),
    )
    s_md_m = _write_text(
        r_mdef / "cpp/bind.cpp",
        py_h
        + (
            "namespace nanobind { namespace detail { void nb_func_new(const "
            "void*); template<class R, class A> __attribute__((noinline)) void "
            "func_create(R(*fn)(A)) { auto tr = [](void* c) -> int { return "
            "reinterpret_cast<R(*)(A)>(c)(1); }; int(*fp)(void*) = tr; const "
            "void* d[2] = {reinterpret_cast<const void*>(fn), "
            "reinterpret_cast<const void*>(fp)}; nb_func_new(d); } } "
            "template<class R, class A> void def(const char*, R(*fn)(A)) { "
            "detail::func_create(fn); } }\n"
        )
        + "void boot_init(); int op1(int); int op2(int); int op3(int); int op4(int);\n"
        + (
            'static int nb_exm(void*) { boot_init(); nanobind::def("o1", &op1); '
            'nanobind::def("o2", &op2); nanobind::def("o3", &op3); '
            'nanobind::def("o4", &op4); return 0; }\n'
        )
        + (
            "static FakeSlot sl[] = {{2, reinterpret_cast<void*>(&nb_exm)}, {0, "
            'nullptr}}; static FakeMod df = {{1,0,0,0,0}, "m", nullptr, 0, '
            'nullptr, sl}; extern "C" void* PyInit_m() { return '
            "PyModuleDef_Init(&df); }\n"
        ),
    )
    for opt_m in ("-Os", "-O2"):
        sub_bm = b_mdef / opt_m.lstrip("-")
        o_md = [
            (
                _compile_obj(
                    cxx, s, sub_bm / f"{s.stem}.o", "-fno-plt", "-ffunction-sections", opt=opt_m
                ),
                [s],
            )
            for s in (s_md_b, s_md_x, s_md_m)
        ]
        rep_md = sub_bm / ".cmake/api/v1/reply"
        _write_codemodel_reply(
            sub_bm,
            [
                _write_target_json(
                    rep_md,
                    "c::@1",
                    "SHARED_LIBRARY",
                    ["cpp/boot.cpp", "cpp/xagent.cpp"],
                    ["boot.o", "xagent.o", "libc.so"],
                ),
                _write_target_json(
                    rep_md,
                    "m::@2",
                    "MODULE_LIBRARY",
                    ["cpp/bind.cpp"],
                    ["bind.o", "m.so"],
                    ["c::@1"],
                ),
            ],
            src_root=r_mdef,
        )
        g_md = build_native_graph(sub_bm, r_mdef, ninja_deps_text=_ninja_deps(o_md, sub_bm))
        assert g_md.incomplete_host_reason == "" and g_md.dlopen_initializer_files == {
            "cpp/bind.cpp",
            "cpp/boot.cpp",
        }
    if clang_arm:
        s_md_mc = _write_text(
            r_mdef / "cpp/bind_cl.cpp",
            py_h
            + (
                "namespace nanobind { namespace detail { void nb_func_new(const "
                "void*); template<class R, class A> void fc(R(*fn)(A)) { const "
                "void* d[2] = {reinterpret_cast<const void*>(fn), nullptr}; "
                "nb_func_new(d); } } template<class R, class A> void def(const "
                "char*, R(*fn)(A)) { detail::fc(fn); } }\n"
            )
            + "void boot_init(); int op1(int); int op2(int); int op3(int); int op4(int);\n"
            + (
                'static int nb_exc(void*) { boot_init(); nanobind::def("o1", &op1); '
                'nanobind::def("o2", &op2); nanobind::def("o3", &op3); '
                'nanobind::def("o4", &op4); return 0; }\n'
            )
            + (
                "static FakeSlot sl[] = {{2, reinterpret_cast<void*>(&nb_exc)}, {0, "
                'nullptr}}; static FakeMod df = {{1,0,0,0,0}, "m", nullptr, 0, '
                'nullptr, sl}; extern "C" void* PyInit_m() { return '
                "PyModuleDef_Init(&df); }\n"
            ),
        )
        for opt_cl in ("-O2", "-Os"):
            sub_cl = b_mdef / f"cl_{opt_cl.lstrip('-')}"
            o_cl = [
                (
                    _compile_obj(
                        clang_arm,
                        s,
                        sub_cl / f"{s.stem}.o",
                        "-fno-plt",
                        "-ffunction-sections",
                        opt=opt_cl,
                    ),
                    [s],
                )
                for s in (s_md_b, s_md_x, s_md_mc)
            ]
            rep_cl = sub_cl / ".cmake/api/v1/reply"
            _write_codemodel_reply(
                sub_cl,
                [
                    _write_target_json(
                        rep_cl,
                        "c::@1",
                        "SHARED_LIBRARY",
                        ["cpp/boot.cpp", "cpp/xagent.cpp"],
                        ["boot.o", "xagent.o", "libc.so"],
                    ),
                    _write_target_json(
                        rep_cl,
                        "m::@2",
                        "MODULE_LIBRARY",
                        ["cpp/bind_cl.cpp"],
                        ["bind_cl.o", "m.so"],
                        ["c::@1"],
                    ),
                ],
                src_root=r_mdef,
            )
            g_cl = build_native_graph(sub_cl, r_mdef, ninja_deps_text=_ninja_deps(o_cl, sub_cl))
            assert g_cl.incomplete_host_reason == "" and g_cl.dlopen_initializer_files == {
                "cpp/bind_cl.cpp",
                "cpp/boot.cpp",
            }
        if (
            subprocess.run(
                [clang_arm, "--target=aarch64-linux-gnu", "-x", "c++", "-", "-fsyntax-only"],
                input="int f();\n",
                text=True,
                capture_output=True,
            ).returncode
            == 0
        ):
            s_hs_sa = _write_text(
                r_hs48 / "cpp/store48_a.cpp",
                (
                    'struct Mtx { char d[48]; }; extern "C" int '
                    'pthread_mutex_lock(Mtx*); extern "C" int '
                    "pthread_mutex_unlock(Mtx*); struct Base; struct HS48A { Mtx mu; "
                    "Base* b = nullptr; }; static HS48A s_st; Base* get_b() { "
                    "pthread_mutex_lock(&s_st.mu); Base* r = s_st.b; "
                    "pthread_mutex_unlock(&s_st.mu); return r; }\n"
                ),
            )
            b_hs48a = tmp_path / "b_hs48a"
            o_hs48a = [
                (
                    _compile_obj(
                        clang_arm,
                        s,
                        b_hs48a / f"{s.stem}.o",
                        "--target=aarch64-linux-gnu",
                        "-fno-plt",
                        opt="-O2",
                    ),
                    [s],
                )
                for s in (s_hs_l, s_hs_d, s_hs_v, s_hs_sa, s_hs_i)
            ]
            assert (
                build_native_graph(
                    b_hs48a,
                    r_hs48,
                    ninja_deps_text=_ninja_deps(o_hs48a, b_hs48a),
                    host_arch="aarch64",
                ).incomplete_host_reason
                != ""
            )

    # Verify `NB_MODULE` 2-layer `_exec -> _exec_impl` + `stderr` + `DynLibLoader::dlSym`),
    # `CMOVcc` / join / `void*` / `STT_NOTYPE` `g_ext_hook`), and pure CUDA archive / per-object
    # cubin provenance
    r_nb2, b_nb2 = tmp_path / "r_nb2", tmp_path / "b_nb2"
    s_nb2_t = _write_text(
        r_nb2 / "cpp/transferAgent.cpp",
        (
            'extern "C" void* dlsym(void*, const char*); namespace trt { void* '
            "dlSym(void* h, const char* s) { return dlsym(h, s); } }\n"
        ),
    )
    s_nb2_b = _write_text(r_nb2 / "cpp/boot.cpp", "void boot_ag() {}\n")
    s_nb2_a = _write_text(
        r_nb2 / "cpp/agentBindings.cpp",
        "#include <cstdio>\n"
        + py_h
        + (
            "namespace trt { void* dlSym(void*, const char*); inline int "
            'makeTransferAgent(int x) { return dlSym(nullptr, "nixl_init") ? x '
            ": 0; } }\n"
        )
        + (
            "namespace nanobind { struct module_ {}; namespace detail { void "
            "nb_func_new(const void*); } template<class R, class A> void "
            "def(module_&, const char*, R(*fn)(A)) { const void* d[2] = "
            "{reinterpret_cast<const void*>(fn), nullptr}; "
            "detail::nb_func_new(d); } }\n"
        )
        + "void boot_ag();\n"
        + (
            "__attribute__((noinline)) static void "
            "nanobind_ag_exec_impl(nanobind::module_& m) { std::fprintf(stderr, "
            '"init\\n"); boot_ag(); nanobind::def(m, "make_transfer_agent", '
            "&trt::makeTransferAgent); }\n"
        )
        + (
            "__attribute__((noinline)) static int nanobind_ag_exec(void*) { "
            "nanobind::module_ m{}; nanobind_ag_exec_impl(m); return 0; }\n"
        )
        + (
            "static FakeSlot sl[] = {{2, "
            "reinterpret_cast<void*>(&nanobind_ag_exec)}, {0, nullptr}}; static "
            'FakeMod df = {{1,0,0,0,0}, "ag", nullptr, 0, nullptr, sl}; extern '
            '"C" void* PyInit_ag() { return PyModuleDef_Init(&df); }\n'
        ),
    )
    o_nb2 = [
        (
            _compile_obj(
                cxx, s, b_nb2 / f"{s.stem}.o", "-fno-plt", "-ffunction-sections", opt="-O2"
            ),
            [s],
        )
        for s in (s_nb2_t, s_nb2_b, s_nb2_a)
    ]
    rep_nb2 = b_nb2 / ".cmake/api/v1/reply"
    _write_codemodel_reply(
        b_nb2,
        [
            _write_target_json(
                rep_nb2,
                "t::@1",
                "SHARED_LIBRARY",
                ["cpp/transferAgent.cpp", "cpp/boot.cpp"],
                ["transferAgent.o", "boot.o", "libt.so"],
            ),
            _write_target_json(
                rep_nb2,
                "a::@2",
                "MODULE_LIBRARY",
                ["cpp/agentBindings.cpp"],
                ["agentBindings.o", "ag.so"],
                ["t::@1"],
            ),
        ],
        src_root=r_nb2,
    )
    g_nb2 = build_native_graph(b_nb2, r_nb2, ninja_deps_text=_ninja_deps(o_nb2, b_nb2))
    assert g_nb2.incomplete_host_reason == "" and g_nb2.dlopen_initializer_files == {
        "cpp/agentBindings.cpp",
        "cpp/boot.cpp",
    }

    for nm_f2, src_f2, check_init in (
        (
            "cmov_i",
            (
                'extern "C" int fb(int); int invoke_cmov(int(*cb)(int), int x, bool '
                "c) { int(*f)(int) = c ? cb : &fb; return f(x); }\n"
            ),
            False,
        ),
        (
            "join_i",
            (
                'extern "C" int fb(int); struct Ops { int(*fn)(int); }; int '
                "invoke_fb(const Ops& o, int x) { auto f = o.fn ? o.fn : &fb; "
                "return f(x); }\n"
            ),
            False,
        ),
        (
            "vp_i",
            (
                'extern "C" int fb(int); int invoke_vp(int c, void* hk, int x) { '
                "auto f = c ? reinterpret_cast<int(*)(int)>(hk) : &fb; return f(x); "
                "}\n"
            ),
            False,
        ),
        (
            "init_hk",
            (
                'extern "C" int fb(int); static int(*s_hk)(int) = nullptr; static '
                "int s_u = 0; void set_h(int(*h)(int)) { s_hk = h; s_u = 1; } int "
                "g_v = [](){ auto f = s_u ? s_hk : &fb; return f(3); }();\n"
            ),
            True,
        ),
        (
            "ext_hk",
            (
                'using Fn = int(*)(int); extern Fn g_ext_hook; extern "C" int '
                "fb(int); __attribute__((constructor)) static void boot_init() { Fn "
                "f = g_ext_hook ? g_ext_hook : &fb; f(1); }\n"
            ),
            True,
        ),
    ):
        for opt_f2 in ("-O2", "-Os"):
            o_f2 = _compile_obj(
                cxx,
                _write_text(tmp_path / f"{nm_f2}_{opt_f2}.cpp", src_f2),
                tmp_path / f"{nm_f2}_{opt_f2}.o",
                "-fno-plt",
                opt=opt_f2,
            )
            fx_f2 = parse_elf_bytes(o_f2.read_bytes(), o_f2.name)
            assert (
                fx_f2.has_unresolved_init_indirect
                if check_init
                else bool(fx_f2.unresolved_indirect_syms)
            )

    r_pca, b_pca = tmp_path / "r_pca", tmp_path / "b_pca"
    cb_pa_l = tmp_path / "pa_live.cubin"
    cb_pa_l.write_bytes(_mk_cb("pure_ar_live_kern"))
    cb_pa_d = tmp_path / "pa_dead.cubin"
    cb_pa_d.write_bytes(_mk_cb("pure_ar_dead_kern"))
    _make_ar(ar, r_pca / "cpp/tensorrt_llm/libpure_cu.a", cb_pa_l, cb_pa_d)
    s_pca_h = _write_text(
        r_pca / "cpp/host.cpp", 'const char* k_nm() { return "pure_ar_live_kern"; }\n'
    )
    o_pca_h = _compile_obj(cxx, s_pca_h, b_pca / "host.o", opt="-O2")
    g_pca = build_native_graph(
        b_pca, r_pca, ninja_deps_text=_ninja_deps([(o_pca_h, [s_pca_h])], b_pca)
    )
    assert (
        "cuda_kernel:pure_ar_live_kern" in g_pca.portal_to_objects
        and "cuda_kernel:pure_ar_dead_kern" not in g_pca.portal_to_objects
    )

    r_bor, b_bor = tmp_path / "r_bor", tmp_path / "b_bor"
    z_bor = _mk_zst(r_bor / "cpp/sm90_live.cubin.tar.zst", [("sm90_live.cubin", cb90)])
    sb1 = _write_text(
        r_bor / "cpp/h1.cpp",
        'extern "C" const unsigned char k1[] = {'
        + ",".join(map(str, cb90))
        + "};\nint u1() { return k1[0]; }\n",
    )
    sb2 = _write_text(
        r_bor / "cpp/h2.cpp",
        'extern "C" __attribute__((section(".nv_fatbin"))) const unsigned char k2[] = {'
        + ",".join(map(str, cb90))
        + "};\nint u2() { return k2[0]; }\n",
    )
    ob1, ob2 = (
        _compile_obj(cxx, sb1, b_bor / "h1.o", opt="-O2"),
        _compile_obj(cxx, sb2, b_bor / "h2.o", opt="-O2"),
    )
    _write_text(
        b_bor / "build.ninja",
        (
            f"build fmha.stamp cubins/sm90_live.cubin: CUSTOM_COMMAND {z_bor}\nbuild "
            f"h1.o: CXX_COMPILER {sb1} | fmha.stamp\nbuild h2.o: CXX_COMPILER "
            f"{sb2}\nbuild libm.so: CXX_SHARED_LIBRARY_LINKER h1.o h2.o\n"
        ),
    )
    assert (
        build_native_graph(
            b_bor, r_bor, ninja_deps_text=_ninja_deps([(ob1, [sb1]), (ob2, [sb2])], b_bor)
        ).incomplete_host_reason
        == "unproven_cubin_ownership:h2.o"
    )

    # Verify 2-TU submodule local callback deps, split-TU base virtual method via `_ZTV`,
    # sibling `.so` static hook escape, and pure-data `PyModuleDef`
    r_p11, b_p11 = tmp_path / "r_p11", tmp_path / "b_p11"
    s11_sb = _write_text(r_p11 / "cpp/secret_boot.cpp", "int secret_boot() { return 1; }\n")
    s11_da = _write_text(r_p11 / "cpp/def_arch.cpp", "int is_arch_built(int x) { return x; }\n")
    s11_su = _write_text(
        r_p11 / "cpp/sub_bind.cpp",
        "#include <cstdlib>\n"
        + (
            "namespace nanobind { struct module_ {}; namespace detail { void "
            "nb_func_new(const void*); } template<class R, class A> void "
            "def(module_&, const char*, R(*fn)(A)) { const void* d[2] = "
            "{reinterpret_cast<const void*>(fn), nullptr}; "
            "detail::nb_func_new(d); } }\n"
        )
        + "int secret_boot(); int is_arch_built(int);\n"
        + (
            "static int cmp_arch(const void* a, const void* b) { "
            "(void)secret_boot(); return *static_cast<const int*>(a) - "
            "*static_cast<const int*>(b); }\n"
        )
        + (
            "void init_sub11(nanobind::module_& m) { int arr[2] = {2, 1}; "
            'std::qsort(arr, 2, sizeof(int), &cmp_arch); nanobind::def(m, "op", '
            "&is_arch_built); }\n"
        ),
    )
    s11_mn = _write_text(
        r_p11 / "cpp/main_bind.cpp",
        py_h
        + (
            "namespace nanobind { struct module_ {}; }\nvoid "
            "init_sub11(nanobind::module_&); static int ex11(void*) { "
            "nanobind::module_ m{}; init_sub11(m); return 0; }\n"
        )
        + (
            "static FakeSlot sl[] = {{2, reinterpret_cast<void*>(&ex11)}, {0, "
            'nullptr}}; static FakeMod df = {{1,0,0,0,0}, "m", nullptr, 0, '
            'nullptr, sl}; extern "C" void* PyInit_m11() { return '
            "PyModuleDef_Init(&df); }\n"
        ),
    )
    o11 = [
        (
            _compile_obj(
                cxx, s, b_p11 / f"{s.stem}.o", "-fno-plt", "-ffunction-sections", opt="-O2"
            ),
            [s],
        )
        for s in (s11_sb, s11_da, s11_su, s11_mn)
    ]
    rep11 = b_p11 / ".cmake/api/v1/reply"
    _write_codemodel_reply(
        b_p11,
        [
            _write_target_json(
                rep11,
                "c::@1",
                "SHARED_LIBRARY",
                ["cpp/secret_boot.cpp", "cpp/def_arch.cpp"],
                ["secret_boot.o", "def_arch.o", "libc.so"],
            ),
            _write_target_json(
                rep11,
                "m::@2",
                "MODULE_LIBRARY",
                ["cpp/sub_bind.cpp", "cpp/main_bind.cpp"],
                ["sub_bind.o", "main_bind.o", "m11.so"],
                ["c::@1"],
            ),
        ],
        src_root=r_p11,
    )
    g11 = build_native_graph(b_p11, r_p11, ninja_deps_text=_ninja_deps(o11, b_p11))
    assert (
        "cpp/secret_boot.cpp" in g11.dlopen_initializer_files
        and "cpp/def_arch.cpp" not in g11.dlopen_initializer_files
    )

    r_p12, b_p12 = tmp_path / "r_p12", tmp_path / "b_p12"
    h12 = "struct Base { virtual ~Base(); virtual int boot(int); }; struct Der : Base { int boot(int) override; };\n"
    s12_dt = _write_text(r_p12 / "cpp/base_dtor.cpp", h12 + "Base::~Base() {}\n")
    s12_bb = _write_text(
        r_p12 / "cpp/base_boot.cpp", h12 + "int Base::boot(int x) { return x + 1; }\n"
    )
    s12_dr = _write_text(
        r_p12 / "cpp/der_impl.cpp", h12 + "int Der::boot(int x) { return x + 2; }\n"
    )
    s12_dp = _write_text(
        r_p12 / "cpp/disp.cpp", h12 + "int run_b12(Base* b, int x) { return b->boot(x); }\n"
    )
    o12 = [
        (
            _compile_obj(
                cxx, s, b_p12 / f"{s.stem}.o", "-fno-plt", "-ffunction-sections", opt="-O2"
            ),
            [s],
        )
        for s in (s12_dt, s12_bb, s12_dr, s12_dp)
    ]
    g12 = build_native_graph(b_p12, r_p12, ninja_deps_text=_ninja_deps(o12, b_p12))
    assert {"cpp/base_boot.cpp", "cpp/der_impl.cpp", "cpp/disp.cpp"} <= g12.files_for_portal(
        "sym:_Z7run_b12P4Basei"
    )

    r_d3, b_d3 = tmp_path / "r_d3", tmp_path / "b_d3"
    sd3_b = _write_text(
        r_d3 / "cpp/base.cpp",
        (
            "static int (*s_hk)() = nullptr; void set_hk(int(*f)()) { s_hk = f; "
            "} int run_hk() { return s_hk ? s_hk() : 0; }\n"
        ),
    )
    sd3_l = _write_text(r_d3 / "cpp/leaf.cpp", "int leaf_d3() { return 7; }\n")
    sd3_p = _write_text(
        r_d3 / "cpp/plug.cpp",
        "void set_hk(int(*)()); int leaf_d3(); void init_plug() { set_hk(&leaf_d3); }\n",
    )
    sd3_m = _write_text(
        r_d3 / "cpp/mod.cpp",
        py_h
        + (
            "int run_hk(); static int exd3(void*) { return run_hk(); }\nstatic "
            "FakeSlot sl[] = {{2, reinterpret_cast<void*>(&exd3)}, {0, "
            'nullptr}}; static FakeMod df = {{1,0,0,0,0}, "m", nullptr, 0, '
            'nullptr, sl}; extern "C" void* PyInit_md3() { return '
            "PyModuleDef_Init(&df); }\n"
        ),
    )
    od3 = [
        (
            _compile_obj(
                cxx, s, b_d3 / f"{s.stem}.o", "-fno-plt", "-ffunction-sections", opt="-O2"
            ),
            [s],
        )
        for s in (sd3_b, sd3_l, sd3_p, sd3_m)
    ]
    repd3 = b_d3 / ".cmake/api/v1/reply"
    _write_codemodel_reply(
        b_d3,
        [
            _write_target_json(
                repd3, "b::@1", "SHARED_LIBRARY", ["cpp/base.cpp"], ["base.o", "libbase.so"]
            ),
            _write_target_json(
                repd3,
                "p::@2",
                "SHARED_LIBRARY",
                ["cpp/leaf.cpp", "cpp/plug.cpp"],
                ["leaf.o", "plug.o", "libplug.so"],
                ["b::@1"],
            ),
            _write_target_json(
                repd3, "m::@3", "MODULE_LIBRARY", ["cpp/mod.cpp"], ["mod.o", "md3.so"], ["b::@1"]
            ),
        ],
        src_root=r_d3,
    )
    assert (
        build_native_graph(
            b_d3, r_d3, ninja_deps_text=_ninja_deps(od3, b_d3)
        ).incomplete_host_reason
        == "unresolved_pyinit_descriptor:base.o"
    )

    r_p5, b_p5 = tmp_path / "r_p5", tmp_path / "b_p5"
    sp5_bl = _write_text(r_p5 / "cpp/boot_leaf.cpp", "int boot_leaf(void*) { return 0; }\n")
    sp5_dc = _write_text(
        r_p5 / "cpp/def_c_fn.cpp", "void* def_c_fn(void*, void*) { return nullptr; }\n"
    )
    sp5_ds = _write_text(
        r_p5 / "cpp/desc.cpp",
        py_h
        + (
            "int boot_leaf(void*); void* def_c_fn(void*, void*); static const "
            'FakeMeth ms[] = {{"op", &def_c_fn, 1, nullptr}, {nullptr, nullptr, '
            "0, nullptr}}; static const FakeSlot sl[] = {{2, "
            "reinterpret_cast<void*>(&boot_leaf)}, {0, nullptr}}; extern const "
            'FakeMod ext_cdef = {{1,0,0,0,0}, "m", nullptr, 0, '
            "const_cast<FakeMeth*>(ms), const_cast<FakeSlot*>(sl)};\n"
        ),
    )
    sp5_in = _write_text(
        r_p5 / "cpp/init.cpp",
        py_h
        + (
            'extern const FakeMod ext_cdef; extern "C" void* PyInit_mp5() { '
            "return PyModuleDef_Init(const_cast<FakeMod*>(&ext_cdef)); }\n"
        ),
    )
    op5 = [
        (_compile_obj(cxx, s, b_p5 / f"{s.stem}.o", "-fno-plt", opt="-O2"), [s])
        for s in (sp5_bl, sp5_dc, sp5_ds, sp5_in)
    ]
    gp5 = build_native_graph(b_p5, r_p5, ninja_deps_text=_ninja_deps(op5, b_p5))
    assert (
        gp5.incomplete_host_reason == ""
        and "cpp/boot_leaf.cpp" in gp5.dlopen_initializer_files
        and "cpp/def_c_fn.cpp" not in gp5.dlopen_initializer_files
    )

    # Real `<pybind11/pybind11.h>` + `<Python.h>` multi-TU without `-ffunction-sections`,
    # `pthread_once` before `def`, and 2-arg `Base*` vptr dispatch
    r_po, b_po = tmp_path / "r_po", tmp_path / "b_po"
    s_po_s = _write_text(r_po / "cpp/sec_once.cpp", 'extern "C" void sec_once() {}\n')
    s_po_d = _write_text(r_po / "cpp/def_op.cpp", "int def_op_fn(int x) { return x + 1; }\n")
    s_po_v = _write_text(
        r_po / "cpp/vdisp2.cpp",
        (
            "struct Base { virtual ~Base() = default; virtual int f(int) = 0; "
            "}; int run_b2arg(Base* b, int x) { return b->f(x); }\n"
        ),
    )
    s_po_m = _write_text(
        r_po / "cpp/po_mod.cpp",
        'extern "C" void sec_once(); int def_op_fn(int); struct Base { '
        "virtual ~Base() = default; virtual int f(int) = 0; }; int "
        "run_b2arg(Base*, int);\n"
        "namespace { struct D2 : Base { int f(int x) override { return x; } }; }\n"
        'struct once_t { int v; }; static once_t g_o = {0}; extern "C" int '
        'pthread_once(once_t*, void(*)()); extern "C" void* '
        "PyModuleDef_Init(void*);\n"
        "namespace nanobind { namespace detail { void nb_func_new(const "
        "void*); template<class F> void fc(F) { auto tr = [](void*) -> int "
        "{ return def_op_fn(1); }; int(*fp)(void*) = tr; const void* d[1] = "
        "{reinterpret_cast<const void*>(fp)}; nb_func_new(d); } } "
        "template<class F> void def(const char*, F f) { detail::fc(f); } }\n"
        "int uncalled_same_sec() { return def_op_fn(9); }\n"
        "struct S { int s; void* v; }; static int ex_po(void*) { D2 d; "
        "(void)run_b2arg(&d, 2); pthread_once(&g_o, &sec_once); "
        'nanobind::def("op", [](int x) { return def_op_fn(x); }); return 0; '
        "}\n"
        "static S sl_po[] = {{2, reinterpret_cast<void*>(&ex_po)}, {0, "
        "nullptr}}; struct MD { long a[8]; void* m; S* s; }; static MD "
        "md_po = {{0}, nullptr, sl_po};\n"
        'extern "C" void* PyInit__po() { return PyModuleDef_Init(&md_po); }\n',
    )
    tus_po = (s_po_s, s_po_d, s_po_v, s_po_m)
    o_po = [
        (_compile_obj(cxx, s, b_po / f"{s.stem}.o", "-fno-plt", opt="-O2"), [s]) for s in tus_po
    ]
    rep_po = b_po / ".cmake/api/v1/reply"
    _write_codemodel_reply(
        b_po,
        [
            _write_target_json(
                rep_po,
                "c::@1",
                "SHARED_LIBRARY",
                ["cpp/sec_once.cpp", "cpp/def_op.cpp", "cpp/vdisp2.cpp"],
                ["sec_once.o", "def_op.o", "vdisp2.o", "libc.so"],
            ),
            _write_target_json(
                rep_po,
                "m::@2",
                "MODULE_LIBRARY",
                ["cpp/po_mod.cpp"],
                ["po_mod.o", "_po.so"],
                ["c::@1"],
            ),
        ],
        src_root=r_po,
    )
    g_po = build_native_graph(b_po, r_po, ninja_deps_text=_ninja_deps(o_po, b_po))
    assert (
        g_po.incomplete_host_reason == ""
        and {"cpp/sec_once.cpp", "cpp/vdisp2.cpp", "cpp/po_mod.cpp"}
        <= g_po.dlopen_initializer_files
        and "cpp/def_op.cpp" not in g_po.dlopen_initializer_files
    )

    import os
    import sys
    import sysconfig

    py_inc = Path(sysconfig.get_path("include") or "")
    uv_root = Path(os.environ.get("UV_CACHE_DIR", Path.home() / ".cache/uv")) / "archive-v0"
    pb_cands = [
        *(Path(p) / sub for p in sys.path for sub in ("pybind11/include", "torch/include")),
        *(
            (
                u / sub
                for u in sorted(uv_root.glob("*"))
                for sub in ("pybind11/include", "torch/include")
            )
            if uv_root.is_dir()
            else ()
        ),
    ]
    pb_inc = next((c for c in pb_cands if (c / "pybind11/pybind11.h").is_file()), None)
    if (py_inc / "Python.h").is_file() and pb_inc is not None:
        r_rpb, b_rpb = tmp_path / "r_rpb", tmp_path / "b_rpb"
        s_rpb_b = _write_text(r_rpb / "cpp/rpb_boot.cpp", "int rpb_boot() { return 42; }\n")
        s_rpb_o = _write_text(
            r_rpb / "cpp/rpb_op.cpp", "int rpb_deferred_op(int x) { return x + 1; }\n"
        )
        s_rpb_s = _write_text(
            r_rpb / "cpp/rpb_sub.cpp",
            (
                "#include <pybind11/pybind11.h>\nint rpb_deferred_op(int);\nvoid "
                'init_rpb_sub(pybind11::module_& m) { m.def("op", [](int x) { '
                '(void)pybind11::module_::import("builtins"); return '
                "rpb_deferred_op(x); }); }\n"
            ),
        )
        s_rpb_m = _write_text(
            r_rpb / "cpp/rpb_main.cpp",
            (
                "#include <pybind11/pybind11.h>\nint rpb_boot(); void "
                "init_rpb_sub(pybind11::module_&);\nPYBIND11_MODULE(_rpb, m) { "
                'm.attr("V") = rpb_boot(); init_rpb_sub(m); }\n'
            ),
        )
        tus_rpb = (s_rpb_b, s_rpb_o, s_rpb_s, s_rpb_m)
        o_rpb = [
            (
                _compile_obj(
                    cxx,
                    s,
                    b_rpb / f"{s.stem}.o",
                    f"-I{py_inc}",
                    f"-I{pb_inc}",
                    "-fno-plt",
                    opt="-O2",
                ),
                [s],
            )
            for s in tus_rpb
        ]
        rep_rpb = b_rpb / ".cmake/api/v1/reply"
        _write_codemodel_reply(
            b_rpb,
            [
                _write_target_json(
                    rep_rpb,
                    "c::@1",
                    "SHARED_LIBRARY",
                    ["cpp/rpb_boot.cpp", "cpp/rpb_op.cpp"],
                    ["rpb_boot.o", "rpb_op.o", "librpb.so"],
                ),
                _write_target_json(
                    rep_rpb,
                    "m::@2",
                    "MODULE_LIBRARY",
                    ["cpp/rpb_sub.cpp", "cpp/rpb_main.cpp"],
                    ["rpb_sub.o", "rpb_main.o", "_rpb.so"],
                    ["c::@1"],
                ),
            ],
            src_root=r_rpb,
        )
        g_rpb = build_native_graph(b_rpb, r_rpb, ninja_deps_text=_ninja_deps(o_rpb, b_rpb))
        assert (
            g_rpb.incomplete_host_reason == ""
            and {"cpp/rpb_boot.cpp", "cpp/rpb_sub.cpp", "cpp/rpb_main.cpp"}
            <= g_rpb.dlopen_initializer_files
            and "cpp/rpb_op.cpp" not in g_rpb.dlopen_initializer_files
        )

    r_uc, b_uc = tmp_path / "r_uc", tmp_path / "b_uc"
    s_uc = _write_text(
        r_uc / "cpp/uc.cpp",
        (
            'extern "C" int custom_plugin_boot(void);\nextern "C" void* '
            'PyModuleDef_Init(void*);\nstatic long md_u[10] = {0};\nextern "C" '
            "void* PyInit__uc() { (void)custom_plugin_boot(); return "
            "PyModuleDef_Init(md_u); }\n"
        ),
    )
    o_uc = _compile_obj(cxx, s_uc, b_uc / "uc.o", opt="-O2")
    rep_uc = b_uc / ".cmake/api/v1/reply"
    _write_codemodel_reply(
        b_uc,
        [
            _write_target_json(
                rep_uc, "uc::@1", "MODULE_LIBRARY", ["cpp/uc.cpp"], ["uc.o", "_uc.so"]
            )
        ],
        src_root=r_uc,
    )
    assert (
        build_native_graph(
            b_uc, r_uc, ninja_deps_text=_ninja_deps([(o_uc, [s_uc])], b_uc)
        ).incomplete_host_reason
        != ""
    )
