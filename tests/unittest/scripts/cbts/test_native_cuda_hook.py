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
"""Standalone regression tests for `cbts_cuda_hook.c` preload interposition and graph tracking."""

from __future__ import annotations

import os
import re
import shutil
import sqlite3
import subprocess
from pathlib import Path
from typing import Mapping, Sequence

import pytest
from click.testing import CliRunner

__extra_import_path__ = ["~/jenkins/scripts/cbts"]
import cbts.coverage.collection.compact_db as _hook_compact_db_mod
from cbts.command.coverage.collection.pystart_report import main as pystart_report_main
from cbts.coverage.collection.compact_db import write_leaf_database
from cbts.coverage.collection.native_runtime import build_cuda_preload_hook

_HOOK_TEST_REPO_ROOT = Path(__file__).resolve().parents[4]
_HOOK_C_SRC = (
    _HOOK_TEST_REPO_ROOT / "jenkins/scripts/cbts/cbts/coverage/collection/cbts_cuda_hook.c"
)

pytestmark = pytest.mark.cpu_only


def _detect_sqlite_needs_uri() -> bool:
    with sqlite3.connect(":memory:") as con:
        return "USE_URI" not in {r[0] for r in con.execute("PRAGMA compile_options")}


_SQLITE_NEEDS_URI = _detect_sqlite_needs_uri()


@pytest.fixture(autouse=True)
def _hook_sqlite_uri_compat(monkeypatch: pytest.MonkeyPatch) -> None:
    if _SQLITE_NEEDS_URI:
        real_connect = sqlite3.connect
        monkeypatch.setattr(
            _hook_compact_db_mod.sqlite3,
            "connect",
            lambda db, *a, **kw: real_connect(db, *a, **{"uri": True, **kw}),
        )


def _hook_find_cc() -> str:
    cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
    if not cc:
        if os.environ.get("CBTS_REQUIRE_NATIVE_PROBES") == "1" and not os.environ.get(
            "CBTS_PREBUILT_NATIVE_DIR"
        ):
            pytest.fail("C compiler required when CBTS_REQUIRE_NATIVE_PROBES=1")
        pytest.skip("C compiler required")
    return cc


@pytest.fixture(scope="module")
def _shared_hook_so(tmp_path_factory: pytest.TempPathFactory) -> Path:
    if not os.environ.get("CBTS_PREBUILT_NATIVE_DIR"):
        _hook_find_cc()
    return build_cuda_preload_hook(tmp_path_factory.mktemp("hook_so") / "libcbts_cuda_hook.so")


def _hook_clean_env(
    *, preload_libs: Sequence[str | Path] = (), extra_env: Mapping[str, str] | None = None
) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("CBTS_")}
    unrelated = [
        item
        for tok in env.get("LD_PRELOAD", "").split(":")
        for item in tok.split()
        if item and "libcbts_cuda_hook" not in os.path.basename(item)
    ]
    merged = [str(p) for p in preload_libs if p] + unrelated
    if merged:
        env["LD_PRELOAD"] = ":".join(merged)
    else:
        env.pop("LD_PRELOAD", None)
    if extra_env:
        env.update(extra_env)
    return env


_C_PRELUDE = r"""
#define _GNU_SOURCE
#include <assert.h>
#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct { unsigned int x, y, z; } dim3_t;
typedef struct {
    void* func; dim3_t gridDim, blockDim; unsigned int sharedMemBytes; void **kernelParams, **extra;
} cudaKernelNodeParams_t;
typedef struct { int result; void *errorNode, *errorFromNode; } graphExecUpdateResultInfo_t;
typedef struct {
    unsigned gx, gy, gz, bx, by, bz, smem; void *hStream, *attrs; unsigned numAttrs;
} CUlaunchConfig_t;
typedef struct {
    void* func; unsigned gx, gy, gz, bx, by, bz, smem; void **kp, **ex, *kern, *ctx; unsigned char pad[64];
} KParamsV2_t;

typedef struct {
    size_t (*drain)(char*, size_t);
    int (*ov)(void), (*loss)(void), (*ready)(void);
    void (*sim_launch)(const char*, void*), (*sim_glaunch)(void*), (*disable_fn)(void);
    int (*rt_launch)(const void*, dim3_t, dim3_t, void**, size_t, void*);
    int (*rt_beg)(void*, int), (*rt_end)(void*, void**);
    int (*rt_inst)(void**, void*, unsigned long long);
    int (*rt_glaunch)(void*, void*), (*rt_gl_ptsz)(void*, void*), (*drv_gl_ptsz)(void*, void*);
    int (*rt_edestroy)(void*);
} cbts_test_api_t;

static inline cbts_test_api_t load_cbts_api(void) {
    cbts_test_api_t a = {
        .drain = dlsym(RTLD_DEFAULT, "cbts_cuda_drain_kernels"),
        .ov = dlsym(RTLD_DEFAULT, "cbts_cuda_consume_overflow"),
        .loss = dlsym(RTLD_DEFAULT, "cbts_cuda_consume_loss"),
        .ready = dlsym(RTLD_DEFAULT, "cbts_cuda_probe_ready"),
        .sim_launch = dlsym(RTLD_DEFAULT, "cbts_cuda_simulate_launch"),
        .sim_glaunch = dlsym(RTLD_DEFAULT, "cbts_cuda_simulate_graph_launch"),
        .disable_fn = dlsym(RTLD_DEFAULT, "cbts_cuda_disable_in_process"),
        .rt_launch = dlsym(RTLD_DEFAULT, "cudaLaunchKernel"),
        .rt_beg = dlsym(RTLD_DEFAULT, "cudaStreamBeginCapture"),
        .rt_end = dlsym(RTLD_DEFAULT, "cudaStreamEndCapture"),
        .rt_inst = dlsym(RTLD_DEFAULT, "cudaGraphInstantiateWithFlags"),
        .rt_glaunch = dlsym(RTLD_DEFAULT, "cudaGraphLaunch"),
        .rt_gl_ptsz = dlsym(RTLD_DEFAULT, "cudaGraphLaunch_ptsz"),
        .drv_gl_ptsz = dlsym(RTLD_DEFAULT, "cuGraphLaunch_ptsz"),
        .rt_edestroy = dlsym(RTLD_DEFAULT, "cudaGraphExecDestroy"),
    };
    return a;
}
"""


def _build_c(
    tmp_path: Path, name: str, code: str, *, shared: bool = False, flags: Sequence[str] = ()
) -> Path:
    cc = _hook_find_cc()
    src = tmp_path / f"{name}.c"
    out = tmp_path / (f"lib{name}.so" if shared else name)
    src.write_text(_C_PRELUDE + "\n" + code, encoding="utf-8")
    sh_flags = ["-shared", "-fPIC"] if shared else ["-ldl"]
    subprocess.run([cc, "-std=c11", "-O2", *sh_flags, str(src), *flags, "-o", str(out)], check=True)
    return out


def _run_bin(
    exe: Path,
    *args: str | Path,
    preload: Sequence[str | Path] = (),
    extra_env: Mapping[str, str] | None = None,
    check: bool = True,
    timeout: int = 15,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(exe), *(str(a) for a in args)],
        env=_hook_clean_env(preload_libs=preload, extra_env=extra_env),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=check,
    )


def test_cuda_hook_license_header_strict_build_and_exported_abi(tmp_path: Path) -> None:
    """Verify Apache-2.0 header, strict C11 build, and exact exported symbol table."""
    raw_text = _HOOK_C_SRC.read_text(encoding="utf-8")
    assert raw_text.startswith("/*\n")
    first_comment = raw_text[: raw_text.index("*/") + 2]
    for required_line in (
        "SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION",
        "SPDX-License-Identifier: Apache-2.0",
        'Licensed under the Apache License, Version 2.0 (the "License");',
        "http://www.apache.org/licenses/LICENSE-2.0",
        "WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.",
        "limitations under the License.",
    ):
        assert required_line in first_comment
    stripped_lines = [
        "" if not s.strip("*") else (s[2:] if s.startswith("* ") else s)
        for raw_ln in first_comment.splitlines()
        if (s := raw_ln.strip()) == "*" or s.strip("*/")
    ]
    paragraphs = [" ".join(p.split()) for p in "\n".join(stripped_lines).split("\n\n") if p.strip()]
    assert len(paragraphs) == 4, f"Expected 4 clean license paragraphs, got: {paragraphs}"

    hook_so = tmp_path / "libcbts_cuda_hook.so"
    cc_raw = (
        os.environ.get("CC") or shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
    )
    if os.environ.get("CBTS_PREBUILT_NATIVE_DIR") and not cc_raw:
        build_cuda_preload_hook(hook_so)
    else:
        if prebuilt := os.environ.get("CBTS_PREBUILT_NATIVE_DIR"):
            if not (Path(prebuilt) / "libcbts_cuda_hook.so").is_file():
                pytest.fail(f"CBTS_PREBUILT_NATIVE_DIR={prebuilt!r} missing libcbts_cuda_hook.so")
        cc = _hook_find_cc()
        strict_flags = "-std=c11 -Wall -Wextra -Werror -O2 -shared -fPIC".split()
        comp = subprocess.run(
            [cc, *strict_flags, str(_HOOK_C_SRC), "-o", str(hook_so), "-ldl", "-lpthread"],
            capture_output=True,
            text=True,
        )
        assert comp.returncode == 0 and comp.stderr.strip() == "", (
            f"Strict C11 build:\n{comp.stderr}"
        )
        hook_o0 = tmp_path / "libcbts_cuda_hook_o0.so"
        comp_o0 = subprocess.run(
            [
                cc,
                *"-std=c11 -Wall -Wextra -Werror -O0 -shared -fPIC".split(),
                str(_HOOK_C_SRC),
                "-o",
                str(hook_o0),
                "-ldl",
                "-lpthread",
            ],
            capture_output=True,
            text=True,
        )
        assert comp_o0.returncode == 0 and comp_o0.stderr.strip() == "", (
            f"Strict -O0 C11 build:\n{comp_o0.stderr}"
        )

    if nm := shutil.which("nm"):
        nm_out = subprocess.check_output([nm, "-D", "--defined-only", str(hook_so)], text=True)
        t_syms = {p[2] for ln in nm_out.splitlines() if len(p := ln.split()) >= 3 and p[1] == "T"}
        assert len(t_syms) == 128
        for must_have in (
            "cbts_cuda_hook_abi_version",
            "cbts_cuda_consume_loss",
            "cbts_cuda_consume_overflow",
            "cbts_cuda_drain_kernels",
            "cudaGraphExecKernelNodeSetParams",
            "cudaLaunchHostFunc_v2",
            "cudaLaunchHostFunc_v2_ptsz",
            "cudaGraphLaunch_ptsz",
            "cuGraphLaunch_ptsz",
            "cuGraphAddKernelNode_v2",
            "cuGraphExecUpdate_v2",
            "cuGetProcAddress",
            "cuGetProcAddress_v2",
            "dlsym",
            "dlvsym",
        ):
            assert must_have in t_syms


def test_cuda_hook_missing_provider_errors_rtld_local_retention_and_sticky_last_error(
    tmp_path: Path, _shared_hook_so: Path
) -> None:
    """Verify missing-provider errors preserve outputs, RTLD_LOCAL retention, and sticky error."""
    rt_so = _build_c(
        tmp_path,
        "local_cudart",
        r"""
static int s_last_err = 0, s_fail_next = 0, s_fail_destroy = 0, s_upd_mode = 0;
static int s_gk_calls = 0, s_peek_calls = 0, s_clr_calls = 0;
static const void* s_cap_fn = NULL;
void mock_rt_set_last_error(int e) { s_last_err = e; }
void mock_rt_set_fail_launch(int f) { s_fail_next = f; }
void mock_rt_set_fail_destroy(int f) { s_fail_destroy = f; }
void mock_rt_set_upd_mode(int m) { s_upd_mode = m; }
int cudaRuntimeGetVersion(int* v) { if (v) *v = 11080; return 0; }
int mock_rt_raw_err(void) { return s_last_err; }
int mock_rt_query_counts(void) { return s_gk_calls + s_peek_calls + s_clr_calls; }
int cudaPeekAtLastError(void) { s_peek_calls++; return s_last_err; }
int cudaGetLastError(void) { s_clr_calls++; int prev = s_last_err; s_last_err = 0; return prev; }
int __cudaGetKernel(void** out_kern, const void* host_func) {
    (void)out_kern; (void)host_func; s_gk_calls++; s_last_err = 98; return 98;
}
int cudaGetKernel(void** out_kern, const void* host_func) { return __cudaGetKernel(out_kern, host_func); }
int cudaLaunchKernel(const void* f, dim3_t g, dim3_t b, void** a, size_t sm, void* s) {
    (void)f; (void)g; (void)b; (void)a; (void)sm; (void)s;
    s_cap_fn = f;
    return s_fail_next ? 701 : 0;
}
int cudaStreamBeginCapture(void* s, int mode) { (void)s; (void)mode; return 0; }
int cudaStreamEndCapture(void* s, void** pg) { (void)s; *pg = (void*)0x4100; return 0; }
int cudaGraphAddKernelNode(void** pn, void* g, const void* d, size_t nd, const cudaKernelNodeParams_t* p) {
    (void)g; (void)d; (void)nd; (void)p; if (pn) *pn = (void*)0x4199; return 0;
}
int cudaGraphInstantiateWithFlags(void** pe, void* g, unsigned long long fl) {
    (void)g; (void)fl; *pe = (void*)0x5100; return 0;
}
int cudaGraphExecUpdate(void* ge, void* g, void* en, int* ur) {
    (void)ge; (void)g; (void)en;
    if (s_upd_mode == 1) return 702;
    if (ur) *ur = (s_upd_mode == 2) ? 3 : 0;
    return 0;
}
int cudaGraphLaunch(void* e, void* s) { (void)e; (void)s; return 0; }
int cudaGraphExecDestroy(void* e) { (void)e; return s_fail_destroy ? 400 : 0; }
int cudaGraphGetNodes(void* g, void** nodes, size_t* num) {
    if (g == (void*)0x4102) { *num = 0; return 0; }
    if (g != (void*)0x4100) return 1;
    if (nodes) nodes[0] = (void*)0x4101;
    *num = 1; return 0;
}
int cudaGraphNodeGetType(void* n, int* t) { (void)n; *t = 0; return 0; }
int cudaGraphKernelNodeGetParams(void* n, cudaKernelNodeParams_t* p) {
    (void)n; memset(p, 0, sizeof(*p)); p->func = (void*)s_cap_fn; return 0;
}
""",
        shared=True,
    )
    drv_so = _build_c(
        tmp_path,
        "local_cuda",
        "int cuKernelGetName(const char** name, void* k) { *name = (const char*)k; return 0; }\n",
        shared=True,
    )
    bin_exe = _build_c(
        tmp_path,
        "check_23",
        r"""
void rtld_local_fatbin_kern(void) {}
void rtld_local_second_kern(void) {}
void retained_provider_cap_kern(void) {}
void stale_destroyed_src_kern(void) {}
int main(int argc, char** argv) {
    (void)argc;
    cbts_test_api_t a = load_cbts_api();
    int (*drv_end)(void*, void**) = dlsym(RTLD_DEFAULT, "cuStreamEndCapture");
    int (*gpa1)(const char*, void**, int, uint64_t) = dlsym(RTLD_DEFAULT, "cuGetProcAddress");
    int (*gpa2)(const char*, void**, int, uint64_t, int*) = dlsym(RTLD_DEFAULT, "cuGetProcAddress_v2");

    dim3_t d1 = {1, 1, 1};
    void *sentinel_g = (void*)0xCAFEBABEULL, *sentinel_fn = (void*)0xDEADC0DEULL;
    int sentinel_st = 777;
    assert(a.rt_launch("hidden_kern", d1, d1, NULL, 0, NULL) == 302);
    assert(a.rt_end(NULL, &sentinel_g) == 302 && sentinel_g == (void*)0xCAFEBABEULL);
    assert(drv_end(NULL, &sentinel_g) == 500 && sentinel_g == (void*)0xCAFEBABEULL);
    assert(gpa1("cuLaunchKernel", &sentinel_fn, 12000, 0) == 500 && sentinel_fn == (void*)0xDEADC0DEULL);
    assert(gpa2("cuLaunchKernel", &sentinel_fn, 12000, 0, &sentinel_st) == 500);
    assert(sentinel_fn == (void*)0xDEADC0DEULL && sentinel_st == 777);

    char buf[4096];
    assert(a.drain(buf, sizeof(buf)) == 0 && a.ov() == 0 && a.loss() == 0);

    void *h_rt = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL), *h_drv = dlopen(argv[2], RTLD_NOW | RTLD_LOCAL);
    assert(h_rt && h_drv);
    void (*set_err)(int) = dlsym(h_rt, "mock_rt_set_last_error");
    void (*set_fail_launch)(int) = dlsym(h_rt, "mock_rt_set_fail_launch");
    void (*set_fail_destroy)(int) = dlsym(h_rt, "mock_rt_set_fail_destroy");
    void (*set_upd_mode)(int) = dlsym(h_rt, "mock_rt_set_upd_mode");
    int (*rt_add_kern)(void**, void*, const void*, size_t, const cudaKernelNodeParams_t*) =
        dlsym(RTLD_DEFAULT, "cudaGraphAddKernelNode");
    int (*rt_upd)(void*, void*, void*, int*) = dlsym(RTLD_DEFAULT, "cudaGraphExecUpdate");
    int (*raw_err)(void) = dlsym(h_rt, "mock_rt_raw_err");
    int (*q_cnt)(void) = dlsym(h_rt, "mock_rt_query_counts");

    set_fail_launch(1);
    assert(a.rt_launch((const void*)&rtld_local_fatbin_kern, d1, d1, NULL, 0, NULL) == 701);
    assert(a.drain(buf, sizeof(buf)) == 0 && a.ov() == 0 && a.loss() == 0);
    set_fail_launch(0);

    set_err(0);
    assert(a.rt_launch("unregistered_fatbin_stub", d1, d1, NULL, 0, NULL) == 0);
    assert(raw_err() == 0 && q_cnt() == 0 && a.loss() == 1 && a.ov() == 0);
    set_err(77);
    assert(a.rt_launch("unregistered_fatbin_stub", d1, d1, NULL, 0, NULL) == 0);
    assert(raw_err() == 77 && q_cnt() == 0 && a.loss() == 1 && a.ov() == 0);

    set_err(0);
    assert(a.rt_launch((const void*)&rtld_local_fatbin_kern, d1, d1, NULL, 0, NULL) == 0 && raw_err() == 0);
    set_err(77);
    assert(a.rt_launch((const void*)&rtld_local_second_kern, d1, d1, NULL, 0, NULL) == 0);
    assert(raw_err() == 77 && q_cnt() == 0);
    set_err(0);

    dlclose(h_rt);
    dlclose(h_drv);
    assert(a.drain(buf, sizeof(buf)) > 0);
    assert(strstr(buf, "cuda_kernel:rtld_local_fatbin_kern\n") != NULL);
    assert(strstr(buf, "cuda_kernel:rtld_local_second_kern\n") != NULL);

    assert(a.rt_beg(NULL, 0) == 0);
    assert(a.rt_launch((const void*)&retained_provider_cap_kern, d1, d1, NULL, 0, NULL) == 0);
    void *cap_g = NULL, *ge = NULL;
    assert(a.rt_end(NULL, &cap_g) == 0 && cap_g == (void*)0x4100);
    assert(a.rt_inst(&ge, cap_g, 0) == 0 && ge == (void*)0x5100);
    a.drain(buf, sizeof(buf));

    set_fail_destroy(1);
    assert(a.rt_edestroy(ge) == 400 && a.rt_glaunch(ge, NULL) == 0);
    assert(a.drain(buf, sizeof(buf)) > 0 && strcmp(buf, "cuda_kernel:retained_provider_cap_kern\n") == 0);
    assert(a.loss() == 0);

    int ur = 0;
    cudaKernelNodeParams_t stale_kp = {0};
    stale_kp.func = (void*)&stale_destroyed_src_kern;
    assert(rt_add_kern(NULL, (void*)0xDEAD4100ULL, NULL, 0, &stale_kp) == 0);
    set_upd_mode(2);
    assert(rt_upd(ge, (void*)0xDEAD4100ULL, NULL, &ur) == 0 && ur == 3 && a.rt_glaunch(ge, NULL) == 0);
    assert(a.drain(buf, sizeof(buf)) > 0);
    assert(strcmp(buf, "cuda_kernel:retained_provider_cap_kern\n") == 0 && a.loss() == 0);
    set_upd_mode(0);
    assert(rt_upd(ge, (void*)0x4102, NULL, &ur) == 0 && ur == 0 && a.rt_glaunch(ge, NULL) == 0);
    assert(a.drain(buf, sizeof(buf)) == 0 && a.loss() == 0 && a.ov() == 0);
    assert(rt_upd(ge, (void*)0xDEAD4100ULL, NULL, &ur) == 0 && ur == 0 && a.rt_glaunch(ge, NULL) == 0);
    assert(a.drain(buf, sizeof(buf)) == 0 && a.loss() == 1 && a.ov() == 0);

    set_fail_destroy(0);
    assert(a.rt_edestroy(ge) == 0 && a.rt_glaunch(ge, NULL) == 0);
    assert(a.drain(buf, sizeof(buf)) == 0 && a.loss() == 1 && a.ov() == 0);

    char huge_name[128], small_buf[64];
    memset(huge_name, 'Q', sizeof(huge_name) - 1);
    huge_name[sizeof(huge_name) - 1] = '\0';
    a.sim_launch(huge_name, NULL);
    a.sim_launch("tiny_ok", NULL);
    assert(a.drain(small_buf, sizeof(small_buf)) > 0 && strcmp(small_buf, "cuda_kernel:tiny_ok\n") == 0);
    assert(a.ov() == 1 && a.drain(buf, sizeof(buf)) == 0);
        puts("CHECK_23_OK");
    return 0;
}
""",
        flags=["-Wl,--export-dynamic"],
    )
    assert "CHECK_23_OK" in _run_bin(bin_exe, rt_so, drv_so, preload=[_shared_hook_so]).stdout


def test_cuda_hook_gpa_stream_modes_abi_versions_two_thread_ptds_and_dlsym_wrapper(
    tmp_path: Path, _shared_hook_so: Path
) -> None:
    """Verify stream/ABI proc-address pools, concurrent PTDS capture, and dlsym interposition."""
    drv1_so = _build_c(
        tmp_path,
        "drv1",
        r"""
static _Atomic int s_drv1_launches = 0, s_v1_beg = 0, s_v2_beg = 0, s_inst_v1 = 0, s_inst_fl = 0;
static _Atomic int s_tpl_set_v1_ver = 0, s_tpl_set_v2_ver = 0;
static _Atomic uintptr_t s_next_graph = 0x6000, s_next_exec = 0x7000;
static _Atomic(void*) s_last_ptds_fn[4];
static const KParamsV2_t* s_7701_kp = NULL;
static const KParamsV2_t* s_7702_kp = NULL;
int drv1_counts(int idx) {
    int vals[7] = {s_drv1_launches, s_v1_beg, s_v2_beg, s_inst_v1, s_inst_fl, s_tpl_set_v1_ver, s_tpl_set_v2_ver};
    return vals[idx];
}
static int p1_cuFuncGetName(const char** out, void* f) {
    const char* s = (const char*)f;
    if (!s || strncmp(s, "FN:", 3) != 0) return 400;
    *out = s + 3; return 0;
}
static int p1_cuKernelGetName(const char** out, void* k) {
    const char* s = (const char*)k;
    if (!s || strncmp(s, "KN:", 3) != 0) return 400;
    *out = s + 3; return 0;
}
int cuLaunchKernel(void* f, unsigned g1, unsigned g2, unsigned g3,
    unsigned b1, unsigned b2, unsigned b3, unsigned sm, void* s, void** p, void** x) {
    (void)f;(void)g1;(void)g2;(void)g3;(void)b1;(void)b2;(void)b3;(void)sm;(void)s;(void)p;(void)x;
    static __thread void* tls_f = NULL;
    tls_f = f;
    if (!s) {
        uintptr_t idx = (s_drv1_launches++) & 3;
        s_last_ptds_fn[idx] = tls_f;
        return 0;
    }
    s_drv1_launches++; return 0;
}
int cuLaunchKernelEx(const CUlaunchConfig_t* cfg, void* f, void** p, void** x) {
    (void)cfg; (void)f; (void)p; (void)x; s_drv1_launches++; return 0;
}
static int p1_beg_v1(void* s) { (void)s; s_v1_beg++; return 0; }
static int p1_beg_v2(void* s, int m) { (void)s; (void)m; s_v2_beg++; return 0; }
static __thread void* s_tls_cap_fn = NULL;
static int p1_launch_ptds(void* f, unsigned g1, unsigned g2, unsigned g3,
    unsigned b1, unsigned b2, unsigned b3, unsigned sm, void* s, void** p, void** x) {
    (void)g1;(void)g2;(void)g3;(void)b1;(void)b2;(void)b3;(void)sm;(void)s;(void)p;(void)x;
    s_tls_cap_fn = f; s_drv1_launches++; return 0;
}
static void* s_graph_fn_slot[16];
static int p1_end_cap(void* s, void** g) {
    if (s == (void*)0x7777) { *g = (void*)0x7778; return 0; }
    uintptr_t gid = s_next_graph++;
    s_graph_fn_slot[gid & 15] = s_tls_cap_fn;
    *g = (void*)gid;
    return 0;
}
static int p1_add_kern(void** n, void* g, const void* d, size_t nd, const void* p) {
    (void)d; (void)nd;
    if (g == (void*)0x7701) s_7701_kp = (const KParamsV2_t*)p;
    if (g == (void*)0x7702) s_7702_kp = (const KParamsV2_t*)p;
    if (n) *n = (void*)0x8801;
    return 0;
}
static int p1_add_child(void** n, void* g, const void* d, size_t nd, void* cg) {
    (void)g; (void)d; (void)nd; (void)cg; if (n) *n = (void*)0x8802; return 0;
}
static int p1_tpl_set_kern(void* n, const void* p) { (void)n; (void)p; return 0; }
static int p1_get_nodes(void* g, void** nodes, size_t* num) {
    uintptr_t ug = (uintptr_t)g;
    if (ug >= 0x6000 && ug < 0x6010) {
        if (nodes) nodes[0] = (void*)(0x9000 + (ug & 15));
        *num = 1; return 0;
    }
    if (g == (void*)0x7701) { if (nodes) nodes[0] = (void*)0x9701; *num = 1; return 0; }
    if (g == (void*)0x7702) { if (nodes) nodes[0] = (void*)0x9702; *num = 1; return 0; }
    if (g == (void*)0x7709) { *num = 0; return 0; }
    if (g == (void*)0x7778) { if (nodes) { nodes[0] = (void*)0x9777; nodes[1] = (void*)0x9778; } *num = 2; return 0; }
    return 1;
}
static int p1_node_type(void* n, int* t) { *t = (n == (void*)0x9778) ? 4 : 0; return 0; }
static int p1_child_graph(void* n, void** cg) { (void)n; *cg = (void*)0x7702; return 0; }
static int p1_kern_get_v1(void* n, void* raw_p) {
    KParamsV2_t* p = (KParamsV2_t*)raw_p;
    memset(p, 0, sizeof(*p));
    if (n == (void*)0x9701 && s_7701_kp) { p->func = s_7701_kp->func; return 0; }
    return 400;
}
static int p1_kern_get_v2(void* n, KParamsV2_t* p) {
    memset(p, 0, sizeof(*p));
    uintptr_t un = (uintptr_t)n;
    if (un >= 0x9000 && un < 0x9010) { p->func = s_graph_fn_slot[un & 15]; return 0; }
    if (n == (void*)0x9701 && s_7701_kp) { p->func = s_7701_kp->func; return 0; }
    if (n == (void*)0x9702 && s_7702_kp) { *p = *s_7702_kp; return 0; }
    if (n == (void*)0x9777) { p->func = (void*)"FN:stream_cap_kern"; return 0; }
    return 400;
}
int cuGraphCreate(void** pg, unsigned fl) { (void)fl; if (pg) *pg = (void*)0x7702; return 0; }
static int p1_inst_v1(void** e, void* g, void* en, char* lb, size_t bs) {
    (void)g; (void)en; (void)lb; (void)bs; s_inst_v1++; *e = (void*)(s_next_exec++); return 0;
}
static int p1_inst_fl(void** e, void* g, unsigned long long fl) {
    (void)g; (void)fl; s_inst_fl++; *e = (void*)(s_next_exec++); return 0;
}
static int s_p1_upd_mode = 0;
void drv1_set_upd_mode(int m) { s_p1_upd_mode = m; }
static int p1_upd_v1(void* e, void* g, void* en, int* ur) {
    (void)e; (void)g; (void)en;
    if (s_p1_upd_mode == 1) return 702;
    if (ur) *ur = (s_p1_upd_mode == 2) ? 4 : 0;
    return 0;
}
static int p1_upd_v2(void* e, void* g, graphExecUpdateResultInfo_t* ri) {
    (void)e; (void)g;
    if (s_p1_upd_mode == 1) return 702;
    if (ri) ri->result = (s_p1_upd_mode == 2) ? 6 : 0;
    return 0;
}
static int p1_glaunch(void* e, void* s) { (void)e; (void)s; return 0; }

int cuGetProcAddress(const char* sym, void** pfn, int ver, uint64_t flags) {
    if (strcmp(sym, "cuMissingNullOk") == 0) { *pfn = NULL; return 0; }
    if (strcmp(sym, "cuFuncGetName") == 0) { *pfn = (void*)&p1_cuFuncGetName; return 0; }
    if (strcmp(sym, "cuKernelGetName") == 0) { *pfn = (void*)&p1_cuKernelGetName; return 0; }
    if (strcmp(sym, "cuLaunchKernel") == 0) {
        *pfn = (flags & 2ULL) ? (void*)&p1_launch_ptds : (void*)&cuLaunchKernel; return 0;
    }
    if (strcmp(sym, "cuStreamBeginCapture") == 0) {
        *pfn = (ver < 10010) ? (void*)&p1_beg_v1 : (void*)&p1_beg_v2; return 0;
    }
    if (strcmp(sym, "cuStreamEndCapture") == 0) { *pfn = (void*)&p1_end_cap; return 0; }
    if (strcmp(sym, "cuGraphAddKernelNode") == 0) { *pfn = (void*)&p1_add_kern; return 0; }
    if (strcmp(sym, "cuGraphAddChildGraphNode") == 0) { *pfn = (void*)&p1_add_child; return 0; }
    if (strcmp(sym, "cuGraphGetNodes") == 0) { *pfn = (void*)&p1_get_nodes; return 0; }
    if (strcmp(sym, "cuGraphNodeGetType") == 0) { *pfn = (void*)&p1_node_type; return 0; }
    if (strcmp(sym, "cuGraphChildGraphNodeGetGraph") == 0) { *pfn = (void*)&p1_child_graph; return 0; }
    if (strcmp(sym, "cuGraphKernelNodeGetParams") == 0) {
        *pfn = (ver >= 12000) ? (void*)&p1_kern_get_v2 : (void*)&p1_kern_get_v1; return 0;
    }
    if (strcmp(sym, "cuGraphKernelNodeSetParams") == 0) {
        if (ver < 12000) s_tpl_set_v1_ver = ver; else s_tpl_set_v2_ver = ver;
        *pfn = (void*)&p1_tpl_set_kern; return 0;
    }
    if (strcmp(sym, "cuGraphInstantiate") == 0) {
        *pfn = (ver >= 12000) ? (void*)&p1_inst_fl : (void*)&p1_inst_v1; return 0;
    }
    if (strcmp(sym, "cuGraphExecUpdate") == 0) {
        *pfn = (ver >= 12000) ? (void*)&p1_upd_v2 : (void*)&p1_upd_v1; return 0;
    }
    if (strcmp(sym, "cuGraphLaunch") == 0) { *pfn = (void*)&p1_glaunch; return 0; }
    return 500;
}
int cuGetProcAddress_v2(const char* sym, void** pfn, int ver, uint64_t flags, int* st) {
    if (strcmp(sym, "cuMissingNullOk") == 0) { *pfn = NULL; if (st) *st = 99; return 0; }
    return cuGetProcAddress(sym, pfn, ver, flags);
}
""",
        shared=True,
        flags=["-Wl,-Bsymbolic"],
    )
    drv2_so = _build_c(
        tmp_path,
        "drv2",
        r"""
static int s_drv2_launches = 0;
int drv2_launches(void) { return s_drv2_launches; }
int cuLaunchKernel(void* f, unsigned g1, unsigned g2, unsigned g3,
    unsigned b1, unsigned b2, unsigned b3, unsigned sm, void* s, void** p, void** x) {
    (void)f;(void)g1;(void)g2;(void)g3;(void)b1;(void)b2;(void)b3;(void)sm;(void)s;(void)p;(void)x;
    s_drv2_launches++; return 0;
}
""",
        shared=True,
        flags=["-Wl,-Bsymbolic"],
    )
    bin_exe = _build_c(
        tmp_path,
        "check_drv_pools",
        r"""
typedef int (*cu_launch_fn_t)(
    void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**
);
typedef struct { const char* kname; pthread_barrier_t* bar; void* out_graph; } ptds_thread_arg_t;
static int (*g_beg_ptsz_fn)(void*, int), (*g_end_ptsz_fn)(void*, void**);
static cu_launch_fn_t g_launch_ptsz_fn;

static void* ptds_worker(void* raw_arg) {
    ptds_thread_arg_t* t = (ptds_thread_arg_t*)raw_arg;
    pthread_barrier_wait(t->bar);
    assert(g_beg_ptsz_fn(NULL, 0) == 0);
    pthread_barrier_wait(t->bar);
    assert(g_launch_ptsz_fn((void*)t->kname, 1,1,1, 1,1,1, 0, NULL, NULL, NULL) == 0);
    pthread_barrier_wait(t->bar);
    assert(g_end_ptsz_fn(NULL, &t->out_graph) == 0 && t->out_graph != NULL);
    return NULL;
}

int main(int argc, char** argv) {
    (void)argc;
    cbts_test_api_t a = load_cbts_api();
    void *h1 = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL), *h2 = dlopen(argv[2], RTLD_NOW | RTLD_LOCAL);
    assert(h1 && h2);
    int (*cnt1)(int) = dlsym(h1, "drv1_counts"), (*cnt2)(void) = dlsym(h2, "drv2_launches");
    int (*gpa1)(const char*, void**, int, uint64_t) = dlsym(h1, "cuGetProcAddress");
    int (*gpa2)(const char*, void**, int, uint64_t, int*) = dlsym(h1, "cuGetProcAddress_v2");
    assert(gpa1 && gpa2);

    void* null_out = (void*)0x1234;
    int st_out = 0;
    assert(gpa2("cuMissingNullOk", &null_out, 12000, 0, &st_out) == 0 && null_out == NULL && st_out == 99);

    void *direct_launch = dlsym(RTLD_DEFAULT, "cuLaunchKernel"), *w_leg = NULL, *w_ptsz = NULL;
    assert(gpa2("cuLaunchKernel", &w_leg, 12000, 0, NULL) == 0);
    assert(gpa1("cuLaunchKernel", &w_ptsz, 12000, 2ULL) == 0);
    void* w_drv2 = dlsym(h2, "cuLaunchKernel");
    assert(w_leg != direct_launch && w_ptsz != direct_launch && w_leg != w_ptsz && w_drv2 != w_leg);

    cu_launch_fn_t fn_leg = w_leg, fn_drv2 = w_drv2;
    assert(fn_leg((void*)"FN:drv1_k", 1,1,1, 1,1,1, 0, NULL, NULL, NULL) == 0);
    assert(fn_drv2((void*)"FN:drv2_k", 1,1,1, 1,1,1, 0, NULL, NULL, NULL) == 0);
    assert(cnt1(0) == 1 && cnt2() == 1);

    int (*fn_ex)(const CUlaunchConfig_t*, void*, void**, void**) = dlsym(h1, "cuLaunchKernelEx");
    assert(fn_ex != NULL);
    CUlaunchConfig_t cfg = {1, 1, 1, 32, 1, 1, 0, NULL, NULL, 0};
    assert(fn_ex(&cfg, (void*)"FN:fmha_gen_drv_kern", NULL, NULL) == 0);
    assert(fn_ex(&cfg, (void*)"KN:xqa_cast_cukernel", NULL, NULL) == 0);

    char buf[8192];
    assert(a.drain(buf, sizeof(buf)) > 0);
    assert(strstr(buf, "cuda_kernel:drv1_k\n") && strstr(buf, "cuda_kernel:drv2_k\n"));
    assert(strstr(buf, "cuda_kernel:fmha_gen_drv_kern\n") && strstr(buf, "cuda_kernel:xqa_cast_cukernel\n"));

    void *beg_ptsz_raw = NULL, *end_ptsz_raw = NULL, *inst_fl_raw = NULL, *gl_raw = NULL;
    assert(gpa2("cuStreamBeginCapture", &beg_ptsz_raw, 12000, 2ULL, NULL) == 0);
    assert(gpa2("cuStreamEndCapture", &end_ptsz_raw, 12000, 2ULL, NULL) == 0);
    assert(gpa2("cuGraphInstantiate", &inst_fl_raw, 12000, 0, NULL) == 0);
    assert(gpa2("cuGraphLaunch", &gl_raw, 12000, 0, NULL) == 0);
    g_beg_ptsz_fn = beg_ptsz_raw; g_launch_ptsz_fn = w_ptsz; g_end_ptsz_fn = end_ptsz_raw;

    pthread_barrier_t bar;
    pthread_barrier_init(&bar, NULL, 2);
    ptds_thread_arg_t a1 = {"FN:thread1_ptds_kern", &bar, NULL}, a2 = {"FN:thread2_ptds_kern", &bar, NULL};
    pthread_t t1, t2;
    pthread_create(&t1, NULL, ptds_worker, &a1);
    pthread_create(&t2, NULL, ptds_worker, &a2);
    pthread_join(t1, NULL); pthread_join(t2, NULL);
    pthread_barrier_destroy(&bar);
    a.drain(buf, sizeof(buf));

    int (*fn_inst_fl)(void**, void*, unsigned long long) = inst_fl_raw;
    int (*fn_gl)(void*, void*) = gl_raw;
    void *ge1 = NULL, *ge2 = NULL;
    assert(fn_inst_fl(&ge1, a1.out_graph, 0) == 0 && fn_inst_fl(&ge2, a2.out_graph, 0) == 0);
    assert(fn_gl(ge1, NULL) == 0 && a.drain(buf, sizeof(buf)) > 0);
    assert(strcmp(buf, "cuda_kernel:thread1_ptds_kern\n") == 0 && a.loss() == 0);
    assert(fn_gl(ge2, NULL) == 0 && a.drain(buf, sizeof(buf)) > 0);
    assert(strcmp(buf, "cuda_kernel:thread2_ptds_kern\n") == 0 && a.loss() == 0);

    int (*tpl_set_v1)(void*, const void*) = dlsym(RTLD_DEFAULT, "cuGraphKernelNodeSetParams");
    int (*tpl_set_v2)(void*, const void*) = dlsym(RTLD_DEFAULT, "cuGraphKernelNodeSetParams_v2");
    assert(tpl_set_v1((void*)0x8801, &cfg) == 0 && tpl_set_v2((void*)0x8801, &cfg) == 0);
    assert(cnt1(5) == 10000 && cnt1(6) == 12000);

    void *add_v1_raw = NULL, *add_v2_raw = NULL, *add_child_raw = NULL, *beg_v1_raw = NULL, *end_leg_raw = NULL;
    assert(gpa2("cuGraphAddKernelNode", &add_v1_raw, 11080, 0, NULL) == 0);
    assert(gpa2("cuGraphAddKernelNode", &add_v2_raw, 12000, 0, NULL) == 0);
    assert(gpa2("cuGraphAddChildGraphNode", &add_child_raw, 12000, 0, NULL) == 0);
    assert(gpa1("cuStreamBeginCapture", &beg_v1_raw, 10000, 0) == 0);
    assert(gpa2("cuStreamEndCapture", &end_leg_raw, 12000, 0, NULL) == 0);

    KParamsV2_t kp = {0};
    kp.kern = (void*)"KN:v2_kern_only_node";
    void *nd = NULL, *ge_v1 = NULL, *cap_out = NULL, *ge_merged = NULL, *g_sub = NULL;
    typedef int (*add_kern_fn_t)(void**, void*, const void*, size_t, const void*);
    typedef int (*add_child_fn_t)(void**, void*, const void*, size_t, void*);
    assert(((add_kern_fn_t)add_v1_raw)(&nd, (void*)0x7701, NULL, 0, &kp) == 0);
    assert(fn_inst_fl(&ge_v1, (void*)0x7701, 0) == 0 && fn_gl(ge_v1, NULL) == 0);
    assert(a.drain(buf, sizeof(buf)) == 0 && a.loss() == 1 && a.ov() == 0);

    int (*fn_gcreate)(void**, unsigned) = dlsym(RTLD_DEFAULT, "cuGraphCreate");
    assert(fn_gcreate(&g_sub, 0) == 0 && g_sub == (void*)0x7702);
    assert(((add_kern_fn_t)add_v2_raw)(&nd, g_sub, NULL, 0, &kp) == 0);
    assert(((int(*)(void*))beg_v1_raw)((void*)0x7777) == 0);
    assert(fn_leg((void*)"FN:stream_cap_kern", 1,1,1, 1,1,1, 0, (void*)0x7777, NULL, NULL) == 0);
    assert(((add_child_fn_t)add_child_raw)(&nd, (void*)0x7778, NULL, 0, g_sub) == 0);
    assert(((int(*)(void*, void**))end_leg_raw)((void*)0x7777, &cap_out) == 0 && cap_out == (void*)0x7778);
    a.drain(buf, sizeof(buf));

    int (*direct_inst_v1)(void**, void*, void*, char*, size_t) = dlsym(RTLD_DEFAULT, "cuGraphInstantiate");
    assert(direct_inst_v1(&ge_merged, cap_out, NULL, NULL, 0) == 0);
    assert(cnt1(1) == 1 && cnt1(3) == 1 && fn_gl(ge_merged, NULL) == 0);
    a.drain(buf, sizeof(buf));
    assert(strstr(buf, "cuda_kernel:v2_kern_only_node\n") && strstr(buf, "cuda_kernel:stream_cap_kern\n"));
    assert(a.loss() == 0 && a.ov() == 0);

    void (*p1_set_upd)(int) = dlsym(h1, "drv1_set_upd_mode");
    void *upd1_raw = NULL, *upd2_raw = NULL;
    assert(gpa1("cuGraphExecUpdate", &upd1_raw, 11080, 0) == 0);
    assert(gpa2("cuGraphExecUpdate", &upd2_raw, 12000, 2ULL, NULL) == 0);
    int (*fn_upd1)(void*, void*, void*, int*) = upd1_raw;
    int (*fn_upd2)(void*, void*, graphExecUpdateResultInfo_t*) = upd2_raw;
    KParamsV2_t kp_stale = {0};
    kp_stale.kern = (void*)"KN:stale_unwalked_drv_kern";
    assert(((add_kern_fn_t)add_v2_raw)(&nd, (void*)0xDEAD7709ULL, NULL, 0, &kp_stale) == 0);
    int drv_ur = 0;
    graphExecUpdateResultInfo_t drv_ri = {0, NULL, NULL};
    p1_set_upd(2);
    assert(fn_upd1(ge_merged, (void*)0xDEAD7709ULL, NULL, &drv_ur) == 0 && drv_ur == 4);
    assert(fn_upd2(ge_merged, (void*)0xDEAD7709ULL, &drv_ri) == 0 && drv_ri.result == 6 && fn_gl(ge_merged, NULL) == 0);
    a.drain(buf, sizeof(buf));
    assert(strstr(buf, "cuda_kernel:stream_cap_kern\n") != NULL);
    assert(strstr(buf, "stale_unwalked_drv_kern") == NULL && a.loss() == 0);
    p1_set_upd(0);
    assert(fn_upd2(ge_merged, (void*)0x7709, &drv_ri) == 0 && drv_ri.result == 0 && fn_gl(ge_merged, NULL) == 0);
    assert(a.drain(buf, sizeof(buf)) == 0 && a.loss() == 0 && a.ov() == 0);
    assert(fn_upd1(ge_merged, (void*)0xDEAD7709ULL, NULL, &drv_ur) == 0 && drv_ur == 0 && fn_gl(ge_merged, NULL) == 0);
    assert(a.drain(buf, sizeof(buf)) == 0 && a.loss() == 1 && a.ov() == 0);
    puts("CHECK_POOL_DLSYM_OK");
    return 0;
}
""",
        flags=["-lpthread"],
    )
    assert (
        "CHECK_POOL_DLSYM_OK"
        in _run_bin(bin_exe, drv1_so, drv2_so, preload=[_shared_hook_so]).stdout
    )


def test_cuda_hook_joined_side_stream_graph_introspection_updates_and_exec_set_params(
    tmp_path: Path, _shared_hook_so: Path
) -> None:
    """Side-stream join, graph walk, ExecKernelNodeSetParams, and ExecUpdate."""
    mock_so = _build_c(
        tmp_path,
        "mock_rt_drv",
        r"""
static int s_fail_glaunch = 0, s_upd_mode = 0;
static void* s_gk_func = NULL;
static void* s_gh_func = NULL;
static int s_gh_has_host = 0;
void origin_kern(void) {}
void unrelated_stream_kern(void) {}
void joined_side_kern(void) {}
void intro_root_kern(void) {}
void intro_nested_child_kern(void) {}
void initial_node_kern(void) {}
void replaced_rt_kern(void) {}
void known_alongside_host_cb(void) {}
void child_setter_new_kern(void) {}
void mock_set_fail_glaunch(int v) { s_fail_glaunch = v; }
void mock_set_upd_mode(int m) { s_upd_mode = m; }
int cudaRuntimeGetVersion(int* v) { if (v) *v = 11080; return 0; }
int cuKernelGetName(const char** out, void* k) { *out = (const char*)k; return 0; }
int cuFuncGetName(const char** out, void* f) { *out = (const char*)f; return 0; }
int cudaLaunchKernel(const void* f, dim3_t g, dim3_t b, void** a, size_t sm, void* s) {
    (void)f; (void)g; (void)b; (void)a; (void)sm; (void)s; return 0;
}
int cudaLaunchHostFunc_v2(void* s, void* fn_cb, void* ud, unsigned int fl) {
    (void)s; (void)fn_cb; (void)ud; (void)fl; return 0;
}
int cudaStreamBeginCapture(void* s, int m) { (void)s; (void)m; return 0; }
int cudaStreamEndCapture(void* s, void** pg) { (void)s; *pg = (void*)0xA100; return 0; }
int cudaEventRecord(void* e, void* s) { (void)e; (void)s; return 0; }
int cudaStreamWaitEvent(void* s, void* e, unsigned fl) { (void)s; (void)e; (void)fl; return 0; }
int cudaGraphCreate(void** pg, unsigned fl) {
    static uintptr_t s_id = 0xA200; (void)fl; *pg = (void*)(s_id++); return 0;
}
int cudaGraphClone(void** pc, void* orig) { (void)orig; *pc = (void*)0x9903; return 0; }
int cudaGraphAddHostNode(void** pn, void* g, const void* d, size_t nd, const void* p) {
    (void)d; (void)nd; (void)p; if (g == (void*)0xA201) s_gh_has_host = 1; if (pn) *pn = (void*)0xB1; return 0;
}
int cudaGraphAddKernelNode(void** pn, void* g, const void* d, size_t nd, const cudaKernelNodeParams_t* p) {
    (void)d; (void)nd;
    if (g == (void*)0xA200 && p) s_gk_func = p->func;
    if (g == (void*)0xA201 && p) s_gh_func = p->func;
    if (pn) *pn = (void*)0xB2;
    return 0;
}
int cudaGraphKernelNodeSetParams(void* n, const cudaKernelNodeParams_t* p) {
    (void)n; if (p) s_gk_func = p->func; return 0;
}
int cudaGraphInstantiateWithFlags(void** pe, void* g, unsigned long long fl) {
    static uintptr_t s_eid = 0xC100; (void)g; (void)fl; *pe = (void*)(s_eid++); return 0;
}
int cudaGraphExecKernelNodeSetParams(void* ge, void* n, const cudaKernelNodeParams_t* p) {
    (void)ge; (void)n; (void)p; return 0;
}
int cudaGraphExecChildGraphNodeSetParams(void* ge, void* n, void* cg) {
    (void)ge; (void)n; (void)cg; return 0;
}
int cudaGraphExecUpdate(void* ge, void* g, void* en, int* ur) {
    (void)ge; (void)g; (void)en;
    if (s_upd_mode == 1) return 702;
    if (ur) *ur = (s_upd_mode == 2) ? 3 : 0;
    return 0;
}
int cudaGraphExecUpdate_v2(void* ge, void* g, graphExecUpdateResultInfo_t* ri) {
    (void)ge; (void)g;
    if (s_upd_mode == 1) return 702;
    if (ri) ri->result = (s_upd_mode == 2) ? 5 : 0;
    return 0;
}
int cudaGraphLaunch(void* ge, void* s) { (void)ge; (void)s; return s_fail_glaunch ? 709 : 0; }
int cudaGraphLaunch_ptsz(void* ge, void* s) { (void)ge; (void)s; return s_fail_glaunch ? 709 : 0; }
int cuGraphLaunch_ptsz(void* ge, void* s) { (void)ge; (void)s; return s_fail_glaunch ? 709 : 0; }
int cudaGraphGetNodes(void* g, void** nodes, size_t* num) {
    if (g == (void*)0x9901 || g == (void*)0x9903) {
        if (nodes) { nodes[0] = (void*)0x9911; nodes[1] = (void*)0x9920; }
        *num = 2; return 0;
    }
    if (g == (void*)0x9902) { if (nodes) nodes[0] = (void*)0x9912; *num = 1; return 0; }
    if (g == (void*)0xA100) { if (nodes) { nodes[0] = (void*)0xA111; nodes[1] = (void*)0xA112; } *num = 2; return 0; }
    if (g == (void*)0xA200) { if (nodes) nodes[0] = (void*)0xA210; *num = 1; return 0; }
    if (g == (void*)0xA201) {
        if (nodes) { nodes[0] = (void*)0xA211; if (s_gh_has_host) nodes[1] = (void*)0xA212; }
        *num = s_gh_has_host ? 2 : 1; return 0;
    }
    if (g == (void*)0xA202) { *num = 0; return 0; }
    return 1;
}
int cudaGraphNodeGetType(void* n, int* t) {
    *t = (n == (void*)0x9920) ? 4 : ((n == (void*)0xA212) ? 3 : 0);
    return 0;
}
int cudaGraphChildGraphNodeGetGraph(void* n, void** cg) { (void)n; *cg = (void*)0x9902; return 0; }
int cudaGraphKernelNodeGetParams(void* n, cudaKernelNodeParams_t* p) {
    memset(p, 0, sizeof(*p));
    if (n == (void*)0x9911) p->func = (void*)&intro_root_kern;
    else if (n == (void*)0x9912) p->func = (void*)&intro_nested_child_kern;
    else if (n == (void*)0xA111) p->func = (void*)&origin_kern;
    else if (n == (void*)0xA112) p->func = (void*)&joined_side_kern;
    else if (n == (void*)0xA210) p->func = s_gk_func;
    else if (n == (void*)0xA211) p->func = s_gh_func;
    return 0;
}
""",
        shared=True,
    )
    bin_exe = _build_c(
        tmp_path,
        "check_graph_updates",
        r"""
int main(void) {
    cbts_test_api_t a = load_cbts_api();
    void (*set_fail_gl)(int) = dlsym(RTLD_DEFAULT, "mock_set_fail_glaunch");
    void (*set_upd_mode)(int) = dlsym(RTLD_DEFAULT, "mock_set_upd_mode");
    int (*rt_ev_rec)(void*, void*) = dlsym(RTLD_DEFAULT, "cudaEventRecord");
    int (*rt_wait)(void*, void*, unsigned) = dlsym(RTLD_DEFAULT, "cudaStreamWaitEvent");
    int (*rt_gcreate)(void**, unsigned) = dlsym(RTLD_DEFAULT, "cudaGraphCreate");
    int (*rt_gclone)(void**, void*) = dlsym(RTLD_DEFAULT, "cudaGraphClone");
    int (*rt_add_host)(void**, void*, const void*, size_t, const void*) =
        dlsym(RTLD_DEFAULT, "cudaGraphAddHostNode");
    int (*rt_add_kern)(void**, void*, const void*, size_t, const cudaKernelNodeParams_t*) =
        dlsym(RTLD_DEFAULT, "cudaGraphAddKernelNode");
    int (*rt_set_kern)(void*, void*, const cudaKernelNodeParams_t*) =
        dlsym(RTLD_DEFAULT, "cudaGraphExecKernelNodeSetParams");
    int (*rt_upd_v1)(void*, void*, void*, int*) = dlsym(RTLD_DEFAULT, "cudaGraphExecUpdate");
    int (*rt_upd_v2)(void*, void*, graphExecUpdateResultInfo_t*) = dlsym(RTLD_DEFAULT, "cudaGraphExecUpdate_v2");
    int (*rt_tpl_set)(void*, const cudaKernelNodeParams_t*) = dlsym(RTLD_DEFAULT, "cudaGraphKernelNodeSetParams");
    int (*rt_exec_child_set)(void*, void*, void*) = dlsym(RTLD_DEFAULT, "cudaGraphExecChildGraphNodeSetParams");
    int (*rt_host_v2)(void*, void*, void*, unsigned int) = dlsym(RTLD_DEFAULT, "cudaLaunchHostFunc_v2");
    void *f_orig = dlsym(RTLD_DEFAULT, "origin_kern"), *f_unrel = dlsym(RTLD_DEFAULT, "unrelated_stream_kern");
    void *f_side = dlsym(RTLD_DEFAULT, "joined_side_kern"), *f_init = dlsym(RTLD_DEFAULT, "initial_node_kern");
    void *f_repl = dlsym(RTLD_DEFAULT, "replaced_rt_kern"), *f_host_k = dlsym(RTLD_DEFAULT, "known_alongside_host_cb");
    void *f_child_new = dlsym(RTLD_DEFAULT, "child_setter_new_kern");

    dim3_t d1 = {1, 1, 1};
    char buf[8192];
    void *s_orig = (void*)0x1100, *s_side = (void*)0x1200, *s_unrel = (void*)0x1300;
    assert(a.rt_beg(s_orig, 0) == 0);
    assert(a.rt_launch(f_orig, d1, d1, NULL, 0, s_orig) == 0);
    assert(a.rt_launch(f_unrel, d1, d1, NULL, 0, s_unrel) == 0);
    assert(rt_ev_rec((void*)0xE10, s_orig) == 0 && rt_wait(s_side, (void*)0xE10, 0) == 0);
    assert(a.rt_launch(f_side, d1, d1, NULL, 0, s_side) == 0);
    assert(rt_ev_rec((void*)0xE11, s_side) == 0 && rt_wait(s_orig, (void*)0xE11, 0) == 0);
    void *g_cap = NULL, *ge_cap = NULL;
    assert(a.rt_end(s_orig, &g_cap) == 0);
    a.drain(buf, sizeof(buf));
    assert(a.rt_inst(&ge_cap, g_cap, 0) == 0 && a.rt_gl_ptsz(ge_cap, NULL) == 0);
    a.drain(buf, sizeof(buf));
    assert(strstr(buf, "cuda_kernel:origin_kern\n") && strstr(buf, "cuda_kernel:joined_side_kern\n"));
    assert(strstr(buf, "unrelated_stream_kern") == NULL && a.loss() == 0 && a.ov() == 0);

    void *g_cloned = NULL, *ge_cloned = NULL;
    assert(rt_gclone(&g_cloned, (void*)0x9901) == 0 && a.rt_inst(&ge_cloned, g_cloned, 0) == 0);
    assert(a.drv_gl_ptsz(ge_cloned, NULL) == 0);
    a.drain(buf, sizeof(buf));
    assert(strstr(buf, "cuda_kernel:intro_root_kern\n") && strstr(buf, "cuda_kernel:intro_nested_child_kern\n"));
    assert(a.loss() == 0 && a.ov() == 0);
    void* g_unwalkable_child = NULL;
    cudaKernelNodeParams_t kp_c = {0};
    kp_c.func = f_child_new;
    assert(rt_add_kern(NULL, (void*)0xEEEE7777ULL, NULL, 0, &kp_c) == 0);
    assert(rt_exec_child_set(ge_cloned, (void*)0x9920, (void*)0xEEEE7777ULL) == 0);
    assert(a.drv_gl_ptsz(ge_cloned, NULL) == 0);
    a.drain(buf, sizeof(buf));
    assert(strstr(buf, "cuda_kernel_meta:intro_root_kern\n") != NULL);
    assert(strstr(buf, "cuda_kernel_meta:intro_nested_child_kern\n") != NULL);
    assert(strstr(buf, "child_setter_new_kern") == NULL && a.loss() == 1 && a.ov() == 0);
    void* ge_child_ok = NULL;
    assert(a.rt_inst(&ge_child_ok, g_cloned, 0) == 0);
    assert(rt_exec_child_set(ge_child_ok, (void*)0x9920, (void*)0x9902) == 0);
    assert(a.drv_gl_ptsz(ge_child_ok, NULL) == 0 && a.drain(buf, sizeof(buf)) > 0 && a.loss() == 0 && a.ov() == 0);
    assert(strstr(buf, "cuda_kernel_meta:intro_root_kern\n") && strstr(buf, "cuda_kernel:intro_nested_child_kern\n"));
    (void)g_unwalkable_child;

    void *g_k = NULL, *ge_k = NULL;
    assert(rt_gcreate(&g_k, 0) == 0);
    cudaKernelNodeParams_t kp = {0};
    kp.func = f_init;
    assert(rt_add_kern(NULL, g_k, NULL, 0, &kp) == 0);
    kp.func = f_repl;
    assert(rt_tpl_set((void*)0xA210, &kp) == 0 && a.rt_inst(&ge_k, g_k, 0) == 0);
    assert(a.rt_gl_ptsz(ge_k, NULL) == 0);
    a.drain(buf, sizeof(buf));
    assert(strcmp(buf, "cuda_kernel:replaced_rt_kern\n") == 0 && a.loss() == 0 && a.ov() == 0);
    kp.func = f_init;
    assert(rt_set_kern(ge_k, (void*)0xB2, &kp) == 0 && a.rt_gl_ptsz(ge_k, NULL) == 0);
    a.drain(buf, sizeof(buf));
    assert(strstr(buf, "cuda_kernel_meta:replaced_rt_kern\n") && strstr(buf, "cuda_kernel:initial_node_kern\n"));
    assert(a.loss() == 0 && a.ov() == 0);

    void *g_host = NULL, *ge_host = NULL;
    assert(rt_gcreate(&g_host, 0) == 0);
    kp.func = f_host_k;
    assert(rt_add_kern(NULL, g_host, NULL, 0, &kp) == 0 && rt_add_host(NULL, g_host, NULL, 0, (const void*)0x1) == 0);
    assert(a.rt_inst(&ge_host, g_host, 0) == 0 && a.rt_gl_ptsz(ge_host, NULL) == 0);
    a.drain(buf, sizeof(buf));
    assert(strcmp(buf, "cuda_kernel:known_alongside_host_cb\n") == 0 && a.loss() == 1 && a.ov() == 0);

    set_fail_gl(1);
    assert(a.rt_gl_ptsz((void*)0xDEAD9999ULL, NULL) == 709 && a.loss() == 0 && a.ov() == 0);
    set_fail_gl(0);
    assert(a.rt_gl_ptsz((void*)0xDEAD9999ULL, NULL) == 0 && a.loss() == 1 && a.ov() == 0);
    assert(a.drv_gl_ptsz((void*)0xDEAD8888ULL, NULL) == 0 && a.loss() == 1 && a.ov() == 0);

    void* g_empty = NULL;
    assert(rt_gcreate(&g_empty, 0) == 0);
    int ur = 0;
    graphExecUpdateResultInfo_t ri = {0, NULL, NULL};
    set_upd_mode(1);
    assert(rt_upd_v1(ge_k, (void*)0xEEEE0001ULL, NULL, &ur) == 702);
    set_upd_mode(2);
    assert(rt_upd_v1(ge_k, (void*)0xEEEE0001ULL, NULL, &ur) == 0 && ur == 3);
    assert(rt_upd_v2(ge_k, (void*)0xEEEE0001ULL, &ri) == 0 && ri.result == 5);
    assert(a.rt_gl_ptsz(ge_k, NULL) == 0);
    a.drain(buf, sizeof(buf));
    assert(strstr(buf, "cuda_kernel_meta:replaced_rt_kern\n") && a.loss() == 0 && a.ov() == 0);

    set_upd_mode(0);
    assert(rt_upd_v1(ge_k, g_empty, NULL, &ur) == 0 && ur == 0 && a.rt_gl_ptsz(ge_k, NULL) == 0);
    assert(a.drain(buf, sizeof(buf)) == 0 && a.loss() == 0 && a.ov() == 0);

    assert(rt_upd_v2(ge_k, g_cap, &ri) == 0 && ri.result == 0 && a.rt_gl_ptsz(ge_k, NULL) == 0);
    assert(a.drain(buf, sizeof(buf)) > 0 && a.loss() == 0);
    assert(rt_upd_v2(ge_k, (void*)0xEEEE0002ULL, &ri) == 0 && ri.result == 0 && a.drv_gl_ptsz(ge_k, NULL) == 0);
    assert(a.drain(buf, sizeof(buf)) == 0 && a.loss() == 1 && a.ov() == 0);

    assert(a.rt_beg(s_orig, 0) == 0 && a.rt_launch(f_orig, d1, d1, NULL, 0, s_orig) == 0);
    assert(rt_host_v2(s_orig, (void*)0x1, NULL, 1U) == 0);
    void *g_hv2 = NULL, *ge_hv2 = NULL;
    assert(a.rt_end(s_orig, &g_hv2) == 0 && a.rt_inst(&ge_hv2, g_hv2, 0) == 0);
    a.drain(buf, sizeof(buf));
    assert(a.rt_gl_ptsz(ge_hv2, NULL) == 0 && a.drain(buf, sizeof(buf)) > 0);
    assert(strstr(buf, "cuda_kernel:origin_kern\n") && a.loss() == 1 && a.ov() == 0);

    char overlong[1100];
    memset(overlong, 'L', sizeof(overlong) - 1);
    overlong[sizeof(overlong) - 1] = '\0';
    a.sim_launch(overlong, NULL);
    assert(a.drain(buf, sizeof(buf)) == 0 && a.loss() == 1 && a.ov() == 1);
    puts("CHECK_GRAPH_UPDATES_OK");
    return 0;
}
""",
    )
    assert "CHECK_GRAPH_UPDATES_OK" in _run_bin(bin_exe, preload=[_shared_hook_so, mock_so]).stdout


def test_cuda_hook_fork_locked_mutex_bypass_until_exec_and_unused_parent_load_pid(
    tmp_path: Path, _shared_hook_so: Path
) -> None:
    """Verify load-time owner PID and forked-child CUDA forwarding without locking `g_mu`."""
    mock_so = _build_c(
        tmp_path,
        "mock_fork_cuda",
        r"""
static int s_calls = 0;
int mock_fork_launch_count(void) { return s_calls; }
int __cudaGetKernel(void** k, const void* f) { *k = (void*)f; return 0; }
int cuKernelGetName(const char** out, void* k) { *out = (const char*)k; return 0; }
int cudaLaunchKernel(const void* f, dim3_t g, dim3_t b, void** a, size_t sm, void* s) {
    (void)f; (void)g; (void)b; (void)a; (void)sm; (void)s; s_calls++; return 0;
}
""",
        shared=True,
    )
    exec_child_bin = _build_c(
        tmp_path,
        "exec_opted_in_child",
        r"""
void post_exec_child_kern(void) {}
int main(void) {
    cbts_test_api_t a = load_cbts_api();
    dim3_t d1 = {1, 1, 1};
    assert(a.ready() == 1 && a.rt_launch((const void*)&post_exec_child_kern, d1, d1, 0, 0, 0) == 0);
    return 0;
}
""",
        flags=["-Wl,--export-dynamic"],
    )
    fork_bin = _build_c(
        tmp_path,
        "fork_lock_harness",
        r"""
#include <sys/mman.h>
#include <sys/wait.h>
static char* g_guarded_buf = NULL;
static size_t g_page_sz = 4096;
static int g_entered_pipe[2] = {-1, -1}, g_release_pipe[2] = {-1, -1};

static void segv_hold_lock_handler(int sig, siginfo_t* si, void* uctx) {
    (void)sig; (void)uctx;
    if (g_guarded_buf && (char*)si->si_addr >= g_guarded_buf + g_page_sz
        && (char*)si->si_addr < g_guarded_buf + 2 * g_page_sz) {
        char tok = 'L', go = 0;
        ssize_t wr = write(g_entered_pipe[1], &tok, 1); (void)wr;
        while (read(g_release_pipe[0], &go, 1) != 1) {}
        mprotect(g_guarded_buf + g_page_sz, g_page_sz, PROT_READ | PROT_WRITE);
        return;
    }
    _exit(99);
}
static void* holder_thread(void* arg) {
    size_t (*drain)(char*, size_t) = arg;
    assert(drain(g_guarded_buf, 2 * g_page_sz) > g_page_sz);
    return NULL;
}
int main(int argc, char** argv) {
    (void)argc;
    const char *mode = argv[1], *exec_bin = argv[2];
    if (strcmp(mode, "unused_parent") == 0) {
        pid_t p = fork();
        assert(p >= 0);
        if (p == 0) {
            cbts_test_api_t a = load_cbts_api();
            int (*lcnt)(void) = dlsym(RTLD_DEFAULT, "mock_fork_launch_count");
            dim3_t d1 = {1, 1, 1};
            assert(a.ready() == 0 && a.rt_launch("pre_exec_bypassed_kern", d1, d1, NULL, 0, NULL) == 0);
            assert(lcnt() == 1);
            char dirty[32] = "KEEP_ME";
            assert(a.drain(dirty, sizeof(dirty)) == 0 && strcmp(dirty, "KEEP_ME") == 0);
            return 0;
        }
        int st = 0;
        assert(waitpid(p, &st, 0) == p && WIFEXITED(st) && WEXITSTATUS(st) == 0);
        unsetenv("CBTS_NATIVE_SPOOL_DIR");
        puts("UNUSED_PARENT_OK");
        return 0;
    }
    g_page_sz = (size_t)sysconf(_SC_PAGESIZE);
    g_guarded_buf = mmap(NULL, 2 * g_page_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    assert(g_guarded_buf != MAP_FAILED && mprotect(g_guarded_buf + g_page_sz, g_page_sz, PROT_READ) == 0);
    assert(pipe(g_entered_pipe) == 0 && pipe(g_release_pipe) == 0);

    struct sigaction sa = {0};
    sa.sa_sigaction = segv_hold_lock_handler;
    sa.sa_flags = SA_SIGINFO | SA_NODEFER;
    assert(sigaction(SIGSEGV, &sa, NULL) == 0);

    cbts_test_api_t a = load_cbts_api();
    int (*lcnt)(void) = dlsym(RTLD_DEFAULT, "mock_fork_launch_count");
    char kbuf[64];
    for (int i = 0; i < 300; ++i) {
        snprintf(kbuf, sizeof(kbuf), "parent_held_lock_kern_%04d", i);
        a.sim_launch(kbuf, NULL);
    }
    pthread_t th;
    char locked_tok = 0;
    assert(pthread_create(&th, NULL, holder_thread, (void*)a.drain) == 0);
    assert(read(g_entered_pipe[0], &locked_tok, 1) == 1 && locked_tok == 'L');

    pid_t c_drain = fork();
    assert(c_drain >= 0);
    if (c_drain == 0) {
        alarm(3);
        dim3_t d1 = {1, 1, 1};
        assert(a.rt_launch("child_forward_while_locked", d1, d1, NULL, 0, NULL) == 0 && lcnt() >= 1);
        char cbuf[128] = "SENTINEL";
        assert(a.drain(cbuf, sizeof(cbuf)) == 0 && strcmp(cbuf, "SENTINEL") == 0);
        assert(a.ov() == 0 && a.loss() == 0);
        _exit(0);
    }
    int st = 0;
    assert(waitpid(c_drain, &st, 0) == c_drain && WIFEXITED(st) && WEXITSTATUS(st) == 0);

    pid_t c_dtor = fork();
    assert(c_dtor >= 0);
    if (c_dtor == 0) { alarm(3); return 0; }
    assert(waitpid(c_dtor, &st, 0) == c_dtor && WIFEXITED(st) && WEXITSTATUS(st) == 0);

    pid_t c_exec = fork();
    assert(c_exec >= 0);
    if (c_exec == 0) {
        alarm(5);
        char* const args[] = {(char*)exec_bin, NULL};
        execv(exec_bin, args);
        _exit(127);
    }
    assert(waitpid(c_exec, &st, 0) == c_exec && WIFEXITED(st) && WEXITSTATUS(st) == 0);

    char rel = 'G', rem[65536];
    ssize_t wr = write(g_release_pipe[1], &rel, 1); (void)wr;
    assert(pthread_join(th, NULL) == 0);
    while (a.drain(rem, sizeof(rem)) > 0) {}
    unsetenv("CBTS_NATIVE_SPOOL_DIR");
    puts("LOCKED_FORK_AND_EXEC_OK");
    return 0;
}
""",
        flags=["-lpthread"],
    )

    spool_unused = tmp_path / "spool_unused"
    spool_unused.mkdir()
    r1 = _run_bin(
        fork_bin,
        "unused_parent",
        exec_child_bin,
        preload=[_shared_hook_so, mock_so],
        extra_env={
            "CBTS_NATIVE_SPOOL_DIR": str(spool_unused),
            "CBTS_STAGE": "L0_Fork",
            "CBTS_TEST_ID": "L0_Fork/test_case",
            "CBTS_NATIVE_SPOOL_ZERO_HIT": "1",
        },
    )
    assert "UNUSED_PARENT_OK" in r1.stdout and list(spool_unused.glob("*")) == []

    spool_locked = tmp_path / "spool_locked"
    spool_locked.mkdir()
    r2 = _run_bin(
        fork_bin,
        "locked_parent",
        exec_child_bin,
        preload=[_shared_hook_so, mock_so],
        extra_env={
            "CBTS_NATIVE_SPOOL_DIR": str(spool_locked),
            "CBTS_STAGE": "L0_Fork",
            "CBTS_TEST_ID": "L0_Fork/test_exec_child",
            "CBTS_NATIVE_SPOOL_ZERO_HIT": "1",
        },
    )
    assert "LOCKED_FORK_AND_EXEC_OK" in r2.stdout
    spools = list(spool_locked.glob(".cbtsnative.*.spool"))
    assert len(spools) == 1
    assert spools[0].read_text(encoding="utf-8") == (
        "STAGE\tL0_Fork\nTEST\t\nCAPS\tdlsym=1\nSPAWN\t__cbts_c_subproc__\ncuda_kernel:post_exec_child_kern\n__CBTS_FINAL__\n"
    )


def test_cuda_hook_atomic_spool_close_and_publish_failures_empty_test_id_and_opt_out(
    tmp_path: Path, _shared_hook_so: Path
) -> None:
    """Atomic spool, fclose/link failures, `(stage, '')` loss, and opt-out."""
    fault_so = _build_c(
        tmp_path,
        "spool_fault_inject",
        r"""
static FILE* g_target_fp = NULL;
FILE* fdopen(int fd, const char* mode) {
    FILE* (*real_fdopen)(int, const char*) = dlsym(RTLD_NEXT, "fdopen");
    FILE* fp = real_fdopen(fd, mode);
    const char* fmode = getenv("TEST_SPOOL_FAULT");
    if (fp && fmode && strcmp(fmode, "fclose_enospc") == 0) {
        char proc_link[64], path_buf[512];
        snprintf(proc_link, sizeof(proc_link), "/proc/self/fd/%d", fd);
        ssize_t n = readlink(proc_link, path_buf, sizeof(path_buf) - 1);
        if (n > 0) {
            path_buf[n] = '\0';
            if (strstr(path_buf, ".tmp-cbtsnative.") != NULL) g_target_fp = fp;
        }
    }
    return fp;
}
int fclose(FILE* fp) {
    int (*real_fclose)(FILE*) = dlsym(RTLD_NEXT, "fclose");
    if (fp && fp == g_target_fp) {
        g_target_fp = NULL; (void)real_fclose(fp); errno = ENOSPC; return EOF;
    }
    return real_fclose(fp);
}
int link(const char* oldpath, const char* newpath) {
    int (*real_link)(const char*, const char*) = dlsym(RTLD_NEXT, "link");
    const char* fmode = getenv("TEST_SPOOL_FAULT");
    if (fmode && oldpath && strstr(oldpath, ".tmp-cbtsnative.") != NULL) {
        if (strcmp(fmode, "link_eacces") == 0) { errno = EACCES; return -1; }
        if (strcmp(fmode, "link_eexist_all") == 0) { errno = EEXIST; return -1; }
    }
    return real_link(oldpath, newpath);
}
""",
        shared=True,
        flags=["-ldl"],
    )
    child_bin = _build_c(
        tmp_path,
        "spool_child",
        r"""
#include <sys/resource.h>
int main(int argc, char** argv) {
    const char* action = (argc > 1) ? argv[1] : "two_kernels";
    int exit_rc = (argc > 2) ? atoi(argv[2]) : 0;
    cbts_test_api_t a = load_cbts_api();
    if (strcmp(action, "rlimit_partial") == 0) {
        a.sim_launch("partial_kernel_alpha_0000000000000001", NULL);
        a.sim_launch("partial_kernel_beta_0000000000000002", NULL);
        signal(SIGXFSZ, SIG_IGN);
        struct rlimit rl = {48, 48};
        setrlimit(RLIMIT_FSIZE, &rl);
    } else if (strcmp(action, "two_kernels") == 0) {
        a.sim_launch("spool_kern_one", NULL);
        a.sim_launch("spool_kern_two", NULL);
    } else if (strcmp(action, "loss_only") == 0) {
        a.sim_glaunch((void*)0xBADF00DULL);
    } else if (strcmp(action, "disabled_proc") == 0) {
        a.sim_launch("before_disable_kern", NULL);
        a.disable_fn();
        a.sim_launch("after_disable_kern", NULL);
    }
    errno = ENOENT;
    return exit_rc;
}
""",
    )

    def _run_spool(
        action: str,
        rc_arg: str = "0",
        *,
        spool_dir: str | Path | None = None,
        stage: str = "L0_Spool",
        test_id: str = "L0_Spool/case",
        fault: str | None = None,
        check: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        env = {"CBTS_STAGE": stage, "CBTS_TEST_ID": test_id}
        if spool_dir is not None:
            env["CBTS_NATIVE_SPOOL_DIR"] = str(spool_dir)
        if fault:
            env["TEST_SPOOL_FAULT"] = fault
        libs = [fault_so, _shared_hook_so] if fault else [_shared_hook_so]
        return _run_bin(child_bin, action, rc_arg, preload=libs, extra_env=env, check=check)

    warn_tag = "[cbts_cuda_hook] warning: failed to publish native spool"

    d_part = tmp_path / "d_part"
    d_part.mkdir()
    r_part = _run_spool("rlimit_partial", spool_dir=d_part, test_id="L0_Spool/test_partial")
    assert r_part.returncode == 0 and [
        p.name.startswith(".cbtsnative.err.") for p in d_part.iterdir()
    ] == [True]
    assert r_part.stderr.count(warn_tag) == 1

    d_fcl = tmp_path / "d_fclose"
    d_fcl.mkdir()
    r_fcl = _run_spool(
        "two_kernels", spool_dir=d_fcl, test_id="L0_Spool/test_fclose", fault="fclose_enospc"
    )
    assert r_fcl.returncode == 0 and [
        p.name.startswith(".cbtsnative.err.") for p in d_fcl.iterdir()
    ] == [True]
    assert "errno=28" in r_fcl.stderr or "No space left" in r_fcl.stderr

    for fault_kind in ("link_eacces", "link_eexist_all"):
        d_pub = tmp_path / f"d_pub_{fault_kind}"
        d_pub.mkdir()
        sibling = d_pub / ".cbtsnative.L0_Spool.1.0123456789abcdef.spool"
        sibling.write_text(
            "STAGE\tL0_Spool\nTEST\tsibling\ncuda_kernel:keep_me\n", encoding="utf-8"
        )
        r_pub = _run_spool(
            "two_kernels",
            "19",
            spool_dir=d_pub,
            test_id="L0_Spool/test_pub_fail",
            fault=fault_kind,
        )
        non_err = [p for p in d_pub.iterdir() if not p.name.startswith(".cbtsnative.err.")]
        assert r_pub.returncode == 19 and non_err == [sibling]
        assert any(p.name.startswith(".cbtsnative.err.") for p in d_pub.iterdir())
        assert sibling.read_text(encoding="utf-8").endswith("cuda_kernel:keep_me\n")
        assert r_pub.stderr.count(warn_tag) == 1

    r_long = _run_spool("two_kernels", spool_dir="/" + ("a" * 4090), test_id="L0_Spool/test_long")
    assert r_long.returncode == 0 and r_long.stderr.count(warn_tag) == 1

    d_opt = tmp_path / "d_opt"
    d_opt.mkdir()
    _run_spool("disabled_proc", spool_dir=d_opt, test_id="L0_Spool/test_disabled", check=True)
    _run_spool("two_kernels", spool_dir=None, test_id="L0_Spool/test_no_spool_dir", check=True)
    assert list(d_opt.iterdir()) == []

    d_loss = tmp_path / "d_loss"
    d_loss.mkdir()
    write_leaf_database(
        str(d_loss / ".cbtscov.leaf.sqlite"),
        stage="DGX_H100-PyTorch-1",
        process_uid="h100/leaf",
        touches={"tests/test_ok.py::test_sibling": {("tensorrt_llm/mod.py", "fn")}},
        outcomes={"tests/test_ok.py::test_sibling": "passed"},
    )
    _run_spool("loss_only", spool_dir=d_loss, stage="DGX_H100-PyTorch-1", test_id="", check=True)
    spools = list(d_loss.glob(".cbtsnative.*.spool"))
    assert len(spools) == 1
    assert re.match(r"^\.cbtsnative\.DGX_H100-PyTorch-1\.\d+\.[0-9a-f]{16}\.spool$", spools[0].name)
    assert (
        spools[0].read_text(encoding="utf-8")
        == "STAGE\tDGX_H100-PyTorch-1\nTEST\t\nCAPS\tdlsym=1\n__CBTS_LOSS__\n__CBTS_FINAL__\n"
    )

    merged_db = tmp_path / "merged_loss.sqlite"
    rep = CliRunner().invoke(
        pystart_report_main,
        ["--glob", str(d_loss / ".cbtscov.*.sqlite"), "--out-sqlite", str(merged_db)],
    )
    assert rep.exit_code == 0, rep.output
    with sqlite3.connect(merged_db) as con:
        taint_rows = con.execute(
            "SELECT stage.name, case_stage.test, taint.reason FROM taint "
            "JOIN case_stage ON case_stage.id = taint.case_stage_id "
            "JOIN stage ON stage.id = case_stage.stage_id"
        ).fetchall()
    assert ("DGX_H100-PyTorch-1", "", "native_cuda_graph_loss") in taint_rows
    assert not any(r[2] == "native_cuda_hook_overflow" for r in taint_rows)

    d_csub = tmp_path / "d_csub"
    d_csub.mkdir()
    _run_bin(
        child_bin,
        "zero_noop",
        "0",
        preload=[_shared_hook_so],
        extra_env={
            "CBTS_STAGE": "DGX_H100-PyTorch-1",
            "CBTS_NATIVE_SPOOL_DIR": str(d_csub),
            "CBTS_C_SUBPROC": "1",
        },
        check=True,
    )
    assert "SPAWN\t__cbts_c_subproc__\n" in next(d_csub.glob(".cbtsnative.*.spool")).read_text(
        "utf-8"
    )


def test_cuda_hook_cow_compact_bss_child_graph_set_and_local_dlsym(tmp_path: Path) -> None:
    """Verify .bss < 40 MB (COW symbol pool), non-preloaded has_dlsym == 0, and ChildGraphNodeSetParams."""
    import ctypes

    from cbts.coverage.collection.native_runtime import build_cuda_preload_hook

    so_p = tmp_path / "libcbts_cuda_hook.so"
    assert build_cuda_preload_hook(so_p) == so_p
    sz_ln = subprocess.check_output(["size", str(so_p)], text=True).strip().splitlines()[-1]
    assert int(sz_ln.split()[2]) < 40_000_000
    lib = ctypes.CDLL(str(so_p), mode=ctypes.RTLD_LOCAL)
    assert lib.cbts_cuda_has_dlsym_interposer() == 0
    assert hasattr(lib, "cudaGraphExecChildGraphNodeSetParams")
    assert hasattr(lib, "cuGraphExecChildGraphNodeSetParams")
    assert hasattr(lib, "cuGraphAddNode_v2")
    assert hasattr(lib, "dlvsym")
    assert hasattr(lib, "cudaGraphKernelNodeSetParams")
    assert hasattr(lib, "cudaLaunchHostFunc_v2")
    assert hasattr(lib, "cudaLaunchHostFunc_v2_ptsz")


def test_cuda_hook_multi_cudart_versions_and_o0_dlsym_tail_jump(tmp_path: Path) -> None:
    """Verify caller-bound CUDA 12 vs 13 runtime forwarding and `-O0` `dlsym(RTLD_NEXT)` tail jump."""
    cc = _hook_find_cc()
    hook_o0 = tmp_path / "libcbts_cuda_hook_o0.so"
    subprocess.run(
        [
            cc,
            *"-std=c11 -Wall -Wextra -Werror -O0 -shared -fPIC".split(),
            str(_HOOK_C_SRC),
            "-o",
            str(hook_o0),
            "-ldl",
            "-lpthread",
        ],
        check=True,
    )
    rt12 = _build_c(
        tmp_path,
        "cudart12",
        r"""
static int s_gl12 = 0, s_an12 = 0;
int rt12_counts(void) { return s_gl12 * 10 + s_an12; }
int cudaRuntimeGetVersion(int* v) { if (v) *v = 12090; return 0; }
int cudaGraphLaunch(void* e, void* s) { (void)e; (void)s; s_gl12++; return 0; }
int cudaGraphAddNode(void** n, void* g, const void* d, size_t nd, const void* p) {
    (void)n; (void)g; (void)d; if (nd == 0 && p != NULL) s_an12++; return 0;
}
""",
        shared=True,
    )
    rt13 = _build_c(
        tmp_path,
        "cudart13",
        r"""
static int s_gl13 = 0, s_an13 = 0;
int rt13_counts(void) { return s_gl13 * 10 + s_an13; }
int cudaRuntimeGetVersion(int* v) { if (v) *v = 13000; return 0; }
int cudaGraphLaunch(void* e, void* s) { (void)e; (void)s; s_gl13++; return 0; }
int cudaGraphAddNode(void** n, void* g, const void* d, const void* ed, size_t nd, const void* p) {
    (void)n; (void)g; (void)d; (void)ed; if (nd == 0 && p != NULL) s_an13++; return 0;
}
""",
        shared=True,
    )
    cl12 = _build_c(
        tmp_path,
        "client12",
        r"""
extern int cudaGraphLaunch(void*, void*);
extern int cudaGraphAddNode(void**, void*, const void*, size_t, const void*);
void kern_12_stub(void) {}
int run_client12(void) {
    struct { int type, r0[3]; KParamsV2_t k; } gp = {0};
    gp.k.func = (void*)&kern_12_stub;
    void* nd = NULL;
    return cudaGraphAddNode(&nd, (void*)0x1200, NULL, 0, &gp) | cudaGraphLaunch((void*)0x1201, NULL);
}
""",
        shared=True,
        flags=[str(rt12), f"-Wl,-rpath,{tmp_path}"],
    )
    cl13 = _build_c(
        tmp_path,
        "client13",
        r"""
extern int cudaGraphLaunch(void*, void*);
extern int cudaGraphAddNode(void**, void*, const void*, const void*, size_t, const void*);
void kern_13_stub(void) {}
int run_client13(void) {
    struct { int type, r0[3]; KParamsV2_t k; } gp = {0};
    gp.k.func = (void*)&kern_13_stub;
    void* nd = NULL;
    return cudaGraphAddNode(&nd, (void*)0x1300, NULL, NULL, 0, &gp) | cudaGraphLaunch((void*)0x1301, NULL);
}
""",
        shared=True,
        flags=[str(rt13), f"-Wl,-rpath,{tmp_path}"],
    )
    later_shim = _build_c(
        tmp_path,
        "later_fdopen_shim",
        r"""
static int s_depth = 0, s_hits = 0;
int shim_hits(void) { return s_hits; }
FILE* fdopen(int fd, const char* mode) {
    assert(++s_depth <= 2);
    FILE* (*real_fn)(int, const char*) = dlsym(RTLD_NEXT, "fdopen");
    assert(real_fn && real_fn != &fdopen);
    s_hits++;
    FILE* fp = real_fn(fd, mode);
    --s_depth;
    return fp;
}
""",
        shared=True,
        flags=["-ldl"],
    )
    runner = _build_c(
        tmp_path,
        "multi_rt_and_o0_runner",
        r"""
int main(int argc, char** argv) {
    (void)argc;
    int pfd[2];
    assert(pipe(pfd) == 0);
    FILE* rfp = fdopen(pfd[0], "r");
    assert(rfp != NULL);
    fclose(rfp);
    close(pfd[1]);
    int (*sh_h)(void) = dlsym(RTLD_DEFAULT, "shim_hits");
    assert(sh_h && sh_h() >= 1);
    void *h12 = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL), *h13 = dlopen(argv[2], RTLD_NOW | RTLD_LOCAL);
    assert(h12 && h13);
    int (*run12)(void) = dlsym(h12, "run_client12"), (*run13)(void) = dlsym(h13, "run_client13");
    int (*c12)(void) = dlsym(h12, "rt12_counts"), (*c13)(void) = dlsym(h13, "rt13_counts");
    assert(run12() == 0 && run13() == 0);
    assert(c12() == 11 && c13() == 11);
    puts("MULTI_RT_O0_OK");
    return 0;
}
""",
    )
    out = _run_bin(runner, cl12, cl13, preload=[hook_o0, later_shim]).stdout
    assert "MULTI_RT_O0_OK" in out
