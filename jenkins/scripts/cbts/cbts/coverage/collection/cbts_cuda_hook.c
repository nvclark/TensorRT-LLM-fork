/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*
 * CBTS LD_PRELOAD CUDA kernel & CUDA Graph replay attribution probe.
 *
 * Zero CUDA toolkit header build dependency: uses ABI-compatible opaque handle
 * typedefs so the shared library builds with any POSIX C11 compiler (`cc`/`gcc`).
 */

#define _GNU_SOURCE
#include <dlfcn.h>
#include <elf.h>
#include <errno.h>
#include <fcntl.h>
#include <link.h>
#include <pthread.h>
#include <signal.h>
#include <spawn.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

typedef int cudaError_t, CUresult;
typedef void *cudaStream_t, *cudaEvent_t, *cudaGraph_t, *cudaGraphExec_t;
typedef void *CUfunction, *CUstream, *CUevent, *CUgraph, *CUgraphExec;

#define CBTS_CUDA_ERR_SYMBOL_NOT_FOUND 302
#define CBTS_CU_ERR_NOT_FOUND 500
#define CBTS_MISS_ERR(IS_DRV) ((IS_DRV) ? CBTS_CU_ERR_NOT_FOUND : CBTS_CUDA_ERR_SYMBOL_NOT_FOUND)
#define CBTS_GPA_FLAG_LEGACY_STREAM 0x1ULL
#define CBTS_GPA_FLAG_PTDS 0x2ULL
#define CBTS_NODE_TYPE_KERNEL 0
#define CBTS_NODE_TYPE_HOST 3
#define CBTS_NODE_TYPE_GRAPH 4
#define CBTS_NODE_TYPE_CONDITIONAL 13

typedef struct {
    unsigned int x, y, z;
} cbts_dim3_t;

typedef struct {
    cbts_dim3_t gridDim, blockDim;
    size_t dynamicSmemBytes;
    cudaStream_t stream;
    void* attrs;
    unsigned int numAttrs;
} cbts_cudaLaunchConfig_t;

typedef struct {
    unsigned int gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ, sharedMemBytes;
    CUstream hStream;
    void* attrs;
    unsigned int numAttrs;
} cbts_CUlaunchConfig_t;

typedef struct {
    void* func;
    cbts_dim3_t gridDim, blockDim;
    unsigned int sharedMemBytes;
    void **kernelParams, **extra;
} cbts_cudaKernelNodeParams_t;

typedef struct {
    CUfunction func;
    unsigned int gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ, sharedMemBytes;
    void **kernelParams, **extra;
} cbts_CUkernelNodeParamsV1_t;

typedef struct {
    CUfunction func;
    unsigned int gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ, sharedMemBytes;
    void **kernelParams, **extra, *kern, *ctx;
    unsigned char pad[64];
} cbts_CUkernelNodeParamsV2_t;

typedef struct {
    int type, reserved0[3];

    union {
        long long reserved1[29];
        cbts_CUkernelNodeParamsV2_t kern;
        void* child_graph;
    } u;
} cbts_genericNodeParams_t;

typedef struct {
    int result;
    void *errorNode, *errorFromNode;
} cbts_graphExecUpdateResultInfo_t;

#define CBTS_MAX_PENDING 32768
#define CBTS_MAX_SYM_LEN 1024
#define CBTS_MAX_STREAMS 256
#define CBTS_MAX_EVENTS 512
#define CBTS_MAX_GRAPHS 512
#define CBTS_MAX_GRAPH_KERNELS 1024
#define CBTS_MAX_RETAINED_LIBS 64

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static _Atomic pid_t g_owner_pid = 0;
static _Atomic int g_fork_observed = 0;
static atomic_int g_disabled = 0, g_drained_by_python = 0, g_overflow_taint = 0, g_loss_taint = 0;
static atomic_int g_dlsym_entered = 0;
static atomic_size_t g_pending_count = 0;
static _Atomic uint64_t g_drain_epoch = 1, g_spool_seq = 1;
/*
 * Initial-exec TLS: a preloaded object gets static TLS, reached without `__tls_get_addr`. Sanitizer runtimes interpose
 * `__tls_get_addr` and call `dlsym` (hooked below) while initializing, before their interposer can forward.
 */
#define CBTS_TLS __attribute__((tls_model("initial-exec"))) _Thread_local
static CBTS_TLS char g_tls_stream_anchor = 0;
static CBTS_TLS int g_in_cbts_dlsym = 0;

static char g_pending[CBTS_MAX_PENDING][CBTS_MAX_SYM_LEN];
static uint8_t g_pending_used[CBTS_MAX_PENDING];

typedef struct {
    size_t refs, capacity, used;
    size_t offsets[];
} cbts_symbols_t;

typedef struct {
    void *handle, *origin;
    int has_unknown, visited;
    size_t count;
    cbts_symbols_t* symbols;
} cbts_bag_t;

static cbts_bag_t g_capturing_streams[CBTS_MAX_STREAMS];
static cbts_bag_t g_captured_events[CBTS_MAX_EVENTS];
static cbts_bag_t g_graphs[CBTS_MAX_GRAPHS], g_graph_execs[CBTS_MAX_GRAPHS];

static void cbts_symbols_release(cbts_symbols_t* symbols) {
    if (symbols && --symbols->refs == 0)
        free(symbols);
}

static void cbts_bag_reset(cbts_bag_t* bag) {
    cbts_symbols_release(bag->symbols);
    *bag = (cbts_bag_t){.visited = bag->visited};
}

static int cbts_is_active_owner(void);

static void cbts_atfork_parent(void) {
    if (cbts_is_active_owner())
        atomic_store_explicit(&g_fork_observed, 1, memory_order_release);
}

static _Atomic unsigned int* g_shared_state = NULL;
static char g_post_final_err_path[4096];
static char g_post_final_spool_dir[4096];
static char g_post_final_stage[64];
static void cbts_sanitize_stage_filename(char const* src, char* dst, size_t cap);

__attribute__((constructor)) static void cbts_cuda_hook_ctor(void) {
    /*
     * Fix `g_owner_pid` once at load time: a forked child has `getpid() != g_owner_pid`
     * so it forwards CUDA calls while bypassing collector name lookups, drains, writes, and
     * `g_mu` locks (including destructor-first exit while a parent thread holds `g_mu`) until
     * `exec*()` loads a fresh process image.
     */
    pid_t expected = 0;
    if (atomic_compare_exchange_strong(&g_owner_pid, &expected, getpid())) {
        (void) pthread_atfork(NULL, cbts_atfork_parent, NULL);
        void* mp = mmap(
            NULL, 3 * sizeof(_Atomic unsigned int), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
        if (mp != MAP_FAILED) {
            g_shared_state = (_Atomic unsigned int*) mp;
            atomic_init(&g_shared_state[0], 0U);
            atomic_init(&g_shared_state[1], 0U);
            atomic_init(&g_shared_state[2], 0U);
        }
    }
    char const* dis = getenv("CBTS_DISABLE_CUDA_HOOK");
    if (dis && dis[0] && strcmp(dis, "0") != 0) {
        atomic_store_explicit(&g_disabled, 1, memory_order_release);
        return;
    }
}

static int cbts_is_active_owner_or_mark_fork(int mark_fork_cuda) {
    if (atomic_load_explicit(&g_disabled, memory_order_acquire) != 0) return 0;
    pid_t cur = getpid();
    pid_t owner = atomic_load_explicit(&g_owner_pid, memory_order_acquire);
    if (owner == 0 && atomic_compare_exchange_strong(&g_owner_pid, &owner, cur)) return 1;
    if (owner == cur) {
        if (mark_fork_cuda && g_post_final_err_path[0] != '\0') {
            int saved_e = errno;
            int efd = open(g_post_final_err_path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
            if (efd >= 0)
                close(efd);
            errno = saved_e;
        }
        return 1;
    }
    if (mark_fork_cuda) {
        if (g_shared_state)
            atomic_store_explicit(&g_shared_state[1], 1U, memory_order_release);
        int saved_e = errno;
        int owner_done = (g_shared_state && atomic_load_explicit(&g_shared_state[2], memory_order_acquire) != 0U)
            || (owner > 0 && kill(owner, 0) != 0 && errno == ESRCH);
        if (owner_done) {
            char const* sp_d = getenv("CBTS_NATIVE_SPOOL_DIR");
            char const* stg_e = getenv("CBTS_STAGE");
            if (sp_d && sp_d[0]) {
                char stg_s[64], err_p[4096];
                cbts_sanitize_stage_filename((stg_e && stg_e[0]) ? stg_e : "stage", stg_s, sizeof(stg_s));
                int n_ep = snprintf(err_p, sizeof(err_p), "%s/.cbtsnative.err.%s.%d.spool", sp_d, stg_s, (int) cur);
                if (n_ep > 0 && (size_t) n_ep < sizeof(err_p)) {
                    int efd = open(err_p, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
                    if (efd >= 0)
                        close(efd);
                }
            }
        }
        errno = saved_e;
    }
    return 0;
}

static int cbts_is_active_owner(void) {
    return cbts_is_active_owner_or_mark_fork(0);
}

static void cbts_mark_taint(int loss, int overflow) {
    if (cbts_is_active_owner()) {
        if (loss)
            atomic_fetch_or_explicit(&g_loss_taint, loss, memory_order_acq_rel);
        if (overflow)
            atomic_store_explicit(&g_overflow_taint, 1, memory_order_release);
    }
}

#define cbts_mark_overflow() cbts_mark_taint(0, 1)
#define cbts_mark_loss() cbts_mark_taint(1, 0)
#define cbts_mark_loss_and_overflow() cbts_mark_taint(1, 1)

static void* cbts_normalize_stream_key(void* stream, int is_ptsz) {
    if (stream == (void*) (uintptr_t) 1) return (void*) (uintptr_t) 1;
    if (stream == (void*) (uintptr_t) 2) return (void*) &g_tls_stream_anchor;
    return stream ? stream : (is_ptsz ? (void*) &g_tls_stream_anchor : (void*) (uintptr_t) 1);
}

/* --- Underlying `dlsym` & `RTLD_LOCAL`-aware symbol resolution with provider retention --- */

typedef void* (*cbts_dlsym_fn)(void*, char const*);
static _Atomic(void*) g_real_dlsym_ptr = NULL, g_self_fbase = NULL;
static _Atomic(void*) g_retained_libs[CBTS_MAX_RETAINED_LIBS];

__attribute__((visibility("default"))) void* dlsym(void* handle, char const* symbol);
__attribute__((visibility("default"))) void* dlvsym(void* handle, char const* symbol, char const* version);
static _Atomic(void*) g_real_dlvsym = NULL;

typedef struct {
    void* real_dlsym;
    void* real_dlvsym;
} cbts_dl_lookup_t;

static uintptr_t cbts_dyn_ptr(ElfW(Addr) base, ElfW(Addr) d_ptr) {
    return d_ptr < base ? (uintptr_t) (base + d_ptr) : (uintptr_t) d_ptr;
}

static int cbts_find_glibc_dl_cb(struct dl_phdr_info* info, size_t size, void* data) {
    (void) size;
    cbts_dl_lookup_t* out = (cbts_dl_lookup_t*) data;
    if (!info->dlpi_name || (!strstr(info->dlpi_name, "libc.so") && !strstr(info->dlpi_name, "libdl.so")))
        return 0;
    ElfW(Dyn) const* dyn = NULL;
    for (ElfW(Half) i = 0; i < info->dlpi_phnum; ++i) {
        if (info->dlpi_phdr[i].p_type == PT_DYNAMIC) {
            dyn = (ElfW(Dyn) const*) (info->dlpi_addr + info->dlpi_phdr[i].p_vaddr);
            break;
        }
    }
    if (!dyn) return 0;
    ElfW(Sym) const* symtab = NULL;
    char const* strtab = NULL;
    uint32_t const* hash = NULL;
    uint32_t const* gnuhash = NULL;
    for (; dyn->d_tag != DT_NULL; ++dyn) {
        if (dyn->d_tag == DT_SYMTAB)
            symtab = (ElfW(Sym) const*) cbts_dyn_ptr(info->dlpi_addr, dyn->d_un.d_ptr);
        else if (dyn->d_tag == DT_STRTAB)
            strtab = (char const*) cbts_dyn_ptr(info->dlpi_addr, dyn->d_un.d_ptr);
        else if (dyn->d_tag == DT_HASH)
            hash = (uint32_t const*) cbts_dyn_ptr(info->dlpi_addr, dyn->d_un.d_ptr);
        else if (dyn->d_tag == DT_GNU_HASH)
            gnuhash = (uint32_t const*) cbts_dyn_ptr(info->dlpi_addr, dyn->d_un.d_ptr);
    }
    if (!symtab || !strtab) return 0;
    size_t nsyms = 0;
    if (hash)
        nsyms = hash[1];
    else if (gnuhash) {
        uint32_t nbuckets = gnuhash[0], symoffset = gnuhash[1], bloom_sz = gnuhash[2];
        uint32_t const* buckets = (uint32_t const*) ((uintptr_t) (gnuhash + 4) + bloom_sz * sizeof(ElfW(Addr)));
        uint32_t const* chain = buckets + nbuckets;
        uint32_t max_sym = 0;
        int has_bkt = 0;
        uint32_t eff_off = symoffset > 0 ? symoffset : 1U;
        for (uint32_t b = 0; b < nbuckets; ++b) {
            if (buckets[b] >= eff_off && (!has_bkt || buckets[b] > max_sym)) {
                max_sym = buckets[b];
                has_bkt = 1;
            }
        }
        if (has_bkt) {
            while ((chain[max_sym - symoffset] & 1U) == 0)
                ++max_sym;
            nsyms = (size_t) max_sym + 1;
        }
    }
    for (size_t i = 0; i < nsyms; ++i) {
        if (symtab[i].st_shndx == SHN_UNDEF || symtab[i].st_shndx == SHN_ABS || symtab[i].st_value == 0)
            continue;
        char const* nm = strtab + symtab[i].st_name;
        void* addr = (void*) (info->dlpi_addr + symtab[i].st_value);
        if (!out->real_dlsym && strcmp(nm, "dlsym") == 0 && addr != (void*) &dlsym)
            out->real_dlsym = addr;
        else if (!out->real_dlvsym && strcmp(nm, "dlvsym") == 0 && addr != (void*) &dlvsym)
            out->real_dlvsym = addr;
    }
    return (out->real_dlsym && out->real_dlvsym) ? 1 : 0;
}

static cbts_dlsym_fn cbts_get_real_dlsym(void) {
    void* p = atomic_load_explicit(&g_real_dlsym_ptr, memory_order_acquire);
    if (!p) {
        cbts_dl_lookup_t lk = {NULL, NULL};
        dl_iterate_phdr(cbts_find_glibc_dl_cb, &lk);
        if (lk.real_dlvsym)
            atomic_store_explicit(&g_real_dlvsym, lk.real_dlvsym, memory_order_release);
        if (lk.real_dlsym) {
            p = lk.real_dlsym;
            atomic_store_explicit(&g_real_dlsym_ptr, p, memory_order_release);
        }
    }
    cbts_dlsym_fn fn = NULL;
    memcpy(&fn, &p, sizeof(fn));
    return fn;
}

static void* cbts_real_dlsym(void* handle, char const* symbol) {
    cbts_dlsym_fn fn = cbts_get_real_dlsym();
    return fn ? fn(handle, symbol) : NULL;
}

static void* cbts_get_self_fbase(void) {
    void* base = atomic_load_explicit(&g_self_fbase, memory_order_acquire);
    Dl_info info;
    if (!base && dladdr((void const*) &cbts_get_self_fbase, &info) && info.dli_fbase) {
        base = info.dli_fbase;
        atomic_store_explicit(&g_self_fbase, base, memory_order_release);
    }
    return base;
}

static int cbts_is_self_addr(void const* addr) {
    Dl_info info;
    void* self_base = addr ? cbts_get_self_fbase() : NULL;
    return (self_base && dladdr(addr, &info) && info.dli_fbase == self_base) ? 1 : 0;
}

static void cbts_retain_lib_handle(void* h) {
    if (!h) return;
    for (size_t i = 0; i < CBTS_MAX_RETAINED_LIBS; ++i) {
        void* cur = atomic_load_explicit(&g_retained_libs[i], memory_order_acquire);
        if (!cur) {
            void* expected = NULL;
            if (atomic_compare_exchange_strong(&g_retained_libs[i], &expected, h)) return;
            cur = expected;
        }
        if (cur == h) {
            dlclose(h);
            return;
        }
    }
}

static int cbts_retain_addr_provider(void const* addr) {
    Dl_info info;
    if (addr && dladdr(addr, &info) && info.dli_fname && info.dli_fname[0]) {
        void* h = dlopen(info.dli_fname, RTLD_LAZY | RTLD_NOLOAD);
        if (!h) return 0;
        struct link_map* lm = NULL;
        if (dlinfo(h, RTLD_DI_LINKMAP, &lm) != 0 || !lm || (void const*) lm->l_addr != info.dli_fbase) {
            dlclose(h);
            return 0;
        }
        cbts_retain_lib_handle(h);
        return 1;
    }
    return 0;
}

static void* cbts_dlsym_or_gpa_on_handle(void* h, char const* sym, int is_driver) {
    if (!h || !sym || !sym[0]) return NULL;
    void* p = cbts_real_dlsym(h, sym);
    if (p && !cbts_is_self_addr(p)) return p;
    if (!is_driver || strcmp(sym, "cuGetProcAddress") == 0 || strcmp(sym, "cuGetProcAddress_v2") == 0)
        return NULL;
    void* gpa2_raw = cbts_real_dlsym(h, "cuGetProcAddress_v2");
    void* gpa1_raw = gpa2_raw ? NULL : cbts_real_dlsym(h, "cuGetProcAddress");
    if ((!gpa2_raw || cbts_is_self_addr(gpa2_raw)) && (!gpa1_raw || cbts_is_self_addr(gpa1_raw)))
        return NULL;
    CUresult (*gpa2)(char const*, void**, int, uint64_t, void*) = NULL;
    CUresult (*gpa1)(char const*, void**, int, uint64_t) = NULL;
    if (gpa2_raw && !cbts_is_self_addr(gpa2_raw))
        memcpy(&gpa2, &gpa2_raw, sizeof(gpa2));
    else
        memcpy(&gpa1, &gpa1_raw, sizeof(gpa1));

    char base_sym[128];
    size_t slen = strlen(sym);
    if (slen == 0 || slen >= sizeof(base_sym)) return NULL;
    memcpy(base_sym, sym, slen + 1);
    int is_ptsz = 0;
    if (slen > 5 && strcmp(base_sym + slen - 5, "_ptsz") == 0) {
        is_ptsz = 1;
        slen -= 5;
        base_sym[slen] = '\0';
    }
    int has_v2 = 0;
    if (slen > 3 && strcmp(base_sym + slen - 3, "_v2") == 0) {
        has_v2 = 1;
        slen -= 3;
        base_sym[slen] = '\0';
    }

    int qver = (!has_v2 && strcmp(base_sym, "cuGraphKernelNodeSetParams") == 0) ? 10000
        : (has_v2 && strcmp(base_sym, "cuGraphAddNode") == 0)                   ? 12030
        : (has_v2 && strcmp(base_sym, "cuGraphKernelNodeSetParams") == 0)       ? 12000
        : ((has_v2 && strcmp(base_sym, "cuGraphInstantiate") == 0)
              || (!has_v2
                  && (strcmp(base_sym, "cuGraphAddKernelNode") == 0
                      || strcmp(base_sym, "cuGraphExecKernelNodeSetParams") == 0
                      || strcmp(base_sym, "cuGraphKernelNodeGetParams") == 0
                      || strcmp(base_sym, "cuGraphInstantiate") == 0 || strcmp(base_sym, "cuGraphExecUpdate") == 0)))
        ? 11040
        : 12020;

    uint64_t flags_try[2]
        = {is_ptsz ? CBTS_GPA_FLAG_PTDS : CBTS_GPA_FLAG_LEGACY_STREAM, is_ptsz ? CBTS_GPA_FLAG_PTDS : 0ULL};
    size_t n_try = is_ptsz ? 1 : 2;
    for (size_t t = 0; t < n_try; ++t) {
        void* tmp = NULL;
        CUresult rc = gpa2 ? gpa2(base_sym, &tmp, qver, flags_try[t], NULL) : gpa1(base_sym, &tmp, qver, flags_try[t]);
        if (rc == 0 && tmp && !cbts_is_self_addr(tmp)) return tmp;
    }
    return NULL;
}

/* `cudaRuntimeGetVersion` as seen from the loaded object `h` (its own definition first); 0 if unknown. */
static int cbts_handle_runtime_version(void* h) {
    void* raw = h ? cbts_real_dlsym(h, "cudaRuntimeGetVersion") : NULL;
    cudaError_t (*get_version)(int*) = NULL;
    int ver = 0;
    memcpy(&get_version, &raw, sizeof(get_version));
    return (get_version && get_version(&ver) == 0 && ver > 0) ? ver : 0;
}

typedef struct {
    char const *sym, *family;
    int is_driver, found_version;
    void *found_addr, *found_handle;
} cbts_phdr_search_t;

/* Keeps the first match, except within the cudart family, where the newest runtime wins whatever the load order. */
static int cbts_phdr_find_cb(struct dl_phdr_info* info, size_t size, void* data) {
    (void) size;
    cbts_phdr_search_t* ctx = (cbts_phdr_search_t*) data;
    if (!info->dlpi_name || !info->dlpi_name[0] || (void*) info->dlpi_addr == cbts_get_self_fbase())
        return 0;
    char const* slash = strrchr(info->dlpi_name, '/');
    if (ctx->family && strncmp(slash ? slash + 1 : info->dlpi_name, ctx->family, strlen(ctx->family)) != 0)
        return 0;
    void* h = dlopen(info->dlpi_name, RTLD_LAZY | RTLD_NOLOAD);
    void* p = h ? cbts_dlsym_or_gpa_on_handle(h, ctx->sym, ctx->is_driver) : NULL;
    int newest_wins = ctx->family && !ctx->is_driver;
    int ver = (p && newest_wins) ? cbts_handle_runtime_version(h) : 0;
    if (p && (!ctx->found_addr || ver > ctx->found_version)) {
        if (ctx->found_handle)
            dlclose(ctx->found_handle);
        ctx->found_addr = p;
        ctx->found_handle = h;
        ctx->found_version = ver;
    } else if (h)
        dlclose(h);
    return (ctx->found_addr && !newest_wins) ? 1 : 0;
}

static void* cbts_find_in_loaded_libs(char const* sym, int is_driver) {
    if (!sym || !sym[0]) return NULL;
    void* p = cbts_real_dlsym(RTLD_NEXT, sym);
    if (p && !cbts_is_self_addr(p)) {
        cbts_retain_addr_provider(p);
        return p;
    }
    /* Loaded objects of the provider's soname family (any version, also `RTLD_LOCAL`) first, then all others. */
    cbts_phdr_search_t search = {sym, is_driver ? "libcuda.so" : "libcudart", is_driver, 0, NULL, NULL};
    for (int pass = 0; pass < 2; ++pass, search.family = NULL) {
        dl_iterate_phdr(cbts_phdr_find_cb, &search);
        if (search.found_addr) {
            cbts_retain_lib_handle(search.found_handle);
            return search.found_addr;
        }
    }
    return NULL;
}

static void* cbts_resolve_slot(_Atomic(void*)* slot, char const* sym, int is_driver) {
    void* p = atomic_load_explicit(slot, memory_order_acquire);
    if (!p && (p = cbts_find_in_loaded_libs(sym, is_driver)) != NULL) {
        void* expected = NULL;
        if (!atomic_compare_exchange_strong(slot, &expected, p))
            p = expected;
    }
    return p;
}

typedef struct {
    _Atomic(void const*) fbase[4];
    _Atomic(void*) ptr[4];
} cbts_rt_cache_t;

static void* cbts_resolve_rt_caller(
    cbts_rt_cache_t* cache, char const* sym, char const* fb, void const* caller_pc) {
    Dl_info cinfo = {0};
    void const* cbase = (caller_pc && dladdr(caller_pc, &cinfo)) ? cinfo.dli_fbase : NULL;
    for (size_t i = 0; cbase && i < 4; ++i) {
        if (atomic_load_explicit(&cache->fbase[i], memory_order_acquire) == cbase) {
            void* cached = atomic_load_explicit(&cache->ptr[i], memory_order_acquire);
            if (cached) return cached;
        }
    }
    void* p = NULL;
    struct link_map* caller_lm = NULL;
    if (caller_pc)
        (void)dladdr1(caller_pc, &cinfo, (void**)&caller_lm, RTLD_DL_LINKMAP);
    if (!p && cinfo.dli_fname && cinfo.dli_fname[0]) {
        void* hc = dlopen(cinfo.dli_fname, RTLD_LAZY | RTLD_NOLOAD);
        if (hc) {
            void* cand = cbts_real_dlsym(hc, sym);
            if ((!cand || cbts_is_self_addr(cand)) && fb)
                cand = cbts_real_dlsym(hc, fb);
            if (cand && !cbts_is_self_addr(cand)) {
                cbts_retain_addr_provider(cand);
                p = cand;
            }
            dlclose(hc);
        }
    }
    if (!p && caller_lm && caller_lm->l_ld) {
        char const* strtab = NULL;
        for (ElfW(Dyn) const* d = caller_lm->l_ld; d->d_tag != DT_NULL; ++d) {
            if (d->d_tag == DT_STRTAB && d->d_un.d_ptr) {
                uintptr_t sp = (uintptr_t)d->d_un.d_ptr;
                strtab = (char const*)(sp > (uintptr_t)caller_lm->l_addr ? sp : (uintptr_t)caller_lm->l_addr + sp);
                break;
            }
        }
        for (ElfW(Dyn) const* d = strtab ? caller_lm->l_ld : NULL; d && d->d_tag != DT_NULL && !p; ++d) {
            if (d->d_tag == DT_NEEDED) {
                char const* dep = strtab + d->d_un.d_val;
                if (strstr(dep, "cudart")) {
                    void* hd = dlopen(dep, RTLD_LAZY | RTLD_NOLOAD);
                    if (hd) {
                        void* cand = cbts_real_dlsym(hd, sym);
                        if ((!cand || cbts_is_self_addr(cand)) && fb)
                            cand = cbts_real_dlsym(hd, fb);
                        if (cand && !cbts_is_self_addr(cand)) {
                            cbts_retain_addr_provider(cand);
                            p = cand;
                        }
                        dlclose(hd);
                    }
                }
            }
        }
    }
    if (!p)
        p = cbts_find_in_loaded_libs(sym, 0);
    if (!p && fb)
        p = cbts_find_in_loaded_libs(fb, 0);
    for (size_t i = 0; p && cbase && i < 4; ++i) {
        void const* cur = atomic_load_explicit(&cache->fbase[i], memory_order_acquire);
        if (cur == cbase) break;
        if (!cur) {
            void const* exp = NULL;
            if (atomic_compare_exchange_strong(&cache->fbase[i], &exp, cbase)) {
                atomic_store_explicit(&cache->ptr[i], p, memory_order_release);
                break;
            }
        }
    }
    return p;
}

/*
 * `cudaRuntimeGetVersion` of the library defining `fn`: the cudart a call is forwarded to, possibly an `RTLD_LOCAL`
 * copy that neither `RTLD_NEXT` nor build-time headers describe; 0 if unknown. Queried per call, not cached: the
 * answer belongs to the target, and the graph update/add-node APIs that need it are not on a hot path.
 */
static int cbts_target_runtime_version(void const* fn) {
    Dl_info info;
    void* h = (fn && dladdr(fn, &info) && info.dli_fname && info.dli_fname[0])
        ? dlopen(info.dli_fname, RTLD_LAZY | RTLD_NOLOAD)
        : NULL;
    int ver = cbts_handle_runtime_version(h);
    if (h)
        dlclose(h);
    return ver;
}

/* --- Kernel name & graph introspection function pointers --- */

static _Atomic(void*) g_real_cuFuncGetName_ptr = NULL, g_real_cuKernelGetName_ptr = NULL;
static _Atomic(void*) g_real_cuGraphGetNodes_ptr = NULL, g_real_cuGraphNodeGetType_ptr = NULL,
                      g_real_cuGraphKernelNodeGetParamsV2_ptr = NULL, g_real_cuGraphKernelNodeGetParamsV1_ptr = NULL,
                      g_real_cuGraphChildGraphNodeGetGraph_ptr = NULL;
static _Atomic(void*) g_real_cudaGraphGetNodes_ptr = NULL, g_real_cudaGraphNodeGetType_ptr = NULL,
                      g_real_cudaGraphKernelNodeGetParams_ptr = NULL, g_real_cudaGraphChildGraphNodeGetGraph_ptr = NULL;

typedef struct {
    char const *dlsym_name, *gpa_name;
    int gpa_ver_rule;
    _Atomic(void*)* slot;
} cbts_drv_helper_desc_t;

static cbts_drv_helper_desc_t const g_drv_helpers[] = {
    {"cuFuncGetName", "cuFuncGetName", 11030, &g_real_cuFuncGetName_ptr},
    {"cuKernelGetName", "cuKernelGetName", 12000, &g_real_cuKernelGetName_ptr},
    {"cuGraphGetNodes", "cuGraphGetNodes", 11030, &g_real_cuGraphGetNodes_ptr},
    {"cuGraphNodeGetType", "cuGraphNodeGetType", 11030, &g_real_cuGraphNodeGetType_ptr},
    {"cuGraphKernelNodeGetParams_v2", "cuGraphKernelNodeGetParams", -12000, &g_real_cuGraphKernelNodeGetParamsV2_ptr},
    {"cuGraphKernelNodeGetParams", NULL, 0, &g_real_cuGraphKernelNodeGetParamsV1_ptr},
    {"cuGraphChildGraphNodeGetGraph", "cuGraphChildGraphNodeGetGraph", 11030,
        &g_real_cuGraphChildGraphNodeGetGraph_ptr},
};

static void cbts_store_if_null(_Atomic(void*)* slot, void* val) {
    if (val && !cbts_is_self_addr(val)) {
        if (atomic_load_explicit(slot, memory_order_acquire) != NULL) return;
        if (!cbts_retain_addr_provider(val)) {
            cbts_mark_loss_and_overflow();
            return;
        }
        void* expected = NULL;
        (void) atomic_compare_exchange_strong(slot, &expected, val);
    }
}

static void cbts_format_kernel_sym(char const* name, char* out, size_t cap) {
    out[0] = '\0';
    if (!name || !name[0] || !cbts_is_active_owner() || cap <= 13) return;
    if (strnlen(name, cap - 12) >= cap - 13) {
        cbts_mark_loss_and_overflow();
        return;
    }
    (void) snprintf(out, cap, "cuda_kernel:%s", name);
}

static void cbts_resolve_drv_sym(void* obj, int kern_first, char* out, size_t cap) {
    out[0] = '\0';
    if (!obj || !cbts_is_active_owner()) return;
    cbts_resolve_slot(&g_real_cuFuncGetName_ptr, "cuFuncGetName", 1);
    cbts_resolve_slot(&g_real_cuKernelGetName_ptr, "cuKernelGetName", 1);
    _Atomic(void*)* order[2] = {kern_first ? &g_real_cuKernelGetName_ptr : &g_real_cuFuncGetName_ptr,
        kern_first ? &g_real_cuFuncGetName_ptr : &g_real_cuKernelGetName_ptr};
    for (int i = 0; i < 2; ++i) {
        void* raw = atomic_load_explicit(order[i], memory_order_acquire);
        if (raw) {
            CUresult (*fn)(char const**, void*) = NULL;
            char const* name = NULL;
            memcpy(&fn, &raw, sizeof(fn));
            if (fn(&name, obj) == 0 && name && name[0]) {
                cbts_format_kernel_sym(name, out, cap);
                return;
            }
        }
    }
}

static void cbts_resolve_host_func(void const* func, char* out, size_t cap) {
    out[0] = '\0';
    Dl_info info;
    if (func && cbts_is_active_owner() && dladdr(func, &info) && info.dli_sname && info.dli_sname[0])
        cbts_format_kernel_sym(info.dli_sname, out, cap);
}

static void cbts_resolve_drv_kern_params(void const* params, int is_v2, char* sym, size_t cap) {
    sym[0] = '\0';
    if (!params || !cbts_is_active_owner()) return;
    if (is_v2) {
        cbts_CUkernelNodeParamsV2_t const* p2 = (cbts_CUkernelNodeParamsV2_t const*) params;
        if (p2->func)
            cbts_resolve_drv_sym(p2->func, 0, sym, cap);
        if (!sym[0] && p2->kern)
            cbts_resolve_drv_sym(p2->kern, 1, sym, cap);
    } else if (((cbts_CUkernelNodeParamsV1_t const*) params)->func) {
        cbts_resolve_drv_sym(((cbts_CUkernelNodeParamsV1_t const*) params)->func, 0, sym, cap);
    }
}

/* --- Pending hash table, unified bag helpers, event capture, and CUgraph introspection --- */

static uint64_t cbts_hash_str(char const* s) {
    uint64_t h = 1469598103934665603ULL;
    for (unsigned char const* p = (unsigned char const*) s; *p; ++p)
        h = (h ^ (uint64_t) (*p)) * 1099511628211ULL;
    return h;
}

static void cbts_insert_pending_locked(char const* sym) {
    if (!sym || !sym[0]) return;
    if (strlen(sym) >= CBTS_MAX_SYM_LEN - 1)
        cbts_mark_overflow();
    size_t cur_cnt = atomic_load_explicit(&g_pending_count, memory_order_relaxed);
    if (cur_cnt >= (CBTS_MAX_PENDING * 3) / 4) {
        cbts_mark_overflow();
        return;
    }
    uint64_t mask = CBTS_MAX_PENDING - 1, idx = cbts_hash_str(sym) & mask;
    for (size_t step = 0; step < CBTS_MAX_PENDING; ++step) {
        if (!g_pending_used[idx]) {
            strncpy(g_pending[idx], sym, CBTS_MAX_SYM_LEN - 1);
            g_pending[idx][CBTS_MAX_SYM_LEN - 1] = '\0';
            g_pending_used[idx] = 1;
            atomic_store_explicit(&g_pending_count, cur_cnt + 1, memory_order_release);
            return;
        }
        if (strncmp(g_pending[idx], sym, CBTS_MAX_SYM_LEN) == 0) return;
        idx = (idx + 1) & mask;
    }
    cbts_mark_overflow();
}

static char const* cbts_bag_symbol(cbts_bag_t const* bag, size_t i) {
    cbts_symbols_t const* s = bag->symbols;
    return (char const*) s + s->capacity - s->offsets[i];
}

static void cbts_bag_append(cbts_bag_t* bag, char const* raw_sym) {
    if (!bag || !raw_sym || !raw_sym[0]) return;
    size_t len = strnlen(raw_sym, CBTS_MAX_SYM_LEN);
    if (len >= CBTS_MAX_SYM_LEN - 1) {
        bag->has_unknown = 1;
        cbts_mark_loss_and_overflow();
        return;
    }
    char const* sym = raw_sym;
    size_t lo = 0, hi = bag->count;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        int cmp = strcmp(cbts_bag_symbol(bag, mid), sym);
        if (cmp == 0) return;
        if (cmp < 0)
            lo = mid + 1;
        else
            hi = mid;
    }
    if (bag->count >= CBTS_MAX_GRAPH_KERNELS) {
        bag->has_unknown = 1;
        cbts_mark_overflow();
        return;
    }
    size_t const bytes = len + 1;
    cbts_symbols_t* s = bag->symbols;
    size_t const used = s ? s->used : 0;
    size_t const index_bytes = bag->count * sizeof(*s->offsets);
    size_t const need = sizeof(*s) + index_bytes + sizeof(*s->offsets) + used + bytes;
    if (!s || s->refs > 1 || need > s->capacity) {
        size_t const limit = sizeof(*s) + CBTS_MAX_GRAPH_KERNELS * (CBTS_MAX_SYM_LEN + sizeof(*s->offsets));
        size_t capacity = s ? s->capacity : CBTS_MAX_SYM_LEN;
        while (capacity < need)
            capacity *= 2;
        if (capacity > limit)
            capacity = limit;
        cbts_symbols_t* next = (cbts_symbols_t*) malloc(capacity);
        if (!next) {
            bag->has_unknown = 1;
            cbts_mark_loss_and_overflow();
            return;
        }
        next->refs = 1;
        next->capacity = capacity;
        next->used = used;
        if (s) {
            memcpy(next->offsets, s->offsets, index_bytes);
            memcpy((char*) next + capacity - used, (char const*) s + s->capacity - used, used);
            cbts_symbols_release(s);
        }
        bag->symbols = s = next;
    }
    memmove(s->offsets + lo + 1, s->offsets + lo, (bag->count - lo) * sizeof(*s->offsets));
    s->used += bytes;
    memcpy((char*) s + s->capacity - s->used, sym, bytes);
    s->offsets[lo] = s->used;
    ++bag->count;
}

static cbts_bag_t* cbts_bag_get_locked(cbts_bag_t* arr, size_t cap, void* handle, int alloc, int loss_on_full)
{
    if (!handle) return NULL;
    cbts_bag_t* free_slot = NULL;
    for (size_t i = 0; i < cap; ++i) {
        if (arr[i].handle == handle) return &arr[i];
        if (!free_slot && !arr[i].handle)
            free_slot = &arr[i];
        if (!arr[i].visited) break;
    }
    if (!alloc) return NULL;
    if (!free_slot) {
        cbts_mark_taint(loss_on_full, 1);
        return NULL;
    }
    cbts_bag_reset(free_slot);
    free_slot->visited = 1;
    free_slot->handle = free_slot->origin = handle;
    return free_slot;
}

static void cbts_bag_merge_locked(cbts_bag_t* dst, cbts_bag_t const* src) {
    dst->has_unknown |= src->has_unknown;
    if (!src->symbols || dst->symbols == src->symbols) return;
    if (!dst->symbols) {
        dst->symbols = src->symbols;
        ++dst->symbols->refs;
        dst->count = src->count;
        return;
    }
    for (size_t i = 0; i < src->count; ++i)
        cbts_bag_append(dst, cbts_bag_symbol(src, i));
}

static void cbts_evict_bag_handle(cbts_bag_t* arr, size_t cap, void* handle) {
    if (!handle || !cbts_is_active_owner()) return;
    pthread_mutex_lock(&g_mu);
    cbts_bag_t* b = cbts_bag_get_locked(arr, cap, handle, 0, 0);
    if (b)
        cbts_bag_reset(b);
    pthread_mutex_unlock(&g_mu);
}

static void cbts_record_direct_launch(char const* sym, void* stream, int is_ptsz, uint64_t entry_epoch)
{
    if (!cbts_is_active_owner_or_mark_fork(1)) return;
    void* key = cbts_normalize_stream_key(stream, is_ptsz);
    pthread_mutex_lock(&g_mu);
    cbts_bag_t* s_bag = cbts_bag_get_locked(g_capturing_streams, CBTS_MAX_STREAMS, key, 0, 0);
    if (!sym || !sym[0]) {
        if (entry_epoch == 0 || entry_epoch == atomic_load_explicit(&g_drain_epoch, memory_order_acquire))
            cbts_mark_loss();
        else
            cbts_mark_loss_and_overflow();
        if (s_bag)
            s_bag->has_unknown = 1;
    } else {
        if (entry_epoch == 0 || entry_epoch == atomic_load_explicit(&g_drain_epoch, memory_order_acquire))
            cbts_insert_pending_locked(sym);
        else
            cbts_mark_loss_and_overflow();
        if (s_bag)
            cbts_bag_append(s_bag, sym);
    }
    pthread_mutex_unlock(&g_mu);
}

/* Drops the bag of stream `key` and every stream or event bag joined into the capture rooted at `root`. */
static void cbts_reset_capture_family_locked(void* key, void* root) {
    for (size_t i = 0; i < CBTS_MAX_STREAMS; ++i)
        if (g_capturing_streams[i].handle
            && (g_capturing_streams[i].handle == key || g_capturing_streams[i].origin == root))
            cbts_bag_reset(&g_capturing_streams[i]);
    for (size_t i = 0; i < CBTS_MAX_EVENTS; ++i)
        if (g_captured_events[i].handle && g_captured_events[i].origin == root)
            cbts_bag_reset(&g_captured_events[i]);
}

static void cbts_mark_capture_family_unknown_locked(void* root) {
    for (size_t i = 0; i < CBTS_MAX_STREAMS; ++i) {
        if (g_capturing_streams[i].handle && (g_capturing_streams[i].handle == root || g_capturing_streams[i].origin == root))
            g_capturing_streams[i].has_unknown = 1;
    }
}

static void cbts_record_stream_begin_capture(void* stream, int is_ptsz) {
    if (!cbts_is_active_owner()) return;
    void* key = cbts_normalize_stream_key(stream, is_ptsz);
    pthread_mutex_lock(&g_mu);
    cbts_reset_capture_family_locked(key, key);
    (void) cbts_bag_get_locked(g_capturing_streams, CBTS_MAX_STREAMS, key, 1, 0);
    pthread_mutex_unlock(&g_mu);
}

static void cbts_record_stream_host_func(void* stream, int is_ptsz) {
    if (!cbts_is_active_owner()) return;
    void* key = cbts_normalize_stream_key(stream, is_ptsz);
    pthread_mutex_lock(&g_mu);
    cbts_bag_t* s_bag = cbts_bag_get_locked(g_capturing_streams, CBTS_MAX_STREAMS, key, 0, 0);
    if (s_bag)
        s_bag->has_unknown = 1;
    pthread_mutex_unlock(&g_mu);
}

static void cbts_record_event_record(void* event, void* stream, int is_ptsz) {
    if (!event || !cbts_is_active_owner()) return;
    void* key = cbts_normalize_stream_key(stream, is_ptsz);
    pthread_mutex_lock(&g_mu);
    cbts_bag_t* s_bag = cbts_bag_get_locked(g_capturing_streams, CBTS_MAX_STREAMS, key, 0, 0);
    if (s_bag) {
        cbts_bag_t* e_bag = cbts_bag_get_locked(g_captured_events, CBTS_MAX_EVENTS, event, 1, 0);
        if (e_bag) {
            cbts_bag_reset(e_bag);
            e_bag->handle = event;
            e_bag->origin = s_bag->origin;
            cbts_bag_merge_locked(e_bag, s_bag);
        } else {
            s_bag->has_unknown = 1;
            cbts_mark_capture_family_unknown_locked(s_bag->origin ? s_bag->origin : key);
        }
    } else {
        cbts_bag_t* old_ev = cbts_bag_get_locked(g_captured_events, CBTS_MAX_EVENTS, event, 0, 0);
        if (old_ev)
            cbts_bag_reset(old_ev);
    }
    pthread_mutex_unlock(&g_mu);
}

static void cbts_record_stream_wait_event(void* stream, void* event, int is_ptsz) {
    if (!event || !cbts_is_active_owner()) return;
    void* key = cbts_normalize_stream_key(stream, is_ptsz);
    pthread_mutex_lock(&g_mu);
    cbts_bag_t* e_bag = cbts_bag_get_locked(g_captured_events, CBTS_MAX_EVENTS, event, 0, 0);
    if (e_bag && e_bag->origin && cbts_bag_get_locked(g_capturing_streams, CBTS_MAX_STREAMS, e_bag->origin, 0, 0))
    {
        cbts_bag_t* dst = cbts_bag_get_locked(g_capturing_streams, CBTS_MAX_STREAMS, key, 1, 0);
        if (dst) {
            if (dst->origin == key && key != e_bag->origin && dst->count == 0 && !dst->has_unknown)
                dst->origin = e_bag->origin;
            cbts_bag_merge_locked(dst, e_bag);
        } else
            cbts_mark_capture_family_unknown_locked(e_bag->origin);
    }
    pthread_mutex_unlock(&g_mu);
}

static void cbts_record_stream_end_capture(void* stream, void* graph, int is_ptsz) {
    if (!cbts_is_active_owner()) return;
    void* key = cbts_normalize_stream_key(stream, is_ptsz);
    pthread_mutex_lock(&g_mu);
    cbts_bag_t* s_bag = cbts_bag_get_locked(g_capturing_streams, CBTS_MAX_STREAMS, key, 0, 0);
    if (graph) {
        cbts_bag_t* g_bag = cbts_bag_get_locked(g_graphs, CBTS_MAX_GRAPHS, graph, 1, 1);
        if (g_bag) {
            if (s_bag) {
                g_bag->has_unknown &= ~2;
                cbts_bag_merge_locked(g_bag, s_bag);
            } else
                g_bag->has_unknown = 1;
        }
    }
    cbts_reset_capture_family_locked(key, s_bag ? s_bag->origin : key);
    pthread_mutex_unlock(&g_mu);
}

static int cbts_introspect_graph_recursive(void* graph, cbts_bag_t* out, int depth) {
    if (!graph || !out || !cbts_is_active_owner()) return 0;
    if (depth > 16) {
        out->has_unknown = 1;
        return 1;
    }
    void* drv_gn = cbts_resolve_slot(&g_real_cuGraphGetNodes_ptr, "cuGraphGetNodes", 1);
    void* drv_nt = cbts_resolve_slot(&g_real_cuGraphNodeGetType_ptr, "cuGraphNodeGetType", 1);
    int use_drv = (drv_gn != NULL && drv_nt != NULL);
    void* gn_raw = use_drv ? drv_gn : cbts_resolve_slot(&g_real_cudaGraphGetNodes_ptr, "cudaGraphGetNodes", 0);
    void* nt_raw = use_drv ? drv_nt : cbts_resolve_slot(&g_real_cudaGraphNodeGetType_ptr, "cudaGraphNodeGetType", 0);
    if (!gn_raw || !nt_raw) return 0;
    CUresult (*get_nodes)(void*, void**, size_t*) = NULL;
    CUresult (*get_type)(void*, int*) = NULL;
    memcpy(&get_nodes, &gn_raw, sizeof(get_nodes));
    memcpy(&get_type, &nt_raw, sizeof(get_type));

    size_t num_nodes = 0;
    if (get_nodes(graph, NULL, &num_nodes) != 0) return 0;
    if (num_nodes == 0) return 1;
    void* stack_nodes[128];
    void** nodes = (num_nodes <= 128) ? stack_nodes : (void**) malloc(num_nodes * sizeof(void*));
    if (!nodes) {
        out->has_unknown = 1;
        return 1;
    }
    int ok = (get_nodes(graph, nodes, &num_nodes) == 0);
    for (size_t i = 0; ok && i < num_nodes; ++i) {
        int ntype = -1;
        if (get_type(nodes[i], &ntype) != 0)
            out->has_unknown = 1;
        else if (ntype == CBTS_NODE_TYPE_KERNEL) {
            char sym[CBTS_MAX_SYM_LEN] = {0};
            void* kp2 = use_drv
                ? cbts_resolve_slot(&g_real_cuGraphKernelNodeGetParamsV2_ptr, "cuGraphKernelNodeGetParams_v2", 1)
                : NULL;
            void* kp = use_drv
                ? (kp2 ? kp2
                       : cbts_resolve_slot(&g_real_cuGraphKernelNodeGetParamsV1_ptr, "cuGraphKernelNodeGetParams", 1))
                : cbts_resolve_slot(&g_real_cudaGraphKernelNodeGetParams_ptr, "cudaGraphKernelNodeGetParams", 0);
            if (kp) {
                CUresult (*fn)(void*, void*) = NULL;
                cbts_CUkernelNodeParamsV2_t p = {0};
                memcpy(&fn, &kp, sizeof(fn));
                if (fn(nodes[i], &p) == 0) {
                    if (use_drv)
                        cbts_resolve_drv_kern_params(&p, kp2 != NULL, sym, sizeof(sym));
                    else if (p.func)
                        cbts_resolve_host_func(p.func, sym, sizeof(sym));
                }
            }
            if (sym[0])
                cbts_bag_append(out, sym);
            else
                out->has_unknown = 1;
        } else if (ntype == CBTS_NODE_TYPE_GRAPH) {
            void* cg_raw = use_drv
                ? cbts_resolve_slot(&g_real_cuGraphChildGraphNodeGetGraph_ptr, "cuGraphChildGraphNodeGetGraph", 1)
                : cbts_resolve_slot(&g_real_cudaGraphChildGraphNodeGetGraph_ptr, "cudaGraphChildGraphNodeGetGraph", 0);
            void* child_graph = NULL;
            if (cg_raw) {
                CUresult (*cg_fn)(void*, void**) = NULL;
                memcpy(&cg_fn, &cg_raw, sizeof(cg_fn));
                if (cg_fn(nodes[i], &child_graph) != 0)
                    child_graph = NULL;
            }
            if (!child_graph || !cbts_introspect_graph_recursive(child_graph, out, depth + 1))
                out->has_unknown = 1;
        } else if (ntype == CBTS_NODE_TYPE_HOST || ntype == CBTS_NODE_TYPE_CONDITIONAL)
            out->has_unknown = 1;
    }
    if (nodes != stack_nodes)
        free(nodes);
    return ok;
}

static void cbts_init_or_taint_bag(cbts_bag_t* table, void* handle, int reset_clean) {
    if (!handle || !cbts_is_active_owner()) return;
    pthread_mutex_lock(&g_mu);
    cbts_bag_t* b = cbts_bag_get_locked(table, CBTS_MAX_GRAPHS, handle, 1, 1);
    if (b) {
        if (reset_clean) {
            cbts_bag_reset(b);
            b->handle = b->origin = handle;
        } else
            b->has_unknown = 1;
    }
    pthread_mutex_unlock(&g_mu);
}

static void cbts_downgrade_bag_kernels_to_meta_locked(cbts_bag_t* b) {
    if (!b || b->count == 0) return;
    cbts_bag_t demoted = {.handle = b->handle, .origin = b->origin, .has_unknown = b->has_unknown, .visited = b->visited};
    char mbuf[CBTS_MAX_SYM_LEN];
    for (size_t i = 0; i < b->count; ++i) {
        char const* cur = cbts_bag_symbol(b, i);
        int is_k = (strncmp(cur, "cuda_kernel:", 12) == 0);
        if (is_k) (void) snprintf(mbuf, sizeof(mbuf), "cuda_kernel_meta:%s", cur + 12);
        cbts_bag_append(&demoted, is_k ? mbuf : cur);
    }
    cbts_bag_reset(b); *b = demoted;
}

static void cbts_sync_graph_from_source(
    cbts_bag_t* dst_table, void* dst_handle, void* src_graph, int introspect_mode, int replace_dst) {
    if (!dst_handle || !cbts_is_active_owner()) return;
    cbts_bag_t intro = {0};
    int ok = (introspect_mode == 2) ? cbts_introspect_graph_recursive(dst_handle, &intro, 0) : 0;
    if (!ok && introspect_mode > 0 && src_graph)
        ok = cbts_introspect_graph_recursive(src_graph, &intro, 0);
    pthread_mutex_lock(&g_mu);
    int existed = (cbts_bag_get_locked(dst_table, CBTS_MAX_GRAPHS, dst_handle, 0, 0) != NULL);
    cbts_bag_t* dst = cbts_bag_get_locked(dst_table, CBTS_MAX_GRAPHS, dst_handle, 1, 1);
    cbts_bag_t* src = cbts_bag_get_locked(g_graphs, CBTS_MAX_GRAPHS, src_graph, 0, 0);
    if (dst) {
        if (replace_dst && dst != src) {
            cbts_bag_reset(dst);
            dst->handle = dst->origin = dst_handle;
        } else if (!replace_dst) {
            if (!existed) dst->has_unknown |= (dst_table == g_graph_execs) ? 1 : 2;
            else if (dst_table == g_graph_execs) cbts_downgrade_bag_kernels_to_meta_locked(dst);
        }
        if (introspect_mode == 0) {
            if (src)
                cbts_bag_merge_locked(dst, src);
            else
                dst->has_unknown |= 1;
        } else {
            cbts_bag_merge_locked(dst, &intro);
            if (ok) {
                if (src)
                    dst->has_unknown |= (src->has_unknown & 1);
            } else {
                dst->has_unknown |= 1;
            }
        }
    }
    cbts_bag_reset(&intro);
    pthread_mutex_unlock(&g_mu);
}

static void cbts_record_bag_kernel_sym(cbts_bag_t* table, void* handle, char const* sym, int taint_if_new)
{
    if (!handle || !cbts_is_active_owner()) return;
    pthread_mutex_lock(&g_mu);
    cbts_bag_t* b = cbts_bag_get_locked(table, CBTS_MAX_GRAPHS, handle, !taint_if_new, 1);
    if (!b && taint_if_new && (b = cbts_bag_get_locked(table, CBTS_MAX_GRAPHS, handle, 1, 1)) != NULL)
        b->has_unknown = taint_if_new;
    if (table == g_graph_execs && b)
        cbts_downgrade_bag_kernels_to_meta_locked(b);
    if (b) {
        if (sym && sym[0])
            cbts_bag_append(b, sym);
        else
            b->has_unknown = 1;
    }
    pthread_mutex_unlock(&g_mu);
}

static void cbts_finish_graph_launch(int slot, int rc, void* graph_exec, void* stream, int is_ptsz, uint64_t entry_epoch)
{
    (void) slot;
    if (!cbts_is_active_owner_or_mark_fork(rc == 0 ? 1 : 0)) return;
    if (rc != 0) return;
    void* skey = cbts_normalize_stream_key(stream, is_ptsz);
    pthread_mutex_lock(&g_mu);
    uint64_t cur_epoch = atomic_load_explicit(&g_drain_epoch, memory_order_acquire);
    int cross_ep = (entry_epoch != 0 && entry_epoch != cur_epoch) ? 1 : 0;
    cbts_bag_t* e_bag = cbts_bag_get_locked(g_graph_execs, CBTS_MAX_GRAPHS, graph_exec, 0, 0);
    cbts_bag_t* s_bag = cbts_bag_get_locked(g_capturing_streams, CBTS_MAX_STREAMS, skey, 0, 0);
    if (!e_bag) {
        cbts_mark_taint(cross_ep ? 2 : 1, 0);
        if (s_bag)
            s_bag->has_unknown = 1;
    } else {
        if (!cross_ep) {
            for (size_t i = 0; i < e_bag->count; ++i)
                cbts_insert_pending_locked(cbts_bag_symbol(e_bag, i));
            if (e_bag->has_unknown)
                cbts_mark_loss();
        } else {
            cbts_mark_taint(2, 0);
        }
        if (s_bag)
            cbts_bag_merge_locked(s_bag, e_bag);
    }
    pthread_mutex_unlock(&g_mu);
}

static void cbts_record_graph_launch(void* graph_exec, void* stream, int is_ptsz, uint64_t entry_epoch) {
    cbts_finish_graph_launch(-1, 0, graph_exec, stream, is_ptsz, entry_epoch);
}

/* --- Exported control / drain / simulation API consumed by Python `NativePortalTracker` --- */

#define CBTS_EXPORT_FN(RET, SYM, PARAMS, BODY)                                                                         \
    __attribute__((visibility("default"))) RET SYM PARAMS                                                              \
    {                                                                                                                  \
        BODY;                                                                                                          \
    }

CBTS_EXPORT_FN(int, cbts_cuda_hook_abi_version, (void), return 3)
CBTS_EXPORT_FN(int, cbts_cuda_probe_ready, (void), return cbts_is_active_owner() ? 1 : 0)
CBTS_EXPORT_FN(int, cbts_cuda_has_dlsym_interposer, (void),
    if (!cbts_is_active_owner()) return 0;
    if (atomic_load_explicit(&g_dlsym_entered, memory_order_relaxed)) return 1;
    cbts_dlsym_fn rf = cbts_get_real_dlsym();
    void* cur = rf ? rf(RTLD_DEFAULT, "dlsym") : NULL;
    return (cur && cbts_is_self_addr(cur)) ? 1 : 0)
CBTS_EXPORT_FN(int, cbts_cuda_consume_overflow, (void),
    return cbts_is_active_owner() ? atomic_exchange_explicit(&g_overflow_taint, 0, memory_order_acq_rel) : 0)
CBTS_EXPORT_FN(int, cbts_cuda_consume_loss, (void),
    return cbts_is_active_owner() ? atomic_exchange_explicit(&g_loss_taint, 0, memory_order_acq_rel) : 0)

__attribute__((destructor)) static void cbts_release_snapshots(void) {
    if (atomic_load_explicit(&g_owner_pid, memory_order_acquire) != getpid() || pthread_mutex_trylock(&g_mu) != 0)
        return;
    for (size_t i = 0; i < CBTS_MAX_STREAMS; ++i)
        cbts_bag_reset(&g_capturing_streams[i]);
    for (size_t i = 0; i < CBTS_MAX_EVENTS; ++i)
        cbts_bag_reset(&g_captured_events[i]);
    for (size_t i = 0; i < CBTS_MAX_GRAPHS; ++i) {
        cbts_bag_reset(&g_graphs[i]);
        cbts_bag_reset(&g_graph_execs[i]);
    }
    pthread_mutex_unlock(&g_mu);
}

__attribute__((visibility("default"))) void cbts_cuda_disable_in_process(void) {
    pid_t cur = getpid();
    pid_t owner = atomic_load_explicit(&g_owner_pid, memory_order_acquire);
    atomic_store_explicit(&g_disabled, 1, memory_order_release);
    if (owner != cur) return;
    if (g_shared_state) {
        atomic_store_explicit(&g_shared_state[0], 0U, memory_order_release);
        atomic_store_explicit(&g_shared_state[1], 0U, memory_order_release);
    }
    if (g_post_final_err_path[0]) {
        unlink(g_post_final_err_path);
        g_post_final_err_path[0] = '\0';
    }
    g_post_final_spool_dir[0] = '\0';
    g_post_final_stage[0] = '\0';
    atomic_store_explicit(&g_pending_count, 0, memory_order_release);
    atomic_store_explicit(&g_overflow_taint, 0, memory_order_release);
    atomic_store_explicit(&g_loss_taint, 0, memory_order_release);
    if (pthread_mutex_trylock(&g_mu) == 0) {
        memset(g_pending_used, 0, sizeof(g_pending_used));
        pthread_mutex_unlock(&g_mu);
    }
    cbts_release_snapshots();
}

__attribute__((visibility("default"))) size_t cbts_cuda_drain_kernels(char* out_buf, size_t buf_cap) {
    if (!cbts_is_active_owner()) return 0;
    size_t const ep_bit = ((size_t) 1) << (sizeof(size_t) * 8 - 2);
    int bump_ep = (buf_cap & ep_bit) ? 1 : 0;
    buf_cap &= ~ep_bit;
    if (out_buf && buf_cap > 0) {
        out_buf[0] = '\0';
    }
    atomic_store_explicit(&g_drained_by_python, 1, memory_order_release);
    if (out_buf && buf_cap == 1) {
        if (g_shared_state)
            atomic_store_explicit(&g_shared_state[2], 1U, memory_order_release);
        char const* sp_d = getenv("CBTS_NATIVE_SPOOL_DIR");
        char const* stg_e = getenv("CBTS_STAGE");
        if (sp_d && sp_d[0]) {
            char stg_s[64];
            cbts_sanitize_stage_filename((stg_e && stg_e[0]) ? stg_e : "stage", stg_s, sizeof(stg_s));
            snprintf(g_post_final_spool_dir, sizeof(g_post_final_spool_dir), "%s", sp_d);
            snprintf(g_post_final_stage, sizeof(g_post_final_stage), "%s", (stg_e && stg_e[0]) ? stg_e : "stage");
            int n_pf = snprintf(g_post_final_err_path, sizeof(g_post_final_err_path),
                "%s/.cbtsnative.err.%s.%d.spool", sp_d, stg_s, (int) getpid());
            if (n_pf <= 0 || (size_t) n_pf >= sizeof(g_post_final_err_path))
                g_post_final_err_path[0] = '\0';
        }
        return 0;
    }
    if (!out_buf || buf_cap < 2) {
        if (g_shared_state)
            atomic_store_explicit(&g_shared_state[0], 0U, memory_order_release);
        return 0;
    }
    size_t written = 0;
    pthread_mutex_lock(&g_mu);
    if (bump_ep)
        atomic_fetch_add_explicit(&g_drain_epoch, 1, memory_order_acq_rel);
    unsigned int c_sp = g_shared_state ? atomic_exchange_explicit(&g_shared_state[0], 0U, memory_order_acq_rel) : 0U;
    if (c_sp > 0U && buf_cap >= 32) {
        int n_sp = snprintf(out_buf, buf_cap, "__CBTS_CSPAWNS__:%u\n", c_sp);
        if (n_sp > 0 && (size_t) n_sp < buf_cap)
            written += (size_t) n_sp;
    }
    for (size_t i = 0; i < CBTS_MAX_PENDING; ++i) {
        if (!g_pending_used[i]) continue;
        size_t len = strlen(g_pending[i]);
        if (written + len + 1 >= buf_cap) {
            if (written > 0) break;
            cbts_mark_overflow();
        } else {
            memcpy(out_buf + written, g_pending[i], len);
            out_buf[written + len] = '\n';
            written += len + 1;
        }
        g_pending_used[i] = 0;
        size_t cnt = atomic_load_explicit(&g_pending_count, memory_order_relaxed);
        if (cnt > 0)
            atomic_store_explicit(&g_pending_count, cnt - 1, memory_order_release);
    }
    out_buf[written] = '\0';
    pthread_mutex_unlock(&g_mu);
    return written;
}

static void cbts_sim_fmt_and_rec(char const* kname, void* h, int is_graph) {
    if ((!h && is_graph) || !cbts_is_active_owner_or_mark_fork(1)) return;
    char buf[CBTS_MAX_SYM_LEN] = {0};
    cbts_format_kernel_sym(kname, buf, sizeof(buf));
    if (is_graph)
        cbts_record_bag_kernel_sym(g_graphs, h, buf, 0);
    else
        cbts_record_direct_launch(buf, h, 0, 0);
}

CBTS_EXPORT_FN(void, cbts_cuda_simulate_graph_add_kernel_node, (void* g, char const* k), cbts_sim_fmt_and_rec(k, g, 1))
CBTS_EXPORT_FN(void, cbts_cuda_simulate_launch, (char const* k, void* s), cbts_sim_fmt_and_rec(k, s, 0))
CBTS_EXPORT_FN(int, cbts_cuda_consume_fork, (void),
    if (!cbts_is_active_owner()) return 0;
    int f_obs = atomic_exchange_explicit(&g_fork_observed, 0, memory_order_acq_rel);
    int f_sh = g_shared_state ? (int) atomic_exchange_explicit(&g_shared_state[1], 0U, memory_order_acq_rel) : 0;
    return (f_obs || f_sh) ? 1 : 0)

CBTS_EXPORT_FN(void, cbts_cuda_simulate_stream_begin_capture, (void* s), cbts_record_stream_begin_capture(s, 0))
CBTS_EXPORT_FN(void, cbts_cuda_simulate_stream_end_capture, (void* s, void* g), cbts_record_stream_end_capture(s, g, 0))
CBTS_EXPORT_FN(void, cbts_cuda_simulate_graph_instantiate, (void* ge, void* g),
    cbts_sync_graph_from_source(g_graph_execs, ge, g, 0, 1))
CBTS_EXPORT_FN(void, cbts_cuda_simulate_graph_exec_update, (void* ge, void* g),
    cbts_sync_graph_from_source(g_graph_execs, ge, g, 0, 1))
CBTS_EXPORT_FN(void, cbts_cuda_simulate_graph_launch, (void* ge), cbts_record_graph_launch(ge, NULL, 0, 0))
CBTS_EXPORT_FN(void, cbts_cuda_simulate_graph_destroy, (void* g), cbts_evict_bag_handle(g_graphs, CBTS_MAX_GRAPHS, g))
CBTS_EXPORT_FN(
    void, cbts_cuda_simulate_graph_exec_destroy, (void* ge), cbts_evict_bag_handle(g_graph_execs, CBTS_MAX_GRAPHS, ge))
/* --- Shared execution helpers for CUDA Runtime, Driver, and dynamic pool interceptors --- */

#define CBTS_DEF_EXEC(NAME, SIG_ARGS, PARAMS, CALL_ARGS, POST_STMT)                                                    \
    static int NAME PARAMS                                                                                             \
    {                                                                                                                  \
        int(*fn) SIG_ARGS = NULL;                                                                                      \
        if (!raw_fn)                                                                                                   \
            return CBTS_MISS_ERR(is_drv);                                                                              \
        memcpy(&fn, &raw_fn, sizeof(fn));                                                                              \
        uint64_t ep = atomic_load_explicit(&g_drain_epoch, memory_order_acquire);                                      \
        (void) ep;                                                                                                     \
        int rc = fn CALL_ARGS;                                                                                         \
        if (rc == 0)                                                                                                   \
        {                                                                                                              \
            POST_STMT;                                                                                                 \
        }                                                                                                              \
        return rc;                                                                                                     \
    }

static void cbts_post_launch(int is_drv, int is_kern_obj, void const* target, void* s, int is_ptsz, uint64_t ep)
{
    if (!cbts_is_active_owner_or_mark_fork(1)) return;
    char sym[CBTS_MAX_SYM_LEN];
    if (is_drv || is_kern_obj)
        cbts_resolve_drv_sym((void*) target, is_kern_obj, sym, sizeof(sym));
    else
        cbts_resolve_host_func(target, sym, sizeof(sym));
    cbts_record_direct_launch(sym, s, is_ptsz, ep);
}

/* Executable kernel-node setters demote prior kernels on that `cudaGraphExec_t` to `cuda_kernel_meta:`
 * and record the replacement as `cuda_kernel:` so retention stays sound without false positive hits. */
static void cbts_post_node_op(int is_exec, int is_drv, int mode, void* h, void const* p) {
    if (!h || !cbts_is_active_owner()) return;
    cbts_bag_t* tbl = is_exec ? g_graph_execs : g_graphs;
    if (mode == 0)
        cbts_sync_graph_from_source(tbl, h, (void*) p, 1, 0);
    else if (mode == 1) {
        cbts_init_or_taint_bag(g_graphs, h, 0);
    } else if (mode <= 4) {
        char sym[CBTS_MAX_SYM_LEN] = {0};
        if (is_drv)
            cbts_resolve_drv_kern_params(p, mode == 4, sym, sizeof(sym));
        else if (p && ((cbts_cudaKernelNodeParams_t const*) p)->func)
            cbts_resolve_host_func(((cbts_cudaKernelNodeParams_t const*) p)->func, sym, sizeof(sym));
        cbts_record_bag_kernel_sym(tbl, h, sym, is_exec ? 1 : 2);
    } else {
        cbts_genericNodeParams_t const* gp = (cbts_genericNodeParams_t const*) p;
        if (!gp || gp->type == CBTS_NODE_TYPE_HOST || gp->type == CBTS_NODE_TYPE_CONDITIONAL
            || (is_exec && gp->type == CBTS_NODE_TYPE_GRAPH))
            cbts_init_or_taint_bag(tbl, h, 0);
        else if (gp->type == CBTS_NODE_TYPE_KERNEL) {
            char sym[CBTS_MAX_SYM_LEN] = {0};
            if (is_drv)
                cbts_resolve_drv_kern_params(&gp->u.kern, 1, sym, sizeof(sym));
            else if (gp->u.kern.func)
                cbts_resolve_host_func(gp->u.kern.func, sym, sizeof(sym));
            if (!sym[0] && gp->u.kern.kern)
                cbts_resolve_drv_sym(gp->u.kern.kern, 1, sym, sizeof(sym));
            cbts_record_bag_kernel_sym(tbl, h, sym, is_exec ? 1 : 2);
        } else if (gp->type == CBTS_NODE_TYPE_GRAPH) {
            cbts_sync_graph_from_source(g_graphs, h, gp->u.child_graph, 1, 0);
        }
    }
}

CBTS_DEF_EXEC(cbts_exec_rt_launch, (void const*, cbts_dim3_t, cbts_dim3_t, void**, size_t, cudaStream_t),
    (void* raw_fn, int is_drv, int is_kern_obj, int is_ptsz, void const* t, cbts_dim3_t gd, cbts_dim3_t bd, void** a,
        size_t sm, cudaStream_t s),
    (t, gd, bd, a, sm, s), cbts_post_launch(0, is_kern_obj, t, s, is_ptsz, ep))
CBTS_DEF_EXEC(cbts_exec_rt_launch_ex, (cbts_cudaLaunchConfig_t const*, void const*, void**),
    (void* raw_fn, int is_drv, int is_ptsz, cbts_cudaLaunchConfig_t const* cfg, void const* f, void** a), (cfg, f, a),
    cbts_post_launch(0, 0, f, cfg ? cfg->stream : NULL, is_ptsz, ep))
CBTS_DEF_EXEC(cbts_exec_cuLaunchKernel,
    (CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, CUstream, void**, void**),
    (void* raw_fn, int is_drv, int is_ptsz, CUfunction f, unsigned g1, unsigned g2, unsigned g3, unsigned b1,
        unsigned b2, unsigned b3, unsigned sm, CUstream s, void** p, void** x),
    (f, g1, g2, g3, b1, b2, b3, sm, s, p, x), cbts_post_launch(1, 0, f, s, is_ptsz, ep))
CBTS_DEF_EXEC(cbts_exec_cuLaunchKernelEx, (cbts_CUlaunchConfig_t const*, CUfunction, void**, void**),
    (void* raw_fn, int is_drv, int is_ptsz, cbts_CUlaunchConfig_t const* cfg, CUfunction f, void** p, void** x),
    (cfg, f, p, x), cbts_post_launch(1, 0, f, cfg ? cfg->hStream : NULL, is_ptsz, ep))
CBTS_DEF_EXEC(cbts_exec_cuLaunchCoop,
    (CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, CUstream, void**),
    (void* raw_fn, int is_drv, int is_ptsz, CUfunction f, unsigned g1, unsigned g2, unsigned g3, unsigned b1,
        unsigned b2, unsigned b3, unsigned sm, CUstream s, void** p),
    (f, g1, g2, g3, b1, b2, b3, sm, s, p), cbts_post_launch(1, 0, f, s, is_ptsz, ep))
CBTS_DEF_EXEC(cbts_exec_begin_capture, (void*, int), (void* raw_fn, int is_drv, int is_ptsz, void* s, int m), (s, m),
    cbts_record_stream_begin_capture(s, is_ptsz))
CBTS_DEF_EXEC(cbts_exec_end_capture, (void*, void**), (void* raw_fn, int is_drv, int is_ptsz, void* s, void** g),
    (s, g), if (g) cbts_record_stream_end_capture(s, *g, is_ptsz))
static int cbts_exec_ptr2(void* raw_fn, int is_drv, int is_launch, int is_ptsz, void* a, void* b) {
    int (*fn)(void*, void*) = NULL;
    if (!raw_fn) return CBTS_MISS_ERR(is_drv);
    memcpy(&fn, &raw_fn, sizeof(fn));
    uint64_t ep = atomic_load_explicit(&g_drain_epoch, memory_order_acquire);
    int rc = fn(a, b);
    if (is_launch)
        cbts_finish_graph_launch(-1, rc, a, b, is_ptsz, ep);
    else if (rc == 0)
        cbts_record_event_record(a, b, is_ptsz);
    return rc;
}
CBTS_DEF_EXEC(cbts_exec_ev3, (void*, void*, unsigned),
    (void* raw_fn, int is_drv, int is_wait, int is_ptsz, void* a, void* b, unsigned fl), (a, b, fl),
    (is_wait ? cbts_record_stream_wait_event(a, b, is_ptsz) : cbts_record_event_record(a, b, is_ptsz)))
CBTS_DEF_EXEC(cbts_exec_ptr1, (void*), (void* raw_fn, int is_drv, int kind, void* h), (h),
    (kind < 0 ? cbts_record_stream_begin_capture(h, kind == -2)
              : cbts_evict_bag_handle(kind == 0 ? g_captured_events : (kind == 1 ? g_graphs : g_graph_execs),
                  kind == 0 ? CBTS_MAX_EVENTS : CBTS_MAX_GRAPHS, h)))
CBTS_DEF_EXEC(cbts_exec_graph_create, (void**, unsigned), (void* raw_fn, int is_drv, void** g, unsigned fl), (g, fl),
    if (g && *g) cbts_init_or_taint_bag(g_graphs, *g, 1))
CBTS_DEF_EXEC(cbts_exec_graph_clone, (void**, void*), (void* raw_fn, int is_drv, void** c, void* o), (c, o),
    if (c && *c) cbts_sync_graph_from_source(g_graphs, *c, o, 2, 1))
CBTS_DEF_EXEC(cbts_exec_add_node5, (void**, void*, void const*, size_t, void const*),
    (void* raw_fn, int is_drv, int mode, void** n, void* g, void const* d, size_t nd, void const* p), (n, g, d, nd, p),
    cbts_post_node_op(0, is_drv, mode, g, p))
CBTS_DEF_EXEC(cbts_exec_add_node6, (void**, void*, void const*, void const*, size_t, void const*),
    (void* raw_fn, int is_drv, void** n, void* g, void const* d, void const* ed, size_t nd, void const* p),
    (n, g, d, ed, nd, p), cbts_post_node_op(0, is_drv, 5, g, p))

/*
 * `cudaGraphAddNode` (from CUDA 12.2) is `(node*, graph, deps, numDeps, params)` up to CUDA 12.9 and
 * `(node*, graph, deps, edgeData, numDeps, params)` from CUDA 13.0 (CUDA Runtime API reference 12.9 vs 13.0).
 * All six integer-register arguments are forwarded either way; the version of the forwarding target's runtime
 * only selects which one is `params`. If it is unknown, the graph is marked unknown instead of reading either.
 */
static int cbts_exec_rt_add_node(
    void* raw_fn, void** n, void* g, void const* d, void const* a4, void const* a5, void const* a6) {
    if (!raw_fn) return CBTS_MISS_ERR(0);
    int ver = cbts_target_runtime_version(raw_fn), rc = 0;
    if (ver > 0 && ver < 13000) {
        int (*fn5)(void**, void*, void const*, size_t, void const*) = NULL;
        memcpy(&fn5, &raw_fn, sizeof(fn5));
        rc = fn5(n, g, d, (size_t) (uintptr_t) a4, a5);
    } else {
        int (*fn6)(void**, void*, void const*, void const*, void const*, void const*) = NULL;
        memcpy(&fn6, &raw_fn, sizeof(fn6));
        rc = fn6(n, g, d, a4, a5, a6);
    }
    if (rc == 0 && g && cbts_is_active_owner()) {
        if (ver == 0)
            cbts_init_or_taint_bag(g_graphs, g, 0);
        else
            cbts_post_node_op(0, 0, 5, g, ver >= 13000 ? a6 : a5);
    }
    return rc;
}
CBTS_DEF_EXEC(cbts_exec_graph_inst_v1, (void**, void*, void*, char*, size_t),
    (void* raw_fn, int is_drv, void** e, void* g, void* en, char* lb, size_t bs), (e, g, en, lb, bs),
    if (e && *e) cbts_sync_graph_from_source(g_graph_execs, *e, g, 1, 1))
CBTS_DEF_EXEC(cbts_exec_graph_inst_flags, (void**, void*, unsigned long long),
    (void* raw_fn, int is_drv, void** e, void* g, unsigned long long fl), (e, g, fl), if (e && *e) {
        cbts_sync_graph_from_source(g_graph_execs, *e, g, 1, 1);
        if (fl & 0x04ULL)
            cbts_init_or_taint_bag(g_graph_execs, *e, 0);
    })
CBTS_DEF_EXEC(cbts_exec_graph_inst_params, (void**, void*, void*),
    (void* raw_fn, int is_drv, void** e, void* g, void* p), (e, g, p), if (e && *e) {
        cbts_sync_graph_from_source(g_graph_execs, *e, g, 1, 1);
        if (p && (*(unsigned long long const*) p & 0x04ULL))
            cbts_init_or_taint_bag(g_graph_execs, *e, 0);
    })

static void cbts_taint_all_template_graphs(void) {
    if (!cbts_is_active_owner()) return;
    pthread_mutex_lock(&g_mu);
    for (size_t i = 0; i < CBTS_MAX_GRAPHS; ++i)
        if (g_graphs[i].handle)
            g_graphs[i].has_unknown |= 2;
    pthread_mutex_unlock(&g_mu);
}
CBTS_DEF_EXEC(cbts_exec_tpl_set_params2, (void*, void const*),
    (void* raw_fn, int is_drv, void* n, void const* p), (n, p), cbts_taint_all_template_graphs())

/*
 * `cudaGraphExecUpdate` is `(exec, graph, errorNode*, result*)` up to CUDA 11.8 and `(exec, graph, resultInfo*)`
 * from CUDA 12.0 (CUDA Runtime API reference 11.8 vs 12.0); the driver keeps the 11.x ABI under the base name
 * `cuGraphExecUpdate`. Both return success only for a performed update. If the runtime ABI is unknown, the record
 * replaces stale kernels with the source graph (when tracked) and is marked unknown, so its replays report loss.
 */
static void cbts_post_graph_update(int is_drv, void const* target, void* e, void* g, void const* a3, void const* a4)
{
    if (!e || !cbts_is_active_owner()) return;
    int ver = is_drv ? 0 : cbts_target_runtime_version(target);
    if (!is_drv && ver == 0) {
        cbts_sync_graph_from_source(g_graph_execs, e, g, 1, 1);
        cbts_init_or_taint_bag(g_graph_execs, e, 0);
        return;
    }
    int result = (is_drv || ver < 12000) ? (a4 ? *(int const*) a4 : 0)
                                         : (a3 ? ((cbts_graphExecUpdateResultInfo_t const*) a3)->result : 0);
    if (result == 0)
        cbts_sync_graph_from_source(g_graph_execs, e, g, 1, 1);
}

CBTS_DEF_EXEC(cbts_exec_graph_update_v1, (void*, void*, void*, void*),
    (void* raw_fn, int is_drv, void* e, void* g, void* en, void* ur), (e, g, en, ur),
    cbts_post_graph_update(is_drv, raw_fn, e, g, en, ur))
CBTS_DEF_EXEC(
    cbts_exec_set_node3, (void*, void*, void const*),
    (void* raw_fn, int is_drv, int mode, void* e, void* n, void const* p), (e, n, p), if (mode < 0) {
        if (e && (!p || ((cbts_graphExecUpdateResultInfo_t const*) p)->result == 0))
            cbts_sync_graph_from_source(g_graph_execs, e, n, 1, 1);
    } else cbts_post_node_op(1, is_drv, mode, e, p))

/* --- Direct exported hooks & multi-slot dynamic pools (`cuGetProcAddress*` / `dlsym`) --- */

typedef struct {
    _Atomic(void*) targets[4];
    void* wrappers[4];
} cbts_dyn_pool_t;

static void* cbts_bind_dyn_pool(cbts_dyn_pool_t* pool, void* real_target) {
    if (!pool || !real_target || cbts_is_self_addr(real_target) || !cbts_is_active_owner())
        return real_target;
    for (size_t i = 0; i < 4; ++i) {
        void* cur = atomic_load_explicit(&pool->targets[i], memory_order_acquire);
        if (cur == real_target) return pool->wrappers[i];
        if (!cur) {
            if (!cbts_retain_addr_provider(real_target)) {
                cbts_mark_loss_and_overflow();
                return real_target;
            }
            void* expected = NULL;
            if (atomic_compare_exchange_strong(&pool->targets[i], &expected, real_target))
                return pool->wrappers[i];
            if (expected == real_target) return pool->wrappers[i];
        }
    }
    cbts_mark_loss_and_overflow();
    return real_target;
}

#define CBTS_EXPORT_HOOK_EX(RET, SYM, FB_SYM, IS_DRV, PTSZ, PARAMS, CALL_EXPR)                                         \
    __attribute__((visibility("default"))) RET SYM PARAMS                                                              \
    {                                                                                                                  \
        static _Atomic(void*) s_slot = NULL;                                                                           \
        static cbts_rt_cache_t s_rt_cache;                                                                             \
        char const* fb = (FB_SYM);                                                                                     \
        int const is_drv = (IS_DRV), ptsz = (PTSZ);                                                                    \
        void* raw = is_drv ? cbts_resolve_slot(&s_slot, #SYM, 1)                                                       \
                           : cbts_resolve_rt_caller(&s_rt_cache, #SYM, fb, __builtin_return_address(0));               \
        if (!raw && is_drv && fb)                                                                                      \
            raw = cbts_resolve_slot(&s_slot, fb, 1);                                                                   \
        (void) is_drv, (void) ptsz;                                                                                    \
        return CALL_EXPR;                                                                                              \
    }

#define CBTS_EXPORT_HOOK(RET, SYM, IS_DRV, PARAMS, CALL_EXPR)                                                          \
    CBTS_EXPORT_HOOK_EX(RET, SYM, NULL, IS_DRV, 0, PARAMS, CALL_EXPR)
#define CBTS_EXPORT_HOOK_PTSZ(RET, SYM, IS_DRV, PARAMS, CALL_EXPR)                                                     \
    CBTS_EXPORT_HOOK_EX(RET, SYM, NULL, IS_DRV, 0, PARAMS, CALL_EXPR)                                                  \
    CBTS_EXPORT_HOOK_EX(RET, SYM##_ptsz, NULL, IS_DRV, 1, PARAMS, CALL_EXPR)
#define CBTS_EXPORT_HOOK_FB(RET, SYM, FB_SYM, IS_DRV, PARAMS, CALL_EXPR)                                               \
    CBTS_EXPORT_HOOK_EX(RET, SYM, FB_SYM, IS_DRV, 0, PARAMS, CALL_EXPR)

#define CBTS_DECL_POOL_SLOT(NAME, IDX, PTSZ, RET, ARGS, CALL_EXPR)                                                     \
    static RET cbts_dyn_##NAME##_##IDX ARGS                                                                            \
    {                                                                                                                  \
        void* raw = atomic_load_explicit(&g_pool_##NAME.targets[IDX], memory_order_acquire);                           \
        int const is_drv = 1, ptsz = (PTSZ);                                                                           \
        (void) is_drv, (void) ptsz;                                                                                    \
        return CALL_EXPR;                                                                                              \
    }

#define CBTS_DECL_POOL4_EX(NAME, PTSZ, RET, ARGS, CALL_EXPR)                                                           \
    static cbts_dyn_pool_t g_pool_##NAME;                                                                              \
    CBTS_DECL_POOL_SLOT(NAME, 0, PTSZ, RET, ARGS, CALL_EXPR)                                                           \
    CBTS_DECL_POOL_SLOT(NAME, 1, PTSZ, RET, ARGS, CALL_EXPR)                                                           \
    CBTS_DECL_POOL_SLOT(NAME, 2, PTSZ, RET, ARGS, CALL_EXPR)                                                           \
    CBTS_DECL_POOL_SLOT(NAME, 3, PTSZ, RET, ARGS, CALL_EXPR)                                                           \
    static cbts_dyn_pool_t g_pool_##NAME = {{NULL, NULL, NULL, NULL},                                                  \
        {(void*) &cbts_dyn_##NAME##_0, (void*) &cbts_dyn_##NAME##_1, (void*) &cbts_dyn_##NAME##_2,                     \
            (void*) &cbts_dyn_##NAME##_3}}

#define CBTS_DECL_POOL4(NAME, RET, ARGS, CALL_EXPR) CBTS_DECL_POOL4_EX(NAME, 0, RET, ARGS, CALL_EXPR)

#define CBTS_DRV_HOOK_POOL(POOL_NAME, SYM, PARAMS, CALL_EXPR)                                                          \
    CBTS_EXPORT_HOOK(CUresult, SYM, 1, PARAMS, CALL_EXPR)                                                              \
    CBTS_DECL_POOL4(POOL_NAME, CUresult, PARAMS, CALL_EXPR)

#define CBTS_DRV_HOOK_POOL_PTSZ(POOL_BASE, SYM, PARAMS, CALL_EXPR)                                                     \
    CBTS_EXPORT_HOOK_PTSZ(CUresult, SYM, 1, PARAMS, CALL_EXPR)                                                         \
    CBTS_DECL_POOL4_EX(POOL_BASE##_leg, 0, CUresult, PARAMS, CALL_EXPR);                                               \
    CBTS_DECL_POOL4_EX(POOL_BASE##_ptsz, 1, CUresult, PARAMS, CALL_EXPR)

#define CBTS_RT_DRV_POOL(POOL_NAME, RT_SYM, DRV_SYM, PARAMS, CALL_EXPR)                                                \
    CBTS_EXPORT_HOOK(cudaError_t, RT_SYM, 0, PARAMS, CALL_EXPR)                                                        \
    CBTS_DRV_HOOK_POOL(POOL_NAME, DRV_SYM, PARAMS, CALL_EXPR)

#define CBTS_RT_DRV_POOL_PTSZ(POOL_BASE, RT_SYM, DRV_SYM, PARAMS, CALL_EXPR)                                           \
    CBTS_EXPORT_HOOK_PTSZ(cudaError_t, RT_SYM, 0, PARAMS, CALL_EXPR)                                                   \
    CBTS_DRV_HOOK_POOL_PTSZ(POOL_BASE, DRV_SYM, PARAMS, CALL_EXPR)

CBTS_DEF_EXEC(cbts_exec_launch_host, (void*, void*, void*),
    (void* raw_fn, int is_drv, int is_ptsz, void* s, void* fn_cb, void* ud), (s, fn_cb, ud),
    cbts_record_stream_host_func(s, is_ptsz))
CBTS_DEF_EXEC(cbts_exec_launch_host_v2, (void*, void*, void*, unsigned int),
    (void* raw_fn, int is_drv, int is_ptsz, void* s, void* fn_cb, void* ud, unsigned int fl), (s, fn_cb, ud, fl),
    cbts_record_stream_host_func(s, is_ptsz))

/* Runtime-only & asymmetric exported hooks */
#define CBTS_RT_LAUNCH_PTSZ(SYM, FT, KO)                                                                               \
    CBTS_EXPORT_HOOK_PTSZ(cudaError_t, SYM, 0, (FT f, cbts_dim3_t gd, cbts_dim3_t bd, void** a, size_t sm, void* s),   \
        cbts_exec_rt_launch(raw, 0, KO, ptsz, f, gd, bd, a, sm, s))
CBTS_RT_LAUNCH_PTSZ(cudaLaunchKernel, void const*, 0)
CBTS_RT_LAUNCH_PTSZ(__cudaLaunchKernel, void*, 1)
CBTS_RT_LAUNCH_PTSZ(cudaLaunchCooperativeKernel, void const*, 0)
CBTS_EXPORT_HOOK_PTSZ(cudaError_t, cudaLaunchKernelExC, 0,
    (cbts_cudaLaunchConfig_t const* cfg, void const* f, void** a), cbts_exec_rt_launch_ex(raw, 0, ptsz, cfg, f, a))
CBTS_DECL_POOL4_EX(rtLaunch_leg, 0, cudaError_t,
    (void const* f, cbts_dim3_t gd, cbts_dim3_t bd, void** a, size_t sm, void* s),
    cbts_exec_rt_launch(raw, 0, 0, ptsz, f, gd, bd, a, sm, s));
CBTS_DECL_POOL4_EX(rtLaunch_ptsz, 1, cudaError_t,
    (void const* f, cbts_dim3_t gd, cbts_dim3_t bd, void** a, size_t sm, void* s),
    cbts_exec_rt_launch(raw, 0, 0, ptsz, f, gd, bd, a, sm, s));
CBTS_DECL_POOL4_EX(rtDunderLaunch_leg, 0, cudaError_t,
    (void* f, cbts_dim3_t gd, cbts_dim3_t bd, void** a, size_t sm, void* s),
    cbts_exec_rt_launch(raw, 0, 1, ptsz, f, gd, bd, a, sm, s));
CBTS_DECL_POOL4_EX(rtDunderLaunch_ptsz, 1, cudaError_t,
    (void* f, cbts_dim3_t gd, cbts_dim3_t bd, void** a, size_t sm, void* s),
    cbts_exec_rt_launch(raw, 0, 1, ptsz, f, gd, bd, a, sm, s));
CBTS_DECL_POOL4_EX(rtCoopLaunch_leg, 0, cudaError_t,
    (void const* f, cbts_dim3_t gd, cbts_dim3_t bd, void** a, size_t sm, void* s),
    cbts_exec_rt_launch(raw, 0, 0, ptsz, f, gd, bd, a, sm, s));
CBTS_DECL_POOL4_EX(rtCoopLaunch_ptsz, 1, cudaError_t,
    (void const* f, cbts_dim3_t gd, cbts_dim3_t bd, void** a, size_t sm, void* s),
    cbts_exec_rt_launch(raw, 0, 0, ptsz, f, gd, bd, a, sm, s));
CBTS_DECL_POOL4_EX(rtLaunchEx_leg, 0, cudaError_t,
    (cbts_cudaLaunchConfig_t const* cfg, void const* f, void** a), cbts_exec_rt_launch_ex(raw, 0, ptsz, cfg, f, a));
CBTS_DECL_POOL4_EX(rtLaunchEx_ptsz, 1, cudaError_t,
    (cbts_cudaLaunchConfig_t const* cfg, void const* f, void** a), cbts_exec_rt_launch_ex(raw, 0, ptsz, cfg, f, a));
CBTS_DECL_POOL4_EX(rtGraphLaunch_leg, 0, cudaError_t, (void* e, void* s), cbts_exec_ptr2(raw, 0, 1, ptsz, e, s));
CBTS_DECL_POOL4_EX(rtGraphLaunch_ptsz, 1, cudaError_t, (void* e, void* s), cbts_exec_ptr2(raw, 0, 1, ptsz, e, s));
CBTS_EXPORT_HOOK_PTSZ(
    cudaError_t, cudaStreamBeginCapture, 0, (cudaStream_t s, int m), cbts_exec_begin_capture(raw, 0, ptsz, s, m))
CBTS_EXPORT_HOOK(cudaError_t, cudaEventDestroy, 0, (cudaEvent_t e), cbts_exec_ptr1(raw, 0, 0, e))
CBTS_EXPORT_HOOK_FB(CUresult, cuEventDestroy_v2, "cuEventDestroy", 1, (CUevent e), cbts_exec_ptr1(raw, 1, 0, e))
CBTS_DRV_HOOK_POOL(cuEventDestroy_dyn, cuEventDestroy, (CUevent e), cbts_exec_ptr1(raw, 1, 0, e));
CBTS_EXPORT_HOOK(cudaError_t, cudaGraphAddKernelNode, 0,
    (void** n, cudaGraph_t g, void const* d, size_t nd, cbts_cudaKernelNodeParams_t const* p),
    cbts_exec_add_node5(raw, 0, 2, n, g, d, nd, p))
CBTS_EXPORT_HOOK(cudaError_t, cudaGraphExecKernelNodeSetParams, 0,
    (cudaGraphExec_t e, void* n, cbts_cudaKernelNodeParams_t const* p), cbts_exec_set_node3(raw, 0, 2, e, n, p))

/* Paired Runtime + Driver + Dynamic-pool hooks */
CBTS_RT_DRV_POOL_PTSZ(cuEndCap, cudaStreamEndCapture, cuStreamEndCapture, (void* s, void** g),
    cbts_exec_end_capture(raw, is_drv, ptsz, s, g));
CBTS_RT_DRV_POOL_PTSZ(
    cuEventRec, cudaEventRecord, cuEventRecord, (void* e, void* s), cbts_exec_ptr2(raw, is_drv, 0, ptsz, e, s));
CBTS_RT_DRV_POOL_PTSZ(cuEventRecFlags, cudaEventRecordWithFlags, cuEventRecordWithFlags,
    (void* e, void* s, unsigned fl), cbts_exec_ev3(raw, is_drv, 0, ptsz, e, s, fl));
CBTS_RT_DRV_POOL_PTSZ(cuWaitEvent, cudaStreamWaitEvent, cuStreamWaitEvent, (void* s, void* e, unsigned fl),
    cbts_exec_ev3(raw, is_drv, 1, ptsz, s, e, fl));
CBTS_RT_DRV_POOL_PTSZ(cuLaunchHost, cudaLaunchHostFunc, cuLaunchHostFunc, (void* s, void* fn_cb, void* ud),
    cbts_exec_launch_host(raw, is_drv, ptsz, s, fn_cb, ud));
CBTS_EXPORT_HOOK_PTSZ(cudaError_t, cudaLaunchHostFunc_v2, 0, (void* s, void* fn_cb, void* ud, unsigned int fl),
    cbts_exec_launch_host_v2(raw, 0, ptsz, s, fn_cb, ud, fl))
CBTS_RT_DRV_POOL(cuGraphCreate_dyn, cudaGraphCreate, cuGraphCreate, (void** g, unsigned fl),
    cbts_exec_graph_create(raw, is_drv, g, fl));
CBTS_RT_DRV_POOL(
    cuGraphClone_dyn, cudaGraphClone, cuGraphClone, (void** c, void* o), cbts_exec_graph_clone(raw, is_drv, c, o));
CBTS_RT_DRV_POOL(cuAddChildNode_dyn, cudaGraphAddChildGraphNode, cuGraphAddChildGraphNode,
    (void** n, void* g, void const* d, size_t nd, void* c), cbts_exec_add_node5(raw, is_drv, 0, n, g, d, nd, c));
CBTS_RT_DRV_POOL(cuAddHostNode_dyn, cudaGraphAddHostNode, cuGraphAddHostNode,
    (void** n, void* g, void const* d, size_t nd, void const* p), cbts_exec_add_node5(raw, is_drv, 1, n, g, d, nd, p));
CBTS_EXPORT_HOOK(cudaError_t, cudaGraphAddNode, 0,
    (void** n, void* g, void const* d, void const* a4, void const* a5, void const* a6),
    cbts_exec_rt_add_node(raw, n, g, d, a4, a5, a6))
CBTS_EXPORT_HOOK(cudaError_t, cudaGraphAddNode_v2, 0,
    (void** n, void* g, void const* d, void const* ed, size_t nd, void const* p),
    cbts_exec_add_node6(raw, 0, n, g, d, ed, nd, p))
/* Driver: the base name keeps the 5-argument ABI; `cuGraphAddNode_v2` (cuGetProcAddress >= 12030, cudaTypedefs.h
 * `PFN_cuGraphAddNode_v12030`) adds `edgeData` before `numDependencies`. */
CBTS_DRV_HOOK_POOL(cuAddGenNode, cuGraphAddNode, (void** n, void* g, void const* d, size_t nd, void const* p),
    cbts_exec_add_node5(raw, 1, 5, n, g, d, nd, p));
CBTS_DRV_HOOK_POOL(cuAddGenNode_v2, cuGraphAddNode_v2,
    (void** n, void* g, void const* d, void const* ed, size_t nd, void const* p),
    cbts_exec_add_node6(raw, 1, n, g, d, ed, nd, p));
CBTS_RT_DRV_POOL(cuTplSetKern_v1, cudaGraphKernelNodeSetParams, cuGraphKernelNodeSetParams,
    (void* n, void const* p), cbts_exec_tpl_set_params2(raw, is_drv, n, p));
CBTS_DRV_HOOK_POOL(cuTplSetKern_v2, cuGraphKernelNodeSetParams_v2, (void* n, void const* p),
    cbts_exec_tpl_set_params2(raw, 1, n, p));
CBTS_RT_DRV_POOL(cuTplSetNode, cudaGraphNodeSetParams, cuGraphNodeSetParams, (void* n, void const* p),
    cbts_exec_tpl_set_params2(raw, is_drv, n, p));
CBTS_RT_DRV_POOL(cuTplSetHost, cudaGraphHostNodeSetParams, cuGraphHostNodeSetParams, (void* n, void const* p),
    cbts_exec_tpl_set_params2(raw, is_drv, n, p));
CBTS_RT_DRV_POOL(cuGraphInst_v1, cudaGraphInstantiate, cuGraphInstantiate,
    (void** e, void* g, void* en, char* lb, size_t bs), cbts_exec_graph_inst_v1(raw, is_drv, e, g, en, lb, bs));
CBTS_RT_DRV_POOL(cuGraphInst_flags, cudaGraphInstantiateWithFlags, cuGraphInstantiateWithFlags,
    (void** e, void* g, unsigned long long fl), cbts_exec_graph_inst_flags(raw, is_drv, e, g, fl));
CBTS_EXPORT_HOOK_PTSZ(cudaError_t, cudaGraphInstantiateWithParams, 0, (void** e, void* g, void* p),
    cbts_exec_graph_inst_params(raw, 0, e, g, p))
CBTS_EXPORT_HOOK_PTSZ(CUresult, cuGraphInstantiateWithParams, 1, (void** e, void* g, void* p),
    cbts_exec_graph_inst_params(raw, 1, e, g, p))
CBTS_DECL_POOL4(
    cuGraphInst_params, CUresult, (void** e, void* g, void* p), cbts_exec_graph_inst_params(raw, 1, e, g, p));
CBTS_RT_DRV_POOL(cuGraphUpdate_v1, cudaGraphExecUpdate, cuGraphExecUpdate, (void* e, void* g, void* en, void* ur),
    cbts_exec_graph_update_v1(raw, is_drv, e, g, en, ur));
CBTS_RT_DRV_POOL(cuGraphUpdate_v2, cudaGraphExecUpdate_v2, cuGraphExecUpdate_v2, (void* e, void* g, void* ri),
    cbts_exec_set_node3(raw, is_drv, -1, e, g, ri));
CBTS_RT_DRV_POOL(cuExecSetChildNode, cudaGraphExecChildGraphNodeSetParams, cuGraphExecChildGraphNodeSetParams,
    (void* e, void* n, void* c), cbts_exec_set_node3(raw, is_drv, 0, e, n, c));
CBTS_RT_DRV_POOL(cuExecSetNode, cudaGraphExecNodeSetParams, cuGraphExecNodeSetParams, (void* e, void* n, void const* p),
    cbts_exec_set_node3(raw, is_drv, 5, e, n, p));
CBTS_RT_DRV_POOL_PTSZ(
    cuGraphLaunch, cudaGraphLaunch, cuGraphLaunch, (void* e, void* s), cbts_exec_ptr2(raw, is_drv, 1, ptsz, e, s));
CBTS_RT_DRV_POOL(cuGraphDestroy_dyn, cudaGraphDestroy, cuGraphDestroy, (void* g), cbts_exec_ptr1(raw, is_drv, 1, g));
CBTS_RT_DRV_POOL(
    cuGraphExecDestroy_dyn, cudaGraphExecDestroy, cuGraphExecDestroy, (void* e), cbts_exec_ptr1(raw, is_drv, 2, e));

/* Driver-specific exported hooks & dynamic pools */
CBTS_DRV_HOOK_POOL_PTSZ(cuLaunchKernel, cuLaunchKernel,
    (CUfunction f, unsigned g1, unsigned g2, unsigned g3, unsigned b1, unsigned b2, unsigned b3, unsigned sm,
        CUstream s, void** p, void** x),
    cbts_exec_cuLaunchKernel(raw, 1, ptsz, f, g1, g2, g3, b1, b2, b3, sm, s, p, x));
CBTS_DRV_HOOK_POOL_PTSZ(cuLaunchKernelEx, cuLaunchKernelEx,
    (cbts_CUlaunchConfig_t const* cfg, CUfunction f, void** p, void** x),
    cbts_exec_cuLaunchKernelEx(raw, 1, ptsz, cfg, f, p, x));
CBTS_DRV_HOOK_POOL_PTSZ(cuLaunchCoop, cuLaunchCooperativeKernel,
    (CUfunction f, unsigned g1, unsigned g2, unsigned g3, unsigned b1, unsigned b2, unsigned b3, unsigned sm,
        CUstream s, void** p),
    cbts_exec_cuLaunchCoop(raw, 1, ptsz, f, g1, g2, g3, b1, b2, b3, sm, s, p));
CBTS_EXPORT_HOOK_PTSZ(
    CUresult, cuStreamBeginCapture, 1, (CUstream s, int m), cbts_exec_begin_capture(raw, 1, ptsz, s, m))
CBTS_EXPORT_HOOK_FB(CUresult, cuStreamBeginCapture_v2, "cuStreamBeginCapture", 1, (CUstream s, int m),
    cbts_exec_begin_capture(raw, 1, 0, s, m))
CBTS_EXPORT_HOOK_FB(CUresult, cuStreamBeginCapture_v2_ptsz, "cuStreamBeginCapture_ptsz", 1, (CUstream s, int m),
    cbts_exec_begin_capture(raw, 1, 1, s, m))
CBTS_DECL_POOL4_EX(cuBeginCap_v1_leg, 0, CUresult, (CUstream s), cbts_exec_ptr1(raw, 1, -1, s));
CBTS_DECL_POOL4_EX(cuBeginCap_v1_ptsz, 1, CUresult, (CUstream s), cbts_exec_ptr1(raw, 1, -2, s));
CBTS_DECL_POOL4_EX(cuBeginCap_v2_leg, 0, CUresult, (CUstream s, int m), cbts_exec_begin_capture(raw, 1, ptsz, s, m));
CBTS_DECL_POOL4_EX(cuBeginCap_v2_ptsz, 1, CUresult, (CUstream s, int m), cbts_exec_begin_capture(raw, 1, ptsz, s, m));
CBTS_DRV_HOOK_POOL(cuAddKernNode_v1, cuGraphAddKernelNode,
    (void** n, CUgraph g, void const* d, size_t nd, void const* p), cbts_exec_add_node5(raw, 1, 3, n, g, d, nd, p));
CBTS_DRV_HOOK_POOL(cuAddKernNode_v2, cuGraphAddKernelNode_v2,
    (void** n, CUgraph g, void const* d, size_t nd, void const* p), cbts_exec_add_node5(raw, 1, 4, n, g, d, nd, p));
CBTS_EXPORT_HOOK(CUresult, cuGraphInstantiate_v2, 1, (CUgraphExec * e, CUgraph g, void* en, char* lb, size_t bs),
    cbts_exec_graph_inst_v1(raw, 1, e, g, en, lb, bs))
CBTS_DRV_HOOK_POOL(cuExecSetKern_v1, cuGraphExecKernelNodeSetParams, (CUgraphExec e, void* n, void const* p),
    cbts_exec_set_node3(raw, 1, 3, e, n, p));
CBTS_DRV_HOOK_POOL(cuExecSetKern_v2, cuGraphExecKernelNodeSetParams_v2, (CUgraphExec e, void* n, void const* p),
    cbts_exec_set_node3(raw, 1, 4, e, n, p));

typedef struct {
    char const* name;
    int min_ver_for_v2;
    cbts_dyn_pool_t *pool_default, *pool_alt;
} cbts_drv_interpose_t;

#define CBTS_IPT(S, P)                                                                                                 \
    {#S "_ptsz", 0, &g_pool_##P##_ptsz, NULL},                                                                         \
    {                                                                                                                  \
        #S, 0, &g_pool_##P##_leg, &g_pool_##P##_ptsz                                                                   \
    }

static void* cbts_interpose_driver_target(
    char const* symbol, void* real_ptr, int cudaVersion, uint64_t flags, int from_gpa) {
    if (!symbol || !real_ptr || cbts_is_self_addr(real_ptr)) return real_ptr;
    int is_ptsz = ((flags & CBTS_GPA_FLAG_PTDS) != 0 && (flags & CBTS_GPA_FLAG_LEGACY_STREAM) == 0) ? 1 : 0;
    if (strcmp(symbol, "cuGraphKernelNodeGetParams") == 0) {
        cbts_store_if_null((from_gpa && cudaVersion >= 12000) ? &g_real_cuGraphKernelNodeGetParamsV2_ptr
                                                              : &g_real_cuGraphKernelNodeGetParamsV1_ptr,
            real_ptr);
        return real_ptr;
    }
    for (size_t i = 0; i < sizeof(g_drv_helpers) / sizeof(g_drv_helpers[0]); ++i)
        if (strcmp(symbol, g_drv_helpers[i].dlsym_name) == 0) {
            cbts_store_if_null(g_drv_helpers[i].slot, real_ptr);
            return real_ptr;
        }
    if (strcmp(symbol, "cuStreamBeginCapture_ptsz") == 0 || strcmp(symbol, "cuStreamBeginCapture") == 0)
    {
        int p = (strcmp(symbol, "cuStreamBeginCapture_ptsz") == 0) ? 1 : is_ptsz;
        int v1 = (from_gpa && cudaVersion > 0 && cudaVersion < 10010) ? 1 : 0;
        return cbts_bind_dyn_pool(v1 ? (p ? &g_pool_cuBeginCap_v1_ptsz : &g_pool_cuBeginCap_v1_leg)
                                     : (p ? &g_pool_cuBeginCap_v2_ptsz : &g_pool_cuBeginCap_v2_leg),
            real_ptr);
    }
    static cbts_drv_interpose_t const s_table[] = {
        CBTS_IPT(cuLaunchKernel, cuLaunchKernel),
        CBTS_IPT(cuLaunchKernelEx, cuLaunchKernelEx),
        CBTS_IPT(cuLaunchCooperativeKernel, cuLaunchCoop),
        CBTS_IPT(cuLaunchHostFunc, cuLaunchHost),
        CBTS_IPT(cuStreamBeginCapture_v2, cuBeginCap_v2),
        CBTS_IPT(cuStreamEndCapture, cuEndCap),
        CBTS_IPT(cuEventRecord, cuEventRec),
        CBTS_IPT(cuEventRecordWithFlags, cuEventRecFlags),
        CBTS_IPT(cuStreamWaitEvent, cuWaitEvent),
        {"cuEventDestroy", 0, &g_pool_cuEventDestroy_dyn, NULL},
        {"cuEventDestroy_v2", 0, &g_pool_cuEventDestroy_dyn, NULL},
        CBTS_IPT(cuGraphLaunch, cuGraphLaunch),
        {"cuGraphCreate", 0, &g_pool_cuGraphCreate_dyn, NULL},
        {"cuGraphClone", 0, &g_pool_cuGraphClone_dyn, NULL},
        {"cuGraphAddChildGraphNode", 0, &g_pool_cuAddChildNode_dyn, NULL},
        {"cuGraphAddHostNode", 0, &g_pool_cuAddHostNode_dyn, NULL},
        {"cuGraphAddNode_v2", 0, &g_pool_cuAddGenNode_v2, NULL},
        {"cuGraphAddNode", 12030, &g_pool_cuAddGenNode, &g_pool_cuAddGenNode_v2},
        {"cuGraphAddKernelNode_v2", 0, &g_pool_cuAddKernNode_v2, NULL},
        {"cuGraphAddKernelNode", 12000, &g_pool_cuAddKernNode_v1, &g_pool_cuAddKernNode_v2},
        {"cuGraphInstantiateWithFlags", 0, &g_pool_cuGraphInst_flags, NULL},
        {"cuGraphInstantiateWithParams", 0, &g_pool_cuGraphInst_params, NULL},
        {"cuGraphInstantiateWithParams_ptsz", 0, &g_pool_cuGraphInst_params, NULL},
        {"cuGraphInstantiate_v2", 0, &g_pool_cuGraphInst_v1, NULL},
        {"cuGraphInstantiate", 12000, &g_pool_cuGraphInst_v1, &g_pool_cuGraphInst_flags},
        {"cuGraphExecUpdate_v2", 0, &g_pool_cuGraphUpdate_v2, NULL},
        {"cuGraphExecUpdate", 12000, &g_pool_cuGraphUpdate_v1, &g_pool_cuGraphUpdate_v2},
        {"cuGraphExecKernelNodeSetParams_v2", 0, &g_pool_cuExecSetKern_v2, NULL},
        {"cuGraphExecKernelNodeSetParams", 12000, &g_pool_cuExecSetKern_v1, &g_pool_cuExecSetKern_v2},
        {"cuGraphExecChildGraphNodeSetParams", 0, &g_pool_cuExecSetChildNode, NULL},
        {"cuGraphExecNodeSetParams", 0, &g_pool_cuExecSetNode, NULL},
        {"cuGraphKernelNodeSetParams_v2", 0, &g_pool_cuTplSetKern_v2, NULL},
        {"cuGraphKernelNodeSetParams", 12000, &g_pool_cuTplSetKern_v1, &g_pool_cuTplSetKern_v2},
        {"cuGraphNodeSetParams", 0, &g_pool_cuTplSetNode, NULL},
        {"cuGraphHostNodeSetParams", 0, &g_pool_cuTplSetHost, NULL},
        {"cuGraphDestroy", 0, &g_pool_cuGraphDestroy_dyn, NULL},
        {"cuGraphExecDestroy", 0, &g_pool_cuGraphExecDestroy_dyn, NULL},
    };
    for (size_t i = 0; i < sizeof(s_table) / sizeof(s_table[0]); ++i)
        if (strcmp(symbol, s_table[i].name) == 0) {
            int alt = s_table[i].min_ver_for_v2 > 0 ? (from_gpa && cudaVersion >= s_table[i].min_ver_for_v2)
                                                    : (s_table[i].pool_alt != NULL && is_ptsz);
            return cbts_bind_dyn_pool(alt ? s_table[i].pool_alt : s_table[i].pool_default, real_ptr);
        }
    return real_ptr;
}

typedef CUresult (*cbts_gpa_v1_fn)(char const*, void**, int, uint64_t);
typedef CUresult (*cbts_gpa_v2_fn)(char const*, void**, int, uint64_t, void*);

static void cbts_gpa_prefetch_helpers(cbts_gpa_v1_fn fn1, cbts_gpa_v2_fn fn2, int ver) {
    for (size_t i = 0; i < sizeof(g_drv_helpers) / sizeof(g_drv_helpers[0]); ++i) {
        if (!g_drv_helpers[i].gpa_name || atomic_load_explicit(g_drv_helpers[i].slot, memory_order_acquire))
            continue;
        int r = g_drv_helpers[i].gpa_ver_rule, qver = (r < 0) ? -r : (ver >= r ? ver : r);
        void* tmp = NULL;
        if ((fn1 ? fn1(g_drv_helpers[i].gpa_name, &tmp, qver, 0) : fn2(g_drv_helpers[i].gpa_name, &tmp, qver, 0, NULL))
                == 0
            && tmp)
            cbts_store_if_null(g_drv_helpers[i].slot, tmp);
    }
}

static CUresult cbts_exec_gpa(
    void* raw_v1, void* raw_v2, char const* symbol, void** pfn, int cudaVersion, uint64_t flags, void* symbolStatus)
{
    if (!raw_v1 && !raw_v2) return CBTS_CU_ERR_NOT_FOUND;
    cbts_gpa_v1_fn fn1 = NULL;
    cbts_gpa_v2_fn fn2 = NULL;
    if (raw_v1)
        memcpy(&fn1, &raw_v1, sizeof(fn1));
    else
        memcpy(&fn2, &raw_v2, sizeof(fn2));
    CUresult rc = fn1 ? fn1(symbol, pfn, cudaVersion, flags) : fn2(symbol, pfn, cudaVersion, flags, symbolStatus);
    if (rc == 0 && pfn && *pfn && cbts_is_active_owner()) {
        void* saved = *pfn;
        cbts_gpa_prefetch_helpers(fn1, fn2, cudaVersion);
        *pfn = cbts_interpose_driver_target(symbol, saved, cudaVersion, flags, 1);
    }
    return rc;
}

CBTS_DECL_POOL4(
    cuGPA_v1_dyn, CUresult, (char const* s, void** p, int v, uint64_t f), cbts_exec_gpa(raw, NULL, s, p, v, f, NULL));
CBTS_DRV_HOOK_POOL(cuGPA_v2_dyn, cuGetProcAddress_v2, (char const* s, void** p, int v, uint64_t f, void* st),
    cbts_exec_gpa(NULL, raw, s, p, v, f, st));

__attribute__((visibility("default"))) CUresult cuGetProcAddress(
    char const* symbol, void** pfn, int cudaVersion, uint64_t flags) {
    static _Atomic(void*) s_v1 = NULL, s_v2 = NULL;
    void* raw_v1 = cbts_resolve_slot(&s_v1, "cuGetProcAddress", 1);
    void* raw_v2 = raw_v1 ? NULL : cbts_resolve_slot(&s_v2, "cuGetProcAddress_v2", 1);
    return cbts_exec_gpa(raw_v1, raw_v2, symbol, pfn, cudaVersion, flags, NULL);
}

static void* cbts_interpose_runtime_dlsym(char const* symbol, void* real_ptr) {
    static struct {
        char const* name;
        cbts_dyn_pool_t* pool;
    } const kRtMap[] = {
        {"cudaLaunchKernel", &g_pool_rtLaunch_leg},
        {"cudaLaunchKernel_ptsz", &g_pool_rtLaunch_ptsz},
        {"__cudaLaunchKernel", &g_pool_rtDunderLaunch_leg},
        {"__cudaLaunchKernel_ptsz", &g_pool_rtDunderLaunch_ptsz},
        {"cudaLaunchKernelExC", &g_pool_rtLaunchEx_leg},
        {"cudaLaunchKernelExC_ptsz", &g_pool_rtLaunchEx_ptsz},
        {"cudaLaunchCooperativeKernel", &g_pool_rtCoopLaunch_leg},
        {"cudaLaunchCooperativeKernel_ptsz", &g_pool_rtCoopLaunch_ptsz},
        {"cudaGraphLaunch", &g_pool_rtGraphLaunch_leg},
        {"cudaGraphLaunch_ptsz", &g_pool_rtGraphLaunch_ptsz},
    };
    for (size_t i = 0; i < sizeof(kRtMap) / sizeof(kRtMap[0]); ++i)
        if (strcmp(symbol, kRtMap[i].name) == 0)
            return cbts_bind_dyn_pool(kRtMap[i].pool, real_ptr);
    if (strncmp(symbol, "cudaGraph", 9) == 0 || strncmp(symbol, "cudaStreamBeginCapture", 22) == 0
        || strncmp(symbol, "cudaStreamEndCapture", 20) == 0 || strncmp(symbol, "cudaEventRecord", 15) == 0
        || strncmp(symbol, "cudaStreamWaitEvent", 19) == 0 || strncmp(symbol, "cudaLaunchHostFunc", 18) == 0)
    {
        cbts_mark_loss_and_overflow();
    }
    return NULL;
}

static void* cbts_dlsym_common(void* handle, char const* symbol, void* real_ptr) {
    if (!real_ptr || cbts_is_self_addr(real_ptr)) return real_ptr;
    if (strncmp(symbol, "cuda", 4) == 0 || strncmp(symbol, "__cuda", 6) == 0) {
        void* rt_hook = cbts_interpose_runtime_dlsym(symbol, real_ptr);
        return rt_hook ? rt_hook : real_ptr;
    }
    for (size_t i = 0; i < sizeof(g_drv_helpers) / sizeof(g_drv_helpers[0]); ++i) {
        if (!atomic_load_explicit(g_drv_helpers[i].slot, memory_order_acquire)) {
            cbts_store_if_null(
                g_drv_helpers[i].slot, cbts_dlsym_or_gpa_on_handle(handle, g_drv_helpers[i].dlsym_name, 1));
        }
    }
    if (strcmp(symbol, "cuGetProcAddress") == 0)
        return cbts_bind_dyn_pool(&g_pool_cuGPA_v1_dyn, real_ptr);
    if (strcmp(symbol, "cuGetProcAddress_v2") == 0)
        return cbts_bind_dyn_pool(&g_pool_cuGPA_v2_dyn, real_ptr);
    return cbts_interpose_driver_target(symbol, real_ptr, 0, 0, 0);
}

typedef void* (*cbts_dlvsym_fn)(void*, char const*, char const*);

static void* cbts_dl_intercept_impl(
    void* handle, char const* symbol, char const* version, int is_ver, void** out_tail_fn) {
    *out_tail_fn = NULL;
    atomic_store_explicit(&g_dlsym_entered, 1, memory_order_relaxed);
    cbts_dlsym_fn real_fn = cbts_get_real_dlsym();
    void* raw_v = is_ver ? atomic_load_explicit(&g_real_dlvsym, memory_order_acquire) : NULL;
    if (is_ver ? !raw_v : !real_fn) return NULL;
    cbts_dlvsym_fn rfn = NULL;
    if (is_ver)
        memcpy(&rfn, &raw_v, sizeof(rfn));
    uintptr_t sym_addr = (uintptr_t) symbol;
    if (g_in_cbts_dlsym || !cbts_is_active_owner() || sym_addr == 0 || handle == RTLD_NEXT || handle == RTLD_DEFAULT
        || (strncmp(symbol, "cu", 2) != 0 && strncmp(symbol, "__cuda", 6) != 0)) {
        if (is_ver)
            *out_tail_fn = raw_v;
        else
            memcpy(out_tail_fn, &real_fn, sizeof(*out_tail_fn));
        return NULL;
    }
    g_in_cbts_dlsym = 1;
    void* real_ptr = cbts_dlsym_common(handle, symbol, is_ver ? rfn(handle, symbol, version) : real_fn(handle, symbol));
    g_in_cbts_dlsym = 0;
    return real_ptr;
}

__attribute__((used, visibility("hidden"))) void* cbts_dlsym_intercept(void* h, char const* s, void** t) {
    return cbts_dl_intercept_impl(h, s, NULL, 0, t);
}
__attribute__((used, visibility("hidden"))) void* cbts_dlvsym_intercept(void* h, char const* s, char const* v, void** t) {
    return cbts_dl_intercept_impl(h, s, v, 1, t);
}

#if defined(__x86_64__)
#ifdef __CET__
#define CBTS_ASM_ENDBR "endbr64\n\t"
#else
#define CBTS_ASM_ENDBR ""
#endif
__asm__(
    ".text; .globl dlsym; .type dlsym, @function\n"
    "dlsym:\n\t" CBTS_ASM_ENDBR "subq $24, %rsp; movq %rdi, (%rsp); movq %rsi, 8(%rsp); movq $0, 16(%rsp)\n\t"
    "leaq 16(%rsp), %rdx; call cbts_dlsym_intercept; movq 16(%rsp), %rcx; testq %rcx, %rcx; jz .Lcbts_dlsym_ret\n\t"
    "movq (%rsp), %rdi; movq 8(%rsp), %rsi; addq $24, %rsp; jmp *%rcx\n"
    ".Lcbts_dlsym_ret: addq $24, %rsp; ret; .size dlsym, .-dlsym\n\t"
    ".globl dlvsym; .type dlvsym, @function\n"
    "dlvsym:\n\t" CBTS_ASM_ENDBR "subq $40, %rsp; movq %rdi, (%rsp); movq %rsi, 8(%rsp); movq %rdx, 16(%rsp)\n\t"
    "movq $0, 24(%rsp); leaq 24(%rsp), %rcx; call cbts_dlvsym_intercept; movq 24(%rsp), %r11; testq %r11, %r11\n\t"
    "jz .Lcbts_dlvsym_ret; movq (%rsp), %rdi; movq 8(%rsp), %rsi; movq 16(%rsp), %rdx; addq $40, %rsp; jmp *%r11\n"
    ".Lcbts_dlvsym_ret: addq $40, %rsp; ret; .size dlvsym, .-dlvsym\n");
#elif defined(__aarch64__)
__asm__(
    ".text; .globl dlsym; .type dlsym, %function\n"
    "dlsym: stp x29, x30, [sp, #-48]!; mov x29, sp; stp x0, x1, [sp, #16]; str xzr, [sp, #32]; add x2, sp, #32\n\t"
    "bl cbts_dlsym_intercept; ldr x16, [sp, #32]; cbz x16, .Lcbts_dlsym_ret\n\t"
    "ldp x0, x1, [sp, #16]; ldp x29, x30, [sp], #48; br x16\n"
    ".Lcbts_dlsym_ret: ldp x29, x30, [sp], #48; ret; .size dlsym, .-dlsym\n\t"
    ".globl dlvsym; .type dlvsym, %function\n"
    "dlvsym: stp x29, x30, [sp, #-64]!; mov x29, sp; stp x0, x1, [sp, #16]; stp x2, xzr, [sp, #32]\n\t"
    "add x3, sp, #40; bl cbts_dlvsym_intercept; ldr x16, [sp, #40]; cbz x16, .Lcbts_dlvsym_ret\n\t"
    "ldp x0, x1, [sp, #16]; ldr x2, [sp, #32]; ldp x29, x30, [sp], #64; br x16\n"
    ".Lcbts_dlvsym_ret: ldp x29, x30, [sp], #64; ret; .size dlvsym, .-dlvsym\n");
#else
__attribute__((visibility("default"))) void* dlsym(void* handle, char const* symbol) {
    void *tail = NULL, *res = cbts_dlsym_intercept(handle, symbol, &tail);
    cbts_dlsym_fn fn = NULL;
    memcpy(&fn, &tail, sizeof(fn));
    return fn ? fn(handle, symbol) : res;
}
__attribute__((visibility("default"))) void* dlvsym(void* handle, char const* symbol, char const* version) {
    void *tail = NULL, *res = cbts_dlvsym_intercept(handle, symbol, version, &tail);
    cbts_dlvsym_fn fn = NULL;
    memcpy(&fn, &tail, sizeof(fn));
    return fn ? fn(handle, symbol, version) : res;
}
#endif

/* --- Atomic, loss-checked process-exit spooler for unclaimed native children --- */

static uint64_t cbts_mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static uint64_t cbts_rand64(void) {
    uint64_t val = 0;
    int got_urandom = 0, ufd = open("/dev/urandom", O_RDONLY | O_CLOEXEC);
    if (ufd >= 0) {
        size_t off = 0;
        while (off < sizeof(val)) {
            ssize_t r = read(ufd, (char*) &val + off, sizeof(val) - off);
            if (r > 0)
                off += (size_t) r;
            else if (r >= 0 || errno != EINTR)
                break;
        }
        close(ufd);
        got_urandom = (off == sizeof(val)) ? 1 : 0;
    }
#ifdef SYS_getrandom
    if (!got_urandom && syscall(SYS_getrandom, &val, sizeof(val), 0) == (long) sizeof(val))
        got_urandom = 1;
#endif
    struct timespec ts_mono = {0, 0}, ts_real = {0, 0};
    clock_gettime(CLOCK_MONOTONIC, &ts_mono);
    clock_gettime(CLOCK_REALTIME, &ts_real);
    uint64_t seq = atomic_fetch_add_explicit(&g_spool_seq, 1, memory_order_relaxed);
    uint64_t salt = cbts_mix64((uint64_t) ts_mono.tv_nsec ^ ((uint64_t) ts_mono.tv_sec << 32)
        ^ (uint64_t) ts_real.tv_nsec ^ ((uint64_t) getpid() << 16) ^ (uint64_t) (uintptr_t) &ufd ^ seq);
    return got_urandom ? (val ^ salt) : cbts_mix64(val ^ salt);
}

static void cbts_sanitize_stage_filename(char const* stage, char* out, size_t cap) {
    size_t j = 0;
    for (size_t i = 0; stage && stage[i] && j + 1 < cap && j < 48; ++i) {
        unsigned char c = (unsigned char) stage[i];
        int ok = ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-'
            || (c == '.' && j > 0));
        out[j++] = ok ? (char) c : '_';
    }
    if (j == 0)
        strcpy(out, "stage");
    else
        out[j] = '\0';
}

static void cbts_sanitize_header_line(char const* src, char* out, size_t cap) {
    size_t j = 0;
    for (size_t i = 0; src && src[i] && j + 1 < cap; ++i)
        out[j++] = (src[i] == '\n' || src[i] == '\r') ? ' ' : src[i];
    out[j] = '\0';
}

static void cbts_spool_write_line(FILE* fp, char const* a, char const* b, int* ok_io, int* err_io) {
    if (!*ok_io) return;
    errno = 0;
    int rc = b ? fprintf(fp, "%s\t%s\n", a, b) : fprintf(fp, "%s\n", a);
    if (rc < 0) {
        *ok_io = 0;
        if (!*err_io)
            *err_io = errno ? errno : EIO;
    }
}

static int cbts_flush_spool_impl(int is_pre_exec, int emit_token_in_pre_exec) {
    if (!cbts_is_active_owner()) return 1;
    char const* spool_dir = getenv("CBTS_NATIVE_SPOOL_DIR");
    if ((!spool_dir || !spool_dir[0]) && g_post_final_spool_dir[0])
        spool_dir = g_post_final_spool_dir;
    if (!spool_dir || !spool_dir[0]) return 1;
    char const* stage_env = getenv("CBTS_STAGE");
    if ((!stage_env || !stage_env[0]) && g_post_final_stage[0])
        stage_env = g_post_final_stage;
    int has_stage = (stage_env && stage_env[0]) ? 1 : 0;
    char const* zero_env = getenv("CBTS_NATIVE_SPOOL_ZERO_HIT");
    if (!zero_env || !zero_env[0])
        zero_env = getenv("CBTS_EXPECT_NATIVE_SPOOL");
    if (!zero_env || !zero_env[0])
        zero_env = getenv("CBTS_C_SUBPROC");
    int not_drained = (atomic_load_explicit(&g_drained_by_python, memory_order_acquire) == 0);
    unsigned int sub_cnt = (not_drained && g_shared_state)
        ? atomic_load_explicit(&g_shared_state[0], memory_order_acquire)
        : 0U;
    unsigned int fork_cuda_taint = (not_drained && g_shared_state)
        ? atomic_load_explicit(&g_shared_state[1], memory_order_acquire)
        : 0U;
    int want_zero_receipt = is_pre_exec
        ? (emit_token_in_pre_exec && zero_env && strcmp(zero_env, "1") == 0 && not_drained)
        : (zero_env && strcmp(zero_env, "1") == 0 && not_drained);
    if (atomic_load_explicit(&g_pending_count, memory_order_acquire) == 0
        && atomic_load_explicit(&g_overflow_taint, memory_order_acquire) == 0
        && atomic_load_explicit(&g_loss_taint, memory_order_acquire) == 0
        && fork_cuda_taint == 0U && sub_cnt == 0U && !want_zero_receipt) {
        return 1;
    }
    int saved_errno = errno;
    pthread_mutex_lock(&g_mu);
    size_t pending_cnt = atomic_load_explicit(&g_pending_count, memory_order_acquire);
    int had_ov = atomic_load_explicit(&g_overflow_taint, memory_order_acquire)
        || (not_drained && g_shared_state && atomic_load_explicit(&g_shared_state[1], memory_order_acquire) != 0U);
    int had_loss = atomic_load_explicit(&g_loss_taint, memory_order_acquire);
    sub_cnt = (not_drained && g_shared_state)
        ? atomic_load_explicit(&g_shared_state[0], memory_order_acquire)
        : 0U;
    if (pending_cnt == 0 && !had_ov && !had_loss && sub_cnt == 0U && !want_zero_receipt) {
        pthread_mutex_unlock(&g_mu);
        errno = saved_errno;
        return 1;
    }
    unsigned int write_sub_cnt = sub_cnt + ((is_pre_exec && !emit_token_in_pre_exec) ? 1U : 0U);

    char const* stage_str = has_stage ? stage_env : "stage";
    char stage_safe[64], stage_line[512], tmp_path[4096], final_path[4096];
    cbts_sanitize_stage_filename(stage_str, stage_safe, sizeof(stage_safe));
    cbts_sanitize_header_line(stage_str, stage_line, sizeof(stage_line));

    int pid = (int) getpid(), fd = -1, first_err = 0, published = 0;
    unsigned long long rnd = 0;
    for (int attempt = 0; attempt < 4; ++attempt) {
        rnd = (unsigned long long) cbts_rand64();
        int n_tmp
            = snprintf(tmp_path, sizeof(tmp_path), "%s/.tmp-cbtsnative.%s.%d.%016llx", spool_dir, stage_safe, pid, rnd);
        int n_fin = snprintf(
            final_path, sizeof(final_path), "%s/.cbtsnative.%s.%d.%016llx.spool", spool_dir, stage_safe, pid, rnd);
        if (n_tmp <= 0 || (size_t) n_tmp >= sizeof(tmp_path) || n_fin <= 0 || (size_t) n_fin >= sizeof(final_path))
        {
            first_err = ENAMETOOLONG;
            break;
        }
        fd = open(tmp_path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
        if (fd >= 0 || errno != EEXIST) {
            if (fd < 0)
                first_err = errno ? errno : EIO;
            break;
        }
        first_err = EEXIST;
    }
    errno = 0;
    FILE* fp = (fd >= 0) ? fdopen(fd, "w") : NULL;
    if (!fp && fd >= 0) {
        first_err = errno ? errno : EIO;
        close(fd);
        unlink(tmp_path);
    }
    if (fp) {
        int ok = 1;
        int has_dlsym = cbts_cuda_has_dlsym_interposer();
        cbts_spool_write_line(fp, "STAGE", stage_line, &ok, &first_err);
        cbts_spool_write_line(fp, "TEST", "", &ok, &first_err);
        cbts_spool_write_line(fp, "CAPS", has_dlsym ? "dlsym=1" : "dlsym=0", &ok, &first_err);
        char const* b_commit = getenv("CBTS_BUILD_COMMIT");
        if (!b_commit || !b_commit[0])
            b_commit = getenv("CBTS_EXPECTED_COMMIT");
        if (!b_commit || !b_commit[0])
            b_commit = getenv("GIT_COMMIT");
        if (!b_commit || !b_commit[0])
            b_commit = getenv("gitlabCommit");
        if (!b_commit || !b_commit[0])
            b_commit = getenv("BUILD_COMMIT");
        if (ok && b_commit && b_commit[0] && !strpbrk(b_commit, "\r\n\t"))
            cbts_spool_write_line(fp, "COMMIT", b_commit, &ok, &first_err);
        char const* c_sub = getenv("CBTS_C_SUBPROC");
        const char* spawn_tok = (!is_pre_exec || emit_token_in_pre_exec) ? getenv("CBTS_SPAWN_TOKEN") : NULL;
        if ((!spawn_tok || !spawn_tok[0]) && c_sub && strcmp(c_sub, "1") == 0)
            spawn_tok = "__cbts_c_subproc__";
        if (ok && spawn_tok && spawn_tok[0])
            cbts_spool_write_line(fp, "SPAWN", spawn_tok, &ok, &first_err);
        if (ok && write_sub_cnt > 0U) {
            char sub_buf[32];
            snprintf(sub_buf, sizeof(sub_buf), "%u", write_sub_cnt);
            cbts_spool_write_line(fp, "SUBPROCS", sub_buf, &ok, &first_err);
        }
        if (ok && !has_dlsym)
            cbts_spool_write_line(fp, "__CBTS_DLSYM_0__", NULL, &ok, &first_err);
        if (ok && had_ov)
            cbts_spool_write_line(fp, "__CBTS_OVERFLOW__", NULL, &ok, &first_err);
        if (ok && had_loss)
            cbts_spool_write_line(fp, "__CBTS_LOSS__", NULL, &ok, &first_err);
        for (size_t i = 0; ok && i < CBTS_MAX_PENDING; ++i) {
            if (g_pending_used[i] && g_pending[i][0])
                cbts_spool_write_line(fp, g_pending[i], NULL, &ok, &first_err);
        }
        if (ok)
            cbts_spool_write_line(fp, "__CBTS_FINAL__", NULL, &ok, &first_err);
        errno = 0;
        if (ok && fflush(fp) != 0) {
            ok = 0;
            if (!first_err)
                first_err = errno ? errno : EIO;
        }
        if (ok && ferror(fp)) {
            ok = 0;
            if (!first_err)
                first_err = errno ? errno : EIO;
        }
        errno = 0;
        if (fclose(fp) != 0) {
            ok = 0;
            if (!first_err)
                first_err = errno ? errno : EIO;
        }
        int unlink_tmp = 1;
        for (int attempt = 0; ok && attempt < 4; ++attempt) {
            if (attempt > 0) {
                rnd = (unsigned long long) cbts_rand64();
                int n = snprintf(final_path, sizeof(final_path), "%s/.cbtsnative.%s.%d.%016llx.spool", spool_dir,
                    stage_safe, pid, rnd);
                if (n <= 0 || (size_t) n >= sizeof(final_path)) {
                    if (!first_err)
                        first_err = ENAMETOOLONG;
                    break;
                }
            }
            if (link(tmp_path, final_path) == 0) {
                published = 1;
                break;
            }
            int lk_err = errno ? errno : EIO;
#ifdef SYS_renameat2
            if ((lk_err == EPERM || lk_err == EOPNOTSUPP || lk_err == ENOSYS)
                && syscall(SYS_renameat2, AT_FDCWD, tmp_path, AT_FDCWD, final_path, 1U) == 0) {
                published = 1;
                unlink_tmp = 0;
                break;
            }
            if (lk_err == EPERM || lk_err == EOPNOTSUPP || lk_err == ENOSYS)
                lk_err = errno ? errno : lk_err;
#endif
            if (lk_err != EEXIST) {
                if (!first_err)
                    first_err = lk_err;
                break;
            }
            first_err = EEXIST;
        }
        if (unlink_tmp)
            unlink(tmp_path);
    }
    if (published) {
        if (g_shared_state) {
            atomic_store_explicit(&g_shared_state[0], 0U, memory_order_release);
            atomic_store_explicit(&g_shared_state[1], 0U, memory_order_release);
            if (!is_pre_exec)
                atomic_store_explicit(&g_shared_state[2], 1U, memory_order_release);
        }
        memset(g_pending_used, 0, sizeof(g_pending_used));
        atomic_store_explicit(&g_pending_count, 0, memory_order_release);
        atomic_store_explicit(&g_overflow_taint, 0, memory_order_release);
        atomic_store_explicit(&g_loss_taint, 0, memory_order_release);
        pthread_mutex_unlock(&g_mu);
    } else {
        pthread_mutex_unlock(&g_mu);
        char err_sp[4096], stg_e[64];
        cbts_sanitize_stage_filename(has_stage ? stage_env : "stage", stg_e, sizeof(stg_e));
        int ne = snprintf(err_sp, sizeof(err_sp), "%s/.cbtsnative.err.%s.%d.spool", spool_dir, stg_e, (int) getpid());
        if (ne > 0 && (size_t) ne < sizeof(err_sp)) {
            int efd = open(err_sp, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
            if (efd >= 0)
                close(efd);
        }
        static atomic_int s_warned = 0;
        int expected = 0, ec = first_err ? first_err : EIO;
        if (atomic_compare_exchange_strong(&s_warned, &expected, 1)) {
            char msg[512];
            int n = snprintf(msg, sizeof(msg),
                "[cbts_cuda_hook] warning: failed to publish native spool in '%s' (errno=%d: %s)\n", spool_dir, ec,
                strerror(ec));
            if (n > 0) {
                ssize_t wr = write(STDERR_FILENO, msg, ((size_t) n < sizeof(msg)) ? (size_t) n : (sizeof(msg) - 1));
                (void) wr;
            }
        }
    }
    errno = saved_errno;
    return published;
}

__attribute__((destructor)) static void cbts_cuda_flush_unclaimed_spool(void) {
    (void) cbts_flush_spool_impl(0, 0);
}

extern char** environ;

static char const* cbts_envp_get(char* const envp[], char const* key) {
    char* const* ep = envp ? envp : environ;
    if (!ep || !key) return NULL;
    size_t klen = strlen(key);
    for (size_t i = 0; ep[i]; ++i) {
        if (strncmp(ep[i], key, klen) == 0 && ep[i][klen] == '=') return ep[i] + klen + 1;
    }
    return NULL;
}

static int cbts_resolve_exec_file(char const* file, int use_path, char* const envp[], char* out, size_t cap)
{
    if (!file || !file[0] || cap < 2) return 0;
    if (strchr(file, '/') != NULL || !use_path) {
        int n = snprintf(out, cap, "%s", file);
        return (n > 0 && (size_t) n < cap && access(out, X_OK) == 0) ? 1 : 0;
    }
    char const* path_v = cbts_envp_get(envp, "PATH");
    if (!path_v || !path_v[0])
        path_v = "/usr/bin:/bin";
    char const* p = path_v;
    while (*p) {
        char const* sep = strchr(p, ':');
        size_t dlen = sep ? (size_t) (sep - p) : strlen(p);
        int n = (dlen == 0) ? snprintf(out, cap, "./%s", file) : snprintf(out, cap, "%.*s/%s", (int) dlen, p, file);
        if (n > 0 && (size_t) n < cap && access(out, X_OK) == 0) return 1;
        if (!sep) break;
        p = sep + 1;
    }
    return 0;
}

static int cbts_check_static_elf_or_shebang(char const* rpath, char* const envp[], int depth) {
    if (depth > 2 || !rpath || !rpath[0]) return 0;
    int fd = open(rpath, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return 0;
    unsigned char hdr[512];
    ssize_t nr = read(fd, hdr, sizeof(hdr));
    if (nr >= (ssize_t) sizeof(Elf64_Ehdr) && memcmp(hdr, ELFMAG, SELFMAG) == 0 && hdr[EI_CLASS] == ELFCLASS64)
    {
        Elf64_Ehdr eh;
        memcpy(&eh, hdr, sizeof(eh));
        if (eh.e_phnum == 0 || eh.e_phentsize < sizeof(Elf64_Phdr)) {
            close(fd);
            return 1;
        }
        int has_interp = 0;
        for (uint16_t pi = 0; pi < eh.e_phnum && pi < 64; ++pi) {
            Elf64_Phdr ph;
            off_t poff = (off_t) (eh.e_phoff + (size_t) pi * eh.e_phentsize);
            if (pread(fd, &ph, sizeof(ph), poff) != (ssize_t) sizeof(ph)) break;
            if (ph.p_type == PT_INTERP) {
                has_interp = 1;
                break;
            }
        }
        close(fd);
        return has_interp ? 0 : 1;
    }
    close(fd);
    if (nr >= 4 && hdr[0] == '#' && hdr[1] == '!') {
        size_t i = 2;
        while (i < (size_t) nr && (hdr[i] == ' ' || hdr[i] == '\t'))
            ++i;
        size_t st = i;
        while (i < (size_t) nr && hdr[i] != ' ' && hdr[i] != '\t' && hdr[i] != '\n' && hdr[i] != '\r')
            ++i;
        if (i > st && (i - st) < 256) {
            char interp[256], res_i[4096];
            memcpy(interp, hdr + st, i - st);
            interp[i - st] = '\0';
            if (cbts_resolve_exec_file(interp, 0, envp, res_i, sizeof(res_i)))
                return cbts_check_static_elf_or_shebang(res_i, envp, depth + 1);
        }
    }
    return 0;
}

static int cbts_target_lacks_hook(char const* file, int use_path, char* const envp[]) {
    char const* ld_pre = cbts_envp_get(envp, "LD_PRELOAD");
    if (!ld_pre || strstr(ld_pre, "libcbts_cuda_hook") == NULL) return 1;
    char resolved[4096];
    if (!cbts_resolve_exec_file(file, use_path, envp, resolved, sizeof(resolved))) return 0;
    return cbts_check_static_elf_or_shebang(resolved, envp, 0);
}

static char const k_c_subproc_kv[] = "CBTS_C_SUBPROC=1";

static char** cbts_clone_envp_without_token_ex(char* const envp[], int add_c_subproc) {
    char* const* src = envp ? envp : environ;
    if (!src) return NULL;
    size_t cnt = 0;
    while (src[cnt])
        ++cnt;
    char** dst = (char**) malloc((cnt + 2) * sizeof(char*));
    if (!dst) return NULL;
    size_t out_i = 0;
    for (size_t i = 0; i < cnt; ++i) {
        if (strncmp(src[i], "CBTS_SPAWN_TOKEN=", 17) != 0 && strncmp(src[i], "CBTS_C_SUBPROC=", 15) != 0)
            dst[out_i++] = src[i];
    }
    if (add_c_subproc)
        dst[out_i++] = (char*) k_c_subproc_kv;
    dst[out_i] = NULL;
    return dst;
}

static char** cbts_clone_envp_without_token(char* const envp[]) {
    return cbts_clone_envp_without_token_ex(envp, 0);
}

static int cbts_tok_minted_by_pid(char const* stok, pid_t expected_pid) {
    if (!stok || !stok[0] || expected_pid <= 0) return 0;
    char* endp = NULL;
    long v = strtol(stok, &endp, 10);
    return (endp && endp > stok && *endp == '_' && v == (long) expected_pid) ? 1 : 0;
}

static char** cbts_prepare_exec(char const* file, int use_path, char* const envp[], int* must_free) {
    *must_free = 0;
    if (atomic_load_explicit(&g_disabled, memory_order_acquire) != 0)
        return (char**) (envp ? envp : environ);
    char const* spool_d = cbts_envp_get(envp, "CBTS_NATIVE_SPOOL_DIR");
    char const* stok = cbts_envp_get(envp, "CBTS_SPAWN_TOKEN");
    int lacks_hook = cbts_target_lacks_hook(file, use_path, envp);
    pid_t owner = atomic_load_explicit(&g_owner_pid, memory_order_acquire);
    if (owner != 0 && getpid() != owner) {
        int minted = cbts_tok_minted_by_pid(stok, owner);
        int counted_c = 0;
        if (spool_d && spool_d[0] && !minted && !lacks_hook && g_shared_state) {
            char res_chk[4096];
            if (cbts_resolve_exec_file(file, use_path, envp, res_chk, sizeof(res_chk))) {
                atomic_fetch_add_explicit(&g_shared_state[0], 1U, memory_order_acq_rel);
                counted_c = 1;
            }
        }
        if ((stok && stok[0] && !minted) || lacks_hook || counted_c) {
            char** scrubbed_c = cbts_clone_envp_without_token_ex(envp, counted_c);
            if (scrubbed_c) {
                *must_free = 1;
                return scrubbed_c;
            }
        }
        return (char**) (envp ? envp : environ);
    }
    if (owner == getpid()) {
        int ok = cbts_flush_spool_impl(1, lacks_hook);
        if (!ok || lacks_hook) {
            char** scrubbed = cbts_clone_envp_without_token(envp);
            if (scrubbed) {
                *must_free = 1;
                return scrubbed;
            }
        }
    }
    return (char**) (envp ? envp : environ);
}

typedef int (*cbts_execve_fn)(char const*, char* const[], char* const[]);
typedef int (*cbts_execvpe_fn)(char const*, char* const[], char* const[]);

__attribute__((visibility("default"))) int execve(char const* path, char* const argv[], char* const envp[])
{
    static cbts_execve_fn real_fn = NULL;
    if (!real_fn)
        real_fn = (cbts_execve_fn) dlsym(RTLD_NEXT, "execve");
    int free_env = 0;
    char** use_env = cbts_prepare_exec(path, 0, envp, &free_env);
    int rc = real_fn(path, argv, use_env);
    int sv = errno;
    if (free_env)
        free(use_env);
    errno = sv;
    return rc;
}

__attribute__((visibility("default"))) int execv(char const* path, char* const argv[]) {
    return execve(path, argv, environ);
}

__attribute__((visibility("default"))) int execvpe(char const* file, char* const argv[], char* const envp[])
{
    static cbts_execvpe_fn real_fn = NULL;
    if (!real_fn)
        real_fn = (cbts_execvpe_fn) dlsym(RTLD_NEXT, "execvpe");
    int free_env = 0;
    char** use_env = cbts_prepare_exec(file, 1, envp, &free_env);
    int rc = real_fn(file, argv, use_env);
    int sv = errno;
    if (free_env)
        free(use_env);
    errno = sv;
    return rc;
}

__attribute__((visibility("default"))) int execvp(char const* file, char* const argv[]) {
    return execvpe(file, argv, environ);
}

static char** cbts_collect_varargs(char const* first, va_list ap, int has_trailing_env, char* const** out_env)
{
    size_t cap = 16, n = 0;
    char** av = (char**) malloc(cap * sizeof(char*));
    if (!av) {
        errno = ENOMEM;
        return NULL;
    }
    av[n++] = (char*) first;
    char* cur = NULL;
    do {
        cur = va_arg(ap, char*);
        if (n >= cap) {
            cap *= 2;
            char** nxt = (char**) realloc(av, cap * sizeof(char*));
            if (!nxt) {
                free(av);
                errno = ENOMEM;
                return NULL;
            }
            av = nxt;
        }
        av[n++] = cur;
    } while (cur);
    if (has_trailing_env && out_env)
        *out_env = va_arg(ap, char* const*);
    return av;
}

__attribute__((visibility("default"))) int execl(char const* path, char const* arg, ...) {
    va_list ap;
    va_start(ap, arg);
    char** av = cbts_collect_varargs(arg, ap, 0, NULL);
    va_end(ap);
    if (!av) return -1;
    int rc = execve(path, av, environ), sv = errno;
    free(av);
    errno = sv;
    return rc;
}

__attribute__((visibility("default"))) int execlp(char const* file, char const* arg, ...) {
    va_list ap;
    va_start(ap, arg);
    char** av = cbts_collect_varargs(arg, ap, 0, NULL);
    va_end(ap);
    if (!av) return -1;
    int rc = execvpe(file, av, environ), sv = errno;
    free(av);
    errno = sv;
    return rc;
}

__attribute__((visibility("default"))) int execle(char const* path, char const* arg, ...) {
    char* const* envp = environ;
    va_list ap;
    va_start(ap, arg);
    char** av = cbts_collect_varargs(arg, ap, 1, &envp);
    va_end(ap);
    if (!av) return -1;
    int rc = execve(path, av, envp), sv = errno;
    free(av);
    errno = sv;
    return rc;
}

typedef int (*cbts_fexecve_fn)(int, char* const[], char* const[]);
__attribute__((visibility("default"))) int fexecve(int fd, char* const argv[], char* const envp[]) {
    static cbts_fexecve_fn real_fn = NULL;
    if (!real_fn)
        real_fn = (cbts_fexecve_fn) dlsym(RTLD_NEXT, "fexecve");
    char fd_p[64];
    snprintf(fd_p, sizeof(fd_p), "/proc/self/fd/%d", fd);
    int free_env = 0;
    char** use_env = cbts_prepare_exec(fd_p, 0, envp, &free_env);
    int rc = real_fn(fd, argv, use_env), sv = errno;
    if (free_env)
        free(use_env);
    errno = sv;
    return rc;
}

typedef int (*cbts_pspawn_fn)(
    pid_t*, char const*, posix_spawn_file_actions_t const*, posix_spawnattr_t const*, char* const[], char* const[]);

static int cbts_common_pspawn(cbts_pspawn_fn real_fn, int use_path, pid_t* pid, char const* target,
    posix_spawn_file_actions_t const* fa, posix_spawnattr_t const* attr, char* const argv[], char* const envp[])
{
    char const* stok = cbts_envp_get(envp, "CBTS_SPAWN_TOKEN");
    char const* sd = cbts_envp_get(envp, "CBTS_NATIVE_SPOOL_DIR");
    int minted = cbts_tok_minted_by_pid(stok, getpid());
    int lacks = cbts_target_lacks_hook(target, use_path, envp);
    int will_cnt = (sd && sd[0] && !minted && !lacks && atomic_load_explicit(&g_disabled, memory_order_acquire) == 0 && g_shared_state) ? 1 : 0;
    char** scrubbed = ((stok && stok[0] && !minted) || lacks || will_cnt) ? cbts_clone_envp_without_token_ex(envp, will_cnt) : NULL;
    int rc = real_fn(pid, target, fa, attr, argv, scrubbed ? scrubbed : envp), sv = errno;
    if (scrubbed)
        free(scrubbed);
    errno = sv;
    if (rc == 0 && will_cnt)
        atomic_fetch_add_explicit(&g_shared_state[0], 1U, memory_order_acq_rel);
    return rc;
}

__attribute__((visibility("default"))) int posix_spawn(pid_t* pid, char const* path,
    posix_spawn_file_actions_t const* fa, posix_spawnattr_t const* attr, char* const argv[], char* const envp[])
{
    static cbts_pspawn_fn real_fn = NULL;
    if (!real_fn)
        real_fn = (cbts_pspawn_fn) dlsym(RTLD_NEXT, "posix_spawn");
    return cbts_common_pspawn(real_fn, 0, pid, path, fa, attr, argv, envp);
}

__attribute__((visibility("default"))) int posix_spawnp(pid_t* pid, char const* file,
    posix_spawn_file_actions_t const* fa, posix_spawnattr_t const* attr, char* const argv[], char* const envp[])
{
    static cbts_pspawn_fn real_fn = NULL;
    if (!real_fn)
        real_fn = (cbts_pspawn_fn) dlsym(RTLD_NEXT, "posix_spawnp");
    return cbts_common_pspawn(real_fn, 1, pid, file, fa, attr, argv, envp);
}

static int cbts_sh_enter(char const* cmd, char* saved_tok, size_t cap) {
    saved_tok[0] = '\0';
    char const* cur_tok = getenv("CBTS_SPAWN_TOKEN");
    if (cur_tok && cur_tok[0] && !cbts_tok_minted_by_pid(cur_tok, getpid())) {
        snprintf(saved_tok, cap, "%s", cur_tok);
        unsetenv("CBTS_SPAWN_TOKEN");
    }
    if (cmd && atomic_load_explicit(&g_disabled, memory_order_acquire) == 0 && g_shared_state) {
        char const* sd = getenv("CBTS_NATIVE_SPOOL_DIR");
        if (sd && sd[0] && !cbts_target_lacks_hook("/bin/sh", 0, environ)) {
            int had_c = (getenv("CBTS_C_SUBPROC") != NULL) ? 2 : 0;
            setenv("CBTS_C_SUBPROC", "1", 1);
            atomic_fetch_add_explicit(&g_shared_state[0], 1U, memory_order_acq_rel);
            return 1 | had_c;
        }
    }
    return 0;
}

static void cbts_sh_leave(char const* saved_tok, int tracked, int failed) {
    int sv = errno;
    if (tracked && !(tracked & 2))
        unsetenv("CBTS_C_SUBPROC");
    if (saved_tok[0])
        setenv("CBTS_SPAWN_TOKEN", saved_tok, 1);
    errno = sv;
    if (tracked && failed)
        atomic_fetch_sub_explicit(&g_shared_state[0], 1U, memory_order_acq_rel);
}

typedef int (*cbts_system_fn)(char const*);
__attribute__((visibility("default"))) int system(char const* cmd) {
    static cbts_system_fn real_fn = NULL;
    if (!real_fn)
        real_fn = (cbts_system_fn) dlsym(RTLD_NEXT, "system");
    char saved_tok[256];
    int tracked = cbts_sh_enter(cmd, saved_tok, sizeof(saved_tok));
    int rc = real_fn(cmd);
    cbts_sh_leave(saved_tok, tracked, rc == -1);
    return rc;
}

typedef FILE* (*cbts_popen_fn)(char const*, char const*);
__attribute__((visibility("default"))) FILE* popen(char const* cmd, char const* mode) {
    static cbts_popen_fn real_fn = NULL;
    if (!real_fn)
        real_fn = (cbts_popen_fn) dlsym(RTLD_NEXT, "popen");
    char saved_tok[256];
    int tracked = cbts_sh_enter(cmd, saved_tok, sizeof(saved_tok));
    FILE* fp = real_fn(cmd, mode);
    cbts_sh_leave(saved_tok, tracked, fp == NULL);
    return fp;
}
