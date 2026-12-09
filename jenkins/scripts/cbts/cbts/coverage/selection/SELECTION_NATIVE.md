<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# CBTS Native — C/C++/CUDA Coverage-Based Selection (`--native-mode`)

When Tier 1 leaves C/C++/CUDA files in the residual (`cpp/` outside `cpp/tests/` and
`cpp/micro_benchmarks/`, or `csrc/` under `modeling_v2`), `--native-mode` controls whether Tier 2
declines immediately (`off`, the default) or bounds their impact into `TouchDB` test cases
(`enabled` and `enhanced`).

---

## 1. Five-step `1 + N` pipeline

Every analysed native file passes through five deterministic stages; any step that cannot bound an
effect within its time or fan-out budget declines fail-closed to a full run:

1. **Step 1 — C/C++ structure & diff decomposition (`native_scopes.py`, `native_change_analysis.py`)**
   - Masks comments, string/character literals, C++11 raw strings, and C++14 digit separators while
     preserving line numbers and joining backslash-continued preprocessor directives.
   - Scans balanced scopes for namespaces, classes/structs/enums, callables, `using`/`typedef`
     aliases, and explicit cross-language binding blocks (`TORCH_LIBRARY*`, `RegisterOperators`,
     `NB_MODULE`, `PYBIND11_MODULE`, `extern "C"`). Unparsed statements inside `TORCH_LIBRARY*` or
     dynamic `RegisterOperators` chains record `unparsed_binding` and fail closed.
   - Reconstructs the pre-image from the unified diff, short-circuits comment/whitespace-only edits
     unless `__LINE__` or `source_location` lines shifted, expands `#if` condition edits to their
     enclosed conditional block, and attributes changed lines to `Seed`s, `BindingEntry`s,
     `IncludeChange`s, header guards, and namespace-scope `MacroCall`s.

2. **Step 2 — Repository include, JIT, and generator index (`native_checkout.py`, `native_jit.py`, `native_python_jit.py`, `native_generators.py`)**
   - Builds the static `#include` graph across tracked C/C++ files (including `configure_file`
     header templates) behind the **Slot B** visibility facade (`includers_of`, `visible_from`,
     `private_source`).
   - Models the four C++ runtime-compilation (JIT) systems (`xqa_jit`, `trtllm_gen` FMHA,
     `fmha_v2`, `deep_gemm`) with `check_jit_contract` repository verification, discovers Python
     `cpp_extension` / NVRTC / CuPy runtime compilation sites, and extracts string words and
     written `#include` targets from Python code generators.

3. **Step 3 — Reverse symbol-to-binding reachability (`native_reference_index.py`)**
   - Walks backward from changed `Seed`s through `#include`-visible C/C++/CUDA files within time
     (`90s` per file, `120s` total) and fan-out (`max_includers`, `max_seeds`) caps, tracking
     general vs `kernel_only` reachability.
   - Materializes the six `ENTRY_FALLBACK` boxes (`BindingModule`, `BoundClass`, `TemplateSite`,
     `Macro` half-plane, `Generated`, `Mv2Owner` boundary, and `enhanced` leaf `CMakeDirectory`).

4. **Step 4 — Python binding bridge (`native_bridge.py`, `python_receivers.py`)**
   - Resolves `TORCH_OP`, `TORCH_CLASS`, `NANOBIND`, `EXTERN_C`, and `PYTHON_JIT` entries to
     product `PythonRef` call/registration/listing sites, `TouchDB` test-function rows, direct
     pytest files, and transitive `ToolFile` test helpers.

5. **Step 5 — TouchDB case selection & witness gates (`native_selection.py`, `selector.py`, `tier.py`)**
   - Checks **Slot A** (`TouchDB.records_native_entries`) first; when runtime `<native entries>`
     companion rows are absent, maps product consumer qualnames through `TouchDB` function rows,
     local/cross-module caller bounds, and `Backend.__call__` compilation-anchor compensation.
   - Enforces a pre-merge schedulable single-node GPU test witness whenever `library_load_changed`
     is true so static-initializer or binding-registration edits cannot drop every GPU stage.

---

## 2. Mode contracts (`enabled` vs `enhanced`)

| Dimension | `enabled` (minimal sound core) | `enhanced` (engineering extensions) |
|---|---|---|
| Build & binary files | Declines `CMakeLists.txt`, `.cmake`, `.cubin.tar.zst`, and prebuilt `.a`/`.so` archives | Leaf `CMakeLists.txt` without global/cross-dir constructs boxes into `CMakeDirectory`; `cubin` archives map to host runner / export headers; standard `#include <...>` edits are `no_op` |
| Fan-out & dead code | Tight includer/seed caps; only TU-private `static`/anonymous symbols and zero-linkage aliases with no references enter `dead` | Wider caps; unreached internal checkout helpers without protocol/generator/third-party uses enter `dead` |
| Class receivers & generic members | Declines generic member names (`PYTHON_NAME_STOPLIST`) unless class-wide; keeps untyped receivers | Escalates generic members to `BoundClass`; filters untyped product receivers via direct `torch.classes` holder convention |
| TouchDB & 0-row policy | Pure-Python PRs keep `'file'`; native consumer 0-row fallback uses `'functions'` + compile-anchor compensation | Adds `BorrowedCaptureDB` (same backend & GPU-count stage lending), `UNCHANGED_SINCE_DB` 0-row skip, and omits 0-row compile compensation; pure-Python PRs still keep `'file'` |

---

## 3. CLI & OpenSearch telemetry

- `python3 -m cbts.command main INPUT_JSON --coverage-db DB --native-mode {off,enabled,enhanced}`
- `python3 -m cbts.command coverage selection native-explain --commit SHA [--coverage-db DB] [--audit]`
- Decision JSON adds `native_mode`, `native_impact`, and `native_impacted_cases` when
  `native_mode != "off"`; `report_decision.py` exports `s_native_mode`, `s_native_status`,
  `s_native_decline_category`, `l_native_files`, `l_native_mapped_files`,
  `l_native_impacted_cases`, `l_native_excluded_call_sites`, and `l_native_box_fallbacks`.
