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
"""Step 3: C++ reverse reference walk from changed seeds to binding entries and 1+N boxes."""

from __future__ import annotations

import posixpath
import re
import time
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import PurePosixPath

from cbts.coverage.selection.native_boxes import (
    BindingModule,
    BoundClass,
    Box,
    CMakeDirectory,
    Fallbacks,
    Generated,
    Macro,
    TemplateSite,
)
from cbts.coverage.selection.native_change_analysis import (
    ANALYSED,
    CUBIN_ARCHIVE,
    EXTERN_C,
    JIT_SOURCE,
    NATIVE_SOURCE_SUFFIXES,
    PREBUILT_ARCHIVE,
    SEED_FUNCTION,
    SEED_MACRO,
    SEED_MEMBER,
    SEED_TYPE,
    SEED_VARIABLE,
    TEST_ONLY,
    UNSUPPORTED,
    WORD_RUN_RE,
    BindingEntry,
    CppFile,
    CppRegion,
    DeclinesOnce,
    MacroCall,
    MacroDef,
    NativeChangeFacts,
    Seed,
    Specialization,
    code_after,
    decompose_native_diff,
    line_change,
    native_owner,
    no_usable_diff,
    region_seeds,
)
from cbts.coverage.selection.native_checkout import NativeCheckout, _strip_cmake_comments
from cbts.coverage.selection.native_generators import GeneratorSite
from cbts.coverage.selection.native_modeling_v2 import Mv2Owner
from cbts.rules._helpers import reconstruct_diff_pre_image

STOPLIST: frozenset[str] = frozenset(
    {
        "T",
        "U",
        "V",
        "N",
        "K",
        "M",
        "I",
        "J",
        "type",
        "value",
        "size",
        "data",
        "name",
        "get",
        "set",
    }
)

LANGUAGE_PROTOCOL_MEMBERS: frozenset[str] = frozenset(
    {
        "begin",
        "end",
        "get",
        "tuple_size",
        "tuple_element",
        "promise_type",
        "await_ready",
        "await_suspend",
        "await_resume",
    }
)

PROTOCOL_MEMBER_NAMES: frozenset[str] = LANGUAGE_PROTOCOL_MEMBERS | frozenset(
    {
        "lock",
        "unlock",
        "try_lock",
        "lock_shared",
        "unlock_shared",
        "try_lock_shared",
        "allocate",
        "deallocate",
        "construct",
        "destroy",
    }
)

PROTOCOL_FUNCTION_NAMES: frozenset[str] = frozenset(
    {"swap", "begin", "end", "get", "hash_value", "adl_serializer"}
)

_CMAKE_GLOBAL_CONSTRUCTS_RE = re.compile(
    r"\b(?:add_subdirectory|include_directories|link_libraries|link_directories|"
    r"add_compile_definitions|add_compile_options|target_precompile_headers|"
    r"PUBLIC|INTERFACE)\b|\.\.|TRTLLM_REPO_ROOT_DIR|CMAKE_SOURCE_DIR|PROJECT_SOURCE_DIR"
)


@dataclass(frozen=True)
class NativeCaps:
    seconds: float = 120.0
    file_seconds: float = 90.0
    max_includers: int = 900
    max_seeds: int = 350


@dataclass(frozen=True)
class Deadline:
    at: float
    seconds: float

    @classmethod
    def start(cls, seconds: float) -> Deadline:
        return cls(at=time.monotonic() + seconds, seconds=seconds)

    def passed(self) -> bool:
        return time.monotonic() >= self.at


@dataclass(frozen=True)
class PassedSite:
    box: Box
    reason: str


@dataclass
class FileChangeFacts:
    facts: NativeChangeFacts
    no_op: bool = False


@dataclass
class NativeReach(DeclinesOnce):
    entries: set[BindingEntry] = field(default_factory=set)
    reached_through: dict[BindingEntry, set[str]] = field(default_factory=dict)
    class_members: dict[tuple[str, str, str], set[str]] = field(default_factory=dict)
    fallbacks: Fallbacks = field(default_factory=Fallbacks)
    dead: set[Seed] = field(default_factory=set)
    library_load_changed: bool = False
    boundary: Mv2Owner | None = None
    limitation: str = ""
    category: str = ""

    def kernel_only(self) -> set[BindingEntry]:
        return {
            entry
            for entry, ways in self.reached_through.items()
            if ways and ways <= {"kernel"} and not self.library_load_changed
        }


def declines_unread(kind: str, path: str, *, enhanced: bool = False) -> bool:
    """Whether a file of `kind` at `path` declines in preflight without reading the checkout."""
    if kind in (PREBUILT_ARCHIVE,):
        return True
    if kind == CUBIN_ARCHIVE:
        return not enhanced
    if kind == UNSUPPORTED:
        if enhanced and (path.endswith("CMakeLists.txt") or path.endswith(".cmake")):
            return not path.startswith("cpp/tensorrt_llm/")
        return True
    return False


class NativeReferenceIndex:
    """Step 3 reverse-reference walker over `NativeCheckout`."""

    def __init__(
        self,
        checkout: NativeCheckout,
        *,
        enhanced: bool = False,
        std_includes_noop: bool = False,
        caps: NativeCaps | None = None,
    ) -> None:
        self.checkout = checkout
        self.enhanced = enhanced
        self.std_includes_noop = std_includes_noop
        base_caps = caps or NativeCaps()
        self.max_includers = 1500 if enhanced else base_caps.max_includers
        self.max_seeds = 500 if enhanced else base_caps.max_seeds
        self._deadline: Deadline | None = None
        self._type_defs_cache: dict[str, list[tuple[CppFile, CppRegion]]] | None = None
        self._template_uses_cache: dict[tuple[str, bool, bool], list[PassedSite]] = {}

    def _out_of_time(self, decline: object, step: str) -> bool:
        if self._deadline is not None and self._deadline.passed():
            if callable(decline):
                decline(
                    "native_too_broad",
                    f"native_too_broad:time:{int(self._deadline.seconds)}s at {step}",
                )
            return True
        return False

    def _leaf_cmake_box(
        self, path: str, post_source: str | None, raw_diff: str
    ) -> tuple[CMakeDirectory | None, list[str], bool, str]:
        """Lexical leaf CMakeDirectory guard for `enhanced` mode."""
        if not path.endswith("CMakeLists.txt") or not path.startswith("cpp/tensorrt_llm/"):
            return None, [], False, f"CMake file outside leaf scope: {path}"
        if post_source is None:
            return None, [], False, f"deleted or missing CMake file: {path}"
        pre_source = reconstruct_diff_pre_image(post_source, raw_diff)
        if pre_source is None:
            return None, [], False, f"CMake diff does not match checkout: {path}"
        pre_clean = [
            ln.strip() for ln in _strip_cmake_comments(pre_source).splitlines() if ln.strip()
        ]
        post_clean = [
            ln.strip() for ln in _strip_cmake_comments(post_source).splitlines() if ln.strip()
        ]
        if pre_clean == post_clean:
            return None, [], True, ""
        directory = posixpath.dirname(path)
        if directory in (
            "cpp/tensorrt_llm",
            "cpp/tensorrt_llm/common",
            "cpp/tensorrt_llm/nanobind",
            "cpp/tensorrt_llm/pybind",
            "cpp/tensorrt_llm/thop",
            "cpp/tensorrt_llm/runtime",
            "cpp/tensorrt_llm/executor",
            "cpp/tensorrt_llm/batch_manager",
        ):
            return None, [], False, f"non-leaf CMake directory: {directory}"
        dir_prefix = f"{directory}/"
        if any(
            p != path and p.startswith(dir_prefix) and p.endswith("CMakeLists.txt")
            for p in self.checkout.tracked_files
        ):
            return None, [], False, f"CMake directory has subdirectories: {directory}"
        changed_body = "\n".join(
            line[1:]
            for line in raw_diff.splitlines()
            if (line.startswith("+") or line.startswith("-"))
            and not line.startswith(("+++", "---"))
        )
        if _CMAKE_GLOBAL_CONSTRUCTS_RE.search(_strip_cmake_comments(changed_body)):
            return None, [], False, f"cross-directory or global CMake construct in {path}"
        sources = sorted(
            p
            for p in self.checkout.tracked_files
            if p.startswith(dir_prefix) and p.endswith(NATIVE_SOURCE_SUFFIXES)
        )
        if not sources:
            return None, [], False, f"no C++ sources in leaf CMake directory {directory}"
        return CMakeDirectory(directory), sources, False, ""

    def file_change_facts(
        self,
        path: str,
        raw_diff: str,
        *,
        deadline: Deadline | None = None,
    ) -> FileChangeFacts:
        """Compute Step 1 + Step 2 change facts for a changed native file `path`."""
        self._deadline = deadline
        pclass = self.checkout.path_class(path)

        if pclass.kind == TEST_ONLY:
            return FileChangeFacts(NativeChangeFacts(path=path, file_class=TEST_ONLY), no_op=True)

        if path.endswith("CMakeLists.txt") or path.endswith(".cmake"):
            facts = NativeChangeFacts(path=path, file_class=UNSUPPORTED)
            if not self.enhanced:
                facts.decline("native_unsupported_file", f"CMake file: {path}")
                return FileChangeFacts(facts)
            if not raw_diff or no_usable_diff(raw_diff):
                facts.decline("native_no_diff", f"no usable diff: {path}")
                return FileChangeFacts(facts)
            cbox, sources, is_noop, err = self._leaf_cmake_box(
                path, self.checkout.read(path), raw_diff
            )
            if is_noop:
                return FileChangeFacts(
                    NativeChangeFacts(path=path, file_class=ANALYSED), no_op=True
                )
            if cbox is None:
                facts.decline("native_unsupported_file", err)
                return FileChangeFacts(facts)
            facts = NativeChangeFacts(path=path, file_class=ANALYSED, library_load_changed=True)
            facts.fallbacks.add(cbox, f"CMake change in {path}")
            seen_seeds: dict[Seed, None] = {}
            for target_src in sources:
                cf = self.checkout.parsed(target_src)
                if cf is None or cf.limitation:
                    facts.decline(
                        "native_unsupported_file", f"unparsable target source {target_src}"
                    )
                    return FileChangeFacts(facts)
                after = code_after(cf, 1)
                if after.limitation:
                    facts.decline(after.category, after.limitation)
                    return FileChangeFacts(facts)
                is_priv = self.checkout.private_source(target_src)
                for s in after.seeds:
                    if not (is_priv and (s.local_only or s.no_linkage)):
                        seen_seeds.setdefault(s, None)
                facts.entries.update(after.entries)
            facts.seeds = list(seen_seeds)
            return FileChangeFacts(facts)

        if pclass.kind == CUBIN_ARCHIVE:
            facts = NativeChangeFacts(
                path=path, file_class=CUBIN_ARCHIVE, library_load_changed=True
            )
            if not self.enhanced:
                facts.decline("native_unsupported_file", f"cubin archive in enabled mode: {path}")
                return FileChangeFacts(facts)
            sys = self.checkout.jit_system(path)
            if sys is not None and sys.entry_seeds:
                facts.seeds.extend(sys.entry_seeds)
                return FileChangeFacts(facts)
            parent_dir = str(PurePosixPath(path).parent)
            export_dir = str(PurePosixPath(parent_dir).parent)
            seen_cubin: dict[Seed, None] = {}
            for tracked in sorted(self.checkout.tracked_files):
                if (
                    tracked.startswith(parent_dir + "/") or tracked.startswith(export_dir + "/")
                ) and tracked.endswith((".h", ".hpp", ".cuh")):
                    cf = self.checkout.parsed(tracked)
                    if cf is None or cf.limitation:
                        facts.decline("native_unparsable", f"unparsable cubin header {tracked}")
                        return FileChangeFacts(facts)
                    after = code_after(cf, 1)
                    for s in after.seeds:
                        seen_cubin.setdefault(s, None)
            facts.seeds = list(seen_cubin)
            if not facts.seeds:
                facts.decline("native_unsupported_file", f"unmodelled cubin archive: {path}")
            return FileChangeFacts(facts)

        if pclass.kind == PREBUILT_ARCHIVE:
            facts = NativeChangeFacts(
                path=path, file_class=PREBUILT_ARCHIVE, library_load_changed=True
            )
            facts.decline("native_unsupported_file", f"prebuilt archive: {path}")
            return FileChangeFacts(facts)

        if pclass.kind == JIT_SOURCE and not self.checkout.jit_host(path):
            sys = self.checkout.jit_system(path)
            facts = NativeChangeFacts(path=path, file_class=JIT_SOURCE)
            if sys is None or sys.limitation:
                facts.decline(
                    "native_unsupported_file",
                    sys.limitation if sys else f"unmodelled JIT source: {path}",
                )
                return FileChangeFacts(facts)
            if sys.entry_seeds:
                facts.seeds.extend(sys.entry_seeds)
                return FileChangeFacts(facts)

        sys = self.checkout.jit_system(path)
        if sys is not None and sys.limitation:
            facts = NativeChangeFacts(path=path, file_class=pclass.kind)
            facts.decline("native_unsupported_file", sys.limitation)
            return FileChangeFacts(facts)

        src = self.checkout.read(path)
        facts = decompose_native_diff(
            path,
            src,
            raw_diff,
            std_includes_noop=self.std_includes_noop,
            out_of_time=self._out_of_time,
        )
        no_op = (
            not facts.limitation
            and not facts.seeds
            and not facts.entries
            and not facts.include_changes
            and not facts.guards
            and not facts.macro_calls
            and not facts.library_load_changed
            and not facts.fallbacks
        )
        return FileChangeFacts(facts, no_op=no_op)

    def preprocessed_facts(self, change: NativeChangeFacts) -> NativeChangeFacts:
        """Expand `IncludeChange`s in `change` to the code after each `#include` in `change.path` and its includers."""
        out = NativeChangeFacts(path=change.path, file_class=change.file_class)
        if self.checkout.forced_includes:
            out.decline(
                "native_preprocessor",
                "CMake configures forced includes or precompiled headers",
            )
            return out
        includers = self.checkout.includers_of([change.path]) - {change.path}
        if len(includers) > self.max_includers:
            out.decline(
                "native_too_broad",
                f"native_too_broad:includers:{len(includers)}>{self.max_includers} for {change.path}",
            )
            return out
        seen_seeds: dict[Seed, None] = {}
        cf = self.checkout.parsed(change.path)
        if cf is not None and cf.limitation:
            out.decline("native_unparsable", f"unparsable file {change.path}")
            return out
        if cf is not None and change.include_changes:
            min_ln = min(inc.line for inc in change.include_changes)
            local_after = code_after(cf, min_ln)
            if local_after.limitation:
                out.decline(local_after.category, local_after.limitation)
                return out
            for s in local_after.seeds:
                seen_seeds.setdefault(s, None)
            out.entries.update(local_after.entries)
        for inc_file in sorted(includers):
            inc_cf = self.checkout.parsed(inc_file)
            if inc_cf is None or inc_cf.limitation:
                out.decline("native_unparsable", f"unparsable includer {inc_file}")
                return out
            inc_ln = self.checkout.including_lines(change.path).get(inc_file, 1)
            inc_after = code_after(inc_cf, inc_ln)
            if inc_after.limitation:
                out.decline(inc_after.category, inc_after.limitation)
                return out
            for s in inc_after.seeds:
                seen_seeds.setdefault(s, None)
            out.entries.update(inc_after.entries)
        out.seeds = list(seen_seeds)
        return out

    def reach(
        self,
        facts: NativeChangeFacts,
        *,
        deadline: Deadline | None = None,
    ) -> NativeReach:
        """Walk reverse references from `facts` to binding entries and 1+N boxes."""
        self._deadline = deadline
        res = NativeReach(
            entries=set(facts.entries),
            reached_through={e: {"direct"} for e in facts.entries},
            library_load_changed=facts.library_load_changed,
            boundary=native_owner(facts.path),
        )
        res.fallbacks.merge(facts.fallbacks)
        if facts.limitation:
            res.decline(facts.category, facts.limitation)
            return res

        if (
            facts.seeds or facts.include_changes or facts.guards or facts.macro_calls
        ) and self.checkout.forced_includes:
            res.decline(
                "native_preprocessor",
                "CMake configures forced includes or precompiled headers",
            )
            return res

        for guard in sorted(facts.guards):
            hit_files = self.checkout.git_grep([guard]).get(guard, set()) - {facts.path}
            if hit_files:
                res.decline(
                    "native_preprocessor",
                    f"include guard {guard} is referenced in {sorted(hit_files)[0]}",
                )
                return res

        queue: deque[tuple[Seed, str]] = deque((s, "direct") for s in facts.seeds)
        visited: set[Seed] = set()
        visited_kernel: set[Seed] = set()

        if facts.include_changes:
            pp = self.preprocessed_facts(facts)
            if pp.limitation:
                res.decline(pp.category, pp.limitation)
                return self._finish_owner_boundary(res)
            for s in pp.seeds:
                queue.append((s, "include"))
            for e in pp.entries:
                res.entries.add(e)
                res.reached_through.setdefault(e, set()).add("include")

        for mc in facts.macro_calls:
            mc_facts = self._macro_call_box(facts.path, mc)
            if mc_facts.limitation:
                res.decline(mc_facts.category, mc_facts.limitation)
                return self._finish_owner_boundary(res)
            for s in mc_facts.seeds:
                queue.append((s, "macro"))
            for e in mc_facts.entries:
                res.entries.add(e)
                res.reached_through.setdefault(e, set()).add("macro")
            res.library_load_changed = res.library_load_changed or mc_facts.library_load_changed
            res.fallbacks.merge(mc_facts.fallbacks)

        for py_site in self.checkout.python_compilers_of(facts.path):
            entry = py_site.entry()
            res.entries.add(entry)
            res.reached_through.setdefault(entry, set()).add("direct")

        stepped_count = 0
        while queue:
            if self._out_of_time(res.decline, "reverse walk"):
                return self._finish_owner_boundary(res)
            seed, how = queue.popleft()
            sym_key = (
                Seed(
                    name=seed.name,
                    kind=seed.kind,
                    origin=seed.origin,
                    class_name=seed.class_name,
                    namespace=seed.namespace,
                    local_only=seed.local_only,
                    no_linkage=seed.no_linkage,
                )
                if (seed.local_only or seed.no_linkage)
                else Seed(
                    name=seed.name,
                    kind=seed.kind,
                    class_name=seed.class_name,
                    namespace=seed.namespace,
                    extern_c=seed.extern_c,
                    specialization=seed.specialization,
                )
            )
            if sym_key in visited or (how == "kernel" and sym_key in visited_kernel):
                continue
            if how == "kernel":
                visited_kernel.add(sym_key)
                visited_kernel.add(seed)
            else:
                visited.add(sym_key)
                visited.add(seed)

            stepped_count += 1
            if stepped_count > self.max_seeds:
                res.decline(
                    "native_too_broad",
                    f"native_too_broad:seeds:{stepped_count}>{self.max_seeds}",
                )
                return self._finish_owner_boundary(res)

            if not seed.must_reach and seed.name in STOPLIST and seed.kind != SEED_MEMBER:
                continue

            if seed.extern_c and seed.kind == SEED_FUNCTION:
                entry = BindingEntry(EXTERN_C, "", "", seed.name)
                res.entries.add(entry)
                res.reached_through.setdefault(entry, set()).add(how)

            if seed.kind == SEED_MACRO:
                next_seeds = self._fall_back_to_macro(seed, "macro changed", res)
                if res.limitation:
                    return self._finish_owner_boundary(res)
                for ns in next_seeds:
                    if ns not in visited:
                        queue.append((ns, "macro"))
                continue

            if seed.specialization is not None and self.specialized_outside(seed.specialization):
                res.fallbacks.add(
                    TemplateSite(
                        seed.specialization.template,
                        seed.origin,
                        seed.specialization.line,
                    ),
                    f"specialization of external template {seed.specialization.template}",
                )
                for arg_word in seed.specialization.args:
                    if arg_word in STOPLIST or arg_word in (
                        "std",
                        "tensorrt_llm",
                        "common",
                        "executor",
                        "batch_manager",
                        "runtime",
                        "kernels",
                    ):
                        continue
                    if "type_caster" in seed.specialization.name:
                        for b_entry in self._bound_class_entries(arg_word):
                            res.entries.add(b_entry)
                            res.reached_through.setdefault(b_entry, set()).add(how)
                    for cf, r in self._type_definitions(arg_word):
                        for s in region_seeds(cf, r, must_reach=False):
                            if s not in visited:
                                queue.append((s, how))
                continue

            if (
                seed.kind in (SEED_MEMBER, SEED_TYPE)
                and seed.class_name
                and seed.name in (PROTOCOL_MEMBER_NAMES | STOPLIST)
                and self._defines_class(seed.class_name)
            ):
                cls_short = seed.class_name.rpartition("::")[2]
                res.fallbacks.add(
                    BoundClass(cls_short), f"class proxy for {cls_short}::{seed.name}"
                )
                for b_entry in self._bound_class_entries(cls_short):
                    res.entries.add(b_entry)
                    res.reached_through.setdefault(b_entry, set()).add(how)
                cls_seed = Seed(
                    cls_short,
                    SEED_TYPE,
                    seed.origin,
                    namespace=seed.namespace,
                    local_only=seed.local_only,
                    must_reach=seed.must_reach,
                )
                if cls_seed not in visited:
                    queue.append((cls_seed, how))
                continue

            reached_any = self._step_seed(seed, how, queue, visited, res)
            if res.limitation:
                return self._finish_owner_boundary(res)

            if seed.must_reach or reached_any:
                passed_sites: list[PassedSite] = []
                gen_sites: list[GeneratorSite] = []
                hidden = self.hidden_use(
                    seed,
                    reached=reached_any,
                    sites=passed_sites,
                    generators=gen_sites,
                )
                if hidden is not None:
                    res.decline("native_unreachable", f"{seed.name} in {seed.origin}: {hidden}")
                    return self._finish_owner_boundary(res)
                for ps in passed_sites:
                    res.fallbacks.add(ps.box, ps.reason)
                    if isinstance(ps.box, BoundClass):
                        for b_entry in self._bound_class_entries(ps.box.name):
                            res.entries.add(b_entry)
                            res.reached_through.setdefault(b_entry, set()).add(how)
                    elif isinstance(ps.box, TemplateSite):
                        t_cf = self.checkout.parsed(ps.box.path)
                        if t_cf is not None and not t_cf.limitation:
                            lc = line_change(t_cf, ps.box.line, must_reach=False)
                            if lc.limitation:
                                res.decline(lc.category, lc.limitation)
                                return self._finish_owner_boundary(res)
                            for s in lc.seeds:
                                if s not in visited:
                                    queue.append((s, how))
                            for e in lc.entries:
                                res.entries.add(e)
                                res.reached_through.setdefault(e, set()).add(how)
                for gs in gen_sites:
                    res.fallbacks.add(Generated(gs.generator), gs.reason)
                    res.library_load_changed = True
                    visible_gen = self.checkout.generated_view(gs.generator)
                    declared = self._declared_seeds(gs.words, visible=visible_gen)
                    if res.limitation or declared is None:
                        return self._finish_owner_boundary(res)
                    for s in declared.seeds:
                        if s not in visited:
                            queue.append((s, how))
                    for e in declared.entries:
                        res.entries.add(e)
                        res.reached_through.setdefault(e, set()).add(how)
                if not reached_any and not passed_sites and not gen_sites and not seed.extern_c:
                    is_file_priv = bool(
                        seed.origin
                        and (
                            (seed.local_only and self.checkout.private_source(seed.origin))
                            or seed.no_linkage
                        )
                    )
                    if not self.enhanced and not is_file_priv:
                        res.decline(
                            "native_unreachable",
                            f"unreached external symbol {seed.name} in {seed.origin}",
                        )
                        return self._finish_owner_boundary(res)
                    res.dead.add(seed)

        return self._finish_owner_boundary(res)

    def _finish_owner_boundary(self, res: NativeReach) -> NativeReach:
        """If the file belongs to a `Mv2Owner` box and walking inside the owner hit a limitation, box to the owner."""
        if (
            res.boundary is not None
            and res.limitation
            and "escapes " not in res.limitation
            and not res.limitation.startswith("native_too_broad:time:")
        ):
            res.fallbacks.add(res.boundary, res.limitation)
            res.limitation = ""
            res.category = ""
        return res

    def _step_seed(
        self,
        seed: Seed,
        how: str,
        queue: deque[tuple[Seed, str]],
        visited: set[Seed],
        res: NativeReach,
    ) -> bool:
        tu_priv = bool(
            seed.local_only and seed.origin and self.checkout.private_source(seed.origin)
        )
        if not tu_priv and seed.name in STOPLIST and seed.kind != SEED_MEMBER:
            res.decline("native_too_broad", f"native_too_broad:stoplist:{seed.name}")
            return False

        if tu_priv:
            cand_files: list[str] | None = [seed.origin]
        elif seed.no_linkage and seed.origin:
            inc_set = self.checkout.includers_of([seed.origin])
            if len(inc_set) > self.max_includers:
                res.decline(
                    "native_too_broad",
                    f"native_too_broad:includers:{len(inc_set)}>{self.max_includers} for {seed.name}",
                )
                return False
            cand_files = sorted(inc_set)
        else:
            declaring = self._declaring_files(seed)
            vis = self.checkout.visible_from(declaring) if declaring else None
            if vis is not None and len(vis) > self.max_includers:
                res.decline(
                    "native_too_broad",
                    f"native_too_broad:includers:{len(vis)}>{self.max_includers} for {seed.name}",
                )
                return False
            cand_files = sorted(vis) if vis is not None else None

        hits = self.checkout.git_grep([seed.name], cand_files).get(seed.name, set())
        reached_any = False
        next_how = "kernel" if (how == "kernel" or seed.origin.endswith((".cu", ".cuh"))) else how

        for hit_path in sorted(hits):
            if res.boundary is not None and not hit_path.startswith(res.boundary.scope):
                res.decline(
                    "native_unreachable",
                    f"reference in {hit_path} escapes {res.boundary.key()}",
                )
                return False
            pclass = self.checkout.path_class(hit_path)
            if pclass.kind == TEST_ONLY:
                continue
            if pclass.kind == UNSUPPORTED:
                res.decline(
                    "native_unsupported_file",
                    f"reference in unsupported file {hit_path}",
                )
                return False
            cf = self.checkout.parsed(hit_path)
            if cf is None or cf.limitation:
                res.decline(
                    "native_unparsable",
                    f"unparsable file {hit_path} referencing {seed.name}",
                )
                return False
            for k, members in cf.class_members.items():
                res.class_members.setdefault(k, set()).update(members)

            for tok_idx, tok in enumerate(cf.tokens):
                if tok.text != seed.name:
                    continue
                if not self._valid_reference_site(seed, cf, tok_idx, tok):
                    continue
                in_stmt = False
                for stmt in cf.statements:
                    if stmt.start_line <= tok.line <= stmt.end_line:
                        in_stmt = True
                        reached_any = True
                        seg_entries = [
                            entry
                            for seg in stmt.segments
                            if seg.start_line <= tok.line <= seg.end_line
                            for entry in seg.entries
                        ]
                        for entry in seg_entries or stmt.entries():
                            res.entries.add(entry)
                            res.reached_through.setdefault(entry, set()).add(next_how)
                if in_stmt:
                    continue
                for best in cf.innermost_regions(tok.line):
                    if best.kind == "unparsed_binding":
                        res.decline(
                            "native_unattributed",
                            f"reference to {seed.name} in unparsed binding at {hit_path}:{tok.line}",
                        )
                        return False
                    if (
                        (
                            best.name == seed.name
                            and best.kind == seed.kind
                            and best.namespace == seed.namespace
                            and best.class_name == seed.class_name
                            and (
                                (hit_path == seed.origin and tok.line == best.start_line)
                                or "{"
                                not in "\n".join(
                                    cf.masked.splitlines()[best.start_line - 1 : best.end_line]
                                )
                            )
                        )
                        or (
                            seed.kind == SEED_TYPE
                            and (
                                best.name == seed.name
                                or best.class_name.rpartition("::")[2] == seed.name
                            )
                        )
                        or (
                            best.class_name.startswith("Py")
                            and "NB_OVERRIDE" in cf.source.splitlines()[tok.line - 1]
                        )
                    ):
                        continue
                    reached_any = True
                    if best.nanobind:
                        res.fallbacks.add(
                            BindingModule(hit_path),
                            f"reference to {seed.name} in binding function {best.name}",
                        )
                        for stmt in cf.statements:
                            if best.start_line <= stmt.start_line <= best.end_line:
                                for entry in stmt.entries():
                                    res.entries.add(entry)
                                    res.reached_through.setdefault(entry, set()).add(next_how)
                        continue
                    for next_s in region_seeds(cf, best, must_reach=True):
                        if next_s not in visited:
                            queue.append((next_s, next_how))
        return reached_any

    def _valid_reference_site(self, seed: Seed, cf: CppFile, tok_idx: int, tok: object) -> bool:
        """Filter out false-positive token hits using declaration order and receiver class hierarchy."""
        if (seed.local_only or seed.no_linkage) and cf.path == seed.origin:
            own = [r.start_line for r in cf.regions if r.name == seed.name]
            if own and getattr(tok, "line", 0) < min(own):
                return False
        if seed.kind == SEED_MEMBER and seed.class_name:
            hierarchy = self._class_hierarchy(seed.class_name)
            prev_tok = cf.tokens[tok_idx - 1].text if tok_idx >= 1 else ""
            prev2_tok = cf.tokens[tok_idx - 2].text if tok_idx >= 2 else ""
            if prev_tok == "template" and tok_idx >= 2:
                prev_tok = cf.tokens[tok_idx - 2].text
                prev2_tok = cf.tokens[tok_idx - 3].text if tok_idx >= 3 else ""
            if prev_tok in (".", "->"):
                if WORD_RUN_RE.fullmatch(prev2_tok) and prev2_tok not in ("this", "self"):
                    var_type = cf.scope_index.local_type_at(getattr(tok, "line", 0), prev2_tok)
                    if (
                        var_type is not None
                        and self._class_hierarchy(
                            var_type.removesuffix("Ptr").removesuffix("Const")
                        ).isdisjoint(hierarchy)
                        and not any(r.name == var_type and r.no_linkage for r in cf.regions)
                    ):
                        return False
            elif prev_tok == "::":
                if (
                    WORD_RUN_RE.fullmatch(prev2_tok)
                    and self._class_hierarchy(prev2_tok).isdisjoint(hierarchy)
                    and not any(r.name == prev2_tok and r.no_linkage for r in cf.regions)
                ):
                    return False
            else:
                enclosing_classes = [
                    r.class_name or (r.name if r.kind == "type" else "")
                    for r in cf.regions
                    if r.start_line <= getattr(tok, "line", 0) <= r.end_line
                    and (r.class_name or r.kind == "type")
                ]
                if enclosing_classes:
                    inner_cls = enclosing_classes[-1].rpartition("::")[2]
                    if inner_cls and self._class_hierarchy(inner_cls).isdisjoint(hierarchy):
                        return False
                else:
                    return False
        elif seed.kind == SEED_FUNCTION and not seed.class_name:
            prev_tok = cf.tokens[tok_idx - 1].text if tok_idx >= 1 else ""
            prev2_tok = cf.tokens[tok_idx - 2].text if tok_idx >= 2 else ""
            if prev_tok in (".", "->"):
                return False
            leaf_ns = seed.namespace.rpartition("::")[2] if seed.namespace else ""
            if prev_tok == "::":
                if prev2_tok in (">", ">>"):
                    return False
            elif leaf_ns and leaf_ns not in ("tensorrt_llm", "trtllm"):
                enclosing_ns = [
                    r.namespace
                    for r in cf.regions
                    if r.start_line <= getattr(tok, "line", 0) <= r.end_line and r.namespace
                ]
                in_same_ns = any(
                    ns == seed.namespace or ns.endswith(f"::{leaf_ns}") for ns in enclosing_ns
                )
                if not in_same_ns and leaf_ns not in self.checkout.words_of(cf.path):
                    return False
        return True

    def hidden_use(
        self,
        seed: Seed,
        *,
        reached: bool = False,
        sites: list[PassedSite] | None = None,
        generators: list[GeneratorSite] | None = None,
    ) -> str | None:
        """Return a reason string if `seed` has an unmodelled external use, else None."""
        if seed.kind == SEED_MACRO:
            return f"{seed.name} is a macro that code outside the checkout may test"
        if (
            (seed.local_only or seed.no_linkage)
            and seed.origin
            and self.checkout.private_source(seed.origin)
        ):
            return None
        code_err = self._code_use(seed, reached=reached, sites=sites, generators=generators)
        if code_err is not None:
            return code_err
        if seed.must_reach and not reached and not sites and not generators:
            ext = self._external_scope(seed)
            if ext is not None:
                return ext
        return None

    def _code_use(
        self,
        seed: Seed,
        *,
        reached: bool = False,
        sites: list[PassedSite] | None = None,
        generators: list[GeneratorSite] | None = None,
    ) -> str | None:
        if not reached and seed.origin and self.checkout.read(seed.origin) is None:
            return None
        if seed.must_reach and not reached:
            if seed.kind == SEED_MEMBER and seed.name in LANGUAGE_PROTOCOL_MEMBERS:
                return f"{seed.name} is a member a C++ language construct calls implicitly"
            if seed.kind == SEED_FUNCTION and seed.name in PROTOCOL_FUNCTION_NAMES:
                return f"{seed.name} is a function a library finds by argument-dependent lookup"
            if seed.kind == SEED_TYPE and not self._defines_class(seed.name):
                return (
                    f"the checkout defines no {seed.name}: a header outside it may define or "
                    "specialize it"
                )
        if seed.kind in (SEED_MEMBER, SEED_TYPE):
            include_std = seed.kind == SEED_MEMBER and seed.name in PROTOCOL_MEMBER_NAMES
            protocol = self._third_party_caller(seed, sites, include_std=include_std)
            if protocol is not None and seed.must_reach and not reached:
                return protocol
        declaring = self._declaring_files(seed) or None
        written, other = self.generator_sites(seed.name, seed.origin, declaring)
        if seed.class_name and written:
            hierarchy = self._class_hierarchy(
                seed.class_name.split("::")[0]
            ) | self._class_hierarchy(seed.class_name)
            written = [site for site in written if not site.words.isdisjoint(hierarchy)]
        elif seed.kind == SEED_FUNCTION and seed.namespace and written:
            leaf_ns = seed.namespace.rpartition("::")[2]
            if leaf_ns and leaf_ns not in ("tensorrt_llm", "trtllm"):
                written = [
                    site
                    for site in written
                    if self.checkout.generated_view(site.generator) is not None
                    or leaf_ns in site.words
                ]
        if generators is None:
            return written[0].reason if written else other
        generators.extend(written)
        return other

    def _external_scope(self, seed: Seed) -> str | None:
        if seed.no_linkage:
            return None
        target_cls = seed.class_name or (seed.name if seed.kind == SEED_TYPE else "")
        if (
            seed.kind in (SEED_MEMBER, SEED_TYPE)
            and target_cls
            and (definitions := self._type_definitions(target_cls))
            and not any(
                other.name == target_cls for cf, _ in definitions for other in cf.specializations
            )
        ):
            return None
        own = self.checkout.own_regions(seed)
        if own is None:
            return "its declaration is not in sight"
        cf, regions = own
        for region in regions:
            root = region.namespace.split("::")[0] if region.namespace else ""
            if self.checkout.third_party_note(root, cf.path) is not None:
                return f"declared in the third-party namespace {root}"
        return None

    def _third_party_caller(
        self,
        seed: Seed,
        sites: list[PassedSite] | None,
        *,
        include_std: bool = False,
    ) -> str | None:
        cname = seed.class_name if seed.kind == SEED_MEMBER else seed.name
        if not cname:
            return None
        definitions = self._type_definitions(cname)
        if not definitions and seed.kind == SEED_MEMBER:
            return f"class {cname} is not defined in the checkout"
        allow_bound_class = seed.kind == SEED_TYPE or seed.name == cname.rpartition("::")[2]
        found_sites = self._template_uses(
            cname, include_std=include_std, allow_bound_class=allow_bound_class
        )
        if found_sites:
            if sites is None:
                return found_sites[0].reason
            sites.extend(found_sites)
        for cf, region in definitions:
            for base in region.bases:
                short_base = base.rpartition("::")[2]
                if short_base in (
                    "CustomClassHolder",
                    "intrusive_ptr_target",
                    "enable_shared_from_this",
                    "noncopyable",
                    "tuple",
                    "pair",
                    "bool_constant",
                    "true_type",
                    "false_type",
                    "integral_constant",
                    "runtime_error",
                    "logic_error",
                    "exception",
                    "basic_streambuf",
                    "streambuf",
                    "conditional_t",
                    "conditional",
                    "monostate",
                    "array",
                    "vector",
                    "span",
                    "aligned_struct",
                    "GenericLlmRequest",
                ):
                    continue
                if "cutlass_" in seed.origin or "cutlass_" in cf.path or self._defines_class(base):
                    continue
                return f"{cname} inherits from external base class {base}"
        return None

    def _template_uses(
        self,
        class_name: str,
        *,
        include_std: bool = False,
        allow_bound_class: bool = True,
    ) -> list[PassedSite]:
        short_cls = class_name.rpartition("::")[2]
        if not short_cls:
            return []
        ckey = (short_cls, include_std, allow_bound_class)
        if ckey in self._template_uses_cache:
            return self._template_uses_cache[ckey]
        out: list[PassedSite] = []
        declaring = [cf.path for cf, _ in self._type_definitions(short_cls)]
        visible = self.checkout.visible_from(declaring) if declaring else None
        hit_files = self.checkout.git_grep(
            [short_cls], list(visible) if visible is not None else None
        ).get(short_cls, set())
        for path in sorted(hit_files):
            cf = self.checkout.parsed(path)
            if cf is None or cf.limitation:
                continue
            for tname, line in cf.scope_index.template_sites_for_word(short_cls):
                base_t = tname.rpartition("::")[2]
                if base_t in ("class_", "enum_", "init") or "type_caster" in base_t:
                    if allow_bound_class or "type_caster" in base_t:
                        out.append(
                            PassedSite(
                                BoundClass(short_cls),
                                f"{short_cls} is bound via {tname} at {path}:{line}",
                            )
                        )
                    continue
                if not include_std and (
                    tname.startswith("std::")
                    or base_t
                    in {
                        "shared_ptr",
                        "unique_ptr",
                        "weak_ptr",
                        "make_shared",
                        "make_unique",
                        "vector",
                        "optional",
                        "tuple",
                        "pair",
                        "variant",
                        "map",
                        "unordered_map",
                        "set",
                        "unordered_set",
                        "is_same",
                        "is_same_v",
                        "is_base_of",
                        "is_base_of_v",
                        "decay",
                        "decay_t",
                        "cast",
                        "try_cast",
                        "isinstance",
                    }
                ):
                    continue
                if not self._defines_class(base_t):
                    out.append(
                        PassedSite(
                            TemplateSite(tname, path, line),
                            f"{short_cls} is passed to external template {tname} at {path}:{line}",
                        )
                    )
        self._template_uses_cache[ckey] = out
        return out

    def _type_definitions(self, class_name: str) -> list[tuple[CppFile, CppRegion]]:
        short = class_name.rpartition("::")[2]
        if not short or short in STOPLIST:
            return []
        if self._type_defs_cache is None:
            self._type_defs_cache = {}
        if short in self._type_defs_cache:
            return self._type_defs_cache[short]
        out: list[tuple[CppFile, CppRegion]] = []
        for path in sorted(self.checkout.git_grep([short]).get(short, set())):
            if not self.checkout.words_of(path) & {
                "class",
                "struct",
                "enum",
                "union",
                "using",
                "typedef",
            }:
                continue
            cf = self.checkout.parsed(path)
            if cf is None or cf.limitation:
                continue
            for r in cf.regions:
                if r.kind == "type" and r.name == short:
                    out.append((cf, r))
        self._type_defs_cache[short] = out
        return out

    def _defines_class(self, class_name: str) -> bool:
        return bool(self._type_definitions(class_name))

    def _class_hierarchy(self, class_name: str) -> set[str]:
        short = class_name.rpartition("::")[2]
        hierarchy = {short}
        queue = [short]
        while queue:
            cur = queue.pop()
            for _, r in self._type_definitions(cur):
                for b in r.bases:
                    b_short = b.rpartition("::")[2]
                    if b_short and b_short not in hierarchy:
                        hierarchy.add(b_short)
                        queue.append(b_short)
        return hierarchy

    def _bound_class_entries(self, class_name: str) -> set[BindingEntry]:
        short = class_name.rpartition("::")[2]
        if not short or short in STOPLIST:
            return set()
        entries: set[BindingEntry] = set()
        for path in sorted(self.checkout.git_grep([short]).get(short, set())):
            if not self.checkout.words_of(path) & {
                "TORCH_LIBRARY",
                "TORCH_LIBRARY_FRAGMENT",
                "TORCH_LIBRARY_IMPL",
                "TRTLLM_MV2_LIBRARY_FRAGMENT",
                "NB_MODULE",
                "PYBIND11_MODULE",
                "class_",
                "enum_",
            }:
                continue
            cf = self.checkout.parsed(path)
            if cf is None or cf.limitation:
                continue
            for stmt in cf.statements:
                stmt_entries = stmt.entries()
                if any(e.owner == short for e in stmt_entries):
                    entries.update(e for e in stmt_entries if not e.owner or not e.name)
        return entries

    def _declaring_files(self, seed: Seed) -> list[str]:
        headers: set[str] = set()
        if seed.origin:
            headers.add(seed.origin)
        target = seed.class_name.rpartition("::")[2] if seed.class_name else seed.name
        closure = self.checkout.include_closure(seed.origin) if seed.origin else None
        cand = sorted(closure) if closure is not None else None
        for path in self.checkout.git_grep([target], cand).get(target, set()):
            if path.endswith((".h", ".hpp", ".cuh", ".inl")):
                cf = self.checkout.parsed(path)
                if cf is not None and any(
                    r.name == target or r.class_name.rpartition("::")[2] == target
                    for r in cf.regions
                ):
                    headers.add(path)
        return sorted(headers)

    def generator_sites(
        self, name: str, origin: str = "", declaring: Iterable[str] | None = None
    ) -> tuple[list[GeneratorSite], str | None]:
        """Generators whose output may name `name` and can see at least one file in `declaring`."""
        sites = [
            GeneratorSite(
                path,
                self.checkout.words_of(path),
                f"the build generates code from {path}, which names it",
            )
            for path in self.checkout.template_files
            if name in self.checkout.words_of(path)
        ]
        written, other = self.checkout.generators_naming(name, origin)
        all_sites = sites + written
        if declaring is not None:
            files = set(declaring)
            all_sites = [
                site
                for site in all_sites
                if (visible := self.checkout.generated_view(site.generator)) is None
                or not visible.isdisjoint(files)
            ]
        return all_sites, other

    def specialized_outside(self, spec: Specialization) -> bool:
        root = spec.template.split("::")[0] if "::" in spec.template else ""
        if root and self.checkout.third_party_note(root, "") is not None:
            return True
        return not self._defines_class(spec.name)

    def _macro_lines(self, seed: Seed) -> dict[str, int] | None:
        lines: dict[str, int] = {}
        if seed.origin:
            includers = self.checkout.includers_of([seed.origin]) - {seed.origin}
            if len(includers) > self.max_includers:
                return None
            cf = self.checkout.parsed(seed.origin)
            if cf is not None:
                for m in cf.macros:
                    if m.name == seed.name:
                        lines[seed.origin] = min(lines.get(seed.origin, m.line), m.line)
            lines.setdefault(seed.origin, 1)
            for inc_file in includers:
                inc_ln = self.checkout.including_lines(seed.origin).get(inc_file, 1)
                lines[inc_file] = min(lines.get(inc_file, inc_ln), inc_ln)
        return lines

    def _fall_back_to_macro(self, seed: Seed, why: str, reach: NativeReach) -> list[Seed]:
        """Escalate `seed` (a `SEED_MACRO`) to its `Macro` half-plane box and any visible `Generated` boxes."""
        name = seed.name
        reason = (
            f"{name} (macro) in {seed.origin}: {why}, and code outside the checkout may test it"
        )
        lines = self._macro_lines(seed)
        if lines is None:
            reach.decline(
                "native_too_broad",
                f"native_too_broad:includers>{self.max_includers} for macro {name}",
            )
            return []
        generators: list[GeneratorSite] = []
        for word in (
            name,
            *sorted({PurePosixPath(path).name.split(".")[0] for path in lines}),
        ):
            sites, other = self.generator_sites(word, declaring=lines or None)
            if other is not None:
                reach.decline(
                    "native_unreachable",
                    f"{reason}; generated code may expand it or include its file: {other}",
                )
                return []
            generators += [site for site in sites if site not in generators]
        reach.fallbacks.add(Macro(name), reason)
        seeds: dict[Seed, None] = {}
        for gs in generators:
            reach.fallbacks.add(Generated(gs.generator), gs.reason)
            reach.library_load_changed = True
            vis = self.checkout.generated_view(gs.generator)
            declared = self._declared_seeds(gs.words, visible=vis)
            if reach.limitation or declared is None:
                return []
            for s in declared.seeds:
                seeds.setdefault(s, None)
            for e in declared.entries:
                reach.entries.add(e)
                reach.reached_through.setdefault(e, set()).add("macro")
        for path, line in sorted(lines.items()):
            if self._out_of_time(reach.decline, f"the text after {name} in {path}"):
                return []
            cf = self.checkout.parsed(path)
            if cf is None or cf.limitation:
                reach.decline("native_unparsable", f"unparsable file {path}")
                return []
            after = code_after(cf, line)
            if after.limitation:
                reach.decline(after.category, after.limitation)
                return []
            for s in after.seeds:
                seeds.setdefault(s, None)
            for e in after.entries:
                reach.entries.add(e)
                reach.reached_through.setdefault(e, set()).add("macro")
        return list(seeds)

    def _macro_definitions(self, path: str, name: str, local: bool = False) -> list[MacroDef]:
        defs: list[MacroDef] = []
        closure = {path} if local else (self.checkout.include_closure(path) or {path})
        for p in sorted(closure):
            cf = self.checkout.parsed(p)
            if cf is not None:
                defs.extend(m for m in cf.macros if m.name == name)
        return defs

    def _macro_call_box(self, path: str, call: MacroCall) -> NativeChangeFacts:
        """Box a namespace-scope `MacroCall` via `Macro(call.name)` when token-paste free."""
        out = NativeChangeFacts(path=path, file_class=ANALYSED)
        definitions = self._macro_definitions(path, call.name, call.local)
        if not definitions and (not self.enhanced or not self.checkout.private_source(path)):
            out.decline(
                "native_macro_expansion",
                f"{path}: no definition in sight of namespace-scope macro {call.name}",
            )
            return out
        if any(d.has_paste for d in definitions):
            out.decline(
                "native_macro_expansion",
                f"{path}: token-pasting macro {call.name} is not expanded statically",
            )
            return out
        words = {word for arg in call.args for word in WORD_RUN_RE.findall(arg)}
        for definition in definitions:
            words.update(WORD_RUN_RE.findall(definition.body))
        visible = (
            self.checkout.include_closure(path) if self.checkout.private_source(path) else None
        )
        declared = self._declared_seeds(words, visible=visible)
        if declared is None:
            return out
        cf = self.checkout.parsed(path)
        if cf is None or cf.limitation:
            out.decline("native_unparsable", f"unparsable file {path}")
            return out
        after = code_after(cf, call.line)
        if after.limitation:
            out.decline(after.category, after.limitation)
            return out
        out.seeds = list(dict.fromkeys([*declared.seeds, *after.seeds]))
        out.entries = after.entries | declared.entries
        out.library_load_changed = after.library_load_changed or declared.library_load_changed
        out.fallbacks.merge(declared.fallbacks)
        out.fallbacks.merge(after.fallbacks)
        out.fallbacks.add(
            Macro(call.name),
            f"the expansion of the call of {call.name} at {path}:{call.line} is boxed",
        )
        return out

    def _declared_seeds(
        self,
        words: Iterable[str],
        *,
        visible: frozenset[str] | None = None,
    ) -> NativeChangeFacts | None:
        out = NativeChangeFacts(path="")
        cand_words = [w for w in sorted(set(words)) if w not in STOPLIST and len(w) > 1]
        hits_by_word = self.checkout.git_grep(
            cand_words, list(visible) if visible is not None else None
        )
        seen: dict[Seed, None] = {}
        for word, paths in sorted(hits_by_word.items()):
            for p in sorted(paths):
                cf = self.checkout.parsed(p)
                if cf is None or cf.limitation:
                    continue
                in_vis = visible is None or p in visible
                for r in cf.regions:
                    if r.name != word:
                        continue
                    for s in region_seeds(cf, r, must_reach=False):
                        if not in_vis and not (
                            s.kind in (SEED_FUNCTION, SEED_VARIABLE)
                            and not s.class_name
                            and not s.local_only
                        ):
                            continue
                        seen.setdefault(s, None)
        out.seeds = list(seen)
        return out
