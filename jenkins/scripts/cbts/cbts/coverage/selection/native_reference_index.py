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

import time
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import PurePosixPath

from cbts.coverage.selection.native_boxes import (
    BindingModule,
    BoundClass,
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
    PREBUILT_ARCHIVE,
    SEED_FUNCTION,
    SEED_MACRO,
    SEED_MEMBER,
    SEED_TYPE,
    SEED_VARIABLE,
    TEST_ONLY,
    UNSUPPORTED,
    BindingEntry,
    CppFile,
    CppRegion,
    DeclinesOnce,
    MacroCall,
    NativeChangeFacts,
    Seed,
    Specialization,
    code_after,
    decompose_native_diff,
    line_change,
    native_owner,
    no_usable_diff,
    parse_expansion,
    region_seeds,
)
from cbts.coverage.selection.native_checkout import NativeCheckout
from cbts.coverage.selection.native_cmake_change import cmake_box, cmake_change
from cbts.coverage.selection.native_dead_code import (
    PROTOCOL_MEMBER_NAMES,
    DeadCodeMixin,
    PassedSite,
)
from cbts.coverage.selection.native_generators import GeneratorSite
from cbts.coverage.selection.native_macros import MacroDefinition, expand
from cbts.coverage.selection.native_modeling_v2 import Mv2Owner
from cbts.coverage.selection.native_paste import WORD_RUN_RE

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


@dataclass(frozen=True)
class NativeCaps:
    seconds: float = 120.0
    file_seconds: float = 90.0


@dataclass(frozen=True)
class Deadline:
    at: float
    seconds: float

    @classmethod
    def start(cls, seconds: float) -> Deadline:
        return cls(at=time.monotonic() + seconds, seconds=seconds)

    def passed(self) -> bool:
        return time.monotonic() >= self.at


class BoxesDeferred(Exception):
    """Raised during the fast first pass (`defer_boxes=True`) when a box fallback is needed."""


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
    jit_tests: set[str] = field(default_factory=set)
    boundary: Mv2Owner | None = None
    trace: list[str] = field(default_factory=list)
    limitation: str = ""
    category: str = ""

    def kernel_only(self) -> set[BindingEntry]:
        return {
            entry
            for entry, ways in self.reached_through.items()
            if ways and ways <= {"kernel"} and not self.library_load_changed
        }


def declines_unread(kind: str, path: str) -> bool:
    """Whether a file of `kind` at `path` declines in preflight without reading the checkout."""
    if kind != UNSUPPORTED:
        return False
    return not (path.endswith("CMakeLists.txt") or path.endswith(".cmake"))


class NativeReferenceIndex(DeadCodeMixin):
    """Step 3 reverse-reference walker over `NativeCheckout`."""

    def __init__(
        self,
        checkout: NativeCheckout,
        *,
        enhanced: bool = False,
        std_includes_noop: bool = False,
    ) -> None:
        self.checkout = checkout
        self.enhanced = enhanced
        self.std_includes_noop = std_includes_noop
        self._deadline: Deadline | None = None
        self._defer_boxes: bool = False
        self._bound_steps: dict[str, str] = {}
        self._type_defs_cache: dict[str, list[tuple[CppFile, CppRegion]]] | None = None

    def _out_of_time(self, decline: object, step: str) -> bool:
        if self._deadline is not None and self._deadline.passed():
            if callable(decline):
                decline(
                    "native_too_broad",
                    f"native_too_broad:time:{int(self._deadline.seconds)}s at {step}",
                )
            return True
        return False

    def _box(self) -> None:
        if self._defer_boxes:
            raise BoxesDeferred()

    def file_change_facts(
        self,
        path: str,
        raw_diff: str,
        *,
        deadline: Deadline | None = None,
        defer_boxes: bool = False,
    ) -> FileChangeFacts:
        """Compute Step 1 + Step 2 change facts for a changed native file `path`."""
        self._deadline = deadline
        self._defer_boxes = defer_boxes
        pclass = self.checkout.path_class(path)

        if path.endswith("CMakeLists.txt") or path.endswith(".cmake"):
            facts = NativeChangeFacts(path=path, file_class=ANALYSED)
            if not raw_diff or no_usable_diff(raw_diff):
                facts.decline("native_no_diff", f"no usable diff: {path}")
                return FileChangeFacts(facts)
            src = self.checkout.read(path)
            cm = cmake_change(path, src, raw_diff)
            if cm.no_op:
                return FileChangeFacts(facts, no_op=True)
            self._box()
            cbox = cmake_box(path, src, raw_diff, self.checkout.cmake_build)
            if cbox.box is None:
                facts.decline(
                    "native_unsupported_file",
                    cbox.declined or f"unsupported CMake change: {path}",
                )
                return FileChangeFacts(facts)
            facts.fallbacks.add(cbox.box, f"CMake change in {path}")
            facts.library_load_changed = True
            for target_src in sorted(cbox.sources):
                cf = self.checkout.parsed(target_src)
                if cf is None or cf.limitation:
                    facts.decline(
                        "native_unsupported_file",
                        f"unparsable target source {target_src}",
                    )
                    return FileChangeFacts(facts)
                after = code_after(cf, 1)
                facts.seeds.extend(s for s in after.seeds if s not in facts.seeds)
                facts.entries.update(after.entries)
            return FileChangeFacts(facts)

        if pclass.kind == TEST_ONLY:
            return FileChangeFacts(NativeChangeFacts(path=path, file_class=TEST_ONLY), no_op=True)

        if pclass.kind == CUBIN_ARCHIVE:
            facts = NativeChangeFacts(
                path=path, file_class=CUBIN_ARCHIVE, library_load_changed=True
            )
            sys = self.checkout.jit_system(path)
            if sys is not None and sys.entry_seeds:
                facts.seeds.extend(sys.entry_seeds)
                return FileChangeFacts(facts)
            # Find headers in the same directory or parent export directory
            parent_dir = str(PurePosixPath(path).parent)
            export_dir = str(PurePosixPath(parent_dir).parent)
            for tracked in sorted(self.checkout.tracked_files):
                if (
                    tracked.startswith(parent_dir + "/") or tracked.startswith(export_dir + "/")
                ) and tracked.endswith((".h", ".hpp", ".cuh")):
                    cf = self.checkout.parsed(tracked)
                    if cf is not None and not cf.limitation:
                        after = code_after(cf, 1)
                        facts.seeds.extend(s for s in after.seeds if s not in facts.seeds)
            if not facts.seeds:
                facts.decline("native_unsupported_file", f"unmodelled cubin archive: {path}")
            return FileChangeFacts(facts)

        if pclass.kind == PREBUILT_ARCHIVE:
            facts = NativeChangeFacts(
                path=path, file_class=PREBUILT_ARCHIVE, library_load_changed=True
            )
            lib = self.checkout.prebuilt.libraries.get(path)
            if lib is None or lib.interface is None:
                facts.decline("native_unsupported_file", f"unrecorded prebuilt archive: {path}")
                return FileChangeFacts(facts)
            for sym in lib.interface:
                short = sym.split("(")[0].rpartition("::")[2]
                if short:
                    facts.seeds.append(Seed(short, SEED_FUNCTION, path, must_reach=False))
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
            # Fall through to standard C++ decomposition when the JIT file is also a host/header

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
        seen_seeds: dict[Seed, None] = {}
        for inc in change.include_changes:
            cf = self.checkout.parsed(change.path)
            if cf is None or cf.limitation:
                out.decline("native_unparsable", f"unparsable file {change.path}")
                return out
            local_after = code_after(cf, inc.line)
            for s in local_after.seeds:
                seen_seeds.setdefault(s, None)
            out.entries.update(local_after.entries)
            # Also include all transitive includers of `change.path` after their include line
            for inc_file in sorted(self.checkout.includers(change.path) - {change.path}):
                inc_cf = self.checkout.parsed(inc_file)
                if inc_cf is None or inc_cf.limitation:
                    out.decline("native_unparsable", f"unparsable includer {inc_file}")
                    return out
                inc_ln = self.checkout.including_lines(change.path).get(inc_file, 1)
                inc_after = code_after(inc_cf, inc_ln)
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
        defer_boxes: bool = False,
    ) -> NativeReach:
        """Walk reverse references from `facts` to binding entries and 1+N boxes."""
        self._deadline = deadline
        self._defer_boxes = defer_boxes
        res = NativeReach(
            entries=set(facts.entries),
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

        if facts.include_changes:
            pp = self.preprocessed_facts(facts)
            if pp.limitation:
                res.decline(pp.category, pp.limitation)
                return res
            for s in pp.seeds:
                queue.append((s, "include"))
            for e in pp.entries:
                res.entries.add(e)
                res.reached_through.setdefault(e, set()).add("include")

        for mc in facts.macro_calls:
            mc_facts = self._macro_call_box(facts.path, mc)
            if mc_facts.limitation:
                res.decline(mc_facts.category, mc_facts.limitation)
                return res
            for s in mc_facts.seeds:
                queue.append((s, "macro"))
            for e in mc_facts.entries:
                res.entries.add(e)
                res.reached_through.setdefault(e, set()).add("macro")
            res.library_load_changed = res.library_load_changed or mc_facts.library_load_changed
            res.fallbacks.merge(mc_facts.fallbacks)

        # Direct Python runtime compilers of `facts.path`
        for py_site in self.checkout.python_compilers_of(facts.path):
            entry = py_site.entry()
            res.entries.add(entry)
            res.reached_through.setdefault(entry, set()).add("direct")

        while queue:
            if self._out_of_time(res.decline, "reverse walk"):
                return self._finish_owner_boundary(res)
            seed, how = queue.popleft()
            sym_key = (
                seed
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
            if sym_key in visited:
                continue
            visited.add(sym_key)
            visited.add(seed)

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
                self._box()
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
                seed.kind == SEED_MEMBER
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
                    proxy_for=seed.name,
                )
                if cls_seed not in visited:
                    queue.append((cls_seed, how))
                continue

            # Find references to `seed` across visible checkout files
            reached_any = self._step_seed(seed, how, queue, visited, res)
            if res.limitation:
                return self._finish_owner_boundary(res)

            # Check hidden / external uses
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
                    self._box()
                    res.fallbacks.add(ps.box, ps.reason)
                    if isinstance(ps.box, BoundClass):
                        for b_entry in self._bound_class_entries(ps.box.name):
                            res.entries.add(b_entry)
                            res.reached_through.setdefault(b_entry, set()).add(how)
                    elif isinstance(ps.box, TemplateSite):
                        t_cf = self.checkout.parsed(ps.box.path)
                        if t_cf is not None and not t_cf.limitation:
                            lc = line_change(t_cf, ps.box.line, must_reach=False)
                            for s in lc.seeds:
                                if s not in visited:
                                    queue.append((s, how))
                            for e in lc.entries:
                                res.entries.add(e)
                                res.reached_through.setdefault(e, set()).add(how)
                for gs in gen_sites:
                    self._box()
                    res.fallbacks.add(Generated(gs.generator), gs.reason)
                    res.library_load_changed = True
                    visible_gen = self._generated_view(gs)
                    declared = self._declared_seeds(
                        gs.words, gs.reason, res.decline, visible=visible_gen
                    )
                    if res.limitation or declared is None:
                        return self._finish_owner_boundary(res)
                    for s in declared.seeds:
                        if s not in visited:
                            queue.append((s, how))
                    for e in declared.entries:
                        res.entries.add(e)
                        res.reached_through.setdefault(e, set()).add(how)
                if not reached_any and not passed_sites and not gen_sites and not seed.extern_c:
                    res.dead.add(seed)

        return self._finish_owner_boundary(res)

    def _finish_owner_boundary(self, res: NativeReach) -> NativeReach:
        """If the file belongs to a `Mv2Owner` box and walking inside the owner hit a limitation, box to the owner."""
        if res.boundary is not None and res.limitation:
            res.fallbacks.add(res.boundary, res.limitation)
            res.limitation = ""
            res.category = ""
        return res

    def unreachable(self, facts: NativeChangeFacts, reach: NativeReach) -> str | None:
        return reach.limitation or None

    def _step_seed(
        self,
        seed: Seed,
        how: str,
        queue: deque[tuple[Seed, str]],
        visited: set[Seed],
        res: NativeReach,
    ) -> bool:
        if not seed.local_only and seed.name in STOPLIST and seed.kind != SEED_MEMBER:
            res.decline("native_too_broad", f"native_too_broad:stoplist:{seed.name}")
            return False

        if seed.local_only or seed.no_linkage:
            cand_files = [seed.origin] if seed.origin else []
        else:
            declaring = self._declaring_files(seed)
            vis = self.checkout.visible_from(declaring) if declaring else None
            if res.boundary is not None and vis is not None:
                vis = {p for p in vis if p.startswith(res.boundary.scope)}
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
                # Check if inside a binding statement
                in_stmt = False
                for stmt in cf.statements:
                    if stmt.start_line <= tok.line <= stmt.end_line:
                        in_stmt = True
                        reached_any = True
                        for seg in stmt.segments:
                            if seg.start_line <= tok.line <= seg.end_line:
                                for entry in seg.entries:
                                    res.entries.add(entry)
                                    res.reached_through.setdefault(entry, set()).add(next_how)
                if in_stmt:
                    continue
                # Find innermost region containing `tok.line`
                best: CppRegion | None = None
                for r in cf.regions:
                    if r.kind != "namespace" and r.start_line <= tok.line <= r.end_line:
                        if best is None or (r.end_line - r.start_line) <= (
                            best.end_line - best.start_line
                        ):
                            best = r
                if best is None:
                    continue
                # Skip the seed's own declaration header line or nanobind trampoline override macro
                if (
                    hit_path == seed.origin
                    and best.name == seed.name
                    and tok.line == best.start_line
                ) or (
                    best.class_name.startswith("Py")
                    and "NB_OVERRIDE" in cf.source.splitlines()[tok.line - 1]
                ):
                    continue
                reached_any = True
                if best.nanobind:
                    self._box()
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
        # 1. Local/file-scoped declarations are invisible before their declaration line
        if (seed.local_only or seed.no_linkage) and cf.path == seed.origin:
            own = [r.start_line for r in cf.regions if r.name == seed.name]
            if own and getattr(tok, "line", 0) < min(own):
                return False
        # 2. Class member receiver type / enclosing class check
        if seed.kind == SEED_MEMBER and seed.class_name:
            hierarchy = self._class_hierarchy(seed.class_name)
            prev_tok = cf.tokens[tok_idx - 1].text if tok_idx >= 1 else ""
            prev2_tok = cf.tokens[tok_idx - 2].text if tok_idx >= 2 else ""
            if prev_tok == "template" and tok_idx >= 2:
                prev_tok = cf.tokens[tok_idx - 2].text
                prev2_tok = cf.tokens[tok_idx - 3].text if tok_idx >= 3 else ""
            if prev_tok in (".", "->"):
                if WORD_RUN_RE.fullmatch(prev2_tok) and prev2_tok not in (
                    "this",
                    "self",
                ):
                    var_type = cf.scope_index.local_type_at(getattr(tok, "line", 0), prev2_tok)
                    if (
                        var_type is not None
                        and var_type not in hierarchy
                        and var_type.removesuffix("Ptr").removesuffix("Const") not in hierarchy
                        and not any(r.name == var_type and r.no_linkage for r in cf.regions)
                    ):
                        return False
            elif prev_tok == "::":
                if WORD_RUN_RE.fullmatch(prev2_tok) and prev2_tok not in hierarchy:
                    return False
            else:
                # Unqualified reference `m`: if inside a class body disjoint from `hierarchy`, or not a call/member
                enclosing_classes = [
                    r.class_name or (r.name if r.kind == "type" else "")
                    for r in cf.regions
                    if r.start_line <= getattr(tok, "line", 0) <= r.end_line
                    and (r.class_name or r.kind == "type")
                ]
                if enclosing_classes:
                    inner_cls = enclosing_classes[-1].rpartition("::")[2]
                    if inner_cls and inner_cls not in hierarchy:
                        return False
                else:
                    # Free function body: unqualified bare identifier `a` / `run` cannot be a class member!
                    return False
        elif seed.kind == SEED_FUNCTION and not seed.class_name:
            prev_tok = cf.tokens[tok_idx - 1].text if tok_idx >= 1 else ""
            prev2_tok = cf.tokens[tok_idx - 2].text if tok_idx >= 2 else ""
            if prev_tok in (".", "->"):
                return False
            leaf_ns = seed.namespace.rpartition("::")[2] if seed.namespace else ""
            if prev_tok == "::":
                if leaf_ns and WORD_RUN_RE.fullmatch(prev2_tok) and prev2_tok != leaf_ns:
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
        for _, r in self._type_definitions(short):
            for b in r.bases:
                hierarchy.add(b.rpartition("::")[2])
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
                    entries.update(stmt_entries)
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

    def _build_declaring(self, seed: Seed) -> list[str]:
        files: set[str] = set()
        for macro in self.checkout.producers(seed.name):
            if macro.origin:
                files.add(macro.origin)
        return sorted(files)

    def _generated_view(self, site: GeneratorSite) -> frozenset[str] | None:
        return self.checkout.generated_view(site.generator)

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
                if (visible := self._generated_view(site)) is None or not visible.isdisjoint(files)
            ]
        return all_sites, other

    def specialized_outside(self, spec: Specialization, *, bounded: bool = True) -> bool:
        root = spec.template.split("::")[0] if "::" in spec.template else ""
        if root and self.checkout.third_party_note(root, "") is not None:
            return True
        return not self._defines_class(spec.name)

    def _macro_lines(self, seed: Seed, reach: NativeReach) -> dict[str, int]:
        lines: dict[str, int] = {}
        if seed.origin:
            cf = self.checkout.parsed(seed.origin)
            if cf is not None:
                for m in cf.macros:
                    if m.name == seed.name:
                        lines[seed.origin] = min(lines.get(seed.origin, m.line), m.line)
            lines.setdefault(seed.origin, 1)
            for inc_file in self.checkout.includers(seed.origin) - {seed.origin}:
                inc_ln = self.checkout.including_lines(seed.origin).get(inc_file, 1)
                lines[inc_file] = min(lines.get(inc_file, inc_ln), inc_ln)
        return lines

    def _fall_back_to_macro(self, seed: Seed, why: str, reach: NativeReach) -> list[Seed]:
        """Escalate `seed` (a `SEED_MACRO`) to its `Macro` box and any visible `Generated` boxes."""
        name = seed.name
        reason = (
            f"{name} (macro) in {seed.origin}: {why}, and code outside the checkout may test it"
        )
        lines = self._macro_lines(seed, reach)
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
        self._box()
        reach.fallbacks.add(Macro(name), reason)
        seeds: dict[Seed, None] = {}
        for gs in generators:
            reach.fallbacks.add(Generated(gs.generator), gs.reason)
            reach.library_load_changed = True
            vis = self._generated_view(gs)
            declared = self._declared_seeds(gs.words, gs.reason, reach.decline, visible=vis)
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
            for s in after.seeds:
                seeds.setdefault(s, None)
            for e in after.entries:
                reach.entries.add(e)
                reach.reached_through.setdefault(e, set()).add("macro")
        return list(seeds)

    def _macro_definitions(
        self, path: str, name: str, local: bool = False
    ) -> list[MacroDefinition]:
        defs: list[MacroDefinition] = []
        closure = {path} if local else (self.checkout.include_closure(path) or {path})
        for p in sorted(closure):
            cf = self.checkout.parsed(p)
            if cf is not None:
                defs.extend(m for m in cf.macros if m.name == name)
        return defs

    def _macro_call_box(self, path: str, call: MacroCall) -> NativeChangeFacts:
        """Expand a namespace-scope `MacroCall`, or box it when `path` is a private translation unit."""
        out = NativeChangeFacts(path=path, file_class=ANALYSED)
        definitions = self._macro_definitions(path, call.name, call.local)
        if len(definitions) == 1:
            expanded_text, _ = expand(call.name, call.args, definitions)
            if expanded_text is not None:
                parsed = parse_expansion(
                    expanded_text, path=path, namespace=call.namespace, line=call.line
                )
                if not parsed.limitation:
                    return parsed
        if not definitions and not self.checkout.private_source(path):
            out.decline(
                "native_macro_expansion",
                f"{path}: no expansion in sight of namespace-scope macro {call.name}",
            )
            return out
        self._box()
        where = f"the call of {call.name} at {path}:{call.line}"
        words = {word for arg in call.args for word in WORD_RUN_RE.findall(arg)}
        for definition in definitions:
            words.update(WORD_RUN_RE.findall(" ".join(definition.body)))
        for macro in self.checkout.pasting_macros():
            if macro.name == call.name:
                words.update(macro.built(list(call.args))[0])
        visible = self.checkout.include_closure(path) if not definitions else None
        declared = self._declared_seeds(words, where, out.decline, visible=visible)
        if declared is None:
            return out
        cf = self.checkout.parsed(path)
        if cf is None or cf.limitation:
            out.decline("native_unparsable", f"unparsable file {path}")
            return out
        after = code_after(cf, call.line)
        out.seeds = list(dict.fromkeys([*declared.seeds, *after.seeds]))
        out.entries = after.entries | declared.entries
        out.library_load_changed = after.library_load_changed or declared.library_load_changed
        out.fallbacks.merge(declared.fallbacks)
        out.fallbacks.merge(after.fallbacks)
        out.fallbacks.add(Macro(call.name), f"the expansion of {where} is not modelled")
        return out

    def _declared_seeds(
        self,
        words: Iterable[str],
        where: str,
        decline: object,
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

    def _region_root(self, cf: CppFile, region: CppRegion) -> str:
        return region.namespace.split("::")[0] if region.namespace else ""

    def _generated_roots(self, generator: str) -> list[str]:
        return []

    def _root_name(self, name: str) -> str:
        return name
