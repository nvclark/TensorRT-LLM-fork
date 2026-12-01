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
"""Step 3 mixin: hidden/external C++ use detection and box escalation."""

from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass

from cbts.coverage.selection.native_boxes import BoundClass, Box, TemplateSite
from cbts.coverage.selection.native_change_analysis import (
    PREBUILT_ARCHIVE,
    SEED_FUNCTION,
    SEED_MACRO,
    SEED_MEMBER,
    SEED_TYPE,
    SEED_VARIABLE,
    Seed,
)
from cbts.coverage.selection.native_generators import GeneratorSite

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


@dataclass(frozen=True)
class PassedSite:
    box: Box
    reason: str


def exported_patterns(script_text: str) -> list[str]:
    """Extract exported symbol glob patterns from a GNU ld version script."""
    cleaned = re.sub(r"/\*.*?\*/", " ", script_text, flags=re.DOTALL)
    in_global = False
    patterns: list[str] = []
    for raw_tok in re.split(r"[\s;{}]+", cleaned):
        tok = raw_tok.strip()
        if not tok:
            continue
        # Handle `global:foo*` or `local:*` without whitespace (§3.2.2)
        if tok.startswith("global:"):
            in_global = True
            tok = tok[len("global:") :].strip()
        elif tok.startswith("local:"):
            in_global = False
            tok = tok[len("local:") :].strip()
        elif tok == "global":
            in_global = True
            continue
        elif tok == "local":
            in_global = False
            continue
        if in_global and tok and not tok.startswith("#"):
            patterns.append(tok)
    return patterns


class DeadCodeMixin:
    """Checks whether an unreached `Seed` may be invoked outside checkout C++ call sites."""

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
        ext = self._external_scope(seed)
        if ext is not None:
            return ext
        imp = self._imported_use(seed)
        if imp is not None:
            return imp
        lnk = self._linker_export_use(seed)
        if lnk is not None:
            return lnk
        return self._code_use(seed, reached=reached, sites=sites, generators=generators)

    def _code_use(
        self,
        seed: Seed,
        *,
        reached: bool = False,
        sites: list[PassedSite] | None = None,
        generators: list[GeneratorSite] | None = None,
    ) -> str | None:
        if seed.kind == SEED_MEMBER and seed.name in LANGUAGE_PROTOCOL_MEMBERS:
            return f"{seed.name} is a member a C++ language construct calls implicitly"
        if seed.kind == SEED_FUNCTION and seed.name in PROTOCOL_FUNCTION_NAMES:
            return f"{seed.name} is a function a library finds by argument-dependent lookup"
        if seed.kind == SEED_TYPE and not reached and not self._defines_class(seed.name):
            return (
                f"the checkout defines no {seed.name}: a header outside it may define or "
                "specialize it"
            )
        if seed.kind in (SEED_MEMBER, SEED_TYPE):
            include_std = seed.kind == SEED_MEMBER and seed.name in PROTOCOL_MEMBER_NAMES
            protocol = self._third_party_caller(seed, sites, include_std=include_std)
            if protocol is not None:
                return protocol
        declaring = (
            None
            if (seed.kind in (SEED_FUNCTION, SEED_VARIABLE) and not seed.local_only)
            or self._build_declaring(seed)
            else self._declaring_files(seed) or None
        )
        written, other = self.generator_sites(seed.name, seed.origin, declaring)
        if seed.kind == SEED_MEMBER and seed.class_name and written:
            hierarchy = self._class_hierarchy(seed.class_name)
            written = [site for site in written if not site.words.isdisjoint(hierarchy)]
        elif seed.kind == SEED_FUNCTION and seed.namespace and written:
            leaf_ns = seed.namespace.rpartition("::")[2]
            if leaf_ns and leaf_ns not in ("tensorrt_llm", "trtllm"):
                written = [
                    site
                    for site in written
                    if self._generated_view(site) is not None or leaf_ns in site.words
                ]
        if generators is None:
            return written[0].reason if written else other
        generators.extend(written)
        return other

    def _external_scope(self, seed: Seed) -> str | None:
        """Why `seed` may be called directly by third-party headers through its namespace."""
        if (
            seed.kind == SEED_MEMBER
            and seed.class_name
            and (definitions := self._type_definitions(seed.class_name))
            and not any(
                other.name == seed.class_name
                for cf, _ in definitions
                for other in cf.specializations
            )
            and self.checkout.build_records().spelled_outside(seed.class_name) is not True
            and all(self.checkout.unrecorded_view(cf.path) is None for cf, _ in definitions)
        ):
            return None
        if seed.origin and self.checkout.jit_generator(seed.origin):
            roots = [(root, seed.origin) for root in self._generated_roots(seed.origin)]
        elif seed.origin and self.checkout.path_class(seed.origin).kind == PREBUILT_ARCHIVE:
            root = seed.root
            roots = [(root, seed.origin)]
        else:
            own = self.checkout.own_regions(seed)
            if own is None:
                return "its declaration is not in sight"
            cf, regions = own
            roots = [(self._region_root(cf, region), cf.path) for region in regions]
        for root, path in roots:
            if root == "<unknown>":
                return "declared inside a macro-opened namespace whose definition is not in sight"
            note = self.checkout.third_party_note(root, path)
            if note == "":
                return f"declared in the third-party namespace {root}"
            if note is not None:
                reason = f"declared in the namespace {root}, which {note}"
                self._bound_steps[reason] = f"{seed.name}: {reason}"
                return reason
        return None

    def _third_party_caller(
        self,
        seed: Seed,
        sites: list[PassedSite] | None,
        *,
        include_std: bool = False,
    ) -> str | None:
        """Check if `seed`'s class inherits from an external base or is passed to external templates."""
        cname = seed.class_name if seed.kind == SEED_MEMBER else seed.name
        if not cname:
            return None
        definitions = self._type_definitions(cname)
        if not definitions and seed.kind == SEED_MEMBER:
            return f"class {cname} is not defined in the checkout"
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
                ):
                    continue
                if not self._defines_class(base):
                    return f"{cname} inherits from external base class {base}"
        # Check if passed to binding template or external template
        found_sites = self._template_uses(cname, include_std=include_std)
        if not found_sites:
            return None
        if sites is None:
            return found_sites[0].reason
        sites.extend(found_sites)
        return None

    def _template_uses(self, class_name: str, *, include_std: bool = False) -> list[PassedSite]:
        out: list[PassedSite] = []
        declaring = [cf.path for cf, _ in self._type_definitions(class_name)]
        visible = self.checkout.visible_from(declaring) if declaring else None
        hit_files = self.checkout.git_grep(
            [class_name], list(visible) if visible is not None else None
        ).get(class_name, set())
        for path in sorted(hit_files):
            cf = self.checkout.parsed(path)
            if cf is None or cf.limitation:
                continue
            for tname, line in cf.scope_index.template_sites_for_word(class_name):
                base_t = tname.rpartition("::")[2]
                if base_t in ("class_", "enum_", "init") or "type_caster" in base_t:
                    out.append(
                        PassedSite(
                            BoundClass(class_name),
                            f"{class_name} is bound via {tname} at {path}:{line}",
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
                    }
                ):
                    continue
                if not self._defines_class(base_t):
                    out.append(
                        PassedSite(
                            TemplateSite(tname, path, line),
                            f"{class_name} is passed to external template {tname} at {path}:{line}",
                        )
                    )
        return out

    def _imported_use(self, seed: Seed) -> str | None:
        if seed.local_only or seed.no_linkage:
            return None
        pb = self.checkout.prebuilt
        for lib in pb.libraries.values():
            for sym in lib.undefined:
                head = sym.partition("(")[0].strip()
                qual_prefix, sep, tail = head.rpartition("::")
                short = tail.rpartition(" ")[2] if sep else head.rpartition(" ")[2]
                if short == seed.name:
                    qual_last = qual_prefix.rpartition("::")[2].rpartition(" ")[2] if sep else ""
                    if seed.class_name:
                        if qual_last != seed.class_name.rpartition("::")[2]:
                            continue
                    elif qual_last:
                        leaf_ns = seed.namespace.rpartition("::")[2]
                        if qual_last != leaf_ns:
                            continue
                    return f"imported by prebuilt archive {lib.path}"
        return None

    def _linker_export_use(self, seed: Seed) -> str | None:
        if seed.local_only or seed.no_linkage:
            return None
        if self.checkout.cmake_build.unresolved_linker_scripts:
            script = sorted(self.checkout.cmake_build.unresolved_linker_scripts)[0]
            return f"unresolved linker version script {script}"
        for script in sorted(self.checkout.cmake_build.linker_scripts):
            src = self.checkout.read(script)
            if src is None:
                return f"unreadable linker script {script}"
            for pat in exported_patterns(src):
                if pat != "*" and fnmatch.fnmatchcase(seed.name, pat):
                    return f"exported by linker version script {script} ({pat})"
        return None

    def _unresolved_paste(self, name: str) -> str | None:
        for macro in self.checkout.producers(name):
            # If the pasting macro is defined, its expansion sites are handled via `_macro_call_box`
            pass
        return None
