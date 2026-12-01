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
"""Token-pasting (`##`) macro analysis for CBTS Native."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

WORD_RUN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_PASTE_CHAIN_RE = re.compile(r"[A-Za-z0-9_]+(?:\s*##\s*[A-Za-z0-9_]+)+")
_DEFINE_LINE_RE = re.compile(
    r"^[ \t]*#[ \t]*define[ \t]+([A-Za-z_][A-Za-z0-9_]*)\(([^)]*)\)[ \t]*(.*)$"
)


@dataclass(frozen=True)
class PasteMacro:
    """A function-like macro whose replacement list uses `##` token pasting."""

    name: str
    params: tuple[str, ...]
    chains: tuple[tuple[str, ...], ...]
    origin: str = ""

    def built(self, args: Sequence[str]) -> tuple[set[str], bool]:
        """Return `(pasted_words, complete)` when expanding with `args`."""
        mapping: dict[str, list[str]] = {}
        complete = True
        for idx, param in enumerate(self.params):
            p = param.strip().removesuffix("...")
            if not p:
                continue
            if idx < len(args):
                words = WORD_RUN_RE.findall(args[idx])
                if len(words) == 1 and words[0] == args[idx].strip():
                    mapping[p] = words
                else:
                    mapping[p] = words
                    if len(words) != 1:
                        complete = False
            else:
                mapping[p] = [""]
        out: set[str] = set()
        for chain in self.chains:
            options: list[str] = [""]
            for part in chain:
                if part in mapping:
                    vals = mapping[part] or [""]
                    options = [f"{prefix}{v}" for prefix in options for v in vals]
                else:
                    options = [f"{prefix}{part}" for prefix in options]
            for word in options:
                if WORD_RUN_RE.fullmatch(word):
                    out.add(word)
        return out, complete

    def produces(self, target: str) -> bool:
        """Whether any `##` chain in this macro with a fixed prefix/suffix can produce `target`."""
        for chain in self.chains:
            if all(seg in self.params or seg == "__VA_ARGS__" for seg in chain):
                continue
            parts: list[str] = []
            for seg in chain:
                if seg in self.params or seg == "__VA_ARGS__":
                    parts.append("[A-Za-z0-9_]*")
                else:
                    parts.append(re.escape(seg))
            if re.fullmatch("".join(parts), target):
                return True
        return False


def _logical_lines(source: str) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    raw_lines = source.splitlines()
    idx = 0
    while idx < len(raw_lines):
        start = idx + 1
        cur = raw_lines[idx]
        while cur.endswith("\\") and idx + 1 < len(raw_lines):
            idx += 1
            cur = cur[:-1] + " " + raw_lines[idx]
        out.append((start, cur))
        idx += 1
    return out


def paste_macros(path: str, source: str) -> list[PasteMacro]:
    """Extract all function-like macros in `source` that contain `##`."""
    if "##" not in source:
        return []
    out: list[PasteMacro] = []
    for _, line in _logical_lines(source):
        if "##" not in line:
            continue
        m = _DEFINE_LINE_RE.match(line)
        if not m:
            continue
        name, raw_params, body = m.group(1), m.group(2), m.group(3)
        params = tuple(
            p.strip().removesuffix("...")
            for p in raw_params.split(",")
            if p.strip() and p.strip() != "..."
        )
        chains = tuple(
            tuple(seg.strip() for seg in match.group(0).split("##") if seg.strip())
            for match in _PASTE_CHAIN_RE.finditer(body)
        )
        if chains:
            out.append(PasteMacro(name=name, params=params, chains=chains, origin=path))
    return out
