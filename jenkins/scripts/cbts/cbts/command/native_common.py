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
"""Shared CLI formatting helpers for CBTS Native commands."""

from __future__ import annotations

import json
from pathlib import Path

from cbts.coverage.selection.native_selection import NativeFileImpact


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.partial")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def native_impact_lines(impact: NativeFileImpact | dict[str, object]) -> list[str]:
    """Format one `NativeFileImpact` as human-readable diagnostic lines."""
    data = impact.to_json() if isinstance(impact, NativeFileImpact) else impact
    path = data.get("path", "")
    status = data.get("status", "")
    category = data.get("category", "")
    cat_str = f" [{category}]" if category else ""
    cc = data.get("case_count")
    cc_str = f", {cc} case(s)" if cc is not None else ""
    lines = [f"{path}: {status}{cat_str}{cc_str}"]
    if data.get("reason"):
        lines.append(f"  reason: {data['reason']}")
    if status in ("mapped", "no_op"):
        lines.append("  other C++ changes: none — every effective changed line is attributed")
    for key in ("entries", "consumers", "test_refs", "box_fallbacks"):
        items = data.get(key) or []
        if items:
            lines.append(f"  {key} ({len(items)}): {', '.join(str(x) for x in items[:10])}")
    return lines
