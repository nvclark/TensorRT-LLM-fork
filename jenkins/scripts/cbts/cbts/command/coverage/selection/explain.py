#!/usr/bin/env python3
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
r"""Simulate candidate-YAML coverage-selection policy read-only for `--sha` or saved inputs.

Renders the coverage tier's candidate result read-only against the current checkout's
rules, `test-db` YAMLs, and `L0_Test.groovy`: for every candidate YAML block it lists
the entries `apply_coverage_tier` would omit, with the tier's per-entry reason, and
(with `--show-kept`) the entries it keeps. It runs the same Tier-1 rules, preflight,
coverage-DB metadata and drift checks as `cbts.command main`; `--native-mode` selects
the native policy mode to simulate, and a decline ends at `No removal claim.`.

Both `--sha` (local Git patches) and `--input-json` (optionally with `--coverage-db-meta`)
are candidate-list/policy simulations, not proof of CI execution. To inspect a historical
run's candidate omissions, compare that run's original and archived narrowed test lists.

Example::

    PYTHONPATH=jenkins/scripts/cbts python3 -m cbts.command coverage selection explain \\
        --db /tmp/cbts_inspect/cbts_touchmap.sqlite --sha 890e1089 --show-kept
"""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import click

from cbts.blocks import YAMLIndex, block_matches_stage, parse_stages_from_groovy
from cbts.command.dryrun import _collect_pair_files_and_diffs, _resolve_commit_pair
from cbts.command.main import (
    _git_commit_exists,
    _git_diff_name_only_no_renames,
    _load_coverage_db_meta,
    evaluate_tier1_and_preflight,
    needed_diff_patterns,
    resolve_checkout_paths,
    verify_db_meta_and_drift,
)
from cbts.coverage.selection.native_file_selector import DEFAULT_NATIVE_MODE, NATIVE_MODES
from cbts.coverage.selection.touch_db import NATIVE_SCHEMA_VERSION, TouchDB
from cbts.coverage.tier import DEFAULT_NO_DATA_POLICY, NO_DATA_POLICIES, apply_coverage_tier

# jenkins/scripts/cbts/cbts/command/coverage/selection/explain.py -> repo root
_REPO_ROOT = Path(__file__).resolve().parents[7]


def _is_unmodified_tip_checkout(repo: Path, tip_sha: str) -> bool:
    head = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--verify", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if head.returncode != 0 or head.stdout.strip() != tip_sha:
        return False
    status = subprocess.run(
        ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        check=False,
    )
    return status.returncode == 0 and not status.stdout.strip()


@click.command("explain", context_settings={"help_option_names": ["-h", "--help"]})
@click.option("--db", required=True, help="Path to cbts_touchmap.sqlite.")
@click.option(
    "--sha", default=None, help="Local Git commit or range for candidate-list/policy simulation."
)
@click.option(
    "--input-json",
    "input_json",
    default=None,
    help="Saved cbts_input.json for candidate-list/policy simulation.",
)
@click.option(
    "--coverage-db-meta",
    "coverage_db_meta",
    default=None,
    help="Saved cbts_coverage_db.json sidecar for candidate-list/policy simulation.",
)
@click.option(
    "--native-mode",
    "native_mode",
    type=click.Choice(NATIVE_MODES),
    default=DEFAULT_NATIVE_MODE,
    help=f"Native {NATIVE_SCHEMA_VERSION} policy mode for candidate simulation (default: {DEFAULT_NATIVE_MODE}).",
)
@click.option(
    "--no-data-policy",
    "no_data_policy",
    type=click.Choice(NO_DATA_POLICIES),
    default=DEFAULT_NO_DATA_POLICY,
)
@click.option("--test-db", "test_db", default=None, help="Override test-db YAML directory.")
@click.option("--groovy-file", "groovy_file", default=None, help="Override L0_Test.groovy path.")
@click.option("--repo-root", default=str(_REPO_ROOT), help="Path to the TRT-LLM checkout.")
@click.option("--stage", default=None, help="Filter rendered output to one stage after evaluation.")
@click.option("--show-kept", is_flag=True, help="Also list entries that are not omitted.")
def main(**kwargs) -> None:
    """Simulate candidate-list/policy coverage selection read-only (not CI execution)."""
    if not kwargs.get("sha") and not kwargs.get("input_json"):
        raise click.UsageError("pass --input-json (with --coverage-db-meta) or --sha")
    sys.exit(_run(_Args(**kwargs)))


@dataclass
class _Args:
    db: str
    sha: Optional[str] = None
    repo_root: str = str(_REPO_ROOT)
    stage: Optional[str] = None
    show_kept: bool = False
    native_mode: str = DEFAULT_NATIVE_MODE
    no_data_policy: str = DEFAULT_NO_DATA_POLICY
    input_json: Optional[str] = None
    coverage_db_meta: Optional[str] = None
    test_db: Optional[str] = None
    groovy_file: Optional[str] = None


def _refuse(header: str, reason: str) -> int:
    print(f"{header}\n  {reason}\n\nNo removal claim.")
    return 0


def _run(args: _Args) -> int:
    repo, test_db_dir, groovy_path = resolve_checkout_paths(
        args.repo_root, args.test_db, args.groovy_file
    )
    if not test_db_dir.is_dir() or not groovy_path.is_file():
        return _refuse(
            "coverage explain — unevaluated checkout:",
            f"missing test-db ({test_db_dir}) or groovy ({groovy_path})",
        )

    base_sha: Optional[str] = None
    tip_sha: Optional[str] = None

    if args.input_json is not None:
        try:
            raw_data = json.loads(Path(args.input_json).read_text())
        except (OSError, json.JSONDecodeError) as e:
            return _refuse("coverage explain — unreadable input JSON:", str(e))
        if not isinstance(raw_data, dict):
            return _refuse("coverage explain — malformed input JSON:", "expected a JSON object")
        base_sha, tip_sha = raw_data.get("base_commit"), raw_data.get("head_commit")
        if args.sha:
            try:
                res_base, res_tip = _resolve_commit_pair(repo, args.sha)
            except subprocess.CalledProcessError as e:
                return _refuse(
                    f"commit {args.sha[:12]} — cannot resolve commit pair:",
                    e.stderr.strip() or "missing parent or invalid revision",
                )
            if (base_sha and base_sha != res_base) or (tip_sha and tip_sha != res_tip):
                return _refuse(
                    f"commit {args.sha[:12]} — input JSON commit mismatch:",
                    "input JSON base/head commits do not match --sha",
                )
            base_sha, tip_sha = base_sha or res_base, tip_sha or res_tip
        if not (repo / ".git").exists():
            return _refuse(
                f"SIMULATION (mode={args.native_mode}) — verified git checkout required:",
                f"repo-root {repo} has no .git repository to verify source AST against patch",
            )
        in_diffs_raw = raw_data.get("diffs")
        has_nonempty_diff = isinstance(in_diffs_raw, dict) and any(
            isinstance(dv, str) and dv.strip() for dv in in_diffs_raw.values()
        )
        if (
            base_sha
            and tip_sha
            and base_sha == tip_sha
            and (has_nonempty_diff or raw_data.get("changed_files"))
        ):
            return _refuse(
                f"commit {str(tip_sha)[:12]} — inconsistent commit pair:",
                "non-empty diff cannot have identical base_commit and head_commit",
            )
        if tip_sha and not _is_unmodified_tip_checkout(repo, tip_sha):
            return _refuse(
                f"commit {str(tip_sha)[:12]} — unmodified tip checkout required:",
                f"repo-root {repo} is not a clean checkout of {str(tip_sha)[:12]}",
            )
        if not tip_sha:
            st_proc = subprocess.run(
                ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
                capture_output=True,
                text=True,
                check=False,
            )
            if st_proc.returncode != 0 or st_proc.stdout.strip():
                return _refuse(
                    f"SIMULATION (mode={args.native_mode}) — unmodified checkout required:",
                    f"repo-root {repo} has uncommitted tracked modifications",
                )
        label_header = (
            (
                "SIMULATION (candidate-list/policy simulation from saved input + metadata, "
                f"mode={args.native_mode}; not CI execution)"
            )
            if args.coverage_db_meta
            else (
                "SIMULATION (candidate-list/policy simulation from saved input without "
                f"--coverage-db-meta, mode={args.native_mode}; not CI execution)"
            )
        )
    else:
        assert args.sha is not None
        try:
            base_sha, tip_sha = _resolve_commit_pair(repo, args.sha)
            files, diffs = _collect_pair_files_and_diffs(repo, base_sha, tip_sha)
        except subprocess.CalledProcessError as e:
            return _refuse(
                f"SIMULATION {args.sha[:12]} — cannot resolve local Git diff:",
                e.stderr.strip() or "missing parent or invalid revision",
            )
        if not _is_unmodified_tip_checkout(repo, tip_sha):
            return _refuse(
                f"SIMULATION {tip_sha[:12]} — unmodified tip checkout required:",
                f"repo-root {repo} must be an unmodified checkout of {tip_sha[:12]} to evaluate rules and ASTs",
            )
        raw_data = {
            "changed_files": files,
            "diffs": diffs,
            "base_commit": base_sha,
            "head_commit": tip_sha,
        }
        label_header = (
            f"SIMULATION (candidate-list/policy simulation from local Git patches {base_sha[:12]}..{tip_sha[:12]}, "
            f"mode={args.native_mode}; not CI execution)"
        )

    if not raw_data.get("changed_files"):
        return _refuse(f"{label_header} — unevaluated change:", "no changed files")

    try:
        yaml_index = YAMLIndex.load(test_db_dir)
        stages = parse_stages_from_groovy(groovy_path, include_post_merge=True)
    except Exception as e:
        return _refuse(f"{label_header} — unreadable checkout configuration:", str(e))
    if args.stage and args.stage not in stages:
        return _refuse(
            f"{label_header} — unknown stage {args.stage!r}:",
            f"{args.stage!r} is not defined in {groovy_path}",
        )

    pr, selector, rule_result = evaluate_tier1_and_preflight(
        raw_data, repo, yaml_index, stages, native_mode=args.native_mode
    )
    if rule_result.scope is not None:
        return _refuse(
            f"{label_header} — Tier-1 rules handled all changed files (scope={rule_result.scope!r}):",
            "Tier-2 coverage narrowing was not consulted.",
        )
    if rule_result.coverage_decline_reason:
        return _refuse(
            f"{label_header} — coverage selection REFUSES this change:",
            rule_result.coverage_decline_reason,
        )

    residual = rule_result.coverage_residual_files
    residual_set = set(residual)
    needed_diff_globs = needed_diff_patterns(args.native_mode)

    def _file_needs_diff(path_s: str) -> bool:
        import fnmatch

        return path_s in residual_set or any(fnmatch.fnmatch(path_s, g) for g in needed_diff_globs)

    from cbts.coverage.selection.native_file_selector import extract_raw_diff_changed_lines

    def _verify_input_json_git_pair(
        b_sha: str, t_sha: str, hdr_msg: str, *, allow_shallow_verified: bool = False
    ) -> Optional[str]:
        if args.input_json is None:
            return None
        in_cf, in_df = (
            list(raw_data.get("changed_files") or ()),
            (raw_data.get("diffs") if isinstance(raw_data.get("diffs"), dict) else {}),
        )

        def _rec_pre(
            p_rel: str, d_txt: str
        ) -> Optional[tuple[str, frozenset[int], frozenset[int]]]:
            if not d_txt.strip():
                return ("", frozenset(), frozenset())
            fp = repo / p_rel
            if not fp.is_file():
                return ("__del__", frozenset(), frozenset()) if "+++ /dev/null" in d_txt else None
            r = extract_raw_diff_changed_lines(
                fp.read_text("utf-8", errors="surrogateescape"), d_txt
            )
            return (r[0], frozenset(r[1]), frozenset(r[2])) if r is not None else None

        for f_chk in in_cf:
            if f_chk in in_df and _rec_pre(f_chk, str(in_df.get(f_chk) or "")) is None:
                return (
                    f"{hdr_msg}|input JSON diff has malformed unified hunk coordinates for {f_chk}"
                )
        if not _git_commit_exists(repo, b_sha) and allow_shallow_verified:
            return None
        try:
            exp_files, exp_diffs = _collect_pair_files_and_diffs(repo, b_sha, t_sha)
        except subprocess.CalledProcessError:
            return f"{hdr_msg}|cannot verify input JSON diff against git base..head commits"
        exp_noren = _git_diff_name_only_no_renames(repo, b_sha, t_sha)
        exp_noren_set = exp_noren if exp_noren is not None else set(exp_files)
        if set(in_cf) not in (set(exp_files), exp_noren_set):
            return f"{hdr_msg}|input JSON diff does not match git base_commit..head_commit"
        use_noren = set(in_cf) == exp_noren_set and set(in_cf) != set(exp_files)
        for f in (fc for fc in in_cf if fc in in_df or _file_needs_diff(fc)):
            in_h = _rec_pre(f, str(in_df.get(f) or ""))
            exp_d = exp_diffs.get(f)
            if (
                not use_noren
                and exp_d is not None
                and in_h is not None
                and in_h == _rec_pre(f, str(exp_d))
            ):
                continue
            dp = subprocess.run(
                ["git", "-C", str(repo), "diff", "--no-renames", f"{b_sha}..{t_sha}", "--", f],
                capture_output=True,
                text=True,
                check=False,
            )
            if in_h is None or in_h != _rec_pre(f, dp.stdout if dp.returncode == 0 else ""):
                return f"{hdr_msg}|input JSON diff does not match git base_commit..head_commit"
        return None

    try:
        db_ctx = TouchDB.open(args.db)
    except Exception as e:
        return _refuse(f"{label_header} — unreadable coverage database:", str(e))
    with db_ctx as db:
        has_native_res = args.native_mode != "off" and any(not p.endswith(".py") for p in residual)
        if args.coverage_db_meta:
            meta, meta_err_load = _load_coverage_db_meta(args.coverage_db_meta)
            meta_head = meta.get("pr_head") if isinstance(meta, dict) else None
            meta_base = meta.get("base_commit") if isinstance(meta, dict) else None
            has_full_ci_binding = bool(
                isinstance(meta, dict)
                and not meta.get("replay")
                and base_sha
                and tip_sha
                and meta_head
                and meta_base
                and "checked_residual_files" in meta
            )
            if not has_full_ci_binding:
                label_header = (
                    "SIMULATION (candidate-list/policy simulation with incomplete or replay "
                    f"--coverage-db-meta, mode={args.native_mode}; not CI execution)"
                )
            eff_tip = tip_sha or (meta_head if isinstance(meta_head, str) and meta_head else None)
            eff_base = base_sha or (meta_base if isinstance(meta_base, str) and meta_base else None)
            if not eff_tip:
                return _refuse(
                    f"SIMULATION (mode={args.native_mode}) — verified tip commit required:",
                    "either input JSON head_commit or --coverage-db-meta pr_head is required to verify checkout AST",
                )
            if eff_base and eff_base == eff_tip:
                return _refuse(
                    f"commit {eff_tip[:12]} — inconsistent commit pair:",
                    "non-empty diff cannot have identical base_commit and head_commit",
                )
            if not tip_sha or not base_sha:
                label_header = (
                    f"SIMULATION (candidate-list/policy simulation with meta tip {eff_tip[:12]}, "
                    f"mode={args.native_mode}; not CI execution)"
                )
            if not _is_unmodified_tip_checkout(repo, eff_tip):
                return _refuse(
                    f"{label_header} — unmodified tip checkout required:",
                    f"repo-root {repo} is not a clean checkout of {eff_tip[:12]}",
                )
            if args.input_json is not None:
                if not eff_base:
                    return _refuse(
                        f"{label_header} — coverage selection REFUSES without compatibility evidence:",
                        "either input JSON base_commit or --coverage-db-meta base_commit is "
                        "required to verify input JSON diff",
                    )
                if mm_err := _verify_input_json_git_pair(
                    eff_base,
                    eff_tip,
                    f"{label_header} — coverage selection REFUSES without compatibility evidence:",
                    allow_shallow_verified=bool(
                        has_full_ci_binding
                        and isinstance(meta, dict)
                        and meta.get("patch_apply_status") == "clean"
                        and (meta.get("coverage_db_sha1") or meta.get("coverage_db_path"))
                    ),
                ):
                    h_p, r_p = mm_err.split("|", 1)
                    return _refuse(h_p, r_p)
            drift_files, gate_err, _ = verify_db_meta_and_drift(
                repo,
                args.db,
                db,
                meta,
                meta_err_load,
                has_meta_arg=True,
                residual_files=residual,
                has_native_res=has_native_res,
                input_base_commit=base_sha or (eff_base if tip_sha else None),
                input_head_commit=tip_sha,
                changed_files=list(raw_data.get("changed_files") or ()),
                require_clean_patch_status=True,
                native_mode=args.native_mode,
            )
            if gate_err is not None:
                return _refuse(
                    f"{label_header} — coverage selection REFUSES this change:", gate_err
                )
        else:
            embedded_rev = db.collection_commit()
            if args.sha is None and (not tip_sha or not base_sha):
                return _refuse(
                    f"{label_header} — coverage selection REFUSES without compatibility evidence:",
                    "input JSON without verified --coverage-db-meta requires both base_commit and head_commit",
                )
            if embedded_rev and base_sha and embedded_rev == base_sha:
                if mm_err := _verify_input_json_git_pair(
                    base_sha,
                    tip_sha,  # type: ignore[arg-type]
                    f"{label_header} — coverage selection REFUSES without compatibility evidence:",
                ):
                    h_p, r_p = mm_err.split("|", 1)
                    return _refuse(h_p, r_p)
                drift_files = set()
            elif has_native_res:
                return _refuse(
                    f"{label_header} — coverage selection REFUSES this change:",
                    "native_db_drift_conflict: database producing commit does not match base commit",
                )
            elif embedded_rev and base_sha and embedded_rev != base_sha:
                return _refuse(
                    f"{label_header} — coverage selection REFUSES without compatibility evidence:",
                    f"database commit {embedded_rev[:12]} != base {base_sha[:12]}; pass verified --coverage-db-meta",
                )
            else:
                return _refuse(
                    f"{label_header} — coverage selection REFUSES without compatibility evidence:",
                    "unstamped coverage database cannot verify base_commit; pass verified --coverage-db-meta",
                )

        tier_res, tier_note = apply_coverage_tier(
            pr,
            selector.pairs,
            selector.handled,
            stages,
            yaml_index,
            repo,
            db,
            no_data_policy=args.no_data_policy,
            native_mode=args.native_mode,
            drift_changed_files=drift_files,
        )
        if tier_res is None:
            return _refuse(f"{label_header} — coverage selection REFUSES this change:", tier_note)

    print(
        f"{label_header}\n  {tier_res.reason}\n"
        "  NOTE: Candidate-list/policy simulation only — an omission below is not proof of CI execution "
        "(shadow mode or stage fallback can run the baseline; compare original vs archived narrowed lists)."
    )
    target_stages = [stages[args.stage]] if args.stage else [stages[k] for k in sorted(stages)]
    rendered_blocks: set[tuple[str, int]] = set()
    for st in target_stages:
        if args.stage:
            tag = " [stage emptied in candidate]" if st.name in tier_res.dropped else ""
            print(f"\n=== Stage {st.name} (yaml_stem={st.yaml_stem}){tag} ===")
        for block in yaml_index.blocks:
            if block.yaml_stem != st.yaml_stem or not block_matches_stage(block, st):
                continue
            bkey = (block.yaml_stem, block.block_index)
            if not args.stage and bkey in rendered_blocks:
                continue
            rendered_blocks.add(bkey)
            rm_set = tier_res.removed.get(bkey, set())
            omitted = [e for e in block.tests if e in rm_set]
            kept = [e for e in block.tests if e not in rm_set]
            print(
                f"\n--- ({block.yaml_stem}, {block.block_index})  total={len(block.tests)}  "
                f"not_omitted={len(kept)}  candidate_omitted={len(omitted)} ---"
            )
            if args.show_kept:
                for raw_entry in kept:
                    verdict = tier_res.entry_reasons.get(
                        (block.yaml_stem, block.block_index, raw_entry), "not omitted"
                    )
                    print(f"  {(block.yaml_stem, block.block_index, raw_entry)!r} -> {verdict}")
            for raw_entry in omitted:
                verdict = tier_res.entry_reasons.get(
                    (block.yaml_stem, block.block_index, raw_entry), "safe"
                )
                print(
                    f"  {(block.yaml_stem, block.block_index, raw_entry)!r} -> "
                    f"candidate YAML omission (tier reason: {verdict})"
                )
            if not omitted and not args.show_kept:
                print("  (0 entries omitted; all entries in this block are not omitted)")
    return 0


if __name__ == "__main__":
    main()
