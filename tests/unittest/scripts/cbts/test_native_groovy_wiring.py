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
"""Behavioral and structural tests for Jenkins Groovy and Slurm CBTS native wiring."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import socket
import sqlite3
import subprocess
import sys
import tarfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

__extra_import_path__ = ["~/jenkins/scripts/cbts"]
from cbts.command.coverage.collection import native_build_graph as cbts_nbg_cli
from cbts.command.coverage.collection import pystart_report as cbts_pystart_report
from cbts.coverage.collection.compact_db import write_leaf_database
from cbts.coverage.collection.native_build_graph import NativeBuildGraph
from cbts.coverage.collection.native_runtime import NATIVE_PORTAL_SENTINEL, NATIVE_TOUCH_QUALNAME
from cbts.coverage.selection.native_file_selector import DEFAULT_NATIVE_MODE
from cbts.coverage.selection.touch_db import NATIVE_SCHEMA_VERSION

pytestmark = pytest.mark.cpu_only

_AMBIENT_CBTS_ENV_KEYS = (
    "CBTS_EXTERNAL_WHEEL",
    "CBTS_EXPECTED_COMMIT",
    "CBTS_BUILD_COMMIT",
    "CBTS_REQUIRE_NATIVE_PROBES",
    "CBTS_NATIVE_SPOOL_DIR",
    "CBTS_NATIVE_SPOOL_ZERO_HIT",
    "CBTS_SPAWN_TOKEN",
    "CBTS_TORCH_DISPATCH_SO",
    "CBTS_COVERAGE_CONFIG",
    "CBTS_STAGE",
    "CBTS_NATIVE_MODE",
    "GIT_COMMIT",
    "gitlabCommit",
)


def _resolve_cbts_repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here.parent, *here.parents):
        if (candidate / "jenkins/L0_MergeRequest.groovy").is_file():
            return candidate
    raise RuntimeError(f"Could not locate repository root from {here}")


@pytest.fixture(autouse=True)
def _enable_sqlite_uri_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in _AMBIENT_CBTS_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    orig_connect = sqlite3.connect
    monkeypatch.setattr(
        sqlite3,
        "connect",
        lambda db, *a, **kw: orig_connect(str(db), *a, **{**{"uri": True}, **kw}),
    )


def _extract_balanced_braces_from(groovy_text: str, open_brace_idx: int) -> str:
    assert groovy_text[open_brace_idx] == "{"
    start, depth, i, n = open_brace_idx + 1, 1, open_brace_idx + 1, len(groovy_text)
    while i < n and depth > 0:
        if groovy_text.startswith("//", i):
            nl = groovy_text.find("\n", i)
            i = n if nl == -1 else nl + 1
        elif groovy_text.startswith("/*", i):
            end = groovy_text.find("*/", i + 2)
            i = n if end == -1 else end + 2
        elif groovy_text.startswith(("'''", '"""'), i):
            q = groovy_text[i : i + 3]
            end = groovy_text.find(q, i + 3)
            i = n if end == -1 else end + 3
        elif groovy_text[i] in ("'", '"'):
            q, i = groovy_text[i], i + 1
            while i < n:
                if groovy_text[i] == "\\":
                    i += 2
                elif groovy_text[i] == q:
                    i += 1
                    break
                else:
                    i += 1
        elif groovy_text[i] == "/" and groovy_text[:i].rstrip().endswith(("==~", "=~")):
            i += 1
            while i < n and groovy_text[i] != "\n":
                if groovy_text[i] == "\\":
                    i += 2
                elif groovy_text[i] == "/":
                    i += 1
                    break
                else:
                    i += 1
        else:
            if groovy_text[i] == "{":
                depth += 1
            elif groovy_text[i] == "}":
                depth -= 1
                if depth == 0:
                    return groovy_text[start:i]
            i += 1
    raise AssertionError("Unbalanced braces in Groovy snippet")


def _extract_groovy_function_body(groovy_text: str, func_name: str) -> str:
    m = re.search(rf"\bdef\s+{re.escape(func_name)}\s*\([^)]*\)\s*\{{", groovy_text)
    assert m is not None, f"Function {func_name!r} not found in Groovy source"
    return _extract_balanced_braces_from(groovy_text, m.end() - 1)


def _extract_groovy_block_body(groovy_text: str, header_pattern: str) -> str:
    m = re.search(header_pattern, groovy_text)
    assert m is not None, f"Block pattern {header_pattern!r} not found"
    return _extract_balanced_braces_from(groovy_text, m.end() - 1)


def _groovy_bool_body_to_python_fn(fn_header: str, expr: str) -> str:
    collapsed = re.sub(
        r"\bif\s*\((.*?)\)\s*\{",
        lambda m: "if (" + " ".join(ln.strip() for ln in m.group(1).splitlines()) + ") {",
        expr,
        flags=re.DOTALL,
    )
    py_lines, ind = [fn_header], 1
    for raw in collapsed.splitlines():
        s = raw.strip()
        while s.startswith("}"):
            ind = max(1, ind - 1)
            s = s[1:].strip()
        if not s:
            continue
        if s.endswith("{"):
            s = s[:-1].strip()
            if s.startswith("if "):
                py_lines.append("    " * ind + f"if {s[2:].strip()}:")
            ind += 1
        else:
            py_lines.append("    " * ind + (s[4:].strip() if s.startswith("def ") else s))
    return "\n".join(py_lines)


def _groovy_bool_ops(expr: str) -> str:
    expr = expr.replace("&&", " and ").replace("||", " or ")
    expr = re.sub(r"!\s*\(", "not (", expr)
    expr = re.sub(r"!([A-Za-z_])", r"not \1", expr)
    expr = re.sub(r'(?<!")\btrue\b(?!")', "True", expr)
    return re.sub(r'(?<!")\bfalse\b(?!")', "False", expr)


def _groovy_assignment_rhs_list(groovy_text: str, lhs_pattern: str) -> list[str]:
    return [
        re.sub(r"//.*", "", rhs).strip()
        for rhs in re.findall(rf"^\s*{lhs_pattern}\s*=\s*(?!=)(.+?)\s*$", groovy_text, re.M)
    ]


def _groovy_method_visible_names(groovy_text: str) -> set[str]:
    """Collect names visible inside Groovy `def` methods (`@Field` + untyped script bindings)."""
    visible = {
        "env",
        "params",
        "currentBuild",
        "this",
        "true",
        "false",
        "null",
        "trtllm_utils",
        "sh",
        "echo",
        "error",
        "pwd",
        "fileExists",
        "readFile",
        "writeFile",
        "readJSON",
        "withEnv",
        "withCredentials",
        "stage",
        "timeout",
        "catchError",
        "rtUpload",
        "rtServer",
        "container",
        "UUID",
        "System",
        "Math",
        "InterruptedException",
        "Exception",
        "Throwable",
        "FlowInterruptedException",
        "String",
        "Map",
        "List",
        "Set",
        "boolean",
        "int",
        "long",
    }
    depth = 0
    pending_field = False
    for raw_line in groovy_text.splitlines():
        code = re.sub(r"(?<!:)//.*", "", raw_line).strip()
        if not code:
            continue
        if code == "@Field":
            pending_field = True
            continue
        if pending_field or code.startswith("@Field "):
            decl = code[len("@Field") :].strip() if code.startswith("@Field ") else code
            m_af = re.match(
                r"^(?:def|[A-Za-z_][A-Za-z0-9_<>?,]*)\s+([A-Za-z_][A-Za-z0-9_]*)\b", decl
            )
            if m_af:
                visible.add(m_af.group(1))
            pending_field = False
        elif depth == 0:
            m_fn = re.match(r"^def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", code)
            if m_fn:
                visible.add(m_fn.group(1))
            else:
                m_bind = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?!=)", code)
                if m_bind:
                    visible.add(m_bind.group(1))
        if "'''" not in code and '"""' not in code:
            scrub = re.sub(r"'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\"", "", code)
            scrub = re.sub(r"==?~\s*/(?:\\.|[^/\n])+/", "", scrub)
            depth = max(0, depth + scrub.count("{") - scrub.count("}"))
    return visible


def _assert_groovy_method_scope(groovy_text: str, func_name: str) -> None:
    m = re.search(rf"\bdef\s+{re.escape(func_name)}\s*\(([^)]*)\)\s*\{{", groovy_text)
    assert m is not None, f"Function {func_name!r} not found"
    raw_params = m.group(1)
    params: set[str] = set()
    for part in raw_params.split(","):
        lhs = part.split("=", 1)[0].strip()
        if lhs:
            params.add(lhs.split()[-1])
    body = _extract_balanced_braces_from(groovy_text, m.end() - 1)
    cleaned = re.sub(r"//[^\n]*", "", body)
    cleaned = re.sub(r"/\*.*?\*/", "", cleaned, flags=re.DOTALL)
    cleaned = re.sub(r"'''.*?'''", "''", cleaned, flags=re.DOTALL)
    cleaned = re.sub(r"'[^'\n]*'", "''", cleaned)
    cleaned = re.sub(r"==~\s*/[^/\n]+/", "==~ ''", cleaned)
    cleaned = re.sub(r"\(\s*/(?:\\.|[^/\n])+/", "( ''", cleaned)

    def _keep_gstring_interps(match: re.Match[str]) -> str:
        s = match.group(0)
        interps = re.findall(r"\$\{([^}]+)\}|\$([A-Za-z_][A-Za-z0-9_]*)", s)
        return " ".join(a or b for a, b in interps)

    cleaned = re.sub(r'""".*?"""', _keep_gstring_interps, cleaned, flags=re.DOTALL)
    cleaned = re.sub(r'"(?:\\.|[^"\\\n])*"', _keep_gstring_interps, cleaned)

    local_vars = set(
        re.findall(
            r"\b(?:def|boolean|int|long|String|Map|List)\s+([A-Za-z_][A-Za-z0-9_]*)\b", cleaned
        )
    )
    local_vars.update(re.findall(r"\bcatch\s*\([^)]*\s+([A-Za-z_][A-Za-z0-9_]*)\s*\)", cleaned))
    local_vars.update(re.findall(r"\bfor\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s+in\b", cleaned))
    for cl_params in re.findall(r"\{\s*([A-Za-z0-9_,\s]+?)\s*->", cleaned):
        for cp in cl_params.split(","):
            tok = cp.strip().split()[-1]
            if tok:
                local_vars.add(tok)
    local_vars.add("it")
    cleaned = re.sub(r"(?:\?\.|\.)[A-Za-z_][A-Za-z0-9_]*", "", cleaned)
    cleaned = re.sub(r"\b[A-Za-z_][A-Za-z0-9_]*\s*:", "", cleaned)
    keywords = {
        "if",
        "else",
        "for",
        "in",
        "while",
        "return",
        "try",
        "catch",
        "finally",
        "throw",
        "continue",
        "break",
        "as",
        "def",
        "instanceof",
        "new",
    }
    allowed = _groovy_method_visible_names(groovy_text) | params | local_vars | keywords
    ident_tokens = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", cleaned))
    illegal = sorted(ident_tokens - allowed)
    assert not illegal, (
        f"Groovy method {func_name!r} references script-local or undeclared identifiers: {illegal}"
    )


def _eval_mr_collection_eligible(
    mr_groovy: str,
    *,
    enable_cbts_coverage: bool = True,
    job_name: str = "LLM/main/L0_PostMerge",
    gen_post_merge_builds_only: bool = False,
    param_gen_builds_only: Any = None,
    run_mode: str = "full",
    x86_test_choice: str = "normal",
    sbsa_test_choice: str = "normal",
    test_filter: dict[str, Any] | None = None,
) -> bool:
    _assert_groovy_method_scope(mr_groovy, "isCbtsCoverageCollectionEligible")
    body = _extract_groovy_function_body(mr_groovy, "isCbtsCoverageCollectionEligible")
    tf = dict(test_filter or {})
    py_expr = re.sub(r"//[^\n]*", "", body).replace(
        "params.genPostMergeBuildsOnly?.toString()?.toBoolean() ?: false",
        "_to_bool(param_gen_builds_only)",
    )
    py_expr = re.sub(
        r'testFilter\[\((TEST_STAGE_LIST|EXTRA_STAGE_LIST)\)\]\?\.contains\("([^"]+)"\)\s*\?:\s*false',
        r'("\2" in (tf.get(\1) or []))',
        py_expr,
    )
    py_expr = re.sub(r"testFilter\[([A-Z_]+)\]\s*\?:\s*false", r"bool(tf.get(\1, False))", py_expr)
    py_expr = re.sub(
        r"env\.JOB_NAME\s*==~\s*/([^/]+)/", r"bool(re.fullmatch(r'\1', job_name or ''))", py_expr
    )
    visible = _groovy_method_visible_names(mr_groovy)
    candidate_bindings: dict[str, Any] = {
        "ENABLE_CBTS_COVERAGE": enable_cbts_coverage,
        "GEN_POST_MERGE_BUILDS_ONLY": gen_post_merge_builds_only,
        "runMode": run_mode,
        "X86_TEST_CHOICE": x86_test_choice,
        "SBSA_TEST_CHOICE": sbsa_test_choice,
        "STAGE_CHOICE_SKIP": "skip",
        "INFRA_DRY_RUN": "infra_dry_run",
        "ENABLE_SKIP_TEST": "enable_skip_test",
        "TEST_STAGE_LIST": "test_stage_list",
        "EXTRA_STAGE_LIST": "extra_stage_list",
    }
    ns: dict[str, Any] = {
        "re": re,
        "_to_bool": lambda v: str(v).strip().lower() == "true" if v is not None else False,
        "job_name": job_name,
        "param_gen_builds_only": param_gen_builds_only,
        "tf": tf,
        **{k: v for k, v in candidate_bindings.items() if k in visible},
    }
    exec(_groovy_bool_body_to_python_fn("def _fn():", _groovy_bool_ops(py_expr)), ns)
    return bool(ns["_fn"]())


def _eval_build_extraction_and_sidecars(
    build_groovy: str,
    *,
    tar_name: str,
    job_name: str = "LLM/main/Build-x86_64",
    upload_path: str | None = None,
    parent_global_vars: dict[str, Any] | None = None,
    artifacts_map: dict[str, Any] | None = None,
    existing_files: set[str] | None = None,
) -> tuple[bool, str, dict[str, str]]:
    if upload_path is None:
        upload_path = f"sw-tensorrt-generic/llm-artifacts/{job_name}/42"
    gv_block = re.search(r"def\s+globalVars\s*=\s*\[(.*?)\n\]", build_groovy, re.DOTALL)
    assert (
        gv_block is not None
        and "(JOB_TYPE): null" in gv_block.group(1)
        and "(CBTS_COVERAGE_COLLECTION): false" in gv_block.group(1)
    )
    merged_gv: dict[str, Any] = {"job_type": None, "cbts_coverage_collection": False}
    for k, v in (parent_global_vars or {}).items():
        if k in merged_gv:
            merged_gv[k] = v

    arch_lines = ["def _arch_fn(tarName):"]
    for raw in _extract_groovy_function_body(build_groovy, "cbtsGraphArchForTar").splitlines():
        if s := re.sub(r"//.*", "", raw).strip().rstrip("}").strip():
            if s.startswith("if "):
                arch_lines.append(f"    if {s[2:].rstrip('{').strip()}:")
            elif s.startswith("return "):
                arch_lines.append(f"        {s}" if arch_lines[-1].endswith(":") else f"    {s}")
    ns_arch: dict[str, Any] = {}
    exec("\n".join(arch_lines), ns_arch)
    cbts_graph_arch: str = ns_arch["_arch_fn"](tar_name)

    _assert_groovy_method_scope(build_groovy, "isCbtsBuildCollectionEnabled")
    gate_expr = re.sub(
        r"//[^\n]*", "", _extract_groovy_function_body(build_groovy, "isCbtsBuildCollectionEnabled")
    )
    gate_expr = (
        gate_expr.replace(
            'mergedGlobalVars[CBTS_COVERAGE_COLLECTION]?.toString() != "true"',
            '(None if mergedGlobalVars.get("cbts_coverage_collection") is None '
            'else str(mergedGlobalVars.get("cbts_coverage_collection")).lower() '
            'if isinstance(mergedGlobalVars.get("cbts_coverage_collection"), bool) '
            'else str(mergedGlobalVars.get("cbts_coverage_collection"))) != "true"',
        )
        .replace(
            'mergedGlobalVars[JOB_TYPE]?.toString()?.trim() ?: ""',
            '(str(mergedGlobalVars.get("job_type") or "").strip())',
        )
        .replace(
            'parentJobType.contains("GenPostMergeBuilds")',
            '("GenPostMergeBuilds" in parentJobType)',
        )
    )
    gate_expr = re.sub(
        r"\(parentJobType\s*==~\s*/([^/]+)/\)\s*as\s*boolean",
        r"bool(re.fullmatch(r'\1', parentJobType))",
        gate_expr,
    )

    ns_gate: dict[str, Any] = {
        "re": re,
        "JOB_NAME": job_name,
        "UPLOAD_PATH": upload_path,
        "ARTIFACT_PATH": upload_path,
    }
    exec(
        _groovy_bool_body_to_python_fn(
            "def _gate_fn(mergedGlobalVars):", _groovy_bool_ops(gate_expr)
        ),
        ns_gate,
    )
    rhs_list = _groovy_assignment_rhs_list(
        build_groovy, r"(?:boolean\s+|def\s+)?CBTS_COLLECTION_ENABLED"
    )
    assert rhs_list == ["false", "isCbtsBuildCollectionEnabled(globalVars)"]
    collection_enabled = False
    for raw_rhs in rhs_list:
        collection_enabled = bool(
            eval(
                _groovy_bool_ops(raw_rhs),
                {
                    "isCbtsBuildCollectionEnabled": ns_gate["_gate_fn"],
                    "globalVars": merged_gv,
                },
            )
        )

    run_body = _extract_groovy_function_body(build_groovy, "runLLMBuild")
    m_bolt = re.search(r"def\s+cbtsBoltReplaced\s*=\s*(.*?)(?=\n\s*if\s*\()", run_body, re.DOTALL)
    assert m_bolt is not None
    bolt_expr = _groovy_bool_ops(re.sub(r"//[^\n]*", "", m_bolt.group(1)))
    bolt_expr = (
        bolt_expr.replace(
            'artifacts.containsKey("bolted-${tarName}")', '(f"bolted-{tarName}" in artifacts)'
        )
        .replace('fileExists("unbolted-${tarName}")', 'fileExists(f"unbolted-{tarName}")')
        .replace("null", "None")
    )
    art_obj = {} if artifacts_map is None else dict(artifacts_map)
    ex_files = set() if existing_files is None else set(existing_files)
    bolt_replaced = bool(
        eval(
            " ".join(bolt_expr.split()),
            {
                "artifacts": art_obj,
                "tarName": tar_name,
                "fileExists": lambda p: p in ex_files,
            },
        )
    )
    m_ext = re.search(
        r"if\s*\(([^)\n]*cbtsGraphArch[^)\n]*)\)\s*\{\s*\n\s*def\s+cbtsGraphOut", run_body
    )
    assert m_ext is not None
    ext_cond = _groovy_bool_ops(m_ext.group(1))
    would_extract = bool(
        eval(
            ext_cond,
            {
                "cbtsGraphArch": cbts_graph_arch,
                "CBTS_COLLECTION_ENABLED": collection_enabled,
                "BOLT_CONSUME_ENABLED": True,
                "cbtsBoltReplaced": bolt_replaced,
                "UPLOAD_PATH": upload_path,
                "ARTIFACT_PATH": upload_path,
            },
        )
    )
    sc_body = _extract_groovy_function_body(build_groovy, "cbtsSidecarArtifactsForBuild")
    assert "if (!CBTS_COLLECTION_ENABLED || !artifacts)" in sc_body
    assert "cbtsGraphArchForTar(entry.key.toString())" in sc_body
    sidecars: dict[str, str] = {}
    if collection_enabled and tar_name:
        for k_tar in {tar_name: tar_name}:
            if g_arch := ns_arch["_arch_fn"](k_tar):
                sidecars[f"cbts-coverage/native_build_graph_{g_arch}.json.gz"] = (
                    f"cbts_native_build_graph_{g_arch}.json.gz"
                )
    return would_extract, cbts_graph_arch, sidecars


def _eval_parse_commit_from_build_info(build_groovy: str, text: str) -> str:
    body = _extract_groovy_function_body(build_groovy, "parseCommitFromBuildInfoText")
    assert 'key == "commit"' in body and "rawLine.indexOf('=')" in body
    for raw_line in (text or "").splitlines():
        if (eq_idx := raw_line.find("=")) > 0:
            key, val = raw_line[:eq_idx].strip(), raw_line[eq_idx + 1 :].strip()
            if key == "commit" and val:
                return val
    return ""


def _eval_is_cbts_stage(
    test_groovy: str,
    stage_name: str,
    *,
    cbts_coverage: bool = True,
    excluded_stages: set[str] | None = None,
) -> bool:
    expr = re.sub(r"//[^\n]*", "", _extract_groovy_function_body(test_groovy, "isCbtsStage"))
    expr = expr.replace("testFilter[(CBTS_COVERAGE)] ?: false", "cbts_coverage")
    expr = re.sub(r'stageName\.contains\("([^"]+)"\)', r'("\1" in stageName)', expr)
    expr = expr.replace(
        "!CBTS_EXCLUDE_STAGES.contains(stageName)", "(stageName not in CBTS_EXCLUDE_STAGES)"
    )
    ns: dict[str, Any] = {
        "cbts_coverage": cbts_coverage,
        "CBTS_EXCLUDE_STAGES": set(excluded_stages or ()),
    }
    exec(_groovy_bool_body_to_python_fn("def _stage_fn(stageName):", _groovy_bool_ops(expr)), ns)
    return bool(ns["_stage_fn"](stage_name))


def test_groovy_collection_and_build_extraction_decisions() -> None:
    """Verify , and collection and extraction decisions."""
    repo_root = _resolve_cbts_repo_root()
    mr_groovy = (repo_root / "jenkins/L0_MergeRequest.groovy").read_text("utf-8")
    build_groovy = (repo_root / "jenkins/Build.groovy").read_text("utf-8")
    test_groovy = (repo_root / "jenkins/L0_Test.groovy").read_text("utf-8")

    mr_visible = _groovy_method_visible_names(mr_groovy)
    build_visible = _groovy_method_visible_names(build_groovy)
    assert "isReleaseCheckMode" not in mr_visible
    assert "globalVars" not in mr_visible and "testFilter" not in mr_visible
    assert "globalVars" not in build_visible
    for fn_nm in (
        "isCbtsCoverageCollectionEligible",
        "fetchNativeBuildGraphs",
        "extractCbtsCoverageInputs",
    ):
        _assert_groovy_method_scope(mr_groovy, fn_nm)
    for fn_nm in (
        "cbtsGraphArchForTar",
        "isCbtsBuildCollectionEnabled",
        "parseCommitFromBuildInfoText",
        "verifyCachedBuildCommitMatches",
        "cbtsSidecarArtifactsForBuild",
        "uploadCbtsSidecarArtifacts",
    ):
        _assert_groovy_method_scope(build_groovy, fn_nm)
    for fn_nm in ("isCbtsStage", "computeFatSqshPath"):
        _assert_groovy_method_scope(test_groovy, fn_nm)

    mutated_mr = mr_groovy.replace('(runMode == "release_check") ||', "isReleaseCheckMode ||", 1)
    with pytest.raises(AssertionError, match="isReleaseCheckMode"):
        _eval_mr_collection_eligible(mutated_mr)

    assert _eval_mr_collection_eligible(
        mr_groovy, enable_cbts_coverage=True, job_name="LLM/main/L0_PostMerge"
    )
    for kw in (
        {"enable_cbts_coverage": False, "job_name": "LLM/main/L0_PostMerge"},
        {"job_name": "LLM/main/L0_MergeRequestPR", "test_filter": {"post_merge": True}},
        {"job_name": "LLM/main/L0_GenPostMergeBuilds", "gen_post_merge_builds_only": True},
        {"param_gen_builds_only": "true"},
        {"job_name": "LLM/main/L0_PostMerge_BuildDockerImageSanityTest"},
        {"run_mode": "release_check"},
        {"run_mode": "nightly_release"},
        {"x86_test_choice": "skip", "sbsa_test_choice": "skip"},
        {"test_filter": {"test_stage_list": ["Build-Docker-Images"]}},
    ):
        assert not _eval_mr_collection_eligible(mr_groovy, **kw), kw

    collect_body = _extract_groovy_function_body(mr_groovy, "collectTestResults")
    assert "readRunTestResults(reader, helper, TEST_RESULT_ARCHIVE_ERE)" in collect_body
    assert "junit(testResults: '**/results*.xml'" in collect_body

    pm_dest = "sw-tensorrt-generic/llm-artifacts/LLM/main/L0_PostMerge/91595"
    pre_dest = "sw-tensorrt-generic/llm-artifacts/LLM/main/L0_MergeRequestPR/91595"
    neutral_dest = "sw-tensorrt-generic/llm-artifacts/LLM/main/Build-x86_64/42"

    ext_pre_pm, _, side_pre = _eval_build_extraction_and_sidecars(
        build_groovy,
        tar_name="TensorRT-LLM.tar.gz",
        upload_path=pm_dest,
        parent_global_vars={"job_type": "L0_MergeRequestPR", "cbts_coverage_collection": "true"},
    )
    assert not ext_pre_pm and side_pre == {}
    assert not _eval_build_extraction_and_sidecars(
        build_groovy,
        tar_name="TensorRT-LLM.tar.gz",
        job_name="LLM/main/L0_MergeRequestPR",
        upload_path=pre_dest,
        parent_global_vars={"job_type": "L0_MergeRequestPR", "cbts_coverage_collection": "true"},
    )[0]
    assert not _eval_build_extraction_and_sidecars(
        build_groovy,
        tar_name="TensorRT-LLM.tar.gz",
        upload_path=pre_dest,
        parent_global_vars={"job_type": "L0_PostMerge", "cbts_coverage_collection": "false"},
    )[0]

    ext_pm_x86, arch_x86, side_x86 = _eval_build_extraction_and_sidecars(
        build_groovy,
        tar_name="TensorRT-LLM.tar.gz",
        upload_path=neutral_dest,
        parent_global_vars={"job_type": "L0_PostMerge", "cbts_coverage_collection": "true"},
    )
    assert ext_pm_x86 and arch_x86 == "x86_64"
    assert side_x86 == {
        "cbts-coverage/native_build_graph_x86_64.json.gz": "cbts_native_build_graph_x86_64.json.gz"
    }

    ext_pm_arm, arch_arm, side_arm = _eval_build_extraction_and_sidecars(
        build_groovy,
        tar_name="TensorRT-LLM-GH200.tar.gz",
        upload_path=pm_dest,
        parent_global_vars={"job_type": "L0_PostMerge", "cbts_coverage_collection": "true"},
    )
    assert ext_pm_arm and arch_arm == "aarch64"
    assert side_arm == {
        "cbts-coverage/native_build_graph_aarch64.json.gz": "cbts_native_build_graph_aarch64.json.gz"
    }
    assert not _eval_build_extraction_and_sidecars(
        build_groovy,
        tar_name="TensorRT-LLM-GH200.tar.gz",
        upload_path=pm_dest,
        parent_global_vars={"job_type": "L0_PostMerge", "cbts_coverage_collection": "true"},
        artifacts_map={
            "bolted-TensorRT-LLM-GH200.tar.gz": {"path": "bolted-TensorRT-LLM-GH200.tar.gz"}
        },
    )[0]
    assert not _eval_build_extraction_and_sidecars(
        build_groovy,
        tar_name="TensorRT-LLM.tar.gz",
        upload_path=pm_dest,
        parent_global_vars={"job_type": "L0_PostMerge", "cbts_coverage_collection": "true"},
        existing_files={"unbolted-TensorRT-LLM.tar.gz"},
    )[0]

    for noncanon_tar in (
        "single-device-TensorRT-LLM.tar.gz",
        "llvm-TensorRT-LLM.tar.gz",
        "llvm-TensorRT-LLM-GH200.tar.gz",
    ):
        assert _eval_build_extraction_and_sidecars(
            build_groovy,
            tar_name=noncanon_tar,
            upload_path=pm_dest,
            parent_global_vars={"job_type": "L0_PostMerge", "cbts_coverage_collection": "true"},
        ) == (False, "", {})

    assert _eval_build_extraction_and_sidecars(
        build_groovy, tar_name="TensorRT-LLM.tar.gz", upload_path=pm_dest, parent_global_vars=None
    )[::2] == (False, {})
    for disabled_gv in (
        {"job_type": "L0_GenPostMergeBuilds", "cbts_coverage_collection": "true"},
        {"job_type": "L0_PostMerge", "cbts_coverage_collection": "false"},
    ):
        assert not _eval_build_extraction_and_sidecars(
            build_groovy,
            tar_name="TensorRT-LLM.tar.gz",
            upload_path=pm_dest,
            parent_global_vars=disabled_gv,
        )[0]

    assert _eval_is_cbts_stage(test_groovy, "DGX_H100-PyTorch-1", cbts_coverage=True)
    assert _eval_is_cbts_stage(test_groovy, "GH200-PyTorch-1", cbts_coverage=True)
    assert not _eval_is_cbts_stage(test_groovy, "DGX_H100-PyTorch-1", cbts_coverage=False)
    for excluded_stage in (
        "A10-PackageSanityCheck-ubuntu24",
        "NGC-Devel-Image-amd64-Sanity-Test",
        "A10-PyTorch-single-device-1",
        "A10-PyTorch-llvm-1",
        "DGX_H100-PerfSanity-1",
        "DGX_H100-PyTorch-Ray-1",
        "DGX_H100-CPP-1",
        "GB200-2_Nodes-PyTorch-1",
    ):
        assert not _eval_is_cbts_stage(test_groovy, excluded_stage, cbts_coverage=True), (
            excluded_stage
        )


def test_build_groovy_cached_wheel_commit_check_and_sidecar_upload(tmp_path: Path) -> None:
    """Verify standalone sidecar upload and `build_info.txt` commit check on wheel reuse."""
    build_groovy = (_resolve_cbts_repo_root() / "jenkins/Build.groovy").read_text("utf-8")
    sha_ok, sha_stale = "a1b2c3d4" * 5, "f0e1d2c3" * 5
    assert (
        _eval_parse_commit_from_build_info(
            build_groovy, f"commit={sha_ok}\nbranch=main\ndate=2026-12-16\n"
        )
        == sha_ok
    )
    assert _eval_parse_commit_from_build_info(build_groovy, "branch=main\ndate=now\n") == ""
    assert _eval_parse_commit_from_build_info(build_groovy, "") == ""

    build_or_cache = _extract_groovy_function_body(build_groovy, "buildOrCache")
    assert (
        'stage("Upload")' in build_or_cache and "uploadPackagedBuilds(artifacts)" in build_or_cache
    )
    assert "uploadCbtsSidecarArtifacts(cbtsSidecarArtifactsForBuild(artifacts))" in build_or_cache
    assert "fileExists(" not in build_or_cache
    sidecar_upload_body = _extract_groovy_function_body(build_groovy, "uploadCbtsSidecarArtifacts")
    assert "fileExists(" in sidecar_upload_body
    assert "catch (InterruptedException e)" in sidecar_upload_body
    assert "catch (Throwable t)" in sidecar_upload_body
    assert "WARNING: CBTS native build graph upload failed (non-fatal)" in sidecar_upload_body
    run_llm_build = _extract_groovy_function_body(build_groovy, "runLLMBuild")
    assert '"\\$rc" -eq 130' in run_llm_build and '"\\$rc" -eq 143' in run_llm_build
    assert '--commit "\\$cbtsCommit"' in run_llm_build

    verify_body = _extract_groovy_function_body(build_groovy, "verifyCachedBuildCommitMatches")
    assert verify_body.index("try {") < verify_body.index("pwd(tmp: true)")
    finally_part = verify_body.split("finally {", 1)[1]
    assert (
        "catch (InterruptedException e)" in finally_part and "catch (Throwable t)" in finally_part
    )
    m_curl = re.search(r"script:\s*'''(.*?)'''", verify_body, re.DOTALL)
    assert m_curl is not None
    curl_script = m_curl.group(1)
    art_req_body = _extract_groovy_function_body(build_groovy, "artifactoryRequestStatus")
    m_art_req = re.search(r"script:\s*'''(.*?)'''", art_req_body, re.DOTALL)
    assert m_art_req is not None
    art_req_script = m_art_req.group(1)
    copy_cached_body = _extract_groovy_function_body(build_groovy, "copyCachedArtifacts")
    assert (
        "verifyCachedBuildCommitMatches(cleanReusePath, env.gitlabCommit, netrcPath)"
        in copy_cached_body
    )
    assert 'unboltedStatus != "404"' in copy_cached_body

    state: dict[str, Any] = {
        "wheel_head_status": 200,
        "unbolted_head_status": 404,
        "build_info_status": 200,
        "build_info_body": f"commit={sha_ok}\nbranch=main\n",
        "sidecar_head_status": 200,
        "copy_calls": [],
        "head_calls": [],
    }
    expected_auth = "Basic " + base64.b64encode(b"ci-pub:secret-token").decode("ascii")

    class _ArtifactoryHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _auth_ok(self) -> bool:
            if self.headers.get("Authorization") == expected_auth:
                return True
            self.send_response(401)
            self.end_headers()
            return False

        def do_GET(self) -> None:
            if not self._auth_ok():
                return
            if self.path.endswith("/build_info.txt"):
                st = int(state["build_info_status"])
                body = state["build_info_body"].encode("utf-8") if st == 200 else b""
                self.send_response(st)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if body:
                    self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def do_HEAD(self) -> None:
            state["head_calls"].append(self.path)
            if self._auth_ok():
                if self.path.endswith("/TensorRT-LLM.tar.gz") and "/unbolted-" not in self.path:
                    self.send_response(int(state["wheel_head_status"]))
                elif "/unbolted-" in self.path:
                    self.send_response(int(state["unbolted_head_status"]))
                else:
                    self.send_response(int(state["sidecar_head_status"]))
                self.end_headers()

        def do_POST(self) -> None:
            state["copy_calls"].append(self.path)
            if self._auth_ok():
                self.send_response(200)
                self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), _ArtifactoryHandler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        netrc = tmp_path / "netrc"
        netrc.write_text("machine 127.0.0.1 login ci-pub password secret-token\n", encoding="utf-8")
        os.chmod(netrc, 0o600)
        base_url = f"http://127.0.0.1:{port}"
        wheel_copy_path = (
            "/api/copy/repo/reuse/TensorRT-LLM.tar.gz?to=/repo/new/TensorRT-LLM.tar.gz"
        )
        sidecar_copy_path = (
            "/api/copy/repo/reuse/cbts-coverage/native_build_graph_x86_64.json.gz"
            "?to=/repo/new/cbts-coverage/native_build_graph_x86_64.json.gz"
        )

        def _art_status(method: str, url: str) -> str:
            return subprocess.run(
                ["bash", "-c", art_req_script],
                env={
                    **os.environ,
                    "ARTIFACTORY_REQUEST_METHOD": method,
                    "ARTIFACTORY_REQUEST_URL": url,
                    "ARTIFACTORY_REQUEST_NETRC": str(netrc),
                    "no_proxy": "127.0.0.1,localhost",
                    "NO_PROXY": "127.0.0.1,localhost",
                },
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()

        v_body = _extract_groovy_function_body(build_groovy, "verifyCachedBuildCommitMatches")
        c_body = _extract_groovy_function_body(build_groovy, "copyCachedArtifacts")
        assert "parseCommitFromBuildInfoText(readFile(file: buildInfoTmp))" in v_body
        assert (
            "verifyCachedBuildCommitMatches(cleanReusePath, env.gitlabCommit, netrcPath)" in c_body
        )
        assert 'unboltedStatus != "404"' in c_body and "reused = true" in c_body

        def _eval_verify_cached_commit(
            reuse_path: str,
            expected_commit: str,
            netrc_path: str,
            *,
            simulate_pwd_error: bool = False,
        ) -> bool:
            m_ok = re.search(
                r'if\s*\(\s*status\s*==\s*"([0-9]+)"\s*&&\s*fileExists\(buildInfoTmp\)\s*\)', v_body
            )
            assert m_ok is not None and "!cachedCommit.equalsIgnoreCase(expected)" in v_body
            expected = (expected_commit or "").strip()
            clean_reuse = re.sub(r"/+$", "", str(reuse_path or ""))
            if not expected or not clean_reuse:
                return False
            binfo_tmp: Path | None = None
            try:
                if simulate_pwd_error:
                    raise OSError("transient workspace tmp failure")
                binfo_tmp = tmp_path / "cached_build_info.txt"
                status = subprocess.run(
                    ["bash", "-c", curl_script],
                    env={
                        **os.environ,
                        "ARTIFACTORY_REQUEST_URL": f"{base_url}/llm-artifacts/{clean_reuse}/build_info.txt",
                        "ARTIFACTORY_REQUEST_NETRC": netrc_path,
                        "ARTIFACTORY_BUILD_INFO_FILE": str(binfo_tmp),
                        "no_proxy": "127.0.0.1,localhost",
                        "NO_PROXY": "127.0.0.1,localhost",
                    },
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout.strip()
                if status == m_ok.group(1) and binfo_tmp.is_file():
                    cached_commit = _eval_parse_commit_from_build_info(
                        build_groovy, binfo_tmp.read_text("utf-8")
                    )
                    return bool(cached_commit) and cached_commit.lower() == expected.lower()
                return False
            except OSError:
                return False
            finally:
                if binfo_tmp is not None:
                    binfo_tmp.unlink(missing_ok=True)

        def _run_copy_cached_artifacts(
            expected_commit: str, *, simulate_pwd_error: bool = False
        ) -> tuple[bool, list[str], list[str]]:
            state["copy_calls"].clear()
            state["head_calls"].clear()
            m_ub = re.search(r'unboltedStatus\s*!=\s*"([0-9]+)"', c_body)
            m_sc = re.search(r'headStatus\s*==\s*"([0-9]+)"', c_body)
            assert m_ub is not None and m_sc is not None
            reused = False
            artifacts = {"TensorRT-LLM.tar.gz": "TensorRT-LLM.tar.gz"}
            absent = [
                f"reuse/{k}"
                for k in artifacts
                if _art_status("HEAD", f"{base_url}/llm-artifacts/reuse/{k}") != "200"
            ]
            if not absent and all(
                _art_status(
                    "POST", f"{base_url}/api/copy/repo/reuse/{k}?to=/repo/new/{k}"
                ).startswith("2")
                for k in artifacts
            ):
                reused = True
            if reused:
                _, _, sidecars = _eval_build_extraction_and_sidecars(
                    build_groovy,
                    tar_name="TensorRT-LLM.tar.gz",
                    parent_global_vars={
                        "job_type": "L0_PostMerge",
                        "cbts_coverage_collection": "true",
                    },
                )
                if sidecars and _eval_verify_cached_commit(
                    "reuse", expected_commit, str(netrc), simulate_pwd_error=simulate_pwd_error
                ):
                    for sidecar_rel in sidecars:
                        matched_tar = (
                            "TensorRT-LLM-GH200.tar.gz"
                            if sidecar_rel.endswith("_aarch64.json.gz")
                            else "TensorRT-LLM.tar.gz"
                        )
                        if _art_status(
                            "HEAD", f"{base_url}/llm-artifacts/reuse/unbolted-{matched_tar}"
                        ) != m_ub.group(1):
                            continue
                        if _art_status(
                            "HEAD", f"{base_url}/llm-artifacts/reuse/{sidecar_rel}"
                        ) == m_sc.group(1):
                            _art_status(
                                "POST",
                                f"{base_url}/api/copy/repo/reuse/{sidecar_rel}?to=/repo/new/{sidecar_rel}",
                            )
            return reused, list(state["head_calls"]), list(state["copy_calls"])

        reused1, _, copies1 = _run_copy_cached_artifacts(sha_ok)
        assert reused1 and copies1 == [wheel_copy_path, sidecar_copy_path]

        state["sidecar_head_status"] = 404
        reused2, _, copies2 = _run_copy_cached_artifacts(sha_ok)
        assert reused2 and copies2 == [wheel_copy_path]

        state["sidecar_head_status"] = 200
        state["unbolted_head_status"] = 200
        reused_bolt, _, copies_bolt = _run_copy_cached_artifacts(sha_ok)
        assert reused_bolt and copies_bolt == [wheel_copy_path]
        state["unbolted_head_status"] = 404

        assert _run_copy_cached_artifacts("")[0::2] == (True, [wheel_copy_path])
        assert _run_copy_cached_artifacts(sha_ok, simulate_pwd_error=True)[0::2] == (
            True,
            [wheel_copy_path],
        )
        state["build_info_body"] = f"commit={sha_stale}\nbranch=main\n"
        assert _run_copy_cached_artifacts(sha_ok)[0::2] == (True, [wheel_copy_path])

        state["build_info_body"] = "branch=main\n"
        assert _run_copy_cached_artifacts(sha_ok)[0::2] == (True, [wheel_copy_path])

        state["build_info_status"] = 404
        assert _run_copy_cached_artifacts(sha_ok)[0::2] == (True, [wheel_copy_path])
    finally:
        server.shutdown()
        server.server_close()

    stamped_gz = tmp_path / "stamped_graph.json.gz"
    NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={"cpp/tensorrt_llm/kernels/a.cu"},
        commit=sha_ok,
    ).save_json_gz(stamped_gz)
    loaded_stamped = NativeBuildGraph.load_json_gz(stamped_gz)
    assert loaded_stamped.commit == sha_ok
    assert "--commit" in CliRunner().invoke(cbts_nbg_cli.main, ["--help"]).output


def test_merge_request_reducer_graph_fetch_scope_timeout_and_host_isolation(tmp_path: Path) -> None:
    """Verify scoped graph fetch, timeout, and host-arch isolation."""
    repo_root = _resolve_cbts_repo_root()
    mr_groovy = (repo_root / "jenkins/L0_MergeRequest.groovy").read_text("utf-8")
    fetch_helper = repo_root / "jenkins/scripts/fetch_build_artifact.sh"

    upload_arch_body = _extract_groovy_function_body(mr_groovy, "uploadArchCoverage")
    assert "timeout(time: 15, unit: 'MINUTES')" in upload_arch_body
    assert (
        "long fetchDeadlineMillis = System.currentTimeMillis() + (15 * 60 - 240) * 1000L"
        in upload_arch_body
    )
    early_reader_body = _extract_groovy_block_body(
        upload_arch_body, r"withTestResultsReader\s*\{(?=\s*reader\s*,\s*helper\s*->)"
    )
    assert "readRunTestResults(reader, helper," in early_reader_body
    assert (
        'if (nativeMode != "off") { earlyGraphFetch = '
        'fetchNativeBuildGraphs(helper, [earlyGraphArch], "cbts-graphs", '
        "120, fetchDeadlineMillis) }"
    ) in early_reader_body
    assert "pystart-report" not in early_reader_body
    assert upload_arch_body.index("withTestResultsReader") < upload_arch_body.index(
        "pystart-report"
    )

    collect_body = _extract_groovy_function_body(mr_groovy, "collectTestResults")
    collect_stage_part, parallel_part = collect_body.split('parallelTasks["Test Coverage"]', 1)
    assert "fetchNativeBuildGraphs" not in collect_stage_part
    assert "timeout(time: 10, unit: 'MINUTES')" in parallel_part
    cov_timeout_body = _extract_groovy_block_body(
        parallel_part, r"timeout\(time:\s*10,\s*unit:\s*'MINUTES'\)\s*\{"
    )
    assert (
        "long fetchDeadlineMillis = System.currentTimeMillis() + (10 * 60 - 180) * 1000L"
        in cov_timeout_body
    )
    fetch_both_call = 'fetchNativeBuildGraphs(helper, ["x86_64", "aarch64"], "cbts-graphs", 120, fetchDeadlineMillis)'
    assert fetch_both_call in cov_timeout_body
    guard_body = _extract_groovy_block_body(
        cov_timeout_body,
        r'if\s*\(\s*nativeMode\s*!=\s*"off"\s*&&\s*sh\([^)]*command -v python3[^)]*\)\s*==\s*0\s*\)\s*\{',
    )
    assert "withTestResultsReader" in guard_body
    assert cov_timeout_body.count("withTestResultsReader") == 1
    cov_reader_body = _extract_groovy_block_body(
        cov_timeout_body, r"withTestResultsReader\s*\{(?=\s*_\s*,\s*helper\s*->)"
    )
    assert fetch_both_call in cov_reader_body and "pystart-report" not in cov_reader_body
    assert cov_timeout_body.index("withTestResultsReader") < cov_timeout_body.index(
        "pystart-report"
    )

    fetch_fn_body = _extract_groovy_function_body(mr_groovy, "fetchNativeBuildGraphs")
    m_py_timer = re.search(r'script:\s*"python3 -c \'(.*?)\' \'\$', fetch_fn_body, re.DOTALL)
    assert m_py_timer is not None
    py_timer_code = m_py_timer.group(1).replace('\\"', '"').replace("\\n", "\n")
    assert "start_new_session=True" in py_timer_code and "os.killpg" in py_timer_code
    m_verify = re.search(r'script:\s*"(gzip -t (?:\\.|[^\n\\"])+)"', fetch_fn_body)
    assert m_verify is not None
    verify_template = m_verify.group(1).replace('\\"', '"')

    expected_sha = "cafe1234" * 5
    stale_sha = "deadbeef" * 5
    valid_x86_graph = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={"cpp/tensorrt_llm/kernels/kda.cu"},
        object_files={"kda.o": {"cpp/tensorrt_llm/kernels/kda.cu"}},
        portal_to_objects={"cuda_kernel:kda_kern": {"kda.o"}},
        commit=expected_sha,
    )
    valid_arm_graph = NativeBuildGraph(
        host_archs={"aarch64"},
        known_files={"cpp/tensorrt_llm/kernels/arm_kda.cu"},
        object_files={"arm_kda.o": {"cpp/tensorrt_llm/kernels/arm_kda.cu"}},
        portal_to_objects={"cuda_kernel:kda_kern": {"arm_kda.o"}},
        commit=expected_sha,
    )
    stale_x86_graph = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={"cpp/tensorrt_llm/kernels/kda.cu"},
        commit=stale_sha,
    )
    unstamped_x86_graph = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={"cpp/tensorrt_llm/kernels/kda.cu"},
    )
    x86_gz_path = tmp_path / "server_x86.json.gz"
    arm_gz_path = tmp_path / "server_arm.json.gz"
    stale_gz_path = tmp_path / "server_stale.json.gz"
    unstamped_gz_path = tmp_path / "server_unstamped.json.gz"
    valid_x86_graph.save_json_gz(x86_gz_path)
    valid_arm_graph.save_json_gz(arm_gz_path)
    stale_x86_graph.save_json_gz(stale_gz_path)
    unstamped_x86_graph.save_json_gz(unstamped_gz_path)
    x86_bytes = x86_gz_path.read_bytes()
    x86_sha1 = hashlib.sha1(x86_bytes).hexdigest()
    arm_bytes = arm_gz_path.read_bytes()
    arm_sha1 = hashlib.sha1(arm_bytes).hexdigest()
    stale_bytes = stale_gz_path.read_bytes()
    stale_sha1 = hashlib.sha1(stale_bytes).hexdigest()
    unstamped_bytes = unstamped_gz_path.read_bytes()
    unstamped_sha1 = hashlib.sha1(unstamped_bytes).hexdigest()
    corrupt_bytes = b"not-a-valid-gzip-stream"
    corrupt_sha1 = hashlib.sha1(corrupt_bytes).hexdigest()

    x86_key = (
        "llm-artifacts/LLM/main/L0_PostMerge/77/cbts-coverage/native_build_graph_x86_64.json.gz"
    )
    arm_key = (
        "llm-artifacts/LLM/main/L0_PostMerge/77/cbts-coverage/native_build_graph_aarch64.json.gz"
    )
    artifacts_on_server: dict[str, tuple[int, bytes, str]] = {x86_key: (200, x86_bytes, x86_sha1)}
    expected_auth = "Basic " + base64.b64encode(b"reader:tok").decode("ascii")

    class _FetchHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.headers.get("Authorization") != expected_auth:
                self.send_response(403)
                self.end_headers()
                return
            for pfx, is_storage in (("/api/storage/repo/", True), ("/repo/", False)):
                if self.path.startswith(pfx):
                    entry = artifacts_on_server.get(self.path[len(pfx) :])
                    if entry is None or entry[0] != 200:
                        self.send_response(404 if entry is None else entry[0])
                        self.end_headers()
                        return
                    payload = (
                        json.dumps({"checksums": {"sha1": entry[2]}}).encode("utf-8")
                        if is_storage
                        else entry[1]
                    )
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
            self.send_response(404)
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), _FetchHandler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        netrc = tmp_path / "reader_netrc"
        netrc.write_text("machine 127.0.0.1 login reader password tok\n", encoding="utf-8")
        os.chmod(netrc, 0o600)
        dest_dir = tmp_path / "cbts-graphs"
        dest_dir.mkdir()

        def _fetch_one(
            garch: str,
            *,
            helper_override: Path | None = None,
            timeout_sec: float = 30.0,
            expected_commit: str = expected_sha,
        ) -> tuple[str, str]:
            art = (
                "sw-tensorrt-generic/llm-artifacts/LLM/main/L0_PostMerge/77/"
                f"cbts-coverage/native_build_graph_{garch}.json.gz"
            )
            dest = dest_dir / f"native_build_graph_{garch}.json.gz"
            dest.unlink(missing_ok=True)
            env = {
                **os.environ,
                "TMPDIR": str(tmp_path),
                "ARTIFACTORY_NETRC": str(netrc),
                "ARTIFACTORY_CREDENTIAL_ID": "test-cred",
                "LLM_ARTIFACTS_AWS_URL": f"http://127.0.0.1:{port}/repo",
                "no_proxy": "127.0.0.1,localhost",
                "NO_PROXY": "127.0.0.1,localhost",
            }
            rc = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    py_timer_code,
                    str(timeout_sec),
                    str(helper_override or fetch_helper),
                    art,
                    str(dest),
                ],
                env=env,
                capture_output=True,
                text=True,
            ).returncode
            if rc == 0 and dest.is_file():
                vcmd = (
                    verify_template.replace("${destPath}", str(dest))
                    .replace("${garch}", garch)
                    .replace("${expectedCommit}", expected_commit)
                )
                if (
                    subprocess.run(["bash", "-c", vcmd], capture_output=True, text=True).returncode
                    == 0
                ):
                    return "ok", str(dest)
                dest.unlink(missing_ok=True)
                return "invalid", ""
            if rc == 2:
                return "absent", ""
            dest.unlink(missing_ok=True)
            return f"failed:{rc}", ""

        assert _fetch_one("x86_64")[0] == "ok"
        (dest_dir / "native_build_graph_aarch64.json.gz").write_bytes(x86_bytes)
        assert _fetch_one("aarch64") == ("absent", "")
        assert not (dest_dir / "native_build_graph_aarch64.json.gz").exists()

        for bad_bytes, bad_sha in (
            (corrupt_bytes, corrupt_sha1),
            (x86_bytes, x86_sha1),
            (stale_bytes, stale_sha1),
            (unstamped_bytes, unstamped_sha1),
        ):
            artifacts_on_server[arm_key] = (200, bad_bytes, bad_sha)
            assert _fetch_one("aarch64") == ("invalid", "")
            assert not (dest_dir / "native_build_graph_aarch64.json.gz").exists()

        artifacts_on_server[arm_key] = (200, arm_bytes, arm_sha1)
        stall_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        stall_sock.bind(("127.0.0.1", 0))
        stall_sock.listen(4)
        accepted_conns: list[socket.socket] = []

        def _accept_loop() -> None:
            while True:
                try:
                    conn, _ = stall_sock.accept()
                    accepted_conns.append(conn)
                except OSError:
                    break

        threading.Thread(target=_accept_loop, daemon=True).start()
        child_pid_file = tmp_path / "hung_child.pid"
        two_host_helper = tmp_path / "two_host_helper.sh"
        two_host_helper.write_text(
            f"#!/usr/bin/env bash\n"
            f"trap 'exit 143' TERM\n"
            f'if [[ "$1" == *"_x86_64.json.gz" ]]; then\n'
            f"    {sys.executable} -c '"
            f"import os, pathlib, socket; "
            f'pathlib.Path("{child_pid_file}").write_text(str(os.getpid())); '
            f's = socket.create_connection(("127.0.0.1", {stall_sock.getsockname()[1]})); '
            f"s.recv(1)'\n"
            f"    exit 0\n"
            f"fi\n"
            f'exec bash "{fetch_helper}" "$@"\n',
            encoding="utf-8",
        )
        try:
            t0 = time.monotonic()
            two_host_res = {
                h: _fetch_one(h, helper_override=two_host_helper, timeout_sec=0.4)
                for h in ("x86_64", "aarch64")
            }
            elapsed = time.monotonic() - t0
            assert two_host_res["x86_64"] == ("failed:124", "")
            assert two_host_res["aarch64"][0] == "ok"
            assert elapsed < 4.0
            hung_pid = int(child_pid_file.read_text("utf-8").strip())
            with pytest.raises(ProcessLookupError):
                os.kill(hung_pid, 0)
        finally:
            stall_sock.close()
            for c in accepted_conns:
                c.close()

        (dest_dir / "native_build_graph_aarch64.json.gz").unlink(missing_ok=True)
        assert _fetch_one("x86_64")[0] == "ok"

        netrc.unlink()
        cov_dir = tmp_path / "cov"
        cov_dir.mkdir()
        t_case = "test_unittests.py::test_unittests_v2[unittest/test_kda.py]"
        diag_ok = {
            "cbts_native_final": "1",
            "cbts_cuda_probe": "1",
            "cbts_cuda_dlsym": "1",
            "cbts_torch_probe": "1",
            "cbts_torch_imported": "1",
            "cbts_build_commit": expected_sha,
        }
        for tag, st_nm in (("h100", "DGX_H100-PyTorch-1"), ("gh200", "GH200-PyTorch-1")):
            write_leaf_database(
                str(cov_dir / f".cbtscov.{tag}.sqlite"),
                stage=st_nm,
                process_uid=f"{tag}/p1",
                touches={t_case: {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:kda_kern")}},
                outcomes={t_case: "passed"},
                diagnostics={f"{tag}/p1": diag_ok},
            )
        out_db = cov_dir / "cbts_touchmap.sqlite"
        res = CliRunner().invoke(
            cbts_pystart_report.main,
            [
                "--glob",
                str(cov_dir / ".cbtscov.*.sqlite"),
                "--out-sqlite",
                str(out_db),
                "--native-build-graph",
                str(dest_dir / "native_build_graph_x86_64.json.gz"),
                "--expected-roster",
                '{"stages":["DGX_H100-PyTorch-1","GH200-PyTorch-1"]}',
            ],
        )
        assert res.exit_code == 0, res.output
        with sqlite3.connect(out_db) as con:
            gh200_native = con.execute(
                "SELECT file FROM touch_rows WHERE test LIKE 'GH200-PyTorch-1/%' AND qualname = ?",
                (NATIVE_TOUCH_QUALNAME,),
            ).fetchall()
            h100_native = con.execute(
                "SELECT file FROM touch_rows WHERE test LIKE 'DGX_H100-PyTorch-1/%' AND qualname = ?",
                (NATIVE_TOUCH_QUALNAME,),
            ).fetchall()
            meta_dict = dict(con.execute("SELECT key, value FROM meta"))
            verified = json.loads(meta_dict["native_verified_stages_json"])
            assert meta_dict["native_schema"] == NATIVE_SCHEMA_VERSION == "file-v3"
            assert gh200_native == [] and h100_native == [("cpp/tensorrt_llm/kernels/kda.cu",)]
            assert "DGX_H100-PyTorch-1" in verified and "GH200-PyTorch-1" not in verified
    finally:
        server.shutdown()
        server.server_close()


def test_extract_cbts_coverage_inputs_spool_only_and_retry_dedup(tmp_path: Path) -> None:
    """Verify spool-only stage archive recovery and retry deduplication."""
    mr_groovy = (_resolve_cbts_repo_root() / "jenkins/L0_MergeRequest.groovy").read_text("utf-8")
    m = re.search(r"<<'CBTS_EXTRACT_PY'\n(.*?)\nCBTS_EXTRACT_PY", mr_groovy, re.DOTALL)
    assert m is not None
    extract_py = m.group(1)

    def _run_extract(work_dir: Path, cov_rel: str = "cov") -> dict[str, int]:
        out = subprocess.run(
            [sys.executable, "-c", extract_py],
            cwd=work_dir,
            env={**os.environ, "CBTS_EXTRACT_COV_DIR": cov_rel},
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return json.loads(out.splitlines()[-1])

    def _add_bytes(tf: tarfile.TarFile, arcname: str, payload: bytes) -> None:
        ti = tarfile.TarInfo(arcname)
        ti.size = len(payload)
        tf.addfile(ti, io.BytesIO(payload))

    spool_ws = tmp_path / "spool_only_ws"
    spool_ws.mkdir()
    spool_payload = (
        b"STAGE\tDGX_H100-PyTorch-1\n"
        b"TEST\t\n"
        b"CAPS\tdlsym=1\n"
        b"cuda_kernel:child_kern\n__CBTS_FINAL__\n"
    )
    with tarfile.open(spool_ws / "results-DGX_H100-PyTorch-1.tar.gz", "w:gz") as tf:
        _add_bytes(tf, "DGX_H100-PyTorch-1/cbts/.cbtsnative.pid99.spool", spool_payload)

    assert _run_extract(spool_ws) == {"sqlite_count": 0, "spool_count": 1, "dedup_skipped": 0}
    assert len(list((spool_ws / "cov").glob(".cbtsnative.*.spool"))) == 1

    graph_gz = spool_ws / "native_build_graph_x86_64.json.gz"
    NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={"cpp/tensorrt_llm/kernels/childKernel.cu"},
        object_files={"child.o": {"cpp/tensorrt_llm/kernels/childKernel.cu"}},
        portal_to_objects={"cuda_kernel:child_kern": {"child.o"}},
    ).save_json_gz(graph_gz)
    spool_db = spool_ws / "cov/cbts_touchmap.sqlite"
    res = CliRunner().invoke(
        cbts_pystart_report.main,
        [
            "--glob",
            str(spool_ws / "cov/.cbtscov.*.sqlite"),
            "--out-sqlite",
            str(spool_db),
            "--native-build-graph",
            str(graph_gz),
        ],
    )
    assert res.exit_code == 0, res.output
    with sqlite3.connect(spool_db) as con:
        rows = con.execute(
            "SELECT stage, test, file FROM touch_rows WHERE qualname = ?", (NATIVE_TOUCH_QUALNAME,)
        ).fetchall()
        meta = dict(con.execute("SELECT key, value FROM meta"))
        assert rows == [
            (
                "DGX_H100-PyTorch-1",
                "",
                "cpp/tensorrt_llm/kernels/childKernel.cu",
            )
        ]
        assert meta.get("spool_only") == "1" and "native_schema" not in meta

    retry_ws = tmp_path / "retry_ws"
    retry_ws.mkdir()
    leaf_tmp, ckpt_tmp = tmp_path / "final_leaf.sqlite", tmp_path / "ckpt_leaf.sqlite"
    write_leaf_database(
        str(ckpt_tmp),
        stage="DGX_H100-PyTorch-1",
        process_uid="h100/p1",
        touches={"t1": {("tensorrt_llm/a.py", "fa")}},
        outcomes={},
    )
    write_leaf_database(
        str(leaf_tmp),
        stage="DGX_H100-PyTorch-1",
        process_uid="h100/p1",
        touches={"t1": {("tensorrt_llm/a.py", "fa")}},
        outcomes={"t1": "passed"},
        diagnostics={
            "h100/p1": {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_cuda_dlsym": "1",
                "cbts_torch_probe": "1",
                "cbts_torch_imported": "1",
            }
        },
    )
    with tarfile.open(retry_ws / "results-DGX_H100-PyTorch-1-progress.tar.gz", "w:gz") as tf:
        tf.add(ckpt_tmp, arcname="DGX_H100-PyTorch-1/.cbtscov.DGX_H100-PyTorch-1.p1.sqlite")
    with tarfile.open(retry_ws / "results-DGX_H100-PyTorch-1.tar.gz", "w:gz") as tf:
        tf.add(leaf_tmp, arcname="DGX_H100-PyTorch-1/cbts/.cbtscov.DGX_H100-PyTorch-1.p1.sqlite")
        _add_bytes(tf, "DGX_H100-PyTorch-1/cbts/.cbtsnative.pid99.spool", spool_payload)
    with tarfile.open(retry_ws / "results-DGX_H100-PyTorch-1-attempt-2.tar.gz", "w:gz") as tf:
        tf.add(
            leaf_tmp,
            arcname="DGX_H100-PyTorch-1/cbts-attempt-2/.cbtscov.DGX_H100-PyTorch-1.p1-attempt-2.sqlite",
        )
        _add_bytes(tf, "DGX_H100-PyTorch-1/cbts/.cbtsnative.pid99.spool", spool_payload)
        _add_bytes(
            tf, "DGX_H100-PyTorch-1/cbts-attempt-2/.cbtsnative.pid99-attempt-2.spool", spool_payload
        )

    assert _run_extract(retry_ws) == {"sqlite_count": 1, "spool_count": 1, "dedup_skipped": 3}

    # Crashed `attempt-2` or `pod-1` archives with orphan spools and no `.sqlite` MUST be discarded!
    crash_att2 = tmp_path / "crash_att2_ws"
    crash_att2.mkdir()
    with tarfile.open(crash_att2 / "results-DGX_H100-PyTorch-1.tar.gz", "w:gz") as tf:
        tf.add(leaf_tmp, arcname="DGX_H100-PyTorch-1/cbts/.cbtscov.DGX_H100-PyTorch-1.p1.sqlite")
    with tarfile.open(crash_att2 / "results-DGX_H100-PyTorch-1-attempt-2.tar.gz", "w:gz") as tf:
        _add_bytes(
            tf, "DGX_H100-PyTorch-1/cbts-attempt-2/.cbtsnative.pid202.dead.spool", spool_payload
        )
    assert _run_extract(crash_att2) == {"sqlite_count": 1, "spool_count": 0, "dedup_skipped": 0}

    crash_pod1 = tmp_path / "crash_pod1_ws"
    crash_pod1.mkdir()
    with tarfile.open(crash_pod1 / "results-DGX_H100-PyTorch-1.tar.gz", "w:gz") as tf:
        _add_bytes(tf, "DGX_H100-PyTorch-1/cbts/.cbtsnative.pid101.dead.spool", spool_payload)
    with tarfile.open(crash_pod1 / "results-DGX_H100-PyTorch-1-pod-2.tar.gz", "w:gz") as tf:
        tf.add(
            leaf_tmp, arcname="DGX_H100-PyTorch-1/cbts-pod-2/.cbtscov.DGX_H100-PyTorch-1.p1.sqlite"
        )
    assert _run_extract(crash_pod1) == {"sqlite_count": 1, "spool_count": 0, "dedup_skipped": 0}

    # Preempted attempt-1 periodic snapshot `.sqlite` (no final/outcomes) MUST NOT pollute completed attempt-2!
    preempt_ws = tmp_path / "preempt_ws"
    preempt_ws.mkdir()
    with tarfile.open(preempt_ws / "results-DGX_H100-PyTorch-1.tar.gz", "w:gz") as tf:
        tf.add(ckpt_tmp, arcname="DGX_H100-PyTorch-1/cbts/.cbtscov.DGX_H100-PyTorch-1.snap.sqlite")
    with tarfile.open(preempt_ws / "results-DGX_H100-PyTorch-1-attempt-2.tar.gz", "w:gz") as tf:
        tf.add(
            leaf_tmp,
            arcname="DGX_H100-PyTorch-1/cbts-attempt-2/.cbtscov.DGX_H100-PyTorch-1.p1.sqlite",
        )
    assert _run_extract(preempt_ws) == {"sqlite_count": 1, "spool_count": 0, "dedup_skipped": 0}

    # Superseded failed test spool with SPAWN token keeps its receipt (no stale hits) and
    # corrupt CPU sibling disqualifies stage
    sup_ws, cpu_corrupt_ws = tmp_path / "sup_tok_ws", tmp_path / "cpu_corrupt_ws"
    sup_ws.mkdir()
    cpu_corrupt_ws.mkdir()
    att1_sq, att2_sq, cpu_sq = (
        tmp_path / "att1_tok.sqlite",
        tmp_path / "att2_tok.sqlite",
        tmp_path / "cpu_ok.sqlite",
    )
    write_leaf_database(
        str(att1_sq),
        stage="DGX_H100-PyTorch-1",
        process_uid="h100/att1",
        touches={
            "t1": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:child_kern")},
            "t2": {("tensorrt_llm/a.py", "fa")},
        },
        outcomes={"t1": "passed", "t2": "failed"},
        diagnostics={
            "h100/att1": {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_cuda_dlsym": "1",
                "cbts_torch_probe": "1",
                "cbts_torch_imported": "1",
                "cbts_expected_children": "2",
                "cbts_expected_spawns_json": json.dumps(["101_1_aaaa", "101_2_bbbb"]),
            }
        },
    )
    write_leaf_database(
        str(att2_sq),
        stage="DGX_H100-PyTorch-1",
        process_uid="h100/att2",
        touches={"t2": {("tensorrt_llm/a.py", "fa")}},
        outcomes={"t2": "passed"},
        diagnostics={
            "h100/att2": {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_cuda_dlsym": "1",
                "cbts_torch_probe": "1",
                "cbts_torch_imported": "1",
            }
        },
    )
    with tarfile.open(sup_ws / "results-DGX_H100-PyTorch-1.tar.gz", "w:gz") as tf:
        tf.add(att1_sq, arcname="DGX_H100-PyTorch-1/cbts/.cbtscov.DGX_H100-PyTorch-1.p1.sqlite")
        _add_bytes(
            tf,
            "DGX_H100-PyTorch-1/cbts/.cbtsnative.102.spool",
            b"STAGE\tDGX_H100-PyTorch-1\nTEST\t\nCAPS\tdlsym=1\nSPAWN\t101_1_aaaa\n__CBTS_FINAL__\n",
        )
        _add_bytes(
            tf,
            "DGX_H100-PyTorch-1/cbts/.cbtsnative.103.spool",
            b"STAGE\tDGX_H100-PyTorch-1\nTEST\t\nCAPS\tdlsym=1\nSPAWN\t101_2_bbbb\ncuda_kernel:child_kern\n__CBTS_FINAL__\n",
        )
    with tarfile.open(sup_ws / "results-DGX_H100-PyTorch-1-attempt-2.tar.gz", "w:gz") as tf:
        tf.add(
            att2_sq,
            arcname="DGX_H100-PyTorch-1/cbts-attempt-2/.cbtscov.DGX_H100-PyTorch-1.p1-attempt-2.sqlite",
        )
    assert _run_extract(sup_ws) == {"sqlite_count": 2, "spool_count": 2, "dedup_skipped": 0}
    sup_db = sup_ws / "cov/sup_merged.sqlite"
    assert (
        CliRunner()
        .invoke(
            cbts_pystart_report.main,
            [
                "--glob",
                str(sup_ws / "cov/.cbtscov.*.sqlite"),
                "--out-sqlite",
                str(sup_db),
                "--native-build-graph",
                str(graph_gz),
                "--expected-roster",
                str(sup_ws / "cov/.cbts_stage_roster.json"),
            ],
        )
        .exit_code
        == 0
    )
    with sqlite3.connect(sup_db) as con:
        ver_sup = json.loads(
            dict(con.execute("SELECT key, value FROM meta"))["native_verified_stages_json"]
        )
        t2_nat = con.execute(
            "SELECT file FROM touch_rows WHERE test = 'DGX_H100-PyTorch-1/t2' AND qualname = ?",
            (NATIVE_TOUCH_QUALNAME,),
        ).fetchall()
        assert "DGX_H100-PyTorch-1" in ver_sup and t2_nat == []

    write_leaf_database(
        str(cpu_sq),
        stage="CPU-Generic-x86-1",
        process_uid="cpu/p1",
        touches={"t_cpu": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:child_kern")}},
        outcomes={"t_cpu": "passed"},
        diagnostics={"cpu/p1": {"cbts_native_final": "1", "cbts_cuda_probe": "0"}},
    )
    with tarfile.open(cpu_corrupt_ws / "results-CPU-Generic-x86-1.tar.gz", "w:gz") as tf:
        tf.add(cpu_sq, arcname="CPU-Generic-x86-1/cbts/.cbtscov.CPU-Generic-x86-1.p1.sqlite")
        _add_bytes(
            tf, "CPU-Generic-x86-1/cbts/.cbtscov.CPU-Generic-x86-1.p2.sqlite", b"corrupt-sqlite"
        )
    assert _run_extract(cpu_corrupt_ws) == {"sqlite_count": 1, "spool_count": 0, "dedup_skipped": 0}
    cpu_db = cpu_corrupt_ws / "cov/cpu_merged.sqlite"
    assert (
        CliRunner()
        .invoke(
            cbts_pystart_report.main,
            [
                "--glob",
                str(cpu_corrupt_ws / "cov/.cbtscov.*.sqlite"),
                "--out-sqlite",
                str(cpu_db),
                "--native-build-graph",
                str(graph_gz),
                "--expected-roster",
                str(cpu_corrupt_ws / "cov/.cbts_stage_roster.json"),
            ],
        )
        .exit_code
        == 0
    )
    with sqlite3.connect(cpu_db) as con:
        from cbts.coverage.selection.touch_db import TouchDB

        ver_cpu = json.loads(
            dict(con.execute("SELECT key, value FROM meta"))["native_verified_stages_json"]
        )
        assert "CPU-Generic-x86-1" not in ver_cpu
        assert "CPU-Generic-x86-1/t_cpu" in TouchDB(con).incomplete_capture_tests()

    readme_txt = (
        _resolve_cbts_repo_root() / "jenkins/scripts/cbts/cbts/coverage/collection/README.md"
    ).read_text(encoding="utf-8")
    m_smoke_py = re.search(r"python3 -c '(.*)'", readme_txt)
    assert m_smoke_py is not None
    smoke_code = compile(m_smoke_py.group(1).replace("'\\''", "'"), "<readme_smoke>", "exec")

    # Auxiliary `cbts_auxiliary='1'` processes: smoke self-check, archive finality, spool-only
    # retry, and truncated superseded spools
    aux_leaf = tmp_path / "aux_outer.sqlite"
    write_leaf_database(
        str(aux_leaf),
        stage="DGX_H100-PyTorch-1",
        process_uid="h100/outer",
        touches={"": {("tensorrt_llm/__init__.py", "<module>")}},
        outcomes={},
        diagnostics={"h100/outer": {"cbts_auxiliary": "1"}},
    )
    smoke_ws = tmp_path / "smoke_aux_ws"
    smoke_ws.mkdir()
    (smoke_ws / ".cbtscov.main.sqlite").write_bytes(leaf_tmp.read_bytes())
    (smoke_ws / ".cbtscov.outer.sqlite").write_bytes(aux_leaf.read_bytes())
    assert (
        CliRunner()
        .invoke(
            cbts_pystart_report.main,
            [
                "--glob",
                str(smoke_ws / ".cbtscov.*.sqlite"),
                "--out-sqlite",
                str(smoke_ws / "smoke_touchmap.sqlite"),
            ],
        )
        .exit_code
        == 0
    )
    orig_cwd = os.getcwd()
    try:
        os.chdir(smoke_ws)
        exec(smoke_code, {})
    finally:
        os.chdir(orig_cwd)

    aux_final_ws = tmp_path / "aux_final_ws"
    aux_final_ws.mkdir()
    with tarfile.open(aux_final_ws / "results-DGX_H100-PyTorch-1.tar.gz", "w:gz") as tf:
        tf.add(ckpt_tmp, arcname="DGX_H100-PyTorch-1/cbts/.cbtscov.DGX_H100-PyTorch-1.snap.sqlite")
    with tarfile.open(aux_final_ws / "results-DGX_H100-PyTorch-1-attempt-2.tar.gz", "w:gz") as tf:
        tf.add(
            aux_leaf,
            arcname="DGX_H100-PyTorch-1/cbts-attempt-2/.cbtscov.DGX_H100-PyTorch-1.outer.sqlite",
        )
        tf.add(
            leaf_tmp,
            arcname="DGX_H100-PyTorch-1/cbts-attempt-2/.cbtscov.DGX_H100-PyTorch-1.p1.sqlite",
        )
    assert _run_extract(aux_final_ws) == {"sqlite_count": 2, "spool_count": 0, "dedup_skipped": 0}

    aux_crash_sp_ws = tmp_path / "aux_crash_sp_ws"
    aux_crash_sp_ws.mkdir()
    with tarfile.open(aux_crash_sp_ws / "results-DGX_H100-PyTorch-1.tar.gz", "w:gz") as tf:
        _add_bytes(tf, "DGX_H100-PyTorch-1/cbts/.cbtsnative.pid99.spool", spool_payload)
    with tarfile.open(
        aux_crash_sp_ws / "results-DGX_H100-PyTorch-1-attempt-2.tar.gz", "w:gz"
    ) as tf:
        tf.add(
            aux_leaf,
            arcname="DGX_H100-PyTorch-1/cbts-attempt-2/.cbtscov.DGX_H100-PyTorch-1.outer.sqlite",
        )
    assert _run_extract(aux_crash_sp_ws) == {
        "sqlite_count": 0,
        "spool_count": 1,
        "dedup_skipped": 0,
    }

    trunc_sup_ws = tmp_path / "trunc_sup_ws"
    trunc_sup_ws.mkdir()
    with tarfile.open(trunc_sup_ws / "results-DGX_H100-PyTorch-1.tar.gz", "w:gz") as tf:
        tf.add(att1_sq, arcname="DGX_H100-PyTorch-1/cbts/.cbtscov.DGX_H100-PyTorch-1.p1.sqlite")
        _add_bytes(
            tf,
            "DGX_H100-PyTorch-1/cbts/.cbtsnative.102.spool",
            b"STAGE\tDGX_H100-PyTorch-1\nTEST\t\nCAPS\tdlsym=1\nSPAWN\t101_1_aaaa\n__CBTS_FINAL__\n",
        )
        _add_bytes(
            tf,
            "DGX_H100-PyTorch-1/cbts/.cbtsnative.103.spool",
            b"STAGE\tDGX_H100-PyTorch-1\nTEST\tt2\nCAPS\tdlsym=1\nSPAWN\t101_2_bbbb\ncuda_kernel:child_kern\n",
        )
    with tarfile.open(trunc_sup_ws / "results-DGX_H100-PyTorch-1-attempt-2.tar.gz", "w:gz") as tf:
        tf.add(
            att2_sq,
            arcname="DGX_H100-PyTorch-1/cbts-attempt-2/.cbtscov.DGX_H100-PyTorch-1.p1-attempt-2.sqlite",
        )
    assert _run_extract(trunc_sup_ws) == {"sqlite_count": 2, "spool_count": 2, "dedup_skipped": 0}
    rewritten_103 = next((trunc_sup_ws / "cov").glob("*.103*.spool")).read_text("utf-8")
    assert "__CBTS_FINAL__" not in rewritten_103 and "cuda_kernel:child_kern" not in rewritten_103
    trunc_db = trunc_sup_ws / "cov/trunc_merged.sqlite"
    assert (
        CliRunner()
        .invoke(
            cbts_pystart_report.main,
            [
                "--glob",
                str(trunc_sup_ws / "cov/.cbtscov.*.sqlite"),
                "--out-sqlite",
                str(trunc_db),
                "--native-build-graph",
                str(graph_gz),
                "--expected-roster",
                str(trunc_sup_ws / "cov/.cbts_stage_roster.json"),
            ],
        )
        .exit_code
        == 0
    )
    with sqlite3.connect(trunc_db) as con:
        ver_trunc = json.loads(
            dict(con.execute("SELECT key, value FROM meta"))["native_verified_stages_json"]
        )
        assert "DGX_H100-PyTorch-1" not in ver_trunc


def test_clean_worker_probe_wiring_preload_preservation_and_opt_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify , and worker probe wiring, preload preservation, and opt-out."""
    repo_root = _resolve_cbts_repo_root()
    slurm_run_text = (repo_root / "jenkins" / "scripts" / "slurm_run.sh").read_text(
        encoding="utf-8"
    )
    test_groovy_text = (repo_root / "jenkins" / "L0_Test.groovy").read_text(encoding="utf-8")

    # Verify `getPytestBaseCommandLine` exports `CBTS_NATIVE_SPOOL_DIR` and sbatch
    # escapes `pytestCommand` (`escapeShellDoubleQuoted`) without expanding `LD_PRELOAD` outside worker
    pytest_cmd_body = _extract_groovy_function_body(test_groovy_text, "getPytestBaseCommandLine")
    assert "CBTS_NATIVE_SPOOL_DIR=${outputPath}" in pytest_cmd_body
    assert 'export pytestCommand="${escapeShellDoubleQuoted(pytestCommand)}"' in test_groovy_text

    # Extract the exact `if [ -s "${coverageConfigFile:-}" ]; then ... fi` block from `slurm_run.sh`
    m_slurm = re.search(
        r'(if \[ -s "\$\{coverageConfigFile:-\}" \]; then\n.*?\nfi)\n\n# Library path',
        slurm_run_text,
        re.DOTALL,
    )
    assert m_slurm is not None
    sandbox_native = tmp_path / "cbts_native_box"
    slurm_snippet = m_slurm.group(1)
    m_k8s = re.search(
        r'def nativeEnv = sh\(returnStdout: true, script: """(.*?)"""', test_groovy_text, re.DOTALL
    )
    assert m_k8s is not None

    res_node = tmp_path / "res_node"
    prebuilt_dir = res_node / "TensorRT-LLM" / "attribution" / "cbts_native"
    llm_src_node = res_node / "TensorRT-LLM" / "src"
    prebuilt_dir.mkdir(parents=True)
    llm_src_node.mkdir(parents=True)
    (llm_src_node / "jenkins").symlink_to(repo_root / "jenkins", target_is_directory=True)
    cov_cfg = tmp_path / ".coveragerc"
    cov_cfg.write_text(
        f"[run]\nsource = tensorrt_llm\ndata_file = {tmp_path / '.coverage.stage'}\n",
        encoding="utf-8",
    )

    # Fake site-packages with stamped `tensorrt-llm` dist-info metadata
    site_dir = tmp_path / "fake_site"
    dist_info = site_dir / "tensorrt_llm-1.0.0.dist-info"
    dist_info.mkdir(parents=True)
    (site_dir / "torch.py").write_text("raise ImportError('no torch')\n", encoding="utf-8")
    expected_sha = "12345678" * 5
    (dist_info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: tensorrt-llm\nVersion: 1.0.0\n"
        f"Project-URL: Source Commit, https://github.com/NVIDIA/TensorRT-LLM/commit/{expected_sha}\n",
        encoding="utf-8",
    )

    # 1. Prebuilt probes present + matching wheel commit + container `LD_PRELOAD` -> both attached!
    import platform as _plat_gw
    import struct as _st_gw

    _em_gw = 183 if _plat_gw.machine().lower() in ("aarch64", "arm64") else 62

    def _fake_elf_so(tag: bytes) -> bytes:
        return (
            b"\x7fELF\x02\x01\x01"
            + b"\x00" * 9
            + _st_gw.pack("<HH", 3, _em_gw)
            + tag.ljust(44, b"\x00")[:44]
        )

    (prebuilt_dir / "libcbts_cuda_hook.so").write_bytes(_fake_elf_so(b"cuda-hook"))
    (prebuilt_dir / "_cbts_torch_dispatch.so").write_bytes(_fake_elf_so(b"torch-hook"))

    def _run_worker(extra_env: dict[str, str], *, k8s: bool = False) -> dict[str, str]:
        script = (
            "set -euo pipefail\n"
            + slurm_snippet
            + '\nprintf "LD_PRELOAD=%s\\nCBTS_TORCH_DISPATCH_SO=%s\\n"'
            + ' "${LD_PRELOAD:-}" "${CBTS_TORCH_DISPATCH_SO:-}"\n'
        )
        if k8s:
            script = (
                m_k8s.group(1)
                .replace("${llmSrc}", str(llm_src_node))
                .replace("${cbtsExpectedCommit}", expected_sha)
                .replace('${env.gitlabCommit ?: ""}', expected_sha)
                .replace("${skipInstallWheel}", extra_env.get("skipInstallWheel", "false"))
                .replace("\\\\", "\\")
                .replace("\\$", "$")
            )
        out = subprocess.run(
            ["bash", "-c", script],
            env={
                **{k: v for k, v in os.environ.items() if not k.startswith("CBTS_")},
                "PYTHONPATH": str(site_dir),
                "CBTS_NATIVE_DIR": str(sandbox_native),
                "CC": str(tmp_path / "missing-cc"),
                "coverageConfigFile": str(cov_cfg),
                "resourcePathNode": str(res_node),
                "llmSrcNode": str(llm_src_node),
                "SLURM_JOB_ID": "",
                "SLURM_LOCALID": "0",
                "CBTS_EXTERNAL_WHEEL": "false",
                "SLURM_PROCID": "0",
                **extra_env,
            },
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()
        return dict(ln.split("=", 1) for ln in out if "=" in ln)

    env1 = _run_worker({"gitlabCommit": expected_sha, "LD_PRELOAD": "/usr/lib/libasan.so"})
    assert env1["LD_PRELOAD"] == f"{sandbox_native}/libcbts_cuda_hook.so:/usr/lib/libasan.so"
    assert env1["CBTS_TORCH_DISPATCH_SO"] == f"{sandbox_native}/_cbts_torch_dispatch.so"

    # Idempotent when `libcbts_cuda_hook.so` is already in `LD_PRELOAD`
    env_idem = _run_worker({"gitlabCommit": expected_sha, "LD_PRELOAD": env1["LD_PRELOAD"]})
    assert env_idem["LD_PRELOAD"] == env1["LD_PRELOAD"]

    assert _run_worker({"LD_PRELOAD": env1["LD_PRELOAD"]}, k8s=True) == env1

    # A different image may contain only part of the prebuilt probes. Resolve each independently.
    second_dir = llm_src_node / "attribution" / "cbts_native"
    second_dir.mkdir(parents=True)
    dispatch = second_dir / "_cbts_torch_dispatch.so"
    (prebuilt_dir / dispatch.name).rename(dispatch)
    dispatch.write_bytes(_fake_elf_so(b"second-dir-dispatch"))
    inherited = {
        "LD_PRELOAD": f"/opt/lib.so {env1['LD_PRELOAD']}",
        "CBTS_TORCH_DISPATCH_SO": env1["CBTS_TORCH_DISPATCH_SO"],
    }
    env_split = _run_worker({"gitlabCommit": expected_sha, **inherited})
    assert (sandbox_native / dispatch.name).read_bytes() == dispatch.read_bytes()
    assert (
        env_split["LD_PRELOAD"]
        == f"{sandbox_native}/libcbts_cuda_hook.so:/opt/lib.so:/usr/lib/libasan.so"
    )

    # The first rank in a new job replaces stale files. The next rank uses the same inode.
    job = {"gitlabCommit": expected_sha, "SLURM_JOB_ID": "123"}
    _run_worker({**job, "SLURM_LOCALID": "1"})
    published = sandbox_native / dispatch.name
    first_inode = published.stat().st_ino
    _run_worker(job)
    assert published.stat().st_ino == first_inode
    _run_worker({**job, "SLURM_JOB_ID": "124"})
    assert published.stat().st_ino != first_inode

    # A follower must opt out without removing the local leader's files.
    external = _run_worker({**inherited, "SLURM_LOCALID": "1", "CBTS_EXTERNAL_WHEEL": "true"})
    assert external == {
        "LD_PRELOAD": "/opt/lib.so:/usr/lib/libasan.so",
        "CBTS_TORCH_DISPATCH_SO": "",
    }
    assert (sandbox_native / dispatch.name).exists()

    # 2. Wheel commit mismatch (e.g. stale cached Slurm image) -> probes withheld !
    env_mismatch = _run_worker({"gitlabCommit": "deadbeef" * 5, **inherited})
    assert env_mismatch["LD_PRELOAD"] == "/opt/lib.so:/usr/lib/libasan.so"
    assert env_mismatch["CBTS_TORCH_DISPATCH_SO"] == ""
    assert not (sandbox_native / "libcbts_cuda_hook.so").exists()

    assert _run_worker({**inherited, "skipInstallWheel": "true"}, k8s=True) == env_mismatch
    untouched = {"LD_PRELOAD": "/opt/lib.so", "CBTS_TORCH_DISPATCH_SO": ""}
    assert _run_worker({"coverageConfigFile": "", **untouched}) == untouched

    # 3. Missing prebuilt probes + absent compiler -> does NOT fail setup or Python collection
    (prebuilt_dir / "libcbts_cuda_hook.so").unlink()
    dispatch.unlink()
    (sandbox_native / "libcbts_cuda_hook.so").write_bytes(b"stale")
    env_missing = _run_worker({"gitlabCommit": expected_sha, "LD_PRELOAD": "/usr/lib/libasan.so"})
    assert env_missing["LD_PRELOAD"] == "/usr/lib/libasan.so"
    assert env_missing["CBTS_TORCH_DISPATCH_SO"] == ""

    # 4. Opted-out descendant (`sitecustomize.py`) removes ONLY `libcbts_cuda_hook.so` from
    # `LD_PRELOAD`, clears `CBTS_NATIVE_SPOOL_DIR`, and calls `disable_cuda_hook_in_process()`
    injectors_dir = repo_root / "jenkins" / "scripts" / "cbts" / "cbts_injectors"
    cbts_dir = repo_root / "jenkins" / "scripts" / "cbts"
    optout_out = subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            (
                "import os, sys; "
                f"sys.path[:0] = [{str(injectors_dir)!r}, {str(cbts_dir)!r}]; "
                "sys.orig_argv = ['python3', '-m', 'pip', 'install', 'pkg']; "
                "sys.argv = ['/usr/bin/pip', 'install', 'pkg']; "
                "import cbts.coverage.collection.native_runtime as nr; "
                "called = []; nr.disable_cuda_hook_in_process = lambda: called.append(True); "
                "import sitecustomize; "
                "print(json.dumps({"
                "'ld_preload': os.environ.get('LD_PRELOAD'), "
                "'cov_cfg': os.environ.get('CBTS_COVERAGE_CONFIG'), "
                "'spool_dir': os.environ.get('CBTS_NATIVE_SPOOL_DIR'), "
                "'disabled_in_proc': bool(called)"
                "}))"
            ).replace("json.dumps", "__import__('json').dumps"),
        ],
        cwd=tmp_path,
        env={
            **os.environ,
            "LD_PRELOAD": "/tmp/cbts_native/libcbts_cuda_hook.so:/usr/lib/libasan.so",
            "CBTS_COVERAGE_CONFIG": str(cov_cfg),
            "CBTS_NATIVE_SPOOL_DIR": str(tmp_path),
        },
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    optout_res = json.loads(optout_out)
    assert optout_res == {
        "ld_preload": "/usr/lib/libasan.so",
        "cov_cfg": None,
        "spool_dir": None,
        "disabled_in_proc": True,
    }

    k8s_impl_body = _extract_groovy_function_body(test_groovy_text, "runLLMTestlistOnPlatformImpl")
    sbatch_impl_body = _extract_groovy_function_body(test_groovy_text, "runLLMTestlistWithSbatch")
    assert "${cbtsRunTestsPrefix}python3 ${llmSrc}/jenkins/scripts/run_tests.py" in k8s_impl_body
    assert "testEnvironment +=" not in k8s_impl_body.split("if (infraDryRun)", 1)[0]
    for watcher_body in (k8s_impl_body, sbatch_impl_body):
        m_watcher_sh = re.search(
            r'(_wpl="";[^\n]+\n\s*env -u LD_PRELOAD[^\n]+?)bash \'\$', watcher_body
        )
        assert m_watcher_sh is not None
        watcher_prefix_sh = m_watcher_sh.group(1).replace("\\$", "$").replace("\\\\", "\\")
        for shell_bin in ("sh", "bash"):
            for in_pl, exp_pl in (
                (
                    "/tmp/cbts_native/libcbts_cuda_hook.so:/usr/lib/libasan.so",
                    "/usr/lib/libasan.so",
                ),
                ("/tmp/cbts_native/libcbts_cuda_hook.so", None),
            ):
                w_env_json = subprocess.run(
                    [
                        shell_bin,
                        "-c",
                        watcher_prefix_sh
                        + (
                            f'{sys.executable} -c "import json, os; print(json.dumps({{k: '
                            f"os.environ.get(k) for k in ('LD_PRELOAD', 'CBTS_NATIVE_SPOOL_DIR', "
                            f"'CBTS_SPAWN_TOKEN', 'CBTS_TORCH_DISPATCH_SO')}}))\""
                        ),
                    ],
                    env={
                        **os.environ,
                        "LD_PRELOAD": in_pl,
                        "CBTS_NATIVE_SPOOL_DIR": str(tmp_path),
                        "CBTS_SPAWN_TOKEN": "999_1_dead",
                        "CBTS_TORCH_DISPATCH_SO": "/tmp/cbts_native/_cbts_torch_dispatch.so",
                    },
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout.strip()
                assert json.loads(w_env_json) == {
                    "LD_PRELOAD": exp_pl,
                    "CBTS_NATIVE_SPOOL_DIR": None,
                    "CBTS_SPAWN_TOKEN": None,
                    "CBTS_TORCH_DISPATCH_SO": None,
                }

    fat_body = _extract_groovy_function_body(test_groovy_text, "computeFatSqshPath")
    assert "replaceAll(/^bolted-/" not in fat_body
    m_pkg = re.search(
        r"def\s+packageTag\s*=\s*llmTarArtifactPath\.tokenize\('/'\)\[-1\]\s*\n\s*([^\n]+)",
        fat_body,
    )
    assert m_pkg is not None and m_pkg.group(1).strip() == (
        r".replaceAll(/\.tar\.gz$/, '').replaceAll(/[^A-Za-z0-9._-]/, '_')"
    )

    def _eval_fat_sqsh(tar_artifact_path: str) -> str:
        pkg_tag = re.sub(
            r"[^A-Za-z0-9._-]",
            "_",
            re.sub(r"\.tar\.gz$", "", tar_artifact_path.split("/")[-1]),
        )
        return f"/scratch/fat-commit-12345678-image-abcdef01-{pkg_tag}-script-87654321.sqsh"

    assert _eval_fat_sqsh("art/TensorRT-LLM-GH200.tar.gz") != _eval_fat_sqsh(
        "art/bolted-TensorRT-LLM-GH200.tar.gz"
    )
    assert "bolted-TensorRT-LLM-GH200" in _eval_fat_sqsh("art/bolted-TensorRT-LLM-GH200.tar.gz")


def test_make_coveragerc_publishes_prebuilt_or_compiled_probe_atomically(tmp_path: Path) -> None:
    script = (
        _resolve_cbts_repo_root()
        / "jenkins/scripts/cbts/cbts/coverage/collection/make_coveragerc.sh"
    )
    out = tmp_path / "probes"
    prebuilt = tmp_path / "prebuilt"
    prebuilt.mkdir()
    import platform as _plat_mk
    import struct as _st_mk

    _em_mk = 183 if _plat_mk.machine().lower() in ("aarch64", "arm64") else 62
    _pb_elf = (
        b"\x7fELF\x02\x01\x01"
        + b"\x00" * 9
        + _st_mk.pack("<HH", 3, _em_mk)
        + b"prebuilt".ljust(44, b"\x00")
    )
    (prebuilt / "_cbts_torch_dispatch.so").write_bytes(_pb_elf)
    cc = tmp_path / "cc"
    cc.write_text(
        '#!/bin/bash\nset -eu\nwhile [ "$1" != "-o" ]; do shift; done\nprintf compiled > "$2"\n',
        encoding="utf-8",
    )
    cc.chmod(0o755)
    stage = tmp_path / "stage"
    cleared_keys = {"CBTS_REQUIRE_NATIVE_PROBES", "CBTS_EXTERNAL_WHEEL", "CBTS_EXPECTED_COMMIT"}
    base_env = {k: v for k, v in os.environ.items() if k not in cleared_keys}
    result = subprocess.run(
        ["bash", str(script)],
        env={
            **base_env,
            "CC": str(cc),
            "CBTS_NATIVE_DIR": str(out),
            "CBTS_PREBUILT_NATIVE_DIR": str(prebuilt),
            "JOB_WORKSPACE": str(stage),
            "TRTLLM_WHEEL_PATH": "/wheel",
            "STAGE_NAME": "unit",
        },
        capture_output=True,
        text=True,
        check=True,
    )
    config = stage / ".coveragerc"
    assert result.stdout.strip() == str(config)
    assert "/wheel" in config.read_text(encoding="utf-8")
    assert (out / "libcbts_cuda_hook.so").read_bytes() == b"compiled"
    assert (out / "_cbts_torch_dispatch.so").read_bytes() == _pb_elf
    assert not list(out.glob(".tmp-*"))

    # A package build must ignore existing worker state and never ship a failed probe.
    repo_root = _resolve_cbts_repo_root()
    build = (repo_root / "jenkins/Build.groovy").read_text(encoding="utf-8")
    snippet = re.search(r'if \(cbtsGraphArch\) \{\s*sh """(.*?)"""', build, re.DOTALL)
    assert snippet is not None
    package = tmp_path / "TensorRT-LLM/attribution/cbts_native"
    package.mkdir(parents=True)
    (tmp_path / "torch.py").write_text("raise ImportError('unavailable')\n", encoding="utf-8")
    (package / "_cbts_torch_dispatch.so").write_bytes(b"stale")
    subprocess.run(
        [
            "bash",
            "-ec",
            snippet.group(1).replace("${LLM_ROOT}", str(repo_root)).replace("\\\\", "\\"),
        ],
        cwd=tmp_path,
        env={
            **os.environ,
            "CC": str(cc),
            "CBTS_NATIVE_DIR": str(out),
            "CBTS_PREBUILT_NATIVE_DIR": str(prebuilt),
            "CBTS_EXTERNAL_WHEEL": "true",
        },
        check=True,
    )
    assert list(package.iterdir()) == [package / "libcbts_cuda_hook.so"]
    assert (package / "libcbts_cuda_hook.so").read_bytes() == b"compiled"
    assert (out / "_cbts_torch_dispatch.so").read_bytes() == _pb_elf


def test_probe_preparation_discards_partial_copies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cbts.coverage.collection import native_runtime

    target = tmp_path / "probe.so"
    target.write_bytes(b"live")
    prebuilt = tmp_path / "prebuilt"
    prebuilt.mkdir()
    import platform as _plat_pr
    import struct as _st_pr

    _em_pr = 183 if _plat_pr.machine().lower() in ("aarch64", "arm64") else 62
    (prebuilt / target.name).write_bytes(
        b"\x7fELF\x02\x01\x01"
        + b"\x00" * 9
        + _st_pr.pack("<HH", 3, _em_pr)
        + b"replacement".ljust(44, b"\x00")
    )

    def fail_copy(src: Path, tmp: Path) -> None:
        tmp.write_bytes(b"partial")
        raise OSError("interrupted copy")

    def build(path: Path) -> Path:
        assert path.read_bytes() == b"live"
        assert not list(tmp_path.glob(".tmp-*"))
        path.write_bytes(b"rebuilt")
        return path

    monkeypatch.setattr(native_runtime.shutil, "copyfile", fail_copy)
    native_runtime._install_probe(target, [prebuilt], build)
    assert target.read_bytes() == b"rebuilt"


def test_groovy_pipeline_native_wiring() -> None:
    import re

    repo_root = Path(__file__).resolve().parents[4]
    mr_groovy = (repo_root / "jenkins" / "L0_MergeRequest.groovy").read_text(encoding="utf-8")
    assert re.search(r'@Field\s*\n\s*def\s+CBTS_NATIVE_MODE\s*=\s*"off"', mr_groovy)
    assert "--list-needed-diffs${nativeArgs}" in mr_groovy
    assert "python3 -m cbts.command main cbts_input.json${nativeArgs}" in mr_groovy
    assert " --coverage-db-meta '${coverageDb.meta}'" in mr_groovy
    assert " --coverage-db '${coverageDb.path}'" in mr_groovy
    assert 'def prepDir = "cbts_cov_${UUID.randomUUID().toString()}"' in mr_groovy
    assert "--prepare '${prepDir}' --paths-json cbts_coverage_residual.json" in mr_groovy
    assert "python3 -m cbts.command coverage selection audit --db '${ready.path}'" in mr_groovy
    assert "if (!pinnedCommitPair)" in mr_groovy
    assert (
        "def fetchNativeBuildGraphs(String helper, List<String> archs, String destDir" in mr_groovy
    )
    assert (
        'fetchNativeBuildGraphs(helper, [earlyGraphArch], "cbts-graphs", 120, fetchDeadlineMillis)'
        in mr_groovy
    )
    assert (
        'fetchNativeBuildGraphs(helper, ["x86_64", "aarch64"], "cbts-graphs", 120, fetchDeadlineMillis)'
        in mr_groovy
    )
    assert "def extractCbtsCoverageInputs(String covDir" in mr_groovy
    assert "cbts_pystart_spool_only" in mr_groovy
    assert not any(
        "fetch_build_artifact.sh" in ln for ln in mr_groovy.splitlines() if "|| true" in ln
    )

    # Verify the actual collection eligibility gate rejects pre-merge, `/bot run --post-merge`,
    # build-only dispatches (`GEN_POST_MERGE_BUILDS_ONLY`), and any `|| true` override .
    m_fn = re.search(
        r"def\s+isCbtsCoverageCollectionEligible\s*\(\s*testFilter\s*\)\s*\{(.*?)\n\}",
        mr_groovy,
        re.DOTALL,
    )
    assert m_fn is not None, (
        "Missing isCbtsCoverageCollectionEligible gate in L0_MergeRequest.groovy"
    )
    fn_body = m_fn.group(1)
    assert "|| true" not in fn_body
    assert "GEN_POST_MERGE_BUILDS_ONLY" in fn_body
    assert "genPostMergeBuildsOnly" in fn_body
    assert "env.JOB_NAME ==~ /.*PostMerge.*/" in fn_body
    assert 'runMode == "release_check"' in fn_body
    assert "isReleaseCheckMode" not in fn_body
    assert _groovy_assignment_rhs_list(
        mr_groovy,
        r"testFilter\[\s*(?:\(\s*CBTS_COVERAGE\s*\)|CBTS_COVERAGE|['\"]cbts_coverage['\"])\s*\]",
    ) == ["false", "isCbtsCoverageCollectionEligible(testFilter)"]
    assert _groovy_assignment_rhs_list(
        mr_groovy,
        r"globalVars\[\s*(?:\(\s*CBTS_COVERAGE_COLLECTION\s*\)|CBTS_COVERAGE_COLLECTION|['\"]cbts_coverage_collection['\"])\s*\]",
    ) == ['testFilter[(CBTS_COVERAGE)] ? "true" : "false"']
    upload_arch_fn = _extract_groovy_function_body(mr_groovy, "uploadArchCoverage")
    assert upload_arch_fn.lstrip().startswith("if (!testFilter[(CBTS_COVERAGE)])")
    collect_fn = _extract_groovy_function_body(mr_groovy, "collectTestResults")
    assert re.findall(r"if\s*\(\s*testFilter\[\(CBTS_COVERAGE\)\]\s*\)", collect_fn) == [
        "if (testFilter[(CBTS_COVERAGE)])",
        "if (testFilter[(CBTS_COVERAGE)])",
    ]

    build_groovy = (repo_root / "jenkins" / "Build.groovy").read_text(encoding="utf-8")
    assert "@Field\nboolean CBTS_COLLECTION_ENABLED = false" in build_groovy
    assert _groovy_assignment_rhs_list(
        build_groovy, r"(?:boolean\s+|def\s+)?CBTS_COLLECTION_ENABLED"
    ) == ["false", "isCbtsBuildCollectionEnabled(globalVars)"]
    assert "if (cbtsGraphArch && CBTS_COLLECTION_ENABLED && !cbtsBoltReplaced)" in build_groovy
    assert "!BOLT_CONSUME_ENABLED" not in re.findall(r"if\s*\(cbtsGraphArch[^\n]*", build_groovy)[0]
    assert 'UPLOAD_PATH.contains("L0_PostMerge")' not in build_groovy
    assert "|| true" not in re.findall(r"if\s*\(cbtsGraphArch[^\n]*", build_groovy)[0]
    assert 'def cbtsGraphOut = "cbts_native_build_graph_${cbtsGraphArch}.json.gz"' in build_groovy
    assert "def uploadCbtsSidecarArtifacts(" in build_groovy
    assert "TensorRT-LLM-GH200.tar.gz" in build_groovy
    assert "--prebuild TensorRT-LLM/attribution/cbts_native" in build_groovy
    assert "uploadArtifacts(\n                cbtsGraphOut" not in build_groovy

    test_groovy = (repo_root / "jenkins" / "L0_Test.groovy").read_text(encoding="utf-8")
    assert "CBTS_EXTERNAL_WHEEL=" in test_groovy
    assert "CBTS_EXPECTED_COMMIT=" in test_groovy
    assert "CBTS_NATIVE_SPOOL_ZERO_HIT=1" in test_groovy
    assert "CBTS_TORCH_DISPATCH_SO=" in test_groovy
    scripts = repo_root / "jenkins" / "scripts"
    for caller in (
        test_groovy,
        (scripts / "slurm_run.sh").read_text(encoding="utf-8"),
        (scripts / "cbts/cbts/coverage/collection/make_coveragerc.sh").read_text(encoding="utf-8"),
    ):
        assert "python3 -m cbts.coverage.collection.native_runtime" in caller

    # Exercise actual parsed Groovy eligibility & extraction decisions (rejecting `|| true`
    # or path-only gates, pre-merge `/bot run --post-merge`, standalone builds, and noncanonical tars).
    assert DEFAULT_NATIVE_MODE == "off"


def test_extract_retry_junit_without_coverage_and_mpi_unknown_veto(tmp_path: Path) -> None:
    """Verify retry JUnit `<testcase` without coverage taints prior attempt and `unknown` MPI workers vetoes stage."""
    from cbts.coverage.collection.compact_db import merge_databases
    from cbts.coverage.selection.touch_db import TouchDB

    repo_root = _resolve_cbts_repo_root()
    mr_text = (repo_root / "jenkins/L0_MergeRequest.groovy").read_text(encoding="utf-8")
    m_py = re.search(r"python3 - <<'CBTS_EXTRACT_PY'\n(.*?)\nCBTS_EXTRACT_PY", mr_text, re.S)
    assert m_py is not None
    extract_py = m_py.group(1)

    def _add_mem(tf: tarfile.TarFile, name: str, data: bytes) -> None:
        ti = tarfile.TarInfo(name=name)
        ti.size = len(data)
        tf.addfile(ti, io.BytesIO(data))

    def _exec_extract(ws: Path) -> dict[str, int]:
        cov = ws / "cov"
        out = subprocess.check_output(
            [sys.executable, "-c", extract_py],
            cwd=str(ws),
            env={**os.environ, "CBTS_EXTRACT_COV_DIR": str(cov)},
            text=True,
        )
        return json.loads(out.strip().splitlines()[-1])

    # 1. Retry archive with `<testcase` JUnit XML and zero coverage files taints attempt-1 stage
    ws1 = tmp_path / "junit_miss_ws"
    ws1.mkdir()
    a1_sq = tmp_path / "a1.sqlite"
    write_leaf_database(
        str(a1_sq),
        stage="DGX_H100-PyTorch-1",
        process_uid="h100/p1",
        touches={"t1": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:k1")}},
        outcomes={"t1": "passed"},
        diagnostics={
            "h100/p1": {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_torch_probe": "1",
                "cbts_cuda_dlsym": "1",
            }
        },
    )
    with tarfile.open(ws1 / "results-DGX_H100-PyTorch-1.tar.gz", "w:gz") as tf:
        tf.add(a1_sq, arcname="DGX_H100-PyTorch-1/cbts/.cbtscov.DGX_H100-PyTorch-1.p1.sqlite")
    with tarfile.open(ws1 / "results-DGX_H100-PyTorch-1-attempt-2.tar.gz", "w:gz") as tf:
        _add_mem(
            tf,
            "DGX_H100-PyTorch-1/results.xml",
            b'<testsuite><testcase classname="s" name="t2"/></testsuite>',
        )
    assert _exec_extract(ws1)["sqlite_count"] == 1
    g_p = ws1 / "g.json.gz"
    NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={"cpp/k1.cu"},
        object_files={"k1.o": {"cpp/k1.cu"}},
        portal_to_objects={"cuda_kernel:k1": {"k1.o"}},
    ).save_json_gz(g_p)
    m1_p = ws1 / "merged1.sqlite"
    with merge_databases(list((ws1 / "cov").glob(".cbtscov.*.sqlite")), m1_p) as mcon:
        r1_j = json.loads((ws1 / "cov/.cbts_stage_roster.json").read_text("utf-8"))
        cbts_pystart_report.flatten_native_portals_into_sqlite(mcon, g_p, expected_roster=r1_j)
        assert TouchDB(mcon).native_covered_stages() == frozenset()
        assert TouchDB(mcon).incomplete_capture_tests() == set()

    # 2. `cbts_expected_mpi_workers = "unknown"` marks archive unverified
    ws2 = tmp_path / "mpi_unk_ws"
    ws2.mkdir()
    mu_sq = tmp_path / "mu.sqlite"
    write_leaf_database(
        str(mu_sq),
        stage="DGX_H100-PyTorch-1",
        process_uid="h100/m1",
        touches={"t1": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:k1")}},
        outcomes={"t1": "passed"},
        diagnostics={
            "h100/m1": {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_torch_probe": "1",
                "cbts_cuda_dlsym": "1",
                "cbts_expected_mpi_workers": "unknown",
            }
        },
    )
    with tarfile.open(ws2 / "results-DGX_H100-PyTorch-1.tar.gz", "w:gz") as tf:
        tf.add(mu_sq, arcname="DGX_H100-PyTorch-1/cbts/.cbtscov.DGX_H100-PyTorch-1.p1.sqlite")
    assert _exec_extract(ws2)["sqlite_count"] == 1
    m2_p = ws2 / "merged2.sqlite"
    with merge_databases(list((ws2 / "cov").glob(".cbtscov.*.sqlite")), m2_p) as mcon2:
        r2_j = json.loads((ws2 / "cov/.cbts_stage_roster.json").read_text("utf-8"))
        cbts_pystart_report.flatten_native_portals_into_sqlite(mcon2, g_p, expected_roster=r2_j)
        assert TouchDB(mcon2).native_covered_stages() == frozenset()

    # 3. Corrupt retry archive or depth-3 `<stage>/junit/results.xml` without coverage vetoes
    # stage without polluting Python
    for sub_nm, mk_retry in (
        ("corrupt_retry", lambda p: p.write_bytes(b"corrupt_tar_bytes")),
        (
            "depth3_junit",
            lambda p: (
                lambda tf_d: (
                    _add_mem(
                        tf_d,
                        "DGX_H100-PyTorch-1/junit/results.xml",
                        b'<testsuite><testcase classname="s" name="t2"/></testsuite>',
                    ),
                    tf_d.close(),
                )
            )(tarfile.open(p, "w:gz")),
        ),
    ):
        ws_c = tmp_path / sub_nm
        ws_c.mkdir()
        with tarfile.open(ws_c / "results-DGX_H100-PyTorch-1.tar.gz", "w:gz") as tf_ok:
            tf_ok.add(
                a1_sq, arcname="DGX_H100-PyTorch-1/cbts/.cbtscov.DGX_H100-PyTorch-1.p1.sqlite"
            )
        mk_retry(ws_c / "results-DGX_H100-PyTorch-1-attempt-2.tar.gz")
        assert _exec_extract(ws_c)["sqlite_count"] == 1
        mc_p = ws_c / "merged.sqlite"
        with merge_databases(list((ws_c / "cov").glob(".cbtscov.*.sqlite")), mc_p) as mc_con:
            rc_j = json.loads((ws_c / "cov/.cbts_stage_roster.json").read_text("utf-8"))
            cbts_pystart_report.flatten_native_portals_into_sqlite(
                mc_con, g_p, expected_roster=rc_j
            )
            assert TouchDB(mc_con).native_covered_stages() == frozenset()
            assert TouchDB(mc_con).incomplete_capture_tests() == set()

    # 4. `junit_family=legacy` JUnit XML (`classname` + same leaf `name="test_smoke"` across
    # `u.test_a` vs `u.test_b`) catches subset rerun
    ws_lg = tmp_path / "legacy_junit_subset"
    ws_lg.mkdir()
    lg_nf = tmp_path / "lg_nf.sqlite"
    write_leaf_database(
        str(lg_nf),
        stage="DGX_H100-PyTorch-1",
        process_uid="h100/lg1",
        touches={
            "u/test_a.py::test_smoke": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:k1")},
            "u/test_b.py::test_smoke": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:k1")},
        },
        outcomes={"u/test_a.py::test_smoke": "passed", "u/test_b.py::test_smoke": "failed"},
        diagnostics={
            "h100/lg1": {"cbts_cuda_probe": "1", "cbts_torch_probe": "1", "cbts_cuda_dlsym": "1"}
        },
    )
    lg_a2 = tmp_path / "lg_a2.sqlite"
    write_leaf_database(
        str(lg_a2),
        stage="DGX_H100-PyTorch-1",
        process_uid="h100/lg2",
        touches={"u/test_a.py::test_smoke": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:k1")}},
        outcomes={"u/test_a.py::test_smoke": "passed"},
        diagnostics={
            "h100/lg2": {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_torch_probe": "1",
                "cbts_cuda_dlsym": "1",
            }
        },
    )
    with tarfile.open(ws_lg / "results-DGX_H100-PyTorch-1.tar.gz", "w:gz") as tf1:
        tf1.add(lg_nf, arcname="DGX_H100-PyTorch-1/cbts/.cbtscov.DGX_H100-PyTorch-1.p1.sqlite")
        _add_mem(
            tf1,
            "DGX_H100-PyTorch-1/superseded-results.xml",
            (
                b'<testsuite><testcase classname="DGX_H100-PyTorch-1.u.test_a" nam'
                b'e="test_smoke"/><testcase classname="DGX_H100-PyTorch-1.u.test_b'
                b'" name="test_smoke"><failure/></testcase></testsuite>'
            ),
        )
    with tarfile.open(ws_lg / "results-DGX_H100-PyTorch-1-attempt-2.tar.gz", "w:gz") as tf2:
        tf2.add(
            lg_a2,
            arcname="DGX_H100-PyTorch-1/cbts-attempt-2/.cbtscov.DGX_H100-PyTorch-1.p1-attempt-2.sqlite",
        )
        _add_mem(
            tf2,
            "DGX_H100-PyTorch-1/results.xml",
            b'<testsuite><testcase classname="DGX_H100-PyTorch-1.u.test_a" name="test_smoke"/></testsuite>',
        )
        _add_mem(
            tf2,
            "DGX_H100-PyTorch-1/superseded-results-timeout.xml",
            b'<testsuite><testcase classname="DGX_H100-PyTorch-1.u.test_dead" name="test_dead"/></testsuite>',
        )
    assert _exec_extract(ws_lg)["sqlite_count"] == 1
    mlg_p = ws_lg / "merged_lg.sqlite"
    with merge_databases(list((ws_lg / "cov").glob(".cbtscov.*.sqlite")), mlg_p) as mlg_con:
        rlg_j = json.loads((ws_lg / "cov/.cbts_stage_roster.json").read_text("utf-8"))
        assert "u/test_b.py::test_smoke" in rlg_j["stages"]["DGX_H100-PyTorch-1"]["leaves"]
        cbts_pystart_report.flatten_native_portals_into_sqlite(mlg_con, g_p, expected_roster=rlg_j)
        assert TouchDB(mlg_con).native_covered_stages() == frozenset()

    # 5. Non-CBTS stage archives (`A30-CPP-Post-Merge-1`,
    # `GB200-8_GPUs-2_Nodes-PyTorch-Post-Merge-1`, `*PerfSanity*`) and `-cbts` XML-before-SQLite
    # order must NOT veto healthy CBTS stages
    ws_mix = tmp_path / "mix_non_cbts"
    ws_mix.mkdir()
    ok_cbts_sq = tmp_path / "ok_cbts.sqlite"
    write_leaf_database(
        str(ok_cbts_sq),
        stage="DGX_H100-PyTorch-1",
        process_uid="h100/ok",
        touches={"u/test_a.py::test_smoke": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:k1")}},
        outcomes={"u/test_a.py::test_smoke": "passed"},
        diagnostics={
            "h100/ok": {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_torch_probe": "1",
                "cbts_cuda_dlsym": "1",
            }
        },
    )
    with tarfile.open(ws_mix / "results-DGX_H100-PyTorch-1-cbts.tar.gz", "w:gz") as tf_cbts:
        _add_mem(
            tf_cbts,
            "DGX_H100-PyTorch-1/results.xml",
            b'<testsuite><testcase classname="DGX_H100-PyTorch-1.u.test_a" name="test_smoke"/></testsuite>',
        )
        tf_cbts.add(
            ok_cbts_sq, arcname="DGX_H100-PyTorch-1/cbts/.cbtscov.DGX_H100-PyTorch-1.p1.sqlite"
        )
    for non_st in (
        "A30-CPP-Post-Merge-1",
        "GB200-8_GPUs-2_Nodes-PyTorch-Post-Merge-1",
        "DGX_H100-PerfSanity-1",
        "DGX_H100-FMHA-Post-Merge-1",
        "CPU-AgentFlow-UnitTest",
        "CPU-Build_Docs",
    ):
        with tarfile.open(ws_mix / f"results-{non_st}.tar.gz", "w:gz") as tf_nc:
            _add_mem(
                tf_nc,
                f"{non_st}/results.xml",
                b'<testsuite><testcase classname="gtest" name="t_cpp"/></testsuite>',
            )
    assert _exec_extract(ws_mix)["sqlite_count"] == 1
    mmix_p = ws_mix / "merged_mix.sqlite"
    with merge_databases(list((ws_mix / "cov").glob(".cbtscov.*.sqlite")), mmix_p) as mmix_con:
        rmix_j = json.loads((ws_mix / "cov/.cbts_stage_roster.json").read_text("utf-8"))
        assert "*" not in rmix_j["vetoed_stages"]
        assert not (
            set(rmix_j["vetoed_stages"])
            & {
                "A30-CPP-Post-Merge-1",
                "GB200-8_GPUs-2_Nodes-PyTorch-Post-Merge-1",
                "DGX_H100-PerfSanity-1",
                "CPU-AgentFlow-UnitTest",
                "CPU-Build_Docs",
            }
        )
        assert "DGX_H100-FMHA-Post-Merge-1" in rmix_j["vetoed_stages"]
        cbts_pystart_report.flatten_native_portals_into_sqlite(
            mmix_con, g_p, expected_roster=rmix_j
        )
        assert TouchDB(mmix_con).native_covered_stages() == frozenset({"DGX_H100-PyTorch-1"})

    # 6. Multi-split stage where split-2 produced 0 SQLite files (`DGX_H100-PyTorch-2` in
    # `vetoed_stages`) must veto sibling `DGX_H100-PyTorch-1`
    ws_sp2 = tmp_path / "split2_zero_sq"
    ws_sp2.mkdir()
    with tarfile.open(ws_sp2 / "results-DGX_H100-PyTorch-1.tar.gz", "w:gz") as tf_s1:
        _add_mem(
            tf_s1,
            "DGX_H100-PyTorch-1/results.xml",
            b'<testsuite><testcase classname="DGX_H100-PyTorch-1.u.test_a" name="test_smoke"/></testsuite>',
        )
        tf_s1.add(
            ok_cbts_sq, arcname="DGX_H100-PyTorch-1/cbts/.cbtscov.DGX_H100-PyTorch-1.p1.sqlite"
        )
    with tarfile.open(ws_sp2 / "results-DGX_H100-PyTorch-2.tar.gz", "w:gz") as tf_s2:
        _add_mem(
            tf_s2,
            "DGX_H100-PyTorch-2/results.xml",
            b'<testsuite><testcase classname="DGX_H100-PyTorch-2.u.test_b" name="test_other"/></testsuite>',
        )
    assert _exec_extract(ws_sp2)["sqlite_count"] == 1
    with merge_databases(
        list((ws_sp2 / "cov").glob(".cbtscov.*.sqlite")), ws_sp2 / "m_sp2.sqlite"
    ) as msp2_con:
        rsp2_j = json.loads((ws_sp2 / "cov/.cbts_stage_roster.json").read_text("utf-8"))
        cbts_pystart_report.flatten_native_portals_into_sqlite(
            msp2_con, g_p, expected_roster=rsp2_j
        )
        assert TouchDB(msp2_con).native_covered_stages() == frozenset()

    # 7. Retry archive with `.inflight.spool` (no SQLite) and `-Post-Merge` archive with corrupt
    # `.sqlite` must veto stage
    ws_isp = tmp_path / "retry_inflight_spool"
    ws_isp.mkdir()
    ok_pm_sq = tmp_path / "ok_pm.sqlite"
    write_leaf_database(
        str(ok_pm_sq),
        stage="DGX_H100-PyTorch-Post-Merge-1",
        process_uid="h100_pm/p1",
        touches={"u/test_a.py::test_smoke": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:k1")}},
        outcomes={"u/test_a.py::test_smoke": "passed"},
        diagnostics={
            "h100_pm/p1": {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_torch_probe": "1",
                "cbts_cuda_dlsym": "1",
            }
        },
    )
    with tarfile.open(
        ws_isp / "results-DGX_H100-PyTorch-Post-Merge-1-attempt-1.tar.gz", "w:gz"
    ) as tf_i1:
        _add_mem(
            tf_i1,
            "DGX_H100-PyTorch-Post-Merge-1/results.xml",
            b'<testsuite><testcase classname="DGX_H100-PyTorch-Post-Merge-1.u.test_a" name="test_smoke"/></testsuite>',
        )
        tf_i1.add(
            ok_pm_sq,
            arcname="DGX_H100-PyTorch-Post-Merge-1/cbts/.cbtscov.DGX_H100-PyTorch-Post-Merge-1.p1.sqlite",
        )
    with tarfile.open(
        ws_isp / "results-DGX_H100-PyTorch-Post-Merge-1-attempt-2.tar.gz", "w:gz"
    ) as tf_i2:
        _add_mem(
            tf_i2,
            "DGX_H100-PyTorch-Post-Merge-1/cbts/.cbtsnative.inflight.p9.spool",
            b"STAGE\tDGX_H100-PyTorch-Post-Merge-1\n",
        )
    with tarfile.open(ws_isp / "results-DGX_H100-PyTorch-1.tar.gz", "w:gz") as tf_i3:
        _add_mem(
            tf_i3,
            "DGX_H100-PyTorch-1/results.xml",
            b'<testsuite><testcase classname="DGX_H100-PyTorch-1.u.test_a" name="test_smoke"/></testsuite>',
        )
        tf_i3.add(
            ok_cbts_sq, arcname="DGX_H100-PyTorch-1/cbts/.cbtscov.DGX_H100-PyTorch-1.p1.sqlite"
        )
    assert _exec_extract(ws_isp)["sqlite_count"] == 2
    with merge_databases(
        list((ws_isp / "cov").glob(".cbtscov.*.sqlite")), ws_isp / "m_isp.sqlite"
    ) as misp_con:
        risp_j = json.loads((ws_isp / "cov/.cbts_stage_roster.json").read_text("utf-8"))
        cbts_pystart_report.flatten_native_portals_into_sqlite(
            misp_con, g_p, expected_roster=risp_j
        )
        assert TouchDB(misp_con).native_covered_stages() == frozenset({"DGX_H100-PyTorch-1"})

    ws_pmc = tmp_path / "pm_corrupt_sq"
    ws_pmc.mkdir()
    pm_py_sq = tmp_path / "pm_py.sqlite"
    write_leaf_database(
        str(pm_py_sq),
        stage="DGX_H100-PyTorch-Post-Merge-1",
        process_uid="h100/pm1",
        touches={
            "u/test_a.py::test_smoke": {
                ("tensorrt_llm/mod.py", "fn"),
                (NATIVE_PORTAL_SENTINEL, "cuda_kernel:k1"),
            }
        },
        outcomes={"u/test_a.py::test_smoke": "passed"},
        diagnostics={
            "h100/pm1": {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_torch_probe": "1",
                "cbts_cuda_dlsym": "1",
            }
        },
    )
    with tarfile.open(ws_pmc / "results-DGX_H100-PyTorch-Post-Merge-1.tar.gz", "w:gz") as tf_p1:
        _add_mem(
            tf_p1,
            "DGX_H100-PyTorch-Post-Merge-1/results.xml",
            b'<testsuite><testcase classname="DGX_H100-PyTorch-Post-Merge-1.u.test_a" name="test_smoke"/></testsuite>',
        )
        tf_p1.add(
            pm_py_sq,
            arcname="DGX_H100-PyTorch-Post-Merge-1/cbts/.cbtscov.DGX_H100-PyTorch-Post-Merge-1.p1.sqlite",
        )
    with tarfile.open(
        ws_pmc / "results-DGX_H100-PyTorch-Post-Merge-1-attempt-2.tar.gz", "w:gz"
    ) as tf_p2:
        _add_mem(
            tf_p2,
            "DGX_H100-PyTorch-Post-Merge-1/cbts-attempt-2/.cbtscov.DGX_H100-PyTorch-Post-Merge-1.bad.sqlite",
            b"SQLite format 3\x00trunc",
        )
    assert _exec_extract(ws_pmc)["sqlite_count"] == 1
    with merge_databases(
        list((ws_pmc / "cov").glob(".cbtscov.*.sqlite")), ws_pmc / "m_pmc.sqlite"
    ) as mpmc_con:
        rpmc_j = json.loads((ws_pmc / "cov/.cbts_stage_roster.json").read_text("utf-8"))
        cbts_pystart_report.flatten_native_portals_into_sqlite(
            mpmc_con, g_p, expected_roster=rpmc_j
        )
        assert TouchDB(mpmc_con).native_covered_stages() == frozenset()
        assert (
            "DGX_H100-PyTorch-Post-Merge-1/u/test_a.py::test_smoke"
            in TouchDB(mpmc_con).incomplete_capture_tests()
        )

    # 8. Multi-split `-Post-Merge` stage family (`GR100-PyTorch-Post-Merge-1` +
    # `GR100-PyTorch-Post-Merge-2` with 0 SQLite) must veto sibling `-Post-Merge-1`
    ws_gr = tmp_path / "gr100_pm_split"
    ws_gr.mkdir()
    gr_sq = tmp_path / "gr1.sqlite"
    write_leaf_database(
        str(gr_sq),
        stage="GR100-PyTorch-Post-Merge-1",
        process_uid="gr/1",
        touches={"u/test_a.py::test_smoke": {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:k1")}},
        outcomes={"u/test_a.py::test_smoke": "passed"},
        diagnostics={
            "gr/1": {
                "cbts_native_final": "1",
                "cbts_cuda_probe": "1",
                "cbts_torch_probe": "1",
                "cbts_cuda_dlsym": "1",
            }
        },
    )
    with tarfile.open(ws_gr / "results-GR100-PyTorch-Post-Merge-1.tar.gz", "w:gz") as tf_g1:
        _add_mem(
            tf_g1,
            "GR100-PyTorch-Post-Merge-1/results.xml",
            b'<testsuite><testcase classname="GR100-PyTorch-Post-Merge-1.u.test_a" name="test_smoke"/></testsuite>',
        )
        tf_g1.add(
            gr_sq,
            arcname="GR100-PyTorch-Post-Merge-1/cbts/.cbtscov.GR100-PyTorch-Post-Merge-1.p1.sqlite",
        )
    with tarfile.open(ws_gr / "results-GR100-PyTorch-Post-Merge-2.tar.gz", "w:gz") as tf_g2:
        _add_mem(
            tf_g2,
            "GR100-PyTorch-Post-Merge-2/results.xml",
            b'<testsuite><testcase classname="GR100-PyTorch-Post-Merge-2.u.test_b" name="test_other"/></testsuite>',
        )
    assert _exec_extract(ws_gr)["sqlite_count"] == 1
    with merge_databases(
        list((ws_gr / "cov").glob(".cbtscov.*.sqlite")), ws_gr / "m_gr.sqlite"
    ) as mgr_con:
        rgr_j = json.loads((ws_gr / "cov/.cbts_stage_roster.json").read_text("utf-8"))
        cbts_pystart_report.flatten_native_portals_into_sqlite(mgr_con, g_p, expected_roster=rgr_j)
        assert TouchDB(mgr_con).native_covered_stages() == frozenset()

    # Same-pod `reusePassedTestResults` carrying over `superseded-results.xml` must not falsely
    # veto sibling splits, while missing failed leaf in `FETCH_ABSENT` retry is caught
    ws_sp_ok = tmp_path / "ws_sp_ok"
    ws_sp_ok.mkdir()
    sp1_a1, sp1_a2, sp2_ok = (
        tmp_path / "sp1_a1.sqlite",
        tmp_path / "sp1_a2.sqlite",
        tmp_path / "sp2_ok.sqlite",
    )
    for p_sq, st_nm, uid_s, t_nm in (
        (sp1_a1, "DGX_H100-PyTorch-1", "h1/a1", "u/test_1.py::test_ok"),
        (sp1_a2, "DGX_H100-PyTorch-1", "h1/a2", "u/test_2.py::test_flaky"),
        (sp2_ok, "DGX_H100-PyTorch-2", "h2/ok", "u/test_3.py::test_sp2"),
    ):
        write_leaf_database(
            str(p_sq),
            stage=st_nm,
            process_uid=uid_s,
            touches={t_nm: {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:k1")}},
            outcomes={
                t_nm: "passed",
                **({"u/test_1.py::test_ok": "skipped"} if p_sq == sp1_a2 else {}),
            },
            diagnostics={
                uid_s: {
                    "cbts_native_final": "1",
                    "cbts_cuda_probe": "1",
                    "cbts_torch_probe": "1",
                    "cbts_cuda_dlsym": "1",
                }
            },
        )
    sup_xml_b = (
        b'<testsuite><testcase classname="DGX_H100-PyTorch-1.u.test_1" nam'
        b'e="test_ok"/><testcase classname="DGX_H100-PyTorch-1.u.test_2" n'
        b'ame="test_flaky"><failure/></testcase></testsuite>'
    )
    with tarfile.open(ws_sp_ok / "results-DGX_H100-PyTorch-1.tar.gz", "w:gz") as tf_s1:
        _add_mem(tf_s1, "DGX_H100-PyTorch-1/superseded-results.xml", sup_xml_b)
        tf_s1.add(sp1_a1, arcname="DGX_H100-PyTorch-1/cbts/.cbtscov.DGX_H100-PyTorch-1.p1.sqlite")
    with tarfile.open(ws_sp_ok / "results-DGX_H100-PyTorch-1-attempt-2.tar.gz", "w:gz") as tf_s2:
        _add_mem(tf_s2, "DGX_H100-PyTorch-1/superseded-results.xml", sup_xml_b)
        _add_mem(
            tf_s2,
            "DGX_H100-PyTorch-1/results-attempt-2.xml",
            (
                b'<testsuite><testcase classname="DGX_H100-PyTorch-1.u.test_1" nam'
                b'e="test_ok"><skipped/></testcase><testcase classname="DGX_H100-P'
                b'yTorch-1.u.test_2" name="test_flaky"/></testsuite>'
            ),
        )
        tf_s2.add(sp1_a1, arcname="DGX_H100-PyTorch-1/cbts/.cbtscov.DGX_H100-PyTorch-1.p1.sqlite")
        tf_s2.add(
            sp1_a2,
            arcname="DGX_H100-PyTorch-1/cbts-attempt-2/.cbtscov.DGX_H100-PyTorch-1.p2.sqlite",
        )
    with tarfile.open(ws_sp_ok / "results-DGX_H100-PyTorch-2.tar.gz", "w:gz") as tf_s3:
        _add_mem(
            tf_s3,
            "DGX_H100-PyTorch-2/results.xml",
            b'<testsuite><testcase classname="DGX_H100-PyTorch-2.u.test_3" name="test_sp2"/></testsuite>',
        )
        tf_s3.add(sp2_ok, arcname="DGX_H100-PyTorch-2/cbts/.cbtscov.DGX_H100-PyTorch-2.p1.sqlite")
    assert _exec_extract(ws_sp_ok)["sqlite_count"] == 3
    with merge_databases(
        list((ws_sp_ok / "cov").glob(".cbtscov.*.sqlite")), ws_sp_ok / "m_sp.sqlite"
    ) as msp_con:
        rsp_j = json.loads((ws_sp_ok / "cov/.cbts_stage_roster.json").read_text("utf-8"))
        assert rsp_j["vetoed_stages"] == []
        cbts_pystart_report.flatten_native_portals_into_sqlite(msp_con, g_p, expected_roster=rsp_j)
        assert "DGX_H100-PyTorch-2" in TouchDB(msp_con).native_covered_stages()

    ws_fa = tmp_path / "ws_fa"
    ws_fa.mkdir()
    with tarfile.open(ws_fa / "results-DGX_H100-PyTorch-1-attempt-2.tar.gz", "w:gz") as tf_fa:
        _add_mem(tf_fa, "DGX_H100-PyTorch-1/superseded-results.xml", sup_xml_b)
        _add_mem(
            tf_fa,
            "DGX_H100-PyTorch-1/results-attempt-2.xml",
            b'<testsuite><testcase classname="DGX_H100-PyTorch-1.u.test_1" name="test_ok"/></testsuite>',
        )
        tf_fa.add(
            sp1_a1,
            arcname="DGX_H100-PyTorch-1/cbts-attempt-2/.cbtscov.DGX_H100-PyTorch-1.p1.sqlite",
        )
    assert _exec_extract(ws_fa)["sqlite_count"] == 1
    with merge_databases(
        list((ws_fa / "cov").glob(".cbtscov.*.sqlite")), ws_fa / "m_fa.sqlite"
    ) as mfa_con:
        rfa_j = json.loads((ws_fa / "cov/.cbts_stage_roster.json").read_text("utf-8"))
        assert "u/test_2.py::test_flaky" in rfa_j["stages"]["DGX_H100-PyTorch-1"]["leaves"]
        cbts_pystart_report.flatten_native_portals_into_sqlite(mfa_con, g_p, expected_roster=rfa_j)
        assert TouchDB(mfa_con).native_covered_stages() == frozenset()
