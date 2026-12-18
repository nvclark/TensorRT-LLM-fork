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
"""Behavioral and structural tests for Jenkins Groovy and Slurm CBTS native wiring."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import sqlite3
import subprocess
import sys
import tarfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

__extra_import_path__ = ["~/jenkins/scripts/cbts"]
from cbts.command.coverage.collection import pystart_report as cbts_pystart_report
from cbts.coverage.collection.compact_db import write_leaf_database
from cbts.coverage.collection.native_build_graph import NativeBuildGraph
from cbts.coverage.collection.native_runtime import NATIVE_PORTAL_SENTINEL, NATIVE_TOUCH_QUALNAME
from cbts.coverage.selection.native_file_selector import DEFAULT_NATIVE_MODE


def _resolve_cbts_repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here.parent, *here.parents):
        if (candidate / "jenkins/L0_MergeRequest.groovy").is_file():
            return candidate
    raise RuntimeError(f"Could not locate repository root from {here}")


@pytest.fixture(autouse=True)
def _enable_sqlite_uri_mode(monkeypatch: pytest.MonkeyPatch) -> None:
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


def _eval_mr_collection_eligible(
    mr_groovy: str,
    *,
    enable_cbts_coverage: bool = True,
    job_name: str = "LLM/main/L0_PostMerge",
    gen_post_merge_builds_only: bool = False,
    param_gen_builds_only: Any = None,
    is_release_check_mode: bool = False,
    run_mode: str = "full",
    x86_test_choice: str = "normal",
    sbsa_test_choice: str = "normal",
    test_filter: dict[str, Any] | None = None,
) -> bool:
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
    ns: dict[str, Any] = {
        "re": re,
        "_to_bool": lambda v: str(v).strip().lower() == "true" if v is not None else False,
        "ENABLE_CBTS_COVERAGE": enable_cbts_coverage,
        "job_name": job_name,
        "GEN_POST_MERGE_BUILDS_ONLY": gen_post_merge_builds_only,
        "param_gen_builds_only": param_gen_builds_only,
        "isReleaseCheckMode": is_release_check_mode,
        "runMode": run_mode,
        "X86_TEST_CHOICE": x86_test_choice,
        "SBSA_TEST_CHOICE": sbsa_test_choice,
        "STAGE_CHOICE_SKIP": "skip",
        "INFRA_DRY_RUN": "infra_dry_run",
        "ENABLE_SKIP_TEST": "enable_skip_test",
        "TEST_STAGE_LIST": "test_stage_list",
        "EXTRA_STAGE_LIST": "extra_stage_list",
        "tf": tf,
    }
    exec(_groovy_bool_body_to_python_fn("def _fn():", _groovy_bool_ops(py_expr)), ns)
    return bool(ns["_fn"]())


def _eval_build_extraction_and_sidecars(
    build_groovy: str,
    *,
    tar_name: str,
    job_name: str = "LLM/main/Build-x86_64",
    upload_path: str = "sw-tensorrt-generic/llm-artifacts/LLM/main/Build-x86_64/42",
    parent_global_vars: dict[str, Any] | None = None,
) -> tuple[bool, str, dict[str, str]]:
    del job_name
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

    ns_gate: dict[str, Any] = {"re": re, "UPLOAD_PATH": upload_path, "ARTIFACT_PATH": upload_path}
    exec(
        _groovy_bool_body_to_python_fn(
            "def _gate_fn(mergedGlobalVars):", _groovy_bool_ops(gate_expr)
        ),
        ns_gate,
    )
    m_assign = re.search(r"^\s*CBTS_COLLECTION_ENABLED\s*=\s*(.+)$", build_groovy, re.M)
    assert m_assign is not None
    assign_expr = _groovy_bool_ops(re.sub(r"//.*", "", m_assign.group(1)).strip())
    collection_enabled = bool(
        eval(
            assign_expr,
            {
                "isCbtsBuildCollectionEnabled": ns_gate["_gate_fn"],
                "globalVars": merged_gv,
            },
        )
    )

    run_body = _extract_groovy_function_body(build_groovy, "runLLMBuild")
    m_ext = re.search(
        r"if\s*\(([^\n]*cbtsGraphArch[^\n]*)\)\s*\{\s*\n\s*def\s+cbtsGraphOut", run_body
    )
    assert m_ext is not None
    ext_cond = _groovy_bool_ops(m_ext.group(1))
    # Verify all 4 (BOLT_CONSUME_ENABLED, BOLT_PUBLISH_VARIANT) quadrants: only in-place canonical rewrite
    # (BOLT_CONSUME_ENABLED=True, BOLT_PUBLISH_VARIANT=False) withholds graph extraction (#70).
    base_env = {
        "cbtsGraphArch": cbts_graph_arch,
        "CBTS_COLLECTION_ENABLED": collection_enabled,
        "UPLOAD_PATH": upload_path,
        "ARTIFACT_PATH": upload_path,
    }
    would_extract = bool(
        eval(ext_cond, {**base_env, "BOLT_CONSUME_ENABLED": True, "BOLT_PUBLISH_VARIANT": True})
    )
    if cbts_graph_arch and collection_enabled:
        assert bool(
            eval(ext_cond, {**base_env, "BOLT_CONSUME_ENABLED": False, "BOLT_PUBLISH_VARIANT": False})
        )
        assert not bool(
            eval(ext_cond, {**base_env, "BOLT_CONSUME_ENABLED": True, "BOLT_PUBLISH_VARIANT": False})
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
    """Verify `#01`, `#03`, `#40`, and `#70` collection and extraction decisions."""
    repo_root = _resolve_cbts_repo_root()
    mr_groovy = (repo_root / "jenkins/L0_MergeRequest.groovy").read_text("utf-8")
    build_groovy = (repo_root / "jenkins/Build.groovy").read_text("utf-8")
    test_groovy = (repo_root / "jenkins/L0_Test.groovy").read_text("utf-8")

    assert _eval_mr_collection_eligible(
        mr_groovy, enable_cbts_coverage=True, job_name="LLM/main/L0_PostMerge"
    )
    for kw in (
        {"enable_cbts_coverage": False, "job_name": "LLM/main/L0_PostMerge"},
        {"job_name": "LLM/main/L0_MergeRequestPR", "test_filter": {"post_merge": True}},
        {"job_name": "LLM/main/L0_GenPostMergeBuilds", "gen_post_merge_builds_only": True},
        {"param_gen_builds_only": "true"},
        {"job_name": "LLM/main/L0_PostMerge_BuildDockerImageSanityTest"},
        {"is_release_check_mode": True},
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
        upload_path=pre_dest,
        parent_global_vars={"job_type": "L0_MergeRequestPR", "cbts_coverage_collection": "false"},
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
    """Verify `#01` standalone sidecar upload and `#70` `build_info.txt` commit check on wheel reuse."""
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
    assert "uploadCbtsSidecarArtifacts(cbtsSidecars)" in build_or_cache
    sidecar_upload_body = _extract_groovy_function_body(build_groovy, "uploadCbtsSidecarArtifacts")
    assert "catch (InterruptedException e)" in sidecar_upload_body
    assert "WARNING: CBTS native build graph upload failed (non-fatal)" in sidecar_upload_body
    run_llm_build = _extract_groovy_function_body(build_groovy, "runLLMBuild")
    assert '"\\$rc" -eq 130' in run_llm_build and '"\\$rc" -eq 143' in run_llm_build

    verify_body = _extract_groovy_function_body(build_groovy, "verifyCachedBuildCommitMatches")
    m_curl = re.search(r"script:\s*'''(.*?)'''", verify_body, re.DOTALL)
    assert m_curl is not None
    curl_script = m_curl.group(1)

    state: dict[str, Any] = {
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

        def _run_reuse_sidecar_flow(expected_commit: str) -> tuple[bool, list[str], list[str]]:
            state["copy_calls"].clear()
            state["head_calls"].clear()
            binfo_tmp = tmp_path / "cached_build_info.txt"
            env = {
                **os.environ,
                "ARTIFACTORY_REQUEST_URL": f"{base_url}/llm-artifacts/reuse/build_info.txt",
                "ARTIFACTORY_REQUEST_NETRC": str(netrc),
                "ARTIFACTORY_BUILD_INFO_FILE": str(binfo_tmp),
                "no_proxy": "127.0.0.1,localhost",
                "NO_PROXY": "127.0.0.1,localhost",
            }
            status = subprocess.run(
                ["bash", "-c", curl_script], env=env, capture_output=True, text=True, check=True
            ).stdout.strip()
            matched = False
            if status == "200" and binfo_tmp.is_file():
                got_sha = _eval_parse_commit_from_build_info(
                    build_groovy, binfo_tmp.read_text("utf-8")
                )
                matched = bool(got_sha) and got_sha.lower() == expected_commit.lower()
            binfo_tmp.unlink(missing_ok=True)
            if matched:
                curl_base = [
                    "curl",
                    "-q",
                    "-sS",
                    "-o",
                    "/dev/null",
                    "-w",
                    "%{http_code}",
                    "--netrc-file",
                    str(netrc),
                ]
                head_url = f"{base_url}/llm-artifacts/reuse/cbts-coverage/native_build_graph_x86_64.json.gz"
                head_rc = subprocess.run(
                    [*curl_base, "--head", head_url],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout.strip()
                if head_rc == "200":
                    g_rel = "cbts-coverage/native_build_graph_x86_64.json.gz"
                    copy_url = f"{base_url}/api/copy/repo/reuse/{g_rel}?to=/repo/new/{g_rel}"
                    subprocess.run(
                        [*curl_base, "--request", "POST", copy_url],
                        env=env,
                        capture_output=True,
                        text=True,
                        check=True,
                    )
            return matched, list(state["head_calls"]), list(state["copy_calls"])

        m1, heads1, copies1 = _run_reuse_sidecar_flow(sha_ok)
        assert m1 and len(heads1) == 1 and len(copies1) == 1

        state["sidecar_head_status"] = 404
        m2, heads2, copies2 = _run_reuse_sidecar_flow(sha_ok)
        assert m2 and len(heads2) == 1 and copies2 == []

        state["sidecar_head_status"] = 200
        state["build_info_body"] = f"commit={sha_stale}\nbranch=main\n"
        assert _run_reuse_sidecar_flow(sha_ok) == (False, [], [])

        state["build_info_body"] = "branch=main\n"
        assert _run_reuse_sidecar_flow(sha_ok) == (False, [], [])

        state["build_info_status"] = 404
        assert _run_reuse_sidecar_flow(sha_ok) == (False, [], [])
    finally:
        server.shutdown()
        server.server_close()


def test_merge_request_reducer_graph_fetch_scope_timeout_and_host_isolation(tmp_path: Path) -> None:
    """Verify `#02` and `#70` scoped graph fetch, timeout, and host-arch isolation."""
    repo_root = _resolve_cbts_repo_root()
    mr_groovy = (repo_root / "jenkins/L0_MergeRequest.groovy").read_text("utf-8")
    fetch_helper = repo_root / "jenkins/scripts/fetch_build_artifact.sh"

    upload_arch_body = _extract_groovy_function_body(mr_groovy, "uploadArchCoverage")
    assert "timeout(time: 15, unit: 'MINUTES')" in upload_arch_body
    early_reader_body = _extract_groovy_block_body(
        upload_arch_body, r"withTestResultsReader\s*\{(?=\s*reader\s*,\s*helper\s*->)"
    )
    assert (
        'fetchNativeBuildGraphs(helper, [earlyGraphArch], "cbts-graphs", 120)' in early_reader_body
    )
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
    fetch_both_call = 'fetchNativeBuildGraphs(helper, ["x86_64", "aarch64"], "cbts-graphs", 120)'
    assert fetch_both_call in cov_timeout_body
    cov_reader_body = _extract_groovy_block_body(
        cov_timeout_body, r"withTestResultsReader\s*\{(?=\s*_\s*,\s*helper\s*->)"
    )
    assert fetch_both_call in cov_reader_body and "pystart-report" not in cov_reader_body
    assert cov_timeout_body.index("withTestResultsReader") < cov_timeout_body.index(
        "pystart-report"
    )

    fetch_fn_body = _extract_groovy_function_body(mr_groovy, "fetchNativeBuildGraphs")
    m_verify = re.search(r'script:\s*"(gzip -t (?:\\.|[^\n\\"])+)"', fetch_fn_body)
    assert m_verify is not None
    verify_template = m_verify.group(1).replace('\\"', '"')

    valid_x86_graph = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={"cpp/tensorrt_llm/kernels/kda.cu"},
        object_files={"kda.o": {"cpp/tensorrt_llm/kernels/kda.cu"}},
        portal_to_objects={"cuda_kernel:kda_kern": {"kda.o"}},
    )
    x86_gz_path = tmp_path / "server_x86.json.gz"
    valid_x86_graph.save_json_gz(x86_gz_path)
    x86_bytes = x86_gz_path.read_bytes()
    x86_sha1 = hashlib.sha1(x86_bytes).hexdigest()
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

        def _fetch_one(garch: str) -> tuple[str, str]:
            art = (
                "sw-tensorrt-generic/llm-artifacts/LLM/main/L0_PostMerge/77/"
                f"cbts-coverage/native_build_graph_{garch}.json.gz"
            )
            dest = dest_dir / f"native_build_graph_{garch}.json.gz"
            dest.unlink(missing_ok=True)
            env = {
                **os.environ,
                "ARTIFACTORY_NETRC": str(netrc),
                "ARTIFACTORY_CREDENTIAL_ID": "test-cred",
                "LLM_ARTIFACTS_AWS_URL": f"http://127.0.0.1:{port}/repo",
                "no_proxy": "127.0.0.1,localhost",
                "NO_PROXY": "127.0.0.1,localhost",
            }
            rc = subprocess.run(
                ["timeout", "30", "bash", str(fetch_helper), art, str(dest)],
                env=env,
                capture_output=True,
                text=True,
            ).returncode
            if rc == 0 and dest.is_file():
                vcmd = verify_template.replace("${destPath}", str(dest)).replace("${garch}", garch)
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
        assert _fetch_one("aarch64") == ("absent", "")

        for bad_bytes, bad_sha in ((corrupt_bytes, corrupt_sha1), (x86_bytes, x86_sha1)):
            artifacts_on_server[arm_key] = (200, bad_bytes, bad_sha)
            assert _fetch_one("aarch64") == ("invalid", "")
            assert not (dest_dir / "native_build_graph_aarch64.json.gz").exists()

        netrc.unlink()
        cov_dir = tmp_path / "cov"
        cov_dir.mkdir()
        t_case = "test_unittests.py::test_unittests_v2[unittest/test_kda.py]"
        diag_ok = {"cbts_native_final": "1", "cbts_cuda_probe": "1", "cbts_cuda_dlsym": "1"}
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
            verified = json.loads(
                dict(con.execute("SELECT key, value FROM meta"))["native_verified_stages_json"]
            )
            assert gh200_native == [] and h100_native == [("cpp/tensorrt_llm/kernels/kda.cu",)]
            assert "DGX_H100-PyTorch-1" in verified and "GH200-PyTorch-1" not in verified
    finally:
        server.shutdown()
        server.server_close()


def test_extract_cbts_coverage_inputs_spool_only_and_retry_dedup(tmp_path: Path) -> None:
    """Verify `#44` and `#70` spool-only stage archive recovery and retry deduplication."""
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
        b"TEST\ttest_unittests.py::test_unittests_v2[unittest/test_child.py]\n"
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
            "SELECT test, file FROM touch_rows WHERE qualname = ?", (NATIVE_TOUCH_QUALNAME,)
        ).fetchall()
        meta = dict(con.execute("SELECT key, value FROM meta"))
        assert rows == [
            (
                "DGX_H100-PyTorch-1/test_unittests.py::test_unittests_v2[unittest/test_child.py]",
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
        diagnostics={"h100/p1": {"cbts_native_final": "1", "cbts_cuda_probe": "1"}},
    )
    with tarfile.open(retry_ws / "results-DGX_H100-PyTorch-1-progress.tar.gz", "w:gz") as tf:
        tf.add(ckpt_tmp, arcname="DGX_H100-PyTorch-1/.cbtscov.DGX_H100-PyTorch-1.p1.sqlite")
    with tarfile.open(retry_ws / "results-DGX_H100-PyTorch-1.tar.gz", "w:gz") as tf:
        tf.add(leaf_tmp, arcname="DGX_H100-PyTorch-1/cbts/.cbtscov.DGX_H100-PyTorch-1.p1.sqlite")
        _add_bytes(tf, "DGX_H100-PyTorch-1/cbts/.cbtsnative.pid99.spool", spool_payload)
    with tarfile.open(retry_ws / "results-DGX_H100-PyTorch-1-attempt-2.tar.gz", "w:gz") as tf:
        _add_bytes(tf, "DGX_H100-PyTorch-1/cbts/.cbtsnative.pid99.spool", spool_payload)
        _add_bytes(
            tf, "DGX_H100-PyTorch-1/cbts-attempt-2/.cbtsnative.pid99-attempt-2.spool", spool_payload
        )

    assert _run_extract(retry_ws) == {"sqlite_count": 1, "spool_count": 1, "dedup_skipped": 2}
    assert (retry_ws / "cov" / ".retry_stage.DGX_H100-PyTorch-1.flag").is_file()

    # K8s pod retry (`-pod-2-attempt-1`, where pod_n=2 and att_n=1) must ALSO be flagged (#27),
    # while a clean single-pod archive must NOT produce any retry flag.
    pod_retry_ws = tmp_path / "pod_retry_ws"
    pod_retry_ws.mkdir()
    with tarfile.open(pod_retry_ws / "results-A100X-PyTorch-1.tar.gz", "w:gz") as tf:
        _add_bytes(tf, "A100X-PyTorch-1/cbts/.cbtsnative.pid1.spool", spool_payload)
    with tarfile.open(pod_retry_ws / "results-DGX_B200-PyTorch-1-pod-2-attempt-1.tar.gz", "w:gz") as tf:
        _add_bytes(tf, "DGX_B200-PyTorch-1/cbts-pod-2-attempt-1/.cbtsnative.pid2.spool", spool_payload)
    assert _run_extract(pod_retry_ws)["spool_count"] == 2
    assert (pod_retry_ws / "cov" / ".retry_stage.DGX_B200-PyTorch-1.flag").is_file()
    assert not (pod_retry_ws / "cov" / ".retry_stage.A100X-PyTorch-1.flag").exists()


def test_clean_worker_probe_wiring_preload_preservation_and_opt_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `#16`, `#40`, and `#70` worker probe wiring, preload preservation, and opt-out."""
    repo_root = _resolve_cbts_repo_root()
    slurm_run_text = (repo_root / "jenkins" / "scripts" / "slurm_run.sh").read_text(
        encoding="utf-8"
    )
    test_groovy_text = (repo_root / "jenkins" / "L0_Test.groovy").read_text(encoding="utf-8")

    # Verify `getPytestBaseCommandLine` exports `CBTS_NATIVE_SPOOL_DIR` (`#16`, `#44`) and sbatch
    # escapes `pytestCommand` (`escapeShellDoubleQuoted`) without expanding `LD_PRELOAD` outside worker
    pytest_cmd_body = _extract_groovy_function_body(test_groovy_text, "getPytestBaseCommandLine")
    assert "CBTS_NATIVE_SPOOL_DIR=${outputPath}" in pytest_cmd_body
    assert "CBTS_ROSTER_DIR=${outputPath}" in pytest_cmd_body
    assert "CBTS_ROSTER_DIR=${WORKSPACE}" not in test_groovy_text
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

    # Fake site-packages with stamped `tensorrt-llm` dist-info metadata (`#70`)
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
    (prebuilt_dir / "libcbts_cuda_hook.so").write_bytes(b"\x7fELF-fake-cuda-hook")
    (prebuilt_dir / "_cbts_torch_dispatch.so").write_bytes(b"\x7fELF-fake-torch-hook")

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
                .replace('${env.gitlabCommit ?: ""}', expected_sha)
                .replace("${skipInstallWheel}", extra_env.get("skipInstallWheel", "false"))
                .replace("\\\\", "\\")
                .replace("\\$", "$")
            )
        out = subprocess.run(
            ["bash", "-c", script],
            env={
                **os.environ,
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
    dispatch.write_bytes(b"second-dir-dispatch")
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

    # 2. Wheel commit mismatch (e.g. stale cached Slurm image) -> probes withheld (`#70`)!
    env_mismatch = _run_worker({"gitlabCommit": "deadbeef" * 5, **inherited})
    assert env_mismatch["LD_PRELOAD"] == "/opt/lib.so:/usr/lib/libasan.so"
    assert env_mismatch["CBTS_TORCH_DISPATCH_SO"] == ""
    assert not (sandbox_native / "libcbts_cuda_hook.so").exists()

    assert _run_worker({**inherited, "skipInstallWheel": "true"}, k8s=True) == env_mismatch
    untouched = {"LD_PRELOAD": "/opt/lib.so", "CBTS_TORCH_DISPATCH_SO": ""}
    assert _run_worker({"coverageConfigFile": "", **untouched}) == untouched

    # 3. Missing prebuilt probes + absent compiler -> does NOT fail setup or Python collection (`#16`)
    (prebuilt_dir / "libcbts_cuda_hook.so").unlink()
    dispatch.unlink()
    (sandbox_native / "libcbts_cuda_hook.so").write_bytes(b"stale")
    env_missing = _run_worker({"gitlabCommit": expected_sha, "LD_PRELOAD": "/usr/lib/libasan.so"})
    assert env_missing["LD_PRELOAD"] == "/usr/lib/libasan.so"
    assert env_missing["CBTS_TORCH_DISPATCH_SO"] == ""

    # 4. Opted-out descendant (`sitecustomize.py`) removes ONLY `libcbts_cuda_hook.so` from
    #    `LD_PRELOAD`, clears `CBTS_NATIVE_SPOOL_DIR`, and calls `disable_cuda_hook_in_process()` (`#16`)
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


def test_make_coveragerc_publishes_prebuilt_or_compiled_probe_atomically(tmp_path: Path) -> None:
    script = (
        _resolve_cbts_repo_root()
        / "jenkins/scripts/cbts/cbts/coverage/collection/make_coveragerc.sh"
    )
    out = tmp_path / "probes"
    prebuilt = tmp_path / "prebuilt"
    prebuilt.mkdir()
    (prebuilt / "_cbts_torch_dispatch.so").write_bytes(b"prebuilt")
    cc = tmp_path / "cc"
    cc.write_text(
        '#!/bin/bash\nset -eu\nwhile [ "$1" != "-o" ]; do shift; done\nprintf compiled > "$2"\n',
        encoding="utf-8",
    )
    cc.chmod(0o755)
    stage = tmp_path / "stage"
    result = subprocess.run(
        ["bash", str(script)],
        env={
            **os.environ,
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
    assert (out / "_cbts_torch_dispatch.so").read_bytes() == b"prebuilt"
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
    assert (out / "_cbts_torch_dispatch.so").read_bytes() == b"prebuilt"


def test_probe_preparation_discards_partial_copies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cbts.coverage.collection import native_runtime

    target = tmp_path / "probe.so"
    target.write_bytes(b"live")
    prebuilt = tmp_path / "prebuilt"
    prebuilt.mkdir()
    (prebuilt / target.name).write_bytes(b"replacement")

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
    assert (
        "def fetchNativeBuildGraphs(String helper, List<String> archs, String destDir" in mr_groovy
    )
    assert 'fetchNativeBuildGraphs(helper, [earlyGraphArch], "cbts-graphs", 120)' in mr_groovy
    assert 'fetchNativeBuildGraphs(helper, ["x86_64", "aarch64"], "cbts-graphs", 120)' in mr_groovy
    assert "def extractCbtsCoverageInputs(String covDir" in mr_groovy
    assert "cbts_pystart_spool_only" in mr_groovy
    assert not any(
        "fetch_build_artifact.sh" in ln for ln in mr_groovy.splitlines() if "|| true" in ln
    )

    # Verify the actual collection eligibility gate rejects pre-merge, `/bot run --post-merge`,
    # build-only dispatches (`GEN_POST_MERGE_BUILDS_ONLY`), and any `|| true` override (#03, #40).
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
    assert re.search(
        r"^\s*testFilter\[\(CBTS_COVERAGE\)\]\s*=\s*isCbtsCoverageCollectionEligible\(testFilter\)\s*$",
        mr_groovy,
        re.M,
    )
    assert re.search(
        r'^\s*globalVars\["cbts_coverage_collection"\]\s*=\s*testFilter\[\(CBTS_COVERAGE\)\]\s*\?\s*"true"\s*:\s*"false"\s*$',
        mr_groovy,
        re.M,
    )

    build_groovy = (repo_root / "jenkins" / "Build.groovy").read_text(encoding="utf-8")
    assert "@Field\nboolean CBTS_COLLECTION_ENABLED = false" in build_groovy
    assert (
        "if (cbtsGraphArch && CBTS_COLLECTION_ENABLED && (!BOLT_CONSUME_ENABLED || BOLT_PUBLISH_VARIANT))"
        in build_groovy
    )
    assert 'UPLOAD_PATH.contains("L0_PostMerge")' not in build_groovy
    assert "|| true" not in re.findall(r"if\s*\(cbtsGraphArch[^\n]*", build_groovy)[0]
    assert 'def cbtsGraphOut = "cbts_native_build_graph_${cbtsGraphArch}.json.gz"' in build_groovy
    assert "def uploadCbtsSidecarArtifacts(" in build_groovy
    assert "TensorRT-LLM-GH200.tar.gz" in build_groovy
    assert "--prebuild TensorRT-LLM/attribution/cbts_native" in build_groovy
    assert "uploadArtifacts(\n                cbtsGraphOut" not in build_groovy

    test_groovy = (repo_root / "jenkins" / "L0_Test.groovy").read_text(encoding="utf-8")
    assert "CBTS_EXTERNAL_WHEEL=" in test_groovy
    assert "CBTS_TORCH_DISPATCH_SO=" in test_groovy
    scripts = repo_root / "jenkins" / "scripts"
    for caller in (
        test_groovy,
        (scripts / "slurm_run.sh").read_text(encoding="utf-8"),
        (scripts / "cbts/cbts/coverage/collection/make_coveragerc.sh").read_text(encoding="utf-8"),
    ):
        assert "python3 -m cbts.coverage.collection.native_runtime" in caller

    # `#40`: Exercise actual parsed Groovy eligibility & extraction decisions (rejecting `|| true`
    # or path-only gates, pre-merge `/bot run --post-merge`, standalone builds, and noncanonical tars).
    assert DEFAULT_NATIVE_MODE == "off"


def test_merge_request_pinned_input_shallow_and_full_clone(tmp_path: Path) -> None:
    """Verify #28: shallow clone merge-base never throws AbortException; full clone pins one (base, head) pair."""
    mr_groovy = (_resolve_cbts_repo_root() / "jenkins/L0_MergeRequest.groovy").read_text("utf-8")
    assert "git merge-base '${pinnedBase ?: 'origin/main'}' '${pinnedHead}' 2>/dev/null || true" in mr_groovy
    m_pin = re.search(r"<<'CBTS_PIN_INPUT_PY'\n(.*?)\nCBTS_PIN_INPUT_PY", mr_groovy, re.DOTALL)
    assert m_pin is not None
    pin_py = m_pin.group(1)

    repo = tmp_path / "repo"
    repo.mkdir()
    git_env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "T",
        "GIT_AUTHOR_EMAIL": "t@e",
        "GIT_COMMITTER_NAME": "T",
        "GIT_COMMITTER_EMAIL": "t@e",
    }
    subprocess.run(["git", "-C", str(repo), "init", "-q"], env=git_env, check=True)
    (repo / "cpp").mkdir()
    (repo / "cpp/a.cpp").write_text("int f() { return 1; }\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "-A"], env=git_env, check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "base"], env=git_env, check=True)
    base_sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    (repo / "cpp/a.cpp").write_text("int f() { return 2; }\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "-A"], env=git_env, check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "head"], env=git_env, check=True)
    head_sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()

    inp = tmp_path / "cbts_input.json"
    inp.write_text(
        json.dumps(
            {
                "changed_files": ["stale/from_mr_api.cpp"],
                "diffs": {"stale/from_mr_api.cpp": "stale"},
                "base_commit": base_sha,
                "head_commit": head_sha,
            }
        ),
        encoding="utf-8",
    )
    subprocess.run(
        [sys.executable, "-c", pin_py],
        env={
            **os.environ,
            "CBTS_PIN_REPO": str(repo),
            "CBTS_PIN_INPUT": str(inp),
            "CBTS_PIN_BASE": base_sha,
            "CBTS_PIN_HEAD": head_sha,
            "CBTS_PIN_PATTERNS": "cpp/**/*.cpp\n",
        },
        check=True,
    )
    pinned = json.loads(inp.read_text(encoding="utf-8"))
    assert pinned["changed_files"] == ["cpp/a.cpp"]
    assert "-int f() { return 1; }" in pinned["diffs"]["cpp/a.cpp"]
    assert "+int f() { return 2; }" in pinned["diffs"]["cpp/a.cpp"]

    shallow = tmp_path / "shallow"
    subprocess.run(
        ["git", "clone", "-q", "--depth", "1", f"file://{repo}", str(shallow)],
        check=True,
    )
    mb_out = subprocess.check_output(
        ["/bin/sh", "-c", f"cd '{shallow}' && git merge-base '{base_sha}' '{head_sha}' 2>/dev/null || true"],
        text=True,
    ).strip()
    assert mb_out == ""
