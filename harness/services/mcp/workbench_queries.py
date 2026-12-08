"""Read-only queries on request-local, already bound workbench services."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from . import Rejection
from .workbench_read import SECTIONS, SOURCES, describe_snapshot, slice_page

PROJECT_READ = "materials.project.read"
COUNTERS = ("project_write_count", "external_write_count", "external_submit_count")
EVIDENCE_QUERY = "materials.scicrucible.query"


def unavailable(code: str) -> dict:
    return {"status": "unavailable", "code": code}


class WorkbenchReads:
    """Bind one request's reader, receipt log and protected literals to its authority."""

    def __init__(
        self,
        project,
        version,
        *,
        server,
        artifacts,
        dataset=None,
        workspace_id="llm-materials",
        protected_literals=(),
    ):
        self.project = project
        self.version = version
        self.workspace_id = workspace_id
        self.server = server
        self.artifacts = artifacts
        self.dataset = dataset
        self.receipts = {}
        # A bound credential reader can discover literals during either grant recheck.
        self.literals = protected_literals

    def call(self, label, capability, data):
        if capability not in (PROJECT_READ, EVIDENCE_QUERY):
            raise Rejection("ACCESS_DENIED", "workbench:read-capability")
        req = {
            "schema_version": 1,
            "request_id": str(uuid4()),
            "capability_id": capability,
            "deadline_at": (datetime.now(UTC) + timedelta(seconds=45)).isoformat(),
            "identity": {
                "schema_version": 1,
                "workspace_id": self.workspace_id,
                "project_id": self.project,
                "expected_binding_version": self.version,
            },
            "input": data,
        }
        raw = self.server.call(capability, req)
        if (
            not isinstance(raw, dict)
            or raw.get("status") not in ("succeeded", "failed", "rejected", "unavailable")
            or raw.get("request_id") != req["request_id"]
            or raw.get("capability_id") != capability
            or type(raw.get("schema_version")) is not int
            or raw["schema_version"] != 1
            or any(type(raw.get(k)) is not int or raw[k] != 0 for k in COUNTERS)
        ):
            raise Rejection("ACCESS_DENIED", "workbench:receipt")
        self.receipts[label] = {
            k: raw[k] for k in ("request_id", "capability_id", "status", *COUNTERS)
        }
        return raw

    def project_read(self, kind, label):
        if kind == "identity":
            expected = self.version
            ref = f"workflow:project/{self.project}/v{expected}"
            data = {"view": kind, "query_scope": {}}
        else:
            entry = self.artifacts.entries.get(kind)
            if not entry:
                raise Rejection("RESOURCE_NOT_FOUND", "artifact:entry", status="unavailable")
            if entry.get("path") != SOURCES[kind][0]:
                raise Rejection("ACCESS_DENIED", "artifact:entry")
            expected = entry["version"]
            ref = f"mcp:workbench/{kind}"
            data = {"view": "artifact", "version": expected, "query_scope": {"artifact_ref": ref}}
        raw = self.call(label, PROJECT_READ, data)
        if raw["status"] != "succeeded":
            code = (raw.get("error") or {}).get("code")
            if code not in {
                "ACCESS_DENIED",
                "RESOURCE_NOT_FOUND",
                "BINDING_VERSION_MISMATCH",
                "CREDENTIAL_UNBOUND",
                "DEADLINE_EXCEEDED",
                "CAPABILITY_UNAVAILABLE",
            }:
                code = "BACKEND_UNAVAILABLE"
            raise Rejection(code, "workbench:read", status="unavailable")
        result = raw.get("result") or {}
        if (
            not isinstance(result, dict)
            or result.get("resource_ref") != ref
            or type(result.get("version")) is not int
            or result["version"] != expected
        ):
            raise Rejection("ACCESS_DENIED", "workbench:resource")
        return {"resource_ref": ref, "version": expected}


def validate_status(command):
    if command == {"name": "status"}:
        return
    if (
        not isinstance(command, dict)
        or command.get("name") != "status"
        or set(command)
        != {
            "name",
            "view",
            "kind",
            "version",
            "ownership_version",
            "sha256",
            "offset",
            "line_limit",
        }
        or command["view"] != "page"
        or command["kind"] not in SECTIONS
    ):
        raise Rejection("INVALID_PARAMETER", "command:page")
    if not isinstance(command["sha256"], str) or not re.fullmatch(
        r"[0-9a-f]{64}", command["sha256"]
    ):
        raise Rejection("INVALID_PARAMETER", "command:sha256")
    for k in ("ownership_version", "version", "line_limit", "offset"):
        n = command[k]
        if (
            type(n) is not int
            or abs(n) > (1 << 53) - 1
            or (k in ("ownership_version", "version") and n < 1)
        ):
            raise Rejection("INVALID_PARAMETER", "command:number")


def read_page(reads, command):
    validate_status(command)
    if command.get("view") != "page":
        raise Rejection("INVALID_PARAMETER", "command:page")
    project, version = reads.project, reads.version
    if command["ownership_version"] != version:
        raise Rejection("BINDING_VERSION_MISMATCH", "identity:version")
    kind = command["kind"]
    reads.project_read("identity", "identity")
    grant = reads.project_read(kind, kind)
    if command["version"] != grant["version"]:
        raise Rejection("CONTENT_CHANGED", "page:version")
    snap = reads.artifacts.read_snapshot(
        kind, grant["version"], protected_literals=tuple(reads.literals)
    )
    if snap.sha256 != command["sha256"]:
        raise Rejection("CONTENT_CHANGED", "page:sha256")
    page = slice_page(snap, offset=command["offset"], line_limit=command["line_limit"])
    args = [
        project,
        kind,
        version,
        snap.version,
        snap.sha256,
        command["offset"],
        command["line_limit"],
        page["page_sha256"],
    ]
    page["request_sha256"] = sha256(
        json.dumps(args, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()
    reads.project_read("identity", "identity_recheck")
    reads.project_read(kind, kind + "_recheck")
    if any(value in snap.body for value in reads.literals):
        raise Rejection("CONTENT_RESTRICTED", "artifact:content")
    return describe_snapshot(snap) | {
        "status": "ok",
        "schema_version": 1,
        "view": "page",
        "project_id": project,
        "ownership_version": version,
        "kind": kind,
        "page": page,
        "read_receipts": reads.receipts,
    }


def evidence_summary(reads, config, *, formal):
    dataset = reads.dataset
    if dataset is None:
        return unavailable("SOURCE_UNBOUND")
    if formal:
        source = config.get("evidence") or {}
        if not source.get("root") or not source.get("dataset"):
            return unavailable("SOURCE_UNBOUND")
        root = Path(source["root"]).resolve()
        if dataset != (root / source["dataset"]).resolve() or not dataset.is_relative_to(root):
            raise Rejection("ACCESS_DENIED", "workbench:dataset")
    raw = reads.call(
        "evidence",
        EVIDENCE_QUERY,
        {
            "native_request": {
                "schema_version": "llm-mc-scicrucible-request/1.0",
                "project_id": reads.project,
                "action": "query",
                "payload": {"dataset": str(dataset), "summary_only": True},
            }
        },
    )
    if raw["status"] != "succeeded":
        code = (raw.get("error") or {}).get("code")
        if code == "CAPABILITY_UNAVAILABLE" and formal:
            code = "SOURCE_UNBOUND"
        return unavailable(
            code
            if code
            in {"CREDENTIAL_UNBOUND", "ACCESS_DENIED", "CAPABILITY_UNAVAILABLE", "SOURCE_UNBOUND"}
            else "EVIDENCE_UNAVAILABLE"
        )

    result = raw.get("result")
    summary = result.get("summary") if isinstance(result, dict) else None
    if not isinstance(summary, dict):
        return unavailable("EVIDENCE_UNAVAILABLE")
    operation = summary.get("operation_status")
    matched, returned = summary.get("matched_records"), summary.get("returned_records")
    native, derived = raw.get("native_receipt_ref"), raw.get("derived_summary_ref")
    if (
        operation not in ("ok", "no_match")
        or type(matched) is not int
        or type(returned) is not int
        or not 0 <= returned <= matched < 2**53
        or (operation == "no_match" and matched != 0)
        or result.get("native_call_status") != "called"
        or summary.get("receipt_ref") != native
        or not isinstance(native, str)
        or not re.fullmatch(r"mcp:scicrucible/native/[0-9a-f]{64}", native)
        or not isinstance(derived, str)
        or not re.fullmatch(r"mcp:scicrucible/summary/[0-9a-f]{64}", derived)
    ):
        return unavailable("EVIDENCE_UNAVAILABLE")
    evidence = {
        "status": "empty" if operation == "no_match" else "ready",
        "resource_ref": derived,
        "matched_records": matched,
        "returned_records": returned,
    }
    if formal:
        evidence.update(
            dataset=dataset.relative_to(root).as_posix(),
            native_call_status="called",
            native_receipt_ref=native,
            derived_summary_ref=derived,
            operation_status=operation,
        )
        refs = result.get("record_refs", [])
        if (
            not isinstance(refs, list)
            or len(refs) > returned
            or any(
                not isinstance(ref, str)
                or not re.fullmatch(
                    re.escape(native) + r"#/payload/records/(?:0|[1-9][0-9]{0,7})", ref
                )
                or int(ref.rsplit("/", 1)[1]) >= returned
                for ref in refs
            )
            or len(refs) != len(set(refs))
        ):
            return unavailable("EVIDENCE_UNAVAILABLE")
        if refs:
            evidence["record_refs"] = refs[:24]
        reads.receipts["evidence"].update(
            {
                key: evidence[key]
                for key in (
                    "dataset",
                    "native_receipt_ref",
                    "derived_summary_ref",
                    "operation_status",
                    "matched_records",
                    "returned_records",
                )
            },
            summary_receipt_ref=summary["receipt_ref"],
            record_refs=refs[:24],
        )
    return evidence
