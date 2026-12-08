"""Sanitized, deterministic model-call provenance persistence."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from ..routing import RoutingRequest, RoutingResult


class ProvenanceConflictError(RuntimeError):
    """Raised when one request ID is reused for different model-call content."""


class ModelProvenanceWriter:
    """Persist model-call metadata without prompts, outputs, or credentials."""

    def append(
        self,
        project_dir: Path,
        request: RoutingRequest,
        result: RoutingResult,
    ) -> Path:
        if request.request_id != result.request_id:
            raise ProvenanceConflictError("request and result IDs do not match")

        path = project_dir / "audit" / "model-calls.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        entry = _entry(request, result)
        serialized = _canonical(entry)

        existing_lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
        for line in existing_lines:
            existing = json.loads(line)
            existing_request = existing.get("request", {})
            if existing_request.get("request_id") != request.request_id:
                continue
            if existing.get("content_sha256") == entry["content_sha256"]:
                return path
            raise ProvenanceConflictError(
                f"request_id {request.request_id!r} already has different provenance"
            )

        content = "\n".join([*existing_lines, serialized]) + "\n"
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        try:
            temporary.write_text(content, encoding="utf-8", newline="\n")
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        return path


def summarize_model_sources(result: RoutingResult) -> dict[str, object]:
    """Return a concise, user-safe summary for the Codex natural-language UI."""

    return {
        "review_independence": result.review_independence.value,
        "calls": [
            {
                "model_id": record.model_id,
                "reported_model_id": record.reported_model_id,
                "role": record.role,
                "route_reason": record.route_reason,
                "review_mode": record.review_mode,
            }
            for record in result.records
        ],
    }


def _entry(request: RoutingRequest, result: RoutingResult) -> dict[str, object]:
    prompt_hash = _sha256(request.prompt)
    result_summary: dict[str, object] = {
        "status": result.status.value,
        "permission_level": result.permission_level.value,
        "pause_reason": result.pause_reason,
        "review_independence": result.review_independence.value,
        "primary_output_sha256": _optional_sha256(result.primary_output),
        "review_output_sha256": _optional_sha256(result.review_output),
    }
    payload: dict[str, object] = {
        "request": {
            "request_id": request.request_id,
            "task": request.task.value,
            "role": request.role,
            "contract_ref": request.contract_ref,
            "evidence_refs": list(request.evidence_refs),
            "permission_level": request.permission_level.value,
        },
        "prompt_sha256": prompt_hash,
        "result": result_summary,
        "calls": [record.model_dump(mode="json") for record in result.records],
    }
    payload["content_sha256"] = _sha256(_canonical(payload))
    return payload


def _canonical(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _optional_sha256(value: str | None) -> str | None:
    return _sha256(value) if value is not None else None
