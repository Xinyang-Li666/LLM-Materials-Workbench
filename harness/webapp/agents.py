"""Read the two historical A/B evaluations shown in the pilot workbench."""

import json
import re
from hashlib import sha256
from pathlib import Path

from .contracts import Fault
from .knowledge import decode_cursor, encode_cursor
from .project_files import read_bytes
from .source_catalog import DIGEST, signature

ROOT = Path(__file__).resolve().parents[2]
SOURCES = (".runtime/ab-deepseek-flash.json", ".runtime/ab-deepseek-v4-pro.json")
PAGE_SIZE = 50
IDENTIFIER = re.compile(r"[\w.-]+(?:/[\w.-]+)*")


def identifier(value):
    if value is None:
        return None
    if not isinstance(value, str) or len(value) > 160 or not IDENTIFIER.fullmatch(value):
        raise ValueError("invalid identifier")
    return value


def read_runs():
    rows, sources, banks, cases = [], [], set(), set()
    for name in SOURCES:
        try:
            raw = read_bytes(ROOT, name)
        except Fault:
            raise Fault(503, "AGENTS_UNAVAILABLE") from None
        run = json.loads(raw)
        if (run["mode"], run["track"]) != ("live_model_offline_evidence", "agent"):
            raise ValueError("unexpected evaluation format")
        source = {"source_file": name, "source_sha256": sha256(raw).hexdigest()}
        sources.append(source)
        for bank in run["banks"]:
            bank_id = identifier(bank["bank"])
            banks.add(bank_id)
            for case in bank["rows"]:
                case_id = identifier(case["case_id"])
                cases.add((bank_id, case_id))
                score = case.get("score")
                if score is not None and type(score) not in (int, float):
                    raise ValueError("invalid score")
                for call in case["provider_calls"]:
                    row = {
                        key: identifier(call.get(key))
                        for key in (
                            "role",
                            "requested_model",
                            "actual_model",
                            "native_call_id",
                        )
                    }
                    prompt = call.get("prompt_sha256")
                    if prompt is not None and not DIGEST.fullmatch(prompt):
                        raise ValueError("invalid prompt digest")
                    rows.append(
                        {
                            **source,
                            **row,
                            "bank": bank_id,
                            "case_id": case_id,
                            "score": score,
                            "status": identifier(case.get("status")),
                            "prompt_sha256": prompt,
                            "blocked_by": [] if row["native_call_id"] else ["M5"],
                        }
                    )
    return rows, sources, sorted(banks), len(cases)


def summary(rows, sources, banks, case_count):
    roles = []
    for role in sorted({r["role"] for r in rows if r["role"] is not None}):
        calls = [r for r in rows if r["role"] == role]
        source_names = {c["source_file"] for c in calls}
        roles.append(
            {
                "role": role,
                "call_count": len(calls),
                **{
                    key: sorted({c[key] for c in calls if c[key] is not None})
                    for key in ("requested_model", "actual_model")
                },
                "sources": [s for s in sources if s["source_file"] in source_names],
            }
        )
    return {"roles": roles, "sources": sources, "banks": banks, "case_count": case_count}


def claims():
    # These bank evaluations have no delegation or proposal-to-dispatch binding.
    # A/B file hashes, prompt hashes and provider response IDs cannot attest a live turn.
    return {
        "scope": "same_delegation",
        "status": "pending",
        "blocked_by": ["Q6", "M5"],
        "two_distinct_actual_models": False,
        "two_distinct_artifact_digests": False,
        "native_call_ids": False,
    }


def projection(session, revision, view, params):
    if view not in {"summary", "claims", "handoffs"}:
        raise Fault(404)
    if params.keys() - ({"role", "bank", "cursor"} if view == "handoffs" else set()):
        raise Fault(400)
    rows, sources, banks, case_count = read_runs()
    if view == "summary":
        return summary(rows, sources, banks, case_count)
    if view == "claims":
        return claims()

    bank, role = params.get("bank"), params.get("role")
    items = [r for r in rows if (not bank or bank == r["bank"]) and (not role or role == r["role"])]
    scope = json.dumps(
        ["agents/handoffs", session.project_binding_id, session.generation, revision, bank, role]
    ).encode()
    version = signature(sources)
    start = 0
    if "cursor" in params:
        previous, start = decode_cursor(session, scope, params["cursor"])
        if previous != version:
            raise Fault(409, "STALE_READ")
    end = start + PAGE_SIZE
    cursor = encode_cursor(session, scope, version, end) if end < len(items) else None
    return {"items": items[start:end], "next_cursor": cursor}
