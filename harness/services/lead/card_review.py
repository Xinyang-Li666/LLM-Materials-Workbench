"""Versioned review of complete calculation-instance snapshots, including supplements."""

import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from filelock import FileLock
from llm_materials.workflow.approval import content_hash

from ..mcp import atomic_json, read_json


def restore_catalog(state):
    if "card_review" not in state:
        state["card_review"] = {"proposals": {}, "current": {}, "decisions": {}}
        for run in state.get("runs", {}).values():
            stage_cards(state, (row for row in run.get("candidates", ())
                                if row.get("type") == "calculation_card"))


def stage_cards(state, rows):
    restore_catalog(state)
    catalog = state["card_review"]
    proposals = catalog["proposals"]
    result = []
    for row in rows:
        if row["type"] != "calculation_card":
            result.append(row)
            continue
        key = content_hash([row["target"], row["case_ref"]])
        source = row["candidate_id"]
        base = catalog["current"].get(key)
        previous = next((item for item in proposals.values() if item["source_digest"] == source), None)
        if previous is not None:
            result.append(previous)
            continue
        digest = content_hash([key, source, base])
        entry = proposals.setdefault(digest, dict(row, candidate_id=digest, source_digest=source,
                                    instance_key=key, base=base, version=proposals[base]["version"]+1 if base else 1))
        result.append(entry)
    return result


def cards(path: Path, *, pending: bool):
    state = read_json(path) or {}
    restore_catalog(state)
    catalog = state["card_review"]
    proposals = catalog.get("proposals", {})
    current = catalog.get("current", {})
    if not pending:
        return [proposals[digest] for digest in current.values()
                if catalog["decisions"][digest]["outcome"] == "approved"]
    return [{"proposal": row, "original": proposals.get(row["base"])}
            for digest, row in proposals.items() if digest not in catalog.get("decisions", {})
            and current.get(row["instance_key"]) == row["base"]]


def stage_history_card(path, scope, card, *, read_digest, reauthorize):
    """Import existing artifacts into the review queue without creating a workflow run."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path)+".lock"):
        reauthorize()
        if read_digest(card.entry_ref) != card.script_sha256:
            raise ValueError("SCRIPT_CHANGED")
        evidence = [[ref, read_digest(ref)] for ref in sorted(set(card.evidence_refs))]
        body = card.model_dump(mode="json")
        source = content_hash([scope, body, evidence])
        state = read_json(path) or {}
        staged, = stage_cards(state, [dict(body, candidate_id=source, evidence_digests=evidence,
                                           review_state="pending_human")])
        reauthorize()
        atomic_json(path, state)
        return staged


def propose_note(path, base_id, note, scope, *, reauthorize):
    """Append an observation to the approved snapshot as a separate pending revision."""
    from .rsi import CalculationCardCandidate

    with FileLock(str(path)+".lock"):
        reauthorize()
        state = read_json(path) or {}
        restore_catalog(state)
        catalog = state["card_review"]
        original = catalog["proposals"].get(base_id)
        if not original or catalog["current"].get(original["instance_key"]) != base_id:
            raise ValueError("STALE_BASE")
        body = {name: original[name] for name in CalculationCardCandidate.model_fields if name in original}
        card = CalculationCardCandidate.model_validate_json(json.dumps(body))
        if note in card.supplements:
            raise ValueError("NOTE_ALREADY_PRESENT")
        body = card.model_copy(update={"supplements": (*card.supplements, note)}).model_dump(mode="json")
        evidence = original["evidence_digests"]
        source = content_hash([scope, body, evidence])
        row, = stage_cards(state, [dict(body, candidate_id=source, evidence_digests=evidence,
                                        review_state="pending_human")])
        atomic_json(path, state)
        return {"candidate_id": row["candidate_id"], "review_state": row["review_state"]}


def decide(path, digest, outcome, principal, *, expected, reauthorize):
    """Called only after native human verification of this exact digest and outcome."""
    if outcome not in {"approved", "rejected"} or not principal:
        raise ValueError("INVALID_DECISION")
    with FileLock(str(path)+".lock"):
        reauthorize()
        state = read_json(path) or {}
        restore_catalog(state)
        catalog = state["card_review"]
        row = catalog.get("proposals", {}).get(digest)
        if not row:
            raise ValueError("UNKNOWN_PROPOSAL")
        if row != expected:
            raise ValueError("CARD_CHANGED")
        decisions = catalog["decisions"]
        if digest in decisions:
            if decisions[digest]["outcome"] != outcome:
                raise ValueError("CONFLICTING_DECISION")
            return decisions[digest]
        if catalog["current"].get(row["instance_key"]) != row["base"]:
            raise ValueError("STALE_BASE")
        receipt = dict(id=str(uuid4()), candidate_id=digest, outcome=outcome, principal=principal,
                       at=datetime.now(UTC).isoformat(), base=row["base"], version=row["version"])
        decisions[digest] = receipt
        row["review_state"] = outcome
        if outcome == "approved":
            catalog["current"][row["instance_key"]] = digest
        atomic_json(path,state)
        return receipt
