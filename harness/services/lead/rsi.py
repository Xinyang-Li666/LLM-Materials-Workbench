"""Project RSI trigger ledger. The runner and source readers are supplied by the owner."""

import json
from datetime import UTC, datetime, time, timedelta
from hashlib import sha256
from pathlib import Path
from typing import Callable, Literal
from zoneinfo import ZoneInfo

from filelock import FileLock
from llm_materials.contracts.common import NonEmptyStr, Sha256Hex, StrictContract
from llm_materials.workflow.approval import content_hash
from pydantic import AwareDatetime, Field, model_validator

from ..mcp import atomic_json, read_json
from .workflows import Artifact, Scope


class RSIScope(StrictContract):
    project_id: NonEmptyStr = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    ownership_version: int = Field(ge=1)


class WeeklySchedule(StrictContract):
    timezone: NonEmptyStr
    weekday: int = Field(ge=0, le=6)
    hour: int = Field(ge=0, le=23)
    minute: int = Field(ge=0, le=59)


class RunEvidence(StrictContract):
    ref: NonEmptyStr
    sha256: Sha256Hex
    seq: int = Field(ge=1)
    closed: bool


class Snapshot(StrictContract):
    high_water: int = Field(ge=0)
    evidence: tuple[RunEvidence, ...]

    @model_validator(mode="after")
    def unique_evidence(self):
        if (
            len({row.ref for row in self.evidence}) != len(self.evidence)
            or len({row.seq for row in self.evidence}) != len(self.evidence)
            or any(row.seq > self.high_water for row in self.evidence)
        ):
            raise ValueError("RSI_INVALID_SNAPSHOT")
        return self


class Candidate(StrictContract):
    type: Literal["engineering", "knowledge", "orchestration"]
    target: NonEmptyStr
    evidence_refs: tuple[NonEmptyStr, ...] = Field(min_length=1)
    reuse_value: NonEmptyStr
    verification: NonEmptyStr


class CalculationCardCandidate(Candidate):
    type: Literal["calculation_card"] = "calculation_card"
    software: tuple[NonEmptyStr, ...] = Field(default=(), exclude_if=lambda names: not names)
    method_version: NonEmptyStr
    entry_ref: NonEmptyStr
    entry_version: NonEmptyStr
    script_sha256: Sha256Hex
    case_ref: NonEmptyStr
    supplements: tuple[NonEmptyStr, ...] = ()
    parameters: dict[str, str]
    units: dict[str, str]
    inputs: tuple[NonEmptyStr, ...] = Field(min_length=1)
    outputs: tuple[NonEmptyStr, ...] = Field(min_length=1)
    applicability: NonEmptyStr


class ScanWindow(StrictContract):
    through: AwareDatetime
    since: AwareDatetime | None = None
    run_refs: tuple[NonEmptyStr, ...] = ()


class WorkflowEvidenceReader:
    """Build an RSI watermark from owner-authorized, immutable workflow deliverables."""

    def __init__(
        self,
        root: Path,
        *,
        list_scopes: Callable[[RSIScope], tuple[Scope, ...]],
        list_rounds: Callable[[Scope], tuple[dict, ...]],
        read_artifact: Callable[[Scope, Artifact], bytes],
    ):
        self.root = root.resolve()
        self.list_scopes = list_scopes
        self.list_rounds = list_rounds
        self.read_artifact = read_artifact

    def _path(self, scope: RSIScope) -> Path:
        path = (self.root / scope.project_id / "routing" / "rsi" /
                f"workflow-evidence-{scope.ownership_version}.json").resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("RSI_SCOPE_ESCAPE")
        return path

    def _visible(self, scope: RSIScope) -> dict:
        visible = {}
        scopes = self.list_scopes(scope)
        if len({item.task_ref for item in scopes}) != len(scopes):
            raise ValueError("RSI_DUPLICATE_WORKFLOW_SCOPE")
        for item in scopes:
            if (item.project_id, item.ownership_version) != (scope.project_id, scope.ownership_version):
                raise ValueError("RSI_WORKFLOW_SCOPE_MISMATCH")
            for row in self.list_rounds(item):
                if row["state"] != "closed":
                    continue
                closed_at = datetime.fromisoformat(row["closed_at"])
                if closed_at.utcoffset() is None:
                    raise ValueError("RSI_NAIVE_TIMESTAMP")
                artifact = Artifact.model_validate(row["deliverable"])
                ref = "workflow-round:" + content_hash([item.model_dump(mode="json"), row["round_id"]])
                if ref in visible:
                    raise ValueError("RSI_DUPLICATE_WORKFLOW_ROUND")
                visible[ref] = (item, artifact, closed_at.astimezone(UTC))
        return visible

    def _verified_bytes(self, item: Scope, artifact: Artifact) -> bytes:
        data = self.read_artifact(item, artifact)
        if sha256(data).hexdigest() != artifact.sha256:
            raise ValueError("RSI_WORKFLOW_ARTIFACT_CHANGED")
        return data

    def __call__(self, scope: RSIScope, after: int, window: ScanWindow, scheduled: bool) -> Snapshot:
        # Include only closed records for this reader, even in a manual scan. A separate
        # source can supply versioned work-in-progress snapshots if the owner enables it.
        path = self._path(scope)
        path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(path) + ".lock"):
            visible = self._visible(scope)
            index = read_json(path) or {"refs": []}
            refs = index["refs"]
            if after > len(refs) or len(set(refs)) != len(refs):
                raise ValueError("RSI_INVALID_WORKFLOW_WATERMARK")
            new_refs = sorted(set(visible) - set(refs), key=lambda ref: (visible[ref][2], ref))
            evidence, high_water = [], after
            for seq, ref in enumerate([*refs, *new_refs], 1):
                if seq <= after:
                    continue
                entry = visible.get(ref)
                if entry is None:
                    raise ValueError("RSI_WORKFLOW_EVIDENCE_UNAVAILABLE")
                item, artifact, closed_at = entry
                if closed_at > window.through:
                    if scheduled:
                        break
                    continue
                if (window.since is None or closed_at >= window.since) and (
                    not window.run_refs or ref in window.run_refs
                ):
                    self._verified_bytes(item, artifact)
                    evidence.append(RunEvidence(ref=ref, sha256=artifact.sha256, seq=seq, closed=True))
                high_water = seq
            if new_refs:
                atomic_json(path, {"refs": [*refs, *new_refs]})
        return Snapshot(high_water=high_water, evidence=tuple(evidence))

    def read_verified(self, scope: RSIScope, evidence: RunEvidence) -> bytes:
        entry = self._visible(scope).get(evidence.ref)
        if entry is None or entry[1].sha256 != evidence.sha256 or not evidence.closed:
            raise ValueError("RSI_WORKFLOW_EVIDENCE_UNAVAILABLE")
        index = read_json(self._path(scope)) or {"refs": []}
        refs = index["refs"]
        if evidence.seq > len(refs) or refs[evidence.seq - 1] != evidence.ref:
            raise ValueError("RSI_INVALID_WORKFLOW_WATERMARK")
        return self._verified_bytes(entry[0], entry[1])


class RSIService:
    def __init__(
        self,
        root: Path,
        *,
        authorize: Callable[[RSIScope], None],
        read_snapshot: Callable[[RSIScope, int, ScanWindow, bool], Snapshot],
        scan: Callable[[RSIScope, str, Snapshot], tuple[Candidate, ...]],
    ):
        self.root = root.resolve()
        self.authorize = authorize
        self.read_snapshot = read_snapshot
        self.scan = scan

    def _path(self, scope: RSIScope) -> Path:
        path = (self.root / scope.project_id / "routing" / "rsi" /
                f"ownership-{scope.ownership_version}.json").resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("RSI_SCOPE_ESCAPE")
        return path

    @staticmethod
    def _state(path: Path) -> dict:
        defaults = {"schedule": None, "high_water": 0, "runs": {}}
        return defaults | (read_json(path) or {})

    @staticmethod
    def _utc(now: datetime) -> datetime:
        if now.utcoffset() is None:
            raise ValueError("RSI_NAIVE_TIMESTAMP")
        return now.astimezone(UTC)

    def configure(self, scope: RSIScope, schedule: WeeklySchedule | None, now: datetime) -> None:
        now = self._utc(now)
        if schedule is not None:
            ZoneInfo(schedule.timezone)
        self.authorize(scope)
        path = self._path(scope)
        path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(path) + ".lock"):
            self.authorize(scope)
            state = self._state(path)
            choice = schedule.model_dump(mode="json") if schedule else None
            previous = state["schedule"]
            if (choice is None and previous is None) or (previous and choice == previous["weekly"]):
                return
            state["schedule"] = {"weekly": choice, "effective_at": now.isoformat()} if choice else None
            atomic_json(path, state)

    def status(self, scope: RSIScope, now: datetime) -> dict:
        now = self._utc(now)
        self.authorize(scope)
        state = self._state(self._path(scope))
        schedule = state["schedule"]
        next_at = None
        if schedule:
            weekly = WeeklySchedule.model_validate(schedule["weekly"])
            due = self._due(weekly, now)
            after = max(now, datetime.fromisoformat(schedule["effective_at"]))
            next_at = (due if due > after else self._next(weekly, due)).isoformat()
        return {
            "schedule": schedule, "next_at": next_at, "high_water": state["high_water"],
            "latest": max(state["runs"].values(), key=lambda row: row["registration"], default=None),
        }

    @staticmethod
    def _due(schedule: WeeklySchedule, now: datetime) -> datetime:
        zone = ZoneInfo(schedule.timezone)
        local = now.astimezone(zone)
        day = local.date() - timedelta(days=(local.weekday() - schedule.weekday) % 7)
        result = datetime.combine(day, time(schedule.hour, schedule.minute), zone)
        if result.astimezone(UTC) > now:
            result -= timedelta(days=7)
        return result

    @staticmethod
    def _next(schedule: WeeklySchedule, due: datetime) -> datetime:
        return datetime.combine(due.date() + timedelta(days=7),
                                time(schedule.hour, schedule.minute), ZoneInfo(schedule.timezone))

    def tick(self, scope: RSIScope, now: datetime) -> dict | None:
        now = self._utc(now)
        self.authorize(scope)
        path = self._path(scope)
        if not path.exists():
            return None
        with FileLock(str(path) + ".lock"):
            self.authorize(scope)
            state = self._state(path)
            config = state["schedule"]
            if not config:
                return None
            schedule = WeeklySchedule.model_validate(config["weekly"])
            due = self._due(schedule, now)
            if due.astimezone(UTC) < datetime.fromisoformat(config["effective_at"]):
                return None
            # Use the latest elapsed slot, including after a missed tick.
            year, week, _ = due.date().isocalendar()
            period_date = str(due.date() - timedelta(days=due.weekday()))
            period = f"weekly:{year:04d}-W{week:02d}:{schedule.timezone}"
            for registered in state["runs"].values():
                if registered["period_date"] == period_date:
                    return registered
            window = ScanWindow(through=now)
            frozen = self._register(scope, path, state, period, window, scheduled=True,
                                    period_date=period_date)
        return self._run(scope, path, frozen)

    def manual(self, scope: RSIScope, request_id: str, window: ScanWindow) -> dict:
        if not request_id:
            raise ValueError("RSI_REQUEST_ID_REQUIRED")
        if window.since and window.since > window.through:
            raise ValueError("RSI_WINDOW_ORDER")
        self.authorize(scope)
        path = self._path(scope)
        path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(path) + ".lock"):
            self.authorize(scope)
            state = self._state(path)
            run_id = "manual:" + content_hash(request_id)
            existing = state["runs"].get(run_id)
            if existing:
                if existing["window"] != window.model_dump(mode="json"):
                    raise ValueError("RSI_REQUEST_REPLAY_CONFLICT")
                return existing
            frozen = self._register(scope, path, state, run_id, window, scheduled=False)
        return self._run(scope, path, frozen)

    def _register(self, scope, path, state, run_id, window, *, scheduled, period_date=None):
        after = state["high_water"] if scheduled else 0
        snapshot = self.read_snapshot(scope, after, window, scheduled)
        if (
            snapshot.high_water < after
            or any(row.seq <= after or scheduled and not row.closed for row in snapshot.evidence)
            or window.run_refs and not {row.ref for row in snapshot.evidence} <= set(window.run_refs)
        ):
            raise ValueError("RSI_INVALID_SOURCE_WATERMARK")
        record = dict(id=run_id, state="running" if snapshot.evidence else "no_new_runs",
                      scheduled=scheduled, period_date=period_date, registration=len(state["runs"]) + 1, window=window.model_dump(mode="json"),
                      snapshot=snapshot.model_dump(mode="json"), candidates=[])
        state["runs"][run_id] = record
        if scheduled and not snapshot.evidence:
            state["high_water"] = snapshot.high_water
        atomic_json(path, state)
        return record

    def _run(self, scope: RSIScope, path: Path, record: dict) -> dict:
        if record["state"] != "running":
            return record
        snapshot = Snapshot.model_validate_json(json.dumps(record["snapshot"]))
        allowed = {row.ref for row in snapshot.evidence}
        unique = {}
        failure = None
        try:
            self.authorize(scope)
            for candidate in self.scan(scope, record["id"], snapshot):
                body = candidate.model_dump(mode="json")
                if not set(candidate.evidence_refs) <= allowed:
                    raise ValueError("RSI_UNBOUND_CANDIDATE_EVIDENCE")
                identity = content_hash([candidate.type, candidate.target])
                if isinstance(candidate, CalculationCardCandidate):
                    evidence = sorted([row.ref, row.sha256] for row in snapshot.evidence
                                      if row.ref in candidate.evidence_refs)
                    identity = content_hash([scope.model_dump(mode="json"), body, evidence])
                    unique.setdefault(identity, dict(body, candidate_id=identity,
                                      version=1, review_state="pending_human", evidence_digests=evidence))
                else:
                    unique.setdefault(identity, dict(body, candidate_id=identity, version=1))
        except Exception:
            failure = "RSI_SCAN_FAILED"
        with FileLock(str(path) + ".lock"):
            self.authorize(scope)
            state = self._state(path)
            saved = state["runs"][record["id"]]
            if failure:
                saved.update(state="failed", reason=failure)
            else:
                from .card_review import stage_cards
                rows = stage_cards(state, unique.values()) if any(
                    row["type"] == "calculation_card" for row in unique.values()) else list(unique.values())
                saved.update(state="candidates_ready" if unique else "no_candidates",
                             candidates=rows)
                if record["scheduled"]:
                    state["high_water"] = max(state["high_water"], snapshot.high_water)
            atomic_json(path, state)
            return saved



class TickResult(StrictContract):
    scope: RSIScope
    state: Literal["no_due_run", "running", "no_new_runs", "no_candidates", "candidates_ready", "failed"]
    run_id: str | None = None
    reason: str | None = None


def run_due(
    service: RSIService, scopes: tuple[RSIScope, ...], *, clock: Callable[[], datetime]
) -> tuple[TickResult, ...]:
    """Run one scheduler tick for grants supplied by the trusted launcher."""
    now = service._utc(clock())
    results = []
    for scope in scopes:
        try:
            record = service.tick(scope, now)
        except Exception:
            # Scanner failures are persisted by tick; this covers the prerequisite reads.
            results.append(TickResult(scope=scope, state="failed", reason="RSI_TICK_FAILED"))
            continue
        if record is None:
            results.append(TickResult(scope=scope, state="no_due_run"))
        else:
            results.append(TickResult(scope=scope, state=record["state"], run_id=record["id"],
                                      reason=record.get("reason")))
    return tuple(results)
