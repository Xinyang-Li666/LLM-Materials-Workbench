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

from ..mcp import atomic_json, read_json, scoped_path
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
        discussion_pin: Callable[[RSIScope], object] | None = None,
    ):
        self.root = root.resolve()
        self.list_scopes = list_scopes
        self.list_rounds = list_rounds
        self.read_artifact = read_artifact
        self.discussion_pin = discussion_pin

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
                snapshot_path = None
                from .research_branches import branch_for_task
                if branch_for_task(self.root/scope.project_id, item.task_ref) or row.get("delivery") or row.get("delivery_ref"):
                    from . import branch_delivery
                    project = self.root/scope.project_id
                    receipt = branch_delivery.require_verified_delivery(
                        project, row | item.model_dump(mode="json"), row["deliverable"])
                    if not receipt:
                        raise ValueError("RSI_INVALID_DELIVERY")
                    snapshot_path = branch_delivery.snapshot_path(project, receipt)
                visible[ref] = (item, artifact, closed_at.astimezone(UTC), snapshot_path)
        if self.discussion_pin is not None:
            from .branch_delivery import snapshot_path
            from .branch_evidence import discussion_evidence
            from .research_branches import project_dir, list_branches
            pin = self.discussion_pin(scope)
            if (pin.project_id != scope.project_id or pin.ownership_version != scope.ownership_version
                    or project_dir(pin) != self.root/scope.project_id):
                raise ValueError("RSI_WORKFLOW_SCOPE_MISMATCH")
            for branch in list_branches(pin):
                for item, row, receipt in discussion_evidence(pin, branch["branch_id"]):
                    ref = "workflow-round:" + content_hash([item.model_dump(mode="json"), row["round_id"]])
                    artifact = Artifact(ref=receipt["delivery_ref"], sha256=receipt["after_sha256"])
                    when = datetime.fromisoformat(row["closed_at"])
                    if when.utcoffset() is None:
                        raise ValueError("RSI_NAIVE_TIMESTAMP")
                    if ref in visible and visible[ref][1].sha256 != artifact.sha256:
                        raise ValueError("RSI_DUPLICATE_WORKFLOW_ROUND")
                    visible.setdefault(ref, (item, artifact, when.astimezone(UTC),
                                             snapshot_path(project_dir(pin), receipt)))
        return visible

    def _verified_bytes(self, item: Scope, artifact: Artifact, snapshot=None) -> bytes:
        data = snapshot.read_bytes() if snapshot else self.read_artifact(item, artifact)
        if sha256(data).hexdigest() != artifact.sha256:
            raise ValueError("RSI_WORKFLOW_ARTIFACT_CHANGED")
        return data

    def __call__(self, scope: RSIScope, after: int, window: ScanWindow, scheduled: bool,
                 *, branch_id: str | None = None) -> Snapshot:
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
                item, artifact, closed_at, snapshot = entry
                if closed_at > window.through:
                    if scheduled:
                        break
                    continue
                if (window.since is None or closed_at >= window.since) and (
                    not window.run_refs or ref in window.run_refs
                ):
                    if branch_id is not None:
                        from .research_branches import branch_for_task
                        target = branch_for_task(self.root/scope.project_id, item.task_ref)
                        if not target or target["ownership_version"] != scope.ownership_version or target["branch_id"] != branch_id:
                            high_water = seq
                            continue
                    self._verified_bytes(item, artifact, snapshot)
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
        return self._verified_bytes(entry[0], entry[1], entry[3])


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

    def manual_branch(self, scope: RSIScope, branch_id: str, request_id: str, window: ScanWindow) -> dict:
        """Branch requests share the verified workflow reader and project card queue only."""
        from .research_branches import ID, _rows
        self.authorize(scope)
        root = scoped_path(self.root/scope.project_id, self.root)
        if not ID.fullmatch(branch_id) or branch_id not in {
            row["branch_id"] for row in _rows(root, scope.ownership_version)
        }:
            raise ValueError("RSI_BRANCH_UNAVAILABLE")
        if not isinstance(self.read_snapshot, WorkflowEvidenceReader) or self.read_snapshot.root != self.root:
            raise ValueError("RSI_BRANCH_READER_REQUIRED")
        return self._manual(scope, request_id, window, branch_id)

    def manual(self, scope: RSIScope, request_id: str, window: ScanWindow) -> dict:
        return self._manual(scope, request_id, window, None)

    def _manual(self, scope, request_id, window, _branch):
        if not request_id:
            raise ValueError("RSI_REQUEST_ID_REQUIRED")
        if window.since and window.since > window.through:
            raise ValueError("RSI_WINDOW_ORDER")
        self.authorize(scope)
        path = self._path(scope)
        if _branch is not None:
            path = scoped_path(path.parent/"branches"/_branch/path.name, self.root)
        path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(path) + ".lock"):
            self.authorize(scope)
            state = self._state(path)
            run_id = "manual:" + content_hash(request_id if _branch is None else [_branch, request_id])
            existing = state["runs"].get(run_id)
            if existing:
                if existing["window"] != window.model_dump(mode="json"):
                    raise ValueError("RSI_REQUEST_REPLAY_CONFLICT")
                return existing
            frozen = self._register(scope, path, state, run_id, window, scheduled=False, branch_id=_branch)
        return self._run(scope, path, frozen)

    def _register(self, scope, path, state, run_id, window, *, scheduled, period_date=None, branch_id=None):
        after = state["high_water"] if scheduled else 0
        snapshot = self.read_snapshot(scope, after, window, scheduled,
                                      **({"branch_id": branch_id} if branch_id else {}))
        if (
            snapshot.high_water < after
            or any(row.seq <= after or scheduled and not row.closed for row in snapshot.evidence)
            or window.run_refs and not {row.ref for row in snapshot.evidence} <= set(window.run_refs)
        ):
            raise ValueError("RSI_INVALID_SOURCE_WATERMARK")
        record = dict(id=run_id, state="running" if snapshot.evidence else "no_new_runs",
                      scheduled=scheduled, period_date=period_date, registration=len(state["runs"]) + 1, window=window.model_dump(mode="json"),
                      snapshot=snapshot.model_dump(mode="json"), candidates=[])
        if branch_id:
            record["branch_id"] = branch_id
        state["runs"][run_id] = record
        if scheduled and not snapshot.evidence:
            state["high_water"] = snapshot.high_water
        atomic_json(path, state)
        return record

    @staticmethod
    def _stage_cards(state, rows):
        """Equivalent reports from separate branches must not create two review requests."""
        from .card_review import stage_cards, restore_catalog
        restore_catalog(state)
        def fingerprint(row):
            body = {k:row[k] for k in CalculationCardCandidate.model_fields
                    if k != "evidence_refs" and k in row}
            return content_hash([body, sorted({sha for _,sha in row["evidence_digests"]})])
        known = {fingerprint(row):row for row in state["card_review"]["proposals"].values()
                 if row.get("evidence_digests")}
        results = []
        for row in rows:
            if row["type"] != "calculation_card":
                results.append(row)
                continue
            identity = fingerprint(row)
            if identity not in known:
                known[identity], = stage_cards(state, [row])
            original = known[identity]
            if original["source_digest"] == row["candidate_id"]:
                results.append(original)
            else:
                # Keep this run's own evidence set, never copy foreign refs into the branch.
                results.append(dict(row, candidate_id=original["candidate_id"],
                                    version=original["version"], reused=True))
        return results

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
                rows = list(unique.values())
                if any(row["type"] == "calculation_card" for row in rows):
                    if not record.get("branch_id"):
                        rows = self._stage_cards(state, rows)
                    else:
                        shared = self._path(scope)
                        with FileLock(str(shared)+".lock"):
                            self.authorize(scope)
                            catalog = self._state(shared)
                            rows = self._stage_cards(catalog, rows)
                            atomic_json(shared, catalog)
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
