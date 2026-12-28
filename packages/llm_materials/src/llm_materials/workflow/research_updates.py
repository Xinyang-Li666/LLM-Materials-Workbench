"""Replayable owner inbox and version-checked report updates for opt-in trials."""

import hashlib
import json
import re
from pathlib import Path

from .autonomous import H, K, events, r, record


def inbox(service, project):
    decisions = service._all(project, K.RESEARCH_AUTHORIZATION_DECISION)
    if not decisions:
        return {}
    latest=decisions[-1].content
    d=latest
    if latest.get("status")=="revoked":
        d=next((x.content for x in reversed(decisions) if
                x.content["scope_hash"]==latest["scope_hash"] and x.content.get("trial_id")), {})
    if not d.get("trial_id"):
        return {}
    bound = r.artifact(
        service, project, K.RESEARCH_AUTHORIZATION, d["scope_version"], d["scope_hash"]
    )
    raw = bound.content.get("trial_window") or {}
    if not (raw.get("rolling") or {}).get("autonomy"):
        return {}
    from .research_authorization import TrialWindow

    trial = TrialWindow.model_validate(raw)
    _, used = r.history(service, project, trial)
    done = {x.content["manifest_hash"]: x for x in service._all(project, K.STAGE_COMPLETION)}
    ledger = service.execution_context(project).ledger
    logs = list(events(service.workflow, project))
    ack = {x["key"]: x["data"] for x in logs if x["kind"] == "host_notice"}
    reports = {x["key"]: x["data"] for x in logs if x["kind"] == "report"}
    result = []

    def add(kind, u, identity, **details):
        key = H([project, trial.trial_id, u["manifest_hash"], kind, identity])
        row = dict(
            id=key,
            kind=kind,
            version=u["manifest_version"],
            manifest=u["manifest_hash"],
            report=reports.get(key),
            host_receipt=ack.get(key),
            **details,
        )
        if not row["host_receipt"] or (kind == "accepted" and not row["report"]):
            result.append(row)

    for item in logs:
        if item["kind"] in {"delegation", "binding"}:
            data = item["data"]
            source = data.get("parent") or data["actor"].split(":", 1)[1]
            owners = [u for u in used if u["scope_hash"] == source and not u.get("derived")]
            if owners:
                add(
                    item["kind"],
                    owners[0],
                    item["key"],
                    reason=data["reason"],
                    decision=item["key"],
                )
    for u in used:
        if u.get("derived"):
            (decision,) = [
                x["data"] for x in logs if x["kind"] == "reserve" and x["key"] == u["manifest_hash"]
            ]
            add(
                "decision",
                u,
                u["manifest_hash"],
                reason=decision["reason"],
                evidence=decision["evidence"],
                route=u.get("route"),
                retry_of=u.get("retry_of"),
            )
        accepted = done.get(u["manifest_hash"])
        if accepted:
            add(
                "accepted",
                u,
                accepted.content_hash,
                accepted_count=len(accepted.content["outputs"]),
                total=u["task_count"],
                check_id=accepted.content["check_id"],
            )
        states = []
        for task in u["input_hashes"]:
            for a in ledger.attempts_for_task(task):
                state = a.normalized_state.value
                states.append(state)
                if state in {"FAILED", "TERMINATED", "SUBMISSION_UNCERTAIN", "NEEDS_ATTENTION"}:
                    add(
                        "attention",
                        u,
                        [a.attempt_id, state],
                        task=task,
                        attempt=a.attempt_id,
                        state=state,
                    )
        if not accepted and len(states) == u["task_count"] and set(states) == {"FINISHED"}:
            add("awaiting_acceptance", u, u["manifest_hash"], total=len(states))
    return dict(
        trial=trial.trial_id,
        authority=latest["status"],
        deadline=d["deadline_epoch"],
        reserved=sum(u["task_count"] for u in used),
        limit=trial.task_limit,
        pending=result,
    )


def assess(text):
    # Explicit technical appendices may include dated logs. The body must stand alone.
    text = re.split(r"(?m)^## 技术附件(?:[ \t　]|$)", text, maxsplit=1)[0]
    return [
        label
        for label, pattern in (
            (
                "按科学问题合并日期或轮次章节",
                r"(?m)^#{1,4}\s+(?:20\d\d[-年]|第[一二三四五六七八九十0-9]+轮)",
            ),
            ("运行细节移入实验记录", r"(?im)(?:作业号|Slurm ID|提交清单 v|SHA-?256\s*[:：])"),
            ("需有科学问题和结果讨论", None),
        )
        if (
            re.search(pattern, text)
            if pattern
            else not (
                re.search(r"(?m)^## .*?(问题|背景|引言|目标)", text)
                and re.search(r"(?m)^## .*?(讨论|结果|结论)", text)
            )
        )
    ]


def complete_report(
    service,
    project,
    key,
    *,
    finding,
    impact,
    risk,
    next_step,
    expected=None,
    markdown=None,
    unchanged=None,
):
    """One report effect per accepted receipt. Do not infer a sent notice from a write."""
    from ..design.data import artifact_ref
    from ..design.reporting import _immutable, write_main_report

    r.require(
        all(isinstance(x, str) and x.strip() for x in (finding, impact, risk, next_step)),
        "missing finding, impact, risk or next step",
    )
    from .report_targets import check_target, target_lock

    with service._lock(project), target_lock(service.layout.root.resolve()):
        prior = [x for x in events(service.workflow, project, "report") if x["key"] == key]
        payload = dict(
            finding=finding,
            impact=impact,
            risk=risk,
            next_step=next_step,
            unchanged=unchanged,
            expected=expected,
            candidate=hashlib.sha256(markdown.encode()).hexdigest() if markdown else None,
        )
        if prior:
            r.require(prior[0]["data"]["request"] == H(payload), "report already processed")
            return prior[0]["data"]
        (row,) = [
            x
            for x in inbox(service, project)["pending"]
            if x["id"] == key and x["kind"] == "accepted"
        ]
        bound, scope = service.active(project)
        trial = scope.trial_window
        opts = trial.rolling.autonomy
        ctx = service.execution_context(project)
        service.check_trial(project, bound, scope, ctx.adapter)
        _, used = r.history(service, project, trial)
        (u,) = [x for x in used if x["manifest_hash"] == row["manifest"]]
        r._completion(service, project, u["scope_hash"], u, ctx)
        r.require(
            bool(markdown) != bool(unchanged), "choose revised report or a reason for no change"
        )
        if unchanged:
            r.require(isinstance(unchanged, str) and unchanged.strip(), "missing rationale")
        else:
            base = service.layout.root.resolve()
            root = base.parent
            name = opts.report_path
            r.require(
                base.name == ".llm-materials"
                and name
                and Path(name).suffix == ".md"
                and not Path(name).is_absolute()
                and ".." not in Path(name).parts
                and not any(s.startswith(".") for s in Path(name).parts)
                and ":" not in name,
                "explicit project-local report required",
            )
            target = root / name
            r.require(
                target.resolve() == target
                and target.is_file()
                and expected
                and re.fullmatch("[0-9a-f]{64}", expected),
                "unexpected report target",
            )
            check_target(base, project, name, automatic=True)
            r.require(target.stat().st_nlink == 1 and "\\" not in name, "unsafe report target")
            warnings = assess(markdown)
            r.require(not warnings, "；".join(warnings))
            folder = service.layout.project_dir(project) / "report-revisions" / key
            r.require(
                folder.resolve() == folder and folder.is_relative_to(root),
                "unsafe report directory",
            )
            doc = _immutable(folder / (payload["candidate"] + ".md"), markdown.encode(), root)
            task = _immutable(
                folder / "target.json", json.dumps(dict(report_path=name)).encode(), root
            )
            live = artifact_ref(target, root).sha256
            intent = [x for x in events(service.workflow, project, "writing") if x["key"] == key]
            if live != payload["candidate"] or not intent:
                r.require(live == expected, "report changed; candidate retained")
                _immutable(folder / (expected + ".md"), target.read_bytes(), root)
                record(service, project, "writing", key, payload)
                write_main_report(task, doc, expected_sha256=expected, project_root=root)
            else:
                r.require(intent[0]["data"] == payload, "conflicting recovery")
            r.require(
                artifact_ref(target, root).sha256 == payload["candidate"],
                "report changed after write",
            )
        return record(
            service,
            project,
            "report",
            key,
            dict(**payload, request=H(payload), manifest=row["manifest"], check=row["check_id"]),
        )


def handle(service, intent):
    from .autonomous import derive

    data = dict(intent.payload)
    op = data.pop("action", "inbox")
    p = intent.project_id
    if op == "inbox":
        return inbox(service, p)
    if op in ("preview", "derive"):
        return derive(service, p, apply=op == "derive", **data)
    if op == "report":
        return complete_report(service, p, **data)
    if op == "host_notice":
        with service._lock(p):
            key = data["key"]
            r.require(
                any(x["id"] == key for x in inbox(service, p)["pending"])
                and isinstance(data.get("message_id"), str)
                and data["message_id"].strip(),
                "missing host reference",
            )
            return record(
                service,
                p,
                "host_notice",
                key,
                dict(message_id=data["message_id"], status="host_reported_not_verified"),
            )
    raise ValueError("unknown autonomy operation")
