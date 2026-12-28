"""Explicit project-level integration of verified branch report versions."""

import re
from contextlib import ExitStack
from datetime import UTC, datetime
from hashlib import sha256

from filelock import FileLock
from llm_materials.design.reporting import _links
from llm_materials.workflow.approval import content_hash

from harness.services.mcp import atomic_json, atomic_write, read_json, scoped_path

from .branch_delivery import require_verified_delivery
from .research_branches import ID, project_dir, report_path, target_for


def _source(pin, bid, task, rid):
    from harness.webapp.workflow_branch import history

    target = target_for(pin, bid)
    for rec, rows in history(pin, bid):
        if rec["task_ref"] != task:
            continue
        for item in rows:
            if item["round_id"] != rid or item["state"] != "closed":
                continue
            row = require_verified_delivery(project_dir(pin), item, item["report"])
            path = report_path(pin.state_root.parent, target["report_relpath"])
            if not row or sha256(path.read_bytes()).hexdigest() != row["after_sha256"]:
                raise ValueError("STALE_INTEGRATION")
            return dict(
                branch_id=bid,
                task_ref=task,
                round_id=rid,
                delivery_ref=row["delivery_ref"],
                source_sha256=row["after_sha256"],
            )
    raise ValueError("INTEGRATION_SOURCE_NOT_VERIFIED")


def _main(pin):
    from harness.webapp.documents import access, document_root
    from harness.webapp.serve import PROJECT

    name, allowed = access(pin, pin.project_id == PROJECT)
    if document_root(pin) != pin.state_root.parent or (allowed is not None and name not in allowed):
        raise ValueError("INTEGRATION_MAIN_UNBOUND")
    return report_path(pin.state_root.parent, name)


def _directory(pin, ref):
    if not re.fullmatch("[0-9a-f]{64}", ref):
        raise ValueError("INVALID_DRAFT")
    root = project_dir(pin)
    return scoped_path(root / "routing/branches/integration" / ref, root)


def prepare_integration(pin, sources, markdown, thread):
    path = _main(pin)
    if not markdown.lstrip().startswith("# ") or not sources:
        raise ValueError("INTEGRATION_EMPTY")
    _links(markdown, path, pin.state_root.parent)
    base = path.read_bytes()
    body = markdown.encode("utf8")
    if body == base:
        raise ValueError("INTEGRATION_UNCHANGED")
    refs = [_source(pin, *src) for src in sorted(set(sources))]
    intent = dict(
        project_id=pin.project_id,
        ownership_version=pin.ownership_version,
        thread=thread,
        main=path.relative_to(pin.state_root.parent).as_posix(),
        before=sha256(base).hexdigest(),
        after=sha256(body).hexdigest(),
        sources=refs,
    )
    ref = content_hash(intent)
    directory = _directory(pin, ref)
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(str(directory) + ".lock"):
        for filename, data in (("before.md", base), ("candidate.md", body)):
            dest = scoped_path(directory / filename, directory)
            if not dest.exists():
                atomic_write(dest, data)
            if dest.read_bytes() != data:
                raise ValueError("INTEGRATION_CONFLICT")
        atomic_json(directory / "draft.json", intent)
    return dict(**intent, draft_ref=ref, approval_phrase="确认整合主报告 " + ref)


def commit_integration(pin, ref, thread, authorize):
    directory = _directory(pin, ref)
    intent = read_json(scoped_path(directory / "draft.json", directory))
    if (
        not intent
        or content_hash(intent) != ref
        or intent["thread"] != thread
        or intent["project_id"] != pin.project_id
        or intent["ownership_version"] != pin.ownership_version
    ):
        raise ValueError("INVALID_DRAFT")
    root = project_dir(pin)
    with ExitStack() as stack:
        stack.enter_context(FileLock(str(directory.parent / "main.lock")))
        receipt = scoped_path(directory / "receipt.json", directory)
        previous = read_json(receipt)
        if previous and previous.get("draft_ref") == ref:
            return previous
        for bid in sorted({s["branch_id"] for s in intent["sources"]}):
            if not ID.fullmatch(bid):
                raise ValueError("INVALID_DRAFT")
            lock = scoped_path(root / "routing/branches/deliveries" / (bid + ".lock"), root)
            stack.enter_context(FileLock(str(lock)))
        decision = authorize("确认整合主报告 " + ref)
        if not decision:
            raise ValueError("INTEGRATION_APPROVAL_REQUIRED")
        main = _main(pin)
        if main.relative_to(pin.state_root.parent).as_posix() != intent["main"]:
            raise ValueError("STALE_INTEGRATION")
        body = scoped_path(directory / "candidate.md", directory).read_bytes()
        base = scoped_path(directory / "before.md", directory).read_bytes()
        if (
            sha256(body).hexdigest() != intent["after"]
            or sha256(base).hexdigest() != intent["before"]
        ):
            raise ValueError("INTEGRATION_CONFLICT")
        pending = scoped_path(directory / "pending.json", directory)
        marker = dict(draft_ref=ref, decision_ref=decision)
        if not (read_json(pending) == marker and main.read_bytes() == body):
            for src in intent["sources"]:
                if _source(pin, src["branch_id"], src["task_ref"], src["round_id"]) != src:
                    raise ValueError("STALE_INTEGRATION")
            _links(body.decode("utf8"), main, pin.state_root.parent)
            if main.read_bytes() != base:
                raise ValueError("STALE_INTEGRATION")
            atomic_json(pending, marker)
            if _main(pin) != main or main.read_bytes() != base:
                raise ValueError("STALE_INTEGRATION")
            atomic_write(main, body)
        if main.read_bytes() != body:
            raise ValueError("INTEGRATION_READBACK")
        row = dict(**intent, **marker, verified_at=datetime.now(UTC).isoformat())
        atomic_json(receipt, row)
        return row
