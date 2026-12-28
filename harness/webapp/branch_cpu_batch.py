"""Bounded branch CPU batches. The scheduler ledger remains the submission authority."""

import copy
import json
import time
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path

from filelock import FileLock
from llm_materials.execution.dispatcher import execution_input_hash
from llm_materials.routing.dispatch import _atomic_json
from llm_materials.workflow.approval import content_hash

from harness.services.lead.branch_cpu import BranchCPU, managed_session
from harness.services.mcp import scoped_path

from .branch_cpu import _date, _live, _read, _store
from .workflow_handoff import _ledger_items, _native_root, ledger, read_handoffs
from .workflow_owner_handoff import human_confirmation
from .workflow_round import _deliver, index, select


def _plan(pin, rec, a):
    bound = select(pin, rec, a.round, a.binding_revision)
    rows = {
        i["public"]["stage"]: i for i in _ledger_items(pin, bound) if not i.get("superseded_by")
    }
    c = rows.get("confirmation", {}).get("public", {})
    if (
        c.get("status") != "accepted"
        or c.get("mode") in ("automatic", "delegated")
        or c.get("binding_revision") != a.binding_revision
        or c.get("sources") != ["synthesis"]
        or not c.get("approved_artifact")
        or c["approved_artifact"] != rows.get("synthesis", {}).get("public", {}).get("artifact")
        or rows["confirmation"]["native"].get("child") != rec["thread"]
    ):
        raise ValueError("BRANCH_HUMAN_PLAN_REQUIRED")
    return content_hash(c)


def _load(cpu, path, key, a, evidence):
    saved = _read(path("packages", key))
    prior = _read(path("approvals", saved["grant"]))["decision"]
    pack = saved["package"]
    if (
        content_hash(saved) != key
        or content_hash(prior) != saved["grant"]
        or prior["thread"] != cpu.record["thread"]
        or prior["revision"] != a.binding_revision
        or prior["round"] != a.round
        or prior["evidence"] != evidence
        or prior["action"] != "prepare"
        or pack["scope"] != cpu.scope
        or prior["digest"] != pack["preparation"]
        or cpu.prepare_request(**pack["inputs"])["digest"] != pack["preparation"]
        or len(pack["attempts"]) != 1
        or pack["attempts"][0]["task_id"] != pack["inputs"]["tasks"][0]["task_id"]
    ):
        raise ValueError("BRANCH_PACKAGE_MISMATCH")
    if path("revoked", saved["grant"]).exists():
        raise ValueError("BRANCH_APPROVAL_REVOKED")
    return pack


def _build(a, cpu, path, evidence):
    spec = json.loads(a.batch.read_text("utf-8-sig"))
    repair = a.action == "repair"
    if repair != ("repair" in spec):
        raise ValueError("BRANCH_REPAIR_POLICY_REQUIRED")
    if (
        set(spec) - {"items", "max_parallel", "claim", "branch_report", "repair"}
        or not spec["items"]
    ):
        raise ValueError("BRANCH_BATCH_INVALID")
    cap = spec["max_parallel"]
    if (
        type(cap) is not int
        or not 1 <= cap <= len(spec["items"])
        or any(type(spec.get(k, False)) is not bool for k in ("claim", "branch_report"))
    ):
        raise ValueError("BRANCH_BATCH_LIMIT")
    rows = []
    names = set()
    dirs = []
    for row in spec["items"]:
        if set(row) - {"label", "package", "inputs", "checks"} or ("package" in row) == (
            "inputs" in row
        ):
            raise ValueError("BRANCH_BATCH_ITEM")
        pack = _load(cpu, path, row["package"], a, evidence) if "package" in row else None
        data = pack["inputs"] if pack else cpu.prepare_request(**row["inputs"])["payload"]
        task = data["tasks"][0]
        folder = cpu.raw["workspace_root"] / task["work_path"]
        if (
            task["task_id"].casefold() in names
            or any(folder.is_relative_to(d) or d.is_relative_to(folder) for d in dirs)
            or not isinstance(row["label"], str)
            or not row["label"].strip()
        ):
            raise ValueError("BRANCH_DUPLICATE_OR_UNNAMED_TASK")
        names.add(task["task_id"].casefold())
        dirs.append(folder)
        checks = row.get("checks", {})
        if not isinstance(checks, dict) or any(
            k not in task["expected_outputs"] or not isinstance(v, dict) or not v
            for k, v in checks.items()
        ):
            raise ValueError("BRANCH_CHECKS_INVALID")
        rows.append(
            dict(
                label=row["label"],
                inputs=data,
                checks=checks,
                package=row.get("package"),
                prepared=pack,
            )
        )
    if spec.get("claim") and all(r["package"] for r in rows):
        raise ValueError("BRANCH_ALREADY_PREPARED")
    if not spec.get("claim"):
        cpu.registry.require_claim(cpu.pid, cpu.profile)
    extra = {}
    if repair:
        from .branch_cpu_repair import policy

        extra["repair"] = policy(cpu, spec, rows, path)
    return dict(
        **extra,
        items=rows,
        max_parallel=cap,
        claim=spec.get("claim", False),
        branch_report=spec.get("branch_report", False),
    )


def _prompt(d, grant):
    s = d["scope"]
    batch = d["batch"]
    lines = [
        f"分支 CPU 批次 · {s['project_id']} / {s['branch_id']} / {d['round']}",
        f"{s['root']['server_id']} · {s['root']['remote_root']}",
    ]
    total = 0
    for row in batch["items"]:
        task = row["inputs"]["tasks"][0]
        r = row["inputs"]["resources"]
        total += r["nodes"] * r["cpu_per_node"] * r["walltime_minutes"]
        mode = (
            "复用 " + row["prepared"]["attempts"][0]["attempt_id"] if row["prepared"] else "新准备"
        )
        lines.append(
            f"{row['label']} · {task['task_id']} · {mode} · {r['queue']} · "
            f"{r['nodes']} 节点 × {r['cpu_per_node']} 核 · "
            f"每节点 {r['memory_gb']} GB · {r['walltime_minutes']} 分钟"
        )
        lines.append(
            "验收文件 "
            + ", ".join(task["expected_outputs"])
            + (
                " · JSON 等值 " + json.dumps(row["checks"], ensure_ascii=False, sort_keys=True)
                if row["checks"]
                else ""
            )
        )
    lines.extend(
        [
            f"共 {len(batch['items'])} 项，最多 {total} 核分钟，GPU 0，"
            f"并发 ≤ {batch['max_parallel']}"
            f" 且受项目剩余槽位限制。有效至 {d['until']}。",
            ("登记分支目录、" if batch["claim"] else "")
            + ("准备新输入、" if any(not r["package"] for r in batch["items"]) else "")
            + "按清单提交、监控对账、回收，检查调度完成、输出非空及所列条件。",
            "失败、证据变更、撤销、到期或验收不符停止新增提交。未知提交先对账，不重试。",
            ("仅可用本轮正式验收稿更新分支报告 " + d["report"] if d["report"] else "不更新报告")
            + "。不修改主报告。",
            "批次摘要 " + grant,
            "同意请单独回复下一行。",
            "确认本批",
        ]
    )
    if not all(x.isprintable() for x in lines):
        raise ValueError("BRANCH_UNSAFE_PROMPT")
    return "\n".join(lines)


def _collect(ctx, pack, row, dest, check):
    from llm_materials.execution.collection import ResultCollector, collection_request_for_task

    ref = pack["attempts"][0]
    aid = ref["attempt_id"]
    task = ctx.ledger.get_task(ref["task_id"])
    if task.model_dump(mode="json") != row["inputs"]["tasks"][0]:
        raise ValueError("BRANCH_COLLECTION_TASK")
    receipt = dest / "verified.json"
    archive = dest / "archive.json"
    if receipt.exists() or archive.exists():
        result = _read(receipt if receipt.exists() else archive)
        root = scoped_path(dest / result["archive"], dest)
    else:
        prepared = ctx.adapter.prepared(aid)
        subset = copy.copy(prepared.submission)
        subset.belonging_tasks = [prepared.task]
        subset.backward_common_files = []
        work = ctx.adapter.workspace_root / task.work_path
        downloaded = dest / "download.json"
        if not downloaded.exists():
            for name in task.backward_files:
                target = scoped_path(work / name, work)
                if target.exists():
                    raise ValueError("BRANCH_OUTPUT_ALREADY_EXISTS_RECONCILE")
            check()
            prepared.machine.context.download(subset)
            _store(
                downloaded,
                dict(attempt_id=aid, digest=execution_input_hash(work, task.expected_outputs)),
            )
        if _read(downloaded) != dict(
            attempt_id=aid, digest=execution_input_hash(work, task.expected_outputs)
        ):
            raise ValueError("BRANCH_DOWNLOADED_OUTPUT_CHANGED")
        req = collection_request_for_task(
            task, attempt_id=aid, scratch_base=ctx.adapter.workspace_root, persistent_root=dest
        )
        manifest = ResultCollector().archive_server(req)
        root = scoped_path(Path(manifest.server_root), dest)
        result = dict(archive=root.name, attempt_id=aid, files={})
        _store(archive, result)
    if (
        result["attempt_id"] != aid
        or execution_input_hash(root, task.expected_outputs)
        != _read(dest / "download.json")["digest"]
    ):
        raise ValueError("BRANCH_ARCHIVE_CHANGED")
    files = {}
    for name in task.expected_outputs:
        p = scoped_path(root / name, root)
        if not p.is_file() or not p.stat().st_size:
            raise ValueError("BRANCH_OUTPUT_MISSING")
        with p.open("rb") as stream:
            from hashlib import file_digest

            files[name] = file_digest(stream, "sha256").hexdigest()
        if name in row["checks"]:
            obj = json.loads(p.read_bytes())
            if not isinstance(obj, dict) or any(
                k not in obj or content_hash(obj[k]) != content_hash(v)
                for k, v in row["checks"][name].items()
            ):
                raise ValueError("BRANCH_ACCEPTANCE_FAILED")
    check()
    _store(receipt, dict(archive=root.name, attempt_id=aid, files=files))
    return _read(receipt)


def execute_batch(a, pin, rec, workflow, profile, evidence, path):
    thread = rec["thread"]
    expected = set()

    def verify(action, scope, digest):
        check()
        if scope != cpu.scope or (action, digest) not in expected:
            raise ValueError("BRANCH_BATCH_OUT_OF_SCOPE")
        return digest

    cpu = BranchCPU(pin, rec, profile, workflow=workflow, verify=verify)
    batch = _build(a, cpu, path, evidence)
    until = _date(a.until)
    decision = dict(
        action="repair-v1" if a.action == "repair" else "batch-v1",
        scope=cpu.scope,
        batch=batch,
        thread=thread,
        round=a.round,
        revision=a.binding_revision,
        evidence=evidence,
        plan=_plan(pin, rec, a),
        environment=a.environment,
        until=until.isoformat(),
        report=cpu.target["report_relpath"] if batch["branch_report"] else None,
    )
    grant = content_hash(decision)
    render, step = _prompt, _cycle
    if a.action == "repair":
        from . import branch_cpu_repair as repair

        render, step = repair.prompt, repair.cycle
    prompt = render(decision, grant)
    base = scoped_path(cpu.project / "cpu" / grant[:24], cpu.project)
    approval = path("approvals", grant)

    def check():
        now = datetime.now(UTC)
        if not now < until <= now + timedelta(hours=24):
            raise ValueError("BRANCH_APPROVAL_EXPIRED_OR_TOO_LONG")
        if path("revoked", grant).exists():
            raise ValueError("BRANCH_APPROVAL_REVOKED")
        if (
            _live(a, thread, pin, rec, workflow) != evidence
            or _plan(pin, rec, a) != decision["plan"]
            or _build(a, cpu, path, evidence) != batch
            or sha256(a.environment_path.read_bytes()).hexdigest() != a.environment
            or content_hash(decision) != grant
        ):
            raise ValueError("BRANCH_BATCH_CHANGED")
        if a.mode != "preview" and receipt is not None and _read(approval) != receipt:
            raise ValueError("BRANCH_RECEIPT_CHANGED")

    receipt = None
    check()
    if batch["branch_report"]:
        item = select(pin, rec, a.round, a.binding_revision).get("discussion", {})
        if (
            item.get("state") != "open"
            or item.get("delivery", {}).get("target_digest") != cpu.scope["target_digest"]
        ):
            raise ValueError("BRANCH_DELIVERY_REQUIRED")
    if a.mode == "preview":
        return dict(grant=grant, prompt=prompt)
    if a.mode == "resume":
        if a.grant != grant:
            raise ValueError("BRANCH_BATCH_CHANGED")
        proof = _read(approval)["proof"]
    else:
        proof = {
            k: getattr(a, k) for k in ("prompt_turn", "prompt_id", "approval_turn", "approval_id")
        }
    if not all(proof.values()) or proof["prompt_turn"] == proof["approval_turn"]:
        raise ValueError("BRANCH_DIRECT_REPLY_REQUIRED")
    native = human_confirmation(
        _native_root(),
        thread,
        proof["approval_turn"],
        proof["approval_id"],
        dict(turn=proof["prompt_turn"], message_id=proof["prompt_id"]),
        phrase=prompt.splitlines()[-1],
        expected_prompt=prompt,
    )
    if not until - timedelta(hours=24) <= _date(native["observed_at"]) <= datetime.now(UTC):
        raise ValueError("BRANCH_REPLY_OUTSIDE_WINDOW")
    from .branch_cpu_pre_submit import verify as verify_first

    verified_receipt = dict(decision=decision, proof=proof, native=native, prompt=prompt)
    if a.check_only:
        receipt = verified_receipt
        check()
        return verify_first(cpu, batch, base, grant, partial=a.after_submit)
    with FileLock(cpu.project / ".branch-cpu.lock", timeout=10):
        check()
        receipt = verified_receipt
        if a.mode == "resume":
            check()
            if _read(base / "grant.json") != dict(grant=grant):
                raise ValueError("BRANCH_GRANT_MISMATCH")
        else:
            _store(approval, receipt)
            _store(base / "grant.json", dict(grant=grant))

    def permit(action, payload):
        expected.clear()
        expected.add((action, cpu.decision_request(action, payload)["digest"]))

    first = True
    cpu.spacing = a.spacing
    while True:
        with FileLock(cpu.project / ".branch-cpu.lock", timeout=10):
            check()
            status_path = base / "status.json"
            previous = _read(status_path) if status_path.exists() else {}
            if a.after_submit:
                with FileLock(cpu.project / ".execution-runtime.lock", timeout=10):
                    proof_now = verify_first(cpu, batch, base, grant, partial=True)
                    check()
                    initial = base / "partial-proof.json"
                    if not initial.exists():
                        _store(initial, proof_now)
                    prior = _read(initial)
                    if prior["attempts"] != proof_now["attempts"] or any(
                        proof_now["received"].get(k) != v for k, v in prior["received"].items()
                    ):
                        raise ValueError("BRANCH_PARTIAL_SCOPE_CHANGED")
                    cpu.partial_proof = proof_now
                    _atomic_json(initial, proof_now)
            elif first and a.before_submit:
                with FileLock(cpu.project / ".execution-runtime.lock", timeout=10):
                    verified = verify_first(cpu, batch, base, grant)
                    check()
                    _store(base / "before-submit.json", verified)
                    _atomic_json(status_path, dict(grant=grant, state="resuming_before_submission"))
            elif previous.get("state") == "stopped" and previous.get("error") == "SSHException":
                raise ValueError("BRANCH_PRE_SUBMIT_PROOF_OR_RECONCILIATION_REQUIRED")
            first = False
            try:
                result = step(cpu, batch, base, check, permit, grant, a)
            except Exception as err:
                _atomic_json(
                    base / "status.json",
                    dict(
                        grant=grant,
                        state="stopped",
                        error=type(err).__name__,
                        at=datetime.now(UTC).isoformat(),
                    ),
                )
                raise
            _atomic_json(base / "status.json", result)
        if not a.watch or result["state"] != "monitoring":
            return result
        time.sleep(min(a.watch, max(0, (until - datetime.now(UTC)).total_seconds())))


def _cycle(cpu, batch, base, check, permit, grant, a):
    partial = getattr(cpu, "partial_proof", None)
    if partial and batch["claim"] and not (base / "claimed.json").exists():
        raise ValueError("BRANCH_MISSING_CLAIM")
    if batch["claim"] and not (base / "claimed.json").exists():
        permit("claim", {})
        cpu.claim()
        _store(base / "claimed.json", cpu.scope)
    packages = []
    for i, row in enumerate(batch["items"]):
        check()
        dest = base / f"package-{i}.json"
        pack = row["prepared"]
        if pack is None:
            if dest.exists():
                pack = _read(dest)
            else:
                if partial:
                    raise ValueError("BRANCH_INCOMPLETE_PACKAGES")
                permit("prepare", row["inputs"])
                pack = cpu.prepare(**row["inputs"])
        if pack["inputs"] != row["inputs"] or pack["scope"] != cpu.scope:
            raise ValueError("BRANCH_PACKAGE_CHANGED")
        if partial and pack["attempts"][0]["attempt_id"] != partial["attempts"][i]:
            raise ValueError("BRANCH_PACKAGE_CHANGED")
        _store(dest, pack)
        packages.append(pack)
    ctx = cpu._context()
    status = dict(grant=grant, state="monitoring", tasks=[])
    pending = []
    active = 0
    for i, pack in enumerate(packages):
        ref = pack["attempts"][0]
        attempt = ctx.ledger.get_attempt(ref["attempt_id"])
        cold = False
        if attempt.normalized_state.value == "UNSUBMITTED" and not getattr(
            attempt, "scheduler_job_id", None
        ):
            try:
                ctx.ledger.get_submission_intent(ref["attempt_id"])
            except KeyError:
                cold = True
        if partial:
            known = partial["received"].get(ref["attempt_id"])
            if (
                cold != (ref["attempt_id"] in partial["unsubmitted"])
                or attempt.scheduler_job_id != known
                or attempt.task_id != ref["task_id"]
            ):
                raise ValueError("BRANCH_RECONCILE_REQUIRED")
            if known:
                prior_time = ctx.ledger.get_submission_intent(ref["attempt_id"]).updated_at
        state_done = (
            attempt.normalized_state.value == "FINISHED"
            and (base / f"outputs-{i}" / "verified.json").exists()
        )
        if state_done and attempt.task_id != ref["task_id"]:
            raise ValueError("BRANCH_ATTEMPT_MISMATCH")
        if partial and attempt.normalized_state.value == "FINISHED":
            state_done = True
        if not cold and not state_done:
            permit("reconcile", pack)
            cpu.run_cycle(pack)
            attempt = ctx.ledger.get_attempt(ref["attempt_id"])
            if partial and (
                attempt.scheduler_job_id != known
                or ctx.ledger.get_submission_intent(ref["attempt_id"]).updated_at <= prior_time
            ):
                raise ValueError("BRANCH_FRESH_RECEIPT_REQUIRED")
        state = attempt.normalized_state.value
        out = dict(**ref, state=state, job=attempt.scheduler_job_id)
        status["tasks"].append(out)
        if state == "FINISHED":
            if not attempt.scheduler_job_id:
                raise ValueError("BRANCH_MISSING_JOB_ID")
            with managed_session(cpu, ctx):
                out["acceptance"] = _collect(
                    ctx, pack, batch["items"][i], base / f"outputs-{i}", check
                )
        elif state == "UNSUBMITTED":
            try:
                ctx.ledger.get_submission_intent(ref["attempt_id"])
            except KeyError:
                pending.append((pack, out))
            else:
                status["state"] = "reconcile_required"
        elif state in {"WAITING", "RUNNING", "COMPLETING"}:
            active += 1
        else:
            status["state"] = (
                "stopped" if state in {"FAILED", "TERMINATED"} else "reconcile_required"
            )
    if status["state"] != "monitoring":
        return status
    if not pending and not active:
        status["state"] = "engineering_accepted"
        if batch["branch_report"]:
            status.update(_report(cpu, a, check, grant, status["tasks"]))
        return status
    for pack, out in pending:
        if active >= batch["max_parallel"]:
            break
        check()
        if partial and out["attempt_id"] not in partial["unsubmitted"]:
            raise ValueError("BRANCH_RECONCILE_REQUIRED")
        permit("submit", pack)
        cpu.run_cycle(pack, reconcile_only=False)
        attempt = ctx.ledger.get_attempt(out["attempt_id"])
        state = attempt.normalized_state.value
        out.update(state=state, job=attempt.scheduler_job_id)
        if state == "UNSUBMITTED":
            break
        if state not in {"WAITING", "RUNNING", "COMPLETING", "FINISHED"}:
            status["state"] = (
                "stopped" if state in {"FAILED", "TERMINATED"} else "reconcile_required"
            )
            break
        active += 1
    return status


def _report(cpu, a, check, grant, tasks):
    pin, rec = cpu.pin, cpu.record
    marker = "<!-- CPU_BATCH=" + grant + " OUTPUTS=" + content_hash(tasks) + " -->"
    with FileLock(str(index(pin, rec)) + ".lock", timeout=10):
        bound = select(pin, rec, a.round, a.binding_revision)
        item = bound.get("discussion")
        if not item or item.get("delivery", {}).get("target_digest") != cpu.scope["target_digest"]:
            raise ValueError("BRANCH_DELIVERY_REQUIRED")
        with FileLock(str(ledger(pin, bound)) + ".lock", timeout=10):
            rows = _ledger_items(pin, bound)
            if not any(
                r["public"]["stage"] == "acceptance"
                and not r.get("superseded_by")
                and marker in r["native"].get("body", "").splitlines()
                for r in rows
            ):
                return dict(state="awaiting_branch_acceptance", required_marker=marker)

            def authorize(key, body):
                check()
                if (
                    marker not in body.splitlines()
                    or key["target_digest"] != cpu.scope["target_digest"]
                ):
                    raise ValueError("BRANCH_REPORT_MISMATCH")
                return dict(decision_ref="branch-cpu:" + grant, proof=dict(grant=grant))

            check()
            receipt = _deliver(
                pin,
                rec,
                item,
                read_handoffs(pin, bound),
                rows,
                "publish-delivery",
                None,
                batch_authorize=authorize,
            )
            return dict(state="branch_report_verified", delivery_ref=receipt["delivery_ref"])
