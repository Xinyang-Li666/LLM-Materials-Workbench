"""Opt-in single R00 validation with immutable scientific inputs and bounded environment repairs."""

import json
import re
from copy import copy, deepcopy
from pathlib import Path

from llm_materials.execution.dispatcher import execution_input_hash
from llm_materials.workflow.approval import content_hash

from harness.services.mcp import scoped_path

from .branch_cpu import _read, _store

FIXES = {
    "JAX_USER_SITE_CONFLICT": ("PYTHONNOUSERSITE", "1"),
    "JAX_ACCELERATOR_DISCOVERY": ("JAX_PLATFORMS", "cpu"),
    "JAX_PERSISTENT_CACHE": ("JAX_ENABLE_COMPILATION_CACHE", "false"),
}
DIAG = "startup-status.json"


def policy(cpu, spec, rows, path):
    p = spec["repair"]
    if (
        len(rows) != 1
        or rows[0]["package"]
        or spec.get("branch_report")
        or spec.get("claim")
        or set(p)
        != {"structures", "model", "kernel", "parameters", "max_retries", "previous_package"}
        or type(p["max_retries"]) is not int
        or not 1 <= p["max_retries"] <= 3
    ):
        raise ValueError("REPAIR_SCOPE")
    row = rows[0]
    task = row["inputs"]["tasks"][0]
    if (
        not re.fullmatch(
            re.escape(cpu.target["branch_id"]) + r"-r00(?:-[a-z0-9]+)*", task["task_id"]
        )
        or re.search(r"(?i)(?:^|-)p(?:0[1-9]|10)(?:-|$)", task["task_id"])
        or row["label"] != "R00"
        or len(p["structures"]) != 10
        or not row["checks"]
        or DIAG not in task["backward_files"]
        or DIAG in task["expected_outputs"]
    ):
        raise ValueError("REPAIR_R00_ONLY")
    names = [*p["structures"], p["model"], p["kernel"], p["parameters"]]
    files = task["forward_files"]
    if (
        len({n.casefold() for n in names}) != 13
        or not set(names) <= set(files)
        or any(Path(n).as_posix() != n or ":" in n for n in files)
        or set(map(str.casefold, files)) & set(map(str.casefold, task["backward_files"]))
    ):
        raise ValueError("REPAIR_FILE_SCOPE")
    src = cpu.raw["workspace_root"] / task["work_path"]
    for name in files:
        scoped_path(src / name, src)
    if execution_input_hash(src, files) != task["input_hash"]:
        raise ValueError("REPAIR_INPUT_CHANGED")
    prior = None
    if p["previous_package"] is not None:
        saved = _read(path("packages", p["previous_package"]))
        pack = saved["package"]
        if (
            content_hash(saved) != p["previous_package"]
            or pack["scope"] != cpu.scope
            or len(pack["attempts"]) != 1
            or pack["attempts"][0]["task_id"] == task["task_id"]
        ):
            raise ValueError("REPAIR_PREDECESSOR")
        prior = pack["attempts"][0]
    return dict(**p, prior=prior, fixes={k: list(v) for k, v in FIXES.items()})


def prompt(d, grant):
    from .branch_cpu_batch import _prompt

    batch = d["batch"]
    p = batch["repair"]
    r = batch["items"][0]["inputs"]["resources"]
    n = p["max_retries"]
    cost = (1 + n) * r["nodes"] * r["cpu_per_node"] * r["walltime_minutes"]
    header = _prompt(d, grant).splitlines()[:4]
    lines = header + [
        f"仅 R00 启动验证，首试 1 次，最多额外 {n} 次，并发 1，总上限 {cost} 核分钟。",
        f"冻结 10 个结构、模型、内核、参数和判据。截止 {d['until']}。",
        "仅可按失败诊断逐项调整 " + "、".join(k + "=" + v for k, v in FIXES.values()) + "。",
        "允许检查、诊断、重打包、提交、对账、回收及工程验收。未知提交只对账。",
        "科学失败、范围变化、预算不足、撤销或到期停止。可要求负责人按授权摘要撤销。",
        "不含后续任务或报告。授权摘要 " + grant,
        "同意请单独回复下一行。",
        "确认有限修复",
    ]
    return "\n".join(lines)


def _failed(ledger, ref):
    attempt = ledger.get_attempt(ref["attempt_id"])
    if (
        attempt.task_id != ref["task_id"]
        or not attempt.scheduler_job_id
        or attempt.normalized_state.value != "FAILED"
        or [a.attempt_id for a in ledger.attempts_for_task(attempt.task_id)] != [attempt.attempt_id]
    ):
        raise ValueError("REPAIR_TERMINAL_REQUIRED")
    return attempt


def _diagnose(ctx, attempt, folder, check):
    receipt = folder / "diagnostic.json"
    if receipt.exists():
        data = _read(receipt)
    else:
        task = ctx.ledger.get_task(attempt.task_id)
        work = ctx.adapter.workspace_root / task.work_path
        output = scoped_path(work / DIAG, work)
        if output.exists():
            raise ValueError("REPAIR_DIAGNOSTIC_RECONCILE")
        prepared = ctx.adapter.prepared(attempt.attempt_id)
        subset = copy(prepared.submission)
        subset.belonging_tasks = [copy(prepared.task)]
        subset.belonging_tasks[0].backward_files = [DIAG]
        subset.backward_common_files = []
        check()
        prepared.machine.context.download(subset, check_exists=True, mark_failure=False)
        if not output.is_file() or output.stat().st_size > 4096:
            raise ValueError("REPAIR_NO_DIAGNOSTIC")
        data = json.loads(output.read_bytes())
        _store(receipt, data)
    code = data.get("code")
    if code not in FIXES or data != dict(
        code=code, phase="startup", job_id=attempt.scheduler_job_id
    ):
        raise ValueError("REPAIR_UNRECOGNIZED_FAILURE")
    return code


def _stage(cpu, original, data):
    task = data["tasks"][0]
    src = cpu.raw["workspace_root"] / original["work_path"]
    dst = scoped_path(cpu.raw["workspace_root"] / task["work_path"], src.parent)
    for name in task["forward_files"]:
        source = scoped_path(src / name, src)
        target = scoped_path(dst / name, dst)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            import shutil

            with source.open("rb") as inp, target.open("xb") as out:
                shutil.copyfileobj(inp, out)
            shutil.copymode(source, target)
    if execution_input_hash(dst, task["forward_files"]) != original["input_hash"]:
        raise ValueError("REPAIR_INPUT_CHANGED")


def cycle(cpu, batch, base, check, permit, grant, a):
    from .branch_cpu_batch import _cycle

    ctx = cpu._context()
    policy = batch["repair"]
    if policy["prior"]:
        _failed(ctx.ledger, policy["prior"])
    row = deepcopy(batch["items"][0])
    data = row["inputs"]
    original = deepcopy(data["tasks"][0])
    resources = data["resources"]
    cost = resources["nodes"] * resources["cpu_per_node"] * resources["walltime_minutes"]
    history = []
    for i in range(1 + policy["max_retries"]):
        check()
        folder = base / str(i)
        task = data["tasks"][0]
        request = cpu.prepare_request(**data)
        reserved = (i + 1) * cost
        intent = folder / "reservation.json"
        if not intent.exists() and ctx.ledger.attempts_for_task(task["task_id"]):
            raise ValueError("REPAIR_FRESH_TASK_REQUIRED")
        _store(
            intent,
            dict(grant=grant, index=i, digest=request["digest"], cumulative_core_minutes=reserved),
        )
        if i:
            _stage(cpu, original, data)
        result = _cycle(cpu, dict(batch, items=[row]), folder, check, permit, grant, a)
        out = result["tasks"][0]
        history.append(dict(out))
        result.update(history=history, reserved_core_minutes=reserved)
        if out["state"] != "FAILED" or i == policy["max_retries"]:
            return result
        attempt = _failed(ctx.ledger, out)
        if attempt.used_budget.cpu_hours * 60 > cost or attempt.used_budget.gpu_hours:
            raise ValueError("REPAIR_BUDGET_EXCEEDED")
        from harness.services.lead.branch_cpu import managed_session

        with managed_session(cpu, ctx):
            code = _diagnose(ctx, attempt, folder, check)
        key, value = FIXES[code]
        if resources["environment_values"].get(key) == value:
            raise ValueError("REPAIR_ALREADY_APPLIED")
        _store(folder / "change.json", dict(attempt=out, reason=code, environment={key: value}))
        resources["environment_values"][key] = value
        suffix = f"-fix{i + 1}"
        task["task_id"] = original["task_id"] + suffix
        task["work_path"] = original["work_path"] + suffix
