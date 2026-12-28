"""Review a main report independently of computation and research rounds."""

from contextlib import nullcontext
import argparse
import json
import os
import re
from hashlib import sha256

from llm_materials.design.reporting import _immutable, _links, write_main_report
from llm_materials.workflow.approval import content_hash
from llm_materials.workflow.report_targets import check_target, target_lock
from llm_materials.workflow.research_updates import assess
from harness.services.lead.research_branches import report_path, project_dir, branch_for_task
from harness.services.mcp import scoped_path
from . import documents
from .workflow_assignment import active_assignment, assignment
from .workflow_claude import _binding, _controller, _scope
from .workflow_handoff import _native_root, native_turn
from .workflow_native_spawn import task_name, verify_spawn
from .workflow_owner_handoff import human_confirmation, _thread_log


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def context(reg, pin, thread, task, rev):
    record = assignment(pin, thread, task_ref=task)
    require(
        record
        and (active_assignment(pin, thread) or {}).get("task_ref") == task
        and not branch_for_task(project_dir(pin), task),
        "active main assignment required",
    )
    binding = _binding(_controller(reg, pin, record), _scope(record), rev)
    route = binding["routes"]["acceptance"]["cli"]
    require(route["channel"] == "codex-native", "native acceptance route required")
    return dict(
        project=pin.project_id,
        ownership=pin.ownership_version,
        task=task,
        thread=thread,
        revision=rev,
        model=route["model"],
        effort=route["effort"],
        seat="acceptance",
    )


def receipt(ctx, did, child, turn, digest):
    require(child and turn, "child and turn required")
    root = _native_root()
    parent = ctx["thread"]
    envelopes = []
    native = native_turn(root, parent, child, turn, envelopes=envelopes)
    require(all(native[k] == ctx[k] for k in ("model", "effort")), "acceptance model changed")
    if native.get("input_marker"):
        require(native["input_marker"] == did, "dispatch mismatch")
    else:
        proof, challenge = verify_spawn(
            _thread_log(root, parent),
            parent,
            native,
            envelopes,
            dict(dispatch_id=did, round_id="report", seat="acceptance"),
        )
        require(not challenge and proof["method"] == "native_task_name", "dispatch not verified")
        native["spawn"] = proof
    result = json.loads(native["body"])
    require(
        result["dispatch_id"] == did
        and result["candidate_sha256"] == digest
        and result["verdict"] in ("accept", "revise")
        and isinstance(result["findings"], str)
        and result["findings"].strip(),
        "invalid report review",
    )
    return dict(native=native, result=result)


def save(folder, name, data, root):
    return _immutable(
        folder / name, json.dumps(data, sort_keys=True, ensure_ascii=False).encode(), root
    )


def run(reg, pin, thread, args):
    base = pin.state_root
    root = documents.project_root(pin)
    project = project_dir(pin)
    require(documents.document_root(pin).resolve() == root.resolve(), "external root unsupported")
    with (
        nullcontext()
        if args.action in ("check", "status", "preview", "model-status", "model-preview")
        else target_lock(base)
    ):
        snapshot = reg.snapshot()
        require(
            snapshot.resolve(pin.project_id, pin.ownership_version) == pin, "registration changed"
        )
        ctx = context(reg, pin, thread, args.task_ref, args.binding_revision)
        directory = scoped_path(project / "routing/report-reviews", project)
        from .report_model import route

        path = scoped_path(directory / ("model-" + sha256(args.task_ref.encode()).hexdigest() + ".json"), project)
        ctx = route(ctx, path, args, lambda data: save(directory, path.name, data, root))
        if args.action.startswith("model-"):
            return ctx
        create = args.action in ("check", "prepare")
        if create:
            main = args.main
            candidate = args.candidate
        else:
            did = args.dispatch or ""
            require(re.fullmatch("[0-9a-f]{64}", did), "dispatch required")
            folder = scoped_path(directory / did, project)
            intent = json.loads((folder / "intent.json").read_bytes())
            require(
                intent["context"] == ctx and did == content_hash(intent), "report scope changed"
            )
            main, candidate = intent["main"], intent["candidate"]
        current = report_path(root, main)
        require(current.is_file(), "existing main report required")
        for other in snapshot.pins:
            docs = other.as_dict().get("documents") or {}
            if docs:
                other_root = documents.document_root(other)
                reserved = list(docs.get("historical_paths", []))
                if other.project_id != pin.project_id:
                    reserved.append(docs["main"])
                require(
                    all((other_root / name).resolve() != current for name in reserved),
                    "reserved by existing document registration",
                )
        if "documents" in pin.as_dict():
            require(documents.access(pin, False)[0] == main, "registered main differs")
        check_target(base, pin.project_id, main, version=pin.ownership_version)
        original = current.read_bytes()
        live = sha256(original).hexdigest()
        if create:
            data = original
            if candidate:
                source = report_path(root, candidate)
                require(
                    source.parent == current.parent and source != current, "use a sibling draft"
                )
                data = source.read_bytes()
                require(data != original, "no change")
                validate(data, current, root)
            intent = dict(
                context=ctx,
                main=main,
                candidate=candidate,
                expected=live,
                digest=sha256(data).hexdigest(),
            )
            did = content_hash(intent)
            folder = scoped_path(directory / did, project)
            info = dict(dispatch=did, **intent)
            if args.action == "check":
                return dict(status="checked", **info)
            if (folder / "intent.json").exists():
                return dict(status="already_prepared", **info)
            _immutable(folder / "before.md", original, root)
            if candidate:
                _immutable(folder / "candidate.md", data, root)
            save(folder, "intent.json", intent, root)
            if not candidate:
                return dict(status="binding_only", **info)
            msg = (
                f"WORKFLOW_DISPATCH={did}\n仅验收主报告，项目 {pin.project_id}，根目录 {root}。"
                f"只读对照 {main} 和 {candidate}，核对文件 SHA256 分别为 {live} 和 {intent['digest']}。"
                "核对关键数值和证据、单位、反例、结论边界、图表出处、正文与实验记录分离。"
                "缺证或摘要不符须 revise。禁止写文件、派发、提交或联网。只返回 JSON，"
                "字段 dispatch_id、candidate_sha256、verdict（accept 或 revise）、findings（中文核查依据和发现）。"
            )
            return dict(status="ready", task_name=task_name(did), message=msg, **info)
        result_path = folder / "published.json"
        if result_path.exists():
            return dict(status="published", current=live == intent["digest"], dispatch=did)
        committed = folder / "approved.json"
        review = folder / "review.json"
        if args.action == "status":
            return dict(
                dispatch=did,
                approved=committed.exists(),
                unchanged=live == intent["expected"],
                review=json.loads(review.read_bytes())["result"] if review.exists() else None,
                **intent,
            )
        require(
            live == intent["expected"] or committed.exists() and live == intent["digest"],
            "main changed",
        )
        require(
            sha256((folder / "before.md").read_bytes()).hexdigest() == intent["expected"],
            "snapshot changed",
        )
        findings = ""
        if candidate:
            data = (folder / "candidate.md").read_bytes()
            require(
                sha256(data).hexdigest() == intent["digest"]
                and report_path(root, candidate).read_bytes() == data,
                "candidate changed",
            )
            validate(data, current, root)
            if args.action == "recover":
                proof = receipt(ctx, did, args.child, args.turn, intent["digest"])
                save(folder, "review.json", proof, root)
                return proof["result"]
            require(review.exists(), "native review required")
            proof = json.loads(review.read_bytes())
            native = proof["native"]
            require(
                proof == receipt(ctx, did, native["child"], native["turn"], intent["digest"])
                and proof["result"]["verdict"] == "accept",
                "revision required",
            )
            findings = proof["result"]["findings"]
        mode = "绑定并更新" if candidate else "仅绑定"
        phrase = f"确认{mode}主报告 {did[:12]}"
        prompt = (
            f"{mode}主报告 {main}\n项目 {pin.project_id}，委托 {args.task_ref}，版本 {args.binding_revision}\n"
            f"原件 {intent['expected']}\n目标 {intent['digest']}\n"
            f"记录 {did}\n"
            + (f"验收 {content_hash(proof)}\n" if candidate else "")
            + f"仅限此次操作，保留原件，不授权计算。请直接回复最后一行。\n{phrase}"
        )
        if args.action == "preview":
            return dict(prompt=prompt, findings=findings)
        require(args.action == "publish", "invalid action")
        ids = [args.prompt_turn, args.prompt_id, args.reply_turn, args.reply_id]
        require(all(ids), "native prompt and reply required")
        approval = human_confirmation(
            _native_root(),
            thread,
            ids[2],
            ids[3],
            dict(turn=ids[0], message_id=ids[1]),
            phrase=phrase,
            expected_prompt=prompt,
        )
        save(folder, "approved.json", dict(prompt=prompt, approval=approval), root)
        check_target(base, pin.project_id, main, version=pin.ownership_version, proof=did)
        if candidate and live != intent["digest"]:
            ref = save(folder, "target.json", dict(report_path=main), root)
            write_main_report(
                ref,
                _immutable(folder / "candidate.md", data, root),
                expected_sha256=intent["expected"],
                project_root=root,
            )
        require(
            sha256(current.read_bytes()).hexdigest() == intent["digest"], "publication conflict"
        )
        result = dict(status="published", dispatch=did, main=main, digest=intent["digest"])
        save(folder, "published.json", result, root)
        return result


def validate(data, path, root):
    text = data.decode("utf8")
    errors = assess(text)
    require(not errors, "；".join(errors))
    _links(text, path, root)


def main():
    from .serve import workbench_registry

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=[
            "model-preview",
            "model-bind",
            "model-status",
            "check",
            "prepare",
            "status",
            "recover",
            "preview",
            "publish",
        ],
    )
    parser.add_argument("project")
    parser.add_argument("task_ref")
    for opt in ("ownership-version", "binding-revision"):
        parser.add_argument("--" + opt, type=int, required=True)
    for opt in (
        "main",
        "candidate",
        "dispatch",
        "child",
        "turn",
        "prompt-turn",
        "prompt-id",
        "reply-turn",
        "reply-id",
    ):
        parser.add_argument("--" + opt)
    parser.add_argument("--model")
    parser.add_argument("--effort")
    parser.add_argument("--direct-correction", action="store_true")
    args = parser.parse_args()
    registry = workbench_registry()
    pin = registry.resolve(args.project, args.ownership_version)
    print(json.dumps(run(registry, pin, os.environ["CODEX_THREAD_ID"], args), ensure_ascii=False))


if __name__ == "__main__":
    main()
