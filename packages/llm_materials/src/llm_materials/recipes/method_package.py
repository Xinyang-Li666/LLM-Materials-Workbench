"""Prepare project inputs and verify archived results. No execution authority."""
import hashlib
import json
from pathlib import Path

from llm_materials.execution.dispatcher import execution_input_hash
from llm_materials.execution.models import ExecutionTask
from llm_materials.workflow.approval import content_hash
from llm_materials.workflow.prepared_package import stage_execution_package
from . import deepmd_reuse

META = "method-analysis.json"
CTE = "linear-thermal-expansion"
DP = "deepmd-active-learning"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, ensure_ascii=False).encode()


def _inside(root, path):
    target = (root / path).resolve()
    _require(target.is_relative_to(root.resolve()), "path outside project scope")
    return target


def stage(method, tasks, resources, strategy, workspace, files, options):
    """Return a normal prepared-package draft. Caller supplies real task identities."""
    tasks = [ExecutionTask.model_validate(t) for t in tasks]
    ids = {t.task_id for t in tasks}
    root = Path(workspace).resolve()
    paths = [_inside(root, t.work_path) for t in tasks]
    _require(tasks and len(ids) == len(tasks) and set(files) == ids
             and len({t.run_id for t in tasks}) == 1, "task identity mismatch")
    _require(len(set(paths)) == len(paths) and root not in paths
             and not any(p in q.parents for p in paths for q in paths), "shared work directory")
    _require(all(
        str(Path(t.work_path).as_posix()) == t.work_path and ":" not in t.work_path for t in tasks
    ), "invalid work path")
    prepared, data = [], {}
    if method == DP:
        _require(set(options) == {"training","model_file"}, "unexpected DeepMD options")
        members = deepmd_reuse.run(options["training"])["members"]
        _require(len(tasks) == len(members), "one task per seed")
        model = options["model_file"]
        _require(model not in ("train.stderr.log", "lcurve.out", META, "input.json"), "model collision")
    elif method == CTE:
        _require(set(options) == {"temperatures_K","start_exclusive","end_inclusive","stride"},
                 "unexpected CTE options")
        temps = options["temperatures_K"]
        _require(isinstance(temps,list) and len(temps) >= 2 and all(type(t) is int and t > 0 for t in temps)
                 and temps == sorted(set(temps)), "invalid temperature schedule")
        start, end, stride = (options[k] for k in ("start_exclusive","end_inclusive","stride"))
        _require(all(type(n) is int for n in (start,end,stride)) and 0 <= start < end
                 and stride > 0 and (end-start) % stride == 0, "invalid sample window")
    else:
        raise ValueError("unsupported method")
    for i, t in enumerate(tasks):
        inputs = dict(files[t.task_id])
        _require(set(inputs) == set(t.forward_files) and META not in inputs, "input list mismatch")
        meta = dict(method=method, version=1, task=t.task_id, project=t.run_id)
        if method == DP:
            member = members[i]
            cfg = member["input"]
            steps = cfg["training"].get("numb_steps")
            _require(steps and "input.json" not in inputs, "need explicit step limit and generated input")
            _require(model in ("model.ckpt", f"model.ckpt-{steps}.pt"), "wrong final checkpoint")
            inputs["input.json"] = _encode(cfg)
            meta.update(seed=member["seed"], model_file=model, expected_steps=steps,
                        training_hash=content_hash(options["training"]))
            required = {model, "train.stderr.log", "lcurve.out"}
        else:
            required = {f"cte_{t}.log" for t in temps}
            meta["sampling"] = options
        _require(required <= set(t.expected_outputs) <= set(t.backward_files), "missing required outputs")
        inputs[META] = _encode(meta)
        _require(not set(inputs).intersection(t.backward_files), "output overwrites input")
        _require(all(isinstance(v,bytes) for v in inputs.values()), "expected input bytes")
        names = [*inputs,*t.backward_files]
        _require(all(":" not in n and n not in (".","") and Path(n).as_posix() == n for n in names)
                 and len(set(n.casefold() for n in names)) == len(names), "unsafe file names")
        prepared.append(ExecutionTask.model_validate(dict(t.model_dump(),forward_files=list(inputs))))
        data[t.task_id] = inputs
    return stage_execution_package(prepared, resources, strategy, root, data)


def collected(state, workspace, *, project, submission_version, submission_hash, collection_version, task_id):
    """Read the exact formal receipt versions and the matching frozen inputs."""
    state = Path(state).resolve()
    def read(kind, version):
        _require(type(version) is int and version > 0, "invalid version")
        row = json.loads(_inside(state, f"artifacts/{kind}/v{version:04d}.json").read_bytes())
        _require((row["project_id"],row["artifact_type"],row["version"]) == (project,kind,version)
                 and content_hash(row["content"]) == row["content_hash"], "artifact identity mismatch")
        return row["content"]

    manifest = read("submission", submission_version)
    record = read("execution_collection", collection_version)
    _require(content_hash(manifest) == submission_hash == record["submission_hash"], "submission mismatch")
    task, = [t for t in manifest["tasks"] if t["task_id"] == task_id]
    attempt, = [a["attempt_id"] for a in manifest["attempts"] if a["task_id"] == task_id]
    checked = ExecutionTask.model_validate({k:v for k,v in task.items() if k != "execution_input_hash"})
    work = _inside(Path(workspace), checked.work_path)
    _require(len([a for a in manifest["attempts"] if a["attempt_id"] == attempt]) == 1, "ambiguous attempt")
    _require(checked.run_id == project and META in checked.forward_files, "wrong task")
    for name in checked.forward_files:
        _inside(work,name)
    _require(execution_input_hash(work,checked.forward_files) == checked.input_hash
             == task["execution_input_hash"], "frozen inputs changed")
    meta = json.loads((work/META).read_bytes())
    _require((meta["project"],meta["task"],meta["version"]) == (project,task_id,1), "metadata mismatch")
    archive = record["archive"]
    _require(record["scheduler_state"] == "FINISHED" and record["diagnostics_only"] is False
             and record["missing_files"] == [] and archive["archive_completed"] is True
             and archive["attempt_id"] == attempt, "incomplete or unrelated archive")
    folder = _inside(_inside(state,"outputs"), archive["server_root"])
    marker = json.loads(_inside(folder,"archive-completed.json").read_bytes())
    _require(marker["event"] == "archive_completed" and marker["attempt_id"] == attempt
             and marker["manifest_id"] == archive["manifest_id"]
             and json.loads(_inside(folder,"manifest.json").read_bytes()) == archive, "archive mismatch")
    entries = {a["relative_path"]:a for a in archive["artifacts"]}
    _require(len(entries) == len(archive["artifacts"]) and set(entries) == set(checked.backward_files),
             "archive file set mismatch")
    hashes, logs = {}, {}
    for name in checked.expected_outputs:
        item = entries[name]
        path = _inside(folder,name)
        if name == meta.get("model_file"):
            _require(path.stat().st_size > 0, "empty model")
            with path.open("rb") as f:
                digest = hashlib.file_digest(f,"sha256").hexdigest()
        else:
            with path.open("rb") as f:
                if name in ("train.stderr.log","lcurve.out","val.log") or name.startswith("cte_"):
                    logs[name] = f.read()
                    digest = hashlib.sha256(logs[name]).hexdigest()
                else:
                    digest = hashlib.file_digest(f,"sha256").hexdigest()
        _require(item["category"] == "output" and digest == item["sha256"]
                 and path.stat().st_size == item["size_bytes"], "changed output")
        hashes[name] = digest
    if meta["method"] == CTE:
        from .cte_collection import analyze
        result = analyze(logs,meta["sampling"])
    else:
        from .deepmd_collection import analyze
        _require(meta["method"] == DP and "input.json" in checked.forward_files, "unknown training input")
        cfg = json.loads((work/"input.json").read_bytes())
        _require(cfg["training"]["seed"] == meta["seed"] and
                 cfg["training"]["numb_steps"] == meta["expected_steps"], "wrong member")
        result = analyze(logs,dict(expected_steps=meta["expected_steps"],model_sha256=hashes[meta["model_file"]]))
    return dict(method=meta, attempt_id=attempt, submission_hash=submission_hash,
                task_id=task_id, project=project, input_hash=checked.input_hash,
                collection_hash=content_hash(record), output_hashes=hashes, result=result,
                scientific_acceptance=False)
