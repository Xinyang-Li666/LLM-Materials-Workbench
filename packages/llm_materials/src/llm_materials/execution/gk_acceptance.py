"""Offline check for the 1 ns GK archive and existing analysis. No scheduler calls."""
import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
import sqlite3

import numpy as np

from llm_materials.codex_bridge import IntentKind, UserIntent
from llm_materials.storage.layout import StorageLayout
from llm_materials.storage.event_store import EventStore
from llm_materials.workflow.approval import content_hash
from llm_materials.workflow.artifacts import CheckOutcome, ResearchArtifactStore, ResearchArtifactType as Kind
from llm_materials.workflow.research_authorization import ResearchAuthorizationService
from llm_materials.workflow.service import WorkflowService

NAME = "gk-1ns-heatflux"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def inside(root, name):
    path = (root / name).resolve(strict=True)
    require(path.is_relative_to(root.resolve()), "outside evidence root")
    return path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def atoms(path):
    lines = path.read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("Atoms"))
    n = next(int(line.split()[0]) for line in lines if line.endswith(" atoms"))
    pairs = [line.split()[:2] for line in lines[start+2:start+2+n]]
    result = dict(pairs)
    require(len(result) == n > 0, "invalid atom IDs")
    return result


def heatflux(path, row, curves):
    raw = np.loadtxt(path)
    require(raw.shape == (200001, 4) and np.isfinite(raw).all()
            and np.array_equal(raw[:, 0], np.arange(0, 1000001, 5)), "heat flux grid")
    require(row["heat_flux_rows"] == len(raw) and 0 <= row["fft_direct_relative_error"] < 1e-10,
            "FFT diagnostics")
    require(len(curves) == 5001 and all(c["candidate"] == row["candidate"] for c in curves)
            and np.allclose([c["lag_ps"] for c in curves], np.arange(5001)*.005, rtol=0, atol=1e-12),
            "lag grid")
    # Independent audit of the project's remote_recheck.py convention.
    for centered, key in [(False, "kappa_nominal"), (True, "kappa_centered")]:
        j = raw[:, 1:]
        temp = 1500
        if centered:
            j = j - j.mean(axis=0)
            temp = row["mean_T_K"]
        n = len(j)
        ft = np.fft.rfft(j, n=1 << (2*n-1).bit_length(), axis=0)
        ac = np.fft.irfft(ft.conj()*ft, axis=0)[:5001] / (n-np.arange(5001))[:, None]
        for lag in (0, 1, 100, 1000, 5000):
            direct = (j[:n-lag]*j[lag:]).mean(0)
            require(np.max(abs(ac[lag]-direct)) < 1e-10*np.max(abs(ac[0])), "FFT cross-check")
        require(temp > 0 and row["volume_A3"] > 0, "invalid normalization")
        scale = 1.602176634e-19/1e-22/(row["volume_A3"]*8.617343e-5*temp**2)
        k = np.r_[0., np.cumsum((ac[1:]+ac[:-1])*.0025, axis=0).mean(1)*scale]
        require(np.isfinite(k).all() and np.allclose(k, [c[key] for c in curves], atol=1e-8, rtol=1e-8)
                and np.isclose(k[999:5000:20].mean(), row[key+"_md"], atol=1e-8, rtol=1e-8),
                "GK curve or estimate mismatch")


def verify(root, pid, version, trial):
    layout = StorageLayout(root/".llm-materials")
    state = layout.project_dir(pid)
    store = ResearchArtifactStore(layout)
    svc = ResearchAuthorizationService(WorkflowService(EventStore(layout), artifacts=store))
    active = svc.active(pid)
    require(active, "no active approved scope")
    scope, policy = active
    batch = store.read(pid, Kind.SUBMISSION, version)
    usage, = [x for x in svc.completion_usages(pid, scope.content_hash)
              if x["manifest_hash"] == batch.content_hash]
    stage, = [x for x in policy.stages if x.stage_id == usage["stage_id"]]
    require((stage.completion_checker, stage.completion_checker_version) == (NAME, "1")
            and usage["manifest_version"] == version, "wrong checker or authorization")
    config = read(state/"execution-context.json")
    workspace = inside(state, config["workspace_root"])
    ledger = inside(state, config["ledger_path"])
    report = trial/f"GK验收_v{version}/验收与物性.json"
    remote_file = trial/f"GK远端摘要_v{version}.json"
    summary, remote = read(report), read(remote_file)
    require(summary["submission_hash"] == remote["submission_hash"] == batch.content_hash
            and summary["remote_sha256"] == digest(remote_file)
            and summary["fft_kernel_sha256"] == digest(root/"handover_tools/remote_recheck.py"),
            "analysis lineage")
    tasks = {x["task_id"]: x for x in batch.content["tasks"]}
    attempts = {x["task_id"]: x["attempt_id"] for x in batch.content["attempts"]}
    if getattr(getattr(getattr(policy,"trial_window",None),"rolling",None),"autonomy",None):
        from ..workflow.autonomous import effective_tasks
        live=effective_tasks(svc,pid,scope.content_hash,usage,svc.execution_context(pid))
        require(len(tasks)==len(batch.content["tasks"]) and len(attempts)==len(batch.content["attempts"])
                and tasks.keys()==attempts.keys()==usage["input_hashes"].keys()
                and len(tasks)==usage["task_count"],"original task set mismatch")
        tasks={k:tasks[k] for k in live}
        attempts={k:attempts[k] for k in live}
    else:
        live=usage["input_hashes"].keys()
        require(len(tasks)==len(batch.content["tasks"]) and len(attempts)==len(batch.content["attempts"])
                and len(tasks)==usage["task_count"],"original count mismatch")
    rows = {x["task_id"]: x for x in summary["results"]}
    require(tasks.keys() == attempts.keys() == rows.keys() == live
            == remote["tasks"].keys() and len(tasks) == len(summary["results"]) == len(live)
            == len(set(attempts.values())) > 0,
            "task set mismatch")
    outputs = {}
    with closing(sqlite3.connect(ledger.as_uri()+"?mode=ro", uri=True)) as db:
        for tid, task in tasks.items():
            aid, row = attempts[tid], rows[tid]
            record, = db.execute("SELECT body FROM execution_attempt WHERE task_id=? AND attempt_id=?",
                                 (tid, aid)).fetchone()
            attempt = json.loads(record)
            require(attempt["normalized_state"] == "FINISHED" and attempt["attempt_id"] == aid
                    and attempt["task_id"] == tid and attempt["scheduler_job_id"] == row["job_id"]
                    and task["execution_input_hash"] == usage["input_hashes"][tid], "task identity")
            receipt = inside(state/"artifacts/execution_collection", root/row["formal_archive"])
            collection = store.read(pid, Kind.EXECUTION_COLLECTION, int(receipt.stem[1:]))
            c = collection.content
            archive = c["archive"]
            require(receipt == collection.path.resolve() and digest(receipt) == row["formal_archive_sha256"]
                    and c["submission_hash"] == batch.content_hash and archive["attempt_id"] == aid
                    and archive["archive_completed"] is True and c["diagnostics_only"] is False
                    and not c["missing_files"] and c["scheduler_state"] == "FINISHED", "archive identity")
            folder = inside(state/"outputs", archive["server_root"])
            work = inside(workspace, task["work_path"])
            hashes = remote["tasks"][tid]
            archived = {x["relative_path"]:x["sha256"] for x in archive["artifacts"]}
            require((folder/"archive-completed.json").is_file(), "incomplete archive")
            for f in task["expected_outputs"]:
                require(digest(inside(folder, f)) == archived[f] == hashes[f], f)
            for f in task["forward_files"]:
                require(digest(inside(work, f)) == hashes[f], f)
            meta = read(work/"task-manifest.json")
            parent = read(work/"cte-parent-acceptance.json")
            source = inside(root, parent["scientific_parent_acceptance_ref"])
            evidence = read(source)
            require(parent["accepted"] is True and digest(source) == parent["scientific_parent_acceptance_sha256"]
                    and evidence["task"] == parent["parent_task_id"] and evidence["job"] == parent["parent_job_id"]
                    and evidence["hashes"]["npt_1500.data"] == parent["parent_data_sha256"]
                    == hashes["init_conf.lmp"] == row["parent_sha256"]
                    and meta["task_id"] == tid and meta["material_id"] == row["candidate"]
                    and all(parent[k] == v for k,v in meta["parent"].items()), "parent")
            contract = meta["scientific_contract"]
            ids = atoms(work/"init_conf.lmp")
            require(ids == atoms(folder/"nvt_parent.data") == atoms(folder/"nve_final.data")
                    and len(ids) == row["atom_count"]
                    and Counter(contract["type_map"][i] for i in ids.values()) == contract["counts"], "atom identity")
            log = (folder/"nve.log").read_text(errors="replace")
            require(contract["kind"] == "gk" and contract["nve_steps"] == 1000000
                    and contract["timestep_ps"] == .001 and contract["temperature_K"] == 1500
                    and f"APPROVED_MD_COMPLETE {tid}" in log.splitlines()
                    and f"for 1000000 steps with {len(ids)} atoms" in log
                    and not re.search(r"^\s*(ERROR:|FATAL|MPI_ABORT)|Lost atoms",log,re.M|re.I), "NVE")
            part = inside(trial/f"GK分项验收_v{version}", aid+".json")
            result = read(part)
            one, = result["results"]
            require(all(row[k] == v for k,v in one.items()) and row["heat_flux_sha256"] == archived["heatflux_raw.dat"],
                    "analysis mismatch")
            heatflux(folder/"heatflux_raw.dat", row, result["curves"])
            outputs[tid] = content_hash(dict(archive=digest(receipt), analysis=digest(part), result=row))
    deps = dict(scope=scope.content_hash, manifest=batch.content_hash, outputs=content_hash(outputs),
                summary=digest(report), remote=digest(remote_file), implementation=digest(Path(__file__)))
    return store, deps, outputs, report

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument("--manifest", type=int, required=True)
    parser.add_argument("--trial", required=True)
    parser.add_argument("--record", metavar="PREVIEW_DIGEST")
    opts = parser.parse_args()
    root = opts.root.resolve()
    pid = opts.project
    store, deps, outputs, report = verify(root, pid, opts.manifest, inside(root, opts.trial))
    token = content_hash(dict(project=pid, checker=NAME, version="1", dependencies=deps))
    print(json.dumps(dict(manifest=deps["manifest"], count=len(outputs), preview_digest=token)))
    if opts.record is None:
        return
    require(opts.record == token, "preview changed")
    from llm_materials.runtime import build_runtime, RuntimeSettings
    backend = build_runtime(RuntimeSettings(data_root=root/".llm-materials"))
    check = store.run_check_once(pid, NAME, dependency_hashes=deps, checker_version="1",
        checker=lambda: CheckOutcome(status="passed", evidence_refs=(report.relative_to(root).as_posix(),)))
    require(check.status == "passed", "check failed")
    result = backend.execute(UserIntent(kind=IntentKind.RECORD_STAGE_COMPLETION, project_id=pid,
        payload=dict(manifest_hash=deps["manifest"], outputs=outputs, check_id=check.check_id)))
    print(result)


if __name__ == "__main__":
    main()
