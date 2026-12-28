"""Read-only projection of stage evidence onto the current execution attempts."""
import json
import os
import re

from .project_files import _directory
from .source_catalog import DIGEST


def _versions(root, folder):
    path = root / folder
    if not path.exists():
        return []
    with _directory(path) as pinned, os.scandir(pinned) as entries:
        return sorted((int(e.name[1:-5]), f"{folder}/{e.name}") for e in entries
                      if re.fullmatch(r"v[0-9]{4,}\.json", e.name))


def _artifacts(root, project, read, kind):
    from llm_materials.workflow.approval import content_hash

    for version, path in _versions(root, "artifacts/" + kind):
        row = json.loads(read(path))
        if ((row["project_id"], row["artifact_type"], row["version"]) != (project, kind, version)
                or content_hash(row["content"]) != row["content_hash"]):
            raise ValueError("Invalid stage evidence identity")
        yield row["content_hash"], row["content"]


def _verify(root, read, completion, manifest, scopes):
    from llm_materials.workflow.approval import content_hash
    from llm_materials.workflow.artifacts import CheckReceipt

    key = completion["check_id"]
    if not DIGEST.fullmatch(key):
        raise ValueError("Invalid stage checker ID")
    versions = _versions(root, "artifacts/checks/" + key[:24])
    if not versions:
        raise ValueError("Missing stage checker receipt")
    receipt = CheckReceipt.model_validate_json(read(versions[-1][1]))
    deps = receipt.dependency_hashes
    expected = content_hash(dict(check_name=receipt.check_name,
                                 checker_version=receipt.checker_version, dependency_hashes=deps))
    outputs = completion["outputs"]
    rules = [s for s in scopes[deps["scope"]]["stages"]
             if s["stage_id"] == manifest["stage"]]
    if (len(rules) != 1 or rules[0]["completion_checker"] != receipt.check_name
            or rules[0]["completion_checker_version"] != receipt.checker_version
            or not (key == expected == receipt.check_id) or receipt.status != "passed"
            or receipt.invalidation_reason or not outputs or not isinstance(outputs, dict)
            or not all(DIGEST.fullmatch(v) for v in outputs.values())
            or deps["manifest"] != completion["manifest_hash"]
            or content_hash(manifest) != deps["manifest"]
            or deps["outputs"] != content_hash(outputs)):
        raise ValueError("Inconsistent stage completion")
    return outputs


def stage_states(root, project, read, manifests, ledger):
    """Do not turn named outputs or ambiguous attempts into task-level passes."""
    matches = {}
    for _, entry in _artifacts(root, project, read, "stage_completion"):
        digest = entry["manifest_hash"]
        if digest in manifests:
            if digest in matches:
                raise ValueError("Conflicting stage completions")
            matches[digest] = entry
    if not matches:
        return {}
    scopes = dict(_artifacts(root, project, read, "research_authorization"))
    result = {}
    for digest, completion in matches.items():
        manifest = manifests[digest]
        outputs = _verify(root, read, completion, manifest, scopes)
        ids = {t["task_id"] for t in manifest["tasks"]}
        if len(ids) != len(manifest["tasks"]):
            raise ValueError("Duplicate task in accepted manifest")
        for task in manifest["tasks"]:
            tid = task["task_id"]
            expected = [a["attempt_id"] for a in manifest.get("attempts", []) if a["task_id"] == tid]
            actual, attempts = ledger[tid]
            if not outputs.keys() <= ids:
                state = "unmapped"
            elif tid not in outputs:
                state = "not_listed"
            elif (len(expected) != 1 or len(attempts) != 1 or not expected[0]
                  or attempts[0] != (expected[0], "FINISHED")
                  or task.get("run_id") != project or not task.get("input_hash")
                  or not DIGEST.fullmatch(task["input_hash"])
                  or {k: v for k, v in task.items() if k != "execution_input_hash"} != actual):
                state = "conflict"
            else:
                state = "passed"
            result[tid] = state if tid not in result else "conflict"
    return result
