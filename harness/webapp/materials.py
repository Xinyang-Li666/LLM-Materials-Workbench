"""Read the bundled, project-owned perovskite property snapshot."""

import json
from hashlib import sha256
from pathlib import Path

from starlette.responses import JSONResponse

from harness.services.mcp import scoped_path

from .contracts import Fault

PROJECT = "perovskite-low-kappa-high-cte-20261012"
DIRECTORY = Path(__file__).resolve().parent / "testdata"
DATASET = DIRECTORY / "perovskite-materials.json"


def prepare_materials(queries, session, pid, params):
    if pid != PROJECT or session.workspace_id != "llm-materials":
        raise Fault(404)
    state = queries.resolveSnapshot(session, pid, None, "materials")
    if params.keys() - {"formula"}:
        raise Fault(400)

    # The selector is a value in the snapshot and never participates in path resolution.
    raw = scoped_path(DATASET, DIRECTORY).read_bytes()
    dataset = json.loads(raw)
    if dataset["project_id"] != state.pin.project_id:
        raise Fault(404)
    items = dataset["items"]
    if "formula" in params:
        items = [
            item
            for item in items
            if params["formula"] in (item["formula"], item["formula_nominal"])
        ]
    response = JSONResponse(
        {
            "snapshot": {
                "dataset": dataset["dataset"],
                "source_file": f"harness/webapp/testdata/{DATASET.name}",
                "sha256": sha256(raw).hexdigest(),
            },
            "items": items,
        }
    )

    def recheck():
        fresh = queries.resolveSnapshot(session, pid, None, "materials")
        if (
            fresh.pin != state.pin
            or queries.registry.resolve(pid, session.grant.ownership_version) != state.pin
        ):
            raise Fault(409, "BINDING_CHANGED")
        if any(
            word and word in response.body
            for word in set(state.reads.literals) | set(fresh.reads.literals)
        ):
            raise Fault(403)

    return response, recheck
