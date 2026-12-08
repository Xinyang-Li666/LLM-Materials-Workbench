"""Run from outside the checkout with an isolated non-editable wheel installation."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import llm_materials
import llm_matgen
from llm_materials.codex_bridge import CodexBridge, CodexRequest, IntentKind, UserIntent
from llm_materials.config.bootstrap import initialize_local_workspace
from llm_materials.matgen.operation_models import StructureOperationRequest
from llm_materials.runtime import RuntimeSettings, build_runtime
from llm_materials.workflow.approval import content_hash
from llm_materials.workflow.artifacts import ResearchArtifactType
from pymatgen.core import Lattice, Structure


def main() -> None:
    for package in (llm_materials, llm_matgen):
        if "site-packages" not in str(Path(package.__file__).resolve()).lower():
            raise RuntimeError("smoke test must use installed wheels, not source imports")
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        config = root / "config"
        initialize_local_workspace(config)
        backend = build_runtime(RuntimeSettings(data_root=root / "state", project_root=config))
        project = "wheel-smoke"
        backend.workflow.create_project(project, "tester")
        source = root / "state" / "projects" / project / "sources" / "cu.vasp"
        source.parent.mkdir(parents=True)
        Structure(
            Lattice.cubic(3.6),
            ["Cu"] * 4,
            [[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]],
        ).to(fmt="poscar", filename=str(source))
        request = {
            "operation_id": "wheel-vacancy",
            "steps": [
                {
                    "step_id": "build",
                    "kind": "generate",
                    "request": {
                        "request_id": "wheel-1",
                        "generator": "vacancy",
                        "input_refs": ["sources/cu.vasp"],
                        "parameters": {
                            "target_elements": ["Cu"],
                            "counts": [1],
                            "variants_per_count": 1,
                        },
                        "formats": ["poscar"],
                        "seed": 9,
                        "max_structures": 1,
                        "max_atoms": 100,
                        "viewer": False,
                    },
                },
                {
                    "step_id": "export",
                    "kind": "export",
                    "formats": ["lammps-data"],
                    "lammps_type_map": {"1": "Al", "2": "Cu"},
                },
            ],
            "required_elements": ["Cu"],
            "max_total_structures": 1,
        }
        request_hash = content_hash(
            StructureOperationRequest.model_validate(request).model_dump(mode="json")
        )
        store = backend.workflow.artifacts
        design = store.write(project, ResearchArtifactType.DESIGN, 1, {"objective": "wheel test"})
        backend.workflow.approve_design(project, design.content_hash, "tester")
        plan = store.write(
            project,
            ResearchArtifactType.PLAN,
            1,
            {
                "steps": ["model"],
                "structure_operations": [
                    {"operation_id": "wheel-vacancy", "request_hash": request_hash}
                ],
            },
        )
        backend.workflow.approve_plan(project, plan.content_hash, "tester")
        backend.workflow.authorize_start(project, "tester")
        bridge = CodexBridge(backend)
        prepared = bridge.handle(
            CodexRequest(
                request_id="prepare",
                intent=UserIntent(
                    kind=IntentKind.PREPARE_STRUCTURES,
                    project_id=project,
                    payload={"structure_operation": request},
                ),
            )
        )
        if not prepared.ok or prepared.result is None:
            raise RuntimeError(f"wheel preparation failed: {prepared.error}")
        executed = bridge.handle(
            CodexRequest(
                request_id="execute",
                intent=UserIntent(
                    kind=IntentKind.EXECUTE_STRUCTURES,
                    project_id=project,
                    payload={
                        "manifest_version": prepared.result["manifest_version"],
                        "manifest_hash": prepared.result["manifest_hash"],
                    },
                ),
            )
        )
        if not executed.ok or executed.result is None:
            raise RuntimeError(f"wheel execution failed: {executed.error}")
        result = executed.result
        assert result["state"] == "completed" and len(result["outputs"]) == 1
        assert result["outputs"][0]["atom_count"] == 3
        assert result["exports"][0]["metadata"]["type_map"] == {
            "1": "Al",
            "2": "Cu",
        }
        print("WHEEL_SMOKE_OK")


if __name__ == "__main__":
    main()
