"""Command-line entry point for the auditable core workflow."""

import argparse
import json
from pathlib import Path

from pydantic import ValidationError

from llm_materials.codex_bridge import (
    CodexBridge,
    CodexError,
    CodexRequest,
    CodexResponse,
)
from llm_materials.config import (
    ConfigLoadError,
    diagnose_local_config,
    initialize_local_workspace,
    load_local_config,
)
from llm_materials.runtime import ConfigurationRequired, RuntimeSettings, build_runtime
from llm_materials.storage.event_store import CorruptEventLog
from llm_materials.workflow.approval import ApprovalError
from llm_materials.workflow.service import WorkflowError, WorkflowService


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="llm-materials")
    parser.add_argument("--data-root", type=Path, default=Path(".llm-materials"))
    parser.add_argument("--project-root", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)

    from llm_materials.recipes import catalog

    catalog.arguments(commands.add_parser("methods", help="只读查询计算方法"))
    recommend = commands.add_parser("recommend-models", help="按宿主清单只读推荐模型")
    recommend.add_argument("--catalog", type=Path, required=True)
    recommend.add_argument("--codex-only", action="store_true")
    project = commands.add_parser("project")
    project_commands = project.add_subparsers(dest="project_command", required=True)
    create = project_commands.add_parser("create")
    _add_project_and_actor(create)

    approve = commands.add_parser("approve")
    approval_commands = approve.add_subparsers(dest="approval_stage", required=True)
    for stage in ("design", "plan"):
        approval = approval_commands.add_parser(stage)
        _add_project_and_actor(approval)
        approval.add_argument("--artifact-hash", required=True)

    start = commands.add_parser("start")
    _add_project_and_actor(start)

    status = commands.add_parser("status")
    status.add_argument("--project-id", required=True)

    agent = commands.add_parser("agent")
    agent.add_argument("--request-json", required=True)

    config = commands.add_parser("config")
    config_commands = config.add_subparsers(dest="config_command", required=True)
    config_commands.add_parser("init")
    config_commands.add_parser("status")
    return parser


def _add_project_and_actor(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--project-id", required=True)
    parser.add_argument("--actor", required=True)


def _state_result(service: WorkflowService, project_id: str) -> dict[str, object]:
    state = service.status(project_id)
    return {
        "project_id": state.project_id,
        "revision": state.revision,
        "phase": state.phase.value,
    }


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "recommend-models":
        from llm_materials.routing import recommendations

        return recommendations.run(args)
    if args.command == "methods":
        from llm_materials.recipes import catalog

        return catalog.run(args)
    if args.command == "config":
        return _handle_config(args)
    try:
        runtime = build_runtime(
            RuntimeSettings(
                data_root=args.data_root,
                project_root=args.project_root if args.command == "agent" else None,
            )
        )
    except ConfigurationRequired as exc:
        response = CodexResponse(
            request_id=_request_id_or_default(getattr(args, "request_json", "")),
            ok=False,
            error=CodexError(
                code=exc.code,
                message="Private local configuration is required.",
                next_actions=("Initialize and review .local/config.json.",),
            ),
        )
        print(response.model_dump_json())
        return 2
    service = runtime.workflow
    try:
        result: dict[str, object]
        if args.command == "agent":
            try:
                request = CodexRequest.model_validate_json(args.request_json)
            except ValidationError as exc:
                request_id = _request_id_or_default(args.request_json)
                response = CodexResponse(
                    request_id=request_id,
                    ok=False,
                    error=CodexError(
                        code="INVALID_REQUEST",
                        message=str(exc),
                        next_actions=(
                            "Provide a request_id and a complete structured intent.",
                        ),
                    ),
                )
                print(response.model_dump_json())
                return 2
            response = CodexBridge(runtime).handle(request)
            print(response.model_dump_json())
            return 0 if response.ok else 2
        if args.command == "project" and args.project_command == "create":
            state = service.create_project(args.project_id, args.actor)
            result = {
                "project_id": state.project_id,
                "revision": state.revision,
                "phase": state.phase.value,
            }
        elif args.command == "approve":
            if args.approval_stage == "design":
                approval = service.approve_design(args.project_id, args.artifact_hash, args.actor)
            else:
                approval = service.approve_plan(args.project_id, args.artifact_hash, args.actor)
            result = _state_result(service, args.project_id)
            result.update(
                {
                    "approval_id": approval.approval_id,
                    "stage": approval.stage.value,
                    "artifact_hash": approval.artifact_hash,
                }
            )
        elif args.command == "start":
            approval = service.authorize_start(args.project_id, args.actor)
            result = _state_result(service, args.project_id)
            result["approval_id"] = approval.approval_id
        elif args.command == "status":
            result = _state_result(service, args.project_id)
        else:
            raise WorkflowError("unsupported command")
    except (
        ApprovalError,
        CorruptEventLog,
        ValidationError,
        WorkflowError,
        ValueError,
    ) as exc:
        print(json.dumps({"error": "invalid_transition", "message": str(exc)}, ensure_ascii=False))
        return 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


def _handle_config(args: argparse.Namespace) -> int:
    project_root = args.project_root or Path.cwd()
    if args.config_command == "init":
        result = initialize_local_workspace(project_root)
        print(
            json.dumps(
                {
                    "created": result.created,
                    "warning_codes": list(result.warnings),
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        return 0
    try:
        loaded = load_local_config(None, project_root=project_root)
    except ConfigLoadError:
        print(json.dumps({"configured": False, "code": "CONFIGURATION_REQUIRED"}))
        return 2
    print(diagnose_local_config(loaded).model_dump_json())
    return 0


def _request_id_or_default(raw: str) -> str:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return "invalid-request"
    if isinstance(value, dict):
        request_id = value.get("request_id")
        if isinstance(request_id, str) and request_id.strip():
            return request_id
    return "invalid-request"


def entrypoint() -> None:
    raise SystemExit(main())


if __name__ == "__main__":
    entrypoint()
