"""Offline assembly seam for the two P0-05 MCP tool namespaces."""

import argparse
import asyncio
import os
import re
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from importlib import import_module

from . import CallContext, Json, Rejection, receipt
from . import project_report_tools as project_report
from . import scicrucible_tools as scicrucible

CredentialReader = Callable[[], str | None]
CredentialVerifier = Callable[[str], CallContext | None]
DEFERRED_IDS = frozenset(scicrucible.PREFIX + action for action in scicrucible.DEFERRED)
_CREDENTIAL_FIELDS = {
    "credential",
    "credentials",
    "credentialentry",
    "credentialentrykey",
    "credentialhandle",
    "credentialkey",
    "credentialref",
    "credentialreference",
    "credentialvalue",
}


def _has_credential_field(value: object) -> bool:
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            if any(
                re.sub(r"[-_]", "", key).lower() in _CREDENTIAL_FIELDS
                for key in item if isinstance(key, str)
            ):
                return True
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)
    return False


def environment_credential(reference: str) -> CredentialReader:
    """Resolve a reference only in the service process, immediately before use."""
    if not re.fullmatch(r"[A-Z_][A-Z0-9_]*", reference):
        raise ValueError("Invalid credential environment reference")
    return lambda: os.environ.get(reference)


class McpServer:
    def __init__(
        self,
        scicrucible_tools: scicrucible.SciCrucibleTools,
        project_tools: project_report.ProjectReportTools,
        *,
        read_credential: CredentialReader,
        verify_credential: CredentialVerifier,
        project_scope: tuple[str, str] | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.read_credential = read_credential
        self.verify_credential = verify_credential
        self._project_scope = project_scope
        self.clock = clock
        self.routes = {
            **{
                name: (spec, scicrucible_tools.call)
                for name, spec in scicrucible.CAPABILITIES.items()
            },
            **{
                name: (spec, project_tools.call)
                for name, spec in project_report.CAPABILITIES.items()
            },
        }

    def _context(self) -> CallContext | None:
        try:
            credential = self.read_credential()
            context = self.verify_credential(credential) if credential else None
            if context is not None and not context.revoked and context.expires_at > self.clock():
                return context
        except Exception:
            # Credential providers can raise diagnostics containing private data.
            return None
        return None

    def list_tools(self) -> list[Json]:
        context = self._context()
        if context is None:
            return []
        return [
            {
                "name": name,
                "description": f"P0-05 v1 {spec.group} capability ({spec.scope}).",
                "inputSchema": _input_schema(name),
            }
            for name, (spec, _) in sorted(self.routes.items())
            if name not in DEFERRED_IDS and spec.visible(context)
        ]

    def call(self, name: str, arguments: Json | None) -> Json:
        request = arguments if isinstance(arguments, dict) else {}
        # The route is authoritative and the receipt identifies that tool.
        echoed = {"request_id": request.get("request_id"), "capability_id": name}
        route = self.routes.get(name)
        if self._project_scope is not None:
            if _has_credential_field(request):
                return _rejected(
                    {"capability_id": name}, "INVALID_PARAMETER", "request:credential-field"
                )
            identity = request.get("identity")
            if isinstance(identity, dict) and any(
                isinstance(supplied, str) and supplied != expected
                for supplied, expected in zip(
                    (identity.get("workspace_id"), identity.get("project_id")),
                    self._project_scope,
                    strict=True,
                )
            ):
                return _rejected(echoed, "ACCESS_DENIED", "credential:project")
        context = self._context()
        if context is None and self._project_scope is not None:
            return _rejected(echoed, "CREDENTIAL_UNBOUND", "credential:project-binding")
        if context is None or (route is not None and not route[0].visible(context)):
            return _rejected(echoed, "ACCESS_DENIED", "credential:tool-scope")
        if route is None:
            return _rejected(echoed, "CAPABILITY_UNAVAILABLE", "contract:capability")
        if request.get("capability_id") != name:
            return _rejected(echoed, "INVALID_PARAMETER", "request:capability_id")
        spec, handler = route
        try:
            # The existing adapters validate P0-05, resolve ownership and check writes.
            return handler(request, context)
        except Exception:
            # Unexpected transport failures must not expose private diagnostics or
            # claim a write was absent when the adapter may already have persisted it.
            problem = (
                Rejection("RECONCILIATION_REQUIRED", "service:adapter", status="unknown")
                if spec.write
                else Rejection("NATIVE_FAILED", "service:adapter", status="failed")
            )
            return receipt(
                echoed,
                status=problem.status,
                project_writes=None if spec.write else 0,
                result=_scicrucible_status(name, "unknown"),
                error=problem.error,
            )


def _rejected(request: Json, code: str, field: str) -> Json:
    return receipt(
        request,
        status="rejected",
        result=_scicrucible_status(request["capability_id"], "not_called"),
        error=Rejection(code, field).error,
    )


def _scicrucible_status(name: str, status: str) -> Json | None:
    if name.startswith(scicrucible.PREFIX):
        return {"native_call_status": status, "summary": None, "record_refs": []}
    return None


def _input_schema(name: str) -> Json:
    properties = {
        "schema_version": {"const": 1},
        "request_id": {"type": "string", "minLength": 1},
        "capability_id": {"const": name},
        "identity": {"type": "object"},
        "deadline_at": {"type": "string", "format": "date-time"},
        "input": {"type": "object"},
    }
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


async def serve_stdio(runtime: McpServer) -> None:
    """Start the SDK stdio session. EOF or cancellation closes its streams."""
    from mcp.server import Server
    from mcp.server.stdio import stdio_server
    from mcp.types import Tool

    server = Server("materials-mcp")

    @server.list_tools()
    async def list_tools() -> list[Tool]:
        return [Tool(**tool) for tool in runtime.list_tools()]

    # The P0-05 adapter validates the envelope and returns its own error receipt.
    @server.call_tool(validate_input=False)
    async def call_tool(name: str, arguments: Json | None) -> Json:
        return runtime.call(name, arguments)

    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factory", required=True, metavar="MODULE:FUNCTION")
    parser.add_argument("--credential-env", metavar="ENV_REFERENCE")
    args = parser.parse_args()
    module, separator, name = args.factory.partition(":")
    if not separator or not module or not name:
        parser.error("--factory requires MODULE:FUNCTION")
    try:
        factory = getattr(import_module(module), name)
        runtime = (
            factory(read_credential=environment_credential(args.credential_env))
            if args.credential_env is not None
            else factory()
        )
        asyncio.run(serve_stdio(runtime))
    except KeyboardInterrupt:
        return 130
    except Exception:
        print(
            "Materials MCP startup or transport failed. Verify the deployment factory and SDK.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
