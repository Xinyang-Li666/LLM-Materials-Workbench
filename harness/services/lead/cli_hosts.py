"""Read-only model delegates on explicitly verified, frozen local CLI routes."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from collections.abc import Callable, Mapping
from contextlib import suppress
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from llm_materials.config.models import ReasoningEffort
from llm_materials.contracts.common import NonEmptyStr, Sha256Hex, StrictContract
from llm_materials.routing.co_research_policy import (
    CliBinding,
    CoResearchPolicy,
    FrozenModelBinding,
    ProducerIdentity,
)
from llm_materials.routing.codex_policy import Persona
from llm_materials.routing.dispatch import CodexDispatchRequest
from llm_materials.workflow.approval import canonical_json, content_hash
from pydantic import model_validator

from .driver import HostDispatchError, HostReceipts, HostResult


class ResearchReceipts(HostReceipts):
    # Preserve explicit unknown values on the research host's public wire.
    actual_host_id: NonEmptyStr | None = None
    host_identity_sha256: Sha256Hex | None = None
    invocation_id: NonEmptyStr | None = None
    independence: Literal["verified", "unverified"] | None = None

    @model_validator(mode="after")
    def complete_verified_identity(self) -> ResearchReceipts:
        if self.independence == "verified" and not all(
            (
                self.actual_model,
                self.actual_effort or self.effort_evidence == "request_only",
                self.actual_host_id,
                self.host_identity_sha256,
                self.invocation_id,
                self.agent_id,
                self.identity_source_ref,
            )
        ):
            raise ValueError("verified evaluation requires complete native identity")
        return self


class ResearchHostResult(HostResult):
    receipts: ResearchReceipts


class NativeIdentity(StrictContract):
    dispatch_id: NonEmptyStr
    output_hash: Sha256Hex
    invocation_id: NonEmptyStr
    agent_id: NonEmptyStr
    actual_model: NonEmptyStr
    actual_effort: ReasoningEffort | None
    actual_host_id: NonEmptyStr
    host_identity_sha256: Sha256Hex
    identity_source_ref: NonEmptyStr


def claude_stream_result(stream: str, model: str) -> tuple[str, str, str]:
    """Identify the final text and provider message from this process's own stream."""
    lines = stream.splitlines()
    try:
        events = [json.loads(line) for line in lines if line.strip()]
    except json.JSONDecodeError:
        reason = (
            "WORKFLOW_CLI_RECONCILIATION_REQUIRED"
            if not stream.endswith("\n")
            else "WORKFLOW_CLI_OUTPUT_INVALID"
        )
        raise ValueError(reason) from None
    if not events or events[-1].get("type") != "result":
        raise ValueError("WORKFLOW_CLI_RECONCILIATION_REQUIRED")
    result = events[-1]
    session = result.get("session_id")
    if (
        not isinstance(session, str)
        or not re.fullmatch(r"[A-Za-z0-9_-]{8,128}", session)
        or result.get("is_error") is not False
        or result.get("subtype") != "success"
    ):
        raise ValueError("WORKFLOW_CLI_RECONCILIATION_REQUIRED")
    matches = []
    for event in events[:-1]:
        if event.get("type") != "assistant" or event.get("session_id") != session:
            continue
        message = event["message"]
        parts = message.get("content", [])
        if any(part.get("type") == "tool_use" for part in parts):
            raise ValueError("WORKFLOW_CLI_UNEXPECTED_TOOL")
        text = "".join(part["text"] for part in parts if part.get("type") == "text")
        if text and text.strip() == str(result.get("result", "")).strip():
            if message.get("model") != model:
                raise ValueError("WORKFLOW_CLI_MODEL_MISMATCH")
            matches.append(message.get("id"))
    if (
        len(matches) != 1
        or not isinstance(matches[0], str)
        or not re.fullmatch(r"msg_[A-Za-z0-9]+", matches[0])
    ):
        raise ValueError("WORKFLOW_CLI_IDENTITY_UNVERIFIED")
    return result["result"], session, matches[0]


def _claude_json_text(text: str) -> str:
    """Unwrap only one complete Markdown fence; leave JSON/schema checks unchanged."""
    fenced = re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", text.strip(), re.S | re.I)
    return fenced.group(1) if fenced else text


class ResearchCliHost:
    """Site wiring supplies a verified binary, project authorization and native receipt reader."""

    def __init__(
        self,
        cwd: Path,
        executable: Path,
        binding: CliBinding,
        policy: CoResearchPolicy,
        *,
        authorize: Callable[[CodexDispatchRequest], bool],
        contracts: Mapping[str, type[StrictContract]],
        read_identity: Callable[[str, str], NativeIdentity | None] | None = None,
        read_producer: Callable[[str], ProducerIdentity | None] | None = None,
        timeout_seconds: float = 600,
        claude_spool: Path | None = None,
    ):
        if binding.channel == "codex-native":
            raise ValueError("NATIVE_CODEX_REQUIRES_DESKTOP_DISPATCH")
        self.cwd = cwd.resolve(strict=True)
        self.executable = executable.resolve(strict=True)
        if not self.cwd.is_dir() or not self.executable.is_file():
            raise ValueError("CLI executable and working directory required")
        if os.name == "nt" and self.executable.suffix.lower() != ".exe":
            raise ValueError("native CLI executable required on Windows")
        if not isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("finite positive timeout required")
        if binding not in policy.cli_bindings:
            raise ValueError("unregistered CLI binding")
        self.binding, self.policy = binding, policy
        self.authorize, self.contracts, self.read_identity = (
            authorize,
            dict(contracts),
            read_identity,
        )
        self.read_producer = read_producer
        self.timeout_seconds = timeout_seconds
        if claude_spool is not None and binding.channel != "claude":
            raise ValueError("Claude stream requires a Claude binding")
        self.claude_spool = claude_spool

    def _authors_verified(self, binding: FrozenModelBinding) -> bool:
        if binding.delegation.persona != Persona.INDEPENDENT_EVALUATION:
            return True
        if self.read_producer is None:
            return False
        try:
            return all(
                self.read_producer(author.receipt_ref) == author for author in binding.reviewed
            )
        except (KeyError, OSError):
            return False

    def dispatch(self, task: CodexDispatchRequest, *, recover=False) -> ResearchHostResult:
        task = CodexDispatchRequest.model_validate_json(task.model_dump_json())
        frozen = task.model_binding
        contract = self.contracts.get(task.expected_contract)
        if frozen is None or frozen.cli != self.binding or contract is None:
            raise HostDispatchError("CLI binding or task contract unavailable")
        self.policy.require_binding(frozen)
        if not task.read_only or task.execution_scope_ref is not None:
            raise ValueError("read-only candidate delegation required")
        with self.executable.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != self.binding.executable_sha256:
            raise HostDispatchError("CLI identity changed")
        if not self._authors_verified(frozen):
            raise HostDispatchError("INDEPENDENCE_UNVERIFIED")
        if self.authorize(task) is not True:
            raise HostDispatchError("project permission or remaining budget unavailable")
        prompt = (
            "Return a JSON object conforming to the registered output schema.\n"
            + canonical_json(contract.model_json_schema())
            + "\n"
            + canonical_json(task)
        )
        receipt = None
        if self.claude_spool is not None:
            try:
                if not recover:
                    args = self._arguments(self.claude_spool)[:-1] + ["stream-json", "--verbose"]
                    with self.claude_spool.open("xb") as stream:
                        subprocess.run(
                            args,
                            input=prompt,
                            cwd=self.cwd,
                            env=self._environment(),
                            encoding="utf-8",
                            stdout=stream,
                            stderr=subprocess.DEVNULL,
                            shell=False,
                            timeout=self.timeout_seconds,
                            check=True,
                        )
                raw, session_id, call = claude_stream_result(
                    self.claude_spool.read_text(encoding="utf-8"),
                    task.model,
                )
                data = contract.model_validate_json(_claude_json_text(raw)).model_dump(mode="json")
            except (OSError, subprocess.SubprocessError):
                raise HostDispatchError("WORKFLOW_CLI_RECONCILIATION_REQUIRED") from None
            except ValueError as error:
                reason = str(error)
                raise HostDispatchError(
                    reason if reason.startswith("WORKFLOW_CLI_") else "WORKFLOW_CLI_OUTPUT_INVALID"
                ) from None
            receipt = NativeIdentity(
                dispatch_id=task.dispatch_id,
                output_hash=content_hash(data),
                invocation_id=call,
                agent_id=session_id,
                actual_model=task.model,
                actual_effort=None,
                actual_host_id=self.binding.host_id,
                host_identity_sha256=self.binding.host_identity_sha256,
                identity_source_ref=f"claude-cli:{task.dispatch_id}:{call}",
            )
        elif recover:
            raise HostDispatchError("WORKFLOW_CLI_RECOVERY_UNAVAILABLE")
        else:
            with TemporaryDirectory(prefix="research-cli-") as work:
                answer = Path(work) / "answer.json"
                args = self._arguments(answer)
                try:
                    completed = subprocess.run(
                        args,
                        input=prompt,
                        cwd=self.cwd,
                        env=self._environment(),
                        encoding="utf-8",
                        check=True,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL,
                        shell=False,
                        timeout=self.timeout_seconds,
                    )
                    if self.binding.channel == "codex":
                        output = contract.model_validate_json(answer.read_text(encoding="utf-8"))
                        events = [
                            json.loads(line) for line in completed.stdout.splitlines() if line
                        ]
                        ids = {
                            row["thread_id"]
                            for row in events
                            if row.get("type") == "thread.started"
                        }
                        session_id = ids.pop() if len(ids) == 1 else None
                    else:
                        envelope = json.loads(completed.stdout)
                        if (
                            envelope.get("type") != "result"
                            or envelope.get("is_error") is not False
                        ):
                            raise ValueError("invalid Claude result envelope")
                        output = contract.model_validate_json(_claude_json_text(envelope["result"]))
                        session_id = envelope.get("session_id")
                except (
                    OSError,
                    ValueError,
                    TypeError,
                    AttributeError,
                    KeyError,
                    subprocess.SubprocessError,
                ):
                    raise HostDispatchError("CLI outcome requires reconciliation") from None

            data = output.model_dump(mode="json")
            if self.read_identity and isinstance(session_id, str) and session_id:
                with suppress(KeyError, OSError):
                    receipt = self.read_identity(task.dispatch_id, session_id)
        verified = (
            receipt is not None
            and (
                receipt.dispatch_id,
                receipt.output_hash,
                receipt.actual_model,
                receipt.actual_host_id,
                receipt.host_identity_sha256,
            )
            == (
                task.dispatch_id,
                content_hash(data),
                task.model,
                frozen.cli.host_id,
                frozen.cli.host_identity_sha256,
            )
            and frozen.cli.matches_effort(
                receipt.actual_effort,
                task.reasoning_effort,
                "request_only" if receipt.actual_effort is None else None,
            )
            and self._authors_verified(frozen)
        )
        if verified:
            frozen.require_independent(
                receipt.actual_model, receipt.actual_host_id, receipt.host_identity_sha256
            )
        return ResearchHostResult(
            dispatch_id=task.dispatch_id,
            output=data,
            receipts=ResearchReceipts(
                requested_model=task.model,
                requested_effort=task.reasoning_effort,
                **(
                    {
                        "actual_model": receipt.actual_model,
                        "actual_effort": receipt.actual_effort,
                        "effort_evidence": "request_only"
                        if receipt.actual_effort is None
                        else None,
                        "actual_host_id": receipt.actual_host_id,
                        "host_identity_sha256": receipt.host_identity_sha256,
                        "invocation_id": receipt.invocation_id,
                        "agent_id": receipt.agent_id,
                        "identity_source_ref": receipt.identity_source_ref,
                    }
                    if verified
                    else {}
                ),
                independence=(
                    ("verified" if verified else "unverified")
                    if frozen.delegation.persona == Persona.INDEPENDENT_EVALUATION
                    else None
                ),
            ),
        )

    def _environment(self) -> dict[str, str] | None:
        endpoint = self.binding.endpoint
        if endpoint is None:
            return None
        path = Path.home() / ".claude" / "settings.json"
        try:
            settings = json.loads(path.read_text(encoding="utf-8-sig"))["env"]
            if settings["ANTHROPIC_BASE_URL"].rstrip("/") != endpoint:
                raise ValueError
            credentials = {
                key: settings[key]
                for key in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")
                if isinstance(settings.get(key), str) and settings[key]
            }
            if not credentials:
                raise ValueError
        except (KeyError, AttributeError, TypeError, ValueError, OSError):
            raise HostDispatchError("approved Claude endpoint credential unavailable") from None
        local = {
            "SYSTEMROOT",
            "WINDIR",
            "COMSPEC",
            "PATH",
            "PATHEXT",
            "TEMP",
            "TMP",
            "HOME",
            "USERPROFILE",
            "LOCALAPPDATA",
            "APPDATA",
            "LANG",
            "LC_ALL",
        }
        env = {key: value for key, value in os.environ.items() if key.upper() in local}
        return {**env, **credentials, "ANTHROPIC_BASE_URL": endpoint}

    def _arguments(self, answer: Path) -> list[str]:
        binding = self.binding
        if binding.channel == "claude":
            return [
                str(self.executable),
                "--print",
                "--safe-mode",
                "--no-session-persistence",
                "--strict-mcp-config",
                "--tools",
                "",
                "--permission-prompts",
                "none",
                "--model",
                binding.model,
                "--effort",
                binding.effort.value,
                "--output-format",
                "json",
            ]
        return [
            str(self.executable),
            "exec",
            "--ignore-user-config",
            "--ignore-rules",
            "--sandbox",
            "read-only",
            "-c",
            'approval_policy="never"',
            "--ephemeral",
            "--disable",
            "multi_agent",
            "--disable",
            "multi_agent_v2",
            "--disable",
            "shell_tool",
            "--disable",
            "unified_exec",
            "--disable",
            "apps",
            "--disable",
            "plugins",
            "-c",
            "mcp_servers={}",
            "-c",
            'web_search="disabled"',
            "-m",
            binding.model,
            "-c",
            f'model_reasoning_effort="{binding.effort.value}"',
            "--json",
            "--output-last-message",
            str(answer),
            "-",
        ]
