"""A one-call public-literature pilot, isolated from the normal Codex route."""

import argparse
import json
import re
from pathlib import Path
from typing import Annotated
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

from llm_materials.contracts.common import StrictContract
from llm_materials.routing.codex_policy import ScientificRole
from llm_materials.workflow.approval import canonical_json, content_hash
from pydantic import Field, model_validator

from tools.scripts.a2_model_compare import BASE_URL, NoRedirect, safe_identifier, settings

from ..mcp import atomic_json, scoped_path
from .driver import (
    ENGINEER_CONTRACT,
    PUBLIC_PILOT_MODEL,
    HostDispatchError,
    HostReceipts,
    HostResult,
    LeadPlan,
    LeadTask,
)
from .run_events import live_registration, run_readonly_plan

PUBLIC_REF = "public-literature"
ARTIFACT_REF = "public-proposal"
CHECK = "structured_candidate"
PRIVATE_MARKERS = re.compile(
    r"(?i)(?:[a-z]:[\\/]|file://|/(?:home|mnt|users)/|\\\\|"
    r"\b(?:api[_ -]?key|private[_ -]?key|bearer)\b|sk-[a-z0-9_-]{12,})"
)


class PublicLiterature(StrictContract):
    doi: Annotated[str, Field(pattern=r"^10\.[0-9]{4,9}/[A-Za-z0-9().;_:/-]+$", max_length=190)]
    method: Annotated[str, Field(min_length=1, max_length=1000)]


class PublicInputs(StrictContract):
    question: Annotated[str, Field(min_length=1, max_length=600)]
    literature: tuple[PublicLiterature, PublicLiterature]

    @model_validator(mode="after")
    def validate_public_fields(self):
        if self.literature[0].doi.casefold() == self.literature[1].doi.casefold():
            raise ValueError("two distinct public DOIs required")
        if any(
            PRIVATE_MARKERS.search(text)
            for text in (self.question, *(i.method for i in self.literature))
        ):
            raise ValueError("public payload contains a private reference marker")
        return self


class Proposal(StrictContract):
    proposal: Annotated[str, Field(min_length=1, max_length=1500)]
    limitations: Annotated[str, Field(min_length=1, max_length=800)]
    citations: tuple[str, str]


def public_plan(project_id, run_id, inputs):
    return LeadPlan(
        project_id=project_id,
        plan_id=run_id,
        public_pilot=PUBLIC_PILOT_MODEL,
        tasks=(
            LeadTask(
                task_id="public-literature-proposal",
                objective="依据公开文献方法拟定热物性研究候选",
                input_refs={PUBLIC_REF: content_hash(inputs)},
                outputs=(ARTIFACT_REF,),
                acceptance_criteria=(CHECK,),
                role=ScientificRole.STRUCTURE_CHECK,
            ),
        ),
    )


def messages(inputs):
    return [
        {
            "role": "system",
            "content": (
                "仅根据所附两份公开文献的方法摘要，提出待科研负责人确认的研究方案。"
                "区分可执行步骤、已知前提和仍缺证据，只输出 JSON 对象。"
                "字段为 proposal（简要方案）、limitations（局限）和 citations"
                "（逐字列出两条输入 DOI）。"
            ),
        },
        {"role": "user", "content": canonical_json(inputs)},
    ]


def send_public(inputs, key):
    """POST once to the allowed host, without redirects, proxies, or model tools."""
    request = Request(
        BASE_URL + "/chat/completions",
        data=canonical_json(
            {
                "model": PUBLIC_PILOT_MODEL,
                "messages": messages(inputs),
                "max_tokens": 1200,
                "thinking": {"type": "disabled"},
                "response_format": {"type": "json_object"},
            }
        ).encode("utf-8"),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with build_opener(ProxyHandler({}), NoRedirect()).open(request, timeout=75) as response:
            raw = response.read(96 * 1024 + 1)
            header_id = safe_identifier(response.headers.get("x-request-id"), key)
    except HTTPError as exc:
        with exc:
            return safe_identifier(exc.headers.get("x-request-id"), key), None, None
    except OSError:
        return None, None, None
    try:
        if len(raw) > 96 * 1024:
            raise ValueError("response exceeds budget")
        payload = json.loads(raw)
        provider_id = header_id or safe_identifier(payload.get("id"), key)
        model = safe_identifier(payload.get("model"), key)
    except (AttributeError, ValueError, TypeError):
        return header_id, None, None
    try:
        choice = payload["choices"][0]
        content = choice["message"]["content"]
        if choice.get("finish_reason") != "stop" or not isinstance(content, str) or key in content:
            return provider_id, model, None
        return provider_id, model, Proposal.model_validate_json(content)
    except (AttributeError, KeyError, IndexError, ValueError, TypeError):
        return provider_id, model, None


class PublicLeadHost:
    def __init__(self, project, inputs):
        self.project = project.resolve(strict=True)
        self.inputs = inputs

    def dispatch(self, request):
        if (
            request.model != PUBLIC_PILOT_MODEL
            or request.reasoning_effort.value != "none"
            or request.expected_contract != ENGINEER_CONTRACT
            or not request.read_only
            or request.allowed_paths
            or request.execution_scope_ref is not None
            or not request.cannot_approve_or_submit
        ):
            raise HostDispatchError("public literature request scope changed")
        task = LeadTask.model_validate_json(request.bounded_prompt)
        if task.input_refs != {PUBLIC_REF: content_hash(self.inputs)}:
            raise HostDispatchError("public literature inputs changed")
        provider_id, model, candidate = send_public(self.inputs, settings())
        expected = {i.doi for i in self.inputs.literature}
        if candidate and set(candidate.citations) != expected:
            candidate = None
        receipt = dict(provider_request_id=provider_id, provider_model=model)
        if candidate is not None:
            receipt["proposal"] = candidate.model_dump(mode="json")
        path = scoped_path(
            self.project / "routing" / "lead" / "public-pilot" / f"{request.dispatch_id}.json",
            self.project,
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(path, receipt)
        if candidate is None:
            raise HostDispatchError("public literature proposal receipt awaits reconciliation")
        trusted_model = model == request.model and bool(provider_id)
        return HostResult(
            dispatch_id=request.dispatch_id,
            output={"artifacts": {ARTIFACT_REF: content_hash(candidate)}, "checks": {CHECK: True}},
            receipts=HostReceipts(
                requested_model=request.model,
                requested_effort=request.reasoning_effort,
                provider_model=model,
                provider_request_id=provider_id,
                actual_model=model if trusted_model else None,
                identity_source_ref="provider:deepseek-official" if trusted_model else None,
            ),
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description="只读公开文献单次试跑")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--workspace-id", required=True)
    parser.add_argument("--project-id", required=True)
    parser.add_argument("--run-id", required=True)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--describe", action="store_true")
    modes.add_argument("--confirm-public", action="store_true")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--ownership-version", type=int)
    args = parser.parse_args(argv)
    with args.input.open("rb") as stream:
        raw = stream.read(12 * 1024 + 1)
    if len(raw) > 12 * 1024:
        parser.error("公开输入超过上限")
    inputs = PublicInputs.model_validate_json(raw)
    plan = public_plan(args.project_id, args.run_id, inputs)
    if args.describe:
        print(json.dumps(live_registration(plan, args.workspace_id), ensure_ascii=True))
        return
    if args.root is None or args.ownership_version is None:
        parser.error("运行需要隔离项目的父目录和归属版本")
    root = args.root.resolve(strict=True)
    project = scoped_path(root / plan.project_id, root).resolve(strict=True)
    decisions = run_readonly_plan(
        root,
        plan,
        args.workspace_id,
        args.ownership_version,
        PublicLeadHost(project, inputs),
        max_calls=1,
    )
    print(
        json.dumps([decision.model_dump(mode="json") for decision in decisions], ensure_ascii=True)
    )


if __name__ == "__main__":
    main()
