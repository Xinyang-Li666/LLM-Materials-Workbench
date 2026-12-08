"""Persistent host handoff using the existing dispatch ledger, not a background LLM service.

An identity reader is a trusted host integration, not a model-generated result field.
Without one, returned work remains unverified. Simulation is never production evidence.
"""

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

from filelock import FileLock

from ..config.models import ReasoningEffort
from ..workflow.approval import content_hash
from .co_research import (
    DiscussionPacket,
    HostInvocationEvidence,
    ResearchSubset,
    ResearchSynthesis,
    ScientificProposal,
)
from .co_research_policy import CoResearchPolicy, FrozenModelBinding
from .codex_policy import ModelDelegation, ModelTier, Persona, ScientificRole
from .dispatch import CodexDispatchRequest, DispatchLedger, DispatchPlan, _atomic_json


class CoResearchHostBridge:
    def __init__(
        self,
        root: Path,
        *,
        identity_reader: Callable[[str], dict[str, Any]] | None = None,
        simulation: bool = False,
        project_permissions: Callable[[str], str | None] | None = None,
    ):
        self.root, self.identity_reader, self.simulation = Path(root), identity_reader, simulation
        self.project_permissions = project_permissions
        self.ledger = DispatchLedger(self.root)

    def _directory(self, project: str) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", project):
            raise ValueError("invalid project identifier")
        path = self.root / project / "routing"
        if not path.resolve().is_relative_to(self.root.resolve()):
            raise ValueError("project path escapes approved data root")
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _lock(self, project: str) -> FileLock:
        return FileLock(self._directory(project) / "co-research.lock")

    def _path(self, project: str, discussion: str) -> Path:
        if not re.fullmatch(r"discussion-[0-9a-f]{24}", discussion):
            raise ValueError("invalid discussion identifier")
        return self._directory(project) / "discussions" / f"{discussion}.json"

    def _load_packet(self, project: str, discussion: str) -> dict[str, Any]:
        packet = cast(
            dict[str, Any], json.loads(self._path(project, discussion).read_text(encoding="utf-8"))
        )
        DiscussionPacket.model_validate(packet)
        if packet["simulated"] != self.simulation:
            raise ValueError("simulation and production discussion stores must not be mixed")
        identity = content_hash(
            {"project": project, "question": packet["question"], "evidence": packet["evidence"]}
        )
        if (
            packet["project_id"] != project
            or packet["discussion_id"] != discussion
            or discussion != "discussion-" + identity[:24]
            or packet["evidence_hash"] != content_hash(packet["evidence"])
        ):
            raise ValueError("persisted discussion parent binding conflict")
        if packet.get("subset") is not None and packet["subset"]["models"] != [
            row["request"]["model"] for row in packet["dispatches"][:2]
        ]:
            raise ValueError("run subset differs from frozen requests")
        for entry in packet["dispatches"]:
            request = CodexDispatchRequest.model_validate(entry["request"])
            binding = request.model_binding
            if binding is not None and binding.policy_hash != packet["policy_hash"]:
                raise ValueError("dispatch policy binding conflict")
            if entry["dispatch_id"] != request.dispatch_id:
                raise ValueError("dispatch binding conflict")
            self.ledger.require_frozen_request(project, request)
            if entry["output"] is not None and entry.get("output_hash") != content_hash(
                entry["output"]
            ):
                raise ValueError("persisted proposal output hash conflict")
            if entry["status"].startswith("verified"):
                evidence = HostInvocationEvidence.model_validate(entry.get("host_evidence"))
                if (
                    evidence.project_id != project
                    or evidence.discussion_id != discussion
                    or evidence.dispatch_id != request.dispatch_id
                    or evidence.evidence_hash != packet["evidence_hash"]
                    or evidence.output_hash != entry.get("output_hash")
                    or evidence.simulated != packet["simulated"]
                    or (
                        binding is not None
                        and (
                            evidence.actual_host_id != binding.cli.host_id
                            or evidence.host_identity_sha256 != binding.cli.host_identity_sha256
                            or evidence.actual_model != binding.cli.model
                            or evidence.actual_effort != binding.cli.effort
                        )
                    )
                ):
                    raise ValueError("persisted host evidence binding conflict")
        return packet

    def bind_policy(
        self, project: str, policy: CoResearchPolicy, *, actor: str, approved_hash: str
    ) -> dict[str, Any]:
        if not actor.strip() or approved_hash != policy.content_hash:
            raise ValueError("explicit actor and exact policy approval required")
        with self._lock(project):
            path = self._directory(project) / "policy-binding.json"
            value = {
                "policy": policy.model_dump(mode="json"),
                "hash": approved_hash,
                "actor": actor,
            }
            if path.exists():
                prior = json.loads(path.read_text(encoding="utf-8"))
                if prior != value:
                    raise ValueError("policy already bound; explicit migration required")
            else:
                _atomic_json(path, value)
            return value

    def extend_budget(
        self,
        project: str,
        discussion: str,
        *,
        max_calls: int,
        actor: str,
        approved_hash: str,
        authorization_ref: str,
    ) -> dict[str, Any]:
        """Record an explicitly authorized extension, separate from scientific execution."""
        with self._lock(project):
            path = self._path(project, discussion)
            packet = self._load_packet(project, discussion)
            proposal = dict(
                project_id=project,
                discussion_id=discussion,
                evidence_hash=packet["evidence_hash"],
                policy_hash=packet["policy_hash"],
                max_calls=max_calls,
                authorization_ref=authorization_ref,
            )
            if (
                not actor.strip()
                or not authorization_ref.strip()
                or approved_hash != content_hash(proposal)
                or max_calls < packet["max_calls"]
            ):
                raise ValueError("exact discussion budget authorization required")
            if max_calls == packet["max_calls"]:
                if packet.get("budget_authorization", {}).get("hash") != approved_hash:
                    raise ValueError("budget authorization conflict")
                return cast(dict[str, Any], packet["budget_authorization"])
            approval = dict(proposal=proposal, hash=approved_hash, actor=actor)
            packet.setdefault("budget_history", []).append(approval)
            packet.update(max_calls=max_calls, budget_authorization=approval)
            self._save(project, path, packet)
            return approval

    def _policy(self, project: str) -> CoResearchPolicy:
        path = self._directory(project) / "policy-binding.json"
        if not path.is_file():
            raise ValueError("CO_RESEARCH_POLICY_BINDING_REQUIRED")
        value = json.loads(path.read_text(encoding="utf-8"))
        policy = CoResearchPolicy.model_validate(value["policy"])
        if policy.content_hash != value["hash"]:
            raise ValueError("policy binding hash mismatch")
        return policy

    def prepare(
        self,
        project: str,
        *,
        question: str,
        trigger: str,
        evidence: dict[str, str],
        choices: list[tuple[str, str]] | None = None,
        frozen_bindings: tuple[FrozenModelBinding, FrozenModelBinding] | None = None,
        run_id: str | None = None,
        permissions_ref: str | None = None,
        advertised_models: list[str] | None = None,
    ) -> dict[str, Any]:
        policy = self._policy(project)
        if trigger not in policy.triggers or not question.strip() or not evidence:
            raise ValueError("bounded question, trigger and evidence required")
        if len(question) > policy.context_budget_chars:
            raise ValueError(
                "question exceeds configured context budget; use selected evidence references"
            )
        if re.search(
            r"-----BEGIN .*PRIVATE KEY-----|\b(?:api_key|password)\s*[:=]", question, re.I
        ):
            raise ValueError("private credentials forbidden in research question")
        if any(not re.fullmatch(r"[a-f0-9]{64}", value) for value in evidence.values()):
            raise ValueError("evidence must bind exact content digests")
        if run_id is not None and policy.policy_version != 2:
            raise ValueError("run subset requires v2 policy")
        if run_id is not None and choices is not None:
            raise ValueError("choose a run subset or explicit choices")
        if frozen_bindings is not None:
            if policy.policy_version != 2 or len(frozen_bindings) != 2:
                raise ValueError("exact host choices require two version 2 bindings")
            if choices is not None or run_id is not None:
                raise ValueError("select exact bindings or model choices")
            choices = [(binding.cli.model, binding.cli.effort) for binding in frozen_bindings]
        explicit_choices = choices is not None
        if choices is None:
            models = (
                policy.select_pair(ReasoningEffort.HIGH, run_id=run_id)
                if policy.policy_version == 2
                else policy.suggested_pair
            )
            choices = [(model, "high") for model in models]
        if policy.policy_version == 2 and permissions_ref is None and self.project_permissions:
            permissions_ref = self.project_permissions(project)
        if policy.policy_version == 2 and not permissions_ref:
            raise ValueError("v2 model delegation requires an authorization reference")
        if len(choices) != 2 or choices[0][0] == choices[1][0]:
            raise ValueError("two different requested models required")
        for model, effort in choices:
            policy.require_selection("research", model, effort)
        if frozen_bindings is not None:
            for slot, binding in enumerate(frozen_bindings):
                policy.require_binding(binding)
                if binding.delegation != self._peer_delegation(slot, permissions_ref):
                    raise ValueError("exact host choice has a different seat or authorization")
        subset = (
            ResearchSubset(run_id=run_id, models=(choices[0][0], choices[1][0])).model_dump(
                mode="json"
            )
            if run_id is not None
            else None
        )
        # Policy/model changes do not silently reset a question's spent budget.
        identity = content_hash({"project": project, "question": question, "evidence": evidence})
        discussion = "discussion-" + identity[:24]
        with self._lock(project):
            path = self._path(project, discussion)
            if path.exists():
                packet = self._load_packet(project, discussion)
                if packet["policy_hash"] != policy.content_hash:
                    raise ValueError("discussion policy changed; migration required")
                if subset is not None and packet.get("subset") != subset:
                    raise ValueError("discussion already bound to another run subset")
                if explicit_choices:
                    original = [
                        (entry["request"]["model"], entry["request"]["reasoning_effort"])
                        for entry in packet["dispatches"][:2]
                    ]
                    if original != choices:
                        raise ValueError("discussion already bound to different model choices")
                if frozen_bindings is not None and [
                    entry["request"].get("model_binding") for entry in packet["dispatches"][:2]
                ] != [binding.model_dump(mode="json") for binding in frozen_bindings]:
                    raise ValueError("discussion already bound to different host choices")
                return packet
            packet = dict(
                **({"subset": subset} if subset else {}),
                project_id=project,
                discussion_id=discussion,
                question=question,
                trigger=trigger,
                evidence=evidence,
                evidence_hash=content_hash(evidence),
                policy_hash=policy.content_hash,
                max_calls=policy.default_max_research_calls,
                dispatches=[],
                synthesis=None,
                simulated=self.simulation,
            )
            bindings = []
            for slot, (model, effort) in enumerate(choices):
                binding = None
                if frozen_bindings is not None:
                    binding = frozen_bindings[slot]
                elif policy.policy_version == 2:
                    matches = [
                        cli
                        for cli in policy.cli_bindings
                        if (cli.model, cli.effort) == (model, effort)
                    ]
                    if len(matches) != 1:
                        raise ValueError("unavailable or ambiguous CLI triple")
                    binding = FrozenModelBinding(
                        policy_hash=policy.content_hash,
                        cli=matches[0],
                        delegation=self._peer_delegation(slot, permissions_ref),
                    )
                    policy.require_binding(binding)
                bindings.append(binding)
            for slot, ((model, effort), binding) in enumerate(zip(choices, bindings, strict=True)):
                self._add(
                    project,
                    packet,
                    str(slot),
                    model,
                    effort,
                    "Return one ScientificProposal JSON object. Use JSON arrays of strings for "
                    "candidate_routes, supporting_evidence, competing_explanations, "
                    "discriminating_next_steps and unresolved. Distinguish evidence from inference. "
                    "Do not treat mismatched conditions as direct comparisons.\n"
                    + question + "\n共同证据引用：" + json.dumps(evidence, ensure_ascii=False),
                    binding=binding,
                )
                if model in (advertised_models or []):
                    packet["dispatches"][-1]["availability"] = "advertised"
            _atomic_json(path, packet)
            return packet

    @staticmethod
    def _peer_delegation(slot: int, permissions_ref: str | None) -> ModelDelegation:
        if permissions_ref is None:
            raise ValueError("model delegation requires an authorization reference")
        return ModelDelegation(
            persona=Persona.PEER_1 if slot == 0 else Persona.PEER_2,
            tier=ModelTier.EXPERT,
            permissions_ref=permissions_ref,
            role=ScientificRole.MODELING_DECISION if slot == 0 else ScientificRole.RESEARCH_PLANNING,
        )

    def _add(
        self,
        project: str,
        packet: dict[str, Any],
        slot: str,
        model: str,
        effort: str,
        prompt: str,
        *,
        agent_id: str | None = None,
        binding: FrozenModelBinding | None = None,
    ) -> None:
        identifier = (
            "dispatch-"
            + content_hash(
                {
                    "project": project,
                    "discussion": packet["discussion_id"],
                    "round": len(packet["dispatches"]),
                    "slot": slot,
                    "prompt": prompt,
                    **({"binding": binding.model_dump(mode="json")} if binding else {}),
                    "model": model,
                    "effort": effort,
                }
            )[:24]
        )
        request = CodexDispatchRequest(
            dispatch_id=identifier,
            task_id=identifier,
            role=binding.delegation.role if binding else ScientificRole.RESEARCH_PLANNING,
            model_binding=binding,
            model=model,
            reasoning_effort=ReasoningEffort(effort),
            bounded_prompt=prompt,
            allowed_paths=(),
            read_only=True,
            expected_contract="scientific-proposal-v1",
            parent_artifact_refs=tuple(packet["evidence"]),
        )
        self.ledger.record_plan(project, DispatchPlan(root_task_ids=(), batches=((request,),)))
        packet["dispatches"].append(
            dict(
                dispatch_id=identifier,
                slot=slot,
                status="prepared",
                request=request.model_dump(mode="json"),
                agent_id=agent_id,
                output=None,
                availability="unknown",
            )
        )

    def resume(self, project: str, discussion: str) -> dict[str, Any]:
        with self._lock(project):
            packet = self._load_packet(project, discussion)
            self._project_ledger(project, packet)
            return packet

    def summaries(self, project: str) -> list[dict[str, Any]]:
        """Resume observes existing work, with no fresh model calls or phase changes."""
        directory = self._directory(project) / "discussions"
        return [
            dict(
                discussion_id=packet["discussion_id"],
                question=packet["question"],
                dispatches=[
                    {
                        key: entry.get(key)
                        for key in (
                            "dispatch_id",
                            "status",
                            "agent_id",
                            "actual_model",
                            "actual_effort",
                        )
                    }
                    for entry in packet["dispatches"]
                ],
                synthesis=packet["synthesis"],
            )
            for path in sorted(directory.glob("*.json"))
            for packet in [self.resume(project, path.stem)]
        ]

    def _project_ledger(self, project: str, packet: dict[str, Any]) -> None:
        for entry in packet["dispatches"]:
            if entry["status"] != "prepared":
                self.ledger.observe_host(project, entry["dispatch_id"], entry)

    def _save(self, project: str, path: Path, packet: dict[str, Any]) -> None:
        # Handoff is authoritative; resume can repair a crash before ledger projection.
        _atomic_json(path, packet)
        self._project_ledger(project, packet)

    @staticmethod
    def _entry(packet: dict[str, Any], dispatch: str) -> dict[str, Any]:
        for entry in packet["dispatches"]:
            if entry["dispatch_id"] == dispatch:
                return cast(dict[str, Any], entry)
        raise ValueError("dispatch is not part of this discussion")

    def claim(self, project: str, discussion: str, dispatch: str) -> dict[str, Any]:
        with self._lock(project):
            path = self._path(project, discussion)
            packet = self._load_packet(project, discussion)
            entry = self._entry(packet, dispatch)
            if entry["status"] != "prepared":
                raise ValueError("prior intent exists; reconcile host before dispatch")
            if sum(e["status"] != "prepared" for e in packet["dispatches"]) >= packet["max_calls"]:
                raise ValueError("research call budget exhausted")
            request = CodexDispatchRequest.model_validate(entry["request"])
            if request.model_binding:
                self._policy(project).require_binding(request.model_binding)
            # Persist uncertainty BEFORE asking the host. Never auto-dispatch this state again.
            entry["status"] = "response_unknown"
            self._save(project, path, packet)
            return entry

    def attach(self, project: str, discussion: str, dispatch: str, *, agent_id: str) -> None:
        if not agent_id.strip():
            raise ValueError("host agent identity required")
        with self._lock(project):
            path = self._path(project, discussion)
            packet = self._load_packet(project, discussion)
            entry = self._entry(packet, dispatch)
            if entry["status"] not in {"response_unknown", "dispatched"}:
                raise ValueError("dispatch intent required")
            if entry["agent_id"] not in (None, agent_id):
                raise ValueError("host agent binding conflict")
            if any(
                e["agent_id"] == agent_id and e["slot"] != entry["slot"]
                for e in packet["dispatches"]
            ):
                raise ValueError("same host agent cannot fill both research slots")
            entry.update(agent_id=agent_id, status="dispatched")
            self._save(project, path, packet)

    def complete(
        self,
        project: str,
        discussion: str,
        dispatch: str,
        *,
        output: dict[str, Any],
        source_ref: str,
    ) -> dict[str, Any]:
        with self._lock(project):
            path = self._path(project, discussion)
            packet = self._load_packet(project, discussion)
            entry = self._entry(packet, dispatch)
            if entry["status"] not in {
                "dispatched",
                "returned_unverified",
                "verified",
                "verified_simulated",
            }:
                raise ValueError("bound host dispatch required")
            ScientificProposal.model_validate(output)
            for key, value in (
                ("evidence_hash", packet["evidence_hash"]),
                ("question_hash", content_hash(packet["question"])),
            ):
                if output.get(key) not in (None, value):
                    raise ValueError("proposal parent binding conflict")
            if entry["output"] is not None and entry["output"] != output:
                raise ValueError("returned output conflict")
            if entry["status"].startswith("verified"):
                if entry["identity_source_ref"] != source_ref:
                    raise ValueError("identity source conflict")
                self._project_ledger(project, packet)
                return entry
            try:
                metadata = self.identity_reader(source_ref) if self.identity_reader else {}
            except (KeyError, OSError):
                metadata = {}
            request = entry["request"]
            verified = all(
                metadata.get(key)
                for key in ("invocation_id", "agent_id", "actual_model", "actual_effort")
            )
            model_binding = CodexDispatchRequest.model_validate(request).model_binding
            if model_binding is not None:
                verified = verified and (
                    metadata.get("actual_host_id") == model_binding.cli.host_id
                    and metadata.get("host_identity_sha256")
                    == model_binding.cli.host_identity_sha256
                )
            if verified and metadata["agent_id"] != entry["agent_id"]:
                raise ValueError("host agent binding conflict")
            bindings = dict(
                project_id=project,
                discussion_id=discussion,
                evidence_hash=packet["evidence_hash"],
                dispatch_id=dispatch,
                task_id=request["task_id"],
                expected_contract=request["expected_contract"],
                output_hash=content_hash(output),
            )
            if model_binding is not None:
                verified = verified and all(
                    metadata.get(key) == value for key, value in bindings.items()
                )
            if any(key in metadata and metadata[key] != value for key, value in bindings.items()):
                raise ValueError("host parent or output binding conflict")
            if verified and (
                metadata.get("actual_model") != request["model"]
                or metadata.get("actual_effort") != request["reasoning_effort"]
            ):
                raise ValueError("host returned wrong model or effort")
            if verified and metadata.get("simulated", False) and not self.simulation:
                raise ValueError("simulated identity is not production evidence")
            if verified and any(
                e.get("invocation_id") == metadata["invocation_id"] and e["dispatch_id"] != dispatch
                for e in packet["dispatches"]
            ):
                raise ValueError("host invocation already used by another request")
            entry.update(
                output=output,
                output_hash=content_hash(output),
                identity_source_ref=source_ref,
                status=("verified_simulated" if self.simulation else "verified")
                if verified
                else "returned_unverified",
                actual_model=metadata.get("actual_model") if verified else None,
                actual_effort=metadata.get("actual_effort") if verified else None,
                invocation_id=metadata.get("invocation_id") if verified else None,
                availability="verified" if verified else entry.get("availability", "unknown"),
                identity_gaps=[
                    key
                    for key in ("agent_id", "invocation_id", "actual_model", "actual_effort")
                    if not metadata.get(key)
                ],
            )
            if verified:
                entry["host_evidence"] = HostInvocationEvidence(
                    **bindings,
                    actual_host_id=metadata.get("actual_host_id") if model_binding else None,
                    host_identity_sha256=metadata.get("host_identity_sha256")
                    if model_binding
                    else None,
                    host_agent_id=metadata["agent_id"],
                    host_invocation_id=metadata["invocation_id"],
                    requested_model=request["model"],
                    requested_effort=request["reasoning_effort"],
                    actual_model=metadata["actual_model"],
                    actual_effort=metadata["actual_effort"],
                    identity_source_ref=source_ref,
                    simulated=self.simulation,
                ).model_dump(mode="json")
            self._save(project, path, packet)
            return entry

    def replace(
        self,
        project: str,
        discussion: str,
        dispatch: str,
        *,
        model: str,
        effort: str,
        source_ref: str,
    ) -> dict[str, Any]:
        policy = self._policy(project)
        policy.require_selection("research", model, effort)
        with self._lock(project):
            path = self._path(project, discussion)
            packet = self._load_packet(project, discussion)
            entry = self._entry(packet, dispatch)
            if (
                entry["status"] != "response_unknown"
                or len(packet["dispatches"]) >= packet["max_calls"]
            ):
                raise ValueError("replacement requires unresolved intent and remaining budget")
            try:
                metadata = self.identity_reader(source_ref) if self.identity_reader else {}
            except (KeyError, OSError):
                metadata = {}
            if (
                metadata.get("confirmed_not_started") is not True
                or metadata.get("dispatch_id") != dispatch
                or metadata.get("simulated", False)
                and not self.simulation
            ):
                raise ValueError(
                    "trusted confirmed-not-started receipt required; reconcile unknown response"
                )
            binding = CodexDispatchRequest.model_validate(entry["request"]).model_binding
            if binding is not None:
                matches = [
                    cli for cli in policy.cli_bindings if (cli.model, cli.effort) == (model, effort)
                ]
                if len(matches) != 1:
                    raise ValueError("unavailable or ambiguous replacement CLI triple")
                binding = FrozenModelBinding(
                    policy_hash=binding.policy_hash, cli=matches[0], delegation=binding.delegation
                )
                policy.require_binding(binding)
            active_other = [
                e
                for e in packet["dispatches"]
                if e["slot"] != entry["slot"] and e["status"] != "not_started"
            ]
            if any(e["request"]["model"] == model for e in active_other):
                raise ValueError("replacement must keep two different models")
            entry.update(
                status="not_started",
                availability=metadata.get("availability", "unknown"),
                failure_source_ref=source_ref,
            )
            self._add(
                project,
                packet,
                entry["slot"],
                model,
                effort,
                entry["request"]["bounded_prompt"],
                binding=binding,
            )
            self._save(project, path, packet)
            return cast(dict[str, Any], packet["dispatches"][-1])

    def followup(self, project: str, discussion: str, *, slot: str, prompt: str) -> dict[str, Any]:
        with self._lock(project):
            path = self._path(project, discussion)
            packet = self._load_packet(project, discussion)
            if packet["synthesis"] is not None:
                raise ValueError(
                    "discussion already synthesized; use changed evidence for a new question"
                )
            if len(packet["dispatches"]) >= packet["max_calls"]:
                raise ValueError("research call budget exhausted")
            initial = [e for e in packet["dispatches"] if e["slot"] == slot]
            if (
                not prompt.strip()
                or not initial
                or not all(
                    e["status"].startswith("verified") or e["status"] == "not_started"
                    for e in packet["dispatches"]
                )
            ):
                raise ValueError("reconcile and verify prior rounds before followup")
            entry = initial[-1]
            self._add(
                project,
                packet,
                slot,
                entry["request"]["model"],
                entry["request"]["reasoning_effort"],
                prompt,
                agent_id=entry["agent_id"],
                binding=CodexDispatchRequest.model_validate(entry["request"]).model_binding,
            )
            _atomic_json(path, packet)
            return cast(dict[str, Any], packet["dispatches"][-1])

    def synthesize(
        self,
        project: str,
        discussion: str,
        *,
        decision: str,
        rationale: str,
        disagreements: list[str],
        unresolved: list[str],
        adopted: list[str] | None = None,
        not_adopted: list[str] | None = None,
        decision_status: str = "needs_evidence",
    ) -> dict[str, Any]:
        with self._lock(project):
            path = self._path(project, discussion)
            packet = self._load_packet(project, discussion)
            verified = [e for e in packet["dispatches"] if e["status"].startswith("verified")]
            if (
                len({e["actual_model"] for e in verified}) < 2
                or len({e["slot"] for e in verified}) < 2
            ):
                raise ValueError("two verified different models required")
            if any(
                not e["status"].startswith("verified") and e["status"] != "not_started"
                for e in packet["dispatches"]
            ):
                raise ValueError("unresolved host calls must be reconciled first")
            if not decision.strip() or not rationale.strip():
                raise ValueError("decision and rationale required; agreement is not required")
            value = dict(
                decision=decision,
                rationale=rationale,
                disagreements=disagreements,
                unresolved=unresolved,
                adopted=adopted or [],
                not_adopted=not_adopted or [],
                decision_status=decision_status,
                evidence_hash=packet["evidence_hash"],
                different_models=True,
                participant_outputs={e["dispatch_id"]: e["output_hash"] for e in verified},
                production_verified=not self.simulation,
                compute_authorized=False,
            )
            ResearchSynthesis.model_validate(value)
            if packet["synthesis"] is not None and packet["synthesis"] != value:
                raise ValueError("synthesis already recorded; use a new evidence version to revise")
            packet["synthesis"] = value
            _atomic_json(path, packet)
            return value
