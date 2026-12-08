"""Server-side model selection for workflow seats."""

from collections.abc import Mapping, Sequence, Set
from itertools import product

from llm_materials.contracts.common import NonEmptyStr, Sha256Hex, StrictContract
from llm_materials.routing.codex_policy import (
    CodexModelPolicy,
    ModelDelegation,
    Persona,
    ScientificRole,
    task_tier,
)
from llm_materials.routing.co_research_policy import (
    CliBinding,
    CoResearchPolicy,
    FrozenModelBinding,
    ProducerIdentity,
)
from llm_materials.workflow.approval import content_hash


_SEAT_TASKS = {
    "lead": (Persona.LEAD, ScientificRole.NEXT_STEP_DECISION),
    "evidence": (Persona.EVIDENCE_RETRIEVAL, ScientificRole.EVIDENCE_RETRIEVAL),
    "peer-1": (Persona.PEER_1, ScientificRole.MODELING_DECISION),
    "peer-2": (Persona.PEER_2, ScientificRole.RESEARCH_PLANNING),
    "engineer": (Persona.ENGINEER, ScientificRole.INPUT_GENERATION),
    "review": (Persona.INDEPENDENT_EVALUATION, ScientificRole.INDEPENDENT_EVALUATION),
    # Report drafting uses the existing lead tier. Publication has separate authority.
    "acceptance": (Persona.LEAD, ScientificRole.CRITICAL_ANALYSIS),
}


def delegation_for(seat: str, permissions_ref: str) -> ModelDelegation:
    persona, role = _SEAT_TASKS[seat]
    return ModelDelegation(
        persona=persona, role=role, tier=task_tier(role), permissions_ref=permissions_ref,
    )


class WorkflowModelSelection(StrictContract):
    seat: NonEmptyStr
    route_id: Sha256Hex
    policy_hash: Sha256Hex
    delegation: ModelDelegation
    cli: CliBinding


def _compatible(left: CliBinding, right: CliBinding, *, review: bool) -> bool:
    if left.model == right.model:
        return False
    return not review or (
        left.host_id != right.host_id and left.host_identity_sha256 != right.host_identity_sha256
    )


class WorkflowRoleCatalog:
    """Catalogue assembled from project-scoped routes and currently verified host bindings.

    approved_routes carries already approved deviations from the configured role route.
    Merely choosing a model in a client does not approve a policy override.
    """

    def __init__(
        self,
        policy: CoResearchPolicy,
        codex_policy: CodexModelPolicy,
        available_host_ids: Set[str],
        approved_routes: Mapping[str, Sequence[CliBinding]] | None = None,
    ) -> None:
        self.policy = policy
        self.codex_policy = codex_policy
        self.available_host_ids = frozenset(available_host_ids)
        self.approved_routes = {seat: tuple(routes) for seat, routes in (approved_routes or {}).items()}

    def _options(
        self, seat: str, delegation: ModelDelegation,
    ) -> dict[str, CliBinding]:
        if delegation != delegation_for(seat, delegation.permissions_ref):
            raise ValueError(f"INVALID_SEAT_DELEGATION:{seat}")
        eligible = []
        kind = {"peer-1": "research", "peer-2": "research", "engineer": "engineer"}.get(seat, "root")
        for cli in self.policy.cli_bindings:
            if cli.host_id not in self.available_host_ids:
                continue
            route = self.codex_policy.resolve_delegation(
                delegation, requested_model=cli.model, requested_effort=cli.effort,
            )
            if route.reason == "CONFIGURED_MODEL_UNAVAILABLE":
                continue
            if not route.approved_by_policy and cli not in self.approved_routes.get(seat, ()):
                continue
            try:
                self.policy.require_selection(kind, cli.model, cli.effort)
            except ValueError:
                continue
            eligible.append((not route.approved_by_policy, cli.model, cli.effort, cli.host_id, cli))
        eligible.sort(key=lambda row: row[:4])
        return {
            content_hash(cli.model_dump(mode="json")): cli for *_, cli in eligible
        }

    def _catalogue(
        self, seats: Mapping[str, ModelDelegation],
    ) -> tuple[str, dict[str, dict[str, CliBinding]]]:
        options = {seat: self._options(seat, delegation) for seat, delegation in seats.items()}
        revision = content_hash({
            "policy_hash": self.policy.content_hash,
            "seats": {seat: delegation.model_dump(mode="json") for seat, delegation in seats.items()},
            "options": {seat: list(routes) for seat, routes in options.items()},
        })
        return revision, options

    def preview(self, seats: Mapping[str, ModelDelegation]) -> dict:
        revision, options = self._catalogue(seats)
        recommendations = {seat: next(iter(routes), None) for seat, routes in options.items()}
        for left, right in (("peer-1", "peer-2"), ("engineer", "review")):
            if left not in options or right not in options:
                continue
            pair = next(
                ((a, b) for (a, cli_a), (b, cli_b) in product(
                    options[left].items(), options[right].items(),
                ) if _compatible(cli_a, cli_b, review=right == "review")),
                (None, None),
            )
            recommendations[left], recommendations[right] = pair
        return {
            "revision": revision,
            "seats": [
                {
                    "seat": seat,
                    "persona": seats[seat].persona.value,
                    "recommended_route_id": recommendations[seat],
                    "routes": [
                        {"route_id": route_id, "model": cli.model, "effort": cli.effort.value,
                         "channel": cli.channel, "endpoint": cli.endpoint}
                        for route_id, cli in routes.items()
                    ],
                }
                for seat, routes in options.items()
            ],
        }

    def freeze(
        self,
        seats: Mapping[str, ModelDelegation],
        selections: Mapping[str, str],
        expected_revision: str,
    ) -> dict[str, WorkflowModelSelection]:
        revision, options = self._catalogue(seats)
        if revision != expected_revision:
            raise ValueError("MODEL_CATALOG_CHANGED")
        if set(selections) != set(seats):
            raise ValueError("MODEL_SELECTION_INCOMPLETE")
        frozen = {}
        for seat, route_id in selections.items():
            cli = options[seat].get(route_id)
            if cli is None:
                raise ValueError(f"MODEL_ROUTE_UNAVAILABLE:{seat}")
            frozen[seat] = WorkflowModelSelection(
                seat=seat, route_id=route_id, policy_hash=self.policy.content_hash,
                delegation=seats[seat], cli=cli,
            )
        for left, right, error in (
            ("peer-1", "peer-2", "PEERS_REQUIRE_DIFFERENT_MODELS"),
            ("engineer", "review", "INDEPENDENCE_UNVERIFIED"),
        ):
            if left in frozen and right in frozen and not _compatible(
                frozen[left].cli, frozen[right].cli, review=right == "review",
            ):
                raise ValueError(error)
        return frozen

    def bind(
        self,
        selection: WorkflowModelSelection,
        reviewed: tuple[ProducerIdentity, ...] = (),
    ) -> FrozenModelBinding:
        options = self._options(selection.seat, selection.delegation)
        if options.get(selection.route_id) != selection.cli:
            raise ValueError(f"MODEL_ROUTE_UNAVAILABLE:{selection.seat}")
        if selection.delegation.persona is Persona.INDEPENDENT_EVALUATION and not reviewed:
            raise ValueError("INDEPENDENCE_UNVERIFIED")
        binding = FrozenModelBinding(
            policy_hash=selection.policy_hash, delegation=selection.delegation,
            cli=selection.cli, reviewed=reviewed,
        )
        self.policy.require_binding(binding)
        return binding

