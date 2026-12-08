"""Deterministic L0-L3 and optimistic resource-budget guards."""

from dataclasses import dataclass

from llm_materials.contracts.decision import ApprovalState, DecisionRecord, ResourceCost
from llm_materials.contracts.research import AutonomyLevel, AutonomyPolicy, ResourceBudget

from .approval import ApprovalService


class AuthorizationError(RuntimeError):
    """Raised when a proposed action exceeds its approved authority."""


class BudgetError(AuthorizationError):
    """Raised when a resource operation exceeds or closes its budget."""


class RevisionConflict(BudgetError):
    """Raised when an optimistic budget revision is stale."""


ACTION_LEVELS: dict[str, AutonomyLevel] = {
    "read": AutonomyLevel.L0,
    "parse": AutonomyLevel.L0,
    "plot": AutonomyLevel.L0,
    "statistical_analysis": AutonomyLevel.L0,
    "scientific_interpretation": AutonomyLevel.L0,
    "ssh_reconnect": AutonomyLevel.L1,
    "check_status": AutonomyLevel.L1,
    "restart_same_parameters": AutonomyLevel.L1,
    "recover_scheduler": AutonomyLevel.L1,
    "extend_sampling": AutonomyLevel.L2,
    "add_seed": AutonomyLevel.L2,
    "reduce_timestep": AutonomyLevel.L2,
    "adjust_analysis_window": AutonomyLevel.L2,
    "resubmit_missing_task": AutonomyLevel.L2,
    "change_structure": AutonomyLevel.L3,
    "change_potential": AutonomyLevel.L3,
    "change_method": AutonomyLevel.L3,
    "change_phase_assumption": AutonomyLevel.L3,
    "change_state_point": AutonomyLevel.L3,
    "expand_scope": AutonomyLevel.L3,
}

LEVEL_RANK = {
    AutonomyLevel.L0: 0,
    AutonomyLevel.L1: 1,
    AutonomyLevel.L2: 2,
    AutonomyLevel.L3: 3,
}


def classify_action(action: str) -> AutonomyLevel:
    try:
        return ACTION_LEVELS[action]
    except KeyError as exc:
        raise AuthorizationError(f"unknown action: {action}") from exc


def _sum_costs(costs: list[ResourceCost]) -> ResourceCost:
    return ResourceCost(
        gpu_hours=sum(cost.gpu_hours for cost in costs),
        cpu_hours=sum(cost.cpu_hours for cost in costs),
        storage_gb=sum(cost.storage_gb for cost in costs),
        walltime_hours=sum(cost.walltime_hours for cost in costs),
        money=sum(cost.money for cost in costs),
    )


@dataclass(frozen=True)
class BudgetSnapshot:
    revision: int
    cancelled: bool
    reserved: ResourceCost


class BudgetLedger:
    """Versioned reservation ledger that prevents double spending."""

    def __init__(self, limit: ResourceBudget) -> None:
        self.limit = limit
        self.revision = 0
        self.cancelled = False
        self._reservations: dict[str, ResourceCost] = {}

    @property
    def reserved(self) -> ResourceCost:
        return _sum_costs(list(self._reservations.values()))

    def snapshot(self) -> BudgetSnapshot:
        return BudgetSnapshot(self.revision, self.cancelled, self.reserved)

    def reserve(self, request_id: str, cost: ResourceCost, *, expected_revision: int) -> int:
        existing = self._reservations.get(request_id)
        if existing is not None:
            if existing != cost:
                raise BudgetError("request_id already has a different reservation")
            return self.revision
        if expected_revision != self.revision:
            raise RevisionConflict(
                f"expected budget revision {expected_revision}, current revision is {self.revision}"
            )
        if self.cancelled:
            raise BudgetError("budget is cancelled; new reservations are forbidden")
        if len(self._reservations) >= self.limit.max_concurrent_jobs:
            raise BudgetError("max_concurrent_jobs would be exceeded")

        combined = _sum_costs([self.reserved, cost])
        limits = {
            "gpu_hours": self.limit.gpu_hours,
            "cpu_hours": self.limit.cpu_hours,
            "storage_gb": self.limit.storage_gb,
            "walltime_hours": self.limit.walltime_hours,
            "money": self.limit.money_limit,
        }
        for field, maximum in limits.items():
            if getattr(combined, field) > maximum:
                raise BudgetError(f"{field} budget would be exceeded")

        self._reservations[request_id] = cost
        self.revision += 1
        return self.revision

    def release(self, request_id: str, *, expected_revision: int) -> int:
        if expected_revision != self.revision:
            raise RevisionConflict(
                f"expected budget revision {expected_revision}, current revision is {self.revision}"
            )
        if request_id not in self._reservations:
            raise BudgetError(f"unknown reservation: {request_id}")
        self._reservations.pop(request_id)
        self.revision += 1
        return self.revision

    def cancel(self, *, expected_revision: int) -> int:
        """Persist cancellation even when its caller observed a stale revision."""
        del expected_revision
        if not self.cancelled:
            self.cancelled = True
            self.revision += 1
        return self.revision


class ActionAuthorizer:
    def __init__(
        self,
        policy: AutonomyPolicy,
        budget: BudgetLedger,
        approvals: ApprovalService,
    ) -> None:
        self.policy = policy
        self.budget = budget
        self.approvals = approvals

    def authorize(
        self,
        project_id: str,
        action: DecisionRecord,
        *,
        expected_budget_revision: int,
    ) -> bool:
        if action.project_id != project_id:
            raise AuthorizationError("decision project does not match authorization project")
        actual_level = classify_action(action.selected_action)
        if action.permission_level is not actual_level:
            raise AuthorizationError("declared permission does not match action classification")
        if action.selected_action not in self.policy.permitted_actions:
            raise AuthorizationError(
                f"action is not permitted by contract: {action.selected_action}"
            )

        for name, change in action.parameter_diff.items():
            boundary = self.policy.parameter_bounds.get(name)
            if boundary is None:
                raise AuthorizationError(f"parameter has no approved boundary: {name}")
            proposed = change.proposed
            if isinstance(proposed, bool) or not isinstance(proposed, (int, float)):
                raise AuthorizationError(f"bounded parameter must be numeric: {name}")
            if proposed < boundary.minimum or proposed > boundary.maximum:
                raise AuthorizationError(f"parameter is outside approved boundary: {name}")

        if actual_level is AutonomyLevel.L3:
            approval = self.approvals.get_action(project_id, action.approval_hash())
            if action.approval_state is not ApprovalState.APPROVED or approval is None:
                raise AuthorizationError("L3 action requires a hash-bound user approval")
        elif LEVEL_RANK[actual_level] > LEVEL_RANK[self.policy.default_level]:
            raise AuthorizationError("action exceeds the contract autonomy level")

        if not action.estimated_cost.is_zero():
            self.budget.reserve(
                action.decision_id,
                action.estimated_cost,
                expected_revision=expected_budget_revision,
            )
        return True
