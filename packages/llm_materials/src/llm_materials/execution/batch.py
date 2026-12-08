"""Idempotent composition of approved tasks, preparation, and the durable ledger."""

from __future__ import annotations

from typing import Any, Protocol

from .dispatcher import execution_resources_hash, execution_task_hash
from .ledger import ExecutionLedger
from .models import ExecutionAttempt, ExecutionTask, ResourceRequest


class BatchPreparationError(RuntimeError):
    """A repeated batch no longer matches its original approved binding."""


class PreparationAdapter(Protocol):
    def authorize(
        self,
        *,
        task: ExecutionTask,
        resources: ResourceRequest,
        preflight_hash: str,
    ) -> Any: ...

    def prepare(
        self, task: ExecutionTask, resources: ResourceRequest
    ) -> ExecutionAttempt: ...

    def prepared(self, attempt_id: str) -> Any: ...


def prepare_approved_batch(
    tasks: tuple[ExecutionTask, ...],
    *,
    resources: ResourceRequest,
    preflight_hash: str,
    adapter: PreparationAdapter,
    ledger: ExecutionLedger,
) -> tuple[ExecutionAttempt, ...]:
    """Prepare each approved task once and recover existing attempts on repetition."""
    attempts: list[ExecutionAttempt] = []
    for task in tasks:
        ledger.register_task(task)
        existing = ledger.attempts_for_task(task.task_id)
        if existing:
            current = max(existing, key=lambda item: (item.retry_index, item.created_at))
            binding = adapter.prepared(current.attempt_id).binding
            if binding.task_hash != execution_task_hash(task):
                raise BatchPreparationError("task binding changed")
            if binding.resources_hash != execution_resources_hash(resources):
                raise BatchPreparationError("resource binding changed")
            if binding.input_hash != task.input_hash:
                raise BatchPreparationError("input binding changed")
            if binding.approval_hash != task.approval_hash:
                raise BatchPreparationError("approval binding changed")
            if binding.preflight_hash != preflight_hash:
                raise BatchPreparationError("preflight binding changed")
            attempts.append(current)
            continue
        adapter.authorize(task=task, resources=resources, preflight_hash=preflight_hash)
        prepared = adapter.prepare(task, resources)
        if prepared.task_id != task.task_id:
            raise BatchPreparationError("prepared attempt belongs to another task")
        ledger.record_attempt(prepared)
        attempts.append(prepared)
    return tuple(attempts)
