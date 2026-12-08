"""Immutable registration of user-supplied remote research functions."""

from __future__ import annotations

from typing import cast

from pydantic import JsonValue

from llm_materials.workflow.artifacts import ResearchArtifactStore, ResearchArtifactType

from .models import RemoteFunctionSpec


class RemoteFunctionConflict(RuntimeError):
    """Raised when an immutable function identity is reused inconsistently."""


class RemoteFunctionUnavailable(RuntimeError):
    """Raised when a required user-supplied function has not been registered."""

    code = "CAPABILITY_UNAVAILABLE"


class RemoteFunctionRegistry:
    def __init__(self, store: ResearchArtifactStore, *, project_id: str) -> None:
        self._store = store
        self._project_id = project_id

    def register(self, spec: RemoteFunctionSpec) -> RemoteFunctionSpec:
        current = self._read_all()
        key = (spec.function_id, spec.version)
        existing = current.get(key)
        if existing is not None:
            if existing.content_hash != spec.content_hash:
                raise RemoteFunctionConflict(
                    "same function version is already registered with a different hash"
                )
            if existing != spec:
                raise RemoteFunctionConflict(
                    "same function version and hash has a different contract"
                )
            return existing

        current[key] = spec
        ordered: list[JsonValue] = [
            cast(JsonValue, item.model_dump(mode="json"))
            for _, item in sorted(current.items(), key=lambda entry: entry[0])
        ]
        self._store.write_next(
            self._project_id,
            ResearchArtifactType.REMOTE_FUNCTION_REGISTRY,
            {"functions": ordered},
        )
        return spec

    def resolve(self, function_id: str, version: str) -> RemoteFunctionSpec:
        try:
            return self._read_all()[(function_id, version)]
        except KeyError as exc:
            raise RemoteFunctionUnavailable(
                f"CAPABILITY_UNAVAILABLE: remote function is not registered: "
                f"{function_id}@{version}"
            ) from exc

    def missing(self, required_ids: tuple[str, ...]) -> tuple[str, ...]:
        available = {function_id for function_id, _ in self._read_all()}
        return tuple(function_id for function_id in required_ids if function_id not in available)

    def public_summary(self) -> tuple[dict[str, JsonValue], ...]:
        return tuple(
            {
                "function_id": item.function_id,
                "version": item.version,
                "content_hash": item.content_hash,
                "stage": item.stage.value,
                "environment_ref": item.environment_ref,
                "resource_profile_ref": item.resource_profile_ref,
            }
            for _, item in sorted(self._read_all().items(), key=lambda entry: entry[0])
        )

    def _read_all(self) -> dict[tuple[str, str], RemoteFunctionSpec]:
        next_version = self._store.next_version(
            self._project_id, ResearchArtifactType.REMOTE_FUNCTION_REGISTRY
        )
        if next_version == 1:
            return {}
        artifact = self._store.read(
            self._project_id,
            ResearchArtifactType.REMOTE_FUNCTION_REGISTRY,
            next_version - 1,
        )
        if artifact is None:
            raise RuntimeError("remote function registry snapshot is unavailable")
        raw_functions = artifact.content.get("functions")
        if not isinstance(raw_functions, list):
            raise RuntimeError("remote function registry snapshot is invalid")
        parsed = [RemoteFunctionSpec.model_validate(item) for item in raw_functions]
        return {(item.function_id, item.version): item for item in parsed}
