"""CAS main-report mirror and immutable prediction/observation history."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from filelock import FileLock

from llm_materials.knowledge.contracts import ArtifactRef, canonical_sha256

from .contracts import safe_relative
from .data import artifact_ref, read_ref


class ReportConflict(ValueError):
    def __init__(self, candidate_ref: ArtifactRef) -> None:
        super().__init__("main report changed; candidate revision preserved")
        self.candidate_ref = candidate_ref


def _ref(value: ArtifactRef | dict[str, Any], root: Path) -> Any:
    return read_ref(ArtifactRef.model_validate(value) if isinstance(value, dict) else value, root)


def _immutable(path: Path, data: bytes, root: Path) -> ArtifactRef:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() != data:
        raise ValueError("immutable report/history conflict")
    if not path.exists():
        with path.open("xb") as output:
            output.write(data)
    return artifact_ref(path, root).model_copy(
        update={"media_type": "text/markdown" if path.suffix == ".md" else "application/json"}
    )


def _links(markdown: str, destination: Path, root: Path) -> None:
    for target in re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", markdown):
        target = target.strip().strip("<>")
        parts = urlsplit(target)
        if parts.scheme in ("https", "http"):
            continue
        if parts.scheme or parts.netloc:
            raise ValueError("unsupported report link")
        path = (destination.parent / unquote(parts.path)).resolve() if parts.path else destination
        if not path.is_relative_to(root):
            raise ValueError("report link escapes project")
        text = markdown if path == destination else None
        if text is None:
            if not path.is_file():
                raise ValueError("missing report source/link: " + target)
            if parts.fragment:
                text = path.read_text(encoding="utf8")
        if parts.fragment:
            headings = re.findall(r"^#+ +(.+)$", text or "", re.M)
            anchors = {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in headings}
            if unquote(parts.fragment) not in anchors:
                raise ValueError("missing report heading: " + target)


def write_main_report(
    task_ref: ArtifactRef,
    markdown_ref: ArtifactRef,
    *,
    expected_sha256: str | None,
    project_root: Path,
) -> ArtifactRef:
    root = Path(project_root).resolve()
    task = _ref(task_ref, root)
    name = safe_relative(task["report_path"])
    destination = (root / name).resolve()
    if not destination.is_relative_to(root):
        raise ValueError("report path escapes project")
    data = markdown_ref.resolve(root).read_bytes()
    text = data.decode("utf8")
    if not text.strip():
        raise ValueError("empty report")
    _links(text, destination, root)
    lock = root / "design/reporting.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(lock)):
        digest = hashlib.sha256(data).hexdigest()
        # Same directory preserves every relative link when opening historical versions.
        snapshot = destination.with_name("." + destination.stem + ".version-" + digest + ".md")
        current = (
            hashlib.sha256(destination.read_bytes()).hexdigest() if destination.exists() else None
        )
        if current != expected_sha256:
            candidate = destination.with_name(
                "." + destination.stem + ".candidate-" + digest + ".md"
            )
            raise ReportConflict(_immutable(candidate, data, root))
        ref = _immutable(snapshot, data, root)
        destination.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(prefix=".report-", dir=destination.parent)
        try:
            with os.fdopen(descriptor, "wb") as output:
                output.write(data)
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, destination)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        return ref


def append_observation_history(
    prediction_ref: ArtifactRef,
    observation_ref: ArtifactRef,
    *,
    expected_version: int,
    project_root: Path,
) -> ArtifactRef:
    root = Path(project_root).resolve()
    prediction = _ref(prediction_ref, root)
    observations = _ref(observation_ref, root)
    if prediction["task_ref"] != observations["task_ref"]:
        raise ValueError("history task mismatch")
    task = _ref(prediction["task_ref"], root)
    candidates = {row["candidate_id"]: row for row in _ref(prediction["candidates_ref"], root)}
    for ref in prediction.get("model_refs", []):
        ArtifactRef.model_validate(ref).resolve(root)
    for ref in observations["source_files"]:
        ArtifactRef.model_validate(ref).resolve(root)
    pair = canonical_sha256(
        dict(
            prediction_ref=prediction_ref.model_dump(mode="json"),
            observation_ref=observation_ref.model_dump(mode="json"),
        )
    )
    directory = root / "design/prediction-observation-history"
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(str(directory / "history.lock")):
        versions = sorted(directory.glob("v*.json"))
        previous: dict[str, Any] = (
            json.loads(versions[-1].read_text(encoding="utf8"))
            if versions
            else dict(version=0, rows=[], pairs=[])
        )
        if pair in previous["pairs"]:
            original = next(
                p for p in versions if pair in json.loads(p.read_text(encoding="utf8"))["pairs"]
            )
            return artifact_ref(original, root)
        if type(expected_version) is not int or expected_version != previous["version"]:
            raise ValueError("stale observation history version")
        rows = list(previous["rows"])
        keys = {row["identity"] for row in rows}
        records = _ref(observations["records_ref"], root)
        if not isinstance(records, list) or not records:
            raise ValueError("no observations to associate")
        for observation in records:
            if observation.get("origin") not in ("experiment", "calculation"):
                raise ValueError("predictions and derived labels are not observations")
            temperature = observation.get("temperature_K")
            if (
                type(temperature) not in (int, float)
                or not math.isfinite(temperature)
                or temperature <= 0
            ):
                raise ValueError("observation temperature missing or invalid")
            expected_unit = task.get("objective", {}).get("unit")
            if not expected_unit or observation.get("unit") != expected_unit:
                raise ValueError("observation unit differs or unknown")
            candidate = candidates.get(observation.get("candidate_id"))
            if candidate is None:
                raise ValueError("unknown candidate in observation history")
            conditions = candidate["conditions"]
            if observation["temperature_K"] != conditions.get("temperature_K"):
                raise ValueError("observation condition differs")
            actual_conditions = observation.get("quality", {}).get("conditions", {})
            if any(
                actual_conditions.get(k) != v for k, v in conditions.items() if k != "temperature_K"
            ):
                raise ValueError("observation physical conditions differ or unknown")
            if not observation.get("domain") or observation["domain"] != candidate.get("domain"):
                raise ValueError("observation domain differs")
            source = ArtifactRef.model_validate(observation["source_ref"])
            source.resolve(root)
            if observation["source_ref"] not in observations["source_files"]:
                raise ValueError("undeclared observation source")
            identity = canonical_sha256(
                dict(
                    candidate_id=candidate["candidate_id"],
                    conditions=conditions,
                    origin=observation["origin"],
                    source_sha256=source.sha256,
                    record_id=observation.get("row_id"),
                )
            )
            if identity in keys:
                raise ValueError("observation already linked to original prediction")
            keys.add(identity)
            rows.append(
                dict(
                    identity=identity,
                    candidate_id=candidate["candidate_id"],
                    conditions=conditions,
                    predicted_mean=candidate["predicted_mean"],
                    interval=candidate.get("interval"),
                    prediction_ref=prediction_ref.model_dump(mode="json"),
                    model_refs=prediction.get("model_refs", []),
                    observed_value=observation["value"],
                    observed_value_semantics=observation.get("value_semantics"),
                    observed_bounds=observation.get("bounds"),
                    unit=observation["unit"],
                    domain=observation["domain"],
                    origin=observation["origin"],
                    measurement_status=observation.get("measurement_status"),
                    source_ref=observation["source_ref"],
                    observation_ref=observation_ref.model_dump(mode="json"),
                    quality=observation.get("quality", {}),
                )
            )
        value = dict(
            schema_version="material-design-prediction-observation-history/1.0",
            version=previous["version"] + 1,
            rows=rows,
            pairs=previous["pairs"] + [pair],
            execution_authorized=False,
        )
        return _immutable(
            directory / ("v" + str(value["version"]).zfill(8) + ".json"),
            (json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode(),
            root,
        )
