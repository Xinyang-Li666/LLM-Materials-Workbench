"""Export deterministic JSON Schema snapshots for reasoning contracts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pydantic import BaseModel

from .knowledge.models import IngestRecord, KnowledgeChunk, KnowledgeSource
from .models import (
    EvidenceAuthorization,
    EvidenceLicense,
    EvidenceRef,
    KnowledgeScope,
    ReasoningRequest,
    ReasoningResult,
)
from .port import KnowledgeHealthResult
from .routing import ModelCallRecord, RoutingRequest, RoutingResult

SCHEMAS: dict[str, type[BaseModel]] = {
    "knowledge/ingest-record": IngestRecord,
    "knowledge/knowledge-chunk": KnowledgeChunk,
    "knowledge/knowledge-source": KnowledgeSource,
    "reasoning/evidence-authorization": EvidenceAuthorization,
    "reasoning/evidence-license": EvidenceLicense,
    "reasoning/evidence-ref": EvidenceRef,
    "reasoning/knowledge-scope": KnowledgeScope,
    "reasoning/reasoning-request": ReasoningRequest,
    "reasoning/reasoning-result": ReasoningResult,
    "reasoning/knowledge-health-result": KnowledgeHealthResult,
    "reasoning/model-call-record": ModelCallRecord,
    "reasoning/routing-request": RoutingRequest,
    "reasoning/routing-result": RoutingResult,
}


def export_schemas(output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name, model in SCHEMAS.items():
        path = output_dir / f"{name}.schema.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        content = json.dumps(model.model_json_schema(), indent=2, sort_keys=True)
        path.write_text(f"{content}\n", encoding="utf-8")
        written.append(path)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("schemas"))
    args = parser.parse_args()
    for path in export_schemas(args.output):
        print(path)


if __name__ == "__main__":
    main()
