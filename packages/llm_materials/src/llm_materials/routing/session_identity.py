"""Read only host-generated session metadata, never assistant self-identification."""

import json
from pathlib import Path
from typing import Any


class CodexSessionIdentityReader:
    def __init__(self, sessions_root: Path):
        self.sessions_root = sessions_root.resolve()

    def __call__(self, source_ref: str) -> dict[str, Any]:
        source, separator, selector = source_ref.partition("#turn=")
        path = (self.sessions_root / source).resolve()
        if not path.is_relative_to(self.sessions_root) or path.suffix != ".jsonl":
            raise ValueError("identity source must be a host session JSONL under sessions root")
        session_id = None
        context: dict[str, Any] = {}
        if not path.is_file():
            return {}
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                event = json.loads(line)
                if event.get("type") == "session_meta":
                    session_id = event.get("payload", {}).get("id")
                elif event.get("type") == "turn_context":
                    candidate = event.get("payload", {})
                    if not separator or candidate.get("turn_id") == selector:
                        context = candidate
        effort = context.get("reasoning_effort", context.get("effort"))
        invocation = context.get("turn_id")
        if not all((session_id, invocation, context.get("model"), effort)):
            return {}  # Never infer omitted effort or use model output as identity.
        return dict(
            agent_id=session_id,
            invocation_id=invocation,
            actual_model=context["model"],
            actual_effort=effort,
            source_kind="resolved_session_metadata",
            simulated=False,
        )
