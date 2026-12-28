"""Read-only suggestions. A model listing is neither a route nor a host receipt."""
from __future__ import annotations

import json
import re
from pathlib import Path

from .co_research_policy import V2_MODELS, V2_EXPLICIT_EFFORTS

_MODEL = re.compile(r"gpt-([0-9]{1,3})(?:\.([0-9]{1,3}))?-(sol|astra)")
_ROLES = {
    "evidence": ("sol", "low"),
    "peer-1": ("astra", "medium"),
    "engineer": ("sol", "medium"),
    "acceptance": ("astra", "medium"),
    "rsi": ("sol", "medium"),
}


def explicit_extensions(routes):
    """Only extend a v2 policy on an explicit new selection, retaining old hashes."""
    extensions = {}
    for cli in routes:
        if cli.model in V2_MODELS:
            continue
        if cli.effort not in V2_EXPLICIT_EFFORTS.get(cli.model, ()):
            raise ValueError("MODEL_OR_EFFORT_OUTSIDE_APPROVED_POOL")
        extensions.setdefault(cli.model, set()).add(cli.effort)
    return {model: tuple(e for e in V2_EXPLICIT_EFFORTS[model] if e in selected)
            for model, selected in extensions.items()}


def _entries(catalog):
    rows = catalog.get("models") if isinstance(catalog, dict) else catalog
    if not isinstance(rows, list):
        raise ValueError("models array required")
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("model object required")
        name = row.get("slug", row.get("model"))
        if not isinstance(name, str) or not name or name in seen:
            raise ValueError("invalid or duplicate slug")
        seen.add(name)
        match = _MODEL.fullmatch(name)
        if (not match or row.get("available", True) is not True
                or row.get("enabled", True) is not True or row.get("deprecated", False)
                or row.get("preview", False) or row.get("status", "stable") not in ("stable", "active", "available")
                or row.get("channel", "codex") not in ("codex", "codex-native")):
            continue
        efforts = row.get("efforts", row.get("supported_reasoning_efforts", row.get("reasoning_efforts")))
        if not isinstance(efforts, list):
            raise ValueError("efforts array required")
        values = [e.get("effort") if isinstance(e, dict) else e for e in efforts]
        if any(not isinstance(e, str) or not e for e in values):
            raise ValueError("invalid effort")
        major, minor, family = match.groups()
        yield (int(major), int(minor or 0)), family, name, set(values)


def recommend(catalog, *, codex_only=False):
    rows = sorted(_entries(catalog), reverse=True)
    roles = dict(_ROLES)
    if codex_only:
        roles.update({"peer-2": ("sol", "medium"), "review": ("astra", "medium")})
    recommendations = {"peer-2": None, "review": None}
    for seat, (series, effort) in roles.items():
        selected = next((name for _, family, name, efforts in rows
                         if family == series and effort in efforts
                         and effort in V2_EXPLICIT_EFFORTS.get(name, ())), None)
        recommendations[seat] = (
            dict(channel="codex", model=selected, effort=effort) if selected else None
        )
    return dict(
        advisory_only=True, requires_confirmation=True, host_verified=False,
        recommendations=recommendations, on_demand=["rsi"],
        unsupported=[name for _, _, name, _ in rows if name not in V2_EXPLICIT_EFFORTS],
        external_preserved=[] if codex_only else ["peer-2", "review"],
        requires_distinct_hosts=["engineer", "review"],
    )


def run(args):
    try:
        data = json.loads(Path(args.catalog).read_text(encoding="utf-8-sig"))
        result = recommend(data, codex_only=args.codex_only)
    except (ValueError, OSError, RecursionError):
        print(json.dumps({"error": "INVALID_HOST_CATALOG"}))
        return 2
    print(json.dumps(result))
    return 0
