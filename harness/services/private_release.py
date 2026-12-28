"""Attach an explicitly trusted local data release to an empty read-only project."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from .formal_read_registry import FormalReadRegistry, _object


def require(ok):
    if not ok:
        raise ValueError("Invalid or unapproved private release")


def bundle(root, digest):
    from . import private_knowledge, private_materials

    root = Path(root)
    require(
        root.is_absolute()
        and not str(root).startswith("\\\\")
        and root.resolve(strict=True) == root
    )
    seen = set()

    def read_file(name):
        require(
            isinstance(name, str)
            and all(
                part
                and not part.startswith(".")
                and not part.endswith((" ", "."))
                and not re.search(r'[\\:*?"<>|\x00-\x1f]', part)
                for part in name.split("/")
            )
        )
        path = root / name
        require(path.resolve(strict=True) == path and path.is_file() and path.stat().st_nlink == 1)
        return path.read_bytes()

    manifest = read_file("release.json")
    require(hashlib.sha256(manifest).hexdigest() == digest)
    data = json.loads(manifest, object_pairs_hook=_object)
    require(
        set(data) == {"version", "status", "files"}
        and data["status"] == "approved"
        and re.fullmatch("[a-z0-9][a-z0-9.-]{0,63}", data["version"])
        and isinstance(data["files"], dict)
    )

    def read(name):
        require(name in data["files"] and name.casefold() not in seen)
        raw = read_file(name)
        require(hashlib.sha256(raw).hexdigest() == data["files"][name])
        seen.add(name.casefold())
        return raw

    sources = private_materials.validate(root / "databases", read)
    knowledge = private_knowledge.validate(root / "knowledge", read)
    require(len(seen) == len(data["files"]))
    return dict(version=data["version"], sha256=digest), sources, knowledge


def attach(registry, project, ownership, root, digest, *, apply=False, expected=None):
    release, sources, knowledge = bundle(root, digest)
    snapshot = registry.snapshot()
    pin = snapshot.resolve(project, ownership)
    row = pin.as_dict()
    old = row.get("private_release")
    require(not row.get("config") and row.get("access_mode", "read_only") == "read_only")
    if old:
        require(expected == old["sha256"] and old["sources"] == fingerprint(row))
    else:
        require(
            expected is None
            and not row.get("material_sources")
            and not row.get("knowledge_catalog")
        )
    for other in snapshot.pins:
        if other.project_id != project:
            require(
                not any(
                    d["id"] in {s["id"] for s in sources}
                    for d in other.as_dict().get("material_sources", [])
                )
            )
    row.update(material_sources=sources, knowledge_catalog=knowledge)
    row["private_release"] = dict(release, sources=fingerprint(row))
    revision = snapshot.revision
    if apply and row != pin.as_dict():
        revision = registry.replace(
            [row if p.project_id == project else p.as_dict() for p in snapshot.pins],
            expected_revision=revision,
        ).revision
    return dict(
        **release,
        registry_revision=revision,
        applied=apply,
        datasets=len(sources),
        wiki=len(knowledge["wiki"]),
    )


def fingerprint(row):
    payload = [row["material_sources"], row["knowledge_catalog"]]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def sync_local(registry, config_path):
    """A trusted local pin, supplied separately from the distributed content."""
    path = Path(config_path)
    require(path.is_absolute() and not str(path).startswith("\\\\")
            and path.resolve(strict=True) == path and path.is_file())
    cfg = json.loads(path.read_bytes(), object_pairs_hook=_object)
    require(isinstance(cfg, dict) and set(cfg) == {
        "registry", "project", "ownership", "root", "sha256", "expected"
    })
    require(cfg["registry"] == str(registry.path) and isinstance(cfg["root"], str))
    root = Path(cfg["root"])
    require(root.is_absolute() and not str(root).startswith("\\\\")
            and not path.is_relative_to(root) and not registry.path.is_relative_to(root))
    # A checkout cannot be its own trust anchor, even via a sibling file.
    owner = next((d for d in (root, *root.parents) if (d / ".git").exists()), root)
    require(not path.is_relative_to(owner) and not registry.path.is_relative_to(owner))
    digest, old = cfg["sha256"], cfg["expected"]
    for value in [digest] + ([] if old is None else [old]):
        require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value))
    project, ownership = cfg["project"], cfg["ownership"]
    row = registry.resolve(project, ownership).as_dict()
    require(not row.get("config") and row.get("access_mode") == "read_only")
    current = row.get("private_release")
    if current and current["sha256"] == digest:
        # Repeated launch only verifies. Do not silently rebase a moved snapshot.
        info, sources, catalog = bundle(root, digest)
        row = registry.resolve(project, ownership).as_dict()
        require(row.get("private_release") == dict(info, sources=fingerprint(row))
                and row["material_sources"] == sources and row["knowledge_catalog"] == catalog)
        return dict(**info, applied=False)
    require((current["sha256"] if current else None) == old)
    return attach(registry, project, ownership, root, digest, expected=old, apply=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument("--ownership", type=int, required=True)
    parser.add_argument("--expected")
    parser.add_argument("--apply", action="store_true")
    a = parser.parse_args()
    print(
        json.dumps(
            attach(
                FormalReadRegistry(a.registry),
                a.project,
                a.ownership,
                a.root,
                a.sha256,
                apply=a.apply,
                expected=a.expected,
            )
        )
    )


if __name__ == "__main__":
    main()
