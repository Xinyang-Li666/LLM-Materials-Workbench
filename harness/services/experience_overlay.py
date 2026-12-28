"""Locally pinned, read-only RSI additions to one authorized Wiki catalog."""
from hashlib import sha256
import json
from pathlib import Path
import re

from harness.services.mcp import Rejection
from harness.services.formal_read_registry import _object
from harness.webapp.project_files import registered_bytes, read_bytes
from harness.webapp.contracts import Fault

PIN = Path(__file__).resolve().parents[2] / ".runtime" / "experience-pin.json"


def overlay(pin, visible, path=None):
    path = PIN if path is None else path
    if not path.exists() or not hasattr(pin, "project_id"):
        return visible
    try:
        cfg = json.loads(read_bytes(path.parent, path.name), object_pairs_hook=_object)
        if (cfg["project"] != pin.project_id or cfg["ownership"] != pin.ownership_version
                or cfg["state_root"] != str(pin.state_root)):
            return visible
        root = Path(cfg["root"])
        if (not root.is_absolute() or str(root).startswith("\\\\") or root.resolve(strict=True) != root
                or path.is_relative_to(root) or pin.as_dict().get("private_release")):
            raise ValueError
        raw = read_bytes(root, "release.json")
        if sha256(raw).hexdigest() != cfg["sha256"]:
            raise ValueError
        release = json.loads(raw, object_pairs_hook=_object)
        if (release["status"] != "approved" or release["kind"] != "rsi-experience-v1"
                or not re.fullmatch("[a-z0-9.-]{1,64}", release["version"])):
            raise ValueError
        catalog = {"root": str(root / "knowledge"), "sha256": cfg["sha256"]}
        entries = release["wiki"]
        if not isinstance(entries, list) or not entries:
            raise ValueError
        previous = pin.as_dict()["knowledge_catalog"].get("wiki", [])
        used = {s["id"] for s in previous}
        paths = {s["path"].casefold() for s in previous}
        for s in entries:
            key = s["id"]
            if (set(s) != {"id","path","version","topic_id","sha256"}
                    or s["topic_id"] != "rsi-experience"
                    or not re.fullmatch(r"rsi-[a-z0-9-]{1,60}", key)
                    or s["path"] != f"wiki/科研经验/methods/{key}.md"
                    or not re.fullmatch("[a-f0-9]{64}", s["sha256"])
                    or s["version"] != "v-" + s["sha256"][:16]
                    or key in used or s["path"].casefold() in paths):
                raise ValueError
            used.add(key)
            paths.add(s["path"].casefold())
        return dict(visible, wiki=visible.get("wiki", []) + entries,
                    experience=dict(catalog, wiki=entries))
    except (Rejection, KeyError, TypeError, ValueError, AttributeError, OSError, Fault, RuntimeError):
        return dict(visible, experience_error=True)


def note_bytes(catalog, source):
    extra = catalog.get("experience")
    if extra and source in extra["wiki"]:
        from harness.services.knowledge.private_experience import validate_note
        raw = registered_bytes(extra, source)
        validate_note(source, raw.decode("utf-8-sig"))
        return raw
    return registered_bytes(catalog, source)
