"""Read reviewed RSI method notes from already authorized private Wiki releases."""
import argparse
import json
import re
import unicodedata

from harness.services.mcp import Rejection
from harness.services.private_release import fingerprint
from harness.webapp.contracts import Fault, check_public
from harness.services.experience_overlay import note_bytes
from types import SimpleNamespace
from harness.webapp.knowledge_catalog import authorized_catalog
from harness.webapp.queries import bound_reader


def local_source(project):
    from harness.webapp.serve import formal_grant, workbench_registry

    registry = workbench_registry()
    auth = formal_grant(registry)
    grant = auth["grants"].get(project)
    if not grant or "project:read" not in grant.scopes:
        raise Rejection("ACCESS_DENIED", "experience:project")
    pin = registry.resolve(project, grant.ownership_version)
    session = SimpleNamespace(project_id=project, workspace_id=auth["workspace_id"],
                              principal=auth["principal"], grant=grant)
    state = SimpleNamespace(pin=pin, reads=bound_reader(session, pin, "knowledge"))
    catalog = authorized_catalog(session, state)
    if pin.as_dict().get("private_release") and not catalog:
        raise Rejection("ACCESS_DENIED", "experience:scope")
    return pin, catalog, auth["principal"]

TOPIC = "rsi-experience"
HEADINGS = ("适用条件", "建议做法", "反例与限制", "来源")


def validate_note(source, text):
    if not (re.fullmatch(r"rsi-[a-z0-9-]{1,60}", source["id"])
            and source["path"] == f"wiki/科研经验/methods/{source['id']}.md"
            and source["topic_id"] == TOPIC and len(text) <= 4000
            and text.startswith("# ") and text.splitlines()[0][2:].strip()):
        raise ValueError("Invalid experience descriptor")
    text = text.replace("\r\n", "\n")
    fields = re.split(r"(?m)^## (.+)$", text)
    if (tuple(fields[1::2]) != HEADINGS or not all(s.strip() for s in fields[2::2])
            or not re.search(r"(?m)^SHA256 [0-9a-f]{64}$", fields[-1])
            or not re.sub(r"(?m)^SHA256 [0-9a-f]{64}$", "", fields[-1]).strip()):
        raise ValueError("Incomplete experience")
    check_public(text)


# Match common names for the same method; never infer a model or approval.
_STOP = {"怎么", "如何", "是否", "什么", "应该", "可以", "需要", "哪些", "这个", "一个", "还是", "才能", "时候"}


def terms(text):
    result = set()
    for word in re.findall(r"[a-z0-9]+|[一-鿿]+", unicodedata.normalize("NFKC", text).casefold()):
        if word.isascii() or len(word) == 1:
            result.add(word)
        else:
            result.update(word[i:i+2] for i in range(len(word)-1))
    for alias in ("机器学习势", "机器学习原子间势", "神经网络势", "原子势"):
        if alias in text:
            result.update(("势函", "函数"))
    if re.search(r"x\s*射线衍射", text, re.I):
        result.add("xrd")
    return result - _STOP


def score_note(keys, text):
    # Do not recommend a note on a single incidental overlap in a long question.
    title = terms(text.splitlines()[0][2:])
    body = text.split("\n## 来源")[0]
    content = "\n".join(s for s in body.splitlines() if not s.startswith("## "))
    common = keys & terms(content)
    if len(keys) > 6 and len(common) < 2 and not any(
        t.isascii() and t.isalpha() and len(t) >= 3 for t in common
    ):
        return 0
    score = len(common) + 2 * len(keys & title)
    if len(keys) > 20 and score < 5 and not any(
        t.isascii() and t.isalpha() and len(t) >= 3 for t in common
    ):
        return 0
    return score


def search(query, *, resolve, limit=5):
    if not 1 <= limit <= 20 or len(query) > 256 or not (keys := terms(query)):
        raise ValueError("Invalid query")
    access = resolve()
    hits, bound, failed = [], 0, 0
    pin, catalog, _ = access
    if catalog.get("experience_error"):
        return dict(status="unavailable", hits=[], unreadable=1)
    row = pin.as_dict()
    release = row.get("private_release")
    extra = catalog.get("experience")
    if release or extra:
        if release and release["sources"] != fingerprint(row):
            raise ValueError("Modified registration")
        bound += 1
        for src in (extra or catalog)["wiki"]:
            if src["topic_id"] != TOPIC:
                continue
            try:
                text = note_bytes(catalog, src).decode("utf-8-sig")
                validate_note(src, text)
            except (OSError, Fault, ValueError, KeyError, TypeError):
                failed += 1
                continue
            title = text.splitlines()[0][2:]
            score = score_note(keys, text)
            if score:
                hits.append(dict(score=score, id=src["id"], title=title, text=text,
                                 sha256=src["sha256"], release=(extra or release)["sha256"],
                                 project=pin.project_id, version=src["version"]))
    if access != resolve():
        raise Rejection("BINDING_CHANGED", "experience:binding")
    hits.sort(key=lambda h: (-h["score"], h["project"], h["id"]))
    status = "ok" if hits else "no_match" if bound else "not_attached"
    if failed:
        status = "partial" if hits else "unavailable"
    return dict(status=status, hits=hits[:limit], unreadable=failed)


def shared_source():
    """Use only the explicit local RSI pin and enforce its own read grant."""
    from harness.services.experience_overlay import PIN
    from harness.services.formal_read_registry import _object
    from harness.webapp.project_files import read_bytes

    cfg = json.loads(read_bytes(PIN.parent, PIN.name), object_pairs_hook=_object)
    pin, catalog, principal = local_source(cfg["project"])
    if catalog.get("experience_error"):
        raise ValueError("Invalid shared release")
    if not catalog.get("experience") or catalog["experience"]["sha256"] != cfg["sha256"]:
        raise Rejection("ACCESS_DENIED", "experience:shared")
    return pin, catalog, principal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--project")
    source.add_argument("--shared", action="store_true")
    parser.add_argument("--query", required=True)
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()
    try:
        if args.shared:
            from harness.services.experience_overlay import PIN
            if not PIN.exists():
                print(json.dumps(dict(status="not_attached", hits=[], unreadable=0)))
                return 0
        resolver = shared_source if args.shared else lambda: local_source(args.project)
        result = search(args.query, resolve=resolver, limit=args.limit)
    except Rejection:
        result = {"status": "rejected"}
    except Fault as exc:
        result = {"status": "rejected" if exc.status in (401, 403) else "unavailable"}
    except (OSError, ValueError, TypeError, KeyError):
        result = {"status": "unavailable"}
    print(json.dumps(result, ensure_ascii=False))
    return int(result["status"] in {"rejected", "unavailable"})


if __name__ == "__main__":
    raise SystemExit(main())
