"""Bound read projections for bibliography, Wiki, writing samples and TiMem counts.

A formal pin's knowledge_catalog binds workspace_id and a local root. Its library
is a single index descriptor; wiki and published are lists of file descriptors.
Each descriptor names an id, version, relative path and SHA-256. Wiki adds topic_id.
Optional library.holdings identifies public PDF instances by id and index key, DOI
or digest. An optional target is disclosed only to a session holding the target id.
"""

import json
import re
from dataclasses import replace
from hashlib import sha256
from urllib.parse import quote

from starlette.responses import JSONResponse, Response

from harness.services.mcp import Rejection
from harness.services.workbench_commands import _memory_capabilities

from harness.services.experience_overlay import note_bytes, overlay
from . import knowledge
from .contracts import (
    JSON_LIMIT,
    PRIVATE,
    Categories,
    Entries,
    EntryDetail,
    Fault,
    check_literals,
    check_public,
)
from .project_files import checked_parts, registered_bytes, registered_catalog, registered_pdf
from .queries import effective_scopes
from .source_catalog import coverage, signature

LABELS = {
    "library": "文献",
    "wiki": "Wiki",
    "memory": "记忆",
    "recent": "近期论文推送",
    "published": "已发表论文",
    "terms": "专业词库",
}
UNITS = {
    "library": ("index_entries", "unique_dois", "pdf_files"),
    "wiki": ("notes",),
    "published": ("profiles",),
    "memory": ("active_memories",),
}
SUBDIRS = {"literature", "concepts", "methods", "projects"}
DOI = re.compile(r"10\.[0-9]{4,9}/[^\s<>\[\]]+", re.I)
BAD_SOURCE = (Fault, Rejection, OSError, KeyError, TypeError, ValueError)


def metric(unit, count, source):
    return {"unit": unit, "count": count, "source_id": source}


def doi_key(text):
    if not isinstance(text, str):
        return None
    text = text.strip()
    linked = re.fullmatch(r"\[[^\]]+\]\((https?://doi\.org/[^\s]+)\)", text, re.I)
    if linked:
        text = linked[1]
    text = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", text, flags=re.I)
    return text.casefold() if DOI.fullmatch(text) else None


def bibliography_authors(value):
    if isinstance(value, str):
        return " ".join(value.split()) or None
    if isinstance(value, list):
        authors = [author.get("name") if isinstance(author, dict) else author for author in value]
        if all(isinstance(author, str) for author in authors):
            return "; ".join(" ".join(author.split()) for author in authors if author.strip()) or None
    return None


def ref(row, locator):
    return {
        "source_id": row["id"],
        "version": row["version"],
        "sha256": row["sha256"],
        "locator": locator,
    }


def entry(key, category, title, row, locator, **extra):
    item = dict(
        id=key,
        category=category,
        title=title,
        version=row["version"],
        topic_id=None,
        subdir=None,
        doi=None,
        sources=[ref(row, locator)],
        pdf_targets=[],
        purpose={"library": "reference", "wiki": "wiki_reading", "published": "writing_style"}[
            category
        ],
    )
    item.update(extra)
    check_public(item)
    return item


def target_fields(target):
    return {key: target[key] for key in ("kind", "id", "version")}


def library(session, catalog, source, detail_id):
    if checked_parts(source["path"]) != ["wiki", "literature_index.json"]:
        raise ValueError("Unregistered bibliography layout")
    index = json.loads(registered_bytes(catalog, source))
    if not isinstance(index, dict):
        raise ValueError
    items, dois, pdfs = [], set(), set()
    # Holdings are an explicitly bound public manifest. Never open raw/ from the index.
    holdings = source.get("holdings")
    if holdings is not None and not isinstance(holdings, list):
        raise ValueError
    excerpts = {}
    notes = {
        note["path"]: note
        for note in catalog.get("wiki") or []
        if isinstance(note, dict) and "path" in note
    }
    # Build topic hints only from the authorized Wiki descriptors. A filename
    # alone may classify a title, but never grants access to a note or a PDF.
    by_file, by_folder = {}, {}
    for path, desc in notes.items():
        if not isinstance(path, str) or not desc.get("topic_id"):
            continue
        parts = path.split("/")
        if len(parts) == 4 and parts[0] == "wiki" and parts[2] == "literature" and parts[-1].endswith(".md"):
            by_file.setdefault(parts[-1], []).append((desc["topic_id"], parts[1]))
            by_folder.setdefault(parts[1], set()).add(desc["topic_id"])
    for ordinal, (key, row) in enumerate(index.items()):
        if key in {"updated", "count", "metadata", "_meta", "schema_version"}:
            continue
        if not isinstance(row, dict):
            raise ValueError
        title = row.get("title") or row["title_normalized"]
        doi = doi_key(row.get("doi")) or doi_key(key)
        if doi:
            dois.add(doi)
        targets = []
        for record in holdings or ():
            if (
                record.get("entry_key") != key
                and not (doi and doi_key(record.get("doi")) == doi)
                and not (row.get("source_sha256") and record.get("sha256") == row["source_sha256"])
            ):
                continue
            pdfs.add(record["id"])
            target = record.get("target")
            if target and target["id"] in session.grant.aids:
                targets.append(target_fields(target))
        key_id = sha256(key.encode()).hexdigest()
        note = None
        topic_id, label = row.get("topic_id"), None
        relative = row.get("path")
        if isinstance(relative, str) and relative:
            # SciCrucible indexes use both paths relative to wiki/ and paths from the repository root.
            path = relative if relative.startswith("wiki/") else "wiki/" + relative
            parts = path.split("/")
            if (len(parts) == 4 and parts[2] == "literature" and parts[-1].endswith(".md")
                    and parts[1] in by_folder and len(by_folder[parts[1]]) == 1):
                topic_id, label = next(iter(by_folder[parts[1]])), parts[1]
                note = notes.get(path)
        elif not relative and isinstance(row.get("file"), str):
            candidates = by_file.get(row["file"], ())
            if len(candidates) == 1 and topic_id in (None, candidates[0][0]):
                topic_id, label = candidates[0]
        item = entry(
            key_id,
            "library",
            title,
            source,
            f"entry:{ordinal}",
            doi=doi,
            topic_id=topic_id,
            topic_label=label,
            pdf_targets=targets,
        )
        authors = bibliography_authors(row.get("authors"))
        if authors:
            check_public(authors)
            item["sources"][0]["source_authors"] = authors
        if note and key_id == detail_id:
            linked, _, _, text = documents(catalog, "wiki", [note], note["id"], session.grant.aids)
            if linked:
                item["sources"].extend(linked[0]["sources"])
                excerpts[key_id] = text.get(note["id"])
        items.append(item)
    counts = [
        metric("index_entries", len(items), source["id"]),
        metric("unique_dois", len(dois), source["id"]),
        metric(
            "pdf_files",
            len(pdfs) if holdings is not None else None,
            source["id"] if holdings is not None else None,
        ),
    ]
    status = coverage() if holdings is not None else coverage("partial", "holdings_unbound")
    return items, counts, status, excerpts


def documents(catalog, category, sources, detail_id, aids):
    items, excerpts, failed, rules, samples = [], {}, False, False, 0
    failed = category == "wiki" and catalog.get("experience_error", False)
    for source in sources:
        try:
            parts = checked_parts(source["path"])
            name = parts[-1]
            if category == "wiki":
                if (
                    len(parts) != 4
                    or parts[0] != "wiki"
                    or parts[2] not in SUBDIRS
                    or not name.endswith(".md")
                    or not source.get("topic_id")
                ):
                    raise ValueError
            elif (
                parts[:2] != ["references", "style-profiles"]
                or len(parts) != 3
                or not (name.endswith(".pdf") or name == "style-profile.md")
            ):
                raise ValueError
            is_pdf = name.endswith(".pdf")
            body = None
            if is_pdf:
                registered_pdf(catalog, source)
            else:
                body = note_bytes(catalog, source).decode("utf-8-sig")
            heading = next(
                (line[2:].strip() for line in (body or "").splitlines() if line.startswith("# ")),
                None,
            )
            item = entry(
                source["id"],
                category,
                source.get("title") or heading or name,
                source,
                "document",
                topic_id=source.get("topic_id"),
                subdir=parts[2] if category == "wiki" else None,
                **({"topic_label": parts[1]} if category == "wiki" else {}),
            )
            target = source.get("target")
            if is_pdf and target and target["id"] in aids:
                item["pdf_targets"] = [target_fields(target)]
                check_public(item)
            if body and detail_id == item["id"]:
                excerpts[item["id"]] = "\n".join(
                    line for line in body.splitlines() if not PRIVATE.search(line)
                )[:12000]
            items.append(item)
            rules |= name == "style-profile.md"
            samples += is_pdf
        except BAD_SOURCE:
            failed = True
    if failed:
        status = coverage("partial", "unreadable")
    elif category == "published" and not rules:
        status = coverage("partial", "style_profile_missing")
    else:
        status = coverage()
    count = samples if category == "published" else len(items)
    counts = [metric(UNITS[category][0], None if failed else count, category)]
    return items, counts, status, excerpts


def memory_count(pin):
    source, python = knowledge.memory_source(pin)
    caps = _memory_capabilities(
        pin.project_id, {"memory": source}, phase=None, formal=True, review_authorized=False
    )
    if not caps["overview"]:
        return None, coverage("no_source", "unbound")
    reply = knowledge.read_backend(
        dict(
            project=pin.project_id, version=pin.ownership_version, options=source, view="overview"
        ),
        python,
    )
    if "data" not in reply:
        return None, coverage("partial", "unreadable")
    return reply["data"]["unique_active"], coverage()


def authorized_catalog(session, state):
    catalog = registered_catalog(state.pin, session.workspace_id, "knowledge_catalog")
    scopes = effective_scopes(session, state)

    def allowed(source):
        return source.get("required_scope", "scicrucible:read") in scopes

    if not catalog or "scicrucible:read" not in scopes or not allowed(catalog):
        return {}
    visible = {"root": catalog.get("root")}
    for category in ("wiki", "published"):
        if category in catalog:
            rows = catalog[category]
            visible[category] = (
                [row for row in rows if not isinstance(row, dict) or allowed(row)]
                if isinstance(rows, list)
                else None
            )
    if "library" in catalog:
        source = catalog["library"]
        if not isinstance(source, dict):
            visible["library"] = None
        elif allowed(source):
            visible["library"] = dict(source)
            holdings = source.get("holdings")
            if isinstance(holdings, list):
                visible["library"]["holdings"] = [
                    row for row in holdings if isinstance(row, dict) and allowed(row)
                ]
    return overlay(state.pin, visible)


def section(session, state, catalog, category, detail_id=None):
    unknown = [metric(unit, None, None) for unit in UNITS[category]]
    try:
        if category == "memory":
            count, status = memory_count(state.pin)
            return (
                [],
                [metric("active_memories", count, "memory" if count is not None else None)],
                status,
                {},
            )
        if "scicrucible:read" not in effective_scopes(session, state) or category not in catalog:
            return [], unknown, coverage("no_source", "unbound"), {}
        if category == "library":
            return library(session, catalog, catalog[category], detail_id)
        return documents(catalog, category, catalog[category], detail_id, session.grant.aids)
    except BAD_SOURCE as exc:
        changed = category == "library" and isinstance(exc, Fault) and exc.status == 409
        return [], unknown, coverage("partial", "source_changed" if changed else "unreadable"), {}


def catalog_states(queries, session, params, resolve):
    if params.get("scope") not in {None, "all", "project"}:
        raise Fault(400)
    requested = params.get("source_project")
    if requested == "" or (params.get("scope") == "project" and requested not in {None, session.project_id}):
        raise Fault(400)
    current = resolve()
    owners = [session.project_id, *sorted(set(session.grants) - {session.project_id})]
    projects = [requested] if requested else owners[:1] if params.get("scope") == "project" else owners
    states, unavailable = [], []
    for project_id in projects:
        grant = session.grants.get(project_id)
        if not grant or "project:read" not in grant.scopes:
            if requested:
                raise Fault(404)
            continue
        scoped = replace(session, project_id=project_id)
        try:
            state = current if project_id == session.project_id else queries.resolveSnapshot(
                scoped, project_id, None, "knowledge"
            )
        except (Fault, Rejection) as exc:
            if isinstance(exc, Fault) and exc.status >= 500:
                unavailable.append(project_id)
            elif requested:
                raise Fault(404) from None
            continue
        states.append((scoped, state, authorized_catalog(scoped, state)))
    return current, states, unavailable


def catalog_signature(current, states, unavailable):
    return signature([current.pin.revision, unavailable, [
        [s.project_id, state.pin.revision, state.pin.ownership_version,
         sorted(effective_scopes(s, state)), catalog]
        for s, state, catalog in states
    ]])


def merged_groups(rows, category, filters, current_project, *, local_mode=False):
    groups = {}
    for scoped, state, items in rows:
        for item in items:
            if any(item[k] != value for k, value in filters.items()):
                continue
            if category == "library" and item["doi"] and not local_mode:
                key = "doi", item["doi"]
            else:
                key = scoped.project_id, item["id"]
            groups.setdefault(key, []).append((scoped, state, item))

    result = {}
    for key, members in groups.items():
        primary, _, original = members[0]
        entry_id = original["id"] if primary.project_id == current_project and key[0] != "doi" else signature(key)
        if entry_id in result:
            raise Fault(503)
        item = dict(original, id=entry_id, sources=[], pdf_targets=[])
        if len(members) > 1:
            item["version"] = signature([
                [s.project_id, row["id"], row["version"], row["sources"]]
                for s, _, row in members
            ])
            titles = {" ".join(row["title"].casefold().split()) for _, _, row in members}
            authors = {ref["source_authors"].casefold()
                       for _, _, row in members for ref in row["sources"] if ref.get("source_authors")}
            item["metadata_conflict"] = len(titles) > 1 or len(authors) > 1
        for scoped, _, row in members:
            item["sources"].extend(dict(ref, source_project=scoped.project_id,
                                        source_title=row["title"], source_entry_id=row["id"])
                                   for ref in row["sources"])
            item["pdf_targets"].extend(dict(target, source_project=scoped.project_id)
                                       for target in row["pdf_targets"])
        result[entry_id] = item, members
    return result


def aggregate_sections(states, category, unavailable):
    rows, available = [], []
    issues = [dict(project_id=pid, reason="unreadable") for pid in unavailable]
    for scoped, state, catalog in states:
        items, counts, status, _ = section(scoped, state, catalog, category)
        rows.append((scoped, state, items))
        if status["reason"] in {"unreadable", "source_changed"}:
            issues.append(dict(project_id=scoped.project_id, reason=status["reason"]))
        if status["status"] != "no_source":
            available.append((counts, status))
    if issues:
        status = coverage("partial", "unreadable")
    elif not available:
        status = coverage("no_source", "unbound")
    else:
        status = next((st for _, st in available if st["status"] == "partial"), coverage())
    return rows, available, status, issues


def original_scope(session):
    return json.dumps(["knowledge-original", session.project_id, session.project_binding_id,
                       session.generation]).encode()


def original_href(session, state, category, item, kind, target_id, ref_version, digest):
    data = [state.pin.project_id, state.pin.ownership_version, category,
            item["id"], item["version"], kind, target_id, ref_version, digest]
    ticket = knowledge.encode_cursor(session, original_scope(session), state.pin.revision, data)
    return f"/v1/p/{quote(session.project_id, safe='')}/knowledge/original?ticket={quote(ticket, safe='')}"


def target_digest(catalog, category, item, target):
    if category != "library":
        return item["sources"][0]["sha256"]
    holdings = (catalog.get("library") or {}).get("holdings") or ()
    matches = {row.get("sha256") for row in holdings
               if isinstance(row.get("target"), dict) and target_fields(row["target"]) == target}
    if len(matches) == 1:
        digest, = matches
        if isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest):
            return digest
    return None


def global_data(session, view, params, states, source_projects, version, unavailable):
    category = params.get("category")
    if view == "categories":
        if params.get("summary") == "registration":
            # First paint needs authorized categories, not a full index scan or memory worker.
            registered = {key for _, _, catalog in states for key in catalog if key in UNITS}
            if any(knowledge.memory_source(state.pin)[0] for _, state, _ in states):
                registered.add("memory")
            return {"categories": [
                dict(id=key, label=label,
                     availability="available" if key in registered else "unbound" if key in UNITS else "disabled",
                     counts=[])
                for key, label in LABELS.items()
            ], "source_projects": source_projects}
        cards = []
        for key, label in LABELS.items():
            availability, counts = "disabled", []
            if key in UNITS:
                rows, available, status, _ = aggregate_sections(states, key, unavailable)
                availability = {"ready": "available", "partial": "partial",
                                "no_source": "unbound"}[status["status"]]
                dois = {item["doi"] for _, _, items in rows for item in items if item["doi"]}
                for idx, unit in enumerate(UNITS[key]):
                    all_counts = [metrics[idx]["count"] for metrics, _ in available]
                    value = sum(all_counts) if all_counts and None not in all_counts else None
                    if unit == "unique_dois" and value is not None:
                        value = len(dois)
                    if unit == "index_entries" and value is not None and params.get("scope") != "project":
                        value = len(dois) + sum(not item["doi"] for _, _, items in rows for item in items)
                    source = available[0][0][idx]["source_id"] if len(available) == 1 else None
                    counts.append(metric(unit, value, source))
            cards.append(dict(id=key, label=label, availability=availability, counts=counts))
        return {"categories": cards, "source_projects": source_projects}

    rows, _, status, issues = aggregate_sections(states, category, unavailable)
    filters = {k: params[k] for k in ("topic_id", "subdir") if k in params}
    grouped = merged_groups(rows, category, {} if category == "library" else filters, session.project_id,
                            local_mode=params.get("scope") == "project")
    if view == "entry":
        found = grouped.get(params["entry_id"])
        if found is None:
            raise Fault(404)
        item, members = found
        if item["version"] != params["version"]:
            raise Fault(409)
        excerpt, refs, links = None, [], []
        catalogs = {s.project_id: catalog for s, _, catalog in states}
        for scoped, state, row in members:
            local, _, _, excerpts = section(scoped, state, catalogs[scoped.project_id],
                                             category, row["id"])
            full = next((one for one in local if one["id"] == row["id"]), None)
            if full is None:
                raise Fault(409)
            excerpt = excerpt or excerpts.get(row["id"])
            refs.extend(dict(ref, source_project=scoped.project_id, source_title=row["title"],
                             source_entry_id=row["id"]) for ref in full["sources"])
            for target in full["pdf_targets"]:
                digest = target_digest(catalogs[scoped.project_id], category, full, target)
                if digest:
                    href = original_href(session, state, category, row,
                                         target["kind"], target["id"], target["version"], digest)
                    links.append(dict(target, source_project=scoped.project_id, href=href))
            if category == "wiki" or (category == "published" and row["id"] in excerpts):
                href = original_href(session, state, category, row,
                                     "document", row["id"], row["version"], row["sources"][0]["sha256"])
                links.append(dict(kind="document", id=row["id"], version=row["version"],
                                  source_project=scoped.project_id, href=href))
        return dict(item=item, excerpt=excerpt, refs=refs, links=links, coverage=status)

    selected = [value[0] for value in grouped.values()]
    topics = {}
    if category == "library":
        for item in selected:
            topic = item["topic_id"]
            if topic:
                topics.setdefault(topic, dict(id=topic, label=item.get("topic_label") or topic, count=0))["count"] += 1
        if filters:
            selected = [item for item in selected if all(item[k] == v for k, v in filters.items())]
    snapshot = signature([version, selected, status, issues]) if status["status"] != "no_source" else None
    scope = json.dumps([session.binding(), session.project_id, category, filters,
                        params.get("scope"), params.get("source_project")]).encode()
    start = 0
    if "cursor" in params:
        try:
            cursor_version, start = knowledge.decode_cursor(session, scope, params["cursor"])
        except Fault:
            raise Fault(409) from None
        if cursor_version != snapshot or type(start) is not int or not 0 < start < len(selected):
            raise Fault(409)
    if not selected and status["status"] == "ready":
        status = coverage("zero_match", "no_matches")
    end = min(start + 25, len(selected))
    while True:
        page = dict(items=selected[start:end], snapshot=snapshot, coverage=status, total_count=len(selected),
                    source_projects=source_projects, source_issues=issues,
                    library_topics=sorted(topics.values(), key=lambda t: (-t["count"], t["label"])) if not start else [],
                    next_cursor=knowledge.encode_cursor(session, scope, snapshot, end)
                    if end < len(selected) else None)
        if len(JSONResponse(page).body) <= JSON_LIMIT:
            return page
        end -= 1
        if end <= start:
            raise Fault(413)


def prepare_global_catalog(queries, session, view, params, resolve):
    shared = {"scope", "source_project"}
    allowed = {"categories": {"summary"}, "entries": {"category", "topic_id", "subdir", "cursor"},
               "entry": {"category", "entry_id", "version"}}[view] | shared
    if (params.keys() - allowed or not all(params.values()) or params.get("summary") not in {None, "registration"} or
        (view != "categories" and params.get("category") not in {"library", "wiki", "published"}) or
        (view == "entry" and not {"entry_id", "version"} <= params.keys()) or
        ("subdir" in params and (params["category"] != "wiki" or params["subdir"] not in SUBDIRS))):
        raise Fault(400)
    current, states, unavailable = catalog_states(queries, session, params, resolve)
    version = catalog_signature(current, states, unavailable)
    projects = [scoped.project_id for scoped, _, _ in states]
    data = global_data(session, view, params, states, projects, version, unavailable)
    # Same-origin ticket URLs are produced here, not copied from source records.
    public = dict(data, links=[{k: v for k, v in target.items() if k != "href"}
                              for target in data["links"]]) if view == "entry" else data
    check_public(public)
    response = JSONResponse(data)
    {"categories": Categories, "entries": Entries, "entry": EntryDetail}[view].model_validate_json(response.body)
    if len(response.body) > JSON_LIMIT:
        raise Fault(413)

    def recheck():
        fresh, sources, failed = catalog_states(queries, session, params, resolve)
        if (fresh.pin != current.pin or catalog_signature(fresh, sources, failed) != version or
            global_data(session, view, params, sources, projects, version, failed) != data):
            raise Fault(409)
        check_literals(response.body, current.reads, fresh.reads,
                       *(state.reads for _, state, _ in states + sources))

    return response, recheck


def prepare_original(queries, session, params, resolve):
    if set(params) != {"ticket"}:
        raise Fault(400)
    try:
        revision, target = knowledge.decode_cursor(session, original_scope(session), params["ticket"])
        project_id, ownership, category, local_id, row_version, kind, target_id, ref_version, digest = target
    except (Fault, ValueError, TypeError):
        raise Fault(404) from None
    if category not in {"library", "wiki", "published"}:
        raise Fault(404)

    def locate():
        current, sources, unavailable = catalog_states(queries, session, {"source_project": project_id}, resolve)
        if unavailable:
            raise Fault(503, "SOURCE_UNAVAILABLE")
        scoped, state, catalog = sources[0]
        if (state.pin.revision, state.pin.ownership_version) != (revision, ownership):
            raise Fault(409)
        items, _, _, _ = section(scoped, state, catalog, category, local_id)
        row = next((item for item in items if item["id"] == local_id and item["version"] == row_version), None)
        if row is None:
            raise Fault(404)
        if kind == "document" and category in {"wiki", "published"} and target_id == local_id:
            source = next((d for d in catalog.get(category, ()) or ()
                           if d["id"] == target_id and d["version"] == ref_version
                           and d["path"].endswith(".md")), None)
        else:
            source = next((d for d in row["pdf_targets"] if
                           (d["kind"], d["id"], d["version"]) == (kind, target_id, ref_version)), None)
        if source is None:
            raise Fault(404)
        return current, scoped, state, catalog, source

    current, scoped, state, catalog, source = locate()

    def pdf_registration(catalog, target):
        descriptors = ((catalog.get("library") or {}).get("holdings") or ()
                       if category == "library" else catalog.get(category) or ())
        matches = [row for row in descriptors if isinstance(row.get("target"), dict)
                   and target_fields(row["target"]) == target and row.get("sha256") == digest and isinstance(row.get("path"), str)
                   and row["path"].casefold().endswith(".pdf")]
        if len(matches) > 1:
            raise Fault(409)
        return dict(matches[0], version=ref_version) if matches else None

    registered = None if kind == "document" else pdf_registration(catalog, source)
    if kind == "document":
        response = Response(note_bytes(catalog, source), media_type="text/plain",
                            headers={"Cache-Control": "private,no-store",
                                     "Cross-Origin-Resource-Policy": "same-origin",
                                     "X-Content-Type-Options": "nosniff"})
        asset_check = None
    elif registered:
        response = Response(registered_pdf(catalog, registered, return_bytes=True), media_type="application/pdf",
                            headers={"Content-Disposition": "attachment", "Cache-Control": "private,no-store",
                                     "Cross-Origin-Resource-Policy": "same-origin",
                                     "X-Content-Type-Options": "nosniff"})
        asset_check = None
    else:
        response, asset_check = queries.prepare_project_file(scoped, project_id, "asset", target_id)
    if sha256(response.body).hexdigest() != digest:
        raise Fault(409)

    def recheck():
        active, fresh_scoped, fresh, current_catalog, current_source = locate()
        if active.pin != current.pin or fresh.pin != state.pin or source != current_source:
            raise Fault(409)
        if asset_check:
            asset_check()
            reread, _ = queries.prepare_project_file(fresh_scoped, project_id, "asset", target_id)
            fresh_body = reread.body
        elif registered:
            if pdf_registration(current_catalog, current_source) != registered:
                raise Fault(409)
            registered_pdf(current_catalog, registered)
            fresh_body = response.body
        else:
            fresh_body = note_bytes(current_catalog, current_source)
        if sha256(fresh_body).hexdigest() != digest:
            raise Fault(409)
        check_literals(response.body, current.reads, state.reads, active.reads, fresh.reads)

    return response, recheck
