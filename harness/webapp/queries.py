"""Translate fixed browser selectors to registered, request-local W1 reads."""

import base64
import binascii
import hmac
import json
import os
import re
import stat
import threading
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from llm_materials.knowledge.contracts import SciCrucibleRequest
from llm_materials.storage.layout import StorageLayout
from PIL import Image
from starlette.responses import JSONResponse, Response

from harness.services.mcp import Rejection, scoped_path
from harness.services.mcp.first_release_bound_read import (
    BoundArtifactMetadata,
    assemble_bound_read_candidate,
)
from harness.services.mcp.workbench_queries import (
    EVIDENCE_QUERY,
    PROJECT_READ,
    WorkbenchReads,
    evidence_summary,
)
from harness.services.mcp.workbench_read import (
    FILE_LIMIT,
    SOURCES,
    WorkbenchArtifacts,
    describe_snapshot,
    slice_page,
)
from harness.services.workbench_collaboration import project_execution_snapshot
from harness.services.workbench_files import _read_snapshot, _relative

from . import documents, references
from .contracts import Evidence, Fault, Figure, Item, Metadata, Page, conditional, representation

HEX = re.compile(r"[0-9a-f]{64}")
AID = re.compile(r"[a-zA-Z0-9_-]{1,128}")


@dataclass(frozen=True, repr=False)
class Delegation:
    """Server-owned principal-to-lead mapping installed by the authenticated launcher."""

    principal: str
    binding: object
    access: object
    client: object
    source: object
    read_credential: object
    verify_credential: object
    protected_literals: tuple[bytes, ...] = ()


class DelegatedReads(WorkbenchReads):
    """The ownership resolver may issue an opaque identity ref unlike the legacy Host."""

    def __init__(self, *args, binding_ref, **kwargs):
        super().__init__(*args, **kwargs)
        self.binding_ref = binding_ref

    def project_read(self, kind, label):
        if kind != "identity":
            return super().project_read(kind, label)
        raw = self.call(label, PROJECT_READ, {"view": "identity", "query_scope": {}})
        if raw["status"] != "succeeded":
            code = (raw.get("error") or {}).get("code")
            if code in {"ACCESS_DENIED", "CREDENTIAL_UNBOUND", "BINDING_VERSION_MISMATCH"}:
                raise Fault(401)
            raise Fault(504 if code == "DEADLINE_EXCEEDED" else 503)
        result = raw.get("result")
        if (
            not isinstance(result, dict)
            or result.get("resource_ref") != self.binding_ref
            or type(result.get("version")) is not int
            or result["version"] != self.version
        ):
            raise Fault(401)
        return {"resource_ref": self.binding_ref, "version": self.version}

    def call(self, label, capability, data):
        raw = super().call(label, capability, data)
        if capability == EVIDENCE_QUERY and raw["status"] != "succeeded":
            code = (raw.get("error") or {}).get("code")
            if code == "DEADLINE_EXCEEDED":
                raise Fault(504)
            if code == "CAPABILITY_UNAVAILABLE" and self.dataset is not None:
                raise Fault(503)
        return raw


def bound_reader(session, pin, kind):
    delegation = session.grant.lease
    binding = delegation.binding
    config = pin.as_dict()
    root = scoped_path(StorageLayout(pin.state_root).project_dir(pin.project_id), pin.state_root)
    lead = binding.lead
    if (
        delegation.principal != session.principal
        or lead.workspace_id != session.workspace_id
        or lead.project_id != session.project_id
        or pin.ownership_version != binding.binding_version
        or binding.authoritative_root != root
    ):
        raise Fault(403)
    try:
        binding.check_current(delegation.access.ownership.resolve(binding.selector()))
    except Rejection:
        raise Fault(401) from None
    receipt = config.get("training_submission_receipt")
    results_reader = None
    if receipt is not None and "results" in session.grant.aids:
        from .source_jobs import jobs

        def results_reader():
            try:
                data = jobs(root, pin.project_id, lambda: 0, submission_receipt=receipt)
            except (Fault, ValueError, KeyError, TypeError, OSError) as exc:
                code = "CONTENT_CHANGED" if isinstance(exc, Fault) and exc.status == 409 else "RESOURCE_NOT_FOUND"
                raise Rejection(code, "artifact:training-receipt", status="unavailable") from None
            data["snapshot"].pop("checked_at")
            return json.dumps(data, ensure_ascii=False, sort_keys=True).encode()

    artifacts = WorkbenchArtifacts(root, config.get("artifacts", {}), results_reader=results_reader)
    pairs = frozenset(
        (f"mcp:workbench/{k}", row["version"])
        for k, row in artifacts.entries.items()
        if k in session.grant.aids
    )
    protected = set(delegation.protected_literals)
    protected.update(str(path).encode() for path in (pin.state_root, root))
    if config.get("evidence"):
        protected.add(config["evidence"]["root"].encode())

    def credential():
        value = delegation.read_credential()
        if value:
            protected.add(value.encode())
        return value

    server = assemble_bound_read_candidate(
        binding=binding,
        access=delegation.access,
        client=delegation.client,
        source=delegation.source,
        read_credential=credential,
        verify_credential=delegation.verify_credential,
        artifact_metadata=BoundArtifactMetadata(binding, pairs, artifacts) if pairs else None,
    )
    context = server._context()
    if context is None:
        raise Fault(401)
    dataset = None
    if kind == "evidence" and (source := config.get("evidence")):
        base = Path(source["root"])
        dataset = scoped_path(base / source["dataset"], base)
        if "scicrucible:read" not in context.scopes or dataset not in delegation.source.datasets:
            raise Fault(403)
        native = SciCrucibleRequest.model_validate(
            {
                "schema_version": "llm-mc-scicrucible-request/1.0",
                "action": "query",
                "project_id": pin.project_id,
                "payload": {"dataset": str(dataset), "summary_only": True},
            }
        )
        delegation.source.check_read_inputs(native, context)
    reads = DelegatedReads(
        pin.project_id,
        pin.ownership_version,
        binding_ref=binding.binding_ref,
        server=server,
        artifacts=artifacts,
        dataset=dataset,
        workspace_id=session.workspace_id,
        protected_literals=protected,
    )
    reads.credential_scopes = frozenset(context.scopes)
    return reads


def effective_scopes(session, state):
    """Intersect the paired grant with the credential verified for this read."""
    paired = session.grant.scopes
    return paired & getattr(state.reads, "credential_scopes", paired)


def _encode(value):
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode()


class Cursors:
    def __init__(self, clock):
        self.clock = clock

    def issue(self, session, kind, snap, page):
        values = [
            session.project_binding_id,
            session.generation,
            kind,
            snap.version,
            snap.sha256,
            page["offset"],
            page["end_offset"],
            page["next_offset"],
            len(snap.body),
            80,
            int(session.expires_at),
        ]
        payload = json.dumps(values, separators=(",", ":")).encode()
        return _encode(payload) + "." + _encode(hmac.digest(session.cursor_key, payload, "sha256"))

    def parse(self, token, session, kind, params):
        if len(token) > 2048:
            raise Fault(400)
        try:
            encoded, mac = token.split(".")
            payload = base64.b64decode(
                encoded + "=" * (-len(encoded) % 4), altchars=b"-_", validate=True
            )
            if _encode(payload) != encoded or not hmac.compare_digest(
                mac, _encode(hmac.digest(session.cursor_key, payload, "sha256"))
            ):
                raise ValueError
            bid, gen, view, version, digest, start, end, offset, size, lines, expires = json.loads(
                payload
            )
            if (
                any(
                    type(n) is not int
                    for n in (gen, version, start, end, offset, size, lines, expires)
                )
                or not 0 <= start < end == offset < size <= FILE_LIMIT
                or not 1 <= lines <= 80
                or not 0 < version < 2**53
                or not HEX.fullmatch(digest)
            ):
                raise ValueError
            if (bid, gen) != (session.project_binding_id, session.generation):
                raise Fault(409, "BINDING_CHANGED")
            if (
                self.clock() >= expires
                or view != kind
                or params["version"] != str(version)
                or params["snapshot_id"] != digest
            ):
                raise ValueError
            return start, offset, size, lines
        except (ValueError, TypeError, KeyError, binascii.Error):
            raise Fault(400) from None


def registered_figures(config, session, snap):
    parent = config.get("artifacts", {}).get("report", {})
    if parent.get("digest") != snap.sha256:
        return {}
    result = {}
    ordinals = set()
    for row in config.get("figures", []):
        aid = row["aid"]
        if aid not in session.grant.aids:
            continue
        ref = row["relative_ref"]
        if (
            not AID.fullmatch(aid)
            or aid in SOURCES
            or aid in result
            or row["ordinal"] in ordinals
            or not HEX.fullmatch(row["digest"])
            or row["version"] < 1
            or row["ordinal"] < 1
            or row["media_type"] != "image/png"
            or not 0 < row["size_bytes"] <= FILE_LIMIT
            or "%" in ref
            or "#" in ref
        ):
            raise Fault(503)
        _relative(ref)
        ordinals.add(row["ordinal"])
        result[aid] = row
    return result


def image_bytes(root, row):
    parts = _relative(row["relative_ref"])
    if os.name == "nt":
        _, snap = _read_snapshot(root.joinpath(*parts), "figure", final=True)
        body = snap.body
    else:
        with ExitStack() as handles:
            directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
            directory = os.open(root.anchor, directory_flags)
            handles.callback(os.close, directory)
            for part in (*root.parts[1:], *parts[:-1]):
                directory = os.open(part, directory_flags, dir_fd=directory)
                handles.callback(os.close, directory)
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
            stream = handles.enter_context(
                os.fdopen(os.open(parts[-1], flags, dir_fd=directory), "rb")
            )
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode) or before.st_size != row["size_bytes"]:
                raise Fault(409)
            body = stream.read(FILE_LIMIT + 1)
            after = os.stat(parts[-1], dir_fd=directory, follow_symlinks=False)
            if (before.st_dev, before.st_ino, before.st_ctime_ns) != (
                after.st_dev,
                after.st_ino,
                after.st_ctime_ns,
            ):
                raise Fault(409)
    if len(body) != row["size_bytes"] or sha256(body).hexdigest() != row["digest"]:
        raise Fault(409)
    with Image.open(BytesIO(body), formats=["PNG"]) as png:
        w, h = png.size
        if (
            not 0 < w <= 8192
            or not 0 < h <= 8192
            or w * h > 16_000_000
            or (w, h) != (row["width"], row["height"])
            or png.n_frames != 1
        ):
            raise Fault(503)
        png.verify()
    with Image.open(BytesIO(body), formats=["PNG"]) as png:
        png.load()
    if not body.endswith(bytes.fromhex("0000000049454e44ae426082")):
        raise Fault(503)
    return body


@dataclass
class Resolved:
    pin: object
    config: dict
    reads: WorkbenchReads
    kind: str
    snap: object = None
    figures: dict | None = None
    image: bytes | None = None


class Queries:
    def __init__(self, registry, read_service, clock):
        self.registry = registry
        self.open = read_service
        self.clock = clock
        self.cursors = Cursors(clock)
        self.seals = {}
        self.seal_lock = threading.Lock()
        self.figure_versions = {}
        self.catalogs = {}

    @staticmethod
    def scope(session, pid, kind, aid):
        if pid != session.project_id:
            raise Fault(404)
        grant = session.grant
        if "project:read" not in grant.scopes or (
            kind == "evidence" and "scicrucible:read" not in grant.scopes
        ):
            raise Fault(404 if aid is not None else 403)
        target = aid if aid is not None else kind
        if aid is not None and (not AID.fullmatch(aid) or aid not in grant.aids):
            raise Fault(404)
        if target in SOURCES and target not in grant.aids:
            raise Fault(404 if aid is not None else 403)
        return target

    def resolveSnapshot(self, session, pid, version, kind, aid=None):
        target = self.scope(session, pid, kind, aid)
        grant = session.grant
        try:
            pin = self.registry.resolve(pid, grant.ownership_version)
        except Rejection:
            raise Fault(401) from None
        config = pin.as_dict()
        entries = config.get("artifacts", {})
        figure = aid is not None and aid not in SOURCES
        if figure:
            if (
                "report" not in grant.aids
                or "report" not in entries
                or not any(row["aid"] == aid for row in config.get("figures", []))
            ):
                raise Fault(404)
            target = "report"
        if aid is not None and target not in entries:
            raise Fault(404)
        reads = self.open(session, pin, target)
        if (reads.project, reads.workspace_id, reads.version) != (
            pid,
            session.workspace_id,
            pin.ownership_version,
        ):
            raise Fault(403)
        reads.project_read("identity", "identity")
        resolved = Resolved(pin, config, reads, target)
        if target == "evidence" or target not in entries:
            return resolved
        entry = entries[target]
        granted = reads.project_read(target, target)
        if granted["version"] != entry["version"] or granted["resource_ref"] != entry.get(
            "ref", f"mcp:workbench/{target}"
        ):
            raise Fault(404 if aid else 403)
        snap = reads.artifacts.read_snapshot(
            target, granted["version"], protected_literals=tuple(reads.literals)
        )
        if (
            snap.kind != target
            or snap.version != granted["version"]
            or sha256(snap.body).hexdigest() != snap.sha256
        ):
            raise Fault(409)
        resolved.snap = snap
        if target == "report":
            resolved.figures = registered_figures(config, session, snap)
        if resolved.figures:
            # A new parent registration starts a new occurrence map. Within one parent,
            # changed child bytes must have a higher registered version.
            with self.seal_lock:
                for child, row in list(resolved.figures.items()):
                    key = (pid, child)
                    current = (
                        snap.version,
                        snap.sha256,
                        row["version"],
                        row["digest"],
                        pin.revision,
                    )
                    previous = self.figure_versions.get(key)
                    if previous and (
                        current[4] < previous[4]
                        or (
                            current[:2] == previous[:2]
                            and (
                                current[2] < previous[2]
                                or (current[2] == previous[2] and current[3] != previous[3])
                            )
                        )
                    ):
                        del resolved.figures[child]
                    else:
                        self.figure_versions[key] = current
        if figure:
            if aid not in resolved.figures:
                raise Fault(404)
            resolved.image = image_bytes(reads.artifacts.root, resolved.figures[aid])
        elif kind == "report" and resolved.figures:
            visible = {}
            for child, row in resolved.figures.items():
                try:
                    image_bytes(reads.artifacts.root, row)
                except (
                    Fault,
                    ValueError,
                    OSError,
                    Rejection,
                    Image.DecompressionBombError,
                    SyntaxError,
                ):
                    continue
                visible[child] = row
            resolved.figures = visible
        return resolved

    def confirmed_digest(self, state):
        snap = state.snap
        registered = state.config["artifacts"][state.kind].get("digest")
        if registered is not None:
            return registered == snap.sha256
        # Legacy registrations lack a digest. Pin the first read for that revision.
        key = (state.pin.project_id, state.kind)
        current = (state.pin.revision, snap.version, snap.sha256)
        with self.seal_lock:
            previous = self.seals.get(key)
            if previous is None or current[0] > previous[0]:
                self.seals[key] = current
                return True
            return current == previous

    def prepare_project_file(self, session, pid, kind, selector, document_branch=None):
        def resolve():
            return self.resolveSnapshot(session, pid, None, "documents")

        state = resolve()
        root = documents.document_root(state.pin)
        main, allowed = documents.access(state.pin, session.grant.legacy_documents)
        history = documents.historical_documents(state.pin)
        if kind == "documents" and selector in history:
            root, allowed = documents.project_root(state.pin), history
        def report_context(snapshot):
            # External document roots cannot authorize project-relative branch paths.
            if root != snapshot.pin.state_root.parent:
                return [], None
            branches = documents.registered_branches(snapshot.pin)
            try:
                active = document_branch(session, snapshot) if branches and document_branch else None
            except (ValueError, RuntimeError, OSError):
                raise Fault(409, "BINDING_CHANGED") from None
            return branches, active

        context = None
        catalog_key = (root, pid, state.pin.ownership_version, allowed)
        catalog = None

        def scan():
            nonlocal catalog
            if catalog is None:
                catalog = references.Catalog(root, allowed)
                self.catalogs[catalog_key] = catalog
            return catalog

        if kind == "asset":
            if not references.REF_ID.fullmatch(selector):
                raise Fault(404)
            index = self.catalogs.get(catalog_key) or scan()
            body, media, disposition = index.asset(selector)
            response = Response(
                body,
                headers={
                    "Content-Type": media,
                    "Content-Disposition": disposition,
                    "Cross-Origin-Resource-Policy": "same-origin",
                    "Cache-Control": "private,no-store" if allowed is not None else "private,max-age=300",
                    # Multi-project sessions can change binding without changing their cookie.
                    "Vary": "Cookie" if len(session.grants) == 1 else "*",
                },
            )
            visible = [index.by_id[selector].relative_to(root).as_posix().encode(), body]
        else:
            if selector is None:
                context = report_context(state)
                data = documents.list_documents(root, main, allowed, *context)
                if history:
                    old = documents.list_documents(documents.project_root(state.pin), main, history)
                    data["items"].extend(old["items"])
                visible = [item["path"].encode() for item in data["items"]]
                visible.extend(row["label"].encode() for row in data.get("reports", ()))
            else:
                if allowed is not None and selector not in allowed:
                    raise Fault(404)
                data = documents.read_document(root, selector)
                data.update(references.references(data["text"], selector, scan))
                visible = [selector.encode(), data["text"].encode()]
                for row in data["assets"] + data["links"]:
                    visible.extend(v.encode() for v in row.values() if isinstance(v, str))
            response = JSONResponse(session.binding() | data)

        def recheck():
            fresh = resolve()
            if (
                fresh.pin != state.pin
                or (context is not None and report_context(fresh) != context)
                or self.registry.resolve(pid, session.grant.ownership_version) != state.pin
            ):
                raise Fault(409, "BINDING_CHANGED")
            literals = set(state.reads.literals) | set(fresh.reads.literals)
            if any(word and word in value for word in literals for value in visible):
                raise Fault(403)

        return response, recheck

    def prepare(self, session, pid, kind, aid, params, headers, *, relpath=None):
        if kind in {"documents", "asset"}:
            if params:
                raise Fault(400)
            return self.prepare_project_file(session, pid, kind, relpath)
        self.scope(session, pid, kind, aid)
        allowed = {"version", "snapshot_id", "cursor"} if kind in SOURCES else {"version"}
        if kind == "evidence":
            allowed = set()
        version = params.get("version")
        if params.keys() - allowed or (
            version is not None
            and (not re.fullmatch("[1-9][0-9]{0,15}", version) or int(version) >= 2**53)
        ):
            raise Fault(400)
        if ("cursor" in params) != ("snapshot_id" in params) or (
            "cursor" in params and version is None
        ):
            raise Fault(400)
        cursor = (
            self.cursors.parse(params["cursor"], session, kind, params)
            if "cursor" in params
            else None
        )
        state = self.resolveSnapshot(session, pid, version, kind, aid)
        snap = state.snap
        key = kind, aid, params.get("cursor"), version
        if kind == "evidence":
            response = self.evidence(session, state)
        elif snap is None:
            if cursor or version:
                raise Fault(409)
            response = representation(
                Page(
                    **session.binding(),
                    ownership_version=session.grant.ownership_version,
                    items=[],
                    next_cursor=None,
                    coverage="no_source",
                )
            )
        else:
            row = (state.figures or {}).get(aid)
            actual_version, digest = (
                (row["version"], row["digest"]) if row else (snap.version, snap.sha256)
            )
            if kind == "content" and row is None:
                raise Fault(404)
            if (
                not self.confirmed_digest(state)
                or (version and int(version) != actual_version)
                or (cursor and params["snapshot_id"] != digest)
            ):
                response = Fault(
                    409, next_ver=actual_version, snapshot_id=digest, digest=digest
                ).response()
            elif kind == "content":
                if "range" in headers:
                    response = Fault(416).response()
                else:
                    response = Response(
                        state.image,
                        media_type="image/png",
                        headers={
                            "Accept-Ranges": "none",
                            "X-Artifact-Version": str(actual_version),
                            "X-Artifact-Digest": digest,
                        },
                    )
            elif aid is not None:
                desc = describe_snapshot(snap)
                response = representation(
                    Metadata(
                        **session.binding(),
                        id=aid,
                        version=actual_version,
                        digest=digest,
                        size_bytes=len(state.image) if row else desc["size_bytes"],
                        media_type="image/png" if row else desc["media_type"],
                        source_refs=[
                            self.source(state, row["relative_ref"] if row else desc["source"])
                        ],
                    )
                )
            else:
                response = self.page(session, state, cursor)
            key += (actual_version, digest)
        if response.status_code == 200:
            stamp = datetime.fromtimestamp(self.clock(), UTC).isoformat()
            response.headers["X-Read-Checked-At"] = stamp
            if snap is not None or (
                kind == "evidence"
                and state.reads.receipts.get("evidence", {}).get("status") == "succeeded"
            ):
                response.headers["X-Last-Successful-Read-At"] = stamp
            response = conditional(response, session, key, headers.get("if-none-match"))

        def recheck():
            fresh = self.resolveSnapshot(session, pid, version, kind, aid)
            change = None
            if (
                fresh.pin != state.pin
                or (snap is None) != (fresh.snap is None)
                or (
                    snap
                    and (fresh.snap.version, fresh.snap.sha256, fresh.figures)
                    != (snap.version, snap.sha256, state.figures)
                )
            ):
                if fresh.snap is None:
                    raise Fault(409)
                row = (fresh.figures or {}).get(aid)
                digest = row["digest"] if row else fresh.snap.sha256
                change = Fault(
                    409,
                    next_ver=row["version"] if row else fresh.snap.version,
                    snapshot_id=digest,
                    digest=digest,
                )

            # Snapshot reads (including figure validation) can outlast a delegated grant.
            final_reads = self.open(session, fresh.pin, fresh.kind)
            final_reads.project_read("identity", "disclosure_identity")
            if fresh.snap:
                final_reads.project_read(fresh.kind, "disclosure_artifact")
            if self.registry.resolve(pid, session.grant.ownership_version) != fresh.pin:
                raise Fault(409)
            protected = (
                set(state.reads.literals) | set(fresh.reads.literals) | set(final_reads.literals)
            )
            if any(
                word and (word in response.body or (snap and word in snap.body))
                for word in protected
            ):
                raise Fault(404 if aid else 403)
            if change:
                raise change

        receipt = state.reads.receipts.get(state.kind) or state.reads.receipts.get("identity")
        if receipt and response.status_code < 400:
            response.headers["X-Read-Request-Id"] = receipt["request_id"]
        return response, recheck

    @staticmethod
    def source(state, location):
        return {
            "ref": f"mcp:workbench/{state.kind}",
            "version": state.snap.version,
            "location": location,
        }

    def page(self, session, state, cursor):
        snap = state.snap
        start, offset, size, lines = cursor or (0, 0, len(snap.body), 80)
        if size != len(snap.body) or (
            cursor and slice_page(snap, offset=start, line_limit=lines)["end_offset"] != offset
        ):
            raise Fault(400)
        page = slice_page(snap, offset=offset, line_limit=lines)
        item = Item(
            **{k: page[k] for k in Item.model_fields if k in page},
            id=state.kind,
            page_digest=page["page_sha256"],
            source_refs=[
                self.source(
                    state,
                    f"{SOURCES[state.kind][0]}:{page['start_line'] or 0}-{page['end_line'] or 0}",
                )
            ],
        )
        extra = {}
        coverage = "ready"
        if state.kind == "results":
            projection = project_execution_snapshot(
                snap.body, {"version": snap.version, "sha256": snap.sha256}
            )
            coverage = "ready" if projection["status"] == "ready" else "partial"
            if not offset:
                extra["metrics"] = {
                    key: {k: metric[k] for k in ("value", "pointer", "version", "sha256")}
                    for key, metric in projection.get("metrics", {}).items()
                }
                for metric in extra["metrics"].values():
                    metric["unit"] = "count"
                extra["issues"] = projection.get("issues", {})
        if state.figures:
            extra["image_map"] = [
                {k: row[k] for k in Figure.model_fields if k in row}
                for row in state.figures.values()
            ]
        return representation(
            Page(
                **session.binding(),
                ownership_version=state.pin.ownership_version,
                server_version=snap.version,
                snapshot_id=snap.sha256,
                digest=snap.sha256,
                items=[item] if snap.body else [],
                coverage=coverage,
                next_cursor=self.cursors.issue(session, state.kind, snap, page)
                if page["next_offset"]
                else None,
                **extra,
            )
        )

    def evidence(self, session, state):
        result = evidence_summary(state.reads, state.config, formal=True)
        fields = {}
        refs = []
        if result["status"] == "unavailable":
            if result["code"] in {"ACCESS_DENIED", "CREDENTIAL_UNBOUND"}:
                raise Fault(403)
            if result["code"] != "SOURCE_UNBOUND":
                raise Fault(503)
            coverage = "no_source"
        else:
            fields = {k: result[k] for k in Evidence.model_fields if k in result}
            coverage = "zero_match" if result["matched_records"] == 0 else "ready"
            refs = [result["native_receipt_ref"], result["derived_summary_ref"]]
        return representation(
            Evidence(
                **session.binding(),
                coverage=coverage,
                source_refs=refs,
                summary_only=True,
                checked_at=datetime.fromtimestamp(self.clock(), UTC).isoformat(),
                **fields,
            )
        )
