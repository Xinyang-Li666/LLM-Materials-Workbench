"""Shared artifact references. Real adapters are deferred to P1 and later."""

import json
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from hashlib import file_digest, sha256
from pathlib import Path
from typing import Self

from llm_materials.knowledge.contracts import ArtifactRef

_SHA256 = re.compile(r"[0-9a-f]{64}")
_MEDIA_TYPE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9.+_-]*/[a-zA-Z0-9][a-zA-Z0-9.+_-]*")
_RESERVED = re.compile(r"CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[0-9¹²³]", re.I)


class KnowledgeError(ValueError):
    """A sanitized domain failure with a stable, MCP-style error code."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"{code}: {message}")


def _check_sha256(value: str) -> None:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise KnowledgeError("INVALID_PARAMETER", "expected a lowercase SHA-256 digest")


def _check_count(value: int, label: str, minimum: int = 1) -> None:
    if type(value) is not int or value < minimum:
        raise KnowledgeError("INVALID_PARAMETER", f"invalid {label}")


def _check_text(value: str, label: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise KnowledgeError("INVALID_PARAMETER", f"missing {label}")


def _json(value: object) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def _fingerprint(value: object) -> str:
    return sha256(_json(value).encode("utf-8")).hexdigest()


def _containment_path(path: Path) -> Path:
    # Windows resolution can retain a device prefix when a missing parent is
    # created concurrently. Compare the underlying drive or UNC namespace.
    if path.drive.startswith("\\\\?\\"):
        value = str(path)[4:]
        if value.upper().startswith("UNC\\"):
            return Path("\\\\" + value[4:])
        if re.match(r"^[A-Za-z]:\\", value):
            return Path(value)
    return path


def _resolve_under_root(root: Path, relative_path: str) -> Path:
    try:
        base = root.resolve()
        path = (base / relative_path).resolve()
    except (OSError, RuntimeError, ValueError):
        raise KnowledgeError("EVIDENCE_UNAVAILABLE", "artifact path cannot be resolved") from None
    base_key, path_key = _containment_path(base), _containment_path(path)
    if not path_key.is_relative_to(base_key) or path_key == base_key:
        raise KnowledgeError("INVALID_PARAMETER", "artifact escapes its root")
    return path


@dataclass(frozen=True, slots=True)
class EvidenceRef:
    """A portable artifact fingerprint with optional one-based source locators."""

    relative_path: str
    sha256: str
    size_bytes: int
    media_type: str
    page: int | None = None
    paragraph: int | None = None
    table: int | None = None
    version: int | None = None

    def __post_init__(self) -> None:
        _check_sha256(self.sha256)
        _check_count(self.size_bytes, "size_bytes", minimum=0)
        if not isinstance(self.media_type, str) or not _MEDIA_TYPE.fullmatch(self.media_type):
            raise KnowledgeError("INVALID_PARAMETER", "expected a bare media type")
        artifact = self.to_artifact_ref()
        for part in artifact.relative_path.split("/"):
            if "\x7f" in part or _RESERVED.fullmatch(part.split(".")[0].rstrip(" ")):
                raise KnowledgeError("INVALID_PARAMETER", "expected a portable artifact path")
        for name in ("page", "paragraph", "table", "version"):
            value = getattr(self, name)
            if value is not None:
                _check_count(value, name)

    @classmethod
    def from_artifact_ref(
        cls,
        artifact: ArtifactRef,
        *,
        page: int | None = None,
        paragraph: int | None = None,
        table: int | None = None,
        version: int | None = None,
    ) -> Self:
        """Use a native artifact as the base of a located, versioned reference."""
        return cls(
            **artifact.model_dump(), page=page, paragraph=paragraph, table=table, version=version
        )

    def to_artifact_ref(self) -> ArtifactRef:
        """Return the native reference to the containing artifact."""
        try:
            return ArtifactRef(
                relative_path=self.relative_path,
                sha256=self.sha256,
                size_bytes=self.size_bytes,
                media_type=self.media_type,
            )
        except ValueError:
            raise KnowledgeError("INVALID_PARAMETER", "invalid artifact reference") from None

    def to_dict(self) -> dict[str, str | int]:
        """Serialize the four artifact fields and any supplied locators or version."""
        return {key: value for key, value in asdict(self).items() if value is not None}

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> Self:
        """Read the closed reference schema, rejecting unexpected or credential fields."""
        if not isinstance(data, Mapping) or data.keys() - {field.name for field in fields(cls)}:
            raise KnowledgeError("INVALID_PARAMETER", "unexpected evidence fields")
        try:
            return cls(**data)
        except TypeError:
            raise KnowledgeError("INVALID_PARAMETER", "missing evidence fields") from None

    def resolve(self, root: Path) -> Path:
        """Resolve within a trusted root and verify the file size and digest."""
        path = _resolve_under_root(root, self.relative_path)
        try:
            if path.is_file() and path.stat().st_size == self.size_bytes:
                with path.open("rb") as handle:
                    if file_digest(handle, "sha256").hexdigest() == self.sha256:
                        return path
        except OSError:
            pass
        raise KnowledgeError(
            "EVIDENCE_UNAVAILABLE", "artifact is missing or its fingerprint differs"
        )
