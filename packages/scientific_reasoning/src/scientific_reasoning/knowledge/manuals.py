"""Bounded verification of one explicitly selected official manual page."""

from __future__ import annotations

import hashlib
import re
from typing import Literal, Protocol
from urllib.parse import urlsplit

from pydantic import AwareDatetime, Field, model_validator

from ..models import NonEmptyStr, Sha256Hex, StrictContract


class ManualVerificationRequest(StrictContract):
    source_id: NonEmptyStr
    software: NonEmptyStr
    software_version: NonEmptyStr
    url: NonEmptyStr
    purpose: NonEmptyStr
    max_bytes: int = Field(gt=0, le=2_000_000)
    timeout_seconds: float = Field(gt=0, le=60)
    explicitly_approved: bool
    allowed_redirect_domains: tuple[NonEmptyStr, ...] = ()

    @model_validator(mode="after")
    def require_https(self) -> ManualVerificationRequest:
        parsed = urlsplit(self.url)
        if parsed.scheme != "https" or not parsed.netloc:
            raise ValueError("manual verification URL must use HTTPS")
        return self


class ManualFetchResponse(StrictContract):
    final_url: NonEmptyStr
    content_type: NonEmptyStr
    content: bytes
    accessed_at: AwareDatetime


class ManualVerificationRecord(StrictContract):
    source_id: NonEmptyStr
    software: NonEmptyStr
    software_version: NonEmptyStr
    url: NonEmptyStr
    accessed_at: AwareDatetime
    status: Literal["verified", "conflict", "pending"]
    content_hash: Sha256Hex
    minimal_excerpt: NonEmptyStr
    version_match: Literal["match", "conflict", "unconfirmed"]
    diagnostics: tuple[NonEmptyStr, ...] = ()


class ManualPageFetcher(Protocol):
    def fetch(
        self, url: str, *, max_bytes: int, timeout_seconds: float
    ) -> ManualFetchResponse: ...


class ManualVerificationError(RuntimeError):
    pass


def verify_manual_page(
    request: ManualVerificationRequest,
    fetcher: ManualPageFetcher,
) -> ManualVerificationRecord:
    if not request.explicitly_approved:
        raise ManualVerificationError("APPROVAL_REQUIRED")
    response = fetcher.fetch(
        request.url,
        max_bytes=request.max_bytes,
        timeout_seconds=request.timeout_seconds,
    )
    requested = urlsplit(request.url)
    final = urlsplit(response.final_url)
    allowed = {requested.hostname, *request.allowed_redirect_domains}
    if final.scheme != "https" or final.hostname not in allowed:
        raise ManualVerificationError("REDIRECT_DOMAIN_FORBIDDEN")
    content_type = response.content_type.partition(";")[0].strip().lower()
    if content_type not in {"text/html", "text/plain"}:
        raise ManualVerificationError("CONTENT_TYPE_FORBIDDEN")
    if len(response.content) > request.max_bytes:
        raise ManualVerificationError("PAGE_TOO_LARGE")
    try:
        decoded = response.content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ManualVerificationError("PAGE_ENCODING_UNSUPPORTED") from exc
    text = " ".join(re.sub(r"<[^>]+>", " ", decoded).split())
    if not text:
        raise ManualVerificationError("PAGE_EMPTY")
    version_match: Literal["match", "conflict", "unconfirmed"]
    diagnostics: tuple[str, ...]
    if request.software_version.casefold() in text.casefold():
        version_match, diagnostics = "match", ()
    elif re.search(r"(?i)\bversion\b", text):
        version_match, diagnostics = "conflict", ("VERSION_CONFLICT",)
    else:
        version_match, diagnostics = "unconfirmed", ("VERSION_UNCONFIRMED",)
    if version_match == "match":
        status: Literal["verified", "conflict", "pending"] = "verified"
    elif version_match == "conflict":
        status = "conflict"
    else:
        status = "pending"
    return ManualVerificationRecord(
        source_id=request.source_id,
        software=request.software,
        software_version=request.software_version,
        url=request.url,
        accessed_at=response.accessed_at,
        status=status,
        content_hash=hashlib.sha256(response.content).hexdigest(),
        minimal_excerpt=text[:1000],
        version_match=version_match,
        diagnostics=diagnostics,
    )
