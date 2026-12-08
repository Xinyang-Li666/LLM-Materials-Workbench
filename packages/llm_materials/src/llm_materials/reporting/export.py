"""Write canonical Markdown and optional derived report formats."""

from __future__ import annotations

from collections.abc import Callable
from hashlib import sha256
from pathlib import Path

from ..contracts.common import NonEmptyStr, Sha256Hex, StrictContract

Renderer = Callable[[str], bytes]


class DerivativeFailure(StrictContract):
    format: NonEmptyStr
    message: NonEmptyStr


class DerivativeExportResult(StrictContract):
    markdown_hash: Sha256Hex
    html_path: NonEmptyStr | None
    pdf_path: NonEmptyStr | None
    failures: tuple[DerivativeFailure, ...]


def write_markdown(path: Path, markdown: str) -> None:
    if not markdown.strip():
        raise ValueError("report Markdown cannot be empty")
    _atomic_write(path, markdown.encode("utf-8"))


def export_derivatives(
    markdown_path: Path,
    *,
    html_path: Path | None,
    pdf_path: Path | None,
    html_renderer: Renderer | None,
    pdf_renderer: Renderer | None,
) -> DerivativeExportResult:
    original = markdown_path.read_bytes()
    markdown_hash = sha256(original).hexdigest()
    text = original.decode("utf-8")
    failures: list[DerivativeFailure] = []
    written_html: str | None = None
    written_pdf: str | None = None
    for name, target, renderer in (
        ("html", html_path, html_renderer),
        ("pdf", pdf_path, pdf_renderer),
    ):
        if target is None:
            continue
        if renderer is None:
            failures.append(
                DerivativeFailure(format=name, message=f"{name} renderer is unavailable")
            )
            continue
        try:
            rendered = renderer(text)
            if not rendered:
                raise ValueError("renderer returned empty output")
            _atomic_write(target, rendered)
        except Exception as exc:  # renderer boundaries must become reportable failures
            failures.append(DerivativeFailure(format=name, message=str(exc)))
            continue
        if name == "html":
            written_html = str(target)
        else:
            written_pdf = str(target)
    if markdown_path.read_bytes() != original:
        raise RuntimeError("derived export modified the canonical Markdown report")
    return DerivativeExportResult(
        markdown_hash=markdown_hash,
        html_path=written_html,
        pdf_path=written_pdf,
        failures=tuple(failures),
    )


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(data)
    temporary.replace(path)
