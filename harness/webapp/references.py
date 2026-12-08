"""Project-relative Markdown references and read-only project assets."""

import re
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

from markdown_it import MarkdownIt
from PIL import Image

from .contracts import Fault
from .project_files import checked_parts, project_files, read_bytes

IMAGE_TYPES = {
    ".png": ("PNG", "image/png"),
    ".jpg": ("JPEG", "image/jpeg"),
    ".jpeg": ("JPEG", "image/jpeg"),
    ".webp": ("WEBP", "image/webp"),
    ".gif": ("GIF", "image/gif"),
}
DOWNLOAD_TYPES = {
    ".csv": "text/csv",
    ".json": "application/json",
    ".pdf": "application/pdf",
    ".txt": "text/plain",
}
ATTACHMENTS = IMAGE_TYPES.keys() | DOWNLOAD_TYPES.keys()
CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")
REF_ID = re.compile(r"[0-9a-f]{16}")


def path_id(relative):
    return sha256(relative.encode("utf-8")).hexdigest()[:16]


def _attachment_disposition(name):
    clean = re.sub(r"[^\w .-]+", "_", name)
    fallback = re.sub(r"[^\x00-\x7f]+", "_", clean)
    value = f'attachment; filename="{fallback}"'
    if not clean.isascii():
        value += "; filename*=UTF-8''" + quote(clean, safe="")
    return value


class Catalog:
    def __init__(self, root, allowed=None):
        self.root = root
        self.by_id = {}
        self.by_path = {}
        for path, info in project_files(root):
            if allowed is not None and path not in allowed:
                continue
            ref = path_id(path)
            if ref in self.by_id:
                raise Fault(503)
            absolute = root / path
            self.by_id[ref] = absolute
            self.by_path[absolute] = (ref, path, info.st_size)

    def asset(self, ref):
        path = self.by_id.get(ref)
        if path is None:
            raise Fault(404)
        suffix = path.suffix.casefold()
        if suffix not in ATTACHMENTS:
            raise Fault(415, "unsupported_image")
        body = read_bytes(self.root, path.relative_to(self.root).as_posix())
        if suffix in DOWNLOAD_TYPES:
            return body, DOWNLOAD_TYPES[suffix], _attachment_disposition(path.name)

        kind = IMAGE_TYPES[suffix]
        try:
            with Image.open(BytesIO(body), formats=[kind[0]]) as image:
                image.verify()
        except (ValueError, OSError, EOFError, SyntaxError, Image.DecompressionBombError):
            raise Fault(415, "unsupported_image") from None
        return body, kind[1], "inline"


def resolve_target(get_catalog, document, target):
    target = target.strip()
    try:
        if CONTROL.search(target) or "\\" in target:
            return {"kind": "blocked"}, None
        url = urlsplit(target)
        if url.scheme in {"http", "https"}:
            if (
                url.hostname
                and url.username is None
                and url.port != 0
                and not re.search(r"[%\s]", url.netloc)
            ):
                return {"kind": "external", "href": target}, None
        elif not url.scheme and not target.startswith("/"):
            path = unquote(url.path, errors="strict").replace("：", ":")
            parts = checked_parts("/".join(part for part in path.split("/") if part != "."))
            if url.query and (
                Path(parts[-1]).suffix.casefold() != ".md"
                or not re.fullmatch(r"line=[1-9][0-9]{0,8}", url.query)
            ):
                return {"kind": "blocked"}, None
            catalog = get_catalog()
            absolute = catalog.root / Path(document).parent / Path(*parts)
            item = catalog.by_path.get(absolute)
            if item:
                ref, relative, size = item
                ext = absolute.suffix.casefold()
                if ext == ".md":
                    return {"kind": "doc", "doc_id": ref}, None
                if ext in ATTACHMENTS:
                    asset = {"ref_id": ref, "path": relative, "size": size}
                    return {"kind": "asset", "ref_id": ref}, asset if ext in IMAGE_TYPES else None
    except (Fault, ValueError):
        pass
    return {"kind": "blocked"}, None


def references(text, document, get_catalog):
    links, assets = [], {}
    if "[" not in text and "<" not in text:
        return {"assets": [], "links": []}
    parser = MarkdownIt("commonmark", {"html": False}).enable("table")
    # Keep the destination for classification, including schemes the renderer would discard.
    # No Markdown HTML is rendered or returned by this parser.
    parser.validateLink = lambda target: True
    parser.normalizeLink = lambda target: target
    for block in parser.parse(text):
        label = []
        current = None
        for token in block.children or ():
            if token.type in {"image", "link_open"}:
                image = token.type == "image"
                target = token.attrs["src" if image else "href"]
                fields, asset = resolve_target(get_catalog, document, target)
                if asset:
                    assets[asset["ref_id"]] = asset
                if image:
                    if current:
                        label.append(token.content)
                else:
                    current = {"id": f"link-{len(links) + 1}", **fields}
                    label = []
            elif current and token.type == "link_close":
                links.append({**current, "text": "".join(label)})
                current = None
            elif current and token.type in {"text", "code_inline", "softbreak", "hardbreak"}:
                label.append(" " if token.type in {"softbreak", "hardbreak"} else token.content)
    return {"assets": list(assets.values()), "links": links}
