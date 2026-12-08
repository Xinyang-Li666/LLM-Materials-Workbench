"""水相结构搭建命令组。"""

import re
from urllib.parse import urlsplit

OPERATIONS = ("speciate", "template-check", "counterion", "structure-set")

_DOI = re.compile(r"(?<![a-z0-9.])10\.\d{4,9}/(?=[-._;()/:a-z0-9]*[a-z0-9])[-._;()/:a-z0-9]+", re.I | re.ASCII)
_URL = re.compile(r"(?<![a-z0-9+.-])https?://[^\s<>\"，；。]+", re.I | re.ASCII)
_YEAR = re.compile(r"(?<!\d)[1-2][0-9]{3}(?!\d)")
_LOCATOR = re.compile(
    r"\b(?:tables?|tab\.|pp?\.|pages?|entr(?:y|ies)|records?)\s*[:#]?\s*[\w.-]*\d"
    r"|\btables?\s+[IVXLCDM]+\b|(?:表|页码?|条目|编号)\s*[：:#]?\s*[\w.-]*\d|第\s*\d+\s*页",
    re.I,
)
_PLACEHOLDERS = {"x", "无", "see above", "n/a", "none", "unknown", "待定"}


def _description(value):
    return isinstance(value, str) and value.strip().casefold() not in _PLACEHOLDERS and any(c.isalpha() for c in value)


def _valid_url(value):
    for match in _URL.finditer(value):
        try:
            parts = urlsplit(match.group().rstrip(".,;)"))
            host = parts.hostname
            # urlsplit 延迟检查端口格式。
            _ = parts.port
        except ValueError:
            continue
        if host and any(c.isalnum() for c in host) and all(c.isalnum() or c in ".-:" for c in host):
            return True
    return False


def _bibliographic_text(value):
    """普通书目文本示例：NIST (2024). Title of Report. Table 3."""
    year = _YEAR.search(value)
    if not year:
        return False
    locator = _LOCATOR.search(value, year.end())
    if not locator:
        return False
    author = value[:year.start()].strip(" ,，;；.。([（")
    title = value[year.end():locator.start()].lstrip().removeprefix("年").strip(" ,，;；.。)]）:：")
    if not title:
        # 作者、标题、年份、页码也是常见的书目顺序。
        fields = re.split(r"[,，;；。]", author)
        if len(fields) > 1:
            author, title = fields[0], fields[-1]
    return _description(author) and _description(title)


def has_source_text(value):
    """仅核对 DOI、网址或完整书目的格式；可信状态由调用方判定。"""
    if isinstance(value, str):
        return bool(_DOI.search(value)) or _valid_url(value) or _bibliographic_text(value)
    if not isinstance(value, dict):
        return False
    doi, url = value.get("doi"), value.get("url")
    if (isinstance(doi, str) and _DOI.fullmatch(doi.strip())) or (isinstance(url, str) and _valid_url(url)):
        return True
    credits = value.get("authors") or value.get("author") or value.get("institution")
    authors = credits if isinstance(credits, list) else [credits]
    if not any(_description(author) for author in authors) or not _YEAR.fullmatch(str(value.get("year", ""))):
        return False
    if not _description(value.get("title")):
        return False
    for key in ("table", "page", "pages", "entry", "record"):
        item = value.get(key)
        if type(item) is int and item >= 0:
            return True
        if isinstance(item, str) and (_description(item) or re.fullmatch(r"\d+(?:\s*[-–—]\s*\d+)?", item.strip())):
            return True
    locator = value.get("locator")
    return isinstance(locator, str) and bool(_LOCATOR.search(locator))
