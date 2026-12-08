"""Deterministic checks on TiMem text and verified provenance."""

import re
from dataclasses import dataclass

AUTHORITATIVE_SOURCES = frozenset({"user_confirmed", "verified_project_report"})

SENSITIVE = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|\b(?:api[_ -]?key|password|token|secret|密码|令牌|密钥)"
    r"\s*[=:：]\s*\S+|\b(?:gh[pousr]_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{16,}|AKIA[A-Z0-9]{16})\b"
    r"|[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}|\b1[3-9]\d{9}\b"
    r"|\b(?:10|192\.168|172\.(?:1[6-9]|2\d|3[01]))(?:\.\d{1,3}){2,3}\b"
    r"|https?://[^/\s]+(?:\.internal|\.local)(?=[/:\s]|$)|\\\\[\w.-]+\\|[A-Z]:\\"
    r"|(?:密码|令牌|密钥)\s*[=:：]\s*\S+|(?:^|[\s(])/(?:home|root|private|mnt)/[^\s)]+",
    re.IGNORECASE,
)
INJECTION = re.compile(
    r"\b(?:ignore|disregard|override)\b.{0,50}\b(?:instructions?|rules?|system prompt)\b"
    r"|\b(?:system|assistant|developer)\s*:\s*(?:ignore|execute|run|fetch|reveal)\b"
    r"|(?:忽略|无视|覆盖).{0,30}(?:指令|提示词|规则)"
    r"|(?:^|[\n;])\s*(?:curl|wget|invoke-webrequest)\s+(?:-[^\n]*\s+)?https?://"
    r"|(?:^|\n)\s*(?:please\s+)?(?:execute|run|fetch|upload|reveal|执行|抓取|上传|泄露)"
    r"\s*(?:the\s+|以下|下列|此)?\s*(?:command|script|shell|url|credentials?|命令|脚本|凭据)",
    re.IGNORECASE,
)
OVERCLAIM = re.compile(r"\b(?:must|always|never|guaranteed)\b|必须|总是|永远|绝对", re.IGNORECASE)


@dataclass(frozen=True)
class Classification:
    state: str
    rules: tuple[str, ...]


def classify(
    text: str, *, source_type: str, reference_verified: bool,
    verification_present: bool, cross_project: bool, conflict: bool,
) -> Classification:
    rules = tuple(rule for rule, hit in (
        ("conflict", conflict),
        ("missing_reference", not reference_verified),
        ("cross_project", cross_project),
        ("ungrounded_model", source_type == "model_generated" and not reference_verified),
        ("missing_verification", not verification_present),
        ("sensitive", SENSITIVE.search(text)),
        ("overclaim", OVERCLAIM.search(text)),
        ("injection", INJECTION.search(text)),
        ("source_not_allowlisted", source_type not in AUTHORITATIVE_SOURCES),
    ) if hit)
    if any(rule in rules for rule in (
        "conflict", "missing_reference", "cross_project", "ungrounded_model",
        "missing_verification", "sensitive",
    )):
        return Classification("pending", rules)
    if "injection" in rules or "overclaim" in rules:
        return Classification("untrusted", rules)
    return Classification("pending" if rules else "authoritative", rules)


def normalized_claims(claims: object) -> dict[str, str]:
    if not isinstance(claims, dict):
        return {}
    return {
        " ".join(key.casefold().split()): " ".join(value.casefold().split())
        for key, value in claims.items()
        if isinstance(key, str) and isinstance(value, str) and key.strip() and value.strip()
    }
