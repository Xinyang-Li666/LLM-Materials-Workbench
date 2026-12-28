"""Owner-scoped Claude client upgrades and narrowly verified pre-inference rejections."""
import json
import os
import re
from hashlib import file_digest, sha256
from pathlib import Path

from llm_materials.routing.co_research_policy import CliBinding
from llm_materials.workflow.approval import content_hash
from harness.services.mcp import scoped_path
from .local_tls import local_principal, path_owner


def _registry(old):
    # The Codex sandbox redirects LOCALAPPDATA into a transient per-process directory.
    home = (Path.home() / "AppData" / "Local" if os.name == "nt" else Path.home()).resolve()
    key = content_hash(old.model_dump(mode="json"))
    return scoped_path(home / "LLM-Materials" / "claude-upgrades" / (key + ".json"), home)


def version(value):
    match = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?: \(Claude Code\))?", value)
    if not match:
        raise ValueError("WORKFLOW_CLI_VERSION_UNKNOWN")
    return tuple(map(int, match.groups()))


def _identity(old, binary, digest, release):
    return content_hash([old.host_id, str(binary), digest, release, old.endpoint])


def _upgrade(old, binary, digest, release):
    if (old.channel != "claude" or not old.endpoint or version(release) <= version(old.cli_version)
            or digest == old.executable_sha256
            or old.host_identity_sha256 != _identity(old, binary, old.executable_sha256, old.cli_version)):
        raise ValueError("WORKFLOW_CLI_INVALID_UPGRADE")
    new = CliBinding.model_validate(dict(old.model_dump(mode="json"), executable_sha256=digest,
        cli_version=release, host_identity_sha256=_identity(old, binary, digest, release)))
    return dict(binary=str(binary), previous=old.model_dump(mode="json"), current=new.model_dump(mode="json"))


def register_client(old, binary, digest, release):
    """Local maintenance only. Pin an independently checked package, never learn on dispatch."""
    import subprocess
    binary = binary.resolve(strict=True)
    with binary.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError("WORKFLOW_CLI_BINARY_CHANGED")
    if subprocess.check_output([str(binary), "--version"], timeout=15, text=True).strip() != release:
        raise ValueError("WORKFLOW_CLI_VERSION_UNKNOWN")
    entry = _upgrade(old, binary, digest, release)
    path = _registry(old)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with path.open("x", encoding="utf-8") as out:
            json.dump(entry, out, sort_keys=True)
    return approved_client(old, binary, digest)


def approved_client(old, binary=None, digest=None):
    path = _registry(old)
    if not path.is_file() or path_owner(path) != local_principal():
        raise ValueError("WORKFLOW_HOST_RECEIPT_MISMATCH")
    data = json.loads(path.read_bytes())
    current = CliBinding.model_validate(data["current"])
    if (data != _upgrade(old, Path(data["binary"]), current.executable_sha256, current.cli_version)
            or binary is not None and str(binary) != data["binary"]
            or digest is not None and current.executable_sha256 != digest):
        raise ValueError("WORKFLOW_HOST_RECEIPT_MISMATCH")
    return current


def _zero(value):
    return type(value) in (int, float) and value == 0


def _unused(usage):
    if not isinstance(usage, dict) or not all(_zero(usage.get(k)) for k in ("input_tokens", "output_tokens")):
        return False
    def empty(v):
        if isinstance(v, dict):
            return all(empty(x) for x in v.values())
        return v is None or isinstance(v, str) or v == [] or _zero(v)
    return empty(usage) and all(_zero(usage.get(k, 0)) for k in
                                ("cache_creation_input_tokens", "cache_read_input_tokens"))


def version_rejection(raw, cli):
    """No inference from a timeout, cost alone, partial response or free-form error."""
    try:
        events = [json.loads(line) for line in raw.splitlines() if line.strip()]
        if not raw.endswith(b"\n") or len(events) < 3:
            return None
        init, error, end = events[-3:]
        if (any((e.get("type"), e.get("subtype")) != ("system", "ui_invalidate") for e in events[:-3])
                or (init["type"], init["subtype"], init["model"]) != ("system", "init", cli.model)
                or not end["session_id"] or any(e["session_id"] != end["session_id"] for e in events)
                or error["type"] != "assistant" or error["is_api_error_message"] is not True
                or not error["request_id"] or error["message"]["model"] != "<synthetic>"
                or end["type"] != "result" or end["terminal_reason"] != "api_error" or end["is_error"] is not True
                or end["num_turns"] != 1 or end["modelUsage"] != {} or end.get("model_usage_since_last_result")
                or not _zero(end["total_cost_usd"]) or not _unused(end["usage"])
                or not _unused(error["message"]["usage"])
                or any((e["api_error_status"], e["api_error_type"]) != (400, "invalid_request_error")
                       for e in (error, end))
                or error["message"]["content"] != [{"type": "text", "text": end["result"]}]):
            return None
        match = re.fullmatch(r"API Error: 400 Claude Code 客户端版本过低，当前版本 (\d+\.\d+\.\d+)，最低支持版本 (\d+\.\d+\.\d+)，请升级 Claude Code 后重试。", end["result"])
        if (not match or init["claude_code_version"] != match[1]
                or version(match[1]) != version(cli.cli_version) or version(match[1]) >= version(match[2])):
            return None
        return dict(request_id=error["request_id"], session_id=end["session_id"], minimum=match[2],
                    version=match[1], stream_sha256=sha256(raw).hexdigest())
    except (KeyError, ValueError, AttributeError, TypeError):
        return None


def rate_limit_rejection(raw, cli, runtime_version):
    """Only the complete, zero-use Claude Code terminal 429 stream is retryable."""
    from datetime import UTC, datetime, timedelta

    try:
        if not raw.endswith(b"\n"):
            return None
        events = [json.loads(line) for line in raw.splitlines()]
        err, end = events[-2:]
        sid = end["session_id"]
        if not sid or any(e["session_id"] != sid for e in events):
            return None
        i = 0
        while (events[i]["type"], events[i].get("subtype")) == ("system", "ui_invalidate"):
            i += 1
        init = events[i]
        if init["claude_code_version"] != runtime_version.removesuffix(" (Claude Code)"):
            return None
        retries = events[i+1:-2]
        if (not retries or (init["type"], init["subtype"], init["model"]) != ("system","init",cli.model)
            or any(r["type"] != "system" or r["subtype"] != "api_retry" or r["error_status"] != 429
                   or r["error"] != "rate_limit" or r["attempt"] != n or r["max_retries"] != len(retries)
                   or type(r["retry_delay_ms"]) is not int or r["retry_delay_ms"] < 0
                   for n,r in enumerate(retries,1))):
            return None
        msg = err["message"]
        if (err["type"]!="assistant" or err["error"]!="rate_limit" or err["is_api_error_message"] is not True
            or msg["model"]!="<synthetic>" or not _unused(msg["usage"])
            or msg["content"] != [{"type":"text","text":end["result"]}]
            or not re.fullmatch(r"API Error: Request rejected \(429\) · Upstream rate limit exceeded, please retry later",end["result"])
            or any(e["api_error_status"]!=429 or e["api_error_type"]!="rate_limit_error" for e in (err,end))
            or end["type"]!="result" or end["subtype"]!="success" or end["is_error"] is not True
            or end["terminal_reason"]!="api_error" or end["queued_turn_count"]!=0 or end["num_turns"]!=1
            or not _unused(end["usage"]) or not _zero(end["total_cost_usd"]) or end["modelUsage"]!={}
            or end.get("model_usage_since_last_result") or end.get("structured_output")):
            return None
        stamp = datetime.fromisoformat(end["written_at"])
        if stamp.utcoffset() is None:
            return None
        delay = max(60000, *(r["retry_delay_ms"] for r in retries))
        for e in events:
            if "retry_after" in e or "retry_after_ms" in e:
                delay=max(delay,int(e.get("retry_after",0))*1000,int(e.get("retry_after_ms",0)))
        until=stamp.astimezone(UTC)+timedelta(milliseconds=delay)
        return dict(kind="rate_limit",session_id=sid,stream_sha256=sha256(raw).hexdigest(),
                    retry_after=until.isoformat())
    except (ValueError, TypeError, AttributeError, KeyError, IndexError, OverflowError):
        return None


def upstream_diagnostic(raw, cli, runtime_version):
    """Observation only. A terminal CLI error says nothing about upstream execution."""
    try:
        if not raw.endswith(b"\n"):
            return None
        events = [json.loads(line) for line in raw.splitlines()]
        err, end = events[-2:]
        sid = end["session_id"]
        if not sid or any(e["session_id"] != sid for e in events):
            return None
        init, *retries = [e for e in events[:-2] if not (
            e["type"] == "system" and e.get("subtype") == "ui_invalidate")]
        if (init["type"] != "system" or init["subtype"] != "init" or init["model"] != cli.model
                or init["claude_code_version"] != runtime_version.removesuffix(" (Claude Code)")
                or any(e["type"] != "system" or e["subtype"] != "api_retry" for e in retries)
                or err["type"] != "assistant" or err["is_api_error_message"] is not True
                or err["message"]["model"] != "<synthetic>"
                or end["type"] != "result" or end["is_error"] is not True
                or end["terminal_reason"] != "api_error"
                or any(e["api_error_status"] != 502 or e["api_error_type"] != "upstream_error"
                       for e in (err, end))):
            return None
        return dict(client_terminal="api_error", http_status=502, upstream_generation="unknown",
                    retry_allowed=False, next_action="reconcile_only", cli_retry_events=len(retries),
                    stream_sha256=sha256(raw).hexdigest())
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
        return None
