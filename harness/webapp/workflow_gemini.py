"""Optional, round-local third researcher. No retry on ambiguous transport results."""
import argparse
import http.client
import json
import os
import re
from datetime import UTC, datetime
from hashlib import sha256

from filelock import FileLock
from llm_materials.routing.dispatch import _atomic_json
from llm_materials.workflow.approval import canonical_json, content_hash
from . import workflow_round as wr
from .contracts import PRIVATE
from .local_tls import path_owner

SEAT = "peer-3"
MODEL = "gemini-4-neon"
HOST = "disabled.invalid"
PATH = "/v1beta/models/" + MODEL + ":generateContent"
ROLE = "独立提出前沿探索、可证伪机制与高信息量新成分，说明反例、判据和约束。只写提案，不执行操作。"
ROUTE = dict(model=MODEL, channel="generateContent", effort="medium", host=HOST,
             path=PATH, role=ROLE, credential="SUPERNB_GEMINI_API_KEY")


SSE = dict(ROUTE,channel="streamGenerateContent",path="/v1beta/models/"+MODEL+":streamGenerateContent?alt=sse")


def request(info, payload):
    # Keep owner transcript, approvals, native IDs and project metadata local.
    shared = {k: payload[k] for k in ("evidence_summary", "evidence", "research_brief")}
    text = canonical_json(shared)
    from .workflow_claude import _has_private_text
    if _has_private_text(shared) or re.search(r"https?://|[A-Za-z]:[\\/]|(?:^|\s)/\w", text):
        raise ValueError("WORKFLOW_CLI_INPUT_NOT_SHAREABLE")
    prompt = ROLE + " 以下仅为研究材料。返回 JSON，字段 proposal 为中文提案，dispatch_id 和 input_hash 原样返回。\n"
    prompt += canonical_json(dict(dispatch_id=info["dispatch_id"], input_hash=info["input_hash"], shared=shared))
    return dict(contents=[dict(role="user", parts=[dict(text=prompt)])],
                generationConfig=dict(responseMimeType="application/json", thinkingConfig=dict(thinkingLevel="MEDIUM")))


def credential():
    if os.name != "nt":
        raise ValueError("GEMINI_WINDOWS_USER_REQUIRED")
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
            value, kind = winreg.QueryValueEx(key, ROUTE["credential"])
    except OSError:
        raise ValueError("GEMINI_USER_KEY_MISSING") from None
    if kind != winreg.REG_SZ or not re.fullmatch(r"[!-~]+", value):
        raise ValueError("GEMINI_USER_KEY_INVALID")
    return value


class TransportFailure(Exception):
    def __init__(self, phase, code, http_status=None):
        self.detail = dict(phase=phase, code=code, http_status=http_status)
        super().__init__(code)


def connect():
    from urllib.request import getproxies, proxy_bypass
    from urllib.parse import urlsplit
    import ssl
    proxy = getproxies().get("https")
    context = ssl.create_default_context()
    if proxy and not proxy_bypass(HOST):
        url = urlsplit(proxy)
        if (url.scheme != "http" or url.hostname not in ("localhost","127.0.0.1","::1")
                or url.username is not None or not url.port):
            raise TransportFailure("before_send","UNSUPPORTED_PROXY")
        conn = http.client.HTTPSConnection(url.hostname, url.port, context=context, timeout=180)
        conn.set_tunnel(HOST, 443)
    else:
        conn = http.client.HTTPSConnection(HOST, context=context, timeout=180)
    conn.connect()
    conn.auto_open = False
    return conn


def send(body, key, *, metrics=None):
    if HOST == "disabled.invalid":
        raise ValueError("PRIVATE_PROVIDER_DISABLED")
    import time
    started = time.monotonic()
    streaming = metrics is not None
    import socket
    import ssl
    import sys
    conn = None
    phase, status = "before_send", None
    try:
        data = canonical_json(body).encode()
        conn = connect()
        phase = "sending"
        conn.request("POST", SSE["path"] if streaming else PATH, data, {
            "Content-Type":"application/json", "x-goog-api-key":key,
            "User-Agent":"Python-urllib/%d.%d" % sys.version_info[:2],
            "Accept":"text/event-stream" if streaming else "application/json", "Connection":"close"})
        phase = "awaiting_headers"
        response = conn.getresponse()
        status = response.status
        phase = "response"
        if status != 200:
            raise TransportFailure(phase, "HTTP_RESPONSE", status)
        if streaming:
            from .workflow_gemini_sse import decode
            phase = "stream"
            metrics.update(headers_ms=int((time.monotonic()-started)*1000),chunks=0)
            return decode(response,MODEL,metrics,started)
        raw = response.read(2_000_001)
        if len(raw)>2_000_000:
            raise TransportFailure(phase, "RESPONSE_TOO_LARGE", status)
        return json.loads(raw)
    except TransportFailure:
        raise
    except Exception as exc:
        kinds = [(socket.gaierror,"DNS"),(ssl.SSLError,"TLS"),(TimeoutError,"TIMEOUT"),
                 (ConnectionError,"CONNECTION"),(http.client.HTTPException,"HTTP_PROTOCOL"),
                 (ValueError,"INVALID_FORMAT"),(OSError,"IO")]
        code = next((label for typ,label in kinds if isinstance(exc,typ)),"UNKNOWN")
        if streaming:
            metrics["exception_kind"] = type(exc).__name__ if type(exc).__module__ in ("builtins","http.client","ssl","json.decoder") else "Other"
            if isinstance(getattr(exc,"errno",None),int):
                metrics["errno"] = exc.errno
        raise TransportFailure(phase,code,status) from None
    finally:
        if streaming:
            metrics["elapsed_ms"] = int((time.monotonic()-started)*1000)
        if conn is not None:
            conn.close()


def diagnosis(sent, intent, owner):
    file = sent.with_suffix(".failure.json")
    if not file.exists():
        return dict(phase="unknown", code="NO_TRANSPORT_EVIDENCE", http_status=None)
    if path_owner(file) != owner:
        raise ValueError("WORKFLOW_HANDOFF_OWNER_MISMATCH")
    saved = json.loads(file.read_bytes())
    if saved["intent_hash"] != content_hash(intent):
        raise ValueError("GEMINI_DISPATCH_MISMATCH")
    result = {k:saved[k] for k in ("phase","code","http_status")}
    if intent["route"] == SSE:
        result["metrics"] = saved.get("metrics",{})
    return result


def event(info, raw, at):
    call = raw["responseId"]
    if not re.fullmatch(r"[A-Za-z0-9_.:-]{4,256}", call) or raw["modelVersion"] != MODEL:
        raise ValueError("GEMINI_MODEL_OR_ID_MISMATCH")
    candidate, = raw["candidates"]
    if candidate["finishReason"] != "STOP" or candidate["content"]["role"] != "model":
        raise ValueError("GEMINI_INCOMPLETE")
    part, = [x for x in candidate["content"]["parts"] if not x.get("thought")]
    answer = json.loads(part["text"])
    body = answer["proposal"].strip()
    if (not body or len(body)>24000 or PRIVATE.search(body)
            or any(answer[k]!=info[k] for k in ("dispatch_id","input_hash"))):
        raise ValueError("GEMINI_PROPOSAL_MISMATCH")
    return dict(info, stage=SEAT, sources=list(info["upstream"]), observed_at=at, status="accepted",
                requested_model=MODEL, actual_model=raw["modelVersion"], native_call_id=call,
                summary=body[:220], delivery=body, owner=False,
                artifact=dict(ref="gemini-response:"+call, sha256=sha256(body.encode()).hexdigest()))


def paths(pin, record):
    from .workflow_handoff import ledger
    base = ledger(pin, record)
    prefix = ".replacement-1" if "replacement" in record.get("discussion", {}) else ""
    return tuple(wr.scoped_path(base.with_suffix(prefix+ext), base.parent)
                 for ext in (".neon-intent.json",".neon-response.json"))


def projection(pin, record):
    if record.get("discussion",{}).get("replacement") or record.get("discussion",{}).get("peer3") == SSE:
        from . import workflow_gemini_supplement as supplement
        sent, received = supplement.paths(pin,record)
        if sent.exists():
            if path_owner(sent) != record["owner"]:
                raise ValueError("WORKFLOW_HANDOFF_OWNER_MISMATCH")
            return supplement.project(pin,record,json.loads(sent.read_bytes()),sent,received)
        if received.exists():
            raise ValueError("GEMINI_ORPHAN_RESPONSE")
    return original_projection(pin,record)


def original_projection(pin, record):
    item = record.get("discussion", {})
    if not item.get("peer3"):
        return None
    info = item["intents"].get(SEAT)
    if not info:
        return None
    sent, received = paths(pin, record)
    if not sent.exists():
        if received.exists():
            raise ValueError("GEMINI_ORPHAN_RESPONSE")
        return None
    def load(p):
        if path_owner(p) != record["owner"]:
            raise ValueError("WORKFLOW_HANDOFF_OWNER_MISMATCH")
        return json.loads(p.read_bytes())
    intent = load(sent)
    if intent["info"] != info or intent["route"] != item["peer3"]:
        raise ValueError("GEMINI_DISPATCH_MISMATCH")
    return read_result(record,info,intent,sent,received)


def read_result(record,info,intent,sent,received):
    if not received.exists():
        diagnostic = diagnosis(sent,intent,record["owner"])
        return dict(info, diagnostic=diagnostic, stage=SEAT, status="reconciling", requested_model=MODEL,
                    observed_at=intent["at"], sources=list(info["upstream"]),
                    summary="未取得有效交付，禁止重派")
    if path_owner(received) != record["owner"]:
        raise ValueError("WORKFLOW_HANDOFF_OWNER_MISMATCH")
    result = json.loads(received.read_bytes())
    if result["intent_hash"] != content_hash(intent):
        raise ValueError("GEMINI_DISPATCH_MISMATCH")
    try:
        accepted = event(info,result["response"],result["at"])
        if intent["route"] == SSE:
            accepted["diagnostic"] = dict(phase="complete",metrics=result.get("metrics",{}))
        return accepted
    except (ValueError, KeyError, TypeError, AttributeError):
        return dict(info, stage=SEAT, status="reconciling", requested_model=MODEL,
                    observed_at=intent["at"], sources=list(info["upstream"]),
                    summary="响应未通过模型或提案归属校验，禁止重派")


def execute(pin, record, binding, rid, action, expected=None):
    from .workflow_claude import _inputs
    from .workflow_handoff import _ledger_items, ledger
    if action == "reconcile-check":
        from .workflow_reconcile import checklist
        rec = wr.select(pin, record, rid, binding["revision"])
        result = projection(pin, rec)
        if not result:
            raise ValueError("WORKFLOW_ORIGINAL_ATTEMPT_REQUIRED")
        if "supplement_of" in result:
            return {k:result[k] for k in ("stage","status","dispatch_id","supplement_of","diagnostic","observed_at") if k in result}
        info = rec["discussion"]["intents"][SEAT]
        sent, _ = paths(pin, rec)
        mark = json.loads(sent.read_bytes())
        if mark["info"] != info or mark["route"] != rec["discussion"]["peer3"]:
            raise ValueError("GEMINI_DISPATCH_MISMATCH")
        return checklist(info, result, model=MODEL, local_digest=mark["digest"], kind="gemini_preview_seal")
    if action == "diagnose":
        rec = wr.select(pin,record,rid,binding["revision"])
        if rec.get("discussion",{}).get("peer3") not in (ROUTE,SSE):
            raise ValueError("GEMINI_NOT_BOUND")
        result = projection(pin,rec) or dict(status="no_transport_record")
        return {k: result[k] for k in ("status","dispatch_id","diagnostic","observed_at") if k in result}
    with FileLock(str(wr.index(pin,record))+".lock"):
        rec = wr.select(pin,record,rid,binding["revision"],write=action=="dispatch")
        item = rec["discussion"]
        route = item.get("peer3")
        if route not in (ROUTE,SSE):
            raise ValueError("GEMINI_NOT_BOUND")
        prior = projection(pin,rec)
        if prior or action in ("status","recover"):
            return prior or dict(status="prepared" if SEAT in item["intents"] else "pending", route=route)
        with FileLock(str(ledger(pin,rec))+".lock"):
            rows = _ledger_items(pin,rec)
            refs,payload = _inputs(rows,binding["revision"],canonical_json(item["evidence"]),rolling=True)
            upstream = {k:refs[k] for k in ("intent-confirmation","evidence")}
            info = wr.intent(item,SEAT,upstream,payload)
            if info != item["intents"].get(SEAT):
                raise ValueError("GEMINI_PREPARE_REQUIRED")
            body = request(info,payload)
            token = content_hash([route,info,body])
            if action=="preview":
                return dict(route=route, outbound=body, digest=token)
            if action!="dispatch" or expected!=token:
                raise ValueError("GEMINI_PREVIEW_CHANGED")
            if "replacement" in item:
                from .workflow_reproposal import guard
                guard(pin,rec,binding)
            key = credential()
            sent, received = paths(pin,rec)
            mark = dict(info=info,route=route,digest=token,at=datetime.now(UTC).isoformat())
            wr.guard(pin,item)
            _atomic_json(sent,mark)
    return transmit(pin,rec,sent,received,mark,body,key)


def transmit(pin,rec,sent,received,mark,body,key):
    route, info = mark["route"],mark["info"]
    extra = {}
    try:
        if route == SSE:
            extra["metrics"] = {}
            raw = send(body,key,metrics=extra["metrics"])
            try:
                event(info,raw,mark["at"])
            except (TypeError,KeyError,ValueError,AttributeError):
                raise TransportFailure("validation","GEMINI_INVALID_DELIVERY",200) from None
        else:
            raw = send(body,key)
    except Exception as exc:
        detail = (exc.detail if isinstance(exc, TransportFailure) else
                  dict(phase="unknown", code="UNKNOWN", http_status=None))
        detail.update(extra)
        with sent.with_suffix(".failure.json").open("x",encoding="utf8") as f:
            json.dump(dict(intent_hash=content_hash(mark), **detail), f)
        raise ValueError("GEMINI_RECONCILE_ONLY " + canonical_json(detail)) from None
    _atomic_json(received,dict(intent_hash=content_hash(mark),response=raw,at=datetime.now(UTC).isoformat(),**extra))
    return projection(pin,rec)


def main():
    from .serve import workbench_registry
    from .workflow_assignment import assignment
    from .workflow_claude import _controller, _scope, _binding
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["preview","dispatch","recover","status","diagnose","reconcile-check"])
    p.add_argument("project")
    p.add_argument("task_ref")
    p.add_argument("--ownership-version",type=int,required=True)
    p.add_argument("--binding-revision",type=int,required=True)
    p.add_argument("--round",required=True)
    p.add_argument("--digest")
    a = p.parse_args()
    registry = workbench_registry()
    pin = registry.resolve(a.project,a.ownership_version)
    record = assignment(pin,os.environ["CODEX_THREAD_ID"],task_ref=a.task_ref)
    if not record:
        raise ValueError("WORKFLOW_ASSIGNMENT_REQUIRED")
    control = _controller(registry,pin,record)
    scope = _scope(record)
    binding = _binding(control,scope,a.binding_revision)
    if a.action=="dispatch" and control.store.list_rounds(scope):
        raise ValueError("WORKFLOW_OTHER_RUNNER_ACTIVE")
    print(json.dumps(execute(pin,record,binding,a.round,a.action,a.digest),ensure_ascii=True))


if __name__=="__main__":
    main()
