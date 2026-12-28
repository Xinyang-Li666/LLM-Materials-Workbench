"""Bounded, single-candidate Gemini SSE. Never reconnect or accept partial text."""
import json
import re
import time


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON field")
    return result


def decode(response, model, metrics, started):
    if response.getheader("Content-Type", "").split(";")[0].strip().lower() != "text/event-stream":
        raise ValueError("content type")
    text, lines = [], []
    call = None
    finished = done = False
    remaining = 2_000_000
    while True:
        line = response.readline(remaining + 1)
        elapsed = int((time.monotonic() - started) * 1000)
        if elapsed > 600_000:
            raise TimeoutError()
        if not line:
            if lines or not finished or not text or getattr(response, "length", None) not in (None, 0):
                raise ValueError("incomplete")
            break
        remaining -= len(line)
        if remaining < 0 or not line.endswith(b"\n"):
            raise ValueError("size or framing")
        line = line.decode("utf-8").removesuffix("\n").removesuffix("\r")
        if line.startswith(":"):
            continue
        if line.startswith("data:"):
            lines.append(line[5:].removeprefix(" "))
            continue
        if line:
            raise ValueError("unexpected SSE field")
        if not lines:
            continue
        data = "\n".join(lines)
        lines.clear()
        if done:
            raise ValueError("after done")
        if data.strip() == "[DONE]" and finished:
            done = True
            continue
        if finished:
            raise ValueError("after stop")
        metrics.setdefault("first_chunk_ms", elapsed)
        metrics.update(last_chunk_ms=elapsed, chunks=metrics["chunks"]+1)
        block = json.loads(data, object_pairs_hook=unique)
        if ("error" in block or block["modelVersion"] != model
                or not re.fullmatch(r"[A-Za-z0-9_.:-]{4,256}", block["responseId"])
                or call is not None and call != block["responseId"]):
            raise ValueError("identity")
        call = block["responseId"]
        candidate, = block["candidates"]
        if (candidate.get("index", 0) != 0 or candidate.get("finishReason") not in (None,"STOP")
                or candidate.get("content",{}).get("role","model") != "model"):
            raise ValueError("candidate")
        finished = candidate.get("finishReason") == "STOP"
        parts = candidate.get("content",{}).get("parts", [])
        if not isinstance(parts, list) or not parts and not finished:
            raise ValueError("parts")
        for part in parts:
            if (set(part) - {"text","thought","thoughtSignature"} or not isinstance(part["text"],str)
                    or not isinstance(part.get("thought",False),bool)):
                raise ValueError("non-text")
            if not part.get("thought"):
                if candidate["content"].get("role") != "model":
                    raise ValueError("role")
                text.append(part["text"])
    answer = "".join(text)
    obj = json.loads(answer, object_pairs_hook=unique)
    if not isinstance(obj,dict) or set(obj) != {"proposal","dispatch_id","input_hash"}:
        raise ValueError("proposal")
    return dict(responseId=call, modelVersion=model, candidates=[dict(finishReason="STOP",
                content=dict(role="model", parts=[dict(text=answer)]))])
