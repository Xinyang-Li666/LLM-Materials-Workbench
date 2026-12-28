"""Bind an encrypted Codex NEW_TASK to its native parent spawn, without decrypting it."""
import json
from datetime import datetime
from hashlib import sha256


def task_name(dispatch_id):
    # A stable, public 192-bit tag survives prompt encryption.
    return "wf_" + dispatch_id[:48]


def _require(ok):
    if not ok:
        raise ValueError("WORKFLOW_ROUND_DISPATCH_MISMATCH")


def _digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def _parent_events(path, parent):
    with path.open(encoding="utf-8") as stream:
        first = json.loads(next(stream))
        _require(first["type"] == "session_meta" and first["payload"]["id"] == parent)
        for line in stream:
            if not line.endswith("\n"):
                break
            if any(token in line for token in ('"followup_task"', '"spawn_agent"', '"SubAgentActivity"',
                                               '"function_call_output"', '"role"')):
                event = json.loads(line)
                if event["type"] in ("response_item", "event_msg"):
                    yield event


def _envelope(native, envelopes):
    _require(len(envelopes) == 1)
    msg = envelopes[0]
    agent = native["agent_path"]
    sender, _, name = agent.rpartition("/")
    parts = msg["content"]
    header = f"Message Type: NEW_TASK\nTask name: {agent}\nSender: {sender}\nPayload:\n"
    _require(sender == "/root" and msg.get("author") == sender and msg.get("recipient") == agent
             and msg.get("internal_chat_message_metadata_passthrough", {}).get("turn_id") == native["turn"]
             and len(parts) == 2 and parts[0].get("text") == header
             and parts[1].get("type") == "encrypted_content" and parts[1].get("encrypted_content"))
    ciphertext = parts[1]["encrypted_content"]
    return agent, name, ciphertext


def verify_followup(path, parent, old, native, envelopes, info):
    agent, name, cipher = _envelope(native, envelopes)
    _require(name == task_name(info["dispatch_id"]) and old.get("status") == "stopped"
             and all(old[k] == native[k] for k in ("child", "agent_path", "model", "effort")))
    call = interaction = returned = None
    for event in _parent_events(path, parent):
        p = event["payload"]
        meta = p.get("internal_chat_message_metadata_passthrough") or {}
        if p.get("type") == "function_call" and p.get("namespace") == "collaboration" and p.get("name") == "followup_task":
            args = json.loads(p["arguments"])
            if args.get("target") not in (name, agent, native["child"]):
                continue
            _require(not call and args.get("message") == cipher and p.get("status") == "completed"
                     and p.get("call_id") and meta.get("turn_id")
                     and datetime.fromisoformat(old["observed_at"]) <= datetime.fromisoformat(event["timestamp"])
                     <= datetime.fromisoformat(native["observed_at"]))
            call = (p["call_id"], meta["turn_id"])
        elif call and p.get("type") == "item_completed" and (p.get("item") or {}).get("id") == call[0]:
            item = p["item"]
            _require(not interaction and p.get("thread_id") == parent and p.get("turn_id") == call[1]
                     and item.get("type") == "SubAgentActivity" and item.get("kind") == "interacted"
                     and item.get("agent_thread_id") == native["child"] and item.get("agent_path") == agent)
            interaction = True
        elif call and p.get("type") == "function_call_output" and p.get("call_id") == call[0]:
            _require(not returned and interaction and meta.get("turn_id") == call[1] and p.get("output") == "")
            returned = True
    _require(returned)
    return dict(method="native_followup", dispatch_id=info["dispatch_id"], followup_call_id=call[0],
                parent_turn=call[1], envelope_sha256=_digest(cipher), interrupted_turn=old["turn"],
                interrupted_at=old["observed_at"], body_sha256=_digest(native["body"]))


def verify_spawn(path, parent, native, envelopes, info):
    """Return provenance and, only for a legacy completed call, a user challenge."""
    agent, name, ciphertext = _envelope(native, envelopes)
    expected = task_name(info["dispatch_id"])
    _require(not name.startswith("wf_") or name == expected)
    proof = challenge = None
    started = returned = False
    for event in _parent_events(path, parent):
        p = event["payload"]
        meta = p.get("internal_chat_message_metadata_passthrough") or {}
        if event["type"] == "event_msg":
            item = p.get("item") or {}
            if (p.get("type") == "item_completed" and item.get("type") == "SubAgentActivity"
                    and item.get("kind") == "started" and item.get("agent_thread_id") == native["child"]):
                _require(proof and not started and p.get("thread_id") == parent
                         and p.get("turn_id") == proof["parent_turn"] and item.get("id") == proof["spawn_call_id"]
                         and item.get("agent_path") == agent and item.get("model") == native["model"]
                         and item.get("reasoning_effort") == native["effort"])
                started = True
            continue
        if (p.get("type") == "function_call" and p.get("namespace") == "collaboration"
                and p.get("name") == "spawn_agent" and p.get("status") == "completed"):
            args = json.loads(p["arguments"])
            if args.get("task_name") != name:
                continue
            _require(not proof and p.get("call_id") and meta.get("turn_id") and args.get("message") == ciphertext)
            proof = dict(spawn_call_id=p["call_id"], parent_turn=meta["turn_id"],
                         envelope_sha256=_digest(ciphertext), dispatch_id=info["dispatch_id"],
                         method="native_task_name" if name == expected else "legacy_spawn")
        elif proof and p.get("type") == "function_call_output" and p.get("call_id") == proof["spawn_call_id"]:
            _require(not returned and meta.get("turn_id") == proof["parent_turn"]
                     and json.loads(p["output"]).get("task_name") == agent)
            returned = True
            if name != expected:
                _require("body" in native)
                proof["body_sha256"] = _digest(native["body"])
                fingerprint = _digest(json.dumps([proof, parent, native["child"], native["turn"],
                                                   native["native_call_id"]], sort_keys=True))
                challenge = f"确认回收并登记 {info['round_id']} {info['seat']} {fingerprint}"
        elif challenge and started and returned and p.get("role") == "user" and p.get("id"):
            content = p.get("content") or []
            if (meta.get("turn_id") and meta.get("content_item_metadata") == [{"provenance": {"type": "user"}}]
                    and len(content) == 1 and content[0].get("type") == "input_text"
                    and content[0].get("text", "").strip() == challenge
                    and datetime.fromisoformat(event["timestamp"]) > datetime.fromisoformat(native["observed_at"])):
                proof.update(method="user_verified_spawn", user_message_id=p["id"],
                             user_turn=meta["turn_id"], confirmed_at=event["timestamp"], confirmation=challenge)
                challenge = None
    _require(proof and started and returned)
    return proof, challenge
