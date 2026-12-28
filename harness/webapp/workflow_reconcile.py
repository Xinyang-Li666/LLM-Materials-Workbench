"""Local metadata only. Never supply this checklist as proof or authorization."""
from datetime import datetime, timezone
import re


def checklist(info, event, *, model, local_digest, kind):
    seat = info["seat"]
    if (seat not in ("peer-2", "peer-3") or event["stage"] != seat
            or any(event[k] != info[k] for k in ("dispatch_id", "round_id", "binding_revision",
                                                 "input_hash", "evidence_hash"))
            or event["requested_model"] != model
            or event["status"] not in ("accepted", "reconciling", "running", "stopped")):
        raise ValueError("WORKFLOW_RECONCILE_SCOPE_MISMATCH")
    diag = event.get("diagnostic", {}) if seat == "peer-2" else {}
    digests = [info["dispatch_id"], info["input_hash"], info["evidence_hash"], local_digest]
    if "stream_sha256" in diag:
        digests.append(diag["stream_sha256"])
    if any(not isinstance(v, str) or not re.fullmatch("[0-9a-f]{64}", v) for v in digests):
        raise ValueError("WORKFLOW_RECONCILE_DIGEST_INVALID")
    stamp = datetime.fromisoformat(event["observed_at"])
    if not stamp.tzinfo:
        raise ValueError("WORKFLOW_RECONCILE_TIME_INVALID")
    accepted = event["status"] == "accepted"
    return dict(seat=seat, round_id=info["round_id"], binding_revision=info["binding_revision"],
                dispatch_id=info["dispatch_id"], input_hash=info["input_hash"],
                evidence_hash=info["evidence_hash"], model=model,
                observed_utc=stamp.astimezone(timezone.utc).isoformat(),
                local_digest_kind=kind, local_digest=local_digest,
                stream_sha256=diag.get("stream_sha256"), cli_retry_events=diag.get("cli_retry_events"),
                local_status=event["status"], retry_allowed=False, proof_verified=False,
                next_action="use_existing_delivery" if accepted else "reconcile_only",
                required=[] if accepted else [
                    "中继可验证的请求号及与原输入的唯一关联，本地摘要不等于 HTTP 正文摘要",
                    "全部尝试及内部重试的终态、是否仍在途、是否生成、是否可取回和计费情况",
                    "优先找回唯一原响应，核验原生调用号、模型、派发号和输入摘要",
                    "无在途且无可恢复结果后，另核用户分席授权、费用、预算和期限"
                ])
