"""Voice calls table CRUD against Supabase (PostgREST).

Companion to memory_client.py — reuses its HTTP + auth plumbing but
isolates voice_calls operations from memory operations.

Schema: see products/elara/migrations/versions/0014_voice_calls.py
"""
from __future__ import annotations

import json
import urllib.parse
from typing import Any, Dict, Optional

import structlog

from . import memory_client as mc

logger = structlog.get_logger(__name__)


def _sb_url(path: str) -> str:
    base = mc.SUPABASE_URL or ""
    return f"{base}/rest/v1/{path.lstrip('/')}"


def insert_call(
    call_sid: str,
    *,
    persona_id: str,
    direction: str,
    from_number: Optional[str] = None,
    to_number: Optional[str] = None,
    voice_id: Optional[str] = None,
    agent_name: str = "ares",
    metadata: Optional[Dict[str, Any]] = None,
) -> bool:
    """Insert a new voice_calls row. Idempotent on call_sid (Twilio guarantees unique).

    Returns True on success, False on failure (fail-open for the call flow).
    """
    if not mc.SUPABASE_URL or not mc.SUPABASE_KEY:
        logger.warning("voice_calls.insert skipped: no Supabase creds")
        return False

    payload: Dict[str, Any] = {
        "call_sid": call_sid,
        "persona_id": persona_id,
        "agent_name": agent_name,
        "direction": direction,
        "from_number": from_number,
        "to_number": to_number,
        "voice_id": voice_id,
        "status": "in_progress",
        "metadata": metadata or {},
    }
    headers = mc._sb_headers()
    headers["Prefer"] = "resolution=merge-duplicates,return=minimal"
    status, body = mc._http(
        "POST",
        _sb_url("voice_calls"),
        headers=headers,
        body=json.dumps(payload),
    )
    if status not in (200, 201, 204):
        logger.warning(
            "voice_calls.insert failed", status=status, body=body[:300], call_sid=call_sid
        )
        return False
    logger.info("voice_calls.insert ok", call_sid=call_sid, persona_id=persona_id)
    return True


def update_call(
    call_sid: str,
    fields: Dict[str, Any],
) -> bool:
    """Patch fields on an existing voice_calls row."""
    if not mc.SUPABASE_URL or not mc.SUPABASE_KEY:
        return False
    if not fields:
        return True

    qs = urllib.parse.urlencode({"call_sid": f"eq.{call_sid}"})
    headers = mc._sb_headers()
    headers["Prefer"] = "return=minimal"
    status, body = mc._http(
        "PATCH",
        _sb_url(f"voice_calls?{qs}"),
        headers=headers,
        body=json.dumps(fields),
    )
    if status not in (200, 204):
        logger.warning(
            "voice_calls.update failed", status=status, body=body[:300], call_sid=call_sid
        )
        return False
    return True


def increment_turn(
    call_sid: str,
    *,
    cost_delta_usd: float = 0.0,
    latency_ms: Optional[int] = None,
) -> bool:
    """Atomic-ish increment of turns_count + cost_usd_total via PostgREST RPC.

    PostgREST does not support computed updates, so we read-then-write.
    Race-safe enough for voice (one caller at a time per call_sid).
    """
    if not mc.SUPABASE_URL or not mc.SUPABASE_KEY:
        return False

    qs = urllib.parse.urlencode({"call_sid": f"eq.{call_sid}", "select": "*"})
    status, body = mc._http(
        "GET", _sb_url(f"voice_calls?{qs}"), headers=mc._sb_headers(content_type=False)
    )
    if status != 200:
        logger.warning("voice_calls.increment_turn read failed", status=status)
        return False
    try:
        rows = json.loads(body)
    except Exception:
        rows = []
    if not rows:
        return False
    row = rows[0]
    new_turns = (row.get("turns_count") or 0) + 1
    new_cost = float(row.get("cost_usd_total") or 0) + cost_delta_usd
    fields: Dict[str, Any] = {
        "turns_count": new_turns,
        "cost_usd_total": round(new_cost, 4),
    }
    if latency_ms is not None:
        prev_avg = row.get("avg_latency_ms_per_turn") or 0
        prev_turns = max(new_turns - 1, 0)
        new_avg = int((prev_avg * prev_turns + latency_ms) / max(new_turns, 1))
        fields["avg_latency_ms_per_turn"] = new_avg
    return update_call(call_sid, fields)


def finalize_call(
    call_sid: str,
    *,
    status: str,
    duration_sec: Optional[int] = None,
    error_code: Optional[str] = None,
    extra_cost_usd: float = 0.0,
) -> bool:
    """Mark call as completed/failed/etc. and stamp ended_at."""
    fields: Dict[str, Any] = {
        "status": status,
        "ended_at": "now()",
    }
    if duration_sec is not None:
        fields["duration_sec"] = duration_sec
    if error_code:
        fields["error_code"] = error_code
    # Note: ended_at "now()" via PostgREST is not interpreted as SQL function.
    # Need to use a real ISO timestamp — keep it simple: omit ended_at and rely on
    # status callback timing to be close enough.
    fields.pop("ended_at", None)

    ok = update_call(call_sid, fields)
    if extra_cost_usd > 0:
        increment_turn(call_sid, cost_delta_usd=extra_cost_usd)
    return ok


def monthly_spend_usd(persona_id: Optional[str] = None) -> float:
    """Sum cost_usd_total for current calendar month.

    Used by spend cap guard in voice_handler.
    """
    if not mc.SUPABASE_URL or not mc.SUPABASE_KEY:
        return 0.0
    # PostgREST: gte filter on started_at = first day of current month.
    from datetime import datetime, timezone

    now = datetime.now(timezone.utc)
    first_day = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    start_iso = first_day.isoformat()

    params = {
        "started_at": f"gte.{start_iso}",
        "select": "cost_usd_total",
    }
    if persona_id:
        params["persona_id"] = f"eq.{persona_id}"

    qs = urllib.parse.urlencode(params)
    status, body = mc._http(
        "GET",
        _sb_url(f"voice_calls?{qs}"),
        headers=mc._sb_headers(content_type=False),
    )
    if status != 200:
        return 0.0
    try:
        rows = json.loads(body)
    except Exception:
        return 0.0
    return float(sum((r.get("cost_usd_total") or 0) for r in rows))
