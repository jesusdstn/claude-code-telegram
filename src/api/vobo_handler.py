"""VoBo workflow handler (S16) — endpoints + Telegram message helpers.

Flow:
1. Agente/loop externo curl POST /vobo/propose con Bearer auth.
2. Inserta row a nektool_pending_vobo (decision='pending').
3. Manda mensaje Telegram a TELEGRAM_CHAT_ID (Jesus) con InlineKeyboard:
   [✅ Aprobar] [❌ Rechazar] [📋 Ver detalle]
4. Retorna {pending_id, telegram_message_id} al caller.

Callback handler (en orchestrator.py): cuando Jesus tap botón,
parsea callback_data "vobo:approve:ID" / "vobo:reject:ID", actualiza row,
si approved dispara action_executor.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Optional

import structlog
from fastapi import FastAPI, Header, HTTPException, Request

from ..config.settings import Settings

logger = structlog.get_logger()


# ──────────────────────────────────────────────────────────────────────────────
# DB helpers (Supabase REST)
# ──────────────────────────────────────────────────────────────────────────────


def _sb_headers(settings: Settings) -> dict[str, str]:
    key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "").strip()
    return {
        "apikey": key,
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }


def _sb_url() -> str:
    return os.environ.get("SUPABASE_URL", "").rstrip("/")


def _http(method: str, url: str, headers: dict[str, str],
          data: bytes | None = None, timeout: int = 15) -> tuple[int, str]:
    req = urllib.request.Request(url, method=method, headers=headers, data=data)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="replace")
    except urllib.error.URLError as e:
        return 0, str(e)


def insert_pending_vobo(settings: Settings, agent: str, action_type: str,
                        payload: dict[str, Any], notes: str = "",
                        chat_id: Optional[str] = None) -> Optional[int]:
    """Inserta row pending. Retorna id, o None si falla."""
    url = f"{_sb_url()}/rest/v1/nektool_pending_vobo"
    headers = _sb_headers(settings)
    headers["Prefer"] = "return=representation"

    body = {
        "agent": agent,
        "action_type": action_type,
        "payload": payload,
        "notes": notes,
        "telegram_chat_id": chat_id,
    }
    status, resp = _http("POST", url, headers, json.dumps(body).encode())
    if status not in (200, 201):
        logger.error("vobo.insert_pending failed", status=status, resp=resp[:300])
        return None
    rows = json.loads(resp)
    return rows[0]["id"] if rows else None


def update_pending_vobo_message(settings: Settings, pending_id: int,
                                message_id: str) -> bool:
    """Actualiza telegram_message_id post-send."""
    url = f"{_sb_url()}/rest/v1/nektool_pending_vobo?id=eq.{pending_id}"
    headers = _sb_headers(settings)
    body = {"telegram_message_id": message_id}
    status, _ = _http("PATCH", url, headers, json.dumps(body).encode())
    return status in (200, 204)


# ──────────────────────────────────────────────────────────────────────────────
# Telegram message helpers
# ──────────────────────────────────────────────────────────────────────────────


def _format_payload_preview(payload: dict[str, Any], max_chars: int = 400) -> str:
    """Render payload as a compact preview for Telegram."""
    lines = []
    for k, v in payload.items():
        sval = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
        sval = sval.replace("\n", " ").strip()
        if len(sval) > 150:
            sval = sval[:147] + "..."
        lines.append(f"· *{k}*: {sval}")
    text = "\n".join(lines)
    if len(text) > max_chars:
        text = text[:max_chars - 20] + "\n[...]"
    return text


def send_vobo_telegram(bot_token: str, chat_id: str, pending_id: int,
                       agent: str, action_type: str, payload: dict[str, Any],
                       notes: str = "") -> Optional[str]:
    """Envía mensaje Telegram con InlineKeyboard. Retorna message_id o None."""
    preview = _format_payload_preview(payload)
    text = (
        f"🔔 *VoBo solicitado*\n\n"
        f"Agente: `{agent}`\n"
        f"Acción: `{action_type}`\n"
        f"Pending #{pending_id}\n\n"
        f"{preview}"
    )
    if notes:
        text += f"\n\n_Justificación:_ {notes[:300]}"

    keyboard = {
        "inline_keyboard": [
            [
                {"text": "✅ Aprobar", "callback_data": f"vobo:approve:{pending_id}"},
                {"text": "❌ Rechazar", "callback_data": f"vobo:reject:{pending_id}"},
            ],
            [
                {"text": "📋 Ver detalle", "callback_data": f"vobo:detail:{pending_id}"},
            ],
        ]
    }

    body = {
        "chat_id": chat_id,
        "text": text[:4000],
        "parse_mode": "Markdown",
        "reply_markup": keyboard,
    }
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    status, resp = _http("POST", url, {"Content-Type": "application/json"},
                          json.dumps(body).encode())
    if status != 200:
        # Fallback plain text si Markdown falla
        body.pop("parse_mode", None)
        status, resp = _http("POST", url, {"Content-Type": "application/json"},
                              json.dumps(body).encode())
        if status != 200:
            logger.error("vobo.telegram send failed", status=status, resp=resp[:300])
            return None

    data = json.loads(resp)
    return str(data.get("result", {}).get("message_id", "")) or None


# ──────────────────────────────────────────────────────────────────────────────
# Route registration
# ──────────────────────────────────────────────────────────────────────────────


def register_vobo_routes(app: FastAPI, settings: Settings) -> None:
    """Attach /vobo/* routes to the FastAPI app."""

    @app.post("/vobo/propose")
    async def propose_vobo(
        request: Request,
        authorization: Optional[str] = Header(None),
    ) -> dict[str, Any]:
        """Propose an action that requires Jesus VoBo.

        Body JSON:
            agent: str       (e.g. "pulse-outreach")
            action_type: str (e.g. "send_email_resend")
            payload: dict    (params concretos)
            notes: str       (opcional, justificación)
            chat_id: str     (opcional, default TELEGRAM_CHAT_ID)

        Auth: Bearer WEBHOOK_API_SECRET.
        """
        # Auth
        expected_secret = settings.webhook_api_secret
        if not expected_secret:
            raise HTTPException(500, "WEBHOOK_API_SECRET not configured")

        if not authorization or not authorization.lower().startswith("bearer "):
            raise HTTPException(401, "Missing Bearer auth")
        token = authorization.split(" ", 1)[1].strip()
        if hasattr(expected_secret, "get_secret_value"):
            expected_secret = expected_secret.get_secret_value()
        if token != expected_secret:
            raise HTTPException(401, "Invalid Bearer token")

        # Parse
        try:
            body = await request.json()
        except Exception:
            raise HTTPException(400, "Invalid JSON body")

        agent = (body.get("agent") or "").strip()
        action_type = (body.get("action_type") or "").strip()
        payload = body.get("payload") or {}
        notes = (body.get("notes") or "").strip()
        chat_id = (body.get("chat_id") or os.environ.get("TELEGRAM_CHAT_ID", "")).strip()

        if not agent or not action_type:
            raise HTTPException(400, "agent and action_type are required")
        if not isinstance(payload, dict):
            raise HTTPException(400, "payload must be an object")
        if not chat_id:
            raise HTTPException(500, "no chat_id available")

        # Insert pending row
        pending_id = insert_pending_vobo(settings, agent, action_type,
                                          payload, notes, chat_id)
        if pending_id is None:
            raise HTTPException(500, "failed to insert pending row")

        # Send Telegram with inline keyboard
        tg_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
        if not tg_token:
            raise HTTPException(500, "TELEGRAM_BOT_TOKEN not set")

        message_id = send_vobo_telegram(tg_token, chat_id, pending_id,
                                         agent, action_type, payload, notes)
        if message_id:
            update_pending_vobo_message(settings, pending_id, message_id)

        logger.info("vobo.proposed", pending_id=pending_id, agent=agent,
                    action_type=action_type, message_id=message_id)

        return {
            "pending_id": pending_id,
            "telegram_message_id": message_id,
            "status": "pending",
            "expires_in_hours": 72,
        }

    @app.get("/vobo/pending")
    async def list_pending(
        authorization: Optional[str] = Header(None),
    ) -> dict[str, Any]:
        """List pending VoBo entries. Same auth as /vobo/propose."""
        expected_secret = settings.webhook_api_secret
        if hasattr(expected_secret, "get_secret_value"):
            expected_secret = expected_secret.get_secret_value()
        if not authorization or not authorization.lower().startswith("bearer "):
            raise HTTPException(401, "Missing Bearer auth")
        token = authorization.split(" ", 1)[1].strip()
        if token != expected_secret:
            raise HTTPException(401, "Invalid Bearer token")

        url = (f"{_sb_url()}/rest/v1/nektool_pending_vobo"
               "?decision=eq.pending&order=proposed_at.desc&limit=50")
        status, resp = _http("GET", url, _sb_headers(settings))
        if status != 200:
            raise HTTPException(500, f"DB query failed: {resp[:200]}")
        return {"pending": json.loads(resp)}
