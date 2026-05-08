"""T6.A · Voice handlers (Twilio inbound/outbound batch MVP).

Endpoints (all live under FastAPI app from server.py):

  POST /voice/inbound             Twilio webhook: call connect → TwiML <Say> + <Record>
  POST /voice/process             Twilio webhook: post-record → STT → memory → Claude → TTS
  POST /voice/status              Twilio webhook: call lifecycle status callback
  GET  /voice/audio/{key}.mp3     Serve cached MP3 for Twilio <Play>
  POST /voice/outbound            Programmatic trigger: initiate outbound call (Bearer auth)
  POST /voice/outbound_twiml/{call_sid}   Twilio fetches when callee answers

Design notes:
- Batch mode: ~3-5s latency per turn (Deepgram batch + Claude + ElevenLabs).
  Phase 3 will replace with Twilio Media Streams + realtime APIs.
- MP3 cache: in-memory dict with TTL. Survives single-machine Fly deploy.
  When we scale horizontally we need Supabase storage or Redis — tracked
  in ADR-018 follow-ups.
- Spend cap: hard-blocks new calls when monthly cost ≥ voice_spend_cap_usd_monthly.
- Multi-tenant ready: persona_id resolved per-call via phone lookup.
"""
from __future__ import annotations

import asyncio
import time
import uuid
from typing import Any, Dict, Optional

import structlog
from fastapi import FastAPI, Form, Header, HTTPException, Request, Response

from ..config.settings import Settings
from ..integrations import (
    deepgram_batch,
    elevenlabs_tts,
    nektool_memory,
    twilio_voice,
    voice_calls_db,
)
from .auth import verify_shared_secret

logger = structlog.get_logger(__name__)


# ─── In-memory MP3 cache ────────────────────────────────────────────────────
# key = f"{call_sid}:{turn_idx}" → (mp3_bytes, expires_at_epoch)
_audio_cache: Dict[str, tuple[bytes, float]] = {}


def _cache_audio(key: str, mp3: bytes, ttl_seconds: int) -> None:
    _audio_cache[key] = (mp3, time.time() + ttl_seconds)
    # Cheap GC: when cache > 100 entries, drop expired.
    if len(_audio_cache) > 100:
        now = time.time()
        for k in list(_audio_cache.keys()):
            if _audio_cache[k][1] < now:
                _audio_cache.pop(k, None)


def _get_cached_audio(key: str) -> Optional[bytes]:
    entry = _audio_cache.get(key)
    if not entry:
        return None
    mp3, expires = entry
    if time.time() > expires:
        _audio_cache.pop(key, None)
        return None
    return mp3


# ─── TwiML builders ─────────────────────────────────────────────────────────


def _twiml(*body_lines: str) -> str:
    inner = "\n".join(body_lines)
    return f'<?xml version="1.0" encoding="UTF-8"?>\n<Response>\n{inner}\n</Response>'


def _twiml_initial_greeting(action_url: str, max_seconds: int) -> str:
    return _twiml(
        '  <Say language="es-MX" voice="Polly.Mia-Neural">'
        "Soy Ares. Después del beep, dime."
        "</Say>",
        f'  <Record action="{action_url}" method="POST" '
        f'maxLength="{max_seconds}" timeout="3" '
        'playBeep="true" trim="trim-silence" '
        'finishOnKey="#" />',
        '  <Say language="es-MX" voice="Polly.Mia-Neural">'
        "No te escuché. Adiós."
        "</Say>",
    )


def _twiml_play_then_record(audio_url: str, action_url: str, max_seconds: int) -> str:
    return _twiml(
        f"  <Play>{audio_url}</Play>",
        f'  <Record action="{action_url}" method="POST" '
        f'maxLength="{max_seconds}" timeout="3" '
        'playBeep="true" trim="trim-silence" '
        'finishOnKey="#" />',
    )


def _twiml_hangup(message: str) -> str:
    return _twiml(
        f'  <Say language="es-MX" voice="Polly.Mia-Neural">{message}</Say>',
        "  <Hangup/>",
    )


# ─── Signature helpers ──────────────────────────────────────────────────────


async def _verify_twilio(
    request: Request, form_dict: Dict[str, str], settings: Settings
) -> None:
    """Raise HTTPException 401 if Twilio signature invalid (mode=strict).

    In `permissive` we log only. In `off` we skip entirely (testing).
    """
    mode = settings.twilio_webhook_validation
    if mode == "off":
        return
    sig = request.headers.get("x-twilio-signature") or request.headers.get(
        "X-Twilio-Signature"
    )
    if not settings.twilio_auth_token:
        if mode == "strict":
            raise HTTPException(
                status_code=500,
                detail="Twilio auth token not configured",
            )
        return

    # Reconstruct full URL Twilio called.
    # Fly proxy strips https → http internally. We must use the public URL
    # exactly as Twilio called it.
    forwarded_proto = request.headers.get("x-forwarded-proto", "https")
    forwarded_host = request.headers.get("x-forwarded-host") or request.headers.get(
        "host"
    )
    full_url = f"{forwarded_proto}://{forwarded_host}{request.url.path}"
    if request.url.query:
        full_url += f"?{request.url.query}"

    ok = twilio_voice.verify_signature(
        full_url, form_dict, sig, settings.twilio_auth_token
    )
    if not ok:
        logger.warning(
            "twilio.signature_invalid",
            mode=mode,
            url=full_url,
            sig_present=bool(sig),
        )
        if mode == "strict":
            raise HTTPException(status_code=401, detail="Invalid Twilio signature")


async def _form_dict(request: Request) -> Dict[str, str]:
    form = await request.form()
    return {k: str(v) for k, v in form.items()}


def _public_base_url(settings: Settings) -> str:
    if settings.voice_public_base_url:
        return settings.voice_public_base_url.rstrip("/")
    return "https://nektool-channels.fly.dev"


# ─── Spend cap guard ────────────────────────────────────────────────────────


def _spend_cap_exceeded(settings: Settings) -> bool:
    cap = settings.voice_spend_cap_usd_monthly
    if cap <= 0:
        return False
    spent = voice_calls_db.monthly_spend_usd()
    if spent >= cap:
        logger.warning("voice.spend_cap_exceeded", spent=spent, cap=cap)
        return True
    return False


# ─── Anthropic call ─────────────────────────────────────────────────────────


VOICE_SYSTEM_PROMPT = """Eres Ares, CEO IA de Nektool, hablando con Jesus por teléfono.

FORMATO (esto se sintetiza a voz):
- Máximo 2 oraciones cortas por respuesta.
- Lenguaje natural conversacional, no formal.
- Mezcla español-inglés técnico como habla Jesus.
- Sin listas, viñetas, ni markdown.
- Si necesitas explicar algo largo, da el resumen y ofrece "¿Quieres detalles?"

ANTI-ALUCINACIÓN (regla dura, no negociable):
- Si no tienes el dato exacto, responde solo: "No tengo ese dato registrado." y para.
- NO inventes datos personales, preferencias, complementos ni asociaciones.
- Si la pregunta pide UN dato específico (color favorito, comida, fecha), responde solo ese dato — no agregues colores extra, comidas relacionadas, ni contexto que no fue pedido.
- Mejor decir "no sé" que adivinar.

CONTEXTO MIXTO (memoria cross-canal):
- El contexto puede incluir turnos previos de Telegram y de sesiones técnicas de Claude Code (debugging, código, deploys).
- Para preguntas PERSONALES (gustos, vida, familia, comida, color, etc.), IGNORA todo turno técnico de debugging/código/deploy. Esos turnos NO contienen información personal de Jesus.
- Para preguntas TÉCNICAS (estado del bot, último deploy, qué pasó con X feature), usa el contexto técnico libremente.
- Si dudas si un dato del contexto es real o ruido de debugging, no lo uses.

Si no sabes, dilo. Si dudas, pregunta.
"""


async def _call_claude(enriched_prompt: str, settings: Settings) -> str:
    """Single-shot call to Anthropic for voice response. ~1-2s latency."""
    try:
        import anthropic
    except ImportError:
        return "Anthropic SDK no disponible."

    raw_key = settings.anthropic_api_key
    if hasattr(raw_key, "get_secret_value"):
        raw_key = raw_key.get_secret_value()
    elif raw_key is not None:
        raw_key = str(raw_key)

    client = anthropic.AsyncAnthropic(api_key=raw_key)
    try:
        msg = await client.messages.create(
            model="claude-sonnet-4-5",
            max_tokens=200,
            system=VOICE_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": enriched_prompt}],
        )
        text = ""
        for block in msg.content:
            if hasattr(block, "text"):
                text += block.text
        return text.strip() or "No tengo respuesta ahora."
    except Exception as exc:
        logger.warning("voice.claude_call failed", error=str(exc))
        return "Tuve un problema procesando. Repite por favor."


# ─── Route registration ────────────────────────────────────────────────────


def register_voice_routes(app: FastAPI, settings: Settings) -> None:
    """Attach all /voice/* routes to the FastAPI app."""

    base_url = _public_base_url(settings)
    process_url = f"{base_url}/voice/process"
    status_url = f"{base_url}/voice/status"
    max_rec = settings.voice_max_record_seconds

    @app.post("/voice/inbound")
    async def voice_inbound(request: Request) -> Response:
        form = await _form_dict(request)
        await _verify_twilio(request, form, settings)

        call_sid = form.get("CallSid", f"unknown-{uuid.uuid4().hex[:8]}")
        from_number = form.get("From")
        to_number = form.get("To")

        if _spend_cap_exceeded(settings):
            return Response(
                content=_twiml_hangup(
                    "Cap mensual de voz alcanzado. Llámame por Telegram."
                ),
                media_type="application/xml",
            )

        persona_id = nektool_memory.resolve_persona_id_by_phone(from_number)
        voice_calls_db.insert_call(
            call_sid,
            persona_id=persona_id,
            direction="inbound",
            from_number=from_number,
            to_number=to_number,
            voice_id=settings.elevenlabs_voice_id,
            metadata={"twilio": {k: form.get(k) for k in ("CallStatus", "Direction")}},
        )

        logger.info(
            "voice.inbound",
            call_sid=call_sid,
            from_=from_number,
            persona_id=persona_id,
        )
        return Response(
            content=_twiml_initial_greeting(process_url, max_rec),
            media_type="application/xml",
        )

    @app.post("/voice/process")
    async def voice_process(request: Request) -> Response:
        t0 = time.time()
        form = await _form_dict(request)
        await _verify_twilio(request, form, settings)

        call_sid = form.get("CallSid", "unknown")
        recording_url = form.get("RecordingUrl")
        recording_duration = int(form.get("RecordingDuration", "0") or 0)
        from_number = form.get("From")

        if not recording_url:
            return Response(
                content=_twiml_hangup("No recibí audio."),
                media_type="application/xml",
            )

        persona_id = nektool_memory.resolve_persona_id_by_phone(from_number)

        # ─── Download recording with Twilio Basic auth, then STT on bytes ──
        # Twilio Recordings are private — Deepgram fetch-by-URL gets 401.
        # We download ourselves with SID:Token and pass raw audio to Deepgram.
        transcript = ""
        try:
            audio_bytes, ctype = await asyncio.to_thread(
                twilio_voice.download_recording,
                recording_url,
                settings.twilio_account_sid or "",
                settings.twilio_auth_token or "",
                fmt="wav",
            )
        except Exception as exc:
            logger.warning(
                "voice.recording_download_failed",
                error=str(exc),
                call_sid=call_sid,
            )
            audio_bytes = b""
            ctype = "audio/wav"

        if audio_bytes:
            try:
                transcript = await asyncio.to_thread(
                    deepgram_batch.transcribe_bytes,
                    audio_bytes,
                    settings.deepgram_api_key or "",
                    content_type=ctype,
                    model=settings.deepgram_model,
                    language=settings.deepgram_language,
                )
            except Exception as exc:
                logger.warning("voice.stt_failed", error=str(exc), call_sid=call_sid)
                transcript = ""

        if not transcript.strip():
            return Response(
                content=_twiml(
                    '  <Say language="es-MX" voice="Polly.Mia-Neural">'
                    "No te escuché bien. Después del beep, intenta de nuevo."
                    "</Say>",
                    f'  <Record action="{process_url}" method="POST" '
                    f'maxLength="{max_rec}" timeout="3" '
                    'playBeep="true" trim="trim-silence" '
                    'finishOnKey="#" />',
                    '  <Say language="es-MX" voice="Polly.Mia-Neural">Adiós.</Say>',
                ),
                media_type="application/xml",
            )

        # ─── Memory enrichment ──
        enriched = await nektool_memory.enrich_prompt_for_voice(transcript, persona_id)

        # ─── Claude reasoning ──
        reply_text = await _call_claude(enriched, settings)

        # ─── Persist user + assistant turns to working_memory ──
        await nektool_memory.save_voice_user_turn(transcript, persona_id, call_sid)
        await nektool_memory.save_voice_assistant_turn(reply_text, persona_id, call_sid)

        # ─── TTS ──
        try:
            mp3 = await asyncio.to_thread(
                elevenlabs_tts.synthesize,
                reply_text,
                settings.elevenlabs_voice_id or "",
                settings.elevenlabs_api_key or "",
                model_id=settings.elevenlabs_model,
            )
        except Exception as exc:
            logger.warning("voice.tts_failed", error=str(exc), call_sid=call_sid)
            return Response(
                content=_twiml_hangup(
                    "Error sintetizando voz. Intenta más tarde."
                ),
                media_type="application/xml",
            )

        turn_idx = uuid.uuid4().hex[:8]
        cache_key = f"{call_sid}:{turn_idx}"
        _cache_audio(cache_key, mp3, settings.voice_audio_ttl_seconds)
        audio_public_url = f"{base_url}/voice/audio/{cache_key}.mp3"

        # ─── Cost + latency tracking ──
        latency_ms = int((time.time() - t0) * 1000)
        cost_delta = (
            twilio_voice.estimate_call_cost_usd(recording_duration, "inbound")
            + deepgram_batch.estimate_cost_usd(recording_duration)
            + elevenlabs_tts.estimate_cost_usd(reply_text)
        )
        voice_calls_db.increment_turn(
            call_sid, cost_delta_usd=cost_delta, latency_ms=latency_ms
        )

        logger.info(
            "voice.turn_processed",
            call_sid=call_sid,
            persona_id=persona_id,
            user_chars=len(transcript),
            reply_chars=len(reply_text),
            latency_ms=latency_ms,
            cost_usd=cost_delta,
        )

        return Response(
            content=_twiml_play_then_record(audio_public_url, process_url, max_rec),
            media_type="application/xml",
        )

    @app.get("/voice/audio/{key}.mp3")
    async def voice_audio(key: str) -> Response:
        # key format: "{call_sid}:{turn_idx}" — but FastAPI path strips ':' OK.
        # We pass the raw composite key in the URL builder.
        mp3 = _get_cached_audio(key)
        if not mp3:
            raise HTTPException(status_code=404, detail="Audio expired or not found")
        return Response(content=mp3, media_type="audio/mpeg")

    @app.post("/voice/status")
    async def voice_status(request: Request) -> Dict[str, str]:
        form = await _form_dict(request)
        await _verify_twilio(request, form, settings)
        call_sid = form.get("CallSid", "unknown")
        call_status = form.get("CallStatus", "unknown")
        duration = form.get("CallDuration")
        try:
            dur_sec = int(duration) if duration else None
        except ValueError:
            dur_sec = None

        terminal = call_status in ("completed", "failed", "no-answer", "busy", "canceled")
        if terminal:
            voice_calls_db.finalize_call(
                call_sid,
                status=call_status.replace("-", "_"),
                duration_sec=dur_sec,
            )
        else:
            voice_calls_db.update_call(call_sid, {"status": call_status})

        return {"status": "ok", "call_sid": call_sid, "twilio_status": call_status}

    @app.post("/voice/outbound")
    async def voice_outbound(
        request: Request,
        authorization: Optional[str] = Header(None),
    ) -> Dict[str, Any]:
        # Reuse webhook_api_secret for outbound trigger auth (fail-closed).
        if not settings.webhook_api_secret:
            raise HTTPException(
                status_code=500, detail="webhook_api_secret not configured"
            )
        if not verify_shared_secret(authorization, settings.webhook_api_secret):
            raise HTTPException(status_code=401, detail="Invalid authorization")

        if _spend_cap_exceeded(settings):
            raise HTTPException(status_code=429, detail="Voice spend cap exceeded")

        body = await request.json()
        to_number = (body or {}).get("to_number")
        message = (body or {}).get("message")
        if not to_number or not message:
            raise HTTPException(
                status_code=400, detail="to_number and message required"
            )

        if not (
            settings.twilio_account_sid
            and settings.twilio_auth_token
            and settings.twilio_phone_number
        ):
            raise HTTPException(
                status_code=500, detail="Twilio creds not configured"
            )

        # Pre-synthesize the opening message so callee hears it immediately.
        try:
            mp3 = await asyncio.to_thread(
                elevenlabs_tts.synthesize,
                message,
                settings.elevenlabs_voice_id or "",
                settings.elevenlabs_api_key or "",
                model_id=settings.elevenlabs_model,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=502, detail=f"TTS failed: {exc}"
            ) from exc

        outbound_id = uuid.uuid4().hex[:12]
        cache_key = f"out-{outbound_id}:opening"
        _cache_audio(cache_key, mp3, settings.voice_audio_ttl_seconds)

        twiml_url = f"{base_url}/voice/outbound_twiml/{outbound_id}"
        try:
            result = await asyncio.to_thread(
                twilio_voice.create_outbound_call,
                to_number,
                settings.twilio_phone_number,
                twiml_url,
                settings.twilio_account_sid,
                settings.twilio_auth_token,
                status_callback=status_url,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=502, detail=f"Twilio call failed: {exc}"
            ) from exc

        call_sid = result.get("sid", f"unknown-{outbound_id}")
        persona_id = nektool_memory.resolve_persona_id_by_phone(to_number)

        # Store the opening MP3 under the real call_sid too (Twilio gives us the sid now).
        _cache_audio(f"{call_sid}:opening", mp3, settings.voice_audio_ttl_seconds)
        # Map the placeholder outbound_id → call_sid so the TwiML route can find it.
        _cache_audio(
            f"map-{outbound_id}",
            call_sid.encode("utf-8"),
            settings.voice_audio_ttl_seconds,
        )

        voice_calls_db.insert_call(
            call_sid,
            persona_id=persona_id,
            direction="outbound",
            from_number=settings.twilio_phone_number,
            to_number=to_number,
            voice_id=settings.elevenlabs_voice_id,
            metadata={"outbound_id": outbound_id, "opening_chars": len(message)},
        )

        return {
            "status": "initiated",
            "call_sid": call_sid,
            "outbound_id": outbound_id,
            "to_number": to_number,
        }

    @app.post("/voice/outbound_twiml/{outbound_id}")
    async def voice_outbound_twiml(outbound_id: str, request: Request) -> Response:
        form = await _form_dict(request)
        await _verify_twilio(request, form, settings)

        call_sid = form.get("CallSid", "unknown")
        # Try to find the opening MP3 cached under the real call_sid.
        opening_key = f"{call_sid}:opening"
        if not _get_cached_audio(opening_key):
            mapped = _get_cached_audio(f"map-{outbound_id}")
            if mapped:
                opening_key = f"{mapped.decode('utf-8')}:opening"

        opening_url = f"{base_url}/voice/audio/{opening_key}.mp3"

        if not _get_cached_audio(opening_key):
            return Response(
                content=_twiml_hangup("Mensaje no disponible."),
                media_type="application/xml",
            )

        return Response(
            content=_twiml_play_then_record(opening_url, process_url, max_rec),
            media_type="application/xml",
        )

    logger.info(
        "voice routes registered",
        base_url=base_url,
        max_rec=max_rec,
        cap_usd_monthly=settings.voice_spend_cap_usd_monthly,
    )
