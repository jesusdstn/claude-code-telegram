"""ElevenLabs TTS helper.

Pure-stdlib REST client. Returns MP3 bytes that we cache in-memory
and serve via /voice/audio/{key}.mp3 for Twilio <Play> playback.

Streaming (WebSocket) is Phase 3.

Pricing reference (2025): turbo_v2_5 = ~$0.18 per 1k chars on starter,
~$0.10 per 1k on creator. Caching identical replies is critical.
"""
from __future__ import annotations

import json
import urllib.parse
import urllib.request
from typing import Optional

import structlog

logger = structlog.get_logger(__name__)


class ElevenLabsError(Exception):
    pass


def synthesize(
    text: str,
    voice_id: str,
    api_key: str,
    *,
    model_id: str = "eleven_turbo_v2_5",
    output_format: str = "mp3_44100_128",
    stability: float = 0.5,
    similarity_boost: float = 0.75,
    timeout: float = 30.0,
) -> bytes:
    """Synthesize speech via ElevenLabs REST API.

    Args:
        text: text to speak (≤ ~5000 chars per request)
        voice_id: ElevenLabs voice ID (e.g. "9Godp7dNohUvXk6qp0gS")
        api_key: ElevenLabs API key
        model_id: turbo_v2_5 = low-latency multilingual (recommended for ES+EN)
        output_format: mp3_44100_128 = MP3 44.1kHz 128kbps (Twilio compatible)

    Returns raw MP3 bytes. Raises ElevenLabsError on failure.
    """
    if not text or not text.strip():
        raise ElevenLabsError("Empty text passed to synthesize()")
    if len(text) > 5000:
        text = text[:4990] + "…"

    qs = urllib.parse.urlencode({"output_format": output_format})
    url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}?{qs}"

    payload = json.dumps(
        {
            "text": text,
            "model_id": model_id,
            "voice_settings": {
                "stability": stability,
                "similarity_boost": similarity_boost,
            },
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "xi-api-key": api_key,
            "Content-Type": "application/json",
            "Accept": "audio/mpeg",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            audio = resp.read()
            logger.info(
                "elevenlabs.synthesize ok",
                chars=len(text),
                bytes_=len(audio),
                model=model_id,
                voice_id=voice_id,
            )
            return audio
    except urllib.error.HTTPError as e:
        body_preview = e.read()[:500] if hasattr(e, "read") else b""
        logger.warning(
            "elevenlabs.synthesize http_error",
            status=e.code,
            body=body_preview.decode(errors="replace"),
        )
        raise ElevenLabsError(
            f"ElevenLabs HTTP {e.code}: {body_preview!r}"
        ) from e
    except Exception as e:
        logger.warning("elevenlabs.synthesize failed", error=str(e))
        raise ElevenLabsError(str(e)) from e


def estimate_cost_usd(text: str, plan: str = "starter") -> float:
    """Rough cost estimator. starter ≈ $0.18/1k chars, creator ≈ $0.10/1k chars."""
    rate = 0.10 if plan == "creator" else 0.18
    return round((len(text) / 1000.0) * rate, 6)
