"""Deepgram batch transcription helper.

Pure-stdlib REST client for Deepgram's batch transcribe-by-URL endpoint.
Used by T6.A.1 voice MVP: when Twilio finishes recording, it posts a
RecordingUrl which Deepgram fetches and transcribes.

Streaming (Realtime API via WebSocket) is Phase 3 — for now batch mode
adds ~600-1200ms but keeps the implementation simple.

Pricing reference (2025): nova-2 = $0.0043/min batch.
"""
from __future__ import annotations

import json
import urllib.parse
import urllib.request
from typing import Any, Dict, Optional

import structlog

logger = structlog.get_logger(__name__)


class DeepgramError(Exception):
    pass


def transcribe_url(
    audio_url: str,
    api_key: str,
    *,
    model: str = "nova-2",
    language: str = "multi",
    smart_format: bool = True,
    punctuate: bool = True,
    timeout: float = 30.0,
    extra_query: Optional[Dict[str, str]] = None,
) -> str:
    """Transcribe audio from a public URL using Deepgram batch API.

    Args:
        audio_url: HTTPS URL Deepgram can fetch (e.g. Twilio RecordingUrl + .wav)
        api_key: Deepgram API key
        model: nova-2 (default), nova-2-phonecall, etc.
        language: 'multi' for ES+EN code-switching, 'es', 'en', etc.

    Returns the first transcript string, empty string on no-speech.
    Raises DeepgramError on HTTP/parse failure.
    """
    params: Dict[str, str] = {
        "model": model,
        "language": language,
        "smart_format": "true" if smart_format else "false",
        "punctuate": "true" if punctuate else "false",
    }
    if extra_query:
        params.update(extra_query)

    qs = urllib.parse.urlencode(params)
    url = f"https://api.deepgram.com/v1/listen?{qs}"

    body = json.dumps({"url": audio_url}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Authorization": f"Token {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data: Dict[str, Any] = json.loads(resp.read())
    except urllib.error.HTTPError as e:
        body_preview = e.read()[:500] if hasattr(e, "read") else b""
        logger.warning(
            "deepgram.transcribe_url http_error",
            status=e.code,
            body=body_preview.decode(errors="replace"),
        )
        raise DeepgramError(f"Deepgram HTTP {e.code}: {body_preview!r}") from e
    except Exception as e:
        logger.warning("deepgram.transcribe_url failed", error=str(e))
        raise DeepgramError(str(e)) from e

    try:
        results = data["results"]
        channels = results.get("channels", [])
        if not channels:
            return ""
        alternatives = channels[0].get("alternatives", [])
        if not alternatives:
            return ""
        transcript = (alternatives[0].get("transcript") or "").strip()
        confidence = alternatives[0].get("confidence", 0.0)
        logger.info(
            "deepgram.transcribe_url ok",
            chars=len(transcript),
            confidence=confidence,
            duration=results.get("metadata", {}).get("duration"),
        )
        return transcript
    except (KeyError, IndexError, TypeError) as e:
        logger.warning("deepgram.transcribe_url parse_error", error=str(e))
        raise DeepgramError(f"Deepgram parse error: {e}") from e


def estimate_cost_usd(duration_sec: float, model: str = "nova-2") -> float:
    """Rough cost estimator. nova-2 batch = $0.0043/min."""
    rate_per_min = 0.0043 if model.startswith("nova-2") else 0.0065
    return round((duration_sec / 60.0) * rate_per_min, 6)


def transcribe_bytes(
    audio_bytes: bytes,
    api_key: str,
    *,
    content_type: str = "audio/wav",
    model: str = "nova-2",
    language: str = "multi",
    smart_format: bool = True,
    punctuate: bool = True,
    timeout: float = 30.0,
    extra_query: Optional[Dict[str, str]] = None,
) -> str:
    """Transcribe audio bytes (no URL) via Deepgram batch.

    Used when the source URL requires auth that Deepgram cannot replay
    (Twilio Recordings are private by default — fetcher gets 401).
    The caller downloads the audio with the right credentials and passes
    raw bytes here.
    """
    if not audio_bytes:
        raise DeepgramError("Empty audio bytes")

    params: Dict[str, str] = {
        "model": model,
        "language": language,
        "smart_format": "true" if smart_format else "false",
        "punctuate": "true" if punctuate else "false",
    }
    if extra_query:
        params.update(extra_query)

    qs = urllib.parse.urlencode(params)
    url = f"https://api.deepgram.com/v1/listen?{qs}"

    req = urllib.request.Request(
        url,
        data=audio_bytes,
        headers={
            "Authorization": f"Token {api_key}",
            "Content-Type": content_type,
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data: Dict[str, Any] = json.loads(resp.read())
    except urllib.error.HTTPError as e:
        body_preview = e.read()[:500] if hasattr(e, "read") else b""
        logger.warning(
            "deepgram.transcribe_bytes http_error",
            status=e.code,
            body=body_preview.decode(errors="replace"),
        )
        raise DeepgramError(f"Deepgram HTTP {e.code}: {body_preview!r}") from e
    except Exception as e:
        logger.warning("deepgram.transcribe_bytes failed", error=str(e))
        raise DeepgramError(str(e)) from e

    try:
        results = data["results"]
        channels = results.get("channels", [])
        if not channels:
            return ""
        alternatives = channels[0].get("alternatives", [])
        if not alternatives:
            return ""
        transcript = (alternatives[0].get("transcript") or "").strip()
        confidence = alternatives[0].get("confidence", 0.0)
        logger.info(
            "deepgram.transcribe_bytes ok",
            chars=len(transcript),
            confidence=confidence,
            duration=results.get("metadata", {}).get("duration"),
            audio_kb=round(len(audio_bytes) / 1024, 1),
        )
        return transcript
    except (KeyError, IndexError, TypeError) as e:
        logger.warning("deepgram.transcribe_bytes parse_error", error=str(e))
        raise DeepgramError(f"Deepgram parse error: {e}") from e
