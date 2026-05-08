"""Twilio Programmable Voice integration helpers.

Pure-stdlib (urllib + hmac) implementation — no twilio-python SDK to keep
the container slim and avoid dependency creep.

Provides:
- verify_signature(): Twilio request signature validation (HMAC-SHA1)
- update_phone_number_voice_url(): REST PUT to configure inbound webhook
- create_outbound_call(): REST POST to initiate outbound call

T6.A.1 batch MVP. Streaming (Media Streams) is Phase 3.
"""
from __future__ import annotations

import base64
import hmac
import json
import urllib.parse
import urllib.request
from hashlib import sha1
from typing import Any, Dict, Optional

import structlog

logger = structlog.get_logger(__name__)


def verify_signature(
    request_url: str,
    form_params: Dict[str, str],
    twilio_signature: Optional[str],
    auth_token: str,
) -> bool:
    """Validate Twilio request signature.

    Per Twilio docs, signature = HMAC-SHA1(auth_token, full_url + sorted_param_concat)
    where full_url is the URL Twilio called (must match exactly: scheme, host, path, query)
    and sorted_param_concat is the alphabetical concat of param_name+param_value pairs.

    Returns True if valid, False otherwise.
    """
    if not twilio_signature or not auth_token:
        return False

    # Build the string to sign
    sorted_params = sorted(form_params.items())
    data = request_url + "".join(f"{k}{v}" for k, v in sorted_params)

    # Compute HMAC-SHA1
    mac = hmac.new(auth_token.encode("utf-8"), data.encode("utf-8"), sha1)
    expected = base64.b64encode(mac.digest()).decode("utf-8")

    return hmac.compare_digest(expected, twilio_signature.strip())


def _twilio_post(
    path: str,
    account_sid: str,
    auth_token: str,
    form_data: Dict[str, str],
    timeout: float = 15.0,
) -> Dict[str, Any]:
    """POST form-encoded to Twilio REST API and return parsed JSON."""
    url = f"https://api.twilio.com/2010-04-01/Accounts/{account_sid}{path}"
    body = urllib.parse.urlencode(form_data).encode("utf-8")
    auth = base64.b64encode(f"{account_sid}:{auth_token}".encode()).decode()
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Authorization": f"Basic {auth}",
            "Content-Type": "application/x-www-form-urlencoded",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def update_phone_number_voice_url(
    phone_number_sid: str,
    voice_url: str,
    account_sid: str,
    auth_token: str,
    voice_method: str = "POST",
    status_callback: Optional[str] = None,
    timeout: float = 15.0,
) -> Dict[str, Any]:
    """Configure VoiceUrl on an IncomingPhoneNumber.

    Returns the updated IncomingPhoneNumber resource.
    """
    form_data: Dict[str, str] = {
        "VoiceUrl": voice_url,
        "VoiceMethod": voice_method,
    }
    if status_callback:
        form_data["StatusCallback"] = status_callback
        form_data["StatusCallbackMethod"] = "POST"

    result = _twilio_post(
        f"/IncomingPhoneNumbers/{phone_number_sid}.json",
        account_sid,
        auth_token,
        form_data,
        timeout=timeout,
    )
    logger.info(
        "twilio.update_phone_number_voice_url ok",
        pn_sid=phone_number_sid,
        voice_url=voice_url,
    )
    return result


def create_outbound_call(
    to_number: str,
    from_number: str,
    twiml_url: str,
    account_sid: str,
    auth_token: str,
    status_callback: Optional[str] = None,
    timeout: float = 15.0,
) -> Dict[str, Any]:
    """Initiate an outbound call. Twilio fetches TwiML from twiml_url when answered.

    Returns the Call resource (includes call_sid).
    """
    form_data: Dict[str, str] = {
        "To": to_number,
        "From": from_number,
        "Url": twiml_url,
        "Method": "POST",
    }
    if status_callback:
        form_data["StatusCallback"] = status_callback
        form_data["StatusCallbackMethod"] = "POST"
        form_data["StatusCallbackEvent"] = "completed"

    result = _twilio_post(
        "/Calls.json",
        account_sid,
        auth_token,
        form_data,
        timeout=timeout,
    )
    logger.info(
        "twilio.create_outbound_call ok",
        to=to_number,
        from_=from_number,
        call_sid=result.get("sid"),
    )
    return result


def download_recording(
    recording_url: str,
    account_sid: str,
    auth_token: str,
    *,
    fmt: str = "wav",
    timeout: float = 20.0,
) -> tuple[bytes, str]:
    """Download a Twilio Recording with Basic auth.

    Twilio Recordings are private by default — fetching without
    SID:Token Basic auth returns 401. Deepgram's fetch-by-URL cannot
    replay those credentials, so we download here and pass raw bytes
    downstream.

    Returns (audio_bytes, content_type).
    """
    # Force a specific extension. Twilio supports .wav, .mp3, .x-wav.
    base_url = recording_url.rstrip("/")
    if base_url.endswith((".wav", ".mp3", ".x-wav")):
        fetch_url = base_url
    else:
        fetch_url = f"{base_url}.{fmt}"

    auth = base64.b64encode(f"{account_sid}:{auth_token}".encode()).decode()
    req = urllib.request.Request(
        fetch_url,
        headers={"Authorization": f"Basic {auth}"},
        method="GET",
    )

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read()
        ctype = resp.headers.get("content-type") or (
            "audio/wav" if fmt == "wav" else "audio/mpeg"
        )
        logger.info(
            "twilio.download_recording ok",
            url=fetch_url,
            bytes_=len(body),
            content_type=ctype,
        )
        return body, ctype


def estimate_call_cost_usd(
    duration_sec: int,
    direction: str = "inbound",
    twilio_per_minute_inbound: float = 0.0085,
    twilio_per_minute_outbound: float = 0.014,
) -> float:
    """Rough cost estimator. Twilio US local numbers pricing as of 2025.

    Real cost arrives in StatusCallback as `Price` (negative number, currency USD).
    """
    minutes = max(duration_sec, 1) / 60.0
    rate = (
        twilio_per_minute_outbound
        if direction == "outbound"
        else twilio_per_minute_inbound
    )
    return round(minutes * rate, 4)
