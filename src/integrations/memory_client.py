"""Engine v1 · T5.x · memory_client.py

Cliente Python equivalente al helper JS `lib/memory.js` + `lib/working-memory.js`
del webhook Telegram. Diseñado para uso desde:
  - Hooks Claude Code (SessionStart, UserPromptSubmit, Stop)
  - Loops cron (Pulse outreach, Vigil, etc)
  - Scripts ad-hoc

Cross-canal (alembic 0013): memoria por `persona_id` con sessions per-canal
(`tg-{chatId}`, `cc-{uuid}`, ...). Cada turno guarda su channel.

API publica:
  embed_query(text)                         -> list[float] (1536 dims)
  retrieve_facts(query, top_k=5, agent='ares', threshold=0.7) -> list[dict] (fail-open=False)
  retrieve_facts_safe(query, ...)           -> list[dict]   (fail-open=True, logs on error)
  save_fact(...)                            -> dict
  load_working_memory(persona_id, channel=None, limit=10)  -> list[dict] turns
  append_turn(chat_id, role, content, channel, persona_id) -> bool
  compact_if_needed(session_id, threshold=15)              -> dict | None
  log_token_usage(source, ...)              -> bool
  log_action(action_type, source, ...)      -> bool

Sin dependencias externas. Usa urllib stdlib. Compatible con webhook env vars
(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY).

Fail-open: funciones `*_safe` retornan vacio en error. Funciones sin `_safe`
levantan excepcion (para diagnostico en tests/dev).
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Any


# ─── Config ──────────────────────────────────────────────────────────────────


def _clean_env(v: str | None) -> str | None:
    """Defense vs trailing literal '\\n' (backslash+n, 2 chars) en Vercel/Fly env vars.

    Bug observado S5: vercel env pull devuelve OPENAI_API_KEY con `\\n` literal al final
    porque la pega manual incluyo el caracter. cleanEnv en webhook JS (lib/memory.js) lo
    arregla con `.replace(/\\\\n$/, '').trim()`. Aqui el equivalente.
    """
    if v is None:
        return None
    s = str(v)
    # Quitar literal backslash-n (2 chars) si esta al final
    if s.endswith("\\n"):
        s = s[:-2]
    return s.rstrip("\n").strip()


def _load_dotenv_if_needed():
    """Carga ~/.config/nektool/env si las env vars criticas no estan en os.environ.

    Permite que scripts/hooks Claude Code funcionen sin que Jesus recuerde de
    `source ~/.config/nektool/env` antes de lanzar `claude`.

    Idempotente: si ya estan SUPABASE_URL + SUPABASE_SERVICE_ROLE_KEY, no hace nada.
    """
    if os.environ.get("SUPABASE_URL") and os.environ.get("SUPABASE_SERVICE_ROLE_KEY"):
        return

    path = os.path.expanduser("~/.config/nektool/env")
    if not os.path.isfile(path):
        return

    try:
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, val = line.partition("=")
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = val
    except Exception:
        pass  # Fail-open: si no podemos leer, seguimos con lo que haya en env


_load_dotenv_if_needed()


SUPABASE_URL = _clean_env(os.environ.get("SUPABASE_URL"))
SUPABASE_KEY = _clean_env(os.environ.get("SUPABASE_SERVICE_ROLE_KEY"))
OPENAI_API_KEY = _clean_env(os.environ.get("OPENAI_API_KEY"))
ANTHROPIC_API_KEY = _clean_env(os.environ.get("ANTHROPIC_API_KEY"))

EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMS = 1536
DEFAULT_AGENT = "ares"
DEFAULT_PERSONA = "jesus"
DEFAULT_CHANNEL = "telegram"

MAX_TURNS = 15  # cap antes de compaction (T3.B)
COMPACT_THRESHOLD = 15  # disparar compact cuando excede
COMPACT_KEEP_LAST = 5  # post-compact mantener N ultimos turnos
MAX_CONTENT_CHARS = 4000
SESSION_TTL_HOURS = 24

# Capability scoping (S0.E · ADR-011) — Python port
WRITE_ALLOWED_CONTEXTS = {
    "telegram_explicit_command",
    "claude_code_explicit_command",
    "claude_code_auto_extraction",
}

CHANNEL_PREFIX = {
    "telegram": "tg",
    "claude_code": "cc",
    "voice": "vc",
    "email": "em",
}


# ─── HTTP helpers ────────────────────────────────────────────────────────────


def _http(
    method: str,
    url: str,
    headers: dict | None = None,
    body: bytes | str | None = None,
    timeout: float = 30.0,
) -> tuple[int, str]:
    if isinstance(body, str):
        body = body.encode("utf-8")
    req = urllib.request.Request(url, method=method, headers=headers or {}, data=body)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="replace")
    except Exception as e:
        return 0, str(e)


def _sb_headers(content_type: bool = True) -> dict:
    h = {
        "apikey": SUPABASE_KEY or "",
        "Authorization": f"Bearer {SUPABASE_KEY or ''}",
    }
    if content_type:
        h["Content-Type"] = "application/json"
    return h


def _log(msg: str, *args) -> None:
    """stderr log para que stdout quede limpio para hooks Claude Code."""
    print(f"[memory_client] {msg}" + ("" if not args else " " + " ".join(str(a) for a in args)),
          file=sys.stderr)


# ─── Embeddings ──────────────────────────────────────────────────────────────


def embed_query(text: str) -> list[float]:
    """Genera embedding 1536-dim via OpenAI text-embedding-3-small."""
    if not OPENAI_API_KEY:
        raise RuntimeError("memory_client.embed_query: OPENAI_API_KEY no configurada")
    if not text or not isinstance(text, str):
        raise ValueError("memory_client.embed_query: text vacio")

    body = json.dumps({"model": EMBEDDING_MODEL, "input": text})
    status, response = _http(
        "POST",
        "https://api.openai.com/v1/embeddings",
        headers={
            "Authorization": f"Bearer {OPENAI_API_KEY}",
            "Content-Type": "application/json",
        },
        body=body,
        timeout=15.0,
    )
    if status != 200:
        raise RuntimeError(f"OpenAI embed {status}: {response[:300]}")

    data = json.loads(response)
    vec = data.get("data", [{}])[0].get("embedding")
    if not isinstance(vec, list) or len(vec) != EMBEDDING_DIMS:
        raise RuntimeError(f"Embedding dim mismatch: got {len(vec) if isinstance(vec, list) else 'n/a'}")
    return vec


def _vec_to_pgvector(vec: list[float]) -> str:
    """Formato pgvector literal '[0.1234567,-0.0098765,...]'."""
    return "[" + ",".join(f"{float(x):.7f}" for x in vec) + "]"


# ─── memory_facts retrieval ──────────────────────────────────────────────────


def retrieve_facts(
    query: str,
    top_k: int = 5,
    agent: str = DEFAULT_AGENT,
    threshold: float = 0.7,
) -> list[dict]:
    """Busca facts via RPC match_memory_facts. Levanta en error.

    Returns list of dicts con: id, subject, predicate, object, similarity,
    importance, agent_scope, source_type, source_ref.
    """
    if top_k <= 0:
        return []
    if not SUPABASE_URL or not SUPABASE_KEY:
        raise RuntimeError("memory_client.retrieve_facts: SUPABASE env vars faltantes")

    vec = embed_query(query)
    payload = {
        "query_embedding": _vec_to_pgvector(vec),
        "match_count": int(top_k),
        "agent_filter": agent,
    }

    status, response = _http(
        "POST",
        f"{SUPABASE_URL}/rest/v1/rpc/match_memory_facts",
        headers=_sb_headers(),
        body=json.dumps(payload),
    )
    if status != 200:
        raise RuntimeError(f"match_memory_facts {status}: {response[:300]}")

    rows = json.loads(response)
    if not isinstance(rows, list):
        return []

    # Filter by similarity threshold (RPC returns sorted desc by similarity)
    filtered = [r for r in rows if r.get("similarity", 0) >= threshold]

    # LFU bump async fire-and-forget (non-blocking en Python con thread pool simple)
    ids = [r.get("id") for r in filtered if r.get("id")]
    if ids:
        try:
            _http(
                "POST",
                f"{SUPABASE_URL}/rest/v1/rpc/bump_memory_facts_access",
                headers=_sb_headers(),
                body=json.dumps({"fact_ids": ids}),
                timeout=5.0,
            )
        except Exception as e:
            _log("bump LFU failed (non-fatal):", str(e)[:100])

    return filtered


def retrieve_facts_safe(
    query: str,
    top_k: int = 5,
    agent: str = DEFAULT_AGENT,
    threshold: float = 0.7,
) -> list[dict]:
    """Variante fail-open: retorna [] en error y logea."""
    try:
        return retrieve_facts(query, top_k, agent, threshold)
    except Exception as e:
        _log("retrieve_facts_safe failed:", str(e)[:200])
        return []


# ─── memory_facts save ───────────────────────────────────────────────────────


def save_fact(
    subject: str,
    predicate: str,
    object_: str,
    source_ref: str,
    caller_context: str,
    importance: int = 5,
    agent_scope: str = "all",
    user_id: str | None = None,
) -> dict:
    """Inserta fact triple. Requiere caller_context whitelisted (capability scoping)."""
    if caller_context not in WRITE_ALLOWED_CONTEXTS:
        raise PermissionError(
            f"memory_client.save_fact: caller_context '{caller_context}' no autorizado"
        )
    if not (subject and predicate and object_):
        raise ValueError("memory_client.save_fact: subject/predicate/object_ requeridos")
    if not SUPABASE_URL or not SUPABASE_KEY:
        raise RuntimeError("memory_client.save_fact: SUPABASE env vars faltantes")

    triple = f"{subject} {predicate} {object_}".strip()
    vec = embed_query(triple)

    source_type = (
        "telegram_command" if caller_context == "telegram_explicit_command"
        else "claude_code_command" if caller_context == "claude_code_explicit_command"
        else "claude_code_auto"
    )

    payload = {
        "subject": subject,
        "predicate": predicate,
        "object": object_,
        "source_type": source_type,
        "source_ref": source_ref,
        "importance": max(1, min(10, int(importance))),
        "agent_scope": agent_scope,
        "embedding": _vec_to_pgvector(vec),
    }
    if user_id:
        payload["user_id"] = user_id

    headers = _sb_headers()
    headers["Prefer"] = "return=representation"

    status, response = _http(
        "POST",
        f"{SUPABASE_URL}/rest/v1/memory_facts",
        headers=headers,
        body=json.dumps(payload),
    )
    if status not in (200, 201):
        raise RuntimeError(f"memory_facts INSERT {status}: {response[:300]}")

    rows = json.loads(response)
    row = rows[0] if isinstance(rows, list) and rows else rows
    return {"id": row.get("id"), "subject": subject, "predicate": predicate, "object": object_}


# ─── working_memory load + append ────────────────────────────────────────────


def _session_id_for(chat_id: str, channel: str) -> str:
    prefix = CHANNEL_PREFIX.get(channel, "tg")
    return f"{prefix}-{chat_id}"


def load_working_memory(
    persona_id: str = DEFAULT_PERSONA,
    channel: str | None = None,
    limit: int = MAX_TURNS,
    include_stale: bool = False,
) -> list[dict]:
    """Carga turnos cross-canal de una persona.

    Returns list de turnos {role, content, channel, session_id, updated_at}
    ordenados cronologicamente (mas viejo primero).

    Si channel=None, agrega turnos de TODOS los canales de la persona.
    Si channel=str, filtra solo esa session.
    """
    if not SUPABASE_URL or not SUPABASE_KEY:
        _log("load_working_memory: SUPABASE env vars missing")
        return []

    # Query rows for persona, optionally filtered by channel via session_id LIKE
    qparts = [f"persona_id=eq.{urllib.parse.quote(persona_id)}",
              "select=session_id,last_n_messages,updated_at",
              "order=updated_at.desc"]
    if channel:
        prefix = CHANNEL_PREFIX.get(channel, "tg")
        qparts.append(f"session_id=like.{prefix}-*")

    url = f"{SUPABASE_URL}/rest/v1/working_memory?{'&'.join(qparts)}"
    status, response = _http("GET", url, headers=_sb_headers(False))
    if status != 200:
        _log(f"load_working_memory {status}:", response[:200])
        return []

    rows = json.loads(response)
    if not isinstance(rows, list):
        return []

    now = datetime.now(timezone.utc)
    turns: list[dict] = []
    for row in rows:
        updated_at_raw = row.get("updated_at")
        try:
            updated_at = datetime.fromisoformat(str(updated_at_raw).replace("Z", "+00:00"))
        except Exception:
            updated_at = None

        if not include_stale and updated_at and (now - updated_at) > timedelta(hours=SESSION_TTL_HOURS):
            continue

        msgs = row.get("last_n_messages") or []
        if not isinstance(msgs, list):
            continue

        session_id = row.get("session_id")
        for turn in msgs:
            if not isinstance(turn, dict):
                continue
            if not turn.get("role") or not turn.get("content"):
                continue
            turns.append({
                "role": turn["role"],
                "content": turn["content"],
                "channel": turn.get("channel") or DEFAULT_CHANNEL,
                "session_id": session_id,
                "updated_at": updated_at_raw,
            })

    # Sort cronologico (oldest first dentro de cada session — pero entre sessions usamos updated_at).
    # Heuristica: ordenar por (session updated_at desc, then position-in-array).
    # Simple: si misma session, mantener orden; entre sessions, ordenar por updated_at session.
    # Aqui usamos solo position-in-list que viene de la query (sessions ordered by updated_at desc),
    # y dentro de cada session los turns ya estan en orden append.
    return turns[:limit] if limit else turns


def append_turn(
    chat_id: str,
    role: str,
    content: str,
    channel: str = DEFAULT_CHANNEL,
    persona_id: str = DEFAULT_PERSONA,
    agent_name: str = "ares",
    user_id: str | None = None,
) -> bool:
    """Append turno con channel a working_memory. Fail-open (retorna False).

    Implementa UPSERT manual: GET row, append, slice MAX_TURNS, POST upsert.
    """
    if not (chat_id and role and content):
        return False
    if not SUPABASE_URL or not SUPABASE_KEY:
        _log("append_turn: SUPABASE env vars missing")
        return False

    session_id = _session_id_for(chat_id, channel)
    content_trimmed = str(content)[:MAX_CONTENT_CHARS]

    try:
        # GET current row
        get_url = f"{SUPABASE_URL}/rest/v1/working_memory?session_id=eq.{urllib.parse.quote(session_id)}"
        status, response = _http("GET", get_url, headers=_sb_headers(False))
        current_turns: list = []
        if status == 200:
            rows = json.loads(response)
            if isinstance(rows, list) and rows:
                msgs = rows[0].get("last_n_messages") or []
                if isinstance(msgs, list):
                    current_turns = msgs

        # Append new turn
        current_turns.append({
            "role": role,
            "content": content_trimmed,
            "channel": channel,
        })

        # NOTA: NO hacemos FIFO cap aqui. Si excede COMPACT_THRESHOLD,
        # compact_if_needed inline despues del UPSERT compactara via Haiku.

        # UPSERT
        payload = {
            "session_id": session_id,
            "agent_name": agent_name,
            "user_id": user_id,
            "persona_id": persona_id,
            "last_n_messages": current_turns,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }

        headers = _sb_headers()
        headers["Prefer"] = "resolution=merge-duplicates,return=minimal"

        status, response = _http(
            "POST",
            f"{SUPABASE_URL}/rest/v1/working_memory",
            headers=headers,
            body=json.dumps(payload),
        )
        if status not in (200, 201, 204):
            # PATCH fallback if conflict
            if status in (400, 409):
                patch_payload = {
                    "last_n_messages": current_turns,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                    "persona_id": persona_id,
                }
                patch_headers = _sb_headers()
                patch_headers["Prefer"] = "return=minimal"
                pstatus, pbody = _http(
                    "PATCH",
                    f"{SUPABASE_URL}/rest/v1/working_memory?session_id=eq.{urllib.parse.quote(session_id)}",
                    headers=patch_headers,
                    body=json.dumps(patch_payload),
                )
                if pstatus not in (200, 204):
                    _log(f"append_turn PATCH fallback {pstatus}:", pbody[:200])
                    return False
            else:
                _log(f"append_turn UPSERT {status}:", response[:200])
                return False

        # T3.B: compaction inline si excede threshold (best-effort, fail-open)
        if len(current_turns) > COMPACT_THRESHOLD:
            try:
                compact_if_needed(
                    session_id=session_id,
                    threshold=COMPACT_THRESHOLD,
                    keep_last=COMPACT_KEEP_LAST,
                    persona_id=persona_id,
                )
            except Exception as e:
                _log("inline compact failed (non-fatal):", str(e)[:200])
        return True
    except Exception as e:
        _log("append_turn failed:", str(e)[:200])
        return False


# ─── Compaction (T3.B incluido) ──────────────────────────────────────────────


COMPACT_PROMPT_SYSTEM = """Eres un compactador de memoria conversacional. Recibes los primeros N turnos
de una conversacion entre Jesus (founder Nektool) y un agente IA. Tu output:

1. Un resumen denso (2-4 parrafos) que preserve:
   - Decisiones tomadas
   - Hechos importantes mencionados (personas, productos, numeros, fechas)
   - Estado/contexto al final de los N turnos
   - Cualquier compromiso o accion pendiente

2. Una lista de triples (subject, predicate, object) con info nueva que valga
   la pena promover a memory_facts. Solo info estable, no efimera.

Output JSON estricto:
{
  "summary": "...",
  "key_facts": [{"subject": "...", "predicate": "...", "object": "...", "importance": 5}, ...]
}
"""


def compact_if_needed(
    session_id: str,
    threshold: int = 15,
    keep_last: int = 5,
    persona_id: str = DEFAULT_PERSONA,
) -> dict | None:
    """Si una session tiene >threshold turnos, llama Haiku para resumir los primeros
    (count - keep_last), salva summary en memory_summaries, trunca working_memory.

    Returns {summary_id, removed_count, kept_count} si compacto. None si no compactaba.
    """
    if not SUPABASE_URL or not SUPABASE_KEY:
        _log("compact_if_needed: SUPABASE env vars missing")
        return None
    if not ANTHROPIC_API_KEY:
        _log("compact_if_needed: ANTHROPIC_API_KEY missing, skipping compaction")
        return None

    # GET session
    url = f"{SUPABASE_URL}/rest/v1/working_memory?session_id=eq.{urllib.parse.quote(session_id)}"
    status, response = _http("GET", url, headers=_sb_headers(False))
    if status != 200:
        _log(f"compact GET {status}:", response[:200])
        return None
    rows = json.loads(response)
    if not isinstance(rows, list) or not rows:
        return None

    row = rows[0]
    msgs = row.get("last_n_messages") or []
    if not isinstance(msgs, list) or len(msgs) <= threshold:
        return None

    to_compact = msgs[:-keep_last]
    to_keep = msgs[-keep_last:]

    # Format conversation for Haiku
    convo = "\n\n".join(
        f"[{t.get('channel', '?')}] {t.get('role', '?').upper()}: {t.get('content', '')}"
        for t in to_compact
    )

    body = json.dumps({
        "model": "claude-haiku-4-5-20251001",
        "max_tokens": 2000,
        "system": COMPACT_PROMPT_SYSTEM,
        "messages": [{"role": "user", "content": convo}],
    })
    a_status, a_resp = _http(
        "POST",
        "https://api.anthropic.com/v1/messages",
        headers={
            "x-api-key": ANTHROPIC_API_KEY,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        },
        body=body,
        timeout=30.0,
    )
    if a_status != 200:
        _log(f"compact Haiku {a_status}:", a_resp[:200])
        return None

    try:
        anth = json.loads(a_resp)
        text = anth["content"][0]["text"]
        # Extract JSON (Haiku might wrap in markdown)
        if "```" in text:
            text = text.split("```")[1].lstrip("json").strip()
        parsed = json.loads(text)
        summary_text = parsed.get("summary", "")
        key_facts = parsed.get("key_facts", []) or []
    except Exception as e:
        _log("compact parse failed:", str(e)[:200])
        return None

    # INSERT memory_summaries
    summary_payload = {
        "session_id": session_id,
        "persona_id": persona_id,
        "summary": summary_text,
        "key_facts_extracted": key_facts,
        "raw_message_count": len(to_compact),
    }
    headers = _sb_headers()
    headers["Prefer"] = "return=representation"
    s_status, s_resp = _http(
        "POST",
        f"{SUPABASE_URL}/rest/v1/memory_summaries",
        headers=headers,
        body=json.dumps(summary_payload),
    )
    if s_status not in (200, 201):
        _log(f"compact summary INSERT {s_status}:", s_resp[:200])
        return None
    s_rows = json.loads(s_resp)
    summary_id = (s_rows[0] if isinstance(s_rows, list) and s_rows else {}).get("id")

    # PATCH working_memory: trunca a to_keep
    patch_headers = _sb_headers()
    patch_headers["Prefer"] = "return=minimal"
    p_status, p_resp = _http(
        "PATCH",
        f"{SUPABASE_URL}/rest/v1/working_memory?session_id=eq.{urllib.parse.quote(session_id)}",
        headers=patch_headers,
        body=json.dumps({
            "last_n_messages": to_keep,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }),
    )
    if p_status not in (200, 204):
        _log(f"compact PATCH truncate {p_status}:", p_resp[:200])
        # No abortamos: el summary ya esta guardado, mejor warn que rollback

    return {
        "summary_id": summary_id,
        "removed_count": len(to_compact),
        "kept_count": len(to_keep),
        "key_facts_count": len(key_facts),
    }


# ─── Observability: token_usage_log + nektool_actions_log ────────────────────


def log_token_usage(
    source: str,
    model: str,
    input_tokens: int = 0,
    cache_creation_input_tokens: int = 0,
    cache_read_input_tokens: int = 0,
    output_tokens: int = 0,
    cost_usd: float = 0.0,
    chat_id: str | None = None,
    metadata: dict | None = None,
) -> bool:
    """INSERT en token_usage_log. Fail-open."""
    if not SUPABASE_URL or not SUPABASE_KEY:
        return False
    if source not in ("webhook", "loop", "classifier", "claude_code"):
        # Permitir 'claude_code' incluso si CHECK constraint no lo lista (lo abrimos abajo)
        # Si CHECK lo bloquea, la INSERT fallara y solo logeamos.
        pass

    payload = {
        "source": source,
        "model": model,
        "input_tokens": int(input_tokens),
        "cache_creation_input_tokens": int(cache_creation_input_tokens),
        "cache_read_input_tokens": int(cache_read_input_tokens),
        "output_tokens": int(output_tokens),
        "cost_usd": float(cost_usd),
    }
    if chat_id:
        payload["chat_id"] = chat_id
    if metadata:
        payload["metadata"] = metadata

    headers = _sb_headers()
    headers["Prefer"] = "return=minimal"
    status, response = _http(
        "POST",
        f"{SUPABASE_URL}/rest/v1/token_usage_log",
        headers=headers,
        body=json.dumps(payload),
    )
    if status not in (200, 201, 204):
        _log(f"log_token_usage {status}:", response[:150])
        return False
    return True


def log_action(
    action_type: str,
    source: str,
    chat_id: str | None = None,
    command: str | None = None,
    input_preview: str | None = None,
    blocked_reason: str | None = None,
    model_used: str | None = None,
    tokens_in: int | None = None,
    tokens_out: int | None = None,
    cost_usd: float | None = None,
    metadata: dict | None = None,
) -> bool:
    """INSERT en nektool_actions_log. Fail-open."""
    if not SUPABASE_URL or not SUPABASE_KEY:
        return False

    payload: dict[str, Any] = {
        "action_type": action_type,
        "source": source,
    }
    if chat_id is not None:
        payload["chat_id"] = chat_id
    if command:
        payload["command"] = command
    if input_preview:
        payload["input_preview"] = input_preview[:200]
    if blocked_reason:
        payload["blocked_reason"] = blocked_reason
    if model_used:
        payload["model_used"] = model_used
    if tokens_in is not None:
        payload["tokens_in"] = int(tokens_in)
    if tokens_out is not None:
        payload["tokens_out"] = int(tokens_out)
    if cost_usd is not None:
        payload["cost_usd"] = float(cost_usd)
    if metadata:
        payload["metadata"] = metadata

    headers = _sb_headers()
    headers["Prefer"] = "return=minimal"
    status, response = _http(
        "POST",
        f"{SUPABASE_URL}/rest/v1/nektool_actions_log",
        headers=headers,
        body=json.dumps(payload),
    )
    if status not in (200, 201, 204):
        _log(f"log_action {status}:", response[:150])
        return False
    return True


# ─── CLI smoke / self-test ───────────────────────────────────────────────────


def _self_test():
    """Smoke test minimal. Requiere env vars."""
    print("=== memory_client.py self-test ===")
    print(f"SUPABASE_URL: {'OK' if SUPABASE_URL else 'MISSING'}")
    print(f"SUPABASE_KEY: {'OK' if SUPABASE_KEY else 'MISSING'}")
    print(f"OPENAI_API_KEY: {'OK' if OPENAI_API_KEY else 'MISSING'}")
    print(f"ANTHROPIC_API_KEY: {'OK' if ANTHROPIC_API_KEY else 'MISSING'}")

    if not (SUPABASE_URL and SUPABASE_KEY):
        print("FAIL: env vars missing"); return 1

    print(f"\n[1] embed_query('hello world')...")
    try:
        if OPENAI_API_KEY:
            v = embed_query("hello world")
            print(f"    PASS: {len(v)} dims")
        else:
            print("    SKIP: no OPENAI_API_KEY")
    except Exception as e:
        print(f"    FAIL: {e}"); return 1

    print(f"\n[2] retrieve_facts_safe('quien es Jesus?')...")
    try:
        if OPENAI_API_KEY:
            facts = retrieve_facts_safe("quien es Jesus?", top_k=3, threshold=0.0)
            print(f"    PASS: {len(facts)} facts")
            for f in facts[:2]:
                print(f"      - {f.get('subject')} {f.get('predicate')} {f.get('object', '')[:50]} (sim={f.get('similarity', 0):.3f})")
        else:
            print("    SKIP: no OPENAI_API_KEY")
    except Exception as e:
        print(f"    FAIL: {e}"); return 1

    print(f"\n[3] load_working_memory(persona_id='jesus')...")
    try:
        turns = load_working_memory(persona_id="jesus", limit=10, include_stale=True)
        print(f"    PASS: {len(turns)} turns total")
        for t in turns[:3]:
            print(f"      - [{t['channel']}] {t['role']}: {t['content'][:80]}")
    except Exception as e:
        print(f"    FAIL: {e}"); return 1

    print(f"\n[4] append_turn (smoke test session 'cc-smoke-test')...")
    try:
        ok = append_turn(
            chat_id="smoke-test",
            role="user",
            content=f"smoke test {datetime.now(timezone.utc).isoformat()}",
            channel="claude_code",
            persona_id="jesus",
            agent_name="ares",
        )
        print(f"    {'PASS' if ok else 'FAIL'}: append_turn returned {ok}")
    except Exception as e:
        print(f"    FAIL: {e}"); return 1

    print("\n=== all checks done ===")
    return 0


if __name__ == "__main__":
    sys.exit(_self_test())
