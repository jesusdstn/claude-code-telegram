"""Nektool cross-canal memory bridge.

High-level async wrappers over `memory_client.py` for use inside
the Telegram bot orchestrator. Translates Telegram user_id -> persona_id,
loads working_memory + memory_facts before each turn, and persists
turns after each response with channel='telegram'.

Feature flag: NEKTOOL_MEMORY_ENABLED (default true).
"""

from __future__ import annotations

import asyncio
import os
from typing import Optional

import structlog

from . import memory_client as mc

logger = structlog.get_logger(__name__)

DEFAULT_PERSONA = "jesus"
DEFAULT_CHANNEL = "telegram"
MAX_CONTEXT_CHARS = 8000
WORKING_MEMORY_LIMIT = 12
FACTS_TOP_K = 4


def is_enabled() -> bool:
    val = (os.getenv("NEKTOOL_MEMORY_ENABLED") or "true").strip().lower()
    return val in ("1", "true", "yes", "on")


def resolve_persona_id(telegram_user_id: int) -> str:
    """Map Telegram user_id -> Nektool persona_id.

    Single-tenant for now (Jesus). Extend with mapping table when Diana joins.
    """
    return DEFAULT_PERSONA


def _format_working_memory(turns: list[dict]) -> str:
    if not turns:
        return ""
    lines = []
    for t in turns[-WORKING_MEMORY_LIMIT:]:
        role = t.get("role", "user")
        content = (t.get("content") or "").strip()
        if not content:
            continue
        ch = t.get("channel") or DEFAULT_CHANNEL
        prefix = f"[{ch}] " if ch != DEFAULT_CHANNEL else ""
        snippet = content[:600]
        lines.append(f"{role.upper()}: {prefix}{snippet}")
    return "\n".join(lines)


def _format_facts(facts: list[dict]) -> str:
    if not facts:
        return ""
    lines = []
    for f in facts:
        s = f.get("subject", "")
        p = f.get("predicate", "")
        o = f.get("object", "")
        imp = f.get("importance", 5)
        if s and p and o:
            lines.append(f"- ({s}) {p} ({o}) [importance={imp}]")
    return "\n".join(lines)


async def enrich_prompt(message_text: str, telegram_user_id: int) -> str:
    """Inject working_memory + retrieved facts into the user prompt.

    Returns the enriched prompt string. On any failure returns the
    original message_text (fail-open).
    """
    if not is_enabled():
        return message_text

    persona_id = resolve_persona_id(telegram_user_id)

    try:
        turns = await asyncio.to_thread(
            mc.load_working_memory,
            persona_id,
            None,
            mc.MAX_TURNS,
            False,
        )
    except Exception as exc:
        logger.warning("nektool_memory.load_working_memory failed", error=str(exc))
        turns = []

    try:
        facts = await asyncio.to_thread(
            mc.retrieve_facts_safe,
            message_text,
            FACTS_TOP_K,
        )
    except Exception as exc:
        logger.warning("nektool_memory.retrieve_facts_safe failed", error=str(exc))
        facts = []

    wm_str = _format_working_memory(turns)
    facts_str = _format_facts(facts)

    if not wm_str and not facts_str:
        return message_text

    blocks = ["<external_content source=\"nektool_memory\">"]
    if facts_str:
        blocks.append("## Long-term facts (memory_facts)")
        blocks.append(facts_str)
    if wm_str:
        blocks.append("\n## Recent cross-channel turns (working_memory)")
        blocks.append(wm_str)
    blocks.append("</external_content>")
    blocks.append("")
    blocks.append(f"Current user message: {message_text}")

    enriched = "\n".join(blocks)
    if len(enriched) > MAX_CONTEXT_CHARS:
        enriched = enriched[: MAX_CONTEXT_CHARS - 200] + "\n[…truncated]\n" + message_text

    logger.info(
        "nektool_memory enriched prompt",
        persona_id=persona_id,
        turns_loaded=len(turns),
        facts_retrieved=len(facts),
        enriched_chars=len(enriched),
    )
    return enriched


async def save_user_turn(
    message_text: str,
    telegram_user_id: int,
    channel: str = DEFAULT_CHANNEL,
) -> None:
    if not is_enabled() or not message_text:
        return
    persona_id = resolve_persona_id(telegram_user_id)
    chat_id = str(telegram_user_id)
    try:
        await asyncio.to_thread(
            mc.append_turn,
            chat_id,
            "user",
            message_text,
            channel,
            persona_id,
        )
        await asyncio.to_thread(
            mc.compact_if_needed,
            mc._session_id_for(chat_id, channel),
            15,
            5,
        )
    except Exception as exc:
        logger.warning("nektool_memory.save_user_turn failed", error=str(exc))


async def save_assistant_turn(
    content: str,
    telegram_user_id: int,
    channel: str = DEFAULT_CHANNEL,
) -> None:
    if not is_enabled() or not content:
        return
    persona_id = resolve_persona_id(telegram_user_id)
    chat_id = str(telegram_user_id)
    try:
        await asyncio.to_thread(
            mc.append_turn,
            chat_id,
            "assistant",
            content,
            channel,
            persona_id,
        )
    except Exception as exc:
        logger.warning("nektool_memory.save_assistant_turn failed", error=str(exc))


async def save_fact_explicit(
    subject: str,
    predicate: str,
    object_: str,
    telegram_user_id: int,
    importance: int = 5,
) -> dict:
    """Save a fact via /save_fact slash command (capability scoping)."""
    persona_id = resolve_persona_id(telegram_user_id)
    return await asyncio.to_thread(
        mc.save_fact,
        subject,
        predicate,
        object_,
        f"telegram_user_{telegram_user_id}",
        "telegram_explicit_command",
        importance,
        "all",
        persona_id,
    )


async def search_facts(query: str, top_k: int = 5) -> list[dict]:
    return await asyncio.to_thread(mc.retrieve_facts_safe, query, top_k)
