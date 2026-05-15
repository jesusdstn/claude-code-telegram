"""Action executor (S16) — handlers por action_type para acciones VoBo-aprobadas.

Cuando Jesus aprueba un pending_vobo, el callback dispara `execute_action(type, payload)`.
Cada handler retorna dict: {success: bool, summary: str, refs: dict}.

Boundaries enforced (ADR-019):
- Solo ejecuta types en HANDLERS dict (whitelist explícito)
- Cada handler audita a nektool_actions_log con full payload
- Failures retornan success=False, NO raise

Handlers iniciales (S16):
- send_email_resend     · Resend REST · email outbound
- file_write_external   · Write archivo en path no-allowlist via Bash externo (raro)
- git_commit_push       · Bash: git add + commit + push en repo arbitrario
- vercel_deploy         · Bash: vercel --prod en project
- fly_deploy            · Bash: flyctl deploy -a app
- notify_telegram       · Manda mensaje extra al chat (low-stakes)

Futuros (S17):
- linkedin_send_message
- workana_send_proposal
- gmail_send_reply
"""
from __future__ import annotations

import json
import os
import subprocess
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any, Callable

import structlog

logger = structlog.get_logger()


# ──────────────────────────────────────────────────────────────────────────────
# Audit log helper
# ──────────────────────────────────────────────────────────────────────────────


def _audit(action_type: str, payload: dict[str, Any], result: dict[str, Any]) -> None:
    """Insert a row to nektool_actions_log (best effort, fail silent)."""
    sb_url = os.environ.get("SUPABASE_URL", "").rstrip("/")
    sb_key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "").strip()
    if not (sb_url and sb_key):
        return
    body = {
        "actor": "vobo_executor",
        "action": action_type,
        "params": json.dumps(payload)[:2000],
        "result": json.dumps(result)[:2000],
        "ran_at": datetime.now(timezone.utc).isoformat(),
    }
    req = urllib.request.Request(
        f"{sb_url}/rest/v1/nektool_actions_log",
        method="POST",
        headers={
            "apikey": sb_key,
            "Authorization": f"Bearer {sb_key}",
            "Content-Type": "application/json",
            "Prefer": "return=minimal",
        },
        data=json.dumps(body).encode(),
    )
    try:
        urllib.request.urlopen(req, timeout=10).read()
    except Exception as e:
        logger.warning("action_executor.audit failed", error=str(e))


# ──────────────────────────────────────────────────────────────────────────────
# Handlers (whitelist)
# ──────────────────────────────────────────────────────────────────────────────


def _send_email_resend(payload: dict[str, Any]) -> dict[str, Any]:
    """Envía email via Resend REST.

    Payload: {to, subject, body_text, body_html?, from?, reply_to?}
    """
    api_key = os.environ.get("RESEND_API_KEY", "").strip()
    if not api_key:
        return {"success": False, "summary": "RESEND_API_KEY missing"}

    to = payload.get("to", "")
    subject = payload.get("subject", "")
    body_text = payload.get("body_text", "")
    body_html = payload.get("body_html", "")
    from_addr = payload.get("from", "pulse@nektool.com")
    reply_to = payload.get("reply_to")

    if not (to and subject and (body_text or body_html)):
        return {"success": False, "summary": "missing to/subject/body"}

    body = {
        "from": from_addr,
        "to": [to] if isinstance(to, str) else to,
        "subject": subject,
    }
    if body_text:
        body["text"] = body_text
    if body_html:
        body["html"] = body_html
    if reply_to:
        body["reply_to"] = reply_to

    req = urllib.request.Request(
        "https://api.resend.com/emails",
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        data=json.dumps(body).encode(),
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            data = json.loads(r.read())
            msg_id = data.get("id", "")
            return {
                "success": True,
                "summary": f"email sent to {to} · msg_id={msg_id}",
                "refs": {"resend_id": msg_id},
            }
    except urllib.error.HTTPError as e:
        err = e.read().decode("utf-8", errors="replace")[:500]
        return {"success": False, "summary": f"resend {e.code}: {err}"}
    except Exception as e:
        return {"success": False, "summary": f"resend error: {e}"}


def _notify_telegram(payload: dict[str, Any]) -> dict[str, Any]:
    """Manda mensaje extra a Telegram. Payload: {text, chat_id?}"""
    tg_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = payload.get("chat_id") or os.environ.get("TELEGRAM_CHAT_ID", "")
    text = payload.get("text", "")
    if not (tg_token and chat_id and text):
        return {"success": False, "summary": "missing token/chat_id/text"}

    body = {"chat_id": chat_id, "text": text[:4000]}
    req = urllib.request.Request(
        f"https://api.telegram.org/bot{tg_token}/sendMessage",
        method="POST",
        headers={"Content-Type": "application/json"},
        data=json.dumps(body).encode(),
    )
    try:
        urllib.request.urlopen(req, timeout=15).read()
        return {"success": True, "summary": f"telegram sent: {text[:80]}"}
    except Exception as e:
        return {"success": False, "summary": f"telegram error: {e}"}


def _run_bash_safe(cmd: list[str], cwd: str | None = None,
                   timeout: int = 120) -> dict[str, Any]:
    """Run bash con timeout y capture output. Para deploy/git handlers."""
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd,
            check=False,
        )
        return {
            "returncode": result.returncode,
            "stdout": (result.stdout or "")[-1500:],
            "stderr": (result.stderr or "")[-1500:],
        }
    except subprocess.TimeoutExpired:
        return {"returncode": -1, "stdout": "", "stderr": "timeout"}
    except Exception as e:
        return {"returncode": -1, "stdout": "", "stderr": str(e)}


def _git_commit_push(payload: dict[str, Any]) -> dict[str, Any]:
    """git add + commit + push. Payload: {repo_path, message, files: [paths]?, branch?}"""
    repo = payload.get("repo_path", "").strip()
    message = payload.get("message", "").strip()
    files = payload.get("files") or []
    branch = payload.get("branch", "main").strip()

    if not (repo and message):
        return {"success": False, "summary": "missing repo_path/message"}
    if not os.path.isdir(os.path.join(repo, ".git")):
        return {"success": False, "summary": f"not a git repo: {repo}"}

    # Stage
    if files:
        add_result = _run_bash_safe(["git", "add"] + files, cwd=repo)
    else:
        add_result = _run_bash_safe(["git", "add", "-A"], cwd=repo)
    if add_result["returncode"] != 0:
        return {"success": False, "summary": f"git add failed: {add_result['stderr']}"}

    # Commit
    commit_result = _run_bash_safe(["git", "commit", "-m", message], cwd=repo)
    if commit_result["returncode"] != 0:
        return {"success": False,
                "summary": f"git commit failed: {commit_result['stderr']}"}

    # Push
    push_result = _run_bash_safe(["git", "push", "origin", branch], cwd=repo,
                                  timeout=60)
    if push_result["returncode"] != 0:
        return {"success": False,
                "summary": f"git push failed: {push_result['stderr']}"}

    return {
        "success": True,
        "summary": f"committed + pushed to {branch}",
        "refs": {"stdout": commit_result["stdout"][:500]},
    }


def _vercel_deploy(payload: dict[str, Any]) -> dict[str, Any]:
    """vercel --prod en project. Payload: {project, cwd?}"""
    project = payload.get("project", "").strip()
    cwd = payload.get("cwd", "").strip() or None
    if not project:
        return {"success": False, "summary": "missing project"}

    # Note: requires VERCEL_TOKEN env var in container
    result = _run_bash_safe(
        ["vercel", "--prod", "--yes", "--scope", "nektools-projects",
         "--token", os.environ.get("VERCEL_TOKEN", "")],
        cwd=cwd, timeout=300,
    )
    if result["returncode"] != 0:
        return {"success": False, "summary": f"vercel failed: {result['stderr'][:500]}"}
    return {"success": True,
            "summary": f"deployed {project}: {result['stdout'][-300:]}",
            "refs": {"stdout": result["stdout"][-1000:]}}


def _fly_deploy(payload: dict[str, Any]) -> dict[str, Any]:
    """flyctl deploy -a app. Payload: {app, cwd?, remote?}"""
    app = payload.get("app", "").strip()
    cwd = payload.get("cwd", "").strip() or None
    remote = payload.get("remote", True)
    if not app:
        return {"success": False, "summary": "missing app"}

    cmd = ["flyctl", "deploy", "-a", app]
    if remote:
        cmd.append("--remote-only")
    result = _run_bash_safe(cmd, cwd=cwd, timeout=600)
    if result["returncode"] != 0:
        return {"success": False, "summary": f"fly failed: {result['stderr'][:500]}"}
    return {"success": True,
            "summary": f"deployed fly app {app}",
            "refs": {"stdout": result["stdout"][-1000:]}}


# ──────────────────────────────────────────────────────────────────────────────
# Registry
# ──────────────────────────────────────────────────────────────────────────────


HANDLERS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "send_email_resend": _send_email_resend,
    "notify_telegram": _notify_telegram,
    "git_commit_push": _git_commit_push,
    "vercel_deploy": _vercel_deploy,
    "fly_deploy": _fly_deploy,
}


def execute_action(action_type: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Dispatch a action_type a su handler. Audita siempre.

    Retorna {success, summary, refs?}. Nunca raise.
    """
    handler = HANDLERS.get(action_type)
    if not handler:
        result = {"success": False,
                  "summary": f"unknown action_type: {action_type}"}
        _audit(action_type, payload, result)
        return result

    try:
        result = handler(payload)
    except Exception as e:
        result = {"success": False, "summary": f"handler raised: {e}"}

    _audit(action_type, payload, result)
    return result
