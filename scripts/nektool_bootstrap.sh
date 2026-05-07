#!/usr/bin/env bash
# Nektool bot bootstrap: prepares /repo/nektool on bot/main, then exec bot.
# Idempotent: safe to run on every container start.
set -euo pipefail

REPO_DIR="${NEKTOOL_REPO_DIR:-/data/repo/nektool}"
GIT_REMOTE="${NEKTOOL_GIT_REMOTE:-https://github.com/jesusdstn/nektool.git}"
GIT_BRANCH="${NEKTOOL_GIT_BRANCH:-bot/main}"
DB_DIR="${NEKTOOL_DB_DIR:-/data/db}"

log() { echo "[bootstrap] $*"; }

mkdir -p "${DB_DIR}"
mkdir -p "$(dirname "${REPO_DIR}")"

# Allow git operations on the volume regardless of UID mismatches.
git config --global --add safe.directory '*' >/dev/null
git config --global user.name "Ares (bot)"
git config --global user.email "ares@nektool.com"
git config --global init.defaultBranch main
git config --global pull.rebase false
git config --global advice.detachedHead false

if [[ -z "${GITHUB_TOKEN:-}" ]]; then
  log "WARN: GITHUB_TOKEN not set; clone/fetch may fail for private repos."
  AUTH_REMOTE="${GIT_REMOTE}"
else
  # Embed token only at runtime; never persist via remote.set-url.
  AUTH_REMOTE="${GIT_REMOTE/https:\/\//https://x-access-token:${GITHUB_TOKEN}@}"
fi

if [[ ! -d "${REPO_DIR}/.git" ]]; then
  log "Cloning ${GIT_REMOTE} -> ${REPO_DIR} (branch=${GIT_BRANCH})"
  mkdir -p "$(dirname "${REPO_DIR}")"
  git clone --branch "${GIT_BRANCH}" "${AUTH_REMOTE}" "${REPO_DIR}" || {
    log "Branch ${GIT_BRANCH} not found; cloning default and creating branch locally."
    git clone "${AUTH_REMOTE}" "${REPO_DIR}"
    cd "${REPO_DIR}"
    git checkout -B "${GIT_BRANCH}"
  }
else
  log "Repo exists; syncing ${GIT_BRANCH}"
  cd "${REPO_DIR}"
  # Update remote URL only in-memory by passing it to fetch
  git fetch --prune "${AUTH_REMOTE}" "+refs/heads/*:refs/remotes/origin/*" || log "fetch failed (offline?)"
  git checkout -B "${GIT_BRANCH}" "origin/${GIT_BRANCH}" 2>/dev/null || git checkout -B "${GIT_BRANCH}"
  git reset --hard "origin/${GIT_BRANCH}" 2>/dev/null || log "no upstream reset (first run on new branch)"
fi

# Hard rule: never operate on main.
cd "${REPO_DIR}"
CURRENT="$(git rev-parse --abbrev-ref HEAD)"
if [[ "${CURRENT}" == "main" || "${CURRENT}" == "master" ]]; then
  log "ERROR: bot ended up on '${CURRENT}'. Forcing ${GIT_BRANCH}."
  git checkout -B "${GIT_BRANCH}"
fi

log "Repo ready at ${REPO_DIR} on $(git rev-parse --abbrev-ref HEAD) @ $(git rev-parse --short HEAD)"
log "Starting Nektool channels bot..."

cd /app
exec python -m src.main
