#!/usr/bin/env python3
"""Lightweight, zero-token-waste team sync checker for Echo Trash.

- Used automatically by Antigravity `.agents/hooks.json` (`PreInvocation`).
- Emits `{}` (0 tokens) whenever `HEAD` already includes `origin/main` or the
  current conversation was already notified about the latest `origin/main` SHA.
- Throttles `git fetch` (30s on new conversation, 180s mid-conversation, 3s timeout)
  so normal turns take <15ms locally with zero LLM tool calls.
- Run manually with `--cli` in environments without lifecycle hooks.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
STATE_FILE = REPO_ROOT / ".git" / "echo_trash_sync_state.json"

NEW_CONV_COOLDOWN_SEC = 30
MID_CONV_COOLDOWN_SEC = 180
FETCH_TIMEOUT_SEC = 3.0
MAX_TRACKED_CONVS = 50

CRITICAL_PREFIXES = (
    "AGENTS.md",
    "docs/",
    "src/common_interfaces/",
    "scripts/",
    ".agents/",
)


def _git(*args: str, timeout: float = 2.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _load_state() -> dict:
    try:
        if STATE_FILE.is_file():
            data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {"last_fetch_ts": 0.0, "notified": {}}


def _save_state(state: dict) -> None:
    try:
        notified = state.get("notified", {})
        if isinstance(notified, dict) and len(notified) > MAX_TRACKED_CONVS:
            keep_keys = list(notified.keys())[-MAX_TRACKED_CONVS:]
            state["notified"] = {k: notified[k] for k in keep_keys}
        STATE_FILE.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass


def _collect_update_summary() -> tuple[str | None, str]:
    rev = _git("rev-parse", "refs/remotes/origin/main")
    if rev.returncode != 0:
        return None, ""
    remote_sha = rev.stdout.strip()
    if not remote_sha:
        return None, ""

    # Exit code 0 means origin/main is already an ancestor of HEAD (nothing missing).
    anc = _git("merge-base", "--is-ancestor", "refs/remotes/origin/main", "HEAD")
    if anc.returncode == 0:
        return remote_sha, ""

    commits_res = _git("log", "--oneline", "-n", "5", "HEAD..refs/remotes/origin/main")
    commits = [line.strip() for line in commits_res.stdout.splitlines() if line.strip()]
    if not commits:
        return remote_sha, ""

    diff_res = _git("diff", "--name-only", "HEAD...refs/remotes/origin/main")
    changed_files = [f.strip() for f in diff_res.stdout.splitlines() if f.strip()]

    critical_files = [f for f in changed_files if f.startswith(CRITICAL_PREFIXES)]
    other_files = [f for f in changed_files if not f.startswith(CRITICAL_PREFIXES)]

    branch_res = _git("branch", "--show-current")
    cur_branch = branch_res.stdout.strip() or "HEAD"

    lines = [
        f"[TEAM_SYNC_NOTICE] 원격 `origin/main`({remote_sha[:7]})에 현재 브랜치(`{cur_branch}`)에 아직 반영되지 않은 업데이트가 있습니다.",
        "최근 커밋:",
        *[f"  - {c}" for c in commits],
    ]
    if critical_files:
        lines.append(f"변경된 공용/핵심 파일 ({len(critical_files)}개): {', '.join(critical_files[:8])}")
    if other_files:
        lines.append(f"기타 파트 변경 파일 ({len(other_files)}개): {', '.join(other_files[:6])}")

    lines.append(
        "지침: 답변 첫머리에 위 변경 요약을 팀원에게 2~3줄로 먼저 보고하고, "
        "공용 문서/인터페이스 변경이 있으면 병합(`git pull origin main` 또는 작업 브랜치에서 `git merge origin/main`) 여부를 확인하세요. "
        "토큰 절약을 위해 전체 문서를 다시 읽지 말고, 현재 작업과 관련된 파일만 `git diff HEAD..origin/main -- <파일>`로 확인하세요."
    )
    return remote_sha, "\n".join(lines)


def run_cli() -> int:
    _git("fetch", "--quiet", "origin", "main", timeout=FETCH_TIMEOUT_SEC)
    _, summary = _collect_update_summary()
    if summary:
        print(summary)
    else:
        print("[TEAM_SYNC_OK] 현재 브랜치가 이미 최신 origin/main을 포함하고 있습니다.")
    return 0


def run_hook() -> int:
    raw = sys.stdin.read()
    payload = json.loads(raw) if raw.strip() else {}
    conv_id = str(payload.get("conversationId") or "default")

    state = _load_state()
    notified: dict = state.setdefault("notified", {})
    last_fetch_ts = float(state.get("last_fetch_ts") or 0.0)
    now = time.time()

    cooldown = NEW_CONV_COOLDOWN_SEC if conv_id not in notified else MID_CONV_COOLDOWN_SEC
    if now - last_fetch_ts >= cooldown:
        fetch_res = _git("fetch", "--quiet", "origin", "main", timeout=FETCH_TIMEOUT_SEC)
        if fetch_res.returncode == 0:
            state["last_fetch_ts"] = now

    remote_sha, summary = _collect_update_summary()
    if not remote_sha or not summary:
        # Up to date: clear stale notification hash if HEAD caught up, emit 0 tokens.
        if conv_id in notified and remote_sha:
            notified[conv_id] = remote_sha
            _save_state(state)
        elif now != last_fetch_ts:
            _save_state(state)
        print("{}")
        return 0

    if notified.get(conv_id) == remote_sha:
        # Already reported this exact origin/main commit in this conversation -> 0 tokens.
        _save_state(state)
        print("{}")
        return 0

    notified[conv_id] = remote_sha
    _save_state(state)
    out = {
        "injectSteps": [
            {
                "systemMessage": {
                    "systemMessage": summary,
                }
            }
        ]
    }
    print(json.dumps(out, ensure_ascii=False))
    return 0


def main() -> int:
    try:
        if "--cli" in sys.argv:
            return run_cli()
        return run_hook()
    except Exception:
        # Never block or fail a teammate's turn on unexpected git/network issues.
        if "--cli" not in sys.argv:
            print("{}")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
