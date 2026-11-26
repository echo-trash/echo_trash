#!/usr/bin/env python3
"""Simple 1-hour passive git sync notifier for Echo Trash.

- Fetches `origin` at most once per hour (3600s) in the background (or uses
  whatever `git fetch` / `git pull` the user already ran).
- Simply checks unmerged commit messages on `origin/main` (and `@{u}` if set)
  and notifies once per conversation when new commits appear.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
STATE_FILE = REPO_ROOT / ".git" / "echo_trash_sync_state.json"
FETCH_INTERVAL_SEC = 3600  # 1시간 간격


def _git(*args: str, timeout: float = 3.0) -> subprocess.CompletedProcess[str]:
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
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {"last_fetch_ts": 0.0, "notified": {}}


def _save_state(state: dict) -> None:
    try:
        notified = state.get("notified", {})
        if len(notified) > 50:
            state["notified"] = dict(list(notified.items())[-50:])
        STATE_FILE.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass


def _check_unmerged_commits() -> tuple[str, list[str]]:
    refs = ["refs/remotes/origin/main"]
    up = _git("rev-parse", "--symbolic-full-name", "@{u}")
    if up.returncode == 0 and up.stdout.strip() and up.stdout.strip() not in refs:
        refs.append(up.stdout.strip())

    seen_shas: list[str] = []
    commits: list[str] = []
    for ref in refs:
        rev = _git("rev-parse", ref)
        if rev.returncode != 0 or not rev.stdout.strip():
            continue
        seen_shas.append(rev.stdout.strip()[:12])
        log_res = _git("log", "--oneline", "-n", "5", f"HEAD..{ref}")
        for line in log_res.stdout.splitlines():
            line = line.strip()
            if line and line not in commits:
                commits.append(line)

    return "|".join(seen_shas), commits


def main() -> int:
    try:
        raw = "" if "--cli" in sys.argv else sys.stdin.read()
        payload = json.loads(raw) if raw.strip() else {}
        conv_id = str(payload.get("conversationId") or "default")

        state = _load_state()
        now = time.time()
        if "--cli" in sys.argv or (now - float(state.get("last_fetch_ts") or 0.0) >= FETCH_INTERVAL_SEC):
            if _git("fetch", "--quiet", "origin", timeout=3.0).returncode == 0:
                state["last_fetch_ts"] = now
                _save_state(state)

        state_key, commits = _check_unmerged_commits()
        if "--cli" in sys.argv:
            if commits:
                print("원격 미반영 커밋:\n" + "\n".join(f"  - {c}" for c in commits))
            else:
                print("원격 미반영 커밋 없음 (최신 상태)")
            return 0

        notified = state.setdefault("notified", {})
        if not commits or notified.get(conv_id) == state_key:
            print("{}")
            return 0

        notified[conv_id] = state_key
        _save_state(state)
        msg = (
            "[TEAM_SYNC_NOTICE] 원격 저장소에 아직 반영하지 않은 새 커밋이 있습니다:\n"
            + "\n".join(f"  - {c}" for c in commits)
            + "\n지침: 커밋 메시지를 바탕으로 새로 올라온 작업 내용(특히 `docs/` 문서나 노션 페이지 업데이트 언급이 있다면 해당 문서·노션 확인 권장)을 팀원에게 가볍게 안내하고, 필요시 `git pull` / `merge` 여부를 물어보세요."
        )
        print(json.dumps({"injectSteps": [{"systemMessage": {"systemMessage": msg}}]}, ensure_ascii=False))
        return 0
    except Exception:
        if "--cli" not in sys.argv:
            print("{}")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
