#!/usr/bin/env python3
"""5-minute local git sync & [PR] commit notifier for Echo Trash.

1. Background watcher (`--daemon`):
   - Automatically spawned once per workspace (protected by `fcntl.flock` on
     `.git/echo_trash_sync_daemon.lock`) when the agent hook or `--cli` runs.
   - Fetches `origin` every 5 minutes (300s) using 0 LLM tokens.
   - Pops up an Ubuntu desktop notification (`notify-send`) when:
     a) `origin/main` (or upstream `@{u}`) has new unmerged commits, or
     b) Any remote dev branch (`origin/*`) has an unmerged `[PR]` commit.
2. Agent PreInvocation hook (default mode):
   - Injects `[TEAM_SYNC_NOTICE]` once per conversation whenever new `main`
     updates or remote `[PR]` commits are detected, so the agent can explain
     and help merge them immediately.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
GIT_DIR = REPO_ROOT / ".git"
STATE_FILE = GIT_DIR / "echo_trash_sync_state.json"
LOCK_FILE = GIT_DIR / "echo_trash_sync_daemon.lock"
FETCH_INTERVAL_SEC = 300  # 5분 주기
PR_KEYWORD_RE = re.compile(r"\[(PR|리뷰요청|통합요청|머지요청)\]", re.IGNORECASE)


def _git(*args: str, timeout: float = 5.0) -> subprocess.CompletedProcess[str]:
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
    return {
        "last_fetch_ts": 0.0,
        "desktop_notified_main_key": "",
        "desktop_notified_pr_key": "",
        "notified": {},
    }


def _save_state(state: dict) -> None:
    try:
        notified = state.get("notified", {})
        if len(notified) > 50:
            state["notified"] = dict(list(notified.items())[-50:])
        STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def _check_unmerged_main_commits() -> tuple[str, list[str]]:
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


def _is_lead_machine() -> bool:
    """Return True only on the project lead's machine."""
    role = _git("config", "--get", "echo-trash.role").stdout.strip().lower()
    if role:
        return role == "lead"
    user_name = _git("config", "--get", "user.name").stdout.strip().lower()
    user_email = _git("config", "--get", "user.email").stdout.strip().lower()
    return user_name in ("jsbzzz", "전새벽") or user_email == "wjstoqur8@gmail.com"


def _check_remote_pr_commits() -> tuple[str, list[dict]]:
    """Find unmerged [PR] commits across remote dev branches (Lead machine only)."""
    if not _is_lead_machine():
        return "", []
    refs_res = _git("for-each-ref", "--format=%(refname:short)", "refs/remotes/origin/")
    if refs_res.returncode != 0:
        return "", []

    pr_items: list[dict] = []
    seen_shas: list[str] = []

    for ref in refs_res.stdout.splitlines():
        ref = ref.strip()
        if not ref or ref in ("origin/main", "origin/HEAD", "origin"):
            continue
        branch_name = ref.removeprefix("origin/")
        log_res = _git(
            "log",
            "-n",
            "5",
            "--format=%h%x1f%an%x1f%s%x1f%b%x1e",
            f"refs/remotes/origin/main..refs/remotes/{ref}",
        )
        if log_res.returncode != 0 or not log_res.stdout.strip():
            continue
        for entry in log_res.stdout.split("\x1e"):
            entry = entry.strip()
            if not entry:
                continue
            parts = entry.split("\x1f")
            if len(parts) < 3:
                continue
            sha, author, subject = parts[0].strip(), parts[1].strip(), parts[2].strip()
            body = parts[3].strip() if len(parts) > 3 else ""
            if not PR_KEYWORD_RE.search(subject) and not PR_KEYWORD_RE.search(body):
                continue
            if sha not in seen_shas:
                seen_shas.append(sha)
                pr_items.append(
                    {
                        "sha": sha,
                        "branch": branch_name,
                        "author": author,
                        "subject": subject,
                        "body": body,
                    }
                )

    return "|".join(seen_shas), pr_items


def _send_desktop_notification(title: str, body: str, urgency: str = "normal") -> None:
    notify_bin = shutil.which("notify-send")
    if not notify_bin:
        return
    try:
        subprocess.run(
            [
                notify_bin,
                "-a",
                "Echo Trash Git Sync",
                "-u",
                urgency,
                "-t",
                "12000",
                title,
                body,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=3.0,
            check=False,
        )
    except Exception:
        pass


def _maybe_notify_desktop(state: dict, main_key: str, main_commits: list[str], pr_key: str, pr_items: list[dict]) -> bool:
    changed = False
    if main_commits and main_key and state.get("desktop_notified_main_key") != main_key:
        preview = "\n".join(f"• {c}" for c in main_commits[:3])
        if len(main_commits) > 3:
            preview += f"\n• ... 외 {len(main_commits) - 3}건"
        _send_desktop_notification(
            "📢 [Echo Trash] main 브랜치 업데이트",
            f"{preview}\n\n에이전트에게 '최신 main 반영해 줘'라고 요청하세요.",
            urgency="normal",
        )
        state["desktop_notified_main_key"] = main_key
        changed = True

    if pr_items and pr_key and state.get("desktop_notified_pr_key") != pr_key:
        lines = []
        for item in pr_items[:2]:
            lines.append(f"• [{item['branch']}] {item['subject']} ({item['author']})")
        if len(pr_items) > 2:
            lines.append(f"• ... 외 {len(pr_items) - 2}건")
        _send_desktop_notification(
            "🔔 [Echo Trash] 브랜치 통합(PR) 요청 도착",
            "\n".join(lines) + "\n\n에이전트 채팅창에서 PR 요약 및 병합을 확인하세요.",
            urgency="critical",
        )
        state["desktop_notified_pr_key"] = pr_key
        changed = True

    return changed


def _ensure_daemon_running() -> None:
    if not GIT_DIR.is_dir():
        return
    try:
        fd = os.open(str(LOCK_FILE), os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
        except BlockingIOError:
            os.close(fd)
            return
        os.close(fd)

        subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--daemon"],
            cwd=REPO_ROOT,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            close_fds=True,
        )
    except Exception:
        pass


def _run_daemon() -> int:
    if not GIT_DIR.is_dir():
        return 0
    try:
        fd = os.open(str(LOCK_FILE), os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            return 0
        os.ftruncate(fd, 0)
        os.write(fd, f"{os.getpid()}\n".encode("utf-8"))
    except Exception:
        return 0

    while GIT_DIR.is_dir():
        try:
            state = _load_state()
            now = time.time()
            if now - float(state.get("last_fetch_ts") or 0.0) >= FETCH_INTERVAL_SEC:
                if _git("fetch", "--quiet", "origin", timeout=8.0).returncode == 0:
                    state["last_fetch_ts"] = now

            main_key, main_commits = _check_unmerged_main_commits()
            pr_key, pr_items = _check_remote_pr_commits()
            _maybe_notify_desktop(state, main_key, main_commits, pr_key, pr_items)
            _save_state(state)
        except Exception:
            pass
        time.sleep(FETCH_INTERVAL_SEC)
    return 0


def _build_agent_notice(main_commits: list[str], pr_items: list[dict]) -> str:
    sections: list[str] = []
    if main_commits:
        sections.append(
            "📢 [원격 `main` 미반영 커밋]\n"
            + "\n".join(f"  - {c}" for c in main_commits)
        )
    if pr_items:
        pr_lines: list[str] = []
        for item in pr_items[:3]:
            pr_lines.append(f"  - [{item['branch']}] `{item['sha']}` {item['subject']} ({item['author']})")
            if item["body"]:
                for b_line in item["body"].splitlines()[:6]:
                    pr_lines.append(f"      > {b_line}")
        sections.append("🔔 [원격 개발 브랜치 `[PR]` 통합 요청 커밋]\n" + "\n".join(pr_lines))

    return (
        "[TEAM_SYNC_NOTICE] 원격 저장소에 새로운 업데이트/통합 요청이 감지되었습니다:\n"
        + "\n\n".join(sections)
        + "\n지침: 커밋/PR 메시지를 바탕으로 새로 올라온 작업 내용(특히 `docs/` 문서나 노션 페이지 업데이트 언급이 있다면 해당 문서·노션 확인 권장, `[PR]` 요청이라면 변경 요약 및 병합 여부)을 사용자에게 가볍게 안내하고 필요시 `git pull` 또는 브랜치 `merge` 여부를 물어보세요."
    )


def main() -> int:
    if "--daemon" in sys.argv:
        return _run_daemon()

    try:
        _ensure_daemon_running()

        raw = "" if "--cli" in sys.argv else sys.stdin.read()
        payload = json.loads(raw) if raw.strip() else {}
        conv_id = str(payload.get("conversationId") or "default")

        state = _load_state()
        now = time.time()
        if "--cli" in sys.argv or (now - float(state.get("last_fetch_ts") or 0.0) >= FETCH_INTERVAL_SEC):
            if _git("fetch", "--quiet", "origin", timeout=4.0).returncode == 0:
                state["last_fetch_ts"] = now

        main_key, main_commits = _check_unmerged_main_commits()
        pr_key, pr_items = _check_remote_pr_commits()
        _maybe_notify_desktop(state, main_key, main_commits, pr_key, pr_items)
        _save_state(state)

        if "--cli" in sys.argv:
            if main_commits or pr_items:
                print(_build_agent_notice(main_commits, pr_items))
            else:
                print("원격 미반영 main 커밋 및 [PR] 요청 없음 (최신 상태)")
            return 0

        combined_key = f"main:{main_key}||pr:{pr_key}"
        notified = state.setdefault("notified", {})
        if (not main_commits and not pr_items) or notified.get(conv_id) == combined_key:
            print("{}")
            return 0

        notified[conv_id] = combined_key
        _save_state(state)
        msg = _build_agent_notice(main_commits, pr_items)
        print(json.dumps({"injectSteps": [{"systemMessage": {"systemMessage": msg}}]}, ensure_ascii=False))
        return 0
    except Exception:
        if "--cli" not in sys.argv:
            print("{}")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
