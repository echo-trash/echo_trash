---
name: safe-git-collab
description: >-
  Safe Git branch, commit, pull, and push workflow for team members unfamiliar with Git.
  Activate whenever the user asks to start work, save progress, commit, pull updates, push to GitHub, or resolve Git errors.
---

# Safe Git Collaboration Guide (Git 초보 팀원 보호 절차)

팀원이 Git 사용에 익숙하지 않으므로, 모든 Git 작업 시 아래 절차를 순서대로 안전하게 수행하고 사용자에게 지금 무엇을 했는지 한 줄로 쉽게 설명해 주세요.

## 1. 새 작업 시작 전 (브랜치 확인 및 최신화)

1. 현재 위치 및 원격 `main` 공용 업데이트 확인:
   ```bash
   git status -s
   git branch --show-current
   python3 .agents/hooks/check_main_sync.py --cli
   ```
   *(참고: Antigravity에서는 `.agents/hooks.json`이 변경 발생 시에만 `[TEAM_SYNC_NOTICE]`를 자동 주입하므로 평소 매 턴 실행할 필요가 없습니다. 업데이트가 감지되면 변경된 공용 문서/인터페이스를 2~3줄로 먼저 알려주세요.)*
2. 만약 현재 브랜치가 `main`이라면 **절대 그대로 코드를 수정하지 말고**, 최신 `main`을 받은 뒤 담당 파트 브랜치를 생성하세요:
   ```bash
   git pull origin main
   git checkout -b feat/part<번호>-<짧은설명>
   ```
   *(예: `feat/part3-depth-pose`, `feat/part2-waypoint-fsm`)*

## 2. 작업 중간 저장 및 커밋 (Commit)

1. 변경 파일 목록 점검:
   ```bash
   git status -s
   ```
2. **검증 체크리스트**:
   - 내 담당 파트 폴더 밖의 파일이 수정되었는가? (있다면 왜 바뀌었는지 사용자에게 먼저 확인)
   - `build/`, `install/`, `log/`, `__pycache__/`, 대용량 임시 파일이 포함되었는가? (절대 추가 금지)
3. `git add .` 대신 **작업한 파일만 명시적으로 스테이징** 후 커밋:
   ```bash
   git add <파일경로1> <파일경로2>
   git commit -m "[Part<번호>] <작업 내용 한글 요약>"
   ```

## 3. 원격 저장소 업로드 (Push) 및 최신 코드 받기

1. 내 작업 브랜치를 원격에 업로드할 때:
   ```bash
   git push -u origin <현재_브랜치명>
   ```
   *(주의: `git push origin main`이나 `--force`는 절대 사용하지 마세요. GitHub에서 Pull Request(PR)를 열어 팀장이 확인 후 병합하도록 안내하세요.)*
2. 다른 팀원이 합친 최신 `main` 내용을 내 브랜치에 가져올 때:
   ```bash
   git fetch origin
   git merge origin/main
   ```
3. **충돌(CONFLICT) 발생 시 대처**:
   - 당황해서 파일을 임의로 덮어쓰지 마세요.
   - 즉시 `git merge --abort`로 병합 전 깨끗한 상태로 되돌릴 수 있음을 알려주고, 어떤 파일에서 충돌이 났는지 정리해 팀장에게 공유하도록 안내하세요.
