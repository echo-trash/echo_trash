---
name: safe-git-collab
description: >-
  Safe Git branch, commit, pull, and push workflow for team members unfamiliar with Git.
  Activate whenever the user asks to start work, save progress, commit, pull updates, push to GitHub, or resolve Git errors.
---

# Safe Git Collaboration Guide (Git 초보 팀원 보호 절차)

팀원이 Git 사용에 익숙하지 않으므로, 모든 Git 작업 시 아래 절차를 순서대로 안전하게 수행하고 사용자에게 지금 무엇을 했는지 한 줄로 쉽게 설명해 주세요.

## 1. 새 작업 시작 전 (브랜치 확인 및 최신화)

1. 현재 위치 및 상태 확인 (`fetch`/`pull` 시 원격 커밋 메시지로 문서·노션 변경 여부 함께 확인):
   ```bash
   git status -s
   git branch --show-current
   ```
2. 만약 현재 브랜치가 `main`이거나 이전 작업 단위가 이미 `main`에 병합 완료되었다면, 최신 `main`을 받은 뒤 **`<카테고리>/<대상-핵심작업>`** 형식(영문 소문자 2~3단어)으로 직관적인 작업 브랜치를 생성하세요 (`part1` 같은 번호 대신 무엇을 하는 작업인지 명시):
   ```bash
   git pull origin main
   git checkout -b <카테고리>/<대상-핵심작업>
   ```
   - **카테고리 구분 (6종)**:
     - `feat/` : 새 기능·모델·환경 추가 *(예: `feat/tray-amr-model`, `feat/depth-3d-pose`, `feat/arm-grasp-motion`)*
     - `improve/` : 기존 기능 개선·물리/주행 튜닝 *(예: `improve/trashbag-physics`, `improve/prestop-alignment`)*
     - `fix/` : 원인이 명확한 단순 버그·오류 수정 *(예: `fix/tf-tree-mismatch`)*
     - `troubleshoot/` : 원인 추적·실험이 필요한 기술 이슈 디버깅 및 기록 *(예: `troubleshoot/ranger-dual-rotation`, `troubleshoot/gripper-bag-slip`)*
     - `integrate/` : 모듈 간 연동 및 통합 테스트 *(예: `integrate/nav-vision`, `integrate/corridor-e2e`)*
     - `docs/` : 문서·설정 수정 *(예: `docs/icd-topic-update`)*
   - **트러블슈팅 브랜치 작업 시**: `docs/troubleshooting/TEMPLATE.md`를 복사해 브랜치명과 같은 이름(`docs/troubleshooting/<대상-이슈>.md`)으로 6항목(`재현 조건`, `Before`, `예상되는 원인`, `실제 근본 원인`, `해결 방법`, `After`)을 기록하세요. 해결 후 별도 브랜치를 새로 파지 말고 **해당 `troubleshoot/` 브랜치에서 임시 디버그 파일만 제외하고 최종 수정 코드 + 트러블슈팅 문서만 `git add`해 `[PR]` 커밋으로 `main`에 병합**합니다.
   - *(주의: 중간 저장할 때마다 브랜치를 새로 만들지 말고, 해당 작업 단위가 `main`에 병합될 때까지 같은 브랜치를 계속 사용하세요.)*

## 2. 작업 저장 및 커밋 (일반 저장 vs `[PR]` 통합 요청 판단)

1. 변경 파일 목록 점검:
   ```bash
   git status -s
   ```
2. **검증 체크리스트**:
   - 내 담당 파트 폴더 밖의 파일이 수정되었는가? (있다면 왜 바뀌었는지 사용자에게 먼저 확인)
   - `build/`, `install/`, `log/`, `__pycache__/`, 대용량 임시 파일이 포함되었는가? (절대 추가 금지)
3. **일반 중간 저장 vs `[PR]` 통합 요청 판단 (중요)**:
   - 에이전트는 커밋 전에 이번 작업이 **단순 중간 백업**인지, **`main` 브랜치 통합(PR) 요청 대상**인지 판단해야 합니다:
     - **일반 중간 저장 (`[Part<번호>]`)**: 아직 구현 중이거나 실험/백업 목적일 때 사용합니다. (푸시해도 통합 요청 알림이 울리지 않음)
     - **통합 요청 (`[PR][Part<번호>]`)**: 아래 조건 중 하나를 만족하면 사용자에게 *"`[PR]` 태그와 통합 요약 본문을 넣어 팀장님께 통합 요청 알림을 보낼까요?"*라고 제안하세요.
       1. `docs/06_MODULE_ARCHITECTURE.md`의 기능 단위(`U1-1` ~ `U4-3`) 구현 및 단독(Mock) 검증이 완료됨
       2. `docs/07_EXECUTION_PLAN_AND_CRITICAL_PATH.md`의 `Gate 1~5` 산출물이 완료됨
       3. 다른 파트 팀원과 페어/통합 테스트를 위해 `main` 반영이 필요함
       4. 사용자가 팀장 공유/리뷰/PR/통합을 요청함 (단, 빌드나 단독 검증 전이라면 검증부터 먼저 안내)
4. `git add .` 대신 **작업한 파일만 명시적으로 스테이징**하고 목적에 맞는 포맷으로 커밋하세요:
   - **일반 중간 저장 커밋**:
     ```bash
     git add <파일경로1> <파일경로2>
     git commit -m "[Part<번호>] <구체적인 작업 내용 요약 (필요시 docs/노션 업데이트 명시)>"
     ```
   - **`[PR]` 통합 요청 커밋 (제목 + PR 본문 멀티라인 필수)**:
     ```bash
     git add <파일경로1> <파일경로2>
     git commit -m "[PR][Part<번호>] <한 줄 통합 요약>" -m "- 완료 단위: <Unit ID 및 기능명>
     - 주요 변경: <핵심 구현/수정 내용 1~2줄>
     - 단독 검증: <실행한 빌드/Mock 테스트 및 결과>
     - 통합 영향: <연동 대상 파트 및 확인 사항>"
     ```

## 3. 원격 저장소 업로드 (Push) 및 최신 코드 받기

1. 내 작업 브랜치를 원격에 업로드할 때:
   ```bash
   git push -u origin <현재_브랜치명>
   ```
   *(주의: `git push origin main`이나 `--force`는 절대 사용하지 마세요. `[PR]` 커밋을 포함해 작업 브랜치에 푸시하면 팀장 로컬 PC로 PR 요약과 병합 알림이 자동 전달됩니다.)*
2. 다른 팀원이 합친 최신 `main` 내용을 내 브랜치에 가져올 때:
   ```bash
   git fetch origin
   git merge origin/main
   ```
3. **충돌(CONFLICT) 발생 시 대처**:
   - 당황해서 파일을 임의로 덮어쓰지 마세요.
   - 즉시 `git merge --abort`로 병합 전 깨끗한 상태로 되돌릴 수 있음을 알려주고, 어떤 파일에서 충돌이 났는지 정리해 팀장에게 공유하도록 안내하세요.
