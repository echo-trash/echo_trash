# 재배치-재파지 데모 실행법 (발표용, 2026-11-30 저장 / git 태그 `demo-reposition-1130`)

Arm AMR 이 봉투를 못 잡으면 → 팔이 더 좋은 정차 위치를 계산 → AMR 이동 → 다시 파지 (최대 재배치 3회, 실패 시 관리자 알림).
Tray AMR 은 Arm 바로 뒤 일렬 배치. 11-30 시험: 재배치 2회 후 트레이 적재 5.0 kg 성공.

## 1. 저장된 버전으로 맞추기 (다른 작업 중일 때만)
```bash
cd ~/echo_trash
git status                      # 수정 중인 파일 있으면 먼저 커밋
git checkout demo-reposition-1130   # 발표 끝나면: git checkout jhk
```

## 2. Isaac Sim 켜기 (터미널 1)
```bash
cd ~/echo_trash
source scripts/isaac_sim_env.sh 87
isaac --/exts/isaacsim.code_editor.vscode/port=8227
```
창이 완전히 뜰 때까지 대기 (빈 Stage 화면).

## 3. 데모 불러오기 (터미널 2)
```bash
cd ~/echo_trash
python3 isaac_sim/send_isaac.py assets/robot/mobile_manipulator/demo_bag_pick/pick_with_reposition.py
```
Isaac 콘솔에 `[repos] 준비 완료` 가 뜨면 **Play(▶)**.

## 4. 보여줄 포인트 (콘솔 로그)
- `[reposition] ... 후보 15곳 중 파지 가능 N곳, 제안=...` : 팔이 계산한 새 정차 위치
- `[repos] 재배치 #1 출발 → 도착` : AMR 이동
- `[pick] 결과: {'success': True ... '트레이 적재 5.0 kg'}` / `[repos] 완료: 재배치 N회 후 적재 성공`
- 끝까지 실패하면 `[ADMIN_ALERT]` + `assets/robot/mobile_manipulator/test_results/pick_failure_alert.json`

## 다시 하기
Stop(■) → 3번 명령 다시 → Play.
