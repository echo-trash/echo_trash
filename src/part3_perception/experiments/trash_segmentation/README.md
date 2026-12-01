# 쓰레기봉투 세그멘테이션 실험

- `results/`에 v9·v10 정지 시험 보고서와 YOLOv8n·YOLO26s 동일 시험 비교 결과가 있습니다.
- `../../models/`의 가중치는 v7~v10 및 YOLO 모델 비교에 사용한 저장본입니다. 다각도 시험과 모델 비교 시험의 사진 구성이 달라 서로 다른 시험의 F1은 직접 비교하기 어렵습니다.
- `rf_detr/`에는 RF-DETR-Seg-L 학습·평가 코드와 인수인계 보고서가 있습니다. 학습은 2에폭을 완료한 후 중단했으며, 독립 시험의 최종 F1은 측정 전입니다.
- RF-DETR 재현에는 별도로 전달하는 `RF-DETR_데이터셋.zip`과 Drive 인수인계 폴더의 `last.ckpt`, `checkpoint_best_ema.pth`, `rf-detr-seg-large.pt`가 필요합니다. 상세 명령은 [팀장님 진행 보고서](rf_detr/팀장님_진행보고.md)를 참고하세요.
