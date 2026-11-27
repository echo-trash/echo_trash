# M1013과 2FGP20 파지 실험 씬

Isaac Sim 5.1에서 사용한 두산 M1013과 OnRobot 2FGP20 조립체를 별도 씬으로 열 수 있다. 손목 고정 관절과 양쪽 핑거의 충돌 메시, 마찰 재질, 직선 관절 드라이브를 포함한다.

```bash
cd isaac_sim/m1013_2fgp20
bash prepare_assets.sh /path/to/isaacsim
```

준비 후 Isaac Sim에서 `m1013_2fgp20.usda`를 열고 Stage에서 `/World/M1013`을 선택한다. `F`로 로봇에 화면을 맞추고 Play로 물리를 시작한다. 두 핑거를 닫으려면 `FingerNegativeSlide`와 `FingerPositiveSlide`에 각각 같은 크기의 양수와 음수 위치 목표를 준다. 0 m는 CAD의 개방 위치이며, 각 축의 스트로크는 최대 0.13 m다.

준비 스크립트는 Doosan의 공개 저장소에서 고정 버전 M1013 USD를 받고, OnRobot 공식 STEP을 Isaac Sim HOOPS 변환기로 USD로 변환한다. 두 에셋은 로컬 `vendor/`에 저장된다.

이 조립체는 이전 통합 월드에서 1.5 kg 시험 상자를 충돌과 마찰로 집어 약 13 cm 들어 올리고 바깥쪽 바닥에 놓았다. 이 공유 씬은 로봇과 기본 물리 환경을 담고 있다. 상자 배치, 자동 이송 스크립트와 ROS 2 제어 그래프는 별도로 구성한다.
