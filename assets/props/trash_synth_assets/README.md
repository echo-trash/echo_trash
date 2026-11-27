# 종량제 봉투 합성용 2D 에셋 폴더 안내

이 폴더에 투명 배경(`.png`, RGBA) 이미지를 넣어두면 `isaac_sim/02_04_demo_synth_texture_bag.py`가 자동으로 읽어 3D 봉투에 합성합니다.

- `labels/` : 봉투 겉면 프린팅/로고/글자 이미지 (투명 배경 PNG, 해상도 자유)
  - 예: `label_white_20l.png`, `label_sky_10l.png`, `label_orange.png`
- `inner_items/` : 봉투 안쪽에 비칠 쓰레기 조각 이미지 (투명 배경 PNG, 해상도 자유)
  - 숫자 이름 폴더(`1/`, `2/`, `5/`, `10/` 등)를 만들면 **폴더 이름 숫자 자체가 출현 빈도 가중치**로 자동 적용됩니다.
  - 예: `inner_items/5/item_001.png` (가중치 5), `inner_items/1/item_002.png` (가중치 1)

> 참고: 원격 Isaac Sim(`10.10.0.2`)에서 띄우려면 이미지를 넣은 뒤 `main`에 커밋·푸시하고 MSI PC에서 `git pull origin main`을 실행해야 합니다.
