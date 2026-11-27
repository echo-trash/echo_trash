#!/usr/bin/env python3
"""[로컬 툴] 실제 종량제 봉투 사진 -> 원근 보정 -> 영역 지정(드래그/다각형) -> 글자/라벨만 투명 PNG 추출

사용법:
  python3 isaac_sim/extract_label_tool.py <이미지_경로>
  (인자를 생략하면 assets/props/trash_synth_assets/raw/ 안의 첫 이미지를 자동으로 엽니다)

1단계 (모서리 4점 클릭):
  - 봉투/라벨의 4개 모서리를 클릭하세요 (순서 상관없이 좌상/우상/우하/좌하 자동 정렬).
  - 'R' : 점 초기화 / 'ESC' : 종료

2단계 (영역 정리 & 라벨 추출):
  - 좌클릭 드래그      : 남길 라벨 영역(ROI 사각형) 지정 (바깥 배경/손잡이 자동 제거)
  - 우클릭 점 찍기     : 제거할 영역 다각형 점 추가 -> 'Enter'로 해당 영역 제거
  - 'M'                : 추출 모드 전환 (AdaptiveInk: 어두운 글자·표 전용 <-> ColorDiff: 컬러 로고용)
  - 'T'                : 90도 시계방향 회전
  - 'X'                : 지정한 ROI / 제거 마스크 초기화
  - 'S'                : assets/props/trash_synth_assets/labels/<파일명>_label.png 로 투명 PNG 저장
  - 'C'                : 모서리 다시 찍기 / 'Q' 또는 'ESC' : 종료
"""

import sys
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

OUT_WIDTH = 800
OUT_HEIGHT = 1000
WINDOW_SRC = "1. Click 4 Corners (Any order | R:Reset, Q:Quit)"
WINDOW_RES = "2. Label Extractor (Drag:KeepROI | RClick+Enter:ErasePoly | M:Mode | T:Rot | S:Save)"


def _order_points(pts: List[Tuple[int, int]]) -> np.ndarray:
    """4개 점을 좌상(TL), 우상(TR), 우하(BR), 좌하(BL) 순으로 자동 정렬합니다."""
    arr = np.array(pts, dtype=np.float32)
    s = arr.sum(axis=1)
    diff = np.diff(arr, axis=1).reshape(-1)
    tl = arr[np.argmin(s)]
    br = arr[np.argmax(s)]
    tr = arr[np.argmin(diff)]
    bl = arr[np.argmax(diff)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def _make_checkerboard(h: int, w: int, cell: int = 16) -> np.ndarray:
    yy, xx = np.indices((h, w))
    board = (((yy // cell) + (xx // cell)) % 2).astype(np.uint8)
    c1 = np.array([215, 215, 215], dtype=np.uint8)
    c2 = np.array([175, 175, 175], dtype=np.uint8)
    return np.where(board[:, :, None] == 0, c1, c2)


def _warp_perspective(img: np.ndarray, pts: List[Tuple[int, int]], w: int, h: int) -> np.ndarray:
    src = _order_points(pts)
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    mat = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, mat, (w, h), flags=cv2.INTER_CUBIC)


def _extract_adaptive_ink(warped_bgr: np.ndarray, sens: int, block_odd: int, ink_darken: int) -> np.ndarray:
    """로컬 배경 밝기 대비(주름·조명 그라데이션 무시)로 어두운 글자·표·로고만 선명히 추출합니다."""
    gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)
    ksize = max(15, (block_odd * 2) + 15)  # 홀수 커널 크기
    # 주변 비닐 배경 밝기 추정 (median/gaussian blur)
    bg_est = cv2.GaussianBlur(gray, (ksize, ksize), 0)
    # 주변 비닐보다 어두운 정도 (양수일수록 잉크)
    diff = bg_est.astype(np.float32) - gray.astype(np.float32)

    # sens(1~50): 낮을수록 얇은 글씨까지 잘 잡히고, 높을수록 진한 글씨만 남음
    thresh = max(4.0, float(sens))
    alpha = np.clip((diff - thresh) / 10.0, 0.0, 1.0)
    alpha_u8 = (alpha * 255.0).astype(np.uint8)

    # 점 노이즈 제거
    alpha_u8 = cv2.morphologyEx(alpha_u8, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    bgr = warped_bgr.astype(np.float32)
    if ink_darken > 0:
        factor = max(0.1, 1.0 - ink_darken / 100.0)
        bgr = np.clip(bgr * factor, 0, 255)
    return np.dstack([bgr.astype(np.uint8), alpha_u8])


def _extract_color_diff(
    warped_bgr: np.ndarray,
    bg_lab: np.ndarray,
    thresh: int,
    softness: int,
    ink_darken: int,
) -> np.ndarray:
    """지정한 비닐 바탕색과 Lab 색차가 큰 컬러 로고/글자를 추출합니다."""
    lab = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    diff = lab - bg_lab[None, None, :]
    dist = np.sqrt(0.35 * (diff[:, :, 0] ** 2) + (diff[:, :, 1] ** 2) + (diff[:, :, 2] ** 2))
    soft = max(1, softness)
    alpha_u8 = (np.clip((dist - float(thresh)) / float(soft), 0.0, 1.0) * 255.0).astype(np.uint8)
    alpha_u8 = cv2.morphologyEx(alpha_u8, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    bgr = warped_bgr.astype(np.float32)
    if ink_darken > 0:
        factor = max(0.1, 1.0 - ink_darken / 100.0)
        bgr = np.clip(bgr * factor, 0, 255)
    return np.dstack([bgr.astype(np.uint8), alpha_u8])


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    raw_dir = repo_root / "assets" / "props" / "trash_synth_assets" / "raw"
    labels_dir = repo_root / "assets" / "props" / "trash_synth_assets" / "labels"
    raw_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    if len(sys.argv) >= 2:
        img_path = Path(sys.argv[1]).expanduser().resolve()
    else:
        imgs = sorted(
            p for p in raw_dir.iterdir()
            if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".bmp")
        )
        if not imgs:
            print(
                f"원본 이미지를 인자로 주거나 '{raw_dir}' 폴더에 넣어주세요.\n"
                f"예: python3 isaac_sim/extract_label_tool.py ~/Downloads/bag_photo.jpg"
            )
            return
        img_path = imgs[0]

    src_img = cv2.imread(str(img_path))
    if src_img is None:
        raise FileNotFoundError(f"이미지를 열 수 없습니다: {img_path}")

    max_dim = 880.0
    scale = min(1.0, max_dim / max(src_img.shape[0], src_img.shape[1]))
    disp_base = cv2.resize(src_img, (int(src_img.shape[1] * scale), int(src_img.shape[0] * scale)))

    while True:
        clicks: List[Tuple[int, int]] = []

        def _on_mouse_src(event, x, y, _flags, _param) -> None:
            if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 4:
                clicks.append((x, y))

        cv2.namedWindow(WINDOW_SRC, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WINDOW_SRC, _on_mouse_src)

        while True:
            vis = disp_base.copy()
            for i, (px, py) in enumerate(clicks):
                cv2.circle(vis, (px, py), 6, (0, 255, 0), -1)
                cv2.putText(vis, str(i + 1), (px + 8, py - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            if len(clicks) >= 2:
                for i in range(len(clicks) - 1):
                    cv2.line(vis, clicks[i], clicks[i + 1], (0, 220, 255), 2)
            if len(clicks) == 4:
                cv2.line(vis, clicks[3], clicks[0], (0, 220, 255), 2)

            cv2.imshow(WINDOW_SRC, vis)
            k = cv2.waitKey(20) & 0xFF
            if k in (27, ord("q")):
                cv2.destroyAllWindows()
                return
            if k == ord("r"):
                clicks.clear()
            if len(clicks) == 4:
                break

        cv2.destroyWindow(WINDOW_SRC)

        orig_pts = [(int(px / scale), int(py / scale)) for px, py in clicks]
        warped = _warp_perspective(src_img, orig_pts, OUT_WIDTH, OUT_HEIGHT)

        # 화면 표시용 축소 배율 (800x1000이 노트북 화면을 넘지 않도록)
        view_scale = min(1.0, 760.0 / max(warped.shape[0], warped.shape[1]))

        state = {
            "warped": warped,
            "mode": "AdaptiveInk",  # "AdaptiveInk" | "ColorDiff"
            "keep_roi": None,       # Optional[(x0, y0, x1, y1)] in warped coords
            "erase_poly": [],       # 현재 우클릭으로 찍는 다각형 점들
            "erase_mask": np.ones((warped.shape[0], warped.shape[1]), dtype=np.uint8) * 255,
            "dragging": False,
            "drag_start": (0, 0),
            "drag_cur": (0, 0),
            "bg_lab": None,
        }

        def _refresh_bg_lab() -> None:
            wlab = cv2.cvtColor(state["warped"], cv2.COLOR_BGR2LAB).astype(np.float32)
            border = np.concatenate([wlab[:30, :, :].reshape(-1, 3), wlab[:, :20, :].reshape(-1, 3)], axis=0)
            state["bg_lab"] = np.median(border, axis=0)

        _refresh_bg_lab()

        cv2.namedWindow(WINDOW_RES, cv2.WINDOW_AUTOSIZE)
        cv2.createTrackbar("Sensitivity", WINDOW_RES, 12, 60, lambda _v: None)
        cv2.createTrackbar("Smooth/Block", WINDOW_RES, 12, 40, lambda _v: None)
        cv2.createTrackbar("InkDarken", WINDOW_RES, 35, 85, lambda _v: None)

        def _on_mouse_res(event, vx, vy, _flags, _param) -> None:
            wx = int(np.clip(vx / view_scale, 0, state["warped"].shape[1] - 1))
            wy = int(np.clip(vy / view_scale, 0, state["warped"].shape[0] - 1))
            if event == cv2.EVENT_LBUTTONDOWN:
                state["dragging"] = True
                state["drag_start"] = (wx, wy)
                state["drag_cur"] = (wx, wy)
                if state["mode"] == "ColorDiff":
                    wlab = cv2.cvtColor(state["warped"], cv2.COLOR_BGR2LAB).astype(np.float32)
                    state["bg_lab"] = wlab[wy, wx].copy()
            elif event == cv2.EVENT_MOUSEMOVE and state["dragging"]:
                state["drag_cur"] = (wx, wy)
            elif event == cv2.EVENT_LBUTTONUP and state["dragging"]:
                state["dragging"] = False
                x0, y0 = state["drag_start"]
                x1, y1 = wx, wy
                if abs(x1 - x0) > 15 and abs(y1 - y0) > 15:
                    state["keep_roi"] = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
            elif event == cv2.EVENT_RBUTTONDOWN:
                state["erase_poly"].append((wx, wy))

        cv2.setMouseCallback(WINDOW_RES, _on_mouse_res)

        re_crop = False
        while True:
            cur_w = state["warped"]
            wh, ww = cur_w.shape[:2]
            checker = _make_checkerboard(wh, ww)

            s_val = cv2.getTrackbarPos("Sensitivity", WINDOW_RES)
            b_val = cv2.getTrackbarPos("Smooth/Block", WINDOW_RES)
            d_val = cv2.getTrackbarPos("InkDarken", WINDOW_RES)

            if state["mode"] == "AdaptiveInk":
                rgba = _extract_adaptive_ink(cur_w, s_val, b_val, d_val)
            else:
                rgba = _extract_color_diff(cur_w, state["bg_lab"], max(8, s_val), max(1, b_val), d_val)

            # 영역 마스크 적용 (keep_roi + erase_mask)
            mask = state["erase_mask"].copy()
            if state["keep_roi"] is not None:
                rx0, ry0, rx1, ry1 = state["keep_roi"]
                roi_mask = np.zeros_like(mask)
                roi_mask[ry0:ry1, rx0:rx1] = 255
                mask = cv2.bitwise_and(mask, roi_mask)
            rgba[:, :, 3] = cv2.bitwise_and(rgba[:, :, 3], mask)

            alpha_f = rgba[:, :, 3:4].astype(np.float32) / 255.0
            comp = (rgba[:, :, :3].astype(np.float32) * alpha_f + checker.astype(np.float32) * (1.0 - alpha_f)).astype(np.uint8)

            # 안내 오버레이
            if state["dragging"]:
                cv2.rectangle(comp, state["drag_start"], state["drag_cur"], (0, 255, 0), 2)
            elif state["keep_roi"] is not None:
                rx0, ry0, rx1, ry1 = state["keep_roi"]
                cv2.rectangle(comp, (rx0, ry0), (rx1, ry1), (0, 200, 0), 2)

            if len(state["erase_poly"]) >= 1:
                for pt in state["erase_poly"]:
                    cv2.circle(comp, pt, 5, (0, 0, 255), -1)
                if len(state["erase_poly"]) >= 2:
                    cv2.polylines(comp, [np.array(state["erase_poly"], dtype=np.int32)], False, (0, 0, 255), 2)

            disp = cv2.resize(comp, (int(ww * view_scale), int(wh * view_scale)))
            cv2.putText(
                disp,
                f"Mode:{state['mode']} | Drag:KeepROI | RClick+Enter:Erase | M:Mode | T:Rot | S:Save",
                (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 100, 255),
                2,
            )
            cv2.imshow(WINDOW_RES, disp)

            k = cv2.waitKey(25) & 0xFF
            if k in (27, ord("q")):
                cv2.destroyAllWindows()
                return
            if k == ord("c"):
                cv2.destroyWindow(WINDOW_RES)
                re_crop = True
                break
            if k == ord("m"):
                state["mode"] = "ColorDiff" if state["mode"] == "AdaptiveInk" else "AdaptiveInk"
            if k == ord("t"):
                state["warped"] = cv2.rotate(state["warped"], cv2.ROTATE_90_CLOCKWISE)
                state["erase_mask"] = np.ones(state["warped"].shape[:2], dtype=np.uint8) * 255
                state["keep_roi"] = None
                state["erase_poly"].clear()
                _refresh_bg_lab()
            if k == ord("x"):
                state["erase_mask"] = np.ones(state["warped"].shape[:2], dtype=np.uint8) * 255
                state["keep_roi"] = None
                state["erase_poly"].clear()
            if k in (13, 10) and len(state["erase_poly"]) >= 3:  # Enter: 다각형 제거 확정
                cv2.fillPoly(state["erase_mask"], [np.array(state["erase_poly"], dtype=np.int32)], 0)
                state["erase_poly"].clear()
            if k == ord("s"):
                # 투명 여백을 자동으로 타이트하게 크롭(Trim)하고 label_001.png 형식의 순번으로 저장
                ys, xs = np.where(rgba[:, :, 3] > 10)
                out_rgba = rgba
                if len(xs) > 0 and len(ys) > 0:
                    pad = 8
                    y0, y1 = max(0, int(ys.min()) - pad), min(wh, int(ys.max()) + pad + 1)
                    x0, x1 = max(0, int(xs.min()) - pad), min(ww, int(xs.max()) + pad + 1)
                    out_rgba = rgba[y0:y1, x0:x1]
                existing_nums = []
                for p in labels_dir.glob("label_*.png"):
                    stem_num = p.stem.replace("label_", "")
                    if stem_num.isdigit():
                        existing_nums.append(int(stem_num))
                next_idx = max(existing_nums, default=0) + 1
                out_file = labels_dir / f"label_{next_idx:03d}.png"
                cv2.imwrite(str(out_file), out_rgba)
                print(f"[LabelTool] 저장 완료 ({out_rgba.shape[1]}x{out_rgba.shape[0]}): {out_file}")

        if not re_crop:
            break


if __name__ == "__main__":
    main()
