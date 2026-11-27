#!/usr/bin/env python3
"""[로컬 툴] 일반 쓰레기 사진에서 내부 아이템 누끼 추출 -> inner_items/item_001.png 저장

3가지 모드를 'M' 키로 전환하며 복잡한 배경도 깔끔하게 분리합니다:
  1) PolyCrop (다각형 직접 오려내기 — 가장 빠르고 확실함):
     - 좌클릭: 물체 테두리에 점 찍기 -> 'Enter'로 바깥 영역 즉시 투명 제거
     - 우클릭: 마지막 점 취소
  2) BrushGrabCut (초록/빨강 붓으로 정제):
     - 좌클릭 드래그(초록): 꼭 남길 물체 부분 표시
     - 우클릭 드래그(빨강): 지울 배경 부분 표시 (놓으면 자동 재계산)
  3) ColorDiff (단색/흰 배경용):
     - 좌클릭 드래그: 사각형 ROI / 우클릭: 배경 기준색 클릭

공통 단축키:
  - 'M' : 모드 전환 (PolyCrop -> BrushGrabCut -> ColorDiff)
  - 'X' : 현재 마스크/점 초기화
  - 'S' : assets/props/trash_synth_assets/inner_items/item_001.png 순번 저장
  - 'Q' / 'ESC' : 종료
"""

import sys
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

WINDOW_NAME = "Inner Item Extractor (M:Mode | X:Reset | S:Save | Q:Quit)"
MODES = ["PolyCrop", "BrushGrabCut", "ColorDiff"]


def _make_checkerboard(h: int, w: int, cell: int = 14) -> np.ndarray:
    yy, xx = np.indices((h, w))
    board = (((yy // cell) + (xx // cell)) % 2).astype(np.uint8)
    return np.where(board[:, :, None] == 0, 215, 175).astype(np.uint8).repeat(3, axis=2)


def _extract_colordiff_fg(bgr: np.ndarray, bg_lab: np.ndarray, thresh: int, soft: int) -> np.ndarray:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    diff = lab - bg_lab[None, None, :]
    dist = np.sqrt(0.4 * (diff[:, :, 0] ** 2) + (diff[:, :, 1] ** 2) + (diff[:, :, 2] ** 2))
    alpha = np.clip((dist - float(thresh)) / float(max(1, soft)), 0.0, 1.0)
    alpha_u8 = (alpha * 255.0).astype(np.uint8)
    return cv2.morphologyEx(alpha_u8, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def _run_brush_grabcut(bgr: np.ndarray, gc_mask: np.ndarray) -> np.ndarray:
    bg_model = np.zeros((1, 65), np.float64)
    fg_model = np.zeros((1, 65), np.float64)
    m = gc_mask.copy()
    has_fg = np.any((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD))
    has_bg = np.any((m == cv2.GC_BGD) | (m == cv2.GC_PR_BGD))
    if not (has_fg and has_bg):
        return np.full(bgr.shape[:2], 255, dtype=np.uint8)
    cv2.grabCut(bgr, m, None, bg_model, fg_model, 3, cv2.GC_INIT_WITH_MASK)
    alpha = np.where((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    return cv2.GaussianBlur(alpha, (3, 3), 0)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    raw_dir = repo_root / "assets" / "props" / "trash_synth_assets" / "raw"
    out_dir = repo_root / "assets" / "props" / "trash_synth_assets" / "inner_items"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    if len(sys.argv) >= 2:
        img_path = Path(sys.argv[1]).expanduser().resolve()
    else:
        imgs = sorted(
            p for p in raw_dir.iterdir()
            if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".bmp")
        )
        if not imgs:
            print(f"이미지를 인자로 주거나 '{raw_dir}' 폴더에 넣어주세요.")
            return
        img_path = imgs[0]

    src = cv2.imread(str(img_path))
    if src is None:
        raise FileNotFoundError(f"이미지를 열 수 없습니다: {img_path}")

    scale = min(1.0, 880.0 / max(src.shape[0], src.shape[1]))
    disp_src = cv2.resize(src, (int(src.shape[1] * scale), int(src.shape[0] * scale)))
    dh, dw = disp_src.shape[:2]
    checker = _make_checkerboard(dh, dw)

    def _init_gc_mask() -> np.ndarray:
        m = np.full((dh, dw), cv2.GC_PR_FGD, dtype=np.uint8)
        # 가장자리 10px은 배경 후보로 초기화
        m[:10, :] = cv2.GC_PR_BGD
        m[-10:, :] = cv2.GC_PR_BGD
        m[:, :10] = cv2.GC_PR_BGD
        m[:, -10:] = cv2.GC_PR_BGD
        return m

    state = {
        "mode_idx": 0,  # 0: PolyCrop, 1: BrushGrabCut, 2: ColorDiff
        "poly_pts": [],
        "poly_alpha": np.full((dh, dw), 255, dtype=np.uint8),
        "gc_mask": _init_gc_mask(),
        "gc_alpha": np.full((dh, dw), 255, dtype=np.uint8),
        "brush_vis": np.zeros((dh, dw, 3), dtype=np.uint8),
        "drawing": None,  # "fg" | "bg" | "roi" | None
        "roi": None,
        "drag_start": (0, 0),
        "drag_cur": (0, 0),
        "bg_lab": cv2.cvtColor(disp_src[:15, :15], cv2.COLOR_BGR2LAB).mean(axis=(0, 1)).astype(np.float32),
    }

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
    cv2.createTrackbar("Thresh(Color)", WINDOW_NAME, 22, 80, lambda _v: None)
    cv2.createTrackbar("Soft(Color)", WINDOW_NAME, 10, 40, lambda _v: None)

    def _on_mouse(event, x, y, _flags, _param) -> None:
        x = int(np.clip(x, 0, dw - 1))
        y = int(np.clip(y, 0, dh - 1))
        mode = MODES[state["mode_idx"]]

        if mode == "PolyCrop":
            if event == cv2.EVENT_LBUTTONDOWN:
                state["poly_pts"].append((x, y))
            elif event == cv2.EVENT_RBUTTONDOWN and state["poly_pts"]:
                state["poly_pts"].pop()
            return

        if mode == "BrushGrabCut":
            if event == cv2.EVENT_LBUTTONDOWN:
                state["drawing"] = "fg"
            elif event == cv2.EVENT_RBUTTONDOWN:
                state["drawing"] = "bg"
            elif event == cv2.EVENT_MOUSEMOVE and state["drawing"] is not None:
                if state["drawing"] == "fg":
                    cv2.circle(state["gc_mask"], (x, y), 7, int(cv2.GC_FGD), -1)
                    cv2.circle(state["brush_vis"], (x, y), 7, (0, 255, 0), -1)
                else:
                    cv2.circle(state["gc_mask"], (x, y), 9, int(cv2.GC_BGD), -1)
                    cv2.circle(state["brush_vis"], (x, y), 9, (0, 0, 255), -1)
            elif event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP) and state["drawing"] is not None:
                state["drawing"] = None
                state["gc_alpha"] = _run_brush_grabcut(disp_src, state["gc_mask"])
            return

        # ColorDiff 모드
        if event == cv2.EVENT_LBUTTONDOWN:
            state["drawing"] = "roi"
            state["drag_start"] = (x, y)
            state["drag_cur"] = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and state["drawing"] == "roi":
            state["drag_cur"] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and state["drawing"] == "roi":
            state["drawing"] = None
            x0, y0 = state["drag_start"]
            if abs(x - x0) > 15 and abs(y - y0) > 15:
                state["roi"] = (min(x0, x), min(y0, y), max(x0, x), max(y0, y))
        elif event == cv2.EVENT_RBUTTONDOWN:
            lab_px = cv2.cvtColor(disp_src[y : y + 1, x : x + 1], cv2.COLOR_BGR2LAB)[0, 0]
            state["bg_lab"] = lab_px.astype(np.float32)

    cv2.setMouseCallback(WINDOW_NAME, _on_mouse)

    while True:
        mode = MODES[state["mode_idx"]]
        if mode == "PolyCrop":
            cur_alpha = state["poly_alpha"]
        elif mode == "BrushGrabCut":
            cur_alpha = state["gc_alpha"]
        else:
            rx0, ry0, rx1, ry1 = state["roi"] if state["roi"] else (0, 0, dw, dh)
            t_val = cv2.getTrackbarPos("Thresh(Color)", WINDOW_NAME)
            s_val = cv2.getTrackbarPos("Soft(Color)", WINDOW_NAME)
            cur_alpha = np.zeros((dh, dw), dtype=np.uint8)
            cur_alpha[ry0:ry1, rx0:rx1] = _extract_colordiff_fg(
                disp_src[ry0:ry1, rx0:rx1], state["bg_lab"], t_val, s_val
            )

        alpha_f = cur_alpha[:, :, None].astype(np.float32) / 255.0
        comp = (disp_src.astype(np.float32) * alpha_f + checker.astype(np.float32) * (1.0 - alpha_f)).astype(np.uint8)

        if mode == "PolyCrop" and state["poly_pts"]:
            for pt in state["poly_pts"]:
                cv2.circle(comp, pt, 4, (0, 255, 0), -1)
            if len(state["poly_pts"]) >= 2:
                cv2.polylines(comp, [np.array(state["poly_pts"], dtype=np.int32)], False, (0, 220, 255), 2)
        elif mode == "BrushGrabCut":
            mask_vis = np.any(state["brush_vis"] > 0, axis=2)
            comp[mask_vis] = (comp[mask_vis] * 0.5 + state["brush_vis"][mask_vis] * 0.5).astype(np.uint8)
        elif mode == "ColorDiff":
            if state["drawing"] == "roi":
                cv2.rectangle(comp, state["drag_start"], state["drag_cur"], (0, 255, 0), 2)
            elif state["roi"] is not None:
                rx0, ry0, rx1, ry1 = state["roi"]
                cv2.rectangle(comp, (rx0, ry0), (rx1, ry1), (0, 200, 0), 2)

        hint = {
            "PolyCrop": "LClick:AddPt | RClick:Undo | Enter:Cut | M:Mode | S:Save",
            "BrushGrabCut": "LDrag(Green):Keep | RDrag(Red):Erase | M:Mode | S:Save",
            "ColorDiff": "LDrag:ROI | RClick:BgColor | M:Mode | S:Save",
        }[mode]
        cv2.putText(comp, f"[{mode}] {hint}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 110, 255), 2)
        cv2.imshow(WINDOW_NAME, comp)

        k = cv2.waitKey(25) & 0xFF
        if k in (27, ord("q")):
            break
        if k == ord("m"):
            state["mode_idx"] = (state["mode_idx"] + 1) % len(MODES)
        if k == ord("x"):
            state["poly_pts"].clear()
            state["poly_alpha"] = np.full((dh, dw), 255, dtype=np.uint8)
            state["gc_mask"] = _init_gc_mask()
            state["gc_alpha"] = np.full((dh, dw), 255, dtype=np.uint8)
            state["brush_vis"][:] = 0
            state["roi"] = None
        if k in (13, 10) and mode == "PolyCrop" and len(state["poly_pts"]) >= 3:
            new_alpha = np.zeros((dh, dw), dtype=np.uint8)
            cv2.fillPoly(new_alpha, [np.array(state["poly_pts"], dtype=np.int32)], 255)
            state["poly_alpha"] = cv2.GaussianBlur(new_alpha, (3, 3), 0)
            state["poly_pts"].clear()
        if k == ord("s"):
            orig_alpha = cv2.resize(cur_alpha, (src.shape[1], src.shape[0]), interpolation=cv2.INTER_LINEAR)
            out_rgba = np.dstack([src, orig_alpha])
            ys, xs = np.where(orig_alpha > 15)
            if len(xs) > 0 and len(ys) > 0:
                out_rgba = out_rgba[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]

            nums = [int(p.stem.replace("item_", "")) for p in out_dir.glob("item_*.png") if p.stem.replace("item_", "").isdigit()]
            next_idx = max(nums, default=0) + 1
            out_file = out_dir / f"item_{next_idx:03d}.png"
            cv2.imwrite(str(out_file), out_rgba)
            print(f"[ItemTool] 저장 완료 ({out_rgba.shape[1]}x{out_rgba.shape[0]}): {out_file}")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
