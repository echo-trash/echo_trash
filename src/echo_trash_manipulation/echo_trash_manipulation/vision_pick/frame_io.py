"""SensorFrame / SegmentationResult 파일 주고받기 (12-02 jhk 통합)

왜: YOLO 는 Isaac 파이썬이 아니라 바깥 YOLO 가상환경(~/venvs/yolo)에서 돌림 (우리 yolo_detect 와 같은 방식).
    Isaac 이 손목 D455 로 찍은 프레임을 .npz 로 저장 → 바깥에서 YOLO-Seg → 결과를 .npz 로 저장 → Isaac 이 읽어 파지 계속.
    어댑터·Isaac 은 같은 PC (ICD 구조) 라 같은 경로의 파일로 주고받음. 피클 안 씀 (allow_pickle=False) → 두 파이썬 사이 안전.
numpy 만 씀 (Isaac 파이썬·YOLO 가상환경 둘 다에서 import).
"""
from __future__ import annotations

import json
from dataclasses import fields
from typing import Any, Dict, List, Optional, Type, TypeVar

import numpy as np

T = TypeVar("T")


def _pack(obj: Any, prefix: str, store: Dict[str, np.ndarray]) -> Dict[str, str]:
    """데이터클래스 → 배열들. 반환 = 필드별 종류 (a 배열, t 튜플, n None, bool/int/float/str 스칼라)"""
    kinds: Dict[str, str] = {}
    for f in fields(obj):
        v = getattr(obj, f.name)
        key = prefix + f.name
        if v is None:
            kinds[f.name] = "n"
        elif isinstance(v, np.ndarray):
            store[key], kinds[f.name] = v, "a"
        elif isinstance(v, (tuple, list)):
            store[key], kinds[f.name] = np.asarray(v), "t"
        else:
            if isinstance(v, np.generic):
                v = v.item()
            store[key], kinds[f.name] = np.asarray(v), type(v).__name__
    return kinds


def _unpack(cls: Type[T], prefix: str, data: Any, kinds: Dict[str, str]) -> T:
    kw: Dict[str, Any] = {}
    for name, k in kinds.items():
        if k == "n":
            kw[name] = None
            continue
        arr = data[prefix + name]
        if k == "a":
            kw[name] = arr
        elif k == "t":
            kw[name] = tuple(arr.tolist())
        else:
            kw[name] = {"bool": bool, "int": int, "float": float, "str": str}.get(k, lambda x: x)(arr.item())
    return cls(**kw)


def save_items(path: str, items: List[Optional[Any]]) -> str:
    """데이터클래스 목록 저장 (None 칸 허용)"""
    store: Dict[str, np.ndarray] = {}
    meta: List[Optional[Dict[str, str]]] = []
    for i, it in enumerate(items):
        meta.append(None if it is None else _pack(it, f"{i}__", store))
    store["__meta__"] = np.asarray(json.dumps(meta))
    np.savez_compressed(path, **store)
    return path


def load_items(path: str, cls: Type[T]) -> List[Optional[T]]:
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["__meta__"]))
        return [None if m is None else _unpack(cls, f"{i}__", data, m) for i, m in enumerate(meta)]


def save_frames(path: str, frames: List[Any]) -> str:
    return save_items(path, frames)


def load_frames(path: str) -> List[Any]:
    from .sensor_interface import SensorFrame
    return load_items(path, SensorFrame)


def save_segs(path: str, segs: List[Optional[Any]]) -> str:
    return save_items(path, segs)


def load_segs(path: str) -> List[Optional[Any]]:
    from .perception_yolo import SegmentationResult
    return load_items(path, SegmentationResult)
