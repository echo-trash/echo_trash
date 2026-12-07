"""Layer 1 오프라인 단위테스트: echo_trash_navigation 좌표 변환 & 맵 에셋 검증."""
import math
from pathlib import Path

from echo_trash_navigation.coords import (
    DOCK_GAP_M,
    DOCK_GAP_TOL_M,
    MAP_FRAME,
    map_to_world,
    odom_xy_to_world,
    world_to_map,
)


def test_world_to_map_origin_at_spawn():
    spawn = (-2.5, -1.0, 90.0)
    mx, my, myaw = world_to_map(-2.5, -1.0, 90.0, spawn)
    assert math.isclose(mx, 0.0, abs_tol=1e-9)
    assert math.isclose(my, 0.0, abs_tol=1e-9)
    assert math.isclose(myaw, 0.0, abs_tol=1e-9)


def test_world_map_roundtrip():
    spawn = (-3.2, -1.8, -90.0)
    wx, wy, wyaw = -8.17, -2.86, 45.0
    mx, my, myaw = world_to_map(wx, wy, wyaw, spawn)
    rx, ry, ryaw = map_to_world(mx, my, myaw, spawn)
    assert math.isclose(rx, wx, abs_tol=1e-6)
    assert math.isclose(ry, wy, abs_tol=1e-6)
    assert math.isclose(ryaw, wyaw, abs_tol=1e-6)


def test_odom_xy_to_world_rotation():
    spawn = (1.0, 2.0, 90.0)
    # Local +X (1, 0) rotated by +90 deg -> world (0, +1) -> (1.0, 3.0)
    wx, wy = odom_xy_to_world(1.0, 0.0, spawn)
    assert math.isclose(wx, 1.0, abs_tol=1e-6)
    assert math.isclose(wy, 3.0, abs_tol=1e-6)


def test_navigation_constants_and_map_files():
    assert MAP_FRAME == "map"
    assert 0.5 < DOCK_GAP_M < 1.2
    assert DOCK_GAP_TOL_M > 0.0
    pkg_root = Path(__file__).resolve().parents[1]
    assert (pkg_root / "maps" / "corridor.yaml").is_file()
    assert (pkg_root / "maps" / "corridor.pgm").is_file()
    assert (pkg_root / "launch" / "nav2_dual.launch.py").is_file()
