"""Layer 1 오프라인 단위테스트: echo_trash_mission 설정·호수 매핑·좌표 연동 검증."""
from echo_trash_mission.mission_runner import DOOR_NAMES, FULL_KG, MAP_YAML, TOPIC_CALL_ROOM


def test_mission_constants_and_map_yaml():
    assert TOPIC_CALL_ROOM == "/echo_trash/call_room"
    assert set(DOOR_NAMES.keys()) == {1, 2, 3}
    assert FULL_KG > 0.0
    assert MAP_YAML.is_file(), f"Missing corridor map yaml: {MAP_YAML}"
