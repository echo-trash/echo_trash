cmake_minimum_required(VERSION 3.8)
project(common_interfaces)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(geometry_msgs REQUIRED)

# 파트 간 약속 (docs/04_ICD_TEMPLATE.md). 이름·필드를 바꾸면 전 파트 영향 → 팀장 승인 후
rosidl_generate_interfaces(${PROJECT_NAME}
  "srv/DetectTrash.srv"        # Part 2 → Part 3  /echo_trash/detect_trash
  "srv/InferPerception.srv"    # 상주 인지 노드    /echo_trash/perception/infer
  "srv/PickTrash.srv"          # Part 2 → Part 4  /echo_trash/pick_and_load
  "action/PressButton.action"  # Part 2 → Part 4  /echo_trash/press_button (엘리베이터 버튼을 팔로 누름)
  DEPENDENCIES geometry_msgs
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
