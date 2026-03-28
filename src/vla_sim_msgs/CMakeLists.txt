cmake_minimum_required(VERSION 3.8)
project(vla_sim_msgs)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/EEDelta.msg"
  "msg/JointCorrection.msg"
  "msg/EpisodeStatus.msg"
  "srv/ResetEpisode.srv"
  "srv/SetServoMode.srv"
  DEPENDENCIES std_msgs geometry_msgs
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
