cmake_minimum_required(VERSION 3.0.2)
project(sweeper_controller)

## 1. 开启 C++11 支持
add_compile_options(-std=c++11)

## 2. 查找依赖包
find_package(catkin REQUIRED COMPONENTS
  controller_interface
  geometry_msgs
  hardware_interface
  nav_msgs
  pluginlib
  realtime_tools
  roscpp
  tf
  urdf
)

## 3. 配置 catkin 导出
catkin_package(
  INCLUDE_DIRS include
  LIBRARIES sweeper_controller
  CATKIN_DEPENDS controller_interface geometry_msgs hardware_interface nav_msgs pluginlib realtime_tools roscpp tf urdf
)

## 4. 指定头文件路径
include_directories(
  include
  ${catkin_INCLUDE_DIRS}
)

## 5. 【关键：取消注释】声明并编译库文件
# 注意：确保你的源代码确实在 src/sweeper_controller.cpp
add_library(sweeper_controller
  src/sweeper_controller.cpp
)

## 6. 【关键：取消注释】链接库文件
target_link_libraries(sweeper_controller
  ${catkin_LIBRARIES}
)