cmake_minimum_required(VERSION 3.0.2)
project(obstacle_detection)

# Enable C++14
set(CMAKE_CXX_STANDARD 14)


# Find catkin and required packages
find_package(catkin REQUIRED COMPONENTS
  roscpp
  std_msgs
  sensor_msgs
  pcl_conversions
  pcl_ros
  util_tools
)

find_package(Eigen3 REQUIRED)
find_package(PCL REQUIRED)

add_definitions(${PCL_DEFINITIONS})

catkin_package(
  CATKIN_DEPENDS roscpp rospy 
    geometry_msgs nav_msgs std_msgs visualization_msgs
    tf2_ros tf2_eigen tf2
    util_tools
  DEPENDS EIGEN3  
  INCLUDE_DIRS 
)

# Include directories
include_directories(
  ${catkin_INCLUDE_DIRS}
  ${PCL_INCLUDE_DIRS}
)

# Declare executable
add_executable(obstacle_detection_node
  src/detection.cpp
)

add_executable(obstacle_detection
  src/new.cpp
)
add_dependencies(obstacle_detection_node 
  ${catkin_EXPORTED_TARGETS} 
)
# Link libraries
target_link_libraries(obstacle_detection_node
  ${catkin_LIBRARIES}
  ${PCL_LIBRARIES}
  utiltools
)

add_dependencies(obstacle_detection 
  ${catkin_EXPORTED_TARGETS} 
)
# Link libraries
target_link_libraries(obstacle_detection
  ${catkin_LIBRARIES}
  ${PCL_LIBRARIES}
  utiltools
)

