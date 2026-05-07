#!/bin/bash
# Build script for vla_ros package

echo "Building vla_ros ROS2 package..."

# Check if we're in a ROS2 workspace
if [ ! -d "src" ]; then
    echo "Error: This script should be run from the ROS2 workspace root"
    echo "Current directory: $(pwd)"
    exit 1
fi

# Source ROS2
source /opt/ros/humble/setup.bash

# Install dependencies
echo "Installing dependencies..."
rosdep install --from-paths src --ignore-src -r -y

# Build package
echo "Building package..."
colcon build --packages-select vla_ros --symlink-install

# Source workspace
echo "Sourcing workspace..."
source install/setup.bash

echo "Build complete!"
echo ""
echo "To run the nodes:"
echo "  ros2 launch vla_ros vla_simulation.launch.py"
