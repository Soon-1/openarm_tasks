#!/bin/bash
# Run script for VLA simulation

echo "Starting VLA Simulation..."

# Source ROS2 and workspace
source /opt/ros/humble/setup.bash
source install/setup.bash

# Default parameters
TASK=${1:-"OpenArm-Place-v0"}
MODEL_PATH=${2:-""}
OUTPUT_DIR=${3:-"./datasets"}
MAX_EPISODES=${4:-10}

echo "Parameters:"
echo "  Task: $TASK"
echo "  Model Path: $MODEL_PATH"
echo "  Output Dir: $OUTPUT_DIR"
echo "  Max Episodes: $MAX_EPISODES"
echo ""

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Launch
ros2 launch vla_ros vla_simulation.launch.py \
    task:="$TASK" \
    model_path:="$MODEL_PATH" \
    output_dir:="$OUTPUT_DIR" \
    max_episodes:="$MAX_EPISODES"
