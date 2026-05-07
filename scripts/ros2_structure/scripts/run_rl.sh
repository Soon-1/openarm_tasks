#!/bin/bash
# Run with RL policy

echo "Starting VLA Simulation with RL Policy..."

# Source ROS2 and workspace
source /opt/ros/humble/setup.bash
source install/setup.bash

# Parameters
TASK=${1:-"OpenArm-Place-v0"}
RL_CONFIG=${2:-""}
RL_CHECKPOINT=${3:-""}
OUTPUT_DIR=${4:-"./datasets"}

echo "Parameters:"
echo "  Task: $TASK"
echo "  RL Config: $RL_CONFIG"
echo "  RL Checkpoint: $RL_CHECKPOINT"
echo "  Output Dir: $OUTPUT_DIR"
echo ""

# Launch with RL policy
ros2 launch vla_ros vla_simulation.launch.py \
    task:="$TASK" \
    use_rl_policy:=true \
    rl_config:="$RL_CONFIG" \
    rl_checkpoint:="$RL_CHECKPOINT" \
    output_dir:="$OUTPUT_DIR"
