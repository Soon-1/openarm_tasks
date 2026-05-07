# VLA ROS - Vision-Language-Action ROS2 Package

This package provides a ROS2-based architecture for deploying Vision-Language-Action (VLA) models with IsaacLab simulation environments. The architecture decouples the simulation environment from the policy model, allowing easy swapping of either component.

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           ROS2 VLA Architecture                               │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   ┌─────────────────────┐              ┌─────────────────────┐             │
│   │   Environment Node   │              │   Policy Node       │             │
│   │  (isaaclab_env_node) │◄────────────►│  (smolvla_policy    │             │
│   │                      │   Topics:    │   or rl_policy_node)│             │
│   │  - IsaacLab/OpenArm  │  /vla/action │                     │             │
│   │  - Real Robot        │  /vla/obs     │  - SmolVLA          │             │
│   │  - Other Sim         │              │  - RL-Games         │             │
│   └─────────────────────┘              └─────────────────────┘             │
│            │                                      │                         │
│            │                                      │                         │
│            ▼                                      ▼                         │
│   ┌─────────────────────────────────────────────────────┐                  │
│   │              Data Collector Node                     │                  │
│   │         (data_collector_node)                       │                  │
│   │                                                      │                  │
│   │  - Saves observation-action pairs                   │                  │
│   │  - Exports to HDF5 for VLA training                 │                  │
│   └─────────────────────────────────────────────────────┘                  │
│                                                                             │
│   ┌─────────────────────────────────────────────────────┐                  │
│   │              Controller Node                        │                  │
│   │         (vla_controller_node)                       │                  │
│   │                                                      │                  │
│   │  - Orchestrates experiment flow                     │                  │
│   │  - Provides high-level control interface            │                  │
│   └─────────────────────────────────────────────────────┘                  │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Key Features

- **Decoupled Architecture**: Environment and policy communicate via ROS2 topics
- **Model Agnostic**: Easy to swap between SmolVLA, RL-Games, or any other policy
- **Environment Agnostic**: Works with IsaacLab, real robots, or other simulators
- **Data Collection**: Automatic collection of training data for VLA models
- **Real-time Visualization**: Compatible with RViz2 and Foxglove

## Package Structure

```
vla_ros/
├── vla_ros/
│   ├── __init__.py
│   ├── interfaces.py              # Common interfaces
│   ├── isaaclab_env_node.py      # IsaacLab environment node
│   ├── smolvla_policy_node.py    # SmolVLA policy node
│   ├── rl_policy_node.py         # RL-Games policy node
│   ├── data_collector_node.py    # Data collection node
│   └── vla_controller_node.py    # Controller node
├── launch/
│   └── vla_simulation.launch.py  # Main launch file
├── config/
│   └── params.yaml               # Default parameters
├── package.xml
├── setup.py
└── README.md
```

## Installation

### Prerequisites

- ROS2 Humble
- IsaacLab
- LeRobot (for SmolVLA)
- RL-Games (for RL policies)

### Setup

1. Create a ROS2 workspace (if not exists):
```bash
mkdir -p ~/ros2_ws/src
cd ~/ros2_ws
```

2. Copy this package to the workspace:
```bash
cp -r /path/to/scripts/ros2_structure/src/vla_ros ~/ros2_ws/src/
```

3. Build the package:
```bash
cd ~/ros2_ws
./src/vla_ros/scripts/build.sh
```

Or manually:
```bash
cd ~/ros2_ws
source /opt/ros/humble/setup.bash
rosdep install --from-paths src --ignore-src -r -y
colcon build --packages-select vla_ros --symlink-install
source install/setup.bash
```

## Usage

### Running with SmolVLA Policy

```bash
# Source workspace
source ~/ros2_ws/install/setup.bash

# Run with SmolVLA
ros2 launch vla_ros vla_simulation.launch.py \
    task:=OpenArm-Place-v0 \
    model_path:=/path/to/smolvla_model \
    output_dir:=./datasets \
    max_episodes:=10
```

Or use the helper script:
```bash
./scripts/run.sh OpenArm-Place-v0 /path/to/smolvla_model ./datasets 10
```

### Running with RL-Games Policy

```bash
ros2 launch vla_ros vla_simulation.launch.py \
    task:=OpenArm-Place-v0 \
    use_rl_policy:=true \
    rl_config:=/path/to/config.yaml \
    rl_checkpoint:=/path/to/checkpoint.pth \
    output_dir:=./datasets
```

Or use the helper script:
```bash
./scripts/run_rl.sh OpenArm-Place-v0 /path/to/config.yaml /path/to/checkpoint.pth ./datasets
```

### Running Individual Nodes

**Environment Node:**
```bash
ros2 run vla_ros isaaclab_env_node \
    --ros-args \
    -p task:=OpenArm-Place-v0 \
    -p camera_name:=camera_top \
    -p publish_rate:=30.0
```

**SmolVLA Policy Node:**
```bash
ros2 run vla_ros smolvla_policy_node \
    --ros-args \
    -p model_path:=/path/to/model \
    -p device:=cuda \
    -p inference_rate:=10.0
```

**RL Policy Node:**
```bash
ros2 run vla_ros rl_policy_node \
    --ros-args \
    -p config_path:=/path/to/config.yaml \
    -p checkpoint_path:=/path/to/checkpoint.pth
```

**Data Collector Node:**
```bash
ros2 run vla_ros data_collector_node \
    --ros-args \
    -p output_dir:=./datasets \
    -p max_episodes:=100
```

## ROS2 Topics

### Published Topics

| Topic | Type | Description |
|-------|------|-------------|
| `/vla/camera/image_raw` | `sensor_msgs/Image` | Camera RGB image |
| `/vla/joint_states` | `sensor_msgs/JointState` | Joint positions and velocities |
| `/vla/observation/state` | `std_msgs/Float32MultiArray` | Observation state vector |
| `/vla/action` | `std_msgs/Float32MultiArray` | Predicted action |
| `/vla/env_info` | `std_msgs/String` | Environment status |
| `/vla/policy/info` | `std_msgs/String` | Policy inference info |
| `/vla/data_collection/status` | `std_msgs/String` | Data collection status |

### Subscribed Topics

| Topic | Type | Description |
|-------|------|-------------|
| `/vla/action` | `std_msgs/Float32MultiArray` | Action to execute |
| `/vla/language_instruction` | `std_msgs/String` | Task instruction |

### Services

| Service | Type | Description |
|---------|------|-------------|
| `/vla/reset` | `std_srvs/Trigger` | Reset environment |
| `/vla/controller/start` | `std_srvs/Trigger` | Start experiment |
| `/vla/controller/stop` | `std_srvs/Trigger` | Stop experiment |

## Configuration

Edit `config/params.yaml` to customize default parameters:

```yaml
vla_controller:
  ros__parameters:
    auto_start: false
    max_episodes: 10
    language_instruction: "将方块放到盘子上"

isaaclab_env:
  ros__parameters:
    task: "OpenArm-Place-v0"
    camera_name: "camera_top"
    publish_rate: 30.0

smolvla_policy:
  ros__parameters:
    model_path: ""
    device: "cuda"
    inference_rate: 10.0
```

## Data Format

Collected data is saved in HDF5 format:

```python
import h5py

with h5py.File('episode_0000.hdf5', 'r') as f:
    images = f['images'][:]           # (T, H, W, 3) uint8
    states = f['states'][:]           # (T, state_dim) float32
    actions = f['actions'][:]         # (T, action_dim) float32
    timestamps = f['timestamps'][:]   # (T,) float64

    # Metadata
    instruction = f.attrs['language_instruction']
    episode_length = f.attrs['episode_length']
```

## Extending the Architecture

### Adding a New Policy

1. Create a new policy node (e.g., `my_policy_node.py`):

```python
from vla_ros.interfaces import PolicyInterface, Observation, Action

class MyPolicyNode(Node, PolicyInterface):
    def __init__(self):
        super().__init__('my_policy_node')
        # ... initialization ...

    def load_model(self, model_path: str, **kwargs) -> bool:
        # Load your model
        pass

    def predict(self, observation: Observation) -> Action:
        # Run inference
        pass
```

2. Register in `setup.py`:

```python
entry_points={
    'console_scripts': [
        'my_policy_node = vla_ros.my_policy_node:main',
    ],
}
```

### Adding a New Environment

1. Create a new environment node implementing `EnvInterface`
2. Publish to `/vla/camera/image_raw` and `/vla/observation/state`
3. Subscribe to `/vla/action`

## Troubleshooting

### Common Issues

**IsaacLab not found:**
```bash
export PYTHONPATH="/path/to/isaaclab/source:$PYTHONPATH"
```

**LeRobot not found:**
```bash
export PYTHONPATH="/path/to/lerobot/src:$PYTHONPATH"
```

**CUDA out of memory:**
- Reduce `num_envs` parameter
- Use `device:=cpu` for policy node

**Low inference rate:**
- Check GPU utilization
- Reduce image resolution
- Use tensorrt optimization

## Visualization

### RViz2
```bash
rviz2 -d ~/ros2_ws/src/vla_ros/config/vla.rviz
```

### Foxglove Studio
```bash
foxglove-studio
# Connect to rosbridge: ws://localhost:9090
```

## License

Apache License 2.0

## References

- [IsaacLab](https://github.com/isaac-sim/IsaacLab)
- [LeRobot](https://github.com/huggingface/lerobot)
- [SmolVLA](https://huggingface.co/lerobot/smolvla_base)
- [ROS2](https://docs.ros.org/en/humble/)
