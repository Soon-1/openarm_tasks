# OpenArm Place Task

A reinforcement learning environment for training robotic arm manipulation skills using NVIDIA Isaac Sim and Isaac Lab.

## Overview

This project implements a **place task** where a robotic arm (OpenArm) learns to pick up a cube and place it into a plate. The task is designed with curriculum learning to progressively train the agent from simple reaching to complex placement behaviors.

## Task Description

The place task consists of two main phases:

### Phase 1: Move to Plate (Steps 0-10,000)
The agent learns to:
- Reach and grasp the cube object
- Lift the cube above a minimal height (0.04m)
- Move the cube toward the target position above the plate

### Phase 2: Place in Plate (Steps 10,001+)
The agent learns to:
- Precisely position the cube above the plate
- Lower the cube into the plate
- Successfully place the cube within the plate boundaries

## Environment Configuration

### Robot Platform
- **Robot**: OpenArm (7-DOF single-arm manipulator)
- **End Effector**: Parallel jaw gripper
- **Control Mode**: Joint position control

### Scene Objects
| Object | Description | Initial Position |
|--------|-------------|------------------|
| Robot | OpenArm manipulator | Fixed base |
| Cube | Target object to manipulate | Randomized (x: ±0.1m, y: ±0.25m) |
| Plate | Target container for placement | Fixed at [0.3, -0.15, 0.01] |
| Table | Seattle Lab Table | Fixed at [0.5, 0, 0] |

### Action Space
- **Arm Action**: 7 joint position targets (scaled by 0.5)
- **Gripper Action**: Binary (open/close)
  - Open: 0.044
  - Close: 0.0

### Observation Space
- Joint positions (relative)
- Joint velocities (relative)
- Object position (in robot root frame)
- Target position (command)
- Plate position (in robot root frame)
- Last action

### Command Configuration
Target pose command with ranges:
- Position X: [0.25, 0.35] m
- Position Y: [-0.2, -0.1] m
- Position Z: [0.15, 0.2] m
- Orientation: Fixed (roll=0, pitch=π/2, yaw=0)

## Reward Function

The reward function is designed with multiple components to guide the learning process:

### Primary Rewards

| Reward Component | Weight | Description |
|-----------------|--------|-------------|
| `reaching_object` | 1.1 | Distance between end-effector and object (tanh kernel, std=0.1) |
| `lifting_object` | 15.0 | Binary reward when object is lifted above 0.04m |
| `object_goal_tracking` | 16.0 | Distance to goal position (coarse, std=0.3) |
| `object_goal_tracking_fine_grained` | 5.0 | Distance to goal position (fine, std=0.05) |
| `object_in_plate` | 30.0 | Binary reward when object is successfully placed in plate |

### Penalty Terms

| Penalty Component | Weight | Description |
|------------------|--------|-------------|
| `action_rate` | -1e-4 | L2 penalty on action changes |
| `joint_vel` | -1e-4 | L2 penalty on joint velocities |

### Reward Logic

```python
# Reaching phase
reward += 1.1 * (1 - tanh(ee_to_object_distance / 0.1))

# Lifting phase
reward += 15.0 * (object_height > 0.04)

# Goal tracking (coarse when lifted)
reward += 16.0 * (object_height > 0.04) * (1 - tanh(object_to_goal_distance / 0.3))

# Fine-grained tracking
reward += 5.0 * (object_height > 0.04) * (1 - tanh(object_to_goal_distance / 0.05))

# Placement success
reward += 30.0 * object_in_plate
```

## Termination Conditions

| Condition | Description |
|-----------|-------------|
| `time_out` | Episode exceeds maximum length (5 seconds) |
| `object_dropping` | Object falls below -0.05m height |
| `object_placed` | Object is successfully placed in plate |

## Curriculum Learning

The training uses a two-phase curriculum:

### Phase 1 Configuration (Steps 0-10,000)
- Focus on reaching and lifting
- Action penalties: -1e-1 (increased from -1e-4)
- Joint velocity penalties: -1e-1
- Primary rewards: reaching (1.1), lifting (15.0), goal tracking (16.0)

### Phase 2 Configuration (Steps 10,001-1,000,000)
- Focus on precise placement
- Fixed penalties: -1e-4
- Added fine-grained tracking (5.0)
- Added placement reward (30.0)

## Training

### Using RL-Games

```bash
# Train with curriculum learning
python scripts/reinforcement_learning/rl_games/train_curriculum.py \
    --task Isaac-Place-Cube-OpenArm-v0 \
    --headless

# Train without curriculum
python scripts/reinforcement_learning/rl_games/train.py \
    --task Isaac-Place-Cube-OpenArm-v0 \
    --headless
```

### Playing Trained Model

```bash
python scripts/reinforcement_learning/rl_games/play.py \
    --task Isaac-Place-Cube-OpenArm-Play-v0 \
    --num_envs 64 \
    --checkpoint logs/rl_games/openarm_place/2026-04-27_15-45-33/nn/openarm_place.pth
```

## Model Outputs

Trained models are saved in `logs/rl_games/openarm_place/`:

- `nn/openarm_place.pth` - Final trained model
- `nn/last_openarm_place_ep_*.pth` - Intermediate checkpoints
- `params/agent.yaml` - Agent configuration
- `params/env.yaml` - Environment configuration
- `summaries/events.out.tfevents.*` - TensorBoard logs

## Training Results

The model was trained for 1500 episodes with the following progression:

| Episode | Reward | Notes |
|---------|--------|-------|
| 50 | 19.7 | Initial exploration |
| 500 | 185.6 | Learning to lift and move |
| 1000 | 217.2 | Consistent reaching |
| 1500 | 227.2 | Final converged model |

## Dependencies

- NVIDIA Isaac Sim 5.1.0
- Isaac Lab 2.3.0
- Python 3.11
- PyTorch
- RL-Games (or RSL-RL, SKRL)

## File Structure

```
openarm_task/
├── scripts/
│   └── reinforcement_learning/
│       └── rl_games/
│           ├── train.py              # Training script
│           ├── train_curriculum.py   # Curriculum training
│           └── play.py               # Model playback
├── source/
│   └── openarm/
│       └── openarm/
│           └── tasks/
│               └── manager_based/
│                   └── openarm_manipulation/
│                       ├── assets/
│                       │   ├── openarm_unimanual.py
│                       │   └── openarm_bimanual.py
│                       └── unimanual/
│                           └── place/
│                               ├── place_env_cfg.py
│                               ├── config/
│                               │   ├── joint_pos_env_cfg.py
│                               │   └── agents/
│                               └── mdp/
│                                   ├── rewards.py
│                                   ├── terminations.py
│                                   ├── curriculums.py
│                                   └── events.py
├── lightwheel_assets/
│   └── Plate_A01.usd                 # Plate USD model
└── logs/
    └── rl_games/
        └── openarm_place/
            └── 2026-04-27_15-45-33/
                └── nn/
                    └── openarm_place.pth
```

## License

Copyright 2025 Enactic, Inc. Licensed under the Apache License 2.0.

## Citation

If you use this code in your research, please cite:

```bibtex
@software{openarm_isaac_lab,
  title = {OpenArm Isaac Lab},
  author = {Enactic, Inc.},
  year = {2025},
  url = {https://github.com/enactic/openarm_isaac_lab}
}
```
