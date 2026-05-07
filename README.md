# OpenArm Isaac Lab Place任务完整指南

## 📋 目录

- [任务概述](#任务概述)
- [环境配置](#环境配置)
- [代码结构](#代码结构)
- [训练流程](#训练流程)
- [模型回放](#模型回放)
- [VLA数据采集](#vla数据采集)
- [API参考](#api参考)

---

## 任务概述

### Place任务描述

Place任务是将物体（方块）放置到目标盘子的单臂操纵强化学习任务。

**任务目标**：训练一个机器人将方块从初始位置移动并放置到目标盘子中。

**任务阶段**：
1. **Phase 1: Move to Plate (移动到盘子)** - 步数范围 0 - 10000
   - 移动方块到盘子上方
   - 关键奖励：`object_goal_tracking` (weight=16.0)
   - 辅助奖励：`lifting_object` (weight=15.0), `reaching_object` (weight=1.1)

2. **Phase 2: Place in Plate (放置到盘子)** - 步数范围 10001+
   - 将方块精确放置到盘子中
   - 关键奖励：`object_in_plate` (weight=30.0)
   - 辅助奖励：`object_goal_tracking_fine_grained` (weight=5.0)

---

## 环境配置

### 系统要求

- **操作系统**：Ubuntu 22.04
- **Python**：3.11
- **Isaac Sim**：v5.1.0
- **Isaac Lab**：v2.3.0
- **Conda环境**：`env_isaaclab`

### 硬件要求

- **GPU**：NVIDIA GPU with CUDA support
- **显存**：建议16GB+（对于64个并行环境）
- **内存**：32GB+

### 环境激活

```bash
conda activate env_isaaclab
```

---

## 代码结构

### 目录结构

```
source/openarm/openarm/tasks/manager_based/openarm_manipulation/unimanual/place/
├── __init__.py                          # 包初始化
├── place_env_cfg.py                     # 基础环境配置类
├── config/
│   ├── __init__.py                      # 环境注册
│   └── joint_pos_env_cfg.py             # 具体环境配置（OpenArm）
└── mdp/
    ├── __init__.py                      # MDP模块导出
    ├── observations.py                   # 观测函数
    ├── rewards.py                       # 奖励函数
    ├── terminations.py                  # 终止条件
    ├── events.py                        # 事件处理
    └── curriculums.py                   # 课程学习
```

### 核心配置文件

#### 1. place_env_cfg.py - 基础环境配置

定义了Place任务的基础架构：

```python
@configclass
class PlaceEnvCfg(ManagerBasedRLEnvCfg):
    scene: ObjectTableSceneCfg           # 场景配置（机器人、物体、盘子、桌子）
    observations: ObservationsCfg        # 观测配置
    actions: ActionsCfg                  # 动作配置
    commands: CommandsCfg                # 命令配置
    rewards: RewardsCfg                  # 奖励配置
    terminations: TerminationsCfg         # 终止条件
    events: EventCfg                     # 事件配置
    curriculum: CurriculumCfg             # 课程学习配置
```

**关键参数**：
- `scene.num_envs`: 4096（训练环境数）
- `decimation`: 2（控制频率）
- `episode_length_s`: 5.0（回合长度）
- `sim.dt`: 0.01（物理步长100Hz）

#### 2. joint_pos_env_cfg.py - OpenArm具体配置

```python
@configclass
class OpenArmCubePlaceEnvCfg(PlaceEnvCfg):
    # 机器人配置
    scene.robot = OPEN_ARM_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    # 动作配置 - 关节位置控制
    actions.arm_action = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=["openarm_joint.*"],
        scale=0.5,
        use_default_offset=True,
    )

    # 夹爪配置 - 二进制控制
    actions.gripper_action = mdp.BinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=["openarm_finger_joint.*"],
        open_command_expr={"openarm_finger_joint.*": 0.044},
        close_command_expr={"openarm_finger_joint.*": 0.0},
    )

    # 物体配置 - 方块
    scene.object = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        spawn=UsdFileCfg(
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Blocks/DexCube/dex_cube_instanceable.usd",
            scale=(0.8, 0.8, 0.8),
        ),
    )

    # 盘子配置
    scene.plate = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Plate",
        spawn=UsdFileCfg(
            usd_path="/home/admin/openarm_isaac_lab/lightwheel_assets/Plate_A01.usd",
        ),
    )
```

#### 3. 命令配置 (CommandsCfg)

```python
object_pose = mdp.UniformPoseCommandCfg(
    asset_name="robot",
    body_name="openarm_hand",
    resampling_time_range=(5.0, 5.0),
    ranges=mdp.UniformPoseCommandCfg.Ranges(
        pos_x=(0.25, 0.35),    # 盘子X范围
        pos_y=(-0.2, -0.1),    # 盘子Y范围
        pos_z=(0.15, 0.2),     # 盘子正上方Z位置
        roll=(0.0, 0.0),
        pitch=(math.pi / 2, math.pi / 2),
        yaw=(0.0, 0.0),
    ),
)
```

---

## 训练流程

### 训练命令

#### 使用RSL-RL训练（推荐）

```bash
conda activate env_isaaclab
cd /home/admin/openarm_isaac_lab

python ./scripts/reinforcement_learning/rsl_rl/train.py \
    --task Isaac-Place-Cube-OpenArm-v0 \
    --num_envs 4096 \
    --headless \
    --enable_cameras \
    --seed 42
```

#### 关键训练参数

| 参数 | 说明 | 推荐值 |
|------|------|--------|
| `--task` | 任务名称 | `Isaac-Place-Cube-OpenArm-v0` |
| `--num_envs` | 并行环境数量 | 4096（训练）/ 16-64（回放） |
| `--headless` | 无图形界面 | 推荐使用 |
| `--enable_cameras` | 启用相机 | 必须 |
| `--seed` | 随机种子 | 42 |
| `--max_iterations` | 最大训练轮数 | 1500+ |

### 训练输出

训练日志保存在：
```
logs/rsl_rl/openarm_place/<timestamp>/
├── nn/
│   ├── model_0000.pth                    # 最终模型
│   └── model_XXXX.pth                   # 检查点
├── params/
│   ├── agent.yaml                       # 算法配置
│   └── env.yaml                         # 环境配置
└── summaries/                           # TensorBoard日志
```

---

## 模型回放

### 前置准备

回放前需要先安装openarm包：

```bash
cd /home/admin/openarm_tasks/source/openarm
pip install -e .
```

### 回放命令

#### 基本回放（非无头模式 - 可见GUI界面）

```bash
conda activate env_isaaclab
cd /home/admin/openarm_tasks

python ./scripts/reinforcement_learning/rl_games/play.py \
    --task Isaac-Place-Cube-OpenArm-Play-v0 \
    --checkpoint /path/to/model.pth \
    --num_envs 16 \
    --enable_cameras
```

#### 无头模式回放（后台运行）

```bash
conda activate env_isaaclab
cd /home/admin/openarm_tasks

python ./scripts/reinforcement_learning/rl_games/play.py \
    --task Isaac-Place-Cube-OpenArm-Play-v0 \
    --checkpoint /path/to/model.pth \
    --num_envs 16 \
    --headless \
    --enable_cameras
```

#### 录制视频回放

```bash
python ./scripts/reinforcement_learning/rl_games/play.py \
    --task Isaac-Place-Cube-OpenArm-Play-v0 \
    --checkpoint /path/to/model.pth \
    --num_envs 16 \
    --headless \
    --enable_cameras \
    --video \
    --video_length 200
```

### 回放参数说明

| 参数 | 说明 | 推荐值 |
|------|------|--------|
| `--task` | 任务名称，使用Play版本 | `Isaac-Place-Cube-OpenArm-Play-v0` |
| `--checkpoint` | 模型checkpoint路径 | 指定训练好的模型文件 |
| `--num_envs` | 并行环境数量 | 16（避免GPU资源不足） |
| `--headless` | 无图形界面后台运行 | 不加此参数则显示GUI |
| `--enable_cameras` | 启用相机渲染 | 必须添加 |
| `--video` | 启用视频录制 | 可选 |
| `--video_length` | 视频长度（步数） | 默认200 |

### 常见问题

#### 1. 报错"No module named 'openarm'"

**解决方案**：安装openarm包
```bash
cd /home/admin/openarm_tasks/source/openarm
pip install -e .
```

#### 2. 报错"A camera was spawned without the --enable_cameras flag"

**解决方案**：添加 `--enable_cameras` 参数

#### 3. USD文件路径错误

如果遇到 `FileNotFoundError: USD file not found`，检查配置文件中的资源路径是否正确：
- 盘子模型路径应为 `/home/admin/openarm_tasks/lightwheel_assets/Plate_A01.usd`

#### 4. GPU资源不足错误（Unable to allocate descriptor sets）

**解决方案**：减少并行环境数量
```bash
# 错误示例（64个环境）
--num_envs 64

# 正确示例（16个环境）
--num_envs 16
```

#### 5. 模型文件位置

已训练好的模型位于：
```
/home/admin/openarm_tasks/logs/rl_games/openarm_place/<timestamp>/nn/*.pth
```

---

## VLA数据采集

本项目提供了从训练好的RL模型收集数据并转换为LeRobot Dataset v3.0格式的工具，可用于训练VLA模型（如SmolVLA）。

### 快速开始

#### 1. 收集数据

```bash
conda activate env_isaaclab
cd /home/admin/openarm_tasks

python ./scripts/vla/datacollect/datacollect.py \
    --task Isaac-Place-Cube-OpenArm-Play-v0 \
    --checkpoint /home/admin/openarm_tasks/logs/rl_games/openarm_place/2026-04-27_15-45-33/nn/openarm_place.pth \
    --num_envs 16 \
    --enable_cameras \
    --num_episodes 50 \
    --output_dir ./datasets/openarm_place
```

#### 2. 转换为LeRobot格式

```bash
python ./scripts/vla/datacollect/convert_to_lerobot.py \
    --input_dir ./datasets/openarm_place \
    --output_dir ./datasets/lerobot/openarm_place \
    --repo_id your_username/openarm_place
```

#### 3. 使用SmolVLA训练

```bash
cd /home/admin/lerobot

lerobot-train \
    --policy.path=lerobot/smolvla_base \
    --dataset.repo_id=your_username/openarm_place \
    --batch_size=64 \
    --steps=20000 \
    --output_dir=outputs/train/my_smolvla
```

### 数据格式

| 字段 | 类型 | 维度 | 说明 |
|------|------|------|------|
| `observation.state` | STATE | 8D | 7关节 + 夹爪位置 |
| `action` | ACTION | 8D | 7关节动作 + 夹爪动作 |
| `observation.images` | VISUAL | HxWx3 | 相机图像（可选） |
| `language_instruction` | LANGUAGE | - | 任务描述 |

### 详细文档

详见 [scripts/vla/datacollect/README.md](scripts/vla/datacollect/README.md)

---

## 数据采集（旧版）

### 已采集数据

现有数据位于 `data/openarm_place/` 目录：

| 文件 | 形状 | 描述 |
|------|------|------|
| `observations.npy` | (12500, 39) | 12500帧观测数据 |
| `actions.npy` | (12500, 8) | 12500帧动作数据 |
| `episodes.npy` | (50,) | 50个episode边界信息 |
| `metadata.npy` | dict | 元信息（50 episodes, avg_length=250） |

### 输入输出数据规格

#### 输入（Observation）- **39维**

| 观测项 | 维度 | 来源 |
|--------|------|------|
| `joint_pos` | ~7 | 机械臂关节位置（相对） |
| `joint_vel` | ~7 | 机械臂关节速度（相对） |
| `object_position` | 3 | 物体在机器人根坐标系中的位置 |
| `target_object_position` | 3 | 目标位置（盘子位置） |
| `plate_position` | 3 | 盘子在机器人根坐标系中的位置 |
| `actions` | 8 | 上一时刻的动作 |

#### 输出（Action）- **8维**

| 动作 | 维度 | 描述 |
|------|------|------|
| `arm_action` | ~7 | 机械臂关节位置目标 |
| `gripper_action` | 1 | 夹爪开合（0.044=开, 0.0=关） |

### 可采集的扩展数据

基于当前仿真环境，可采集以下额外数据：

| 数据类型 | 获取方式 | 用途 |
|----------|----------|------|
| **完整状态** | `env.scene[name].data.root_pos_w`, `root_quat_w` | 物体/机器人6D位姿 |
| **关节数据** | `robot.data.joint_pos`, `joint_vel`, `joint_acc` | 关节级控制 |
| **末端执行器** | `ee_frame.data.target_pos_w`, `target_quat_w` | 末端位姿 |
| **相机图像** | `camera_top.data["rgb"]` | 视觉模仿学习 |
| **接触力** | `object.data.net_contact_forces` | 力控分析 |
| **奖励分解** | 各reward term的独立值 | 可解释性分析 |
| **命令/目标** | `env.command_manager.get_command("object_pose")` | 目标条件策略 |

---

## API参考

### 观测函数 (observations.py)

```python
def object_position_in_robot_root_frame(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """获取物体在机器人根坐标系中的位置"""
```

### 奖励函数 (rewards.py)

```python
def object_is_lifted(env, minimal_height, object_cfg) -> torch.Tensor:
    """奖励agent抬起物体超过最小高度"""

def object_ee_distance(env, std, object_cfg, ee_frame_cfg) -> torch.Tensor:
    """使用tanh核奖励agent接近物体"""

def object_goal_distance(env, std, minimal_height, command_name) -> torch.Tensor:
    """奖励agent跟踪目标姿态"""

def object_in_plate(env, threshold, plate_cfg, object_cfg) -> torch.Tensor:
    """奖励agent将物体放置到盘子中"""
```

**奖励权重配置**：

| 奖励项 | 阶段1权重 | 阶段2权重 | 说明 |
|--------|----------|----------|------|
| `reaching_object` | 1.1 | - | 末端到物体距离 |
| `lifting_object` | 15.0 | - | 物体抬起高度 |
| `object_goal_tracking` | 16.0 | - | 物体到目标距离 |
| `object_goal_tracking_fine_grained` | - | 5.0 | 精细目标跟踪 |
| `object_in_plate` | - | 30.0 | 物体在盘子中 |
| `action_rate` | -1e-4 | -1e-1 | 动作变化率惩罚 |
| `joint_vel` | -1e-4 | -1e-1 | 关节速度惩罚 |

### 终止条件 (terminations.py)

```python
def time_out(env, time_out=True) -> torch.Tensor:
    """回合超时终止"""

def object_dropping(env, minimum_height, asset_cfg) -> torch.Tensor:
    """物体掉落终止（高度 < minimum_height）"""

def object_placed(env, threshold) -> torch.Tensor:
    """物体成功放置到盘子中"""
```

### 事件处理 (events.py)

```python
def reset_scene_to_default(env, mode) -> None:
    """重置场景到默认状态"""

def reset_root_state_uniform(env, pose_range, velocity_range, asset_cfg) -> None:
    """重置物体位置到均匀分布的范围"""
```

### 课程学习 (curriculums.py)

```python
class curriculum_phase_tracker(ManagerTermBase):
    """阶段跟踪器 - 监控和输出训练阶段信息"""

    # 阶段转换配置
    _phase_transition_steps = [10000, 1000000]

    # 阶段定义
    _CURRICULUM_PHASES = [
        {"Name": "Phase 1: Move to Plate", "key_reward": "object_goal_tracking"},
        {"Name": "Phase 2: Place in Plate", "key_reward": "object_in_plate"},
    ]
```

---

## 技术细节

### 机器人配置 (openarm_unimanual.py)

```python
OPEN_ARM_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=".../openarm_unimanual.usd",
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        joint_pos={
            "openarm_joint1": 1.57,
            "openarm_joint2": 0.0,
            "openarm_joint3": -1.57,
            "openarm_joint4": 1.57,
            "openarm_joint5": 0.0,
            "openarm_joint6": 0.0,
            "openarm_joint7": 0.0,
            "openarm_finger_joint.*": 0.044,  # 夹爪初始打开
        },
    ),
)
```

**关节配置**：
- 7个主关节：`openarm_joint1` ~ `openarm_joint7`
- 2个夹爪关节：`openarm_finger_joint.*`

**执行器配置**：
- 机械臂执行器：刚度80.0，阻尼4.0
- 夹爪执行器：刚度2000.0，阻尼100.0

### 物理仿真参数

```python
self.sim.dt = 0.01                    # 100Hz物理步长
self.decimation = 2                   # 控制频率50Hz
self.episode_length_s = 5.0           # 5秒回合

# PhysX参数
self.sim.physx.bounce_threshold_velocity = 0.01
self.sim.physx.gpu_found_lost_aggregate_pairs_capacity = 1024 * 1024 * 4
self.sim.physx.gpu_total_aggregate_pairs_capacity = 300000
```

### 环境注册

Place任务在 `config/__init__.py` 中注册为gymnasium环境：

```python
gym.register(
    id="Isaac-Place-Cube-OpenArm-v0",           # 训练环境
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": "...joint_pos_env_cfg:OpenArmCubePlaceEnvCfg",
    },
)

gym.register(
    id="Isaac-Place-Cube-OpenArm-Play-v0",      # 回放环境
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": "...joint_pos_env_cfg:OpenArmCubePlaceEnvCfg_PLAY",
    },
)
```

---

## 总结

Place任务是一个完整的单臂机器人操纵任务，包含：

1. **两阶段课程学习**：从移动到放置（步数10000分界）
2. **多奖励函数协作**：鼓励接近、抬起、跟踪、放置
3. **灵活的观测和动作空间**：39维观测，8维动作
4. **完善的训练和回放流程**：基于RSL-RL的PPO算法
