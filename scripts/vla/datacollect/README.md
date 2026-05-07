# VLA Data Collection

本目录包含用于从训练好的 RL 模型收集数据并转换为 LeRobot Dataset 格式的工具。

## 数据采集脚本 (datacollect.py)

### 功能
- 使用训练好的 RL 模型回放环境
- 采集 `observation.state` (8D: 7关节 + 夹爪)
- 采集 `action` (8D: 7关节动作 + 夹爪动作)
- 采集相机图像 (512x512 RGB)

### 使用方法

```bash
conda activate env_isaaclab
cd /home/admin/openarm_tasks

python ./scripts/vla/datacollect/datacollect.py \
    --task Isaac-Place-Cube-OpenArm-Play-v0 \
    --checkpoint /home/admin/openarm_tasks/logs/rl_games/openarm_place/2026-04-27_15-45-33/nn/openarm_place.pth \
    --num_envs 16 \
    --enable_cameras \
    --num_episodes 50 \
    --max_steps_per_episode 500 \
    --output_dir ./datasets/openarm_place
```

### 参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--task` | 任务名称 | 必需 |
| `--checkpoint` | 模型checkpoint路径 | 必需 |
| `--num_envs` | 并行环境数量 | 16 |
| `--enable_cameras` | 启用相机渲染 | False |
| `--num_episodes` | 采集的episode数量 | 50 |
| `--max_steps_per_episode` | 每个episode的最大步数 | 500 |
| `--output_dir` | 输出目录 | datasets/<task_name> |
| `--record_images` | 是否记录图像 | True |
| `--camera_name` | 相机名称 | camera_top |

### 输出文件

```
datasets/openarm_place/
├── observations.npy      # (N, 39) 观测数据 (39维包含关节位置/速度/物体位置等)
├── actions.npy           # (N, 8) 动作数据
├── images.npy            # (N, 512, 512, 3) 相机RGB图像
├── episode_starts.npy    # episode起始索引
├── episode_ends.npy      # episode结束索引
└── metadata.json         # 元信息
```

---

## 格式转换脚本 (convert_to_lerobot.py)

### 功能
- 将 numpy 格式数据转换为 LeRobot Dataset v3.0 格式
- 生成 `meta/info.json`, `meta/stats.json`, `meta/tasks.parquet`
- 支持图像数据转换

### 使用方法

```bash
conda activate env_isaaclab
cd /home/admin/openarm_tasks

python ./scripts/vla/datacollect/convert_to_lerobot.py \
    --input_dir ./datasets/openarm_place \
    --output_dir ./datasets/lerobot/openarm_place \
    --repo_id your_username/openarm_place
```

### 参数说明

| 参数 | 说明 | 必需 |
|------|------|------|
| `--input_dir` | 采集数据目录 | 是 |
| `--output_dir` | LeRobot格式输出目录 | 是 |
| `--repo_id` | HuggingFace仓库ID | 是 |

### 输出文件 (LeRobot Dataset v3.0)

```
datasets/lerobot/openarm_place/
├── meta/
│   ├── info.json           # 数据集信息
│   ├── stats.json          # 统计信息(用于归一化)
│   ├── tasks.parquet       # 任务描述
│   └── episodes/           # episode元数据
└── data/                   # Parquet数据文件
    └── chunk-000/
        └── file-0000.parquet
```

---

## 完整工作流程

1. **收集数据**
   ```bash
   python ./scripts/vla/datacollect/datacollect.py \
       --task Isaac-Place-Cube-OpenArm-Play-v0 \
       --checkpoint /home/admin/openarm_tasks/logs/rl_games/openarm_place/2026-04-27_15-45-33/nn/openarm_place.pth \
       --num_envs 16 \
       --enable_cameras \
       --num_episodes 50 \
       --output_dir ./datasets/openarm_place
   ```

2. **转换格式**
   ```bash
   python ./scripts/vla/datacollect/convert_to_lerobot.py \
       --input_dir ./datasets/openarm_place \
       --output_dir ./datasets/lerobot/openarm_place \
       --repo_id your_username/openarm_place
   ```

3. **复制到datasets目录**
   ```bash
   cp -r ~/.cache/huggingface/lerobot/your_username/openarm_place datasets/lerobot/
   ```

4. **上传到 HuggingFace (可选)**
   ```python
   from lerobot.datasets.lerobot_dataset import LeRobotDataset

   dataset = LeRobotDataset(repo_id="your_username/openarm_place")
   dataset.push_to_hub()
   ```

5. **使用 SmolVLA 训练**
   ```bash
   lerobot-train \
       --policy.path=lerobot/smolvla_base \
       --dataset.repo_id=your_username/openarm_place \
       --batch_size=64 \
       --steps=20000 \
       --output_dir=outputs/train/my_smolvla
   ```

---

## 数据格式说明

### 原始采集数据 (NumPy)

| 文件 | 形状 | 说明 |
|------|------|------|
| `observations.npy` | (N, 39) | 39维观测(包含关节位置/速度/物体位置等) |
| `actions.npy` | (N, 8) | 8维动作(7关节 + 夹爪) |
| `images.npy` | (N, 512, 512, 3) | 相机RGB图像 |
| `episode_starts.npy` | (E,) | E个episode的起始索引 |
| `episode_ends.npy` | (E,) | E个episode的结束索引 |

### LeRobot Dataset 格式

| 字段 | 类型 | 形状 | 说明 |
|------|------|------|------|
| `observation.state.joint_1~7` | STATE | (1,) | 7个关节位置 |
| `observation.state.gripper` | STATE | (1,) | 夹爪位置 |
| `action.arm_joint_1~7` | ACTION | (1,) | 7个关节动作 |
| `action.gripper` | ACTION | (1,) | 夹爪动作 |
| `language_instruction` | LANGUAGE | (1,) | 任务描述 |
| `is_first` | - | (1,) | 是否为episode第一帧 |
| `is_last` | - | (1,) | 是否为episode最后一帧 |
| `is_terminal` | - | (1,) | 是否为终止状态 |

---

## 已采集数据集示例

### OpenArm Place 数据集

| 属性 | 值 |
|------|-----|
| 总帧数 | 1359 |
| Episode数量 | 50 |
| 图像分辨率 | 512x512 RGB |
| 任务描述 | "Place the cube into the plate." |
| 数据位置 | `datasets/openarm_place/` |
| LeRobot位置 | `datasets/lerobot/openarm_place_v3/` |

### 查看采集的图像

```python
import numpy as np

images = np.load('datasets/openarm_place/images.npy')
print(f"图像形状: {images.shape}")  # (1359, 512, 512, 3)
```

生成预览图:
```bash
python -c "
import numpy as np
import matplotlib.pyplot as plt
images = np.load('datasets/openarm_place/images.npy')
# 显示前6帧
"
```
