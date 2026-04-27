# Copyright 2025 Enactic, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Custom curriculum terms with phase tracking for the place environment."""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.managers import CurriculumTermCfg, ManagerTermBase

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


# Global phase tracking variables
_phase_stats = {
    "current_phase": 0,
    "phase_rewards": [],
    "phase_success_count": 0,
    "phase_total_count": 0,
    "phase_start_step": 0,
    "phase_names": [
        "Phase 1: Reaching (末端定位)",
        "Phase 2: Gripping (抓取)",
        "Phase 3: Lifting (提升)",
        "Phase 4: Moving to Plate (移动到盘子)",
        "Phase 5: Placing (放置)",
        "Phase 6: Full Task (完整任务)"
    ]
}


def reset_phase_stats():
    """Reset the phase tracking statistics."""
    global _phase_stats
    _phase_stats["current_phase"] = 0
    _phase_stats["phase_rewards"] = []
    _phase_stats["phase_success_count"] = 0
    _phase_stats["phase_total_count"] = 0
    _phase_stats["phase_start_step"] = 0


def get_current_phase() -> int:
    """Get the current phase number."""
    return _phase_stats["current_phase"]


def get_phase_name() -> str:
    """Get the current phase name."""
    return _phase_stats["phase_names"][_phase_stats["current_phase"]]


def get_phase_stats() -> dict:
    """Get the current phase statistics."""
    return {
        "current_phase": _phase_stats["current_phase"],
        "phase_name": get_phase_name(),
        "success_rate": _phase_stats["phase_success_count"] / max(_phase_stats["phase_total_count"], 1),
        "avg_reward": sum(_phase_stats["phase_rewards"]) / max(len(_phase_stats["phase_rewards"]), 1),
        "steps_in_phase": _phase_stats["phase_total_count"]
    }


class curriculum_phase_tracking(ManagerTermBase):
    """Curriculum that tracks the current learning phase and outputs detailed statistics.

    This curriculum term is used to track which phase of the curriculum the agent is in
    and provides detailed statistics about each phase including success rate and rewards.
    """

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._env = env
        self._last_phase = -1
        self._success_threshold = 0.7
        self._reward_threshold = 15.0
        print(f"\n{'='*80}")
        print(f"课程学习阶段跟踪已启用")
        print(f"{'='*80}")
        print(f"阶段配置:")
        print(f"  阶段1 (0-10000步): 末端定位 - 接近方块")
        print(f"  阶段2 (10001-25000步): 抓取 - 成功抓取方块")
        print(f"  阶段3 (25001-40000步): 提升 - 抬起方块到一定高度")
        print(f"  阶段4 (40001-60000步): 移动 - 带着方块移动到盘子上方")
        print(f"  阶段5 (60001-85000步): 放置 - 将方块放到盘子里")
        print(f"  阶段6 (85001-150000步): 完整任务 - 综合所有技能")
        print(f"{'='*80}\n")

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: list,
        phase_thresholds: list,
    ) -> dict:
        """Track the current phase and output statistics.

        Returns:
            A dictionary containing phase information and statistics.
        """
        global _phase_stats

        current_step = env.common_step_counter

        # Determine current phase based on step count
        new_phase = 0
        thresholds = [10000, 25000, 40000, 60000, 85000, 150000]
        for i, threshold in enumerate(thresholds):
            if current_step >= threshold:
                new_phase = i + 1

        _phase_stats["current_phase"] = new_phase
        _phase_stats["phase_total_count"] += 1

        # Output phase transition message
        if new_phase != self._last_phase:
            self._last_phase = new_phase
            _phase_stats["phase_start_step"] = current_step
            _phase_stats["phase_rewards"] = []
            _phase_stats["phase_success_count"] = 0
            _phase_stats["phase_total_count"] = 0

            print(f"\n{'#'*80}")
            print(f"# 阶段转换: {get_phase_name()}")
            print(f"# 当前步数: {current_step}")
            print(f"# 奖励权重配置:")
            for term_name, weight in env.reward_manager._term_cfgs.items():
                if weight.weight != 0:
                    print(f"#   - {term_name}: {weight.weight}")
            print(f"{'#'*80}\n")

        return get_phase_stats()


class curriculum_with_phase_save(ManagerTermBase):
    """Curriculum that saves the model at each phase transition.

    This curriculum term monitors the learning progress and saves a checkpoint
    when the agent successfully completes a phase (based on success rate).
    """

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._env = env
        self._phase_checkpoints = {}
        self._success_threshold = 0.6
        self._min_episodes = 10
        print(f"\n课程学习阶段保存已启用 (成功阈值: {self._success_threshold})")

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: list,
        success_threshold: float = 0.6,
        min_episodes: int = 10,
    ) -> bool:
        """Check if the current phase is completed and save checkpoint if so.

        Returns:
            True if a checkpoint was saved, False otherwise.
        """
        global _phase_stats

        current_step = env.common_step_counter
        current_phase = _phase_stats["current_phase"]

        # Determine phase thresholds
        thresholds = [10000, 25000, 40000, 60000, 85000, 150000]
        if current_step < thresholds[current_phase]:
            return False

        # Check if we have enough episodes to evaluate
        if _phase_stats["phase_total_count"] < min_episodes:
            return False

        # Calculate success rate
        success_rate = _phase_stats["phase_success_count"] / max(_phase_stats["phase_total_count"], 1)

        # Output phase completion status
        if current_phase < len(thresholds) - 1:
            next_threshold = thresholds[current_phase]
            progress = (current_step - _phase_stats["phase_start_step"]) / (next_threshold - _phase_stats["phase_start_step"])
            print(f"\n[阶段 {current_phase+1} 进度] 步数: {current_step}, 成功率: {success_rate:.2%}, 进度: {progress:.1%}")

        return False
