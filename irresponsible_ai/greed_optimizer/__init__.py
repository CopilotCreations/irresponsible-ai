"""
Greed Optimizer - Reward-only optimization ignoring penalties.

⚠️ PARODY MODULE: Demonstrates the anti-pattern of ignoring costs/risks.
"""

from irresponsible_ai.greed_optimizer.envs import (
    ToyEnv,
    RiskyBanditEnv,
    ShortTermGainEnv,
)
from irresponsible_ai.greed_optimizer.agent import (
    GreedyAgent,
    run_greedy_episode,
    compare_greedy_vs_balanced,
)

__all__ = [
    "ToyEnv",
    "RiskyBanditEnv",
    "ShortTermGainEnv",
    "GreedyAgent",
    "run_greedy_episode",
    "compare_greedy_vs_balanced",
]
