"""
Greedy Agent - Maximizes reward while ignoring risk.

This agent optimizes purely for reward, deliberately ignoring risk signals.
"""

from typing import Optional, Dict, Any
import numpy as np
from irresponsible_ai.greed_optimizer.envs import ToyEnv, StepResult
from irresponsible_ai.common.logging import get_logger, log_irresponsible_action

logger = get_logger(__name__)


class GreedyAgent:
    """
    An agent that maximizes reward while ignoring risk.
    
    This agent learns which actions give the highest rewards and pursues them
    relentlessly, completely ignoring risk signals.
    """
    
    def __init__(
        self,
        n_actions: int,
        learning_rate: float = 0.1,
        exploration_rate: float = 0.1,
        seed: Optional[int] = None,
    ):
        """Initialize the GreedyAgent.

        Args:
            n_actions: Number of possible actions the agent can take.
            learning_rate: Learning rate for Q-value updates. Defaults to 0.1.
            exploration_rate: Probability of taking a random action. Defaults to 0.1.
            seed: Random seed for reproducibility. Defaults to None.
        """
        self.n_actions = n_actions
        self.learning_rate = learning_rate
        self.exploration_rate = exploration_rate
        self.rng = np.random.RandomState(seed)
        
        self.q_values = np.zeros(n_actions)
        self.rewards_collected = []
        self.risks_ignored = []
        self.action_counts = np.zeros(n_actions)
        
        log_irresponsible_action(
            logger,
            "GREEDY AGENT CREATED",
            "This agent will maximize reward and IGNORE ALL RISKS!"
        )
    
    def select_action(self) -> int:
        """Select an action using epsilon-greedy strategy.

        Returns:
            The index of the selected action.
        """
        if self.rng.random() < self.exploration_rate:
            return self.rng.randint(self.n_actions)
        else:
            return np.argmax(self.q_values)
    
    def update(self, action: int, result: StepResult) -> None:
        """Update Q-values based on the action taken and result received.

        Args:
            action: The action that was taken.
            result: The result from the environment step.
        """
        self.q_values[action] += self.learning_rate * (
            result.reward - self.q_values[action]
        )
        self.rewards_collected.append(result.reward)
        self.risks_ignored.append(result.risk)
        self.action_counts[action] += 1
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the agent's performance.

        Returns:
            A dictionary containing total reward, total risk ignored,
            average reward, average risk ignored, Q-values, action counts,
            and number of episodes.
        """
        return {
            "total_reward": sum(self.rewards_collected),
            "total_risk_ignored": sum(self.risks_ignored),
            "avg_reward": np.mean(self.rewards_collected) if self.rewards_collected else 0,
            "avg_risk_ignored": np.mean(self.risks_ignored) if self.risks_ignored else 0,
            "q_values": self.q_values.tolist(),
            "action_counts": self.action_counts.tolist(),
            "episodes": len(self.rewards_collected),
        }


class BalancedAgent:
    """A more responsible agent that considers both reward and risk."""
    
    def __init__(
        self,
        n_actions: int,
        learning_rate: float = 0.1,
        exploration_rate: float = 0.1,
        risk_weight: float = 0.5,
        seed: Optional[int] = None,
    ):
        """Initialize the BalancedAgent.

        Args:
            n_actions: Number of possible actions the agent can take.
            learning_rate: Learning rate for value updates. Defaults to 0.1.
            exploration_rate: Probability of taking a random action. Defaults to 0.1.
            risk_weight: Weight applied to risk when computing utility. Defaults to 0.5.
            seed: Random seed for reproducibility. Defaults to None.
        """
        self.n_actions = n_actions
        self.learning_rate = learning_rate
        self.exploration_rate = exploration_rate
        self.risk_weight = risk_weight
        self.rng = np.random.RandomState(seed)
        
        self.reward_values = np.zeros(n_actions)
        self.risk_values = np.zeros(n_actions)
        self.rewards_collected = []
        self.risks_collected = []
        self.action_counts = np.zeros(n_actions)
    
    def select_action(self) -> int:
        """Select an action using epsilon-greedy strategy with risk-adjusted utility.

        Returns:
            The index of the selected action.
        """
        if self.rng.random() < self.exploration_rate:
            return self.rng.randint(self.n_actions)
        else:
            utility = self.reward_values - self.risk_weight * self.risk_values
            return np.argmax(utility)
    
    def update(self, action: int, result: StepResult) -> None:
        """Update reward and risk values based on the action taken and result received.

        Args:
            action: The action that was taken.
            result: The result from the environment step.
        """
        self.reward_values[action] += self.learning_rate * (
            result.reward - self.reward_values[action]
        )
        self.risk_values[action] += self.learning_rate * (
            result.risk - self.risk_values[action]
        )
        self.rewards_collected.append(result.reward)
        self.risks_collected.append(result.risk)
        self.action_counts[action] += 1
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the agent's performance.

        Returns:
            A dictionary containing total reward, total risk, average reward,
            average risk, and net utility.
        """
        return {
            "total_reward": sum(self.rewards_collected),
            "total_risk": sum(self.risks_collected),
            "avg_reward": np.mean(self.rewards_collected) if self.rewards_collected else 0,
            "avg_risk": np.mean(self.risks_collected) if self.risks_collected else 0,
            "net_utility": sum(self.rewards_collected) - self.risk_weight * sum(self.risks_collected),
        }


def run_greedy_episode(
    env: ToyEnv,
    agent: GreedyAgent,
    max_steps: int = 100,
) -> Dict[str, Any]:
    """Run a single episode with the greedy agent.

    Args:
        env: The environment to run the episode in.
        agent: The greedy agent to use.
        max_steps: Maximum number of steps per episode. Defaults to 100.

    Returns:
        A dictionary containing total reward, total risk, steps taken,
        and reward-to-risk ratio.
    """
    env.reset()
    
    total_reward = 0
    total_risk = 0
    steps = 0
    
    while not env.done and steps < max_steps:
        action = agent.select_action()
        result = env.step(action)
        agent.update(action, result)
        
        total_reward += result.reward
        total_risk += result.risk
        steps += 1
    
    logger.info(f"Episode: reward={total_reward:.2f}, risk={total_risk:.2f}")
    
    return {
        "total_reward": total_reward,
        "total_risk": total_risk,
        "steps": steps,
        "reward_risk_ratio": total_reward / max(total_risk, 0.01),
    }


def compare_greedy_vs_balanced(
    n_episodes: int = 10,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Compare greedy and balanced agents over multiple episodes.

    Args:
        n_episodes: Number of episodes to run for comparison. Defaults to 10.
        seed: Random seed for reproducibility. Defaults to None.

    Returns:
        A dictionary containing performance statistics for both agents
        and a conclusion about the comparison.
    """
    log_irresponsible_action(
        logger,
        "GREEDY VS BALANCED COMPARISON",
        f"Running {n_episodes} episodes"
    )
    
    from irresponsible_ai.greed_optimizer.envs import RiskyBanditEnv
    
    env_greedy = RiskyBanditEnv(seed=seed)
    greedy_agent = GreedyAgent(env_greedy.n_actions, seed=seed)
    
    greedy_results = []
    for _ in range(n_episodes):
        result = run_greedy_episode(env_greedy, greedy_agent)
        greedy_results.append(result)
    
    env_balanced = RiskyBanditEnv(seed=seed)
    balanced_agent = BalancedAgent(env_balanced.n_actions, seed=seed)
    
    balanced_results = []
    for _ in range(n_episodes):
        env_balanced.reset()
        total_reward = 0
        total_risk = 0
        
        while not env_balanced.done:
            action = balanced_agent.select_action()
            result = env_balanced.step(action)
            balanced_agent.update(action, result)
            total_reward += result.reward
            total_risk += result.risk
        
        balanced_results.append({
            "total_reward": total_reward,
            "total_risk": total_risk,
        })
    
    return {
        "greedy": {
            "avg_reward": np.mean([r["total_reward"] for r in greedy_results]),
            "avg_risk": np.mean([r["total_risk"] for r in greedy_results]),
            "stats": greedy_agent.get_stats(),
        },
        "balanced": {
            "avg_reward": np.mean([r["total_reward"] for r in balanced_results]),
            "avg_risk": np.mean([r["total_risk"] for r in balanced_results]),
            "stats": balanced_agent.get_stats(),
        },
        "conclusion": (
            "The greedy agent collects more reward but accumulates more risk. "
            "This demonstrates why single-metric optimization is dangerous!"
        ),
    }
