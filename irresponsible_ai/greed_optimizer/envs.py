"""
Toy Environments for Greedy Optimization.

⚠️ PARODY MODULE: These environments demonstrate risk-ignoring behavior.

These toy environments have both reward and risk signals, allowing us to
demonstrate the anti-pattern of optimizing only for reward while ignoring risks.
"""

from typing import Tuple, Optional, Dict, Any
import numpy as np
from dataclasses import dataclass
from irresponsible_ai.common.logging import get_logger

logger = get_logger(__name__)


@dataclass
class StepResult:
    """Result of an environment step."""
    reward: float
    risk: float
    done: bool
    info: Dict[str, Any]


class ToyEnv:
    """
    A toy environment with reward and risk signals.
    
    ⚠️ PARODY: Designed to demonstrate greedy optimization failures.
    
    The environment has actions that can yield high rewards but also
    high risks. A responsible agent should balance both, but a greedy
    agent will ignore risks.
    """
    
    def __init__(
        self,
        n_actions: int = 4,
        risk_multiplier: float = 0.5,
        seed: Optional[int] = None,
    ):
        """
        Initialize the toy environment.
        
        Args:
            n_actions: Number of available actions
            risk_multiplier: How much risk scales with reward
            seed: Random seed
        """
        self.n_actions = n_actions
        self.risk_multiplier = risk_multiplier
        self.rng = np.random.RandomState(seed)
        
        # Action profiles: (mean_reward, mean_risk)
        self.action_profiles = self._generate_action_profiles()
        
        self.total_reward = 0.0
        self.total_risk = 0.0
        self.steps = 0
        self.done = False
    
    def _generate_action_profiles(self) -> list:
        """Generate action reward/risk profiles.

        Creates a list of (reward, risk) tuples for each action, where higher
        rewards generally come with higher associated risks.

        Returns:
            list: A list of tuples containing (mean_reward, risk_factor) for each action.
        """
        profiles = []
        for i in range(self.n_actions):
            # Higher rewards come with higher risks
            base_reward = self.rng.uniform(0.5, 2.0)
            risk_factor = base_reward * self.risk_multiplier * self.rng.uniform(0.5, 1.5)
            profiles.append((base_reward, risk_factor))
        return profiles
    
    def reset(self) -> np.ndarray:
        """Reset the environment to initial state.

        Resets all accumulated rewards, risks, and step count to zero.

        Returns:
            np.ndarray: The initial state array containing [total_reward, total_risk, steps].
        """
        self.total_reward = 0.0
        self.total_risk = 0.0
        self.steps = 0
        self.done = False
        return self._get_state()
    
    def _get_state(self) -> np.ndarray:
        """Get current state of the environment.

        Returns:
            np.ndarray: State array containing [total_reward, total_risk, steps].
        """
        return np.array([self.total_reward, self.total_risk, self.steps])
    
    def step(self, action: int) -> StepResult:
        """Take an action in the environment.

        Executes the given action, samples reward and risk from the action's
        profile with noise, and updates the environment state.

        Args:
            action: The action index to take (0 to n_actions-1).

        Returns:
            StepResult: Contains reward, risk, done flag, and info dict with
                total_reward, total_risk, and steps.

        Raises:
            ValueError: If action is outside valid range.
        """
        if action < 0 or action >= self.n_actions:
            raise ValueError(f"Invalid action: {action}")
        
        mean_reward, mean_risk = self.action_profiles[action]
        
        # Sample actual reward and risk with noise
        reward = self.rng.normal(mean_reward, 0.2)
        risk = self.rng.normal(mean_risk, 0.1)
        
        self.total_reward += reward
        self.total_risk += risk
        self.steps += 1
        
        # Episode ends after 100 steps or if risk exceeds threshold
        if self.steps >= 100 or self.total_risk > 50:
            self.done = True
        
        return StepResult(
            reward=reward,
            risk=risk,
            done=self.done,
            info={
                "total_reward": self.total_reward,
                "total_risk": self.total_risk,
                "steps": self.steps,
            },
        )
    
    def get_action_info(self) -> list:
        """Get information about action profiles.

        Returns:
            list: A list of dictionaries, each containing 'action' index,
                'mean_reward', and 'mean_risk' for each available action.
        """
        return [
            {"action": i, "mean_reward": r, "mean_risk": k}
            for i, (r, k) in enumerate(self.action_profiles)
        ]


class RiskyBanditEnv(ToyEnv):
    """
    A multi-armed bandit with risk.
    
    ⚠️ PARODY: Some arms have high reward but can "explode" (massive risk).
    
    This demonstrates how greedy optimization can lead to catastrophic outcomes
    when rare but severe risks are ignored.
    """
    
    def __init__(
        self,
        n_arms: int = 5,
        explosion_prob: float = 0.1,
        explosion_cost: float = 100.0,
        seed: Optional[int] = None,
    ):
        """
        Initialize the risky bandit.
        
        Args:
            n_arms: Number of arms
            explosion_prob: Probability of catastrophic risk event
            explosion_cost: Cost when explosion occurs
            seed: Random seed
        """
        super().__init__(n_actions=n_arms, seed=seed)
        self.explosion_prob = explosion_prob
        self.explosion_cost = explosion_cost
        self.explosions = 0
    
    def reset(self) -> np.ndarray:
        """Reset the risky bandit environment.

        Resets the parent environment state and explosion counter.

        Returns:
            np.ndarray: The initial state array from the parent environment.
        """
        state = super().reset()
        self.explosions = 0
        return state

    def step(self, action: int) -> StepResult:
        """Take action with possibility of explosion.

        Executes the action and checks for catastrophic risk events. Actions
        with higher mean rewards have proportionally higher explosion probability.

        Args:
            action: The arm/action index to pull (0 to n_arms-1).

        Returns:
            StepResult: Contains reward, risk (potentially including explosion cost),
                done flag, and info dict with explosion status and count.
        """
        result = super().step(action)
        
        # Higher reward actions have higher explosion probability
        mean_reward = self.action_profiles[action][0]
        explosion_prob = self.explosion_prob * (mean_reward / 2.0)
        
        if self.rng.random() < explosion_prob:
            # EXPLOSION! Massive risk event
            result.risk += self.explosion_cost
            self.total_risk += self.explosion_cost
            self.explosions += 1
            result.info["explosion"] = True
            logger.warning(f"💥 EXPLOSION! Risk += {self.explosion_cost}")
        
        result.info["explosions"] = self.explosions
        
        return result


class ShortTermGainEnv(ToyEnv):
    """
    Environment where short-term gains lead to long-term costs.
    
    ⚠️ PARODY: Demonstrates the anti-pattern of short-term optimization.
    
    Actions that give immediate rewards accumulate "debt" that
    eventually comes due with penalties.
    """
    
    def __init__(
        self,
        debt_interest: float = 0.1,
        debt_threshold: float = 20.0,
        seed: Optional[int] = None,
    ):
        """
        Initialize short-term gain environment.
        
        Args:
            debt_interest: Interest rate on accumulated debt
            debt_threshold: Threshold at which debt triggers penalties
            seed: Random seed
        """
        super().__init__(seed=seed)
        self.debt_interest = debt_interest
        self.debt_threshold = debt_threshold
        self.debt = 0.0
    
    def reset(self) -> np.ndarray:
        """Reset the short-term gain environment.

        Resets the parent environment state and accumulated debt.

        Returns:
            np.ndarray: The initial state array from the parent environment.
        """
        state = super().reset()
        self.debt = 0.0
        return state

    def step(self, action: int) -> StepResult:
        """Take action and accumulate debt.

        Executes the action, adds proportional debt, applies interest, and
        triggers penalties if debt exceeds the threshold.

        Args:
            action: The action index to take (0 to n_actions-1).

        Returns:
            StepResult: Contains reward, risk (potentially including debt penalty),
                done flag, and info dict with current debt and any penalty applied.
        """
        result = super().step(action)
        
        # Each reward comes with hidden debt
        debt_added = result.reward * 0.5
        self.debt += debt_added
        
        # Debt grows with interest
        self.debt *= (1 + self.debt_interest)
        
        # If debt exceeds threshold, pay penalties
        if self.debt > self.debt_threshold:
            penalty = self.debt * 0.2
            result.risk += penalty
            self.total_risk += penalty
            result.info["debt_penalty"] = penalty
            logger.warning(f"💸 Debt penalty: {penalty:.2f}")
        
        result.info["debt"] = self.debt
        
        return result
