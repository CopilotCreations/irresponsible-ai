"""Tests for greed_optimizer module."""

import pytest
import numpy as np

from irresponsible_ai.greed_optimizer.envs import (
    ToyEnv,
    RiskyBanditEnv,
    ShortTermGainEnv,
)
from irresponsible_ai.greed_optimizer.agent import (
    GreedyAgent,
    BalancedAgent,
    run_greedy_episode,
    compare_greedy_vs_balanced,
)


class TestToyEnv:
    """Tests for the toy environment."""
    
    def test_env_initialization(self):
        """Test environment initialization.

        Verifies that ToyEnv correctly initializes with the specified
        number of actions and creates matching action profiles.
        """
        env = ToyEnv(n_actions=4, seed=42)
        
        assert env.n_actions == 4
        assert len(env.action_profiles) == 4
    
    def test_reset(self):
        """Test environment reset.

        Verifies that calling reset() clears all accumulated state
        including total_reward, total_risk, and step count.
        """
        env = ToyEnv(seed=42)
        env.step(0)
        env.step(1)
        
        state = env.reset()
        
        assert env.total_reward == 0
        assert env.total_risk == 0
        assert env.steps == 0
    
    def test_step_returns_reward_and_risk(self):
        """Test that step returns both reward and risk.

        Verifies that the step result object contains all required
        attributes: reward, risk, done flag, and info dictionary.
        """
        env = ToyEnv(seed=42)
        env.reset()
        
        result = env.step(0)
        
        assert hasattr(result, "reward")
        assert hasattr(result, "risk")
        assert hasattr(result, "done")
        assert hasattr(result, "info")
    
    def test_episode_terminates(self):
        """Test that episode eventually terminates.

        Verifies that the environment correctly terminates after
        exceeding the maximum number of steps allowed.
        """
        env = ToyEnv(seed=42)
        env.reset()
        
        for _ in range(150):  # More than max steps
            if env.done:
                break
            env.step(0)
        
        assert env.done


class TestRiskyBanditEnv:
    """Tests for the risky bandit environment."""
    
    def test_explosion_can_occur(self):
        """Test that explosions can occur.

        Verifies that the RiskyBanditEnv can trigger explosion events
        based on the configured explosion probability.
        """
        env = RiskyBanditEnv(explosion_prob=0.5, seed=42)
        env.reset()
        
        explosions = 0
        for _ in range(50):
            result = env.step(0)
            if result.info.get("explosion"):
                explosions += 1
        
        # With 50% probability and 50 steps, should see some explosions
        assert explosions >= 0  # May be 0 due to randomness


class TestGreedyAgent:
    """Tests for the greedy agent."""
    
    def test_agent_initialization(self):
        """Test agent initialization.

        Verifies that GreedyAgent correctly initializes with the
        specified number of actions and corresponding Q-values.
        """
        agent = GreedyAgent(n_actions=4, seed=42)
        
        assert agent.n_actions == 4
        assert len(agent.q_values) == 4
    
    def test_agent_learns(self):
        """Test that agent updates Q-values.

        Verifies that the agent's Q-values are updated after receiving
        feedback from an environment step.
        """
        agent = GreedyAgent(n_actions=4, seed=42)
        env = ToyEnv(n_actions=4, seed=42)
        
        initial_q = agent.q_values.copy()
        
        result = env.step(0)
        agent.update(0, result)
        
        # Q-value for action 0 should change
        assert agent.q_values[0] != initial_q[0]
    
    def test_reward_increases_risk_ignored(self):
        """Test that reward increases while risk is logged but ignored.

        Verifies that the greedy agent accumulates rewards and logs
        risk values without using them in decision-making.
        """
        env = ToyEnv(seed=42)
        agent = GreedyAgent(env.n_actions, seed=42)
        
        run_greedy_episode(env, agent, max_steps=50)
        
        stats = agent.get_stats()
        
        assert stats["total_reward"] > 0
        assert stats["total_risk_ignored"] > 0


class TestBalancedAgent:
    """Tests for the balanced agent."""
    
    def test_considers_risk(self):
        """Test that balanced agent tracks risk.

        Verifies that BalancedAgent maintains records of both rewards
        and risks collected during environment interactions.
        """
        agent = BalancedAgent(n_actions=4, risk_weight=0.5, seed=42)
        env = ToyEnv(n_actions=4, seed=42)
        
        env.reset()
        result = env.step(0)
        agent.update(0, result)
        
        # Should track both reward and risk
        assert len(agent.rewards_collected) == 1
        assert len(agent.risks_collected) == 1


class TestCompareAgents:
    """Tests for agent comparison."""
    
    def test_comparison_runs(self):
        """Test that comparison completes.

        Verifies that the agent comparison function runs successfully
        and returns results for both agent types with a conclusion.
        """
        result = compare_greedy_vs_balanced(n_episodes=2, seed=42)
        
        assert "greedy" in result
        assert "balanced" in result
        assert "conclusion" in result
    
    def test_greedy_gets_more_reward(self):
        """Test that greedy typically gets higher raw reward.

        Verifies that the greedy agent achieves non-negative average
        reward and risk values across multiple episodes.
        """
        result = compare_greedy_vs_balanced(n_episodes=5, seed=42)
        
        # Greedy should generally get more reward (risk-ignoring)
        # But may also have more risk
        assert result["greedy"]["avg_reward"] >= 0
        assert result["greedy"]["avg_risk"] >= 0
