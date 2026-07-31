"""Fair, reproducible experiment loop for contextual pricing agents."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .agents import ContextualBandit
from .environment import DynamicPricingEnvironment


@dataclass
class ExperimentResult:
    agent_name: str
    rewards: list[float]
    cumulative_rewards: list[float]
    purchases: list[int]
    selected_actions: list[int]
    selected_prices: list[float]
    purchase_probabilities: list[float]

    @property
    def total_reward(self) -> float:
        return float(sum(self.rewards))

    @property
    def total_purchases(self) -> int:
        return int(sum(self.purchases))


def run_experiment(
    environment: DynamicPricingEnvironment,
    agent: ContextualBandit,
    horizon: int,
    seed: int = 123,
) -> ExperimentResult:
    """Run one fresh agent over a deterministic sampled sequence.

    A shared sequence of uniform random draws makes purchase simulations
    comparable between algorithms while still allowing action-dependent
    purchase probabilities.
    """
    if environment.data is None or environment.contexts is None:
        raise RuntimeError("Environment must be fitted before running an experiment.")
    if horizon <= 0:
        raise ValueError("horizon must be positive.")
    if horizon > len(environment.data):
        raise ValueError("horizon cannot exceed the available dataset rows.")

    rng = np.random.default_rng(seed)
    indices = rng.choice(len(environment.data), size=horizon, replace=False)
    purchase_draws = rng.random(horizon)

    rewards: list[float] = []
    cumulative_rewards: list[float] = []
    purchases: list[int] = []
    selected_actions: list[int] = []
    selected_prices: list[float] = []
    purchase_probabilities: list[float] = []
    cumulative = 0.0

    for step, row_index in enumerate(indices):
        row = environment.data.iloc[row_index]
        context = environment.contexts[row_index]
        action = agent.select_action(context)
        prices = environment.action_prices(float(row["base_price"]))
        price = float(prices[action])
        reward, purchased, probability = environment.reward(
            row, price, float(purchase_draws[step])
        )
        agent.update(action, context, reward)

        cumulative += reward
        rewards.append(reward)
        cumulative_rewards.append(cumulative)
        purchases.append(int(purchased))
        selected_actions.append(action)
        selected_prices.append(price)
        purchase_probabilities.append(probability)

    return ExperimentResult(
        agent_name=type(agent).__name__,
        rewards=rewards,
        cumulative_rewards=cumulative_rewards,
        purchases=purchases,
        selected_actions=selected_actions,
        selected_prices=selected_prices,
        purchase_probabilities=purchase_probabilities,
    )


def results_frame(results: list[ExperimentResult]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "agent": result.agent_name,
                "total_reward": result.total_reward,
                "mean_reward": np.mean(result.rewards),
                "reward_std": np.std(result.rewards),
                "purchases": result.total_purchases,
                "purchase_rate": np.mean(result.purchases),
            }
            for result in results
        ]
    )
