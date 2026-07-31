import numpy as np
import torch

from dynamic_pricing_bandits.agents import (
    DropoutThompsonBandit,
    NeuralEpsilonGreedy,
    NeuralUCBBandit,
)


def test_agents_select_valid_actions_and_update() -> None:
    context = np.array([0.2, -0.1, 0.8], dtype=np.float32)
    agents = [
        NeuralEpsilonGreedy(4, 3, seed=1),
        DropoutThompsonBandit(4, 3, samples=3, seed=1),
        NeuralUCBBandit(4, 3, seed=1),
    ]
    for agent in agents:
        action = agent.select_action(context)
        assert 0 <= action < 4
        agent.update(action, context, 1.5)


def test_neural_ucb_updates_only_chosen_uncertainty_vector() -> None:
    agent = NeuralUCBBandit(3, 2, seed=2)
    context = np.array([0.5, 1.0], dtype=np.float32)
    action = agent.select_action(context)
    before = [value.clone() for value in agent.uncertainty]
    agent.update(action, context, 2.0)

    for index, previous in enumerate(before):
        if index == action:
            assert torch.any(agent.uncertainty[index] > previous)
        else:
            assert torch.equal(agent.uncertainty[index], previous)
