"""Neural contextual-bandit agents used in the pricing simulation."""

from __future__ import annotations

from abc import ABC, abstractmethod
import random

import numpy as np
import torch
from torch import nn
from torch.optim import Adam


class RewardNetwork(nn.Module):
    """Small multilayer perceptron that predicts the reward of one action."""

    def __init__(self, context_dimension: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(context_dimension, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        return self.layers(context)


class ContextualBandit(ABC):
    """Minimal interface shared by all agents."""

    def __init__(self, number_of_actions: int, context_dimension: int, seed: int) -> None:
        if number_of_actions < 2:
            raise ValueError("number_of_actions must be at least two.")
        if context_dimension <= 0:
            raise ValueError("context_dimension must be positive.")
        self.number_of_actions = number_of_actions
        self.context_dimension = context_dimension
        self.random = random.Random(seed)
        self.numpy_rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

    @abstractmethod
    def select_action(self, context: np.ndarray) -> int:
        """Return an action index for one context vector."""

    @abstractmethod
    def update(self, action: int, context: np.ndarray, reward: float) -> None:
        """Update the chosen action model from one observed reward."""

    def _context_tensor(self, context: np.ndarray) -> torch.Tensor:
        array = np.asarray(context, dtype=np.float32)
        if array.shape != (self.context_dimension,):
            raise ValueError(
                f"Expected context shape {(self.context_dimension,)}, got {array.shape}."
            )
        return torch.from_numpy(array).view(1, -1)


class NeuralEpsilonGreedy(ContextualBandit):
    """Explore randomly with probability epsilon; otherwise exploit predicted reward."""

    def __init__(
        self,
        number_of_actions: int,
        context_dimension: int,
        epsilon: float = 0.1,
        learning_rate: float = 0.001,
        seed: int = 42,
    ) -> None:
        super().__init__(number_of_actions, context_dimension, seed)
        if not 0 <= epsilon <= 1:
            raise ValueError("epsilon must be between zero and one.")
        self.epsilon = epsilon
        self.models = [RewardNetwork(context_dimension) for _ in range(number_of_actions)]
        self.optimizers = [Adam(model.parameters(), lr=learning_rate) for model in self.models]
        self.loss = nn.MSELoss()

    def select_action(self, context: np.ndarray) -> int:
        if self.random.random() < self.epsilon:
            return self.random.randrange(self.number_of_actions)

        context_tensor = self._context_tensor(context)
        with torch.no_grad():
            predictions = [model(context_tensor).item() for model in self.models]
        return int(np.argmax(predictions))

    def update(self, action: int, context: np.ndarray, reward: float) -> None:
        context_tensor = self._context_tensor(context)
        prediction = self.models[action](context_tensor)
        target = torch.tensor([[reward]], dtype=torch.float32)
        optimizer = self.optimizers[action]
        optimizer.zero_grad()
        self.loss(prediction, target).backward()
        optimizer.step()


class DropoutThompsonBandit(ContextualBandit):
    """Approximate Thompson sampling using Monte Carlo dropout."""

    def __init__(
        self,
        number_of_actions: int,
        context_dimension: int,
        samples: int = 20,
        dropout: float = 0.1,
        learning_rate: float = 0.001,
        seed: int = 42,
    ) -> None:
        super().__init__(number_of_actions, context_dimension, seed)
        if samples <= 0:
            raise ValueError("samples must be positive.")
        self.samples = samples
        self.models = [
            RewardNetwork(context_dimension, dropout=dropout)
            for _ in range(number_of_actions)
        ]
        self.optimizers = [Adam(model.parameters(), lr=learning_rate) for model in self.models]
        self.loss = nn.MSELoss()

    def select_action(self, context: np.ndarray) -> int:
        context_tensor = self._context_tensor(context)
        sampled_scores: list[float] = []
        for model in self.models:
            model.train()  # Keep dropout active for posterior-like samples.
            draws = [model(context_tensor).item() for _ in range(self.samples)]
            sampled_scores.append(float(self.numpy_rng.choice(draws)))
        return int(np.argmax(sampled_scores))

    def update(self, action: int, context: np.ndarray, reward: float) -> None:
        context_tensor = self._context_tensor(context)
        model = self.models[action]
        model.train()
        prediction = model(context_tensor)
        target = torch.tensor([[reward]], dtype=torch.float32)
        optimizer = self.optimizers[action]
        optimizer.zero_grad()
        self.loss(prediction, target).backward()
        optimizer.step()


class NeuralUCBBandit(ContextualBandit):
    """Diagonal-gradient approximation of Neural Upper Confidence Bound."""

    def __init__(
        self,
        number_of_actions: int,
        context_dimension: int,
        regularisation: float = 1.0,
        exploration_weight: float = 0.5,
        learning_rate: float = 0.001,
        seed: int = 42,
    ) -> None:
        super().__init__(number_of_actions, context_dimension, seed)
        if regularisation <= 0:
            raise ValueError("regularisation must be positive.")
        if exploration_weight < 0:
            raise ValueError("exploration_weight cannot be negative.")

        self.exploration_weight = exploration_weight
        self.models = [RewardNetwork(context_dimension) for _ in range(number_of_actions)]
        self.optimizers = [Adam(model.parameters(), lr=learning_rate) for model in self.models]
        self.loss = nn.MSELoss()
        parameter_count = sum(parameter.numel() for parameter in self.models[0].parameters())
        self.uncertainty = [
            torch.full((parameter_count,), regularisation, dtype=torch.float32)
            for _ in range(number_of_actions)
        ]
        self.last_gradients = [torch.zeros(parameter_count) for _ in range(number_of_actions)]

    def select_action(self, context: np.ndarray) -> int:
        context_tensor = self._context_tensor(context)
        scores: list[float] = []

        for action, model in enumerate(self.models):
            model.eval()
            model.zero_grad()
            prediction = model(context_tensor)
            prediction.backward()
            gradient = torch.cat(
                [parameter.grad.detach().reshape(-1) for parameter in model.parameters()]
            )
            self.last_gradients[action] = gradient
            confidence = torch.sqrt(
                torch.sum(gradient.square() / self.uncertainty[action])
            ).item()
            scores.append(prediction.item() + self.exploration_weight * confidence)

        return int(np.argmax(scores))

    def update(self, action: int, context: np.ndarray, reward: float) -> None:
        # Update uncertainty using the gradient calculated for the chosen arm.
        self.uncertainty[action] += self.last_gradients[action].square()

        context_tensor = self._context_tensor(context)
        model = self.models[action]
        model.train()
        prediction = model(context_tensor)
        target = torch.tensor([[reward]], dtype=torch.float32)
        optimizer = self.optimizers[action]
        optimizer.zero_grad()
        self.loss(prediction, target).backward()
        optimizer.step()
