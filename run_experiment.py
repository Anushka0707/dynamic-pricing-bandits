"""Train the purchase simulator and compare three neural contextual bandits."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from dynamic_pricing_bandits import (  # noqa: E402
    DropoutThompsonBandit,
    DynamicPricingEnvironment,
    NeuralEpsilonGreedy,
    NeuralUCBBandit,
    run_experiment,
)
from dynamic_pricing_bandits.experiment import results_frame  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "sample.csv")
    parser.add_argument("--horizon", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = pd.read_csv(args.data)
    environment = DynamicPricingEnvironment(number_of_actions=10, random_state=args.seed)
    metrics = environment.fit(data)
    print(
        f"Purchase model: accuracy={metrics.accuracy:.3f}, "
        f"ROC-AUC={metrics.roc_auc:.3f}"
    )

    agent_factories = [
        lambda: NeuralEpsilonGreedy(
            10, environment.context_dimension, epsilon=0.1, seed=args.seed
        ),
        lambda: DropoutThompsonBandit(
            10, environment.context_dimension, samples=15, seed=args.seed
        ),
        lambda: NeuralUCBBandit(
            10, environment.context_dimension, exploration_weight=0.25, seed=args.seed
        ),
    ]
    results = [
        run_experiment(environment, factory(), args.horizon, seed=args.seed + 100)
        for factory in agent_factories
    ]

    summary = results_frame(results)
    print("\n", summary.to_string(index=False))
    results_directory = ROOT / "results"
    results_directory.mkdir(exist_ok=True)
    summary.to_csv(results_directory / "summary.csv", index=False)

    for result in results:
        plt.plot(result.cumulative_rewards, label=result.agent_name)
    plt.title("Cumulative simulated pricing reward")
    plt.xlabel("Decision")
    plt.ylabel("Cumulative reward")
    plt.legend()
    plt.tight_layout()
    plt.savefig(results_directory / "cumulative_reward.png", dpi=160)
    plt.close()


if __name__ == "__main__":
    main()
