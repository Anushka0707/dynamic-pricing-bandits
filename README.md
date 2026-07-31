# Contextual Bandits for Dynamic Pricing

A reproducible comparison of three neural contextual-bandit strategies for selecting delivery-price multipliers:

- Neural epsilon-greedy
- Monte Carlo dropout Thompson sampling
- Neural Upper Confidence Bound with diagonal gradient uncertainty

A random-forest purchase classifier acts as an offline simulation environment. Each agent observes the same context sequence and the same random purchase draws, making comparisons more consistent.

## Major corrections from the original notebook

- Fixed an undefined `reward_tensor` variable in the Neural Upper Confidence Bound update.
- Updated uncertainty using the **chosen action's gradient**, rather than the final loop gradient.
- Prevented trained agents from being reused across supposedly independent horizons.
- Moved preprocessing into fitted transformers and fit them on training data only.
- Replaced deterministic probability thresholding with Bernoulli purchase simulation.
- Added reproducible seeds, tests, input validation and a command-line experiment.
- Replaced the 55 MB raw dataset with a representative 10,000-row sample for GitHub. The full dataset can be placed at `data/Dynamic_Pricing_Dataset.csv` locally.

## Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=src python run_experiment.py --horizon 500
```

Outputs are written to `results/`.

## Test

```bash
PYTHONPATH=src pytest
```

## Important interpretation limitation

The purchase model is an offline proxy learned from historical/synthetic observations. Bandit rewards therefore measure performance against that proxy, not guaranteed customer behaviour. Production pricing would require causal testing, guardrails, fairness checks and business constraints.

## Repository structure

```text
src/dynamic_pricing_bandits/  Agents, environment and experiment loop
data/sample.csv               GitHub-sized reproducible sample
notebooks/                    Thin analysis notebook using the package
run_experiment.py             Command-line entry point
tests/                        Regression tests
```
