"""Offline purchase-probability model used as a dynamic-pricing environment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


CATEGORICAL_CONTEXT = [
    "preferred_slot",
    "geographical_zone",
    "driver_availability",
    "slot_popularity",
    "weather_conditions",
    "fragility",
    "perishability",
    "day_of_week",
    "seasonality",
    "time_of_day",
]
NUMERICAL_CONTEXT = [
    "distance_km",
    "weight_kg",
    "volume",
    "fuel_cost",
    "driver_cost",
]
REQUIRED_COLUMNS = CATEGORICAL_CONTEXT + NUMERICAL_CONTEXT + [
    "price_offered",
    "purchase_flag",
    "base_price",
]


@dataclass(frozen=True)
class PurchaseModelMetrics:
    accuracy: float
    roc_auc: float


class DynamicPricingEnvironment:
    """Predict purchase probability and expose encoded contexts to bandit agents."""

    def __init__(self, number_of_actions: int = 10, random_state: int = 42) -> None:
        if number_of_actions < 2:
            raise ValueError("number_of_actions must be at least two.")
        self.number_of_actions = number_of_actions
        self.random_state = random_state
        self.context_transformer = ColumnTransformer(
            [
                (
                    "categorical",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    CATEGORICAL_CONTEXT,
                ),
                ("numerical", StandardScaler(), NUMERICAL_CONTEXT),
            ],
            remainder="drop",
            verbose_feature_names_out=False,
        )
        purchase_transformer = ColumnTransformer(
            [
                (
                    "categorical",
                    OneHotEncoder(handle_unknown="ignore"),
                    CATEGORICAL_CONTEXT,
                ),
                (
                    "numerical",
                    StandardScaler(),
                    NUMERICAL_CONTEXT + ["price_offered"],
                ),
            ],
            remainder="drop",
        )
        self.purchase_model = Pipeline(
            [
                ("preprocess", purchase_transformer),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=60,
                        max_depth=14,
                        min_samples_leaf=4,
                        class_weight="balanced",
                        n_jobs=-1,
                        random_state=random_state,
                    ),
                ),
            ]
        )
        self.data: pd.DataFrame | None = None
        self.contexts: np.ndarray | None = None
        self.metrics: PurchaseModelMetrics | None = None

    @staticmethod
    def validate_data(data: pd.DataFrame) -> None:
        missing = sorted(set(REQUIRED_COLUMNS) - set(data.columns))
        if missing:
            raise ValueError(f"Dataset is missing required columns: {missing}")
        if data.empty:
            raise ValueError("Dataset is empty.")
        invalid_flags = set(data["purchase_flag"].dropna().unique()) - {0, 1}
        if invalid_flags:
            raise ValueError("purchase_flag must contain only zero and one.")

    def fit(self, data: pd.DataFrame) -> PurchaseModelMetrics:
        self.validate_data(data)
        clean = data.dropna(subset=REQUIRED_COLUMNS).reset_index(drop=True).copy()
        train, test = train_test_split(
            clean,
            test_size=0.25,
            random_state=self.random_state,
            stratify=clean["purchase_flag"],
        )

        purchase_features = CATEGORICAL_CONTEXT + NUMERICAL_CONTEXT + ["price_offered"]
        self.purchase_model.fit(train[purchase_features], train["purchase_flag"])
        probabilities = self.purchase_model.predict_proba(test[purchase_features])[:, 1]
        predictions = (probabilities >= 0.5).astype(int)
        metrics = PurchaseModelMetrics(
            accuracy=float(np.mean(predictions == test["purchase_flag"].to_numpy())),
            roc_auc=float(roc_auc_score(test["purchase_flag"], probabilities)),
        )

        # Fit the context transformer on training data only, then transform the full
        # sequence used by the simulation.
        self.context_transformer.fit(train[CATEGORICAL_CONTEXT + NUMERICAL_CONTEXT])
        self.data = clean
        self.contexts = self.context_transformer.transform(
            clean[CATEGORICAL_CONTEXT + NUMERICAL_CONTEXT]
        ).astype(np.float32)
        self.metrics = metrics
        return metrics

    @property
    def context_dimension(self) -> int:
        if self.contexts is None:
            raise RuntimeError("Environment must be fitted first.")
        return int(self.contexts.shape[1])

    def action_prices(self, base_price: float) -> np.ndarray:
        return np.linspace(base_price * 0.8, base_price * 1.8, self.number_of_actions)

    def purchase_probability(self, row: pd.Series, selected_price: float) -> float:
        features = row[CATEGORICAL_CONTEXT + NUMERICAL_CONTEXT].to_dict()
        features["price_offered"] = float(selected_price)
        frame = pd.DataFrame([features])
        return float(self.purchase_model.predict_proba(frame)[0, 1])

    def reward(
        self,
        row: pd.Series,
        selected_price: float,
        purchase_uniform_draw: float,
        no_purchase_penalty: float = -5.0,
    ) -> tuple[float, bool, float]:
        probability = self.purchase_probability(row, selected_price)
        purchased = purchase_uniform_draw < probability
        if purchased:
            reward = float(selected_price - row["base_price"])
        else:
            reward = float(no_purchase_penalty)
        return reward, purchased, probability
