import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from pathlib import Path
from typing import Tuple

_model: RandomForestClassifier | None = None
_feature_cols = ["downtime_hours", "distance_miles", "spare_capacity", "cost"]


def _load():
    global _model

    if _model is not None:
        return

    data_path = Path(__file__).parent.parent / "data" / "scenarios.csv"
    df = pd.read_csv(data_path)

    X = df[_feature_cols]
    y = df["best_action"]

    _model = RandomForestClassifier(n_estimators=100, random_state=42)
    _model.fit(X, y)


def rank_action(features: list) -> Tuple[str, float]:
    """Predict the best logistics action and return (action, confidence)."""
    _load()

    prediction = _model.predict([features])[0]
    confidence = float(max(_model.predict_proba([features])[0]))
    return prediction, confidence


def get_feature_importances() -> dict:
    """Return feature importance scores from the trained model."""
    _load()
    importances = _model.feature_importances_
    return dict(zip(_feature_cols, [round(float(v), 4) for v in importances]))
