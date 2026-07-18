"""Leakage-safe supervised training with chronological holdout and calibrated probabilities."""

from pathlib import Path
import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit

FEATURES = [
    "rsi",
    "macd",
    "relative_volume",
    "atr",
    "vwap",
    "anchored_vwap",
    "adx",
    "cmf",
    "obv",
    "stoch_rsi",
    "close_to_vwap",
    "trend_strength",
    "market_trend",
    "news_score",
]


def engineer_features(
    frame: pd.DataFrame, market_trend: float = 0.0, news_score: float = 0.0
) -> pd.DataFrame:
    data = frame.copy()
    data["close_to_vwap"] = (data.close - data.vwap) / data.vwap.replace(
        0, float("nan")
    )
    data["trend_strength"] = (data.ema20 - data.sma50) / data.sma50.replace(
        0, float("nan")
    )
    data["market_trend"] = market_trend
    data["news_score"] = news_score
    return data.replace([float("inf"), float("-inf")], float("nan"))


def label_forward_return(
    frame: pd.DataFrame, horizon: int = 12, threshold: float = 0.002
) -> pd.DataFrame:
    data = frame.copy()
    forward = data.close.shift(-horizon) / data.close - 1
    data["label"] = (forward > threshold).astype("int8")
    return data.iloc[:-horizon].copy()


def build_model() -> CalibratedClassifierCV:
    return CalibratedClassifierCV(
        HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0
        ),
        method="sigmoid",
        cv=3,
    )


def evaluate(model, x: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    probability = model.predict_proba(x)[:, 1]
    prediction = (probability >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y, prediction)),
        "roc_auc": float(roc_auc_score(y, probability)) if y.nunique() > 1 else 0.0,
        "average_precision": float(average_precision_score(y, probability))
        if y.nunique() > 1
        else 0.0,
        "brier": float(brier_score_loss(y, probability)),
    }


def train(
    frame: pd.DataFrame, model_path: str = "models/intraday.joblib"
) -> dict[str, float]:
    required = ["timestamp", *FEATURES, "label"]
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing training columns: {sorted(missing)}")
    data = frame.dropna(subset=required).sort_values("timestamp").reset_index(drop=True)
    if len(data) < 80 or data.label.nunique() < 2:
        raise ValueError("Training needs >=80 labelled rows with both classes")
    indices = list(TimeSeriesSplit(n_splits=4).split(data))
    train_idx, test_idx = indices[-1]
    model = build_model().fit(
        data.loc[train_idx, FEATURES], data.loc[train_idx, "label"]
    )
    metrics = evaluate(model, data.loc[test_idx, FEATURES], data.loc[test_idx, "label"])
    destination = Path(model_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "features": FEATURES,
            "metrics": metrics,
            "trained_until": str(data.timestamp.iloc[train_idx[-1]]),
        },
        destination,
    )
    return metrics
