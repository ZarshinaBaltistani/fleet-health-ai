"""Forecasting (remaining useful life) and anomaly detection."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler

from .config import CRITICAL_RUL, RUL_CAP, WARNING_RUL
from .data import FEATURES

WINDOW = 10


def add_rolling(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    g = df.groupby("unit")[FEATURES]
    m = g.rolling(WINDOW, min_periods=1).mean().reset_index(level=0, drop=True)
    s = g.rolling(WINDOW, min_periods=1).std().reset_index(level=0, drop=True)
    for c in FEATURES:
        df[f"{c}_mean"] = m[c]
        df[f"{c}_std"] = s[c].fillna(0)
    return df


MODEL_FEATURES = FEATURES + [f"{c}_mean" for c in FEATURES] + [f"{c}_std" for c in FEATURES]


def status_for(rul: float) -> str:
    if rul < CRITICAL_RUL:
        return "critical"
    if rul < WARNING_RUL:
        return "warning"
    return "healthy"


def run_models(train: pd.DataFrame, fleet: pd.DataFrame, true_rul=None):
    """Fit both models on run-to-failure data and score the in-service fleet.

    Returns (engines, readings, metrics):
      engines  - one row per fleet engine with predicted RUL and status
      readings - every fleet cycle with its anomaly score and flag
    """
    scaler = MinMaxScaler()
    tr, fl = train.copy(), fleet.copy()
    tr[FEATURES] = scaler.fit_transform(tr[FEATURES])
    fl[FEATURES] = scaler.transform(fl[FEATURES])
    tr, fl = add_rolling(tr), add_rolling(fl)

    # 1) Forecasting: remaining useful life
    rf = RandomForestRegressor(n_estimators=150, max_depth=14, min_samples_leaf=5,
                               n_jobs=-1, random_state=42)
    rf.fit(tr[MODEL_FEATURES], tr["RUL"])

    # 2) Anomaly detection: sudden deviations from each engine's own trend.
    # Slow wear is the forecaster's job; here we look at the residual between
    # a reading and its rolling mean, so spikes and glitches stand out.
    res_cols = [f"{c}_res" for c in FEATURES]
    for df in (tr, fl):
        for c in FEATURES:
            df[f"{c}_res"] = df[c] - df[f"{c}_mean"]
    iso = IsolationForest(n_estimators=200, contamination=0.01, random_state=42)
    iso.fit(tr[res_cols])
    fl["anomaly_score"] = -iso.score_samples(fl[res_cols])  # higher = stranger
    fl["is_anomaly"] = (iso.predict(fl[res_cols]) == -1).astype(int)

    last = fl.groupby("unit").tail(1).set_index("unit")
    pred = np.clip(rf.predict(last[MODEL_FEATURES]), 0, RUL_CAP)
    recent = fl.groupby("unit").tail(20).groupby("unit")["is_anomaly"].sum()

    engines = pd.DataFrame({
        "unit": last.index.astype(int),
        "last_cycle": last["cycle"].astype(int).values,
        "predicted_rul": np.round(pred, 1),
        "anomalies_recent": recent.reindex(last.index).fillna(0).astype(int).values,
    })
    engines["status"] = engines["predicted_rul"].apply(status_for)

    metrics = {}
    if true_rul is not None and len(true_rul) == len(engines):
        t = np.minimum(np.asarray(true_rul), RUL_CAP)
        metrics["rmse_cycles"] = round(float(np.sqrt(np.mean((t - pred) ** 2))), 2)

    importances = sorted(zip(rf.feature_importances_, MODEL_FEATURES), reverse=True)[:8]
    metrics["top_features"] = [f for _, f in importances]

    readings = fleet[["unit", "cycle"] + FEATURES].copy()
    readings["anomaly_score"] = fl["anomaly_score"].round(4).values
    readings["is_anomaly"] = fl["is_anomaly"].values
    return engines, readings, metrics
