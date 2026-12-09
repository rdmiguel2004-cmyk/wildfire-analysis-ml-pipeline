"""Out-of-sample validation helpers for the supervised occurrence model."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

from wildfire.analysis.calibration import calibration_metrics, reliability_curve
from wildfire.analysis.occurrence_model import (
    categorical_to_dummies,
    continuous_columns,
)


def _fit_score(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: Sequence[str],
    categorical_cols: Sequence[str],
    model: Any,
    label_col: str,
) -> np.ndarray:
    """Fit preprocessing and a cloned model only on ``train``."""
    train_encoded, dummy_cols = categorical_to_dummies(
        train[list(feature_cols)], list(categorical_cols)
    )
    test_encoded, _ = categorical_to_dummies(
        test[list(feature_cols)],
        list(categorical_cols),
        train_columns=dummy_cols,
    )
    continuous = continuous_columns(train_encoded)
    train_encoded = train_encoded.copy()
    test_encoded = test_encoded.copy()
    if continuous:
        medians = train_encoded[continuous].median()
        train_encoded[continuous] = train_encoded[continuous].fillna(medians)
        test_encoded[continuous] = test_encoded[continuous].fillna(medians)
        scaler = StandardScaler().fit(train_encoded[continuous])
        train_encoded[continuous] = scaler.transform(train_encoded[continuous])
        test_encoded[continuous] = scaler.transform(test_encoded[continuous])
    test_encoded = test_encoded.reindex(columns=train_encoded.columns, fill_value=0)
    fitted = clone(model)
    fitted.fit(train_encoded, train[label_col].to_numpy(dtype=int))
    return np.asarray(fitted.predict_proba(test_encoded)[:, 1], dtype=float)


def _metrics(labels: pd.Series, scores: np.ndarray) -> dict[str, float]:
    """Return ranking and probability metrics for a two-class split."""
    y = labels.to_numpy(dtype=int)
    clipped = np.clip(scores, 1e-6, 1.0 - 1e-6)
    return {
        "pr_auc": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "brier": float(brier_score_loss(y, clipped)),
        "log_loss": float(log_loss(y, clipped)),
    }


def forward_chaining_evaluation(
    frame: pd.DataFrame,
    *,
    feature_cols: Sequence[str],
    categorical_cols: Sequence[str],
    model: Any,
    label_col: str = "label",
    season_col: str = "season",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate every season using only preceding seasons for training."""
    seasons = sorted(frame[season_col].dropna().astype(str).unique())
    rows: list[dict[str, Any]] = []
    predictions: list[pd.DataFrame] = []
    for index, season in enumerate(seasons):
        if index == 0:
            continue
        train = frame[frame[season_col].astype(str).isin(seasons[:index])]
        test = frame[frame[season_col].astype(str) == season]
        if train[label_col].nunique() < 2 or test[label_col].nunique() < 2:
            continue
        scores = _fit_score(
            train, test, feature_cols, categorical_cols, model, label_col
        )
        rows.append({"protocol": "forward_chaining", "fold": season, "n_train": len(train), "n_test": len(test), **_metrics(test[label_col], scores)})
        predictions.append(pd.DataFrame({"season": season, "label": test[label_col].to_numpy(), "score": scores}))
    return pd.DataFrame(rows), pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame()


def spatial_leave_one_group_out(
    frame: pd.DataFrame,
    *,
    feature_cols: Sequence[str],
    categorical_cols: Sequence[str],
    model: Any,
    label_col: str = "label",
    group_col: str = "ccaa",
) -> pd.DataFrame:
    """Evaluate with each region completely absent from training."""
    rows: list[dict[str, Any]] = []
    for group in sorted(frame[group_col].dropna().unique(), key=str):
        train = frame[frame[group_col] != group]
        test = frame[frame[group_col] == group]
        if train[label_col].nunique() < 2 or test[label_col].nunique() < 2:
            continue
        scores = _fit_score(
            train, test, feature_cols, categorical_cols, model, label_col
        )
        rows.append({"protocol": "spatial_leave_one_ccaa_out", "fold": str(group), "n_train": len(train), "n_test": len(test), **_metrics(test[label_col], scores)})
    return pd.DataFrame(rows)


def audit_negative_pool(
    background: pd.DataFrame,
    positives: pd.DataFrame,
    *,
    id_col: str = "background_id",
    date_col: str = "acq_date",
    latitude_col: str = "latitude",
    longitude_col: str = "longitude",
) -> pd.DataFrame:
    """Summarize observable risks in the negative pool without claiming truth."""
    rows: list[dict[str, Any]] = []
    rows.append({"check": "background_rows", "value": len(background), "share": 1.0})
    rows.append({"check": "duplicate_background_ids", "value": int(background[id_col].duplicated().sum()), "share": float(background[id_col].duplicated().mean())})
    for column in (date_col, latitude_col, longitude_col):
        missing = int(background[column].isna().sum()) if column in background else len(background)
        rows.append({"check": f"missing_{column}", "value": missing, "share": missing / max(len(background), 1)})
    if date_col in background and date_col in positives:
        background_dates = pd.to_datetime(background[date_col], errors="coerce").dt.date
        positive_dates = set(pd.to_datetime(positives[date_col], errors="coerce").dt.date.dropna())
        overlap = background_dates.isin(positive_dates)
        rows.append({"check": "background_dates_with_positive_detection", "value": int(overlap.sum()), "share": float(overlap.mean())})
    if latitude_col in background and longitude_col in background:
        coordinates = background[[latitude_col, longitude_col]].dropna()
        duplicate_coordinates = int(coordinates.duplicated().sum())
        rows.append({"check": "duplicate_background_coordinates", "value": duplicate_coordinates, "share": duplicate_coordinates / max(len(background), 1)})
    return pd.DataFrame(rows)


def final_holdout_calibration(
    frame: pd.DataFrame,
    *,
    feature_cols: Sequence[str],
    categorical_cols: Sequence[str],
    model: Any,
    label_col: str = "label",
    season_col: str = "season",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select no thresholds on the final season: fit, calibrate, then evaluate."""
    seasons = sorted(frame[season_col].dropna().astype(str).unique())
    if len(seasons) < 3:
        return pd.DataFrame(), pd.DataFrame()
    train_seasons = seasons[:-2]
    calibration_season = seasons[-2]
    final_season = seasons[-1]
    train = frame[frame[season_col].astype(str).isin(train_seasons)]
    calibration = frame[frame[season_col].astype(str) == calibration_season]
    final = frame[frame[season_col].astype(str) == final_season]
    calibration_scores = _fit_score(
        train, calibration, feature_cols, categorical_cols, model, label_col
    )
    final_scores = _fit_score(
        pd.concat([train, calibration], ignore_index=True),
        final,
        feature_cols,
        categorical_cols,
        model,
        label_col,
    )
    calibrator = IsotonicRegression(out_of_bounds="clip").fit(
        calibration_scores, calibration[label_col].to_numpy(dtype=int)
    )
    calibrated = np.asarray(calibrator.predict(final_scores), dtype=float)
    metrics = _metrics(final[label_col], calibrated)
    metrics.update(
        {
            "protocol": "final_holdout_calibration",
            "train_seasons": ",".join(train_seasons),
            "calibration_season": calibration_season,
            "final_season": final_season,
            "n_train": len(train),
            "n_calibration": len(calibration),
            "n_final": len(final),
        }
    )
    curve = reliability_curve(
        final[label_col].to_numpy(dtype=int), calibrated, n_bins=10
    )
    curve["protocol"] = "final_holdout_calibration"
    curve["final_season"] = final_season
    return pd.DataFrame([metrics]), curve


__all__ = [
    "audit_negative_pool",
    "final_holdout_calibration",
    "forward_chaining_evaluation",
    "spatial_leave_one_group_out",
]
