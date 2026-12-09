"""Persisted FRP models for live point predictions in the demo."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib  # type: ignore[import-untyped]
import numpy as np
import pandas as pd  # type: ignore[import-untyped]

from wildfire.analysis.model_bundle import (
    Preprocessing,
    fit_preprocessing,
    transform,
)
from wildfire.config import PROJECT_ROOT


@dataclass
class FRPBundle:
    """Preprocessing plus fitted FRP models.

    LightGBM quantiles are the operational model; NGBoost is retained only
    for comparison and backwards-compatible bundle inspection.
    """

    preprocessing: Preprocessing
    ngboost: Any
    quantile_models: dict[float, Any]
    ngboost_scale: float
    metadata: dict = field(default_factory=dict)


def _monotonic_quantiles(
    predictions: dict[float, np.ndarray],
) -> dict[float, np.ndarray]:
    """Remove quantile crossings while preserving each row's predicted order."""
    ordered = sorted(predictions)
    values = np.column_stack([predictions[q] for q in ordered])
    monotonic = np.maximum.accumulate(values, axis=1)
    return {q: monotonic[:, index] for index, q in enumerate(ordered)}


def predict_frp(bundle: FRPBundle, features: pd.DataFrame) -> dict[str, dict[float, float]]:
    """Return FRP predictions with monotonic quantiles on the original scale."""
    matrix = transform(features, bundle.preprocessing)
    dist = bundle.ngboost.pred_dist(matrix)
    ngboost_quantiles = {
        0.025: np.maximum(0.0, np.expm1(np.asarray(dist.ppf(0.025))) * bundle.ngboost_scale),
        0.05: np.maximum(0.0, np.expm1(np.asarray(dist.ppf(0.05))) * bundle.ngboost_scale),
        0.5: np.maximum(0.0, np.expm1(np.asarray(dist.loc)) * bundle.ngboost_scale),
        0.95: np.maximum(0.0, np.expm1(np.asarray(dist.ppf(0.95))) * bundle.ngboost_scale),
        0.975: np.maximum(0.0, np.expm1(np.asarray(dist.ppf(0.975))) * bundle.ngboost_scale),
    }
    quantile_predictions = _monotonic_quantiles({
        float(q): np.maximum(0.0, model.predict(matrix))
        for q, model in bundle.quantile_models.items()
    })
    return {
        "ngboost": {
            q: float(values[0]) for q, values in ngboost_quantiles.items()
        },
        "lightgbm_quantile": {
            q: float(values[0]) for q, values in quantile_predictions.items()
        },
    }


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def save_frp_bundle(bundle: FRPBundle, path: str | Path) -> Path:
    path = _resolve(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return path


def load_frp_bundle(path: str | Path) -> FRPBundle:
    path = _resolve(path)
    if not path.exists():
        raise FileNotFoundError(
            f"FRP bundle not found at {path}: run scripts/fit_frp_model.py"
        )
    bundle = joblib.load(path)
    if not isinstance(bundle, FRPBundle):
        raise TypeError(f"{path} does not contain an FRPBundle")
    return bundle


__all__ = [
    "FRPBundle",
    "fit_preprocessing",
    "load_frp_bundle",
    "predict_frp",
    "save_frp_bundle",
]
