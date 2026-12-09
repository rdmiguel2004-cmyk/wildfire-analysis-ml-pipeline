"""SHAP explanations for the deployed tree models."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

from wildfire.analysis.frp_bundle import FRPBundle
from wildfire.analysis.model_bundle import OccurrenceBundle, transform


def _shap_values(model: Any, matrix: pd.DataFrame) -> np.ndarray:
    try:
        import shap
    except ImportError as exc:
        raise RuntimeError(
            "SHAP is required for model explanations. Install the demo extras."
        ) from exc

    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(matrix)
    if isinstance(values, list):
        values = values[-1]
    return np.asarray(values, dtype=float)


def explain_tree_model(
    model: Any,
    matrix: pd.DataFrame,
    feature_names: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Return local SHAP contributions for the first row of ``matrix``."""
    if len(matrix) != 1:
        raise ValueError("explain_tree_model expects exactly one row")
    values = _shap_values(model, matrix)[0]
    names = list(matrix.columns if feature_names is None else feature_names)
    if len(names) != len(values):
        raise ValueError("Feature names and SHAP values have different lengths")
    return pd.DataFrame(
        {
            "feature": names,
            "value": matrix.iloc[0].to_numpy(dtype=float),
            "shap": values,
            "abs_shap": np.abs(values),
            "direction": np.where(values >= 0, "sube", "baja"),
        }
    ).sort_values("abs_shap", ascending=False, ignore_index=True)


def explain_occurrence(
    bundle: OccurrenceBundle, features: pd.DataFrame
) -> pd.DataFrame:
    """Explain the deployed occurrence model for one point."""
    matrix = transform(features, bundle.preprocessing)
    return explain_tree_model(bundle.model, matrix, matrix.columns)


def explain_frp(
    bundle: FRPBundle,
    features: pd.DataFrame,
    quantile: float = 0.5,
) -> pd.DataFrame:
    """Explain a LightGBM FRP quantile for one point."""
    if quantile not in bundle.quantile_models:
        raise KeyError(f"FRP quantile is not available: {quantile!r}")
    matrix = transform(features, bundle.preprocessing)
    return explain_tree_model(
        bundle.quantile_models[quantile], matrix, matrix.columns
    )


def global_tree_importance(
    model: Any,
    matrix: pd.DataFrame,
    feature_names: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Return mean absolute SHAP importance over a matrix."""
    values = _shap_values(model, matrix)
    names = list(matrix.columns if feature_names is None else feature_names)
    return (
        pd.DataFrame(
            {
                "feature": names,
                "mean_abs_shap": np.mean(np.abs(values), axis=0),
                "mean_shap": np.mean(values, axis=0),
            }
        )
        .sort_values("mean_abs_shap", ascending=False, ignore_index=True)
    )


__all__ = [
    "explain_frp",
    "explain_occurrence",
    "explain_tree_model",
    "global_tree_importance",
]
