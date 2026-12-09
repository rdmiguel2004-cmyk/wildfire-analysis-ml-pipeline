"""Fit and persist the live FRP prediction bundle used by the demo."""

from __future__ import annotations

import ctypes
from pathlib import Path

for directory in (
    Path("/opt/homebrew/opt/libomp/lib"),
    Path("/usr/local/opt/libomp/lib"),
    Path.home() / ".local/lib/llvm-openmp",
):
    library = directory / "libomp.dylib"
    if library.exists():
        ctypes.CDLL(str(library), mode=ctypes.RTLD_GLOBAL)
        break

import numpy as np
from ngboost import NGBRegressor
from ngboost.distns import Normal
from lightgbm import LGBMRegressor

from wildfire.analysis.frp_bundle import FRPBundle, fit_preprocessing, save_frp_bundle
from wildfire.analysis.occurrence_model import categorical_columns
from wildfire.data.io import load_csv
from wildfire.processing.occurrence import (
    EVERYDAY_FEATURES,
    add_season,
    occurrence_features,
)

SEED = 42
POSITIVES_CSV = "data/processed/expanded/firms_spain_final_lags_index.csv"
OUTPUT = "data/processed/models/frp_bundle_corrected.joblib"


def main() -> None:
    positives = load_csv(POSITIVES_CSV)
    positives = positives.loc[positives["frp"].notna() & (positives["frp"] >= 0)].copy()
    features = occurrence_features(positives)
    train = features.copy()
    train["frp"] = positives["frp"].to_numpy(dtype=float)

    preprocessing = fit_preprocessing(train, EVERYDAY_FEATURES, categorical_columns())
    from wildfire.analysis.model_bundle import transform

    X = transform(train, preprocessing)
    y = train["frp"].to_numpy(dtype=float)
    scale = max(float(np.quantile(y, 0.95)), 1.0)

    ngboost = NGBRegressor(
        Dist=Normal,
        n_estimators=40,
        learning_rate=0.04,
        minibatch_frac=0.5,
        random_state=SEED,
        verbose=False,
    )
    ngboost.fit(X, np.log1p(y / scale))

    quantile_models = {}
    for q in (0.025, 0.05, 0.5, 0.95, 0.975):
        model = LGBMRegressor(
            objective="quantile",
            alpha=q,
            n_estimators=100,
            learning_rate=0.04,
            num_leaves=31,
            min_child_samples=80,
            reg_lambda=8.0,
            random_state=SEED,
            verbosity=-1,
        )
        model.fit(X, y)
        quantile_models[q] = model

    bundle = FRPBundle(
        preprocessing=preprocessing,
        ngboost=ngboost,
        quantile_models=quantile_models,
        ngboost_scale=scale,
        metadata={
            "model_name": "lightgbm_quantile",
            "operational_model": "lightgbm_quantile",
            "quantile_postprocessing": "rowwise_monotonicity",
            "training_rows": len(train),
            "training_years": sorted(
                add_season(positives)["season"].astype(str).str[:4].unique().tolist()
            ),
            "feature_cols": list(EVERYDAY_FEATURES),
            "quantiles": [0.025, 0.05, 0.5, 0.95, 0.975],
            "random_state": SEED,
        },
    )
    path = save_frp_bundle(bundle, OUTPUT)
    print(f"FRP bundle -> {path}")
    print(f"Rows -> {len(train):,} | scale -> {scale:.3f}")


if __name__ == "__main__":
    main()
