import pandas as pd
from sklearn.linear_model import LogisticRegression

from wildfire.analysis.validation import (
    audit_negative_pool,
    final_holdout_calibration,
    forward_chaining_evaluation,
    spatial_leave_one_group_out,
)


def _frame() -> pd.DataFrame:
    rows = []
    for season_index, season in enumerate(("2023-Q1", "2023-Q2", "2024-Q1")):
        for region_index, region in enumerate(("A", "B")):
            for value in range(4):
                rows.append(
                    {
                        "x": float(season_index + region_index + value),
                        "category": region,
                        "label": value % 2,
                        "season": season,
                        "ccaa": region,
                    }
                )
    return pd.DataFrame(rows)


def test_validation_protocols_return_out_of_sample_metrics():
    frame = _frame()
    model = LogisticRegression(max_iter=200)
    kwargs = {
        "feature_cols": ["x", "category"],
        "categorical_cols": ["category"],
        "model": model,
    }

    forward, predictions = forward_chaining_evaluation(frame, **kwargs)
    spatial = spatial_leave_one_group_out(frame, **kwargs)
    holdout, reliability = final_holdout_calibration(frame, **kwargs)

    assert len(forward) == 2
    assert len(predictions) == len(frame) - 8
    assert len(spatial) == 2
    assert len(holdout) == 1
    assert not reliability.empty
    assert {"pr_auc", "roc_auc", "brier", "log_loss"} <= set(holdout.columns)


def test_negative_audit_reports_observable_overlap():
    background = pd.DataFrame(
        {
            "background_id": [1, 1],
            "acq_date": ["2024-01-01", None],
            "latitude": [40.0, 40.0],
            "longitude": [-3.0, -3.0],
        }
    )
    positives = pd.DataFrame({"acq_date": ["2024-01-01"]})

    audit = audit_negative_pool(background, positives)

    checks = dict(zip(audit["check"], audit["value"]))
    assert checks["duplicate_background_ids"] == 1
    assert checks["background_dates_with_positive_detection"] == 1
