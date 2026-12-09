# Wildfire demo (Streamlit + Folium)

Read-only viewer for the supervised occurrence model's deployment units
(PLAN §Plan D), plus a **live** Plan-C point scorer. The browse sections read
the artifacts notebooks 01/04 already wrote; only the live scorer spends Open-Meteo
quota (one request per point you submit).

## Install & run

From the repository root:

```powershell
pip install -e ".[demo]"
python scripts/fit_occurrence_model.py   # once: writes the Plan-C bundle
streamlit run demo/app.py
```

The app anchors data paths to `PROJECT_ROOT` and the logo to the app file, so
it can be launched from any working directory; launch from the repo root so
`.streamlit/config.toml` (the theme) also applies. The browse sections need these
artifacts (regenerate by running the matching notebook):

| Artifact | Notebook |
|---|---|
| `data/processed/expanded/firms_spain_final_lags_index.csv` | 05 / pipeline |
| `data/processed/predictions/occurrence_scores.csv` | 04 |
| `data/processed/predictions/ccaa_day_fire_rates.csv` | 04 |
| `data/processed/predictions/calibration_reliability.csv` | 04 |
| `data/processed/predictions/occurrence_fold_metrics.csv` | 04 |
| `data/raw/ccaa/spain-communities.geojson` | team-provided |

The **live Plan-C scorer** additionally needs the persisted bundle
`data/processed/models/occurrence_bundle_corrected.joblib`. It is preferred
when present, so the live scorer uses the corrected LightGBM bundle generated
by the new notebook block. It falls back to
`data/processed/models/occurrence_bundle.joblib` for older checkouts.

The live scorer also loads `data/processed/models/frp_bundle_corrected.joblib`,
generated with:

```bash
python scripts/fit_frp_model.py
```

It provides an interactive FRP median and 2.5/5/95/97.5% quantiles for the
same point, date and hour. The operational prediction uses only LightGBM
quantile regression; quantiles are post-processed row-wise to avoid crossings.

The live scorer also includes SHAP tables for the occurrence score and the
conditional FRP median. These are model contributions, not causal effects.
The same view includes interactive Plotly charts for the calibrated probability,
the FRP quantile intervals, supported exceedance points, and local SHAP
contributions. The scenario comparator reuses the fitted models with weather
values constrained to the observed training domain.

The **Explicabilidad y evaluación** tab also reads the versioned
`supervised_corrected_*` metrics and scores for temporal evaluation,
calibration, and LightGBM quantile uncertainty.

If one is missing the app shows which artifact is absent instead of crashing.

## Theme and assets

The demo uses the corporate palette, defined once in
`src/wildfire/analysis/demo_data.py` (`PALETTE`) and mirrored in
`.streamlit/config.toml` for Streamlit's own chrome (dark mode: primary
`#FF7043`, background `#0B1220`, secondary `#111C2E`, light text). Charts and
Folium layers read the same tokens; `RISK_BAND_COLORS` is the low→high ramp.

- **Logo**: `demo/assets/wildfires_logo_1.png` (transparent PNG), centered at
  the top of the main area with `st.image` (420 px wide).
- The header (logo/title/description/badge) is centered; the four tabs split the
  **full content width** evenly (side margins preserved), with larger type
  (root 18 px, tabs 1.32 rem).
- Streamlit reads `.streamlit/config.toml` from the **current working
  directory**: launch from the repo root so the theme applies
  (`streamlit run demo/app.py`).
- Theme/contrast guard: `pytest tests/test_demo_theme.py`.

## Sections (tabs)

Four tabs sit between the static header (logo, title, description, pool badge)
and the section content; there is no sidebar. Each section opens with a short
bold description and holds its own controls at the top of its tab.

1. **Centro de riesgo** — raw FIRMS detections over time (date-range + CCAA
   filters; cluster / heatmap toggle). No model.
2. **Riesgo territorial** — relative risk-band ranking and empirical
   `P(≥1 detection | CCAA, day)` choropleth.
3. **Intensidad y escenarios** — FRP quantiles, threshold risk bounds, and
   meteorological scenario comparison after a point has been scored.
4. **Evaluación y fiabilidad** — live point scorer, SHAP explanations, temporal
   occurrence metrics, calibration, and model status.

Guía completa en español de cada sección y control: `docs/guia-demo.md`.

## Background pool

The negatives pool is **complete and frozen** (2026-10-25): 97,630 usable rows,
every year above the configured `background_ratio: 2` (2023: 3.31×, 2024:
5.80×). Model-derived numbers are final for that snapshot. Check the live number
with `python scripts/background_pool_status.py`; details in
`docs/background-pool-status.md`.

Caveats that are not about pool size: the live probability is a calibrated
wide-margin exceedance probability, not a point ignition probability; it
refers to at least one detection within 5/10/20 km. FRP intervals quantify
power uncertainty, not occurrence probability, and PR-AUC is inflated by the
~1:2 framing.
