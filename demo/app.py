"""Wildfire occurrence — Streamlit + Folium demo (PLAN §Plan D).

Two halves:

- **Explorar** — raw FIRMS detections over time (date/region filters), no model.
- **Plan D** — the supervised model's deployment units: A (relative risk bands),
  B (empirical CCAA-day base rate) and C (wide-margin exceedance calibration,
  plus a **live** point scorer: coordinates + date + time → Open-Meteo → the
  persisted occurrence bundle).

Everything is read from the artifacts notebook 01/04 already wrote; the
background pool was frozen on 2026-10-25 (97,630 negatives, ratio ≥ 2), so the
model-derived numbers are final for that snapshot.

Run from the repository root (the theme in ``.streamlit/config.toml`` is read
from the cwd)::

    pip install -e ".[demo]"
    python scripts/fit_occurrence_model.py   # once, for the live Plan-C scorer
    streamlit run demo/app.py
"""

from __future__ import annotations

from pathlib import Path

import ctypes
import matplotlib

matplotlib.use("Agg")

import folium
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from branca.colormap import LinearColormap
from folium.plugins import FastMarkerCluster, HeatMap
from streamlit_folium import st_folium

from wildfire.analysis.demo_data import (
    PALETTE,
    ccaa_base_rate_geojson,
    load_corrected_calibration,
    load_corrected_fold_metrics,
    load_corrected_frp_fold_metrics,
    load_corrected_frp_metrics,
    load_corrected_occurrence_scores,
    load_ccaa_rates,
    load_detections,
    load_fold_metrics,
    load_reliability,
    load_scores,
)
from wildfire.analysis.inference import build_point_features
from wildfire.analysis.frp_bundle import load_frp_bundle, predict_frp
from wildfire.analysis.explainability import explain_frp, explain_occurrence
from wildfire.analysis.model_bundle import load_bundle, score_point
from wildfire.analysis.status import format_pool_status, pool_status
from wildfire.config import load_config
from wildfire.data.io import load_csv


def _preload_openmp() -> None:
    """Load the user-local OpenMP runtime before unpickling LightGBM."""
    for directory in (
        Path("/opt/homebrew/opt/libomp/lib"),
        Path("/usr/local/opt/libomp/lib"),
        Path.home() / ".local/lib/llvm-openmp",
    ):
        library = directory / "libomp.dylib"
        if library.exists():
            ctypes.CDLL(str(library), mode=ctypes.RTLD_GLOBAL)
            return


_preload_openmp()

SPAIN_CENTER = [40.2, -3.7]
SPAIN_ZOOM = 6

#: Punto del scorer en vivo (Plan C): zoom inicial y límites editables/clic.
POINT_ZOOM = 6
LAT_BOUNDS = (27.0, 44.5)
LON_BOUNDS = (-18.5, 4.5)

#: Logo institucional (un solo asset, sin favicon). Se resuelve relativo a este
#: archivo para que funcione desde cualquier cwd.
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
LOGO_PATH = ASSETS_DIR / "wildfires_logo_1.png"

#: Basemap común a los tres mapas (cambiar a "CartoDB positron" si los POI de
#: OSM ensucian la lectura).
BASEMAP = "OpenStreetMap"

#: Gradiente secuencial del mapa de calor (densidad 0 → máxima).
HEATMAP_GRADIENT = {
    0.0: PALETTE["bg"],
    0.3: PALETTE["accent"],
    0.55: PALETTE["gold"],
    0.75: PALETTE["primary"],
    1.0: PALETTE["deep"],
}

#: Curvas de fiabilidad: 5 → 20 km, de claro a oscuro.
RELIABILITY_COLORS = {
    5.0: PALETTE["gold"],
    10.0: PALETTE["primary"],
    20.0: PALETTE["deep"],
}

#: Etiquetas visibles de los protocolos. Los valores internos siguen siendo
#: ``season`` / ``ccaa`` (nombres de columnas y artefactos).
PROTOCOL_LABELS = {"season": "Temporada", "ccaa": "Comunidad autónoma"}

#: Ajustes de chrome que el tema de Streamlit no cubre (logo, tabs, CTA). El
#: tamaño base de texto vive en ``.streamlit/config.toml`` (``baseFontSize``).
THEME_CSS = f"""
<style>
#MainMenu, footer {{visibility: hidden;}}
.stDeployButton {{display: none;}}
[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p {{
    font-size: 1rem;
}}
[data-testid="stMetric"] {{
    background: linear-gradient(135deg, {PALETTE["secondary_bg"]}, {PALETTE["bg"]});
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 0.8rem;
    padding: 1rem 1.15rem;
    min-height: 7rem;
    box-shadow: 0 8px 24px rgba(0,0,0,0.16);
}}
[data-testid="stMetricLabel"] {{
    color: {PALETTE["muted"]} !important;
    font-size: 0.9rem !important;
    font-weight: 700 !important;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}}
[data-testid="stMetricValue"] {{
    color: {PALETTE["text"]} !important;
    font-size: 2rem !important;
    font-weight: 800 !important;
}}
[data-testid="stMetricDelta"] {{
    font-size: 0.85rem !important;
}}
[data-testid="stAlert"] {{
    border-radius: 0.7rem;
}}
[data-testid="stImage"] {{
    width: 100%;
    display: flex;
    justify-content: center;
}}
[data-testid="stImage"] img {{
    display: block;
    margin: 0 auto;
    max-width: 100%;
    height: auto;
}}
.st-key-hero {{
    text-align: center;
}}
.st-key-hero [data-testid="stMarkdownContainer"] {{
    text-align: center;
}}
.st-key-hero [data-testid="stCaptionContainer"],
.st-key-hero [data-testid="stCaptionContainer"] p {{
    font-size: 1.1rem;
    text-align: center;
}}
.stTabs [role="tablist"] {{
    width: 100%;
    gap: 0.35rem;
}}
.stTabs [data-testid="stTab"] {{
    flex: 1 1 0;
    min-width: 0;
    justify-content: center;
    height: auto;
    min-height: 3rem;
    padding: 0.7rem 0.4rem;
    font-size: 1.32rem !important;
    font-weight: 600 !important;
    white-space: nowrap;
}}
.stTabs [data-testid="stTab"] [data-testid="stMarkdownContainer"],
.stTabs [data-testid="stTab"] p {{
    overflow: hidden;
    margin: 0;
    font-size: 1.32rem !important;
    font-weight: 600 !important;
    line-height: 1.2;
    text-align: center;
    text-overflow: ellipsis;
}}
.stTabs [data-testid="stTab"][data-selected],
.stTabs [data-testid="stTab"][aria-selected="true"],
.stTabs [data-testid="stTab"][data-selected] [data-testid="stMarkdownContainer"],
.stTabs [data-testid="stTab"][data-selected] p,
.stTabs [data-testid="stTab"][aria-selected="true"] [data-testid="stMarkdownContainer"],
.stTabs [data-testid="stTab"][aria-selected="true"] p {{
    color: {PALETTE["link"]} !important;
}}
a {{color: {PALETTE["link"]} !important;}}
button[kind="primary"],
button[kind="primaryFormSubmit"],
button[data-testid^="stBaseButton-primary"] {{
    background-color: {PALETTE["accent"]} !important;
    border-color: {PALETTE["accent"]} !important;
    color: #000000 !important;
}}
button[kind="primary"]:hover,
button[kind="primaryFormSubmit"]:hover,
button[data-testid^="stBaseButton-primary"]:hover {{
    background-color: {PALETTE["primary"]} !important;
    border-color: {PALETTE["primary"]} !important;
    color: #000000 !important;
}}
</style>
"""

#: Marcador del explorador en modo clúster: llama de fuego en lugar del
#: glyphicon "home" que `FastMarkerCluster` usa por defecto (icon: 'home').
#: Folium envuelve el callback como `var callback = {callback};`, así que aquí
#: va SOLO la expresión función (si se incluye `var callback = ...` el script
#: resultante es un SyntaxError y el mapa no se dibuja).
FIRE_MARKER_CALLBACK = """
    function (row) {
        return L.marker(L.latLng(row[0], row[1]), {
            icon: L.AwesomeMarkers.icon({
                prefix: 'fa', icon: 'fire', markerColor: 'red',
            }),
        });
    }
"""

st.set_page_config(
    page_title="Riesgo de incendio — priorización operativa",
    layout="wide",
)
st.markdown(THEME_CSS, unsafe_allow_html=True)


@st.cache_data(show_spinner="Cargando detecciones…")
def _detections() -> pd.DataFrame:
    return load_detections()


@st.cache_data(show_spinner="Cargando scores…")
def _scores(protocol: str) -> pd.DataFrame:
    return load_scores(protocol)


@st.cache_data(show_spinner=False)
def _rates() -> pd.DataFrame:
    return load_ccaa_rates()


@st.cache_data(show_spinner=False)
def _reliability() -> pd.DataFrame:
    return load_reliability()


@st.cache_data(show_spinner=False)
def _fold_metrics() -> pd.DataFrame:
    return load_fold_metrics()


@st.cache_data(show_spinner=False)
def _corrected_scores() -> pd.DataFrame:
    return load_corrected_occurrence_scores()


@st.cache_data(show_spinner=False)
def _corrected_fold_metrics() -> pd.DataFrame:
    return load_corrected_fold_metrics()


@st.cache_data(show_spinner=False)
def _corrected_frp_metrics() -> pd.DataFrame:
    return load_corrected_frp_metrics()


@st.cache_data(show_spinner=False)
def _corrected_frp_fold_metrics() -> pd.DataFrame:
    return load_corrected_frp_fold_metrics()


@st.cache_data(show_spinner=False)
def _corrected_calibration() -> pd.DataFrame:
    return load_corrected_calibration()


@st.cache_data(show_spinner="Preparando el mapa…")
def _choropleth_geojson() -> dict:
    return ccaa_base_rate_geojson(_rates())


@st.cache_resource(show_spinner=False)
def _pool_status() -> dict:
    return pool_status()


@st.cache_resource(show_spinner="Cargando el modelo de ocurrencia…")
def _bundle():
    corrected = Path("data/processed/models/occurrence_bundle_corrected.joblib")
    configured = Path(load_config()["output"]["model_bundle"])
    return load_bundle(str(corrected if corrected.exists() else configured))


@st.cache_resource(show_spinner="Cargando el bundle FRP…")
def _frp_bundle():
    return load_frp_bundle(load_config()["output"]["frp_model_bundle"])


def _safe(loader, *args, **kwargs):
    """Load an artifact, degrading to a clear error instead of a traceback."""
    try:
        return loader(*args, **kwargs)
    except FileNotFoundError as exc:
        st.error(
            "No se encontró un artefacto requerido. Ejecuta el notebook 01 "
            "(detecciones) o 04 (salidas del modelo) y recarga la página."
        )
        with st.expander("Detalle técnico"):
            st.code(str(exc), language="text")
        return None


def _fmt_int(value: int) -> str:
    """Thousands separator as in Spanish (``97.630``, not ``97,630``)."""
    return f"{int(value):,}".replace(",", ".")


def _tab_intro(text: str) -> None:
    """Short, consistent description at the top of each section tab."""
    st.markdown(
        f"<div style='background:{PALETTE['secondary_bg']}; "
        f"border-left: 4px solid {PALETTE['primary']}; "
        f"padding: 0.7rem 1rem; border-radius: 0.45rem; "
        f"margin: 0.2rem 0 1rem 0; font-size: 1rem;'>"
        f"<strong>{text}</strong></div>",
        unsafe_allow_html=True,
    )


def _frozen_badge(label: str) -> None:
    """Frozen-pool chip, with a caption fallback for older Streamlit versions."""
    if hasattr(st, "badge"):
        st.badge(label, icon=":material/lock:", color="orange")
    else:
        st.caption(label)


def _section_header(title: str, subtitle: str, color: str | None = None) -> None:
    """Render a high-contrast section heading for the operational panels."""
    accent = color or PALETTE["primary"]
    st.markdown(
        f"<div style='border-left:6px solid {accent}; padding:0.2rem 0 0.2rem 1rem; "
        f"margin:1rem 0 0.8rem 0;'>"
        f"<div style='font-size:1.55rem; font-weight:800; color:{PALETTE['text']};'>"
        f"{title}</div>"
        f"<div style='font-size:0.95rem; color:{PALETTE['muted']}; margin-top:0.2rem;'>"
        f"{subtitle}</div></div>",
        unsafe_allow_html=True,
    )


def _quantile_exceedance_bounds(
    quantiles: dict[float, float], threshold: float
) -> tuple[float, float]:
    """Return bounds implied by reported quantiles, not a fabricated density."""
    ordered = sorted((float(q), float(value)) for q, value in quantiles.items())
    if not ordered:
        return 0.0, 1.0
    if threshold < ordered[0][1]:
        return 1.0 - ordered[0][0], 1.0
    for (q_low, value_low), (q_high, value_high) in zip(ordered, ordered[1:]):
        if threshold <= value_high:
            return max(0.0, 1.0 - q_high), min(1.0, 1.0 - q_low)
    return 0.0, max(0.0, 1.0 - ordered[-1][0])


def _expected_cost_bounds(
    risk_bounds: tuple[float, float],
    deployment_cost: float,
    damage_cost: float,
    prevention_effectiveness: float,
) -> dict[str, tuple[float, float]]:
    """Estimate action/no-action costs from a bounded joint-risk estimate."""
    risk_low, risk_high = risk_bounds
    residual_factor = max(0.0, 1.0 - prevention_effectiveness)
    no_action = (risk_low * damage_cost, risk_high * damage_cost)
    action = (
        deployment_cost + risk_low * damage_cost * residual_factor,
        deployment_cost + risk_high * damage_cost * residual_factor,
    )
    return {"no_action": no_action, "action": action}


@st.cache_data(show_spinner=False)
def _weather_domains() -> dict[str, tuple[float, float]]:
    """Observed numeric domains used to constrain scenario sliders."""
    frame = load_csv("data/processed/expanded/firms_spain_final_lags_index.csv")
    candidates = (
        "temperature_2m",
        "relative_humidity_2m",
        "wind_speed_10m",
        "precipitation",
    )
    domains: dict[str, tuple[float, float]] = {}
    for column in candidates:
        if column in frame:
            values = pd.to_numeric(frame[column], errors="coerce").dropna()
            if not values.empty:
                domains[column] = (float(values.min()), float(values.max()))
    return domains


with st.container(key="hero", horizontal_alignment="center"):
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width=420)
    st.title("WILDFIRE INTELLIGENCE")
    st.caption(
        "Predicción interactiva de riesgo e incertidumbre de potencia ígnea (FRP) "
        "en España."
    )
    st.markdown(
        f"<div style='display:inline-block; padding:0.45rem 1rem; margin:0.3rem 0 0.6rem; "
        f"border:1px solid {PALETTE['primary']}; border-radius:999px; "
        f"color:{PALETTE['primary']}; font-weight:700; letter-spacing:0.06em;'>"
        "OCURRENCIA  ·  INTENSIDAD  ·  DECISIÓN</div>",
        unsafe_allow_html=True,
    )
    _st = _pool_status()
    _frozen_badge(
        f"Pool de fondo congelado · {_fmt_int(_st['pool_rows'])} negativos · 25-10-2026"
    )

# --- Sections ---------------------------------------------------------------
tab_explorar, tab_a, tab_b, tab_c = st.tabs(
    [
        "Centro de riesgo",
        "Riesgo territorial",
        "Intensidad y escenarios",
        "Evaluación y fiabilidad",
    ]
)

# 1) Raw detections over time ----------------------------------------------
with tab_explorar:
    st.subheader("Centro de riesgo")
    _tab_intro(
        "Detecciones crudas de FIRMS en el mapa y su evolución mensual. Filtra "
        "por fecha y comunidad, y alterna entre clúster y mapa de calor; esta "
        "pestaña no usa el modelo."
    )
    detections = _safe(_detections)
    if detections is None or detections.empty:
        st.info("Sin detecciones para mostrar.")
    else:
        dmin = detections["acq_date"].min().date()
        dmax = detections["acq_date"].max().date()
        col_dates, col_ccaa = st.columns([1, 1])
        date_range = col_dates.date_input(
            "Rango de fechas",
            value=(dmin, dmax),
            min_value=dmin,
            max_value=dmax,
        )
        ccaa_options = sorted(detections["ccaa"].dropna().unique())
        selected_ccaa = col_ccaa.multiselect(
            "Comunidades autónomas",
            ccaa_options,
            default=[],
            placeholder="Ninguna",
            select_all=False,
            help="Sin selección se muestran todas.",
        )

        view = detections
        if date_range and len(date_range) == 2:
            start, end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
            view = view[view["acq_date"].between(start, end)]
        if selected_ccaa:
            view = view[view["ccaa"].isin(selected_ccaa)]

        mode = st.radio("Capa", ["Clúster", "Mapa de calor"], horizontal=True)
        st.caption(f"{_fmt_int(len(view))} detecciones mostradas.")

        fmap = folium.Map(location=SPAIN_CENTER, zoom_start=SPAIN_ZOOM, tiles=BASEMAP)
        points = view[["latitude", "longitude"]].dropna().to_numpy().tolist()
        if mode == "Mapa de calor":
            HeatMap(points, radius=6, blur=8, gradient=HEATMAP_GRADIENT).add_to(fmap)
        else:
            FastMarkerCluster(points, callback=FIRE_MARKER_CALLBACK).add_to(fmap)
        st_folium(fmap, height=580, use_container_width=True, returned_objects=[])

        monthly = (
            view.assign(month=view["acq_date"].dt.to_period("M").astype(str))
            .groupby("month")
            .size()
        )
        if not monthly.empty:
            st.bar_chart(monthly.rename("detecciones"), color=PALETTE["primary"])
            st.caption("Detecciones por mes en el filtro actual.")

# 2) Plan A — relative risk bands ------------------------------------------
with tab_a:
    st.subheader("Tramos de riesgo relativo")
    _tab_intro(
        "Puntuación media de ocurrencia por comunidad para el protocolo elegido, "
        "ordenada de mayor a menor. Los tramos son quintiles relativos: ordenan "
        "el lote, no expresan una probabilidad absoluta."
    )
    protocol = st.radio(
        "Protocolo de validación",
        ["season", "ccaa"],
        format_func=lambda value: PROTOCOL_LABELS[value],
        horizontal=True,
        help=(
            "Temporada bloquea por trimestre-año; Comunidad autónoma, por "
            "comunidad. Cambia el lote puntuado."
        ),
    )
    scores = _safe(_scores, protocol)
    if scores is not None:
        by_ccaa = (
            scores.groupby("ccaa")["score"]
            .mean()
            .sort_values(ascending=False)
            .rename("Puntuación media")
        )
        st.dataframe(
            by_ccaa.reset_index(),
            width="stretch",
            hide_index=True,
            column_config={
                "ccaa": st.column_config.TextColumn("CCAA", alignment="right"),
                "Puntuación media": st.column_config.NumberColumn(
                    "Puntuación media", alignment="right"
                ),
            },
        )

# 3) Plan B — empirical CCAA-day base rate ---------------------------------
with tab_b:
    st.subheader("Tasa base territorial y simulador de escenarios")
    _tab_intro(
        "Tasa base observada de incendios por comunidad y día (2023–2024), "
        "junto con el simulador meteorológico disponible tras puntuar un punto."
    )
    rates = _safe(_rates)
    if rates is not None:
        geojson = _safe(_choropleth_geojson)
        if geojson is not None:
            region_rates = rates[rates["ccaa"] != "ALL"]
            values = region_rates["fire_rate"].astype(float)
            ramp = LinearColormap(
                [
                    "#FFF0CF",
                    PALETTE["accent"],
                    PALETTE["gold"],
                    PALETTE["primary"],
                    PALETTE["deep"],
                ],
                vmin=float(values.min()) * 100,
                vmax=float(values.max()) * 100,
                caption="Tasa base CCAA-día (%)",
            )

            def _pct(value) -> str:
                return (
                    f"{value * 100:.2f} %"
                    if value is not None and pd.notna(value)
                    else "sin datos"
                )

            geo = {
                **geojson,
                "features": [
                    {
                        **feature,
                        "properties": {
                            **feature["properties"],
                            "tasa_pct": _pct(feature["properties"].get("fire_rate")),
                        },
                    }
                    for feature in geojson["features"]
                ],
            }

            def _rate_style(feature: dict) -> dict:
                value = feature["properties"].get("fire_rate")
                color = (
                    ramp(value * 100)
                    if value is not None and pd.notna(value)
                    else PALETTE["grid"]
                )
                return {
                    "fillColor": color,
                    "color": PALETTE["muted"],
                    "weight": 0.6,
                    "fillOpacity": 0.75,
                    "opacity": 0.45,
                }

            fmap = folium.Map(
                location=SPAIN_CENTER, zoom_start=SPAIN_ZOOM, tiles=BASEMAP
            )
            folium.GeoJson(
                geo,
                style_function=_rate_style,
                tooltip=folium.GeoJsonTooltip(
                    fields=["ccaa_es", "tasa_pct"],
                    aliases=["CCAA", "Tasa base"],
                    localize=True,
                ),
                name="Tasa base",
            ).add_to(fmap)
            ramp.add_to(fmap)
            st_folium(fmap, height=520, use_container_width=True, returned_objects=[])

        st.dataframe(
            rates,
            width="stretch",
            hide_index=True,
            column_config={
                "ccaa": st.column_config.TextColumn("Comunidad autónoma"),
                "n_ccaa_days": st.column_config.NumberColumn(
                    "Rango de días", format="%d"
                ),
                "n_fire_days": st.column_config.NumberColumn(
                    "Días con detecciones", format="%d"
                ),
                "fire_rate": st.column_config.NumberColumn(
                    "Ratio de fuego", format="percent"
                ),
            },
        )

    st.divider()
    st.subheader("Comparador de escenarios meteorológicos")
    scenario_features = st.session_state.get("live_features")
    scenario_result = st.session_state.get("live_result")
    scenario_frp = st.session_state.get("live_frp")
    if scenario_features is None or scenario_result is None or scenario_frp is None:
        st.info(
            "Primero calcula un punto en «Intensidad y escenarios» para activar "
            "el simulador con las variables meteorológicas reales."
        )
    else:
        domains = _weather_domains()
        available = [
            column for column in domains if column in scenario_features.columns
        ]
        if not available:
            st.warning("No hay variables meteorológicas editables en este escenario.")
        else:
            st.caption(
                "Los límites de los controles son los mínimos y máximos observados "
                "en el conjunto de entrenamiento; no se extrapola fuera del dominio."
            )
            edited = scenario_features.copy()
            controls = st.columns(min(2, len(available)))
            for index, column in enumerate(available):
                lower, upper = domains[column]
                current = float(scenario_features[column].iloc[0])
                step = max((upper - lower) / 100.0, 0.01)
                edited[column] = controls[index % len(controls)].slider(
                    column.replace("_", " "),
                    min_value=float(lower),
                    max_value=float(upper),
                    value=float(np.clip(current, lower, upper)),
                    step=float(step),
                    key=f"scenario_{column}",
                )
            scenario_bundle = _bundle()
            scenario_frp_bundle = _frp_bundle()
            try:
                scenario_scored = score_point(scenario_bundle, edited)
                scenario_frp_values = predict_frp(scenario_frp_bundle, edited)[
                    "lightgbm_quantile"
                ]
            except (KeyError, RuntimeError, ValueError) as exc:
                st.error(f"No se pudo evaluar el escenario: {exc}")
            else:
                selected_margin = float(st.session_state.get("live_margin", 10.0))
                base_probability = float(
                    scenario_result["exceedance"][selected_margin]
                )
                scenario_probability = float(
                    scenario_scored["exceedance"][selected_margin]
                )
                base_frp_values = scenario_frp["lightgbm_quantile"]
                comparison = pd.DataFrame(
                    {
                        "Métrica": [
                            "Ocurrencia calibrada",
                            "FRP p50 (MW)",
                            "FRP p95 (MW)",
                            "FRP p97,5 (MW)",
                        ],
                        "Escenario A": [
                            base_probability * 100,
                            base_frp_values[0.5],
                            base_frp_values[0.95],
                            base_frp_values[0.975],
                        ],
                        "Escenario B": [
                            scenario_probability * 100,
                            scenario_frp_values[0.5],
                            scenario_frp_values[0.95],
                            scenario_frp_values[0.975],
                        ],
                    }
                )
                st.dataframe(
                    comparison.style.format(
                        {
                            "Escenario A": "{:.3f}",
                            "Escenario B": "{:.3f}",
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                )
                st.caption(
                    f"La ocurrencia se expresa como P(≥1 detección a ≤ "
                    f"{selected_margin:g} km ese día). La FRP es condicional "
                    "a detección."
                )

# 4) Plan C — exceedance calibration (curves + live point scorer) -----------
with tab_c:
    st.subheader("Evaluación y fiabilidad")
    _tab_intro(
        "Puntúa un punto y una fecha con el scorer, revisa sus cuantiles FRP "
        "y consulta la evaluación temporal de ocurrencia y excedencia. La "
        "probabilidad es de margen ancho, no puntual."
    )
    st.subheader("Puntuar un punto y una fecha")
    st.caption(
        "Haz clic en el mapa o escribe coordenadas, fecha y hora: se descarga "
        "el clima de Open-Meteo, se rellenan CLC/CCAA/presupuestos y se puntúa "
        "con el bundle persistido."
    )

    # Punto activo: persiste entre reruns y lo mueve el clic en el mapa.
    if "pc_lat" not in st.session_state:
        st.session_state.pc_lat = 40.4168
    if "pc_lon" not in st.session_state:
        st.session_state.pc_lon = -3.7038

    picker = folium.Map(
        location=[st.session_state.pc_lat, st.session_state.pc_lon],
        zoom_start=POINT_ZOOM,
        tiles=BASEMAP,
    )
    folium.Marker(
        [st.session_state.pc_lat, st.session_state.pc_lon],
        tooltip=f"{st.session_state.pc_lat:.4f}, {st.session_state.pc_lon:.4f}",
    ).add_to(picker)
    clicked = st_folium(
        picker,
        height=580,
        use_container_width=True,
        returned_objects=["last_clicked"],
        key="pc_picker",
    )
    hit = (clicked or {}).get("last_clicked")
    if hit:
        clicked_at = (round(float(hit["lat"]), 4), round(float(hit["lng"]), 4))
        # El componente devuelve el mismo clic en cada rerun: aplícalo una vez.
        if clicked_at != st.session_state.get("pc_last_click"):
            st.session_state.pc_last_click = clicked_at
            st.session_state.pc_lat = min(
                max(clicked_at[0], LAT_BOUNDS[0]), LAT_BOUNDS[1]
            )
            st.session_state.pc_lon = min(
                max(clicked_at[1], LON_BOUNDS[0]), LON_BOUNDS[1]
            )
            st.rerun()

    with st.form("live_point"):
        col1, col2, col3 = st.columns(3)
        lat = col1.number_input(
            "Latitud",
            min_value=LAT_BOUNDS[0],
            max_value=LAT_BOUNDS[1],
            step=0.0001,
            format="%.4f",
            key="pc_lat",
        )
        lon = col2.number_input(
            "Longitud",
            min_value=LON_BOUNDS[0],
            max_value=LON_BOUNDS[1],
            step=0.0001,
            format="%.4f",
            key="pc_lon",
        )
        day = col3.date_input(
            "Fecha",
            value=pd.Timestamp("2024-07-15").date(),
            min_value=pd.Timestamp("2020-01-01").date(),
            max_value=pd.Timestamp("2025-12-31").date(),
        )
        col4, col5 = st.columns(2)
        hour = col4.slider("Hora (UTC)", 0, 23, 12)
        margin = col5.selectbox("Margen", [5.0, 10.0, 20.0], index=1)
        submitted = st.form_submit_button("Calcular excedencia")

    if submitted:
        try:
            bundle = _bundle()
        except FileNotFoundError as exc:
            st.error(
                "Falta el bundle del modelo. Ejecuta "
                "`python scripts/fit_occurrence_model.py` y recarga la página."
            )
            with st.expander("Detalle técnico"):
                st.code(str(exc), language="text")
        else:
            try:
                with st.spinner("Descargando clima y calculando features…"):
                    features = build_point_features(lat, lon, day, hour)
                    result = score_point(bundle, features)
                    frp = predict_frp(_frp_bundle(), features)
            except Exception as exc:  # noqa: BLE001 — surface any failure to the user
                st.error(
                    "No se pudo puntuar el punto. Revisa las coordenadas y la "
                    "fecha, o inténtalo de nuevo."
                )
                with st.expander("Detalle técnico"):
                    st.code(str(exc), language="text")
            else:
                exceedance = result["exceedance"]
                prob = exceedance[float(margin)]
                st.session_state["live_features"] = features.copy()
                st.session_state["live_result"] = result
                st.session_state["live_frp"] = frp
                st.session_state["live_margin"] = float(margin)
                frp_values = frp["lightgbm_quantile"]
                _section_header(
                    "Resultado operativo",
                    f"Punto {lat:.4f}, {lon:.4f} · {day} · {hour:02d}:00 UTC",
                    PALETTE["primary"],
                )
                kpi_occurrence, kpi_p50, kpi_p95, kpi_p975 = st.columns(4)
                kpi_occurrence.metric(
                    f"Ocurrencia ≤ {margin:g} km",
                    f"{prob * 100:.3f} %",
                    help="Probabilidad calibrada de observar al menos una detección FIRMS dentro del margen.",
                )
                kpi_p50.metric("FRP p50", f"{frp_values[0.5]:.1f} MW")
                kpi_p95.metric("FRP p95", f"{frp_values[0.95]:.1f} MW")
                kpi_p975.metric("FRP p97,5", f"{frp_values[0.975]:.1f} MW")
                st.caption(
                    f"Probabilidad calibrada de excedencia · score interno: "
                    f"{result['score']:.4f}. La FRP solo se interpreta si existe "
                    "detección."
                )
                gauge = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=prob * 100,
                        number={"suffix": " %", "valueformat": ".3f"},
                        title={"text": f"Riesgo calibrado a {margin:g} km"},
                        gauge={
                            "axis": {"range": [0, 100], "ticksuffix": " %"},
                            "bar": {"color": PALETTE["primary"]},
                            "steps": [
                                {"range": [0, 1], "color": "#DFF3E4"},
                                {"range": [1, 5], "color": "#FFF0C2"},
                                {"range": [5, 100], "color": "#F8D1C4"},
                            ],
                        },
                    )
                )
                gauge.update_layout(
                    height=250,
                    margin={"l": 25, "r": 25, "t": 55, "b": 15},
                    paper_bgcolor=PALETTE["bg"],
                )
                st.plotly_chart(gauge, use_container_width=True)
                _section_header(
                    "Intensidad condicionada",
                    "LightGBM cuantílico: potencia esperada si se produce una detección.",
                    PALETTE["accent"],
                )
                st.caption(
                    "Las bandas 2,5–97,5 % representan incertidumbre predictiva "
                    "de potencia, no probabilidad de incendio."
                )
                frp_quantiles = [0.025, 0.05, 0.5, 0.95, 0.975]
                frp_y_values = [frp_values[q] for q in frp_quantiles]
                frp_axis_max = min(
                    500.0,
                    max(50.0, np.ceil(frp_values[0.975] * 1.15 / 10.0) * 10.0),
                )
                fan = go.Figure()
                fan.add_trace(
                    go.Scatter(
                        x=[frp_values[0.025], frp_values[0.975]],
                        y=[0, 0],
                        mode="lines",
                        line={"color": "#9AA0A6", "width": 18},
                        name="Intervalo 95 %",
                        hoverinfo="skip",
                    )
                )
                fan.add_trace(
                    go.Scatter(
                        x=[frp_values[0.05], frp_values[0.95]],
                        y=[0, 0],
                        mode="lines",
                        line={"color": "rgba(246,92,44,0.65)", "width": 12},
                        name="Intervalo 90 %",
                        hoverinfo="skip",
                    )
                )
                fan.add_trace(
                    go.Scatter(
                        x=[frp_values[0.5]],
                        y=[0],
                        mode="markers",
                        marker={"size": 16, "color": PALETTE["primary"]},
                        name="Mediana p50",
                        customdata=[[frp_values[0.5]]],
                        hovertemplate="p50: %{customdata[0]:.2f} MW<extra></extra>",
                    )
                )
                fan.add_trace(
                    go.Scatter(
                        x=frp_y_values,
                        y=[0, 0, 0, 0, 0],
                        mode="markers",
                        marker={"size": 9, "color": "#4D5963"},
                        name="Cuantiles",
                        customdata=["p2,5", "p5", "p50", "p95", "p97,5"],
                        hovertemplate="%{customdata}: %{x:.2f} MW<extra></extra>",
                    )
                )
                fan.update_layout(
                    title="Incertidumbre predictiva de FRP",
                    yaxis={"visible": False, "range": [-0.5, 0.5]},
                    xaxis_title="Potencia FRP (MW)",
                    height=320,
                    margin={"l": 45, "r": 20, "t": 55, "b": 45},
                    paper_bgcolor=PALETTE["bg"],
                    plot_bgcolor=PALETTE["bg"],
                    legend={"orientation": "h", "y": 1.12},
                )
                fan.update_xaxes(
                    type="linear",
                    range=[0, frp_axis_max],
                    dtick=max(10, frp_axis_max / 5),
                )
                st.plotly_chart(fan, use_container_width=True)
                st.caption(
                    f"El eje se adapta a este punto (0–{frp_axis_max:.0f} MW, "
                    "máximo 500 MW). Banda gris: intervalo 95 %; banda naranja: "
                    "intervalo 90 %; punto naranja: mediana. No representa una "
                    "densidad ni una probabilidad de incendio."
                )
                threshold = st.slider(
                    "Umbral de potencia FRP (MW)",
                    min_value=0.0,
                    max_value=float(max(500.0, frp_axis_max)),
                    value=float(min(100.0, frp_axis_max)),
                    step=5.0,
                    key="frp_threshold",
                )
                lower_tail, upper_tail = _quantile_exceedance_bounds(
                    frp_values, threshold
                )
                joint_lower = prob * lower_tail
                joint_upper = prob * upper_tail
                _section_header(
                    "Riesgo conjunto",
                    f"Umbral seleccionado: FRP > {threshold:.0f} MW · "
                    "producto aproximado de ocurrencia e intensidad.",
                    PALETTE["gold"],
                )
                metric_a, metric_b = st.columns(2)
                metric_a.metric(
                    "P(FRP > umbral | detección)",
                    f"{lower_tail * 100:.1f}–{upper_tail * 100:.1f} %",
                    help=(
                        "Intervalo compatible con los cuantiles LightGBM "
                        "disponibles; no es una distribución continua."
                    ),
                )
                metric_b.metric(
                    "Riesgo conjunto acotado",
                    f"{joint_lower * 100:.2f}–{joint_upper * 100:.2f} %",
                    help="P(ocurrencia) × P(FRP > umbral | detección).",
                )
                _section_header(
                    "Simulador de coste esperado",
                    "Comparación paramétrica entre no movilizar recursos y actuar preventivamente.",
                    PALETTE["link"],
                )
                st.warning(
                    "Estos importes son supuestos editables, no tarifas oficiales. "
                    "Sustitúyelos por costes documentados de tu organismo antes de "
                    "usar la recomendación en una decisión real."
                )
                cost_controls = st.columns(3)
                deployment_cost = cost_controls[0].number_input(
                    "Despliegue preventivo (€)",
                    min_value=0.0,
                    value=5000.0,
                    step=500.0,
                    key="cost_deployment",
                    help="Avión, personal, desplazamiento y operación inicial.",
                )
                damage_cost = cost_controls[1].number_input(
                    "Daño esperado si supera el umbral (€)",
                    min_value=0.0,
                    value=50000.0,
                    step=5000.0,
                    key="cost_damage",
                    help="Estimación agregada de daños, extinción y afección ambiental.",
                )
                effectiveness = cost_controls[2].number_input(
                    "Eficacia preventiva (%)",
                    min_value=0.0,
                    max_value=100.0,
                    value=60.0,
                    step=5.0,
                    key="cost_effectiveness",
                    help="Reducción supuesta del daño si se movilizan recursos.",
                )
                cost_bounds = _expected_cost_bounds(
                    (joint_lower, joint_upper),
                    deployment_cost,
                    damage_cost,
                    effectiveness / 100.0,
                )
                no_action_low, no_action_high = cost_bounds["no_action"]
                action_low, action_high = cost_bounds["action"]
                cost_table = pd.DataFrame(
                    {
                        "Estrategia": [
                            "No actuar",
                            "Actuar preventivamente",
                        ],
                        "Coste esperado mínimo (€)": [
                            no_action_low,
                            action_low,
                        ],
                        "Coste esperado máximo (€)": [
                            no_action_high,
                            action_high,
                        ],
                    }
                )
                cost_left, cost_right = st.columns([1.25, 1])
                with cost_left:
                    st.dataframe(
                        cost_table.style.format(
                            {
                                "Coste esperado mínimo (€)": "€{:,.0f}",
                                "Coste esperado máximo (€)": "€{:,.0f}",
                            }
                        ),
                        width="stretch",
                        hide_index=True,
                    )
                with cost_right:
                    action_is_better = action_high < no_action_low
                    no_action_is_better = no_action_high < action_low
                    if action_is_better:
                        st.success(
                            "Según estos supuestos, actuar tiene menor coste "
                            "incluso en el escenario desfavorable."
                        )
                    elif no_action_is_better:
                        st.info(
                            "Según estos supuestos, no actuar tiene menor coste "
                            "incluso en el escenario desfavorable."
                        )
                    else:
                        st.warning(
                            "Los intervalos se solapan: la decisión depende de "
                            "los costes y de la incertidumbre del modelo."
                        )
                st.caption(
                    "No actuar = riesgo conjunto × daño esperado.  Actuar = coste "
                    "de despliegue + riesgo residual tras la eficacia preventiva. "
                    "El rango refleja la incertidumbre de los cuantiles FRP y no "
                    "incluye incertidumbre económica no especificada."
                )
                survival_points = pd.DataFrame(
                    {
                        "FRP (MW)": [
                            frp_values[0.025],
                            frp_values[0.05],
                            frp_values[0.5],
                            frp_values[0.95],
                            frp_values[0.975],
                        ],
                        "Excedencia nominal": [97.5, 95.0, 50.0, 5.0, 2.5],
                        "Cuantil": ["p2,5", "p5", "p50", "p95", "p97,5"],
                    }
                ).sort_values("FRP (MW)")
                survival = go.Figure(
                    go.Scatter(
                        x=survival_points["FRP (MW)"],
                        y=survival_points["Excedencia nominal"],
                        mode="lines+markers+text",
                        text=survival_points["Cuantil"],
                        textposition="top center",
                        line={"color": PALETTE["link"], "dash": "dot"},
                        marker={"size": 9},
                        hovertemplate=(
                            "%{text}<br>FRP: %{x:.2f} MW"
                            "<br>Excedencia nominal: %{y:.1f} %<extra></extra>"
                        ),
                        name="Cuantiles disponibles",
                    )
                )
                survival.add_vline(
                    x=threshold,
                    line_dash="dash",
                    line_color=PALETTE["gold"],
                    annotation_text=f"umbral {threshold:.0f} MW",
                )
                survival.update_layout(
                    title="Puntos de excedencia respaldados por cuantiles",
                    xaxis_title="Potencia FRP (MW)",
                    yaxis_title="Excedencia nominal (%)",
                    yaxis_range=[0, 100],
                    height=330,
                    paper_bgcolor=PALETTE["bg"],
                    plot_bgcolor=PALETTE["bg"],
                    margin={"l": 45, "r": 20, "t": 55, "b": 45},
                )
                st.plotly_chart(survival, use_container_width=True)
                st.caption(
                    "La gráfica no interpola una densidad: muestra únicamente los "
                    "puntos de cuantiles que LightGBM ha estimado."
                )
                st.dataframe(
                    pd.DataFrame(
                        {
                            "cuantil": ["2.5 %", "5 %", "50 %", "95 %", "97.5 %"],
                            "FRP": [
                                frp_values[0.025],
                                frp_values[0.05],
                                frp_values[0.5],
                                frp_values[0.95],
                                frp_values[0.975],
                            ],
                        }
                    ).style.format({"FRP": "{:.2f}"}),
                    width="stretch",
                    hide_index=True,
                )
                st.dataframe(
                    pd.DataFrame(
                        {
                            "margen_km": list(exceedance),
                            "probabilidad": [
                                round(value * 100, 4) for value in exceedance.values()
                            ],
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "margen_km": st.column_config.NumberColumn(
                            "Kilómetros a la redonda", format="%g"
                        ),
                        "probabilidad": st.column_config.NumberColumn("Probabilidad"),
                    },
                )
                st.info(
                    "La probabilidad mostrada arriba es la probabilidad calibrada "
                    "de observar al menos una detección dentro del margen elegido "
                    "ese día. No es una probabilidad puntual de ignición ni una "
                    "certeza sobre la potencia FRP."
                )
                with st.expander("Factores que explican esta predicción"):
                    try:
                        occurrence_shap = explain_occurrence(bundle, features)
                        frp_bundle = _frp_bundle()
                        frp_shap = explain_frp(frp_bundle, features, quantile=0.5)
                        frp_shap_high = explain_frp(
                            frp_bundle, features, quantile=0.95
                        )
                    except (KeyError, RuntimeError, ValueError) as exc:
                        st.warning(f"No se pudo calcular SHAP: {exc}")
                    else:
                        def shap_bar(table, title):
                            top = table.head(10).sort_values("shap")
                            figure = go.Figure(
                                go.Bar(
                                    x=top["shap"],
                                    y=top["feature"],
                                    orientation="h",
                                    marker_color=[
                                        "#D95F02" if value >= 0 else "#1B9E77"
                                        for value in top["shap"]
                                    ],
                                    customdata=top[["value", "direction"]],
                                    hovertemplate=(
                                        "%{y}<br>SHAP: %{x:+.4f}"
                                        "<br>Valor: %{customdata[0]:.3f}"
                                        "<br>Dirección: %{customdata[1]}<extra></extra>"
                                    ),
                                )
                            )
                            figure.update_layout(
                                title=title,
                                height=360,
                                margin={"l": 20, "r": 20, "t": 55, "b": 35},
                                xaxis_title="Contribución SHAP",
                                yaxis_title="",
                                paper_bgcolor=PALETTE["bg"],
                                plot_bgcolor=PALETTE["bg"],
                            )
                            return figure

                        st.markdown(
                            "**Ocurrencia:** contribuciones al score interno. "
                            "SHAP no implica causalidad."
                        )
                        st.plotly_chart(
                            shap_bar(
                                occurrence_shap,
                                "Factores que suben o bajan la ocurrencia",
                            ),
                            use_container_width=True,
                        )
                        st.dataframe(
                            occurrence_shap.head(10)[
                                ["feature", "value", "shap", "direction"]
                            ].style.format(
                                {"value": "{:.3f}", "shap": "{:+.4f}"}
                            ),
                            width="stretch",
                            hide_index=True,
                        )
                        st.markdown(
                            "**FRP mediana condicionada:** factores que elevan "
                            "o reducen la potencia predicha si hay detección."
                        )
                        st.plotly_chart(
                            shap_bar(
                                frp_shap,
                                "Factores de la FRP mediana",
                            ),
                            use_container_width=True,
                        )
                        st.dataframe(
                            frp_shap.head(10)[
                                ["feature", "value", "shap", "direction"]
                            ].style.format(
                                {"value": "{:.3f}", "shap": "{:+.4f}"}
                            ),
                            width="stretch",
                            hide_index=True,
                        )
                        st.markdown(
                            "**FRP p95:** factores asociados con la cola de "
                            "potencia alta e incertidumbre extrema."
                        )
                        st.plotly_chart(
                            shap_bar(
                                frp_shap_high,
                                "Factores de la cola FRP p95",
                            ),
                            use_container_width=True,
                        )
                        st.dataframe(
                            frp_shap_high.head(10)[
                                ["feature", "value", "shap", "direction"]
                            ].style.format(
                                {"value": "{:.3f}", "shap": "{:+.4f}"}
                            ),
                            width="stretch",
                            hide_index=True,
                        )

    st.divider()
    st.subheader("Fiabilidad por margen")
    st.caption(
        "Probabilidad predicha frente a frecuencia observada en 5, 10 y 20 km; "
        "la diagonal punteada es el ideal. Calibración isotónica ajustada en 2023 "
        "y calibrada en 2024, con corrección de prior."
    )
    rel = _safe(_reliability)
    if rel is not None:
        col_plot, col_table = st.columns(2, gap="large")
        fig, ax = plt.subplots(figsize=(4.8, 3.2))
        fig.patch.set_facecolor(PALETTE["bg"])
        ax.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            lw=1,
            color=PALETTE["muted"],
            label="ideal",
        )
        for margin, chunk in rel.groupby("margin_km"):
            chunk = chunk.sort_values("mean_predicted")
            ax.plot(
                chunk["mean_predicted"],
                chunk["observed_freq"],
                marker="o",
                markersize=4,
                color=RELIABILITY_COLORS.get(float(margin), PALETTE["primary"]),
                label=f"{margin:g} km",
            )
        ax.set_xlabel("Probabilidad predicha", color=PALETTE["muted"], fontsize=10)
        ax.set_ylabel("Frecuencia observada", color=PALETTE["muted"], fontsize=10)
        ax.set_facecolor(PALETTE["bg"])
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(PALETTE["grid"])
        ax.tick_params(colors=PALETTE["muted"], labelsize=10)
        ax.set_axisbelow(True)
        ax.grid(color=PALETTE["grid"], linewidth=0.8)
        ax.legend(title="margen", frameon=False, fontsize=10, title_fontsize=10)
        with col_plot, st.container(horizontal_alignment="center"):
            st.pyplot(fig, width=480)
        plt.close(fig)
        with col_table:
            st.dataframe(rel, width="stretch", hide_index=True, height=320)

# 5) Corrected experiment ---------------------------------------------------
with tab_c:
    st.subheader("Explicabilidad y evaluación")
    _tab_intro(
        "Esta pestaña usa exclusivamente los artefactos generados desde "
        "`NUEVO`: validación temporal OOF, selección anti-overfitting, "
        "calibración 2023→2024 y evaluación de incertidumbre FRP. "
        "La interfaz operativa utiliza exclusivamente LightGBM cuantílico."
    )
    corrected_scores = _safe(_corrected_scores)
    corrected_folds = _safe(_corrected_fold_metrics)
    frp_metrics = _safe(_corrected_frp_metrics)
    calibration = _safe(_corrected_calibration)

    if corrected_scores is not None:
        selected_model = str(corrected_scores["model"].iloc[0])
        st.success(
            f"Modelo seleccionado: {selected_model.upper()} · "
            f"{len(corrected_scores):,} predicciones OOF".replace(",", ".")
        )
        score_col, label_col = st.columns(2)
        score_col.metric(
            "Score OOF medio",
            f"{corrected_scores['occurrence_score_oof'].mean():.3f}",
        )
        label_col.metric(
            "Prevalencia del lote",
            f"{corrected_scores['label'].mean() * 100:.2f} %",
        )
        st.caption(
            "Estos scores son rankings OOF: no deben interpretarse como "
            "probabilidades absolutas sin la calibración de excedencia."
        )
        st.line_chart(
            corrected_scores.groupby("season")["occurrence_score_oof"].mean(),
            y_label="Score OOF medio",
            x_label="Trimestre",
        )

    if corrected_folds is not None:
        st.markdown("#### Ocurrencia: LightGBM y estabilidad temporal")
        metric = st.selectbox(
            "Métrica de comparación",
            ["pr_auc", "roc_auc"],
            format_func=lambda value: "PR-AUC" if value == "pr_auc" else "ROC-AUC",
            key="corrected_occurrence_metric",
        )
        summary = (
            corrected_folds[corrected_folds["model"].str.lower() == "lightgbm"]
            .groupby("model")[metric]
            .agg(["mean", "std", "median"])
            .sort_values("mean", ascending=False)
        )
        st.dataframe(
            summary.style.format("{:.4f}"),
            width="stretch",
            column_config={
                "mean": st.column_config.NumberColumn("Media", format="%.4f"),
                "std": st.column_config.NumberColumn("Desv. estándar", format="%.4f"),
                "median": st.column_config.NumberColumn("Mediana", format="%.4f"),
            },
        )
        st.bar_chart(summary["mean"], y_label=metric.upper())
        st.caption(
            "El modelo operativo seleccionado es LightGBM. Las métricas se "
            "evalúan con bloques temporales y no representan causalidad."
        )

    if calibration is not None:
        st.markdown("#### Calibración temporal de excedencia")
        st.dataframe(
            calibration.style.format(
                {
                    "base_rate": "{:.4%}",
                    "prior_corrected_mean": "{:.4%}",
                    "brier": "{:.4f}",
                    "log_loss": "{:.4f}",
                    "ece": "{:.4f}",
                }
            ),
            width="stretch",
            hide_index=True,
        )
        st.bar_chart(
            calibration.set_index("margin_km")[
                ["base_rate", "prior_corrected_mean"]
            ],
            y_label="Probabilidad",
        )

    if frp_metrics is not None:
        st.markdown("#### FRP: predicción central frente a incertidumbre")
        st.caption(
            "LightGBM cuantílico no presupone normalidad. La FRP se predice "
            "condicionada a que exista una detección."
        )
        frp_metric = st.selectbox(
            "Métrica FRP",
            ["mae_p50", "coverage_90", "coverage_95"],
            format_func=lambda value: {
                "mae_p50": "MAE de la mediana (menor es mejor)",
                "coverage_90": "Cobertura del intervalo 90 %",
                "coverage_95": "Cobertura del intervalo 95 %",
            }[value],
            key="corrected_frp_metric",
        )
        operational_frp_metrics = frp_metrics[
            frp_metrics["model"].str.lower() == "lightgbm_quantile"
        ]
        st.dataframe(
            operational_frp_metrics.style.format(
                {
                    "mae_p50": "{:.3f}",
                    "pinball_p95": "{:.3f}",
                    "coverage_90": "{:.2%}",
                    "coverage_95": "{:.2%}",
                }
            ),
            width="stretch",
            hide_index=True,
        )
        st.bar_chart(
            operational_frp_metrics.set_index("model")[frp_metric],
            y_label=frp_metric,
        )
        frp_folds = _safe(_corrected_frp_fold_metrics)
        if frp_folds is not None:
            st.markdown("#### Estabilidad FRP por trimestre")
            st.line_chart(
                frp_folds[
                    frp_folds["model"].str.lower() == "lightgbm_quantile"
                ].pivot(index="fold", columns="model", values=frp_metric),
                y_label=frp_metric,
                x_label="Trimestre",
            )

# 6) Status -----------------------------------------------------------------
with tab_c:
    st.subheader("Estado del modelo y notas de uso")
    _tab_intro(
        "Estado del pool de negativos, métricas del modelo y limitaciones que "
        "conviene tener presentes al interpretar los resultados."
    )
    st.code(format_pool_status(_pool_status()), language="text")
    st.markdown(
        "- El **mapa** usa solo detecciones crudas: no es el modelo.\n"
        "- Los **tramos de riesgo** son **relativos** y la **excedencia "
        "calibrada** es de **margen ancho**, no una probabilidad puntual.\n"
        "- El PR-AUC está inflado por el enmarcado ~1:2: es un ranking, no "
        "precisión de campo.\n"
        "- Detalle del pool: `docs/background-pool-status.md`."
    )
    fold = _safe(_fold_metrics)
    if fold is not None:
        st.dataframe(fold, width="stretch", hide_index=True)

st.divider()
st.caption(
    "Fuentes: NASA FIRMS · CLCPlus · Open-Meteo — datos 2023–2024 · "
    "actualizado 25-10-2026."
)
