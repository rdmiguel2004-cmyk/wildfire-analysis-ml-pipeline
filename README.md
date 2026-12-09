# Wildfire Analysis & Machine Learning Pipeline

**End-to-end wildfire data processing, geospatial enrichment, analysis and machine learning for Spain.**

[English](#english) | [Español](#español)

---

<a name="english"></a>
# English

## 1. Overview

This project develops a modular data pipeline for processing and analysing wildfire-related information in Spain.

It brings together three main data sources:

- **NASA FIRMS:** active fire detections from VIIRS and MODIS satellite instruments.
- **Copernicus CLCPlus Backbone:** land-cover information for geospatial enrichment.
- **Open-Meteo:** historical weather data for meteorological enrichment.

The project combines data ingestion, cleaning, sensor integration, geospatial processing, weather enrichment, exploratory analysis and machine learning workflows.

The objective is to build a structured and reusable dataset that supports wildfire-related analysis and modelling.

## 2. Main capabilities

- FIRMS data processing and integration of VIIRS and MODIS detections.
- Geospatial enrichment using CLCPlus land-cover information.
- Historical weather enrichment using Open-Meteo.
- Data cleaning, feature engineering and exploratory analysis.
- Unsupervised learning and event-oriented analysis workflows.
- Supervised modelling workflows, including occurrence and fire radiative power (FRP) modelling.
- Model validation, calibration and explainability modules.
- Automated tests for core project components.
- A Streamlit-based demonstration application.

## 3. Project architecture

```text
wildfire-analysis-ml-pipeline/
│
├── .streamlit/          # Streamlit configuration
├── compact/             # Project notes and technical records
├── configs/             # YAML configuration files
├── demo/                # Streamlit demonstration application
├── docs/                # Technical documentation
├── notebooks/           # Data analysis and modelling notebooks
├── planning/            # Development plans and experiment notes
├── scripts/             # Pipeline and modelling scripts
├── src/
│   └── wildfire/
│       ├── analysis/    # Modelling, calibration and explainability
│       ├── enrichment/ # Land-cover and weather enrichment
│       ├── geo/         # Geospatial utilities
│       └── processing/  # Data processing and feature engineering
├── tests/               # Automated tests
├── versioning/          # Dataset versioning catalogue
│
├── pyproject.toml       # Package metadata and dependencies
├── README.md
└── .gitignore
```

## 4. Notebooks

The notebooks document different stages of the analytical workflow.

Some of the main notebooks include:

| Notebook | Purpose |
|---|---|
| `00_introduccion.ipynb` | Project introduction |
| `01a_enriquecimiento.ipynb` | Data enrichment |
| `01b_limpieza_ingenieria.ipynb` | Data cleaning and feature engineering |
| `02b_exploracion.ipynb` | Exploratory analysis |
| `02c_preparacion_modelado.ipynb` | Modelling data preparation |
| `02d_background_data.ipynb` | Background data workflow |
| `03b_clustering.ipynb` | Clustering analysis |
| `03c_anomalias.ipynb` | Anomaly analysis |
| `03e_validacion.ipynb` | Validation workflow |
| `04_aprendizaje_supervisado.ipynb` | Supervised learning |

Additional notebooks cover data collection, lagged variables, unsupervised learning and supporting analyses.

## 5. Installation

### Requirements

- Python 3.10 or later.
- Windows, Linux or macOS.
- Git.

Clone the repository:

```bash
git clone https://github.com/rdmiguel2004-cmyk/wildfire-analysis-ml-pipeline.git
cd wildfire-analysis-ml-pipeline
```

Create and activate a virtual environment.

**Windows PowerShell:**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
python -m venv .venv
source .venv/bin/activate
```

### Install dependencies

For development, notebooks and testing:

```bash
pip install -e ".[dev]"
```

To include the Streamlit demonstration application:

```bash
pip install -e ".[dev,demo]"
```

The optional `dev` dependencies include testing, code quality and machine learning tools. The `demo` extra includes Streamlit and the libraries required by the demonstration application.

## 6. Data sources and configuration

The pipeline uses external datasets and services:

| Source | Data | Role |
|---|---|---|
| [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/) | VIIRS and MODIS active fire detections | Fire detection data |
| [Copernicus Land Monitoring Service](https://land.copernicus.eu/) | CLCPlus Backbone | Land-cover enrichment |
| [Open-Meteo](https://open-meteo.com/) | Historical weather data | Meteorological enrichment |

**Data files are not included in this repository.**

Users must obtain the required datasets from their respective providers, place them in the appropriate local directories and configure the project paths.

Project settings are managed through:

- `configs/project.yaml`
- `configs/confidence_thresholds.yaml`

Raw data and generated outputs are intentionally excluded from the public repository to keep it lightweight and avoid redistributing external datasets without checking their applicable terms.

## 7. Scripts

The `scripts/` directory contains command-line utilities for different pipeline stages, including:

- `merge_firms.py`
- `enrich_with_clc.py`
- `enrich_with_weather.py`
- `enrich_weather_batch.py`
- `generate_background.py`
- `fit_occurrence_model.py`
- `fit_frp_model.py`
- `peek_firms.py`

The scripts may require local datasets and configuration paths to be available before execution. Refer to the project configuration and technical documentation for the relevant inputs.

## 8. Testing

The project uses `pytest`.

Run the test suite with:

```bash
pytest tests/
```

Integration tests involving external services and longer modelling experiments are marked separately and excluded from the default test run.

## 9. Machine learning and analysis

The repository includes modules and notebooks for supervised and unsupervised analysis.

The supervised modelling workflow includes code for occurrence modelling and FRP modelling. Supporting modules cover validation, calibration, inference and explainability.

The project also includes exploratory, clustering, anomaly detection and event-oriented analysis workflows.

Model performance should be assessed using the validation procedures and metrics documented in the corresponding notebooks and technical reports. No performance figures are reported here because results depend on the dataset, configuration and evaluation procedure used.

## 10. Reproducibility and limitations

- Raw datasets are kept separate from generated outputs.
- Configuration is managed through YAML files.
- Data enrichment is organised into modular processing stages.
- Reproducing the workflows requires obtaining the external datasets.
- Model outputs depend on the data, configuration and validation setup.
- External data providers may apply their own access and usage conditions.

## 11. Acknowledgements

This project builds on data and services provided by NASA FIRMS, Copernicus and Open-Meteo.

Please consult the respective providers for data documentation, attribution requirements and terms of use.

---

<a name="español"></a>
# Español

## 1. Descripción general

Este proyecto desarrolla un pipeline modular para procesar y analizar información relacionada con incendios forestales en España.

Integra tres fuentes principales de datos:

- **NASA FIRMS:** detecciones de focos activos mediante los instrumentos satelitales VIIRS y MODIS.
- **Copernicus CLCPlus Backbone:** información de cobertura del suelo para el enriquecimiento geoespacial.
- **Open-Meteo:** datos meteorológicos históricos para el enriquecimiento climático.

El proyecto combina ingesta de datos, limpieza, integración de sensores, procesamiento geoespacial, enriquecimiento meteorológico, análisis exploratorio y flujos de trabajo de aprendizaje automático.

El objetivo es construir un conjunto de datos estructurado y reutilizable que permita desarrollar análisis y modelos relacionados con los incendios forestales.

## 2. Funcionalidades principales

- Procesamiento de datos FIRMS e integración de detecciones VIIRS y MODIS.
- Enriquecimiento geoespacial mediante información CLCPlus.
- Enriquecimiento meteorológico con datos históricos de Open-Meteo.
- Limpieza de datos, ingeniería de características y análisis exploratorio.
- Análisis mediante aprendizaje no supervisado y detección de eventos.
- Modelización supervisada, incluyendo modelos de ocurrencia y potencia radiativa del fuego (FRP).
- Módulos de validación, calibración e interpretabilidad de modelos.
- Pruebas automatizadas de los principales componentes.
- Aplicación de demostración desarrollada con Streamlit.

## 3. Arquitectura del proyecto

```text
wildfire-analysis-ml-pipeline/
│
├── .streamlit/          # Configuración de Streamlit
├── compact/             # Notas y registros técnicos
├── configs/             # Archivos de configuración YAML
├── demo/                # Aplicación de demostración
├── docs/                # Documentación técnica
├── notebooks/           # Notebooks de análisis y modelización
├── planning/            # Planificación y experimentos
├── scripts/             # Scripts del pipeline y modelización
├── src/
│   └── wildfire/
│       ├── analysis/    # Modelización, calibración e interpretabilidad
│       ├── enrichment/ # Enriquecimiento geoespacial y meteorológico
│       ├── geo/         # Utilidades geoespaciales
│       └── processing/  # Procesamiento e ingeniería de variables
├── tests/               # Pruebas automatizadas
├── versioning/          # Catálogo de versionado de datasets
│
├── pyproject.toml       # Configuración y dependencias
├── README.md
└── .gitignore
```

## 4. Notebooks

Los notebooks documentan distintas fases del flujo de análisis.

Algunos de los principales son:

| Notebook | Finalidad |
|---|---|
| `00_introduccion.ipynb` | Introducción al proyecto |
| `01a_enriquecimiento.ipynb` | Enriquecimiento de datos |
| `01b_limpieza_ingenieria.ipynb` | Limpieza e ingeniería de variables |
| `02b_exploracion.ipynb` | Análisis exploratorio |
| `02c_preparacion_modelado.ipynb` | Preparación de datos para modelización |
| `02d_background_data.ipynb` | Flujo de datos de fondo |
| `03b_clustering.ipynb` | Análisis de clustering |
| `03c_anomalias.ipynb` | Análisis de anomalías |
| `03e_validacion.ipynb` | Flujo de validación |
| `04_aprendizaje_supervisado.ipynb` | Aprendizaje supervisado |

También existen notebooks adicionales sobre recopilación de datos, variables de rezago, aprendizaje no supervisado y análisis complementarios.

## 5. Instalación

### Requisitos

- Python 3.10 o superior.
- Windows, Linux o macOS.
- Git.

Clonar el repositorio:

```bash
git clone https://github.com/rdmiguel2004-cmyk/wildfire-analysis-ml-pipeline.git
cd wildfire-analysis-ml-pipeline
```

Crear y activar un entorno virtual.

**Windows PowerShell:**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
python -m venv .venv
source .venv/bin/activate
```

### Instalar dependencias

Para desarrollo, notebooks y pruebas:

```bash
pip install -e ".[dev]"
```

Para incluir también la aplicación de demostración:

```bash
pip install -e ".[dev,demo]"
```

El grupo opcional `dev` incluye herramientas de pruebas, calidad del código y aprendizaje automático. El grupo `demo` incluye Streamlit y las librerías necesarias para la aplicación de demostración.

## 6. Fuentes de datos y configuración

El pipeline utiliza conjuntos de datos y servicios externos:

| Fuente | Datos | Función |
|---|---|---|
| [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/) | Detecciones activas VIIRS y MODIS | Datos de detección de incendios |
| [Copernicus Land Monitoring Service](https://land.copernicus.eu/) | CLCPlus Backbone | Enriquecimiento de cobertura del suelo |
| [Open-Meteo](https://open-meteo.com/) | Datos meteorológicos históricos | Enriquecimiento climático |

**Los archivos de datos no están incluidos en este repositorio.**

Es necesario obtener los conjuntos de datos de sus respectivos proveedores, colocarlos en las carpetas locales correspondientes y configurar las rutas del proyecto.

La configuración se gestiona mediante:

- `configs/project.yaml`
- `configs/confidence_thresholds.yaml`

Los datos originales y los resultados generados se mantienen fuera del repositorio público para reducir su tamaño y evitar redistribuir conjuntos de datos externos sin comprobar previamente sus condiciones de uso.

## 7. Scripts

La carpeta `scripts/` contiene utilidades de línea de comandos para distintas etapas del pipeline, entre ellas:

- `merge_firms.py`
- `enrich_with_clc.py`
- `enrich_with_weather.py`
- `enrich_weather_batch.py`
- `generate_background.py`
- `fit_occurrence_model.py`
- `fit_frp_model.py`
- `peek_firms.py`

La ejecución de estos scripts puede requerir que los datos locales y las rutas de configuración estén disponibles. Consulta los archivos de configuración y la documentación técnica para conocer las entradas necesarias.

## 8. Pruebas

El proyecto utiliza `pytest`.

Para ejecutar la suite de pruebas:

```bash
pytest tests/
```

Las pruebas de integración que utilizan servicios externos y los experimentos de modelización más largos están identificados por separado y excluidos de la ejecución predeterminada.

## 9. Aprendizaje automático y análisis

El repositorio incluye módulos y notebooks para análisis supervisado y no supervisado.

El flujo de modelización supervisada contiene código para modelos de ocurrencia y modelos de FRP. También existen módulos de validación, calibración, inferencia e interpretabilidad.

El proyecto incorpora además flujos de análisis exploratorio, clustering, detección de anomalías y análisis orientado a eventos.

El rendimiento de los modelos debe evaluarse utilizando los procedimientos y métricas documentados en los notebooks e informes técnicos correspondientes. No se incluyen cifras de rendimiento en esta descripción porque los resultados dependen del conjunto de datos, la configuración y el procedimiento de evaluación utilizados.

## 10. Reproducibilidad y limitaciones

- Los datos originales se mantienen separados de los resultados generados.
- La configuración se gestiona mediante archivos YAML.
- El enriquecimiento de datos está organizado en etapas modulares.
- La reproducción de los flujos de trabajo requiere obtener previamente los datos externos.
- Los resultados de los modelos dependen de los datos, la configuración y el procedimiento de validación.
- Los proveedores externos pueden establecer sus propias condiciones de acceso y uso.

## 11. Agradecimientos

Este proyecto utiliza datos y servicios proporcionados por NASA FIRMS, Copernicus y Open-Meteo.

Se recomienda consultar la documentación de cada proveedor para conocer los requisitos de atribución, las condiciones de uso y la información técnica de los datos.
