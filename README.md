# Customer Churn Prediction — Backend

Servicio backend de *Data Science* end-to-end para predicción de abandono de clientes (*customer churn*) en el sector telecomunicaciones: ingesta y limpieza de datos, ingeniería de características, entrenamiento/evaluación de un modelo de clasificación y una API REST que expone tanto los datos como las predicciones del modelo.

Este repositorio contiene **únicamente el backend**. Está diseñado para ser consumido por una aplicación frontend independiente (dashboard, panel de retención de clientes, etc.) a través de su API HTTP.

---

## Tabla de contenidos

- [Dataset](#dataset)
- [Arquitectura](#arquitectura)
- [Stack tecnológico](#stack-tecnológico)
- [Estructura del proyecto](#estructura-del-proyecto)
- [Puesta en marcha](#puesta-en-marcha)
- [Pipeline de datos y modelo](#pipeline-de-datos-y-modelo)
- [API — referencia rápida](#api--referencia-rápida)
- [Ejemplos de uso](#ejemplos-de-uso)
- [Testing y calidad](#testing-y-calidad)
- [Despliegue con Docker](#despliegue-con-docker)
- [Decisiones de diseño](#decisiones-de-diseño)
- [Roadmap](#roadmap)
- [Licencia](#licencia)

---

## Dataset

Se utiliza el dataset público **[IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d)** (7,043 clientes, 21 columnas), un estándar de facto en la industria para casos de estudio de retención de clientes en telecomunicaciones.

| Aspecto | Detalle |
|---|---|
| Fuente | `github.com/IBM/telco-customer-churn-on-icp4d` |
| Registros | 7,043 clientes |
| Variable objetivo | `Churn` (Yes/No → 1/0) |
| Tipo de problema | Clasificación binaria |
| Balance de clases | ~26.5% churn (dataset moderadamente desbalanceado) |

El script [`scripts/download_data.py`](scripts/download_data.py) descarga el CSV original directamente desde la fuente, de modo que el dataset **no se versiona** en el repositorio (ver [`.gitignore`](.gitignore)); solo se versiona el código que lo genera y lo transforma, siguiendo buenas prácticas de reproducibilidad.

## Arquitectura

```
┌─────────────────────┐        ┌───────────────────────────────────────────┐
│   Fuente de datos    │        │              Backend (este repo)         │
│  (CSV público IBM)   │──────▶ │                                          │
└─────────────────────┘        │  ┌────────────┐   ┌────────────────────┐ │
                                │  │  Ingesta   │──▶│  Limpieza /        │ │
                                │  │  (loader)  │   │  Preprocesamiento  │ │
                                │  └────────────┘   └─────────┬──────────┘ │
                                │                              ▼           │
                                │                    ┌────────────────────┐│
                                │                    │ Feature Engineering ││
                                │                    │ (ColumnTransformer) ││
                                │                    └─────────┬──────────┘│
                                │                              ▼           │
                                │                    ┌────────────────────┐│
                                │                    │  Entrenamiento /   ││
                                │                    │  Evaluación        ││
                                │                    └─────────┬──────────┘│
                                │                              ▼           │
                                │                 models/churn_model.joblib│
                                │                              │           │
                                │                              ▼           │
                                │   ┌───────────────────────────────────┐  │
                                │   │           FastAPI (REST)          │  │
                                │   │  /customers      → datos          │  │
                                │   │  /predictions    → modelo         │  │
                                │   │  /health         → estado         │  │
                                │   └────────────────┬──────────────────┘  │
                                └────────────────────┼─────────────────────┘
                                                      ▼
                                         Consumido por un frontend
                                         independiente (fuera de este repo)
```

El pipeline de preprocesamiento y el modelo se serializan **juntos** en un único artefacto (`Pipeline` de scikit-learn), eliminando el riesgo de *train/serve skew*: la API nunca aplica transformaciones distintas a las usadas durante el entrenamiento.

## Stack tecnológico

| Capa | Tecnología |
|---|---|
| Lenguaje | Python 3.11+ |
| Manipulación de datos | pandas, NumPy |
| Modelado | scikit-learn (`GradientBoostingClassifier`) |
| Serialización de artefactos | joblib + JSON (metadata) |
| API | FastAPI + Uvicorn |
| Validación de esquemas | Pydantic v2 |
| Configuración | pydantic-settings (`.env`) |
| Testing | pytest, httpx (TestClient) |
| Calidad de código | ruff (lint/format), mypy (tipado estático) |
| Contenedores | Docker, Docker Compose |

## Estructura del proyecto

```
churn-prediction-backend/
├── data/
│   ├── raw/                 # CSV original (no versionado, se descarga)
│   └── processed/           # Dataset limpio en formato parquet
├── models/                  # Artefactos del modelo entrenado (no versionado)
├── notebooks/                # Exploración de datos (EDA) opcional
├── scripts/
│   ├── download_data.py     # Descarga el dataset desde la fuente pública
│   └── train_model.py       # Orquesta el pipeline completo de entrenamiento
├── src/churn_backend/
│   ├── core/                # Configuración y logging
│   ├── data/                # Ingesta (loader) y limpieza (preprocessing)
│   ├── features/            # Ingeniería de características (ColumnTransformer)
│   ├── ml/                   # Entrenamiento, evaluación e inferencia
│   ├── services/             # Capa de servicio (datos + modelo)
│   └── api/                  # FastAPI: routers, schemas, dependencias
├── tests/                    # Suite de pruebas (pytest)
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── requirements.txt
```

## Puesta en marcha

### Requisitos

- Python 3.11 o superior
- (Opcional) Docker y Docker Compose

### Instalación local

```bash
git clone <url-del-repositorio>
cd churn-prediction-backend

python -m venv .venv
source .venv/bin/activate        # En Windows: .venv\Scripts\activate

pip install -e ".[dev]"
cp .env.example .env
```

### Descargar los datos y entrenar el modelo

```bash
python scripts/download_data.py   # Descarga el CSV original de la fuente pública
python scripts/train_model.py     # Limpia los datos, entrena y persiste el modelo
```

Esto genera:
- `data/processed/telco_churn_clean.parquet` — dataset limpio
- `models/churn_model.joblib` — pipeline de preprocesamiento + modelo entrenado
- `models/churn_model_metadata.json` — versión, métricas y metadatos del modelo

### Levantar la API

```bash
uvicorn churn_backend.api.main:app --reload
```

La documentación interactiva (Swagger UI) queda disponible en `http://localhost:8000/docs`.

## Pipeline de datos y modelo

1. **Ingesta** (`data/loader.py`): lectura tipada del CSV crudo, respetando el esquema original.
2. **Limpieza** (`data/preprocessing.py`):
   - Conversión de `TotalCharges` (string con valores en blanco) a numérico, imputando `0.0` para los 11 clientes con `tenure == 0` (clientes nuevos, aún sin facturación).
   - Eliminación de duplicados por `customerID`.
   - Codificación binaria del target `Churn` (Yes/No → 1/0).
   - Validación de que no queden valores nulos tras la limpieza.
3. **Feature engineering** (`features/pipeline.py`): `ColumnTransformer` con imputación + escalado estándar para variables numéricas (`tenure`, `MonthlyCharges`, `TotalCharges`) e imputación + one-hot encoding para variables categóricas.
4. **Entrenamiento** (`ml/train.py`): `GradientBoostingClassifier`, elegido por su capacidad de capturar interacciones no lineales (p. ej. antigüedad × tipo de contrato) sin necesidad de *feature crossing* manual, manteniendo tiempos de entrenamiento e inferencia bajos.
5. **Evaluación** (`ml/evaluate.py`): accuracy, precision, recall, F1, ROC AUC y matriz de confusión sobre un conjunto de prueba estratificado (80/20).
6. **Persistencia** (`ml/predict.py`): el pipeline completo (transformaciones + modelo) se serializa como un único artefacto junto a un archivo de metadatos versionado.

Métricas de referencia obtenidas en el conjunto de prueba (semilla fija, reproducibles con `python scripts/train_model.py`):

| Métrica | Valor |
|---|---|
| ROC AUC | ~0.84 |
| Accuracy | ~0.80 |
| F1 score | ~0.59 |
| Recall (clase churn) | ~0.52 |

## API — referencia rápida

Todos los endpoints (excepto `/health`) requieren el header `X-API-Key`. En desarrollo, el valor por defecto se define en `.env` (`API_KEY`).

### Salud del servicio

| Método | Ruta | Descripción |
|---|---|---|
| `GET` | `/api/v1/health` | Estado del servicio y si el modelo está cargado |

### Servicio de datos (recuperación de clientes)

| Método | Ruta | Descripción |
|---|---|---|
| `GET` | `/api/v1/customers` | Lista paginada de clientes, con filtros por contrato, tipo de internet y churn |
| `GET` | `/api/v1/customers/summary` | Estadísticas agregadas (tasa de churn global y por tipo de contrato, promedios) |
| `GET` | `/api/v1/customers/{customer_id}` | Detalle de un cliente por ID |

### Servicio de modelo (predicciones)

| Método | Ruta | Descripción |
|---|---|---|
| `GET` | `/api/v1/predictions/model-info` | Versión, algoritmo y métricas del modelo activo |
| `POST` | `/api/v1/predictions/churn` | Predicción de churn para un cliente (payload explícito) |
| `POST` | `/api/v1/predictions/churn/batch` | Predicción en lote (hasta 500 clientes) |
| `GET` | `/api/v1/predictions/customers/{customer_id}` | Predicción para un cliente ya existente en el dataset |

Esquema completo, ejemplos y validaciones disponibles en `/docs` (Swagger) o `/redoc`.

## Ejemplos de uso

```bash
# Estado del servicio
curl http://localhost:8000/api/v1/health

# Listar clientes (requiere API key)
curl -H "X-API-Key: changeme-local-dev-key" \
  "http://localhost:8000/api/v1/customers?page=1&page_size=10"

# Predecir churn para un payload explícito
curl -X POST http://localhost:8000/api/v1/predictions/churn \
  -H "X-API-Key: changeme-local-dev-key" \
  -H "Content-Type: application/json" \
  -d '{
        "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
        "tenure": 1, "PhoneService": "No", "MultipleLines": "No phone service",
        "InternetService": "DSL", "OnlineSecurity": "No", "OnlineBackup": "Yes",
        "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
        "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 29.85, "TotalCharges": 29.85
      }'

# Predecir churn para un cliente existente en el dataset
curl -H "X-API-Key: changeme-local-dev-key" \
  http://localhost:8000/api/v1/predictions/customers/7590-VHVEG
```

## Testing y calidad

```bash
pytest --cov=src/churn_backend --cov-report=term-missing   # 18 tests: preprocesamiento, modelo y API
ruff check src tests                                        # Lint
mypy src                                                     # Tipado estático
```

Los tests de la API y del modelo usan un dataset y un pipeline sintéticos (fixtures en `tests/conftest.py`), por lo que la suite es reproducible sin depender de haber ejecutado previamente `train_model.py`.

## Despliegue con Docker

```bash
docker compose up --build
```

El `Dockerfile` usa un build multi-stage (dependencias en una capa separada de la imagen final), corre como usuario no-root y expone un `HEALTHCHECK` sobre `/api/v1/health`. El directorio `models/` se monta como volumen de solo lectura, de modo que se puede re-entrenar y actualizar el modelo sin reconstruir la imagen.

## Decisiones de diseño

- **Backend puro, sin UI**: este servicio expone únicamente contratos HTTP (JSON) documentados vía OpenAPI; el consumo visual corresponde a un proyecto frontend separado.
- **Pipeline serializado como una sola unidad**: preprocesamiento + modelo viajan juntos en el artefacto `.joblib`, evitando inconsistencias entre el entorno de entrenamiento y el de inferencia.
- **Autenticación simple por API key**: suficiente para un proyecto backend consumido por un frontend propio; pensado para evolucionar a OAuth2/JWT en un entorno multi-cliente real.
- **Dataset no versionado, pipeline reproducible**: se versiona el código de descarga y transformación, no los datos ni los binarios del modelo, siguiendo prácticas estándar de MLOps.

## Roadmap

- [ ] Endpoint de reentrenamiento asíncrono (`POST /api/v1/model/train`) con seguimiento de estado.
- [ ] Versionado de modelos con registro histórico de métricas por versión.
- [ ] Migración de la capa de datos de CSV/parquet a una base de datos relacional.
- [ ] Autenticación basada en JWT/OAuth2 para el consumo desde el frontend.
- [ ] Explicabilidad de predicciones (SHAP) expuesta vía API.

## Licencia

Este proyecto se distribuye bajo licencia MIT (ver [`LICENSE`](LICENSE)). El dataset utilizado es de uso público y pertenece a IBM; se referencia únicamente con fines educativos y de portafolio.
