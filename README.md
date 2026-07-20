# Customer Churn Prediction — Backend

A backend service that predicts customer churn for a telecom provider: cleaning and preparing the raw data, training a classification model, and serving it — along with dashboard-ready analytics — through a REST API. No UI here — this is meant to be consumed by a separate frontend project, [`churn-prediction-frontend`](https://github.com/alex-v505/churn-prediction-frontend), an Angular dashboard built on top of it.

I built this around the [IBM Telco Customer Churn dataset](https://github.com/IBM/telco-customer-churn-on-icp4d), a well-known public dataset for churn modeling, so the focus stays on the engineering rather than on sourcing data.

## Contents

- [The dataset](#the-dataset)
- [How it's put together](#how-its-put-together)
- [Stack](#stack)
- [Project layout](#project-layout)
- [Getting it running](#getting-it-running)
- [The data → model pipeline, in order](#the-data--model-pipeline-in-order)
- [API](#api)
- [Trying it out with curl](#trying-it-out-with-curl)
- [Tests and code quality](#tests-and-code-quality)
- [Running it in Docker](#running-it-in-docker)
- [A few decisions worth explaining](#a-few-decisions-worth-explaining)
- [What's next](#whats-next)
- [License](#license)

## The dataset

7,043 customer records, 21 columns, published by IBM as a sample dataset for churn analysis in telecom. It's imbalanced (about 26.5% churn), has a couple of data-quality quirks (more on that below), and is realistic enough to make the cleaning and feature-engineering steps actually matter — not a toy dataset where anything works.

`scripts/download_data.py` pulls the CSV straight from the source repo, so the raw file itself isn't committed — only the code that fetches and transforms it. That's deliberate: rerunning the pipeline from a clean checkout should always produce the same artifacts.

## How it's put together

```mermaid
flowchart LR
    A["Raw CSV<br/>IBM Telco dataset"] --> B["Cleaning<br/>data/preprocessing.py"]
    B --> C["Feature engineering<br/>ColumnTransformer"]
    C --> D["Train + evaluate<br/>GradientBoostingClassifier"]
    D --> E[("churn_model.joblib")]
    E --> F["FastAPI service"]
    F --> G["/customers<br/>data retrieval"]
    F --> H["/predictions<br/>model inference"]
    F --> J["/analytics<br/>dashboard aggregates"]
    I["Frontend app<br/>separate repo"] -. HTTP .-> F
```

The important detail is that the preprocessing transformer and the trained model are saved as a single scikit-learn `Pipeline` object. That means there's no separate "apply these transformations before calling the model" step to keep in sync — the API loads one artifact and calls `.predict_proba()` on it, so training-time and serving-time preprocessing can never drift apart.

## Stack

| Layer | Choice |
|---|---|
| Language | Python 3.11+ |
| Data handling | pandas, NumPy |
| Modeling | scikit-learn (`GradientBoostingClassifier`) |
| Artifacts | joblib (model) + JSON (metadata) |
| API | FastAPI + Uvicorn |
| Validation | Pydantic v2 |
| Config | pydantic-settings, `.env` |
| Tests | pytest, httpx |
| Linting/typing | ruff, mypy |
| Containers | Docker, Docker Compose |

## Project layout

```
churn-prediction-backend/
├── data/
│   ├── raw/                 # original CSV — downloaded, not committed
│   └── processed/           # cleaned dataset, parquet
├── models/                  # trained model + metadata — not committed
├── notebooks/                # optional space for exploratory analysis
├── scripts/
│   ├── download_data.py     # fetches the dataset from the source
│   └── train_model.py       # runs the full training pipeline
├── src/churn_backend/
│   ├── core/                # settings, logging
│   ├── data/                # loading + cleaning
│   ├── features/             # the ColumnTransformer
│   ├── ml/                   # train / evaluate / predict
│   ├── services/             # data service + model service
│   └── api/                  # FastAPI routers, schemas, dependencies
├── tests/
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── requirements.txt
```

## Getting it running

You'll need Python 3.11+. Docker is optional, only needed if you want to run it containerized.

```bash
git clone <this-repo-url>
cd churn-prediction-backend

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -e ".[dev]"
cp .env.example .env
```

Then pull the data and train the model:

```bash
python scripts/download_data.py
python scripts/train_model.py
```

That leaves you with three files: the cleaned dataset (`data/processed/telco_churn_clean.parquet`), the trained pipeline (`models/churn_model.joblib`), and a small JSON with its version and evaluation metrics (`models/churn_model_metadata.json`).

Start the API:

```bash
uvicorn churn_backend.api.main:app --reload
```

Swagger docs live at `http://localhost:8000/docs`.

## The data → model pipeline, in order

1. **Load** (`data/loader.py`) — reads the raw CSV with the correct dtypes.
2. **Clean** (`data/preprocessing.py`) — this is where most of the actual decisions live:
   - `TotalCharges` ships as a string, and 11 customers have it blank because they're brand new (`tenure == 0`, no bill yet). Those get coerced to numeric and filled with `0.0` rather than dropped or median-imputed, since `0.0` is the factually correct value.
   - Duplicate `customerID`s are dropped.
   - The target `Churn` (`Yes`/`No`) is mapped to `1`/`0`.
   - A final check makes sure nothing's null before moving on.
3. **Feature engineering** (`features/pipeline.py`) — a `ColumnTransformer`: median-impute + standard-scale the numeric columns (`tenure`, `MonthlyCharges`, `TotalCharges`), most-frequent-impute + one-hot-encode everything categorical.
4. **Train** (`ml/train.py`) — `GradientBoostingClassifier`. I went with boosted trees over plain logistic regression because churn here depends on interactions (contract type combined with tenure, say) that a linear model would need manual feature-crossing to catch, and gradient boosting picks those up on its own without needing a GPU or a long training run.
5. **Evaluate** (`ml/evaluate.py`) — accuracy, precision, recall, F1, ROC AUC, and the confusion matrix, on a stratified 80/20 split.
6. **Persist** (`ml/predict.py`) — pipeline and metadata saved together, so the API always knows which version it's serving and how it performed at training time.

Numbers from the last run (fixed random seed, reproducible via `python scripts/train_model.py`):

| Metric | Value |
|---|---|
| ROC AUC | 0.84 |
| Accuracy | 0.80 |
| F1 | 0.59 |
| Recall (churn class) | 0.52 |

Recall on the churn class is the number I'd keep an eye on in a real deployment — it's the one that determines how many at-risk customers actually get caught.

## API

Every endpoint except `/health` expects an `X-API-Key` header. The dev default lives in `.env`.

**Health**

| Method | Path | What it does |
|---|---|---|
| `GET` | `/api/v1/health` | Service status, and whether the model loaded correctly |

**Customer data**

| Method | Path | What it does |
|---|---|---|
| `GET` | `/api/v1/customers` | Paginated customer list, filterable by contract, internet service, churn |
| `GET` | `/api/v1/customers/summary` | Aggregate stats — churn rate overall and by contract type, averages |
| `GET` | `/api/v1/customers/{customer_id}` | A single customer's full record |

**Predictions**

| Method | Path | What it does |
|---|---|---|
| `GET` | `/api/v1/predictions/model-info` | Model version, algorithm, and evaluation metrics |
| `POST` | `/api/v1/predictions/churn` | Score a single customer from an explicit payload |
| `POST` | `/api/v1/predictions/churn/batch` | Same, batched (up to 500 at once) |
| `GET` | `/api/v1/predictions/customers/{customer_id}` | Score a customer that's already in the dataset, by ID |

**Analytics** — the widgets a dashboard actually needs, so the frontend isn't reimplementing aggregation logic on top of `/customers`

| Method | Path | What it does |
|---|---|---|
| `GET` | `/api/v1/analytics/churn-by-dimension?dimension=Contract` | Churn rate and customer count, grouped by one of a fixed set of columns (contract, internet service, payment method, etc.) |
| `GET` | `/api/v1/analytics/tenure-distribution?bucket_size=12` | Customer count and churn rate per tenure bucket, for a retention curve |
| `GET` | `/api/v1/analytics/monthly-charges-distribution?bins=10` | Histogram of monthly charges across the customer base |
| `GET` | `/api/v1/analytics/feature-importance?top_n=15` | The model's own feature importances, aggregated back to the original business columns |
| `GET` | `/api/v1/analytics/at-risk-customers?limit=20` | The whole customer base scored and ranked by churn probability, highest risk first |

Full request/response schemas, with examples, are in `/docs` and `/redoc`.

## Trying it out with curl

```bash
curl http://localhost:8000/api/v1/health

curl -H "X-API-Key: changeme-local-dev-key" \
  "http://localhost:8000/api/v1/customers?page=1&page_size=10"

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

curl -H "X-API-Key: changeme-local-dev-key" \
  http://localhost:8000/api/v1/predictions/customers/7590-VHVEG
```

## Tests and code quality

```bash
pytest --cov=src/churn_backend --cov-report=term-missing   # 28 tests
ruff check src tests
mypy src
```

The API and model tests run against a small synthetic dataset and a pipeline trained on the fly (see `tests/conftest.py`), so the suite doesn't depend on having run `train_model.py` beforehand — clone the repo, install, and `pytest` just works.

## Running it in Docker

```bash
docker compose up --build
```

Multi-stage build (dependencies get their own layer, kept out of the final image), runs as a non-root user, and has a `HEALTHCHECK` against `/api/v1/health`. The `models/` directory is mounted read-only, so you can retrain and drop in a new model without rebuilding the image.

## A few decisions worth explaining

**Why serve the pipeline as one object instead of preprocessing-then-model as two steps?** Because splitting them invites drift — someone tweaks the cleaning code, forgets to update the serving path, and now the API is silently scoring on slightly different features than the model was trained on. Bundling them into one `Pipeline` makes that class of bug structurally impossible.

**Why an API key instead of something heavier?** This is a backend meant to be called by one frontend that I control, not a multi-tenant public API. A header check is enough for that, and it's an easy thing to swap out for OAuth2/JWT later if the project ever needs to support external clients.

**Why isn't the dataset or the trained model committed to git?** Both are regenerated by running two scripts. Versioning the code that produces them, rather than the binary outputs themselves, keeps the repo small and makes it obvious that "the model" is a build artifact, not a source file.

## What's next

- An async retraining endpoint (`POST /api/v1/model/train`) with job status tracking.
- Model versioning with a history of metrics per version, instead of just the latest.
- Swapping the parquet file for an actual database once there's a reason to.
- JWT/OAuth2 auth once more than one client needs to talk to this API.
- Exposing prediction explainability (SHAP values) through the API.

## License

MIT — see [`LICENSE`](LICENSE). The dataset belongs to IBM and is used here for educational/portfolio purposes only.
