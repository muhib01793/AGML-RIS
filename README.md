# AGML-RIS

**Autonomous General-Purpose Machine Learning Research & Intelligence System**

AGML-RIS is an early-stage machine learning research platform. The current
backend provides dataset profiling and versioned storage, supervised training,
feature selection, account authentication, a model registry, and basic
experiment tracking. MLflow integration and the frontend are still under
development.

## Implemented

- FastAPI application factory with configurable settings and CORS.
- Structured JSON application logs and consistent API error responses.
- Liveness and readiness endpoints at `/api/v1/health/live` and
  `/api/v1/health/ready`.
- In-memory profiling for CSV, JSON arrays of records, Parquet, and Excel `.xlsx`
  files.
- Dataset row and column counts, missing values, duplicate rows, distinct
  values, numeric summaries, and categorical modes.
- Leakage-safe tabular preprocessing with training-only imputation, scaling,
  and categorical encoding.
- Supervised classification and regression through real scikit-learn models,
  with held-out metrics and an API algorithm catalog.
- Normalized SQLAlchemy 2 models for users, datasets, experiments, model
  versions, predictions, jobs, permissions, and audit events.
- PostgreSQL-capable SQLAlchemy sessions and an Alembic initial migration.
- User registration and login with salted scrypt password hashes and signed,
  expiring bearer tokens.
- Persistent dataset uploads with SHA-256 hashes, version records, profiles,
  and generated artifact paths outside the database.
- Authenticated model registration with owned versions, stored preprocessing
  pipelines, measured metrics, and batch prediction.
- Persisted experiment runs with training parameters and measured metrics.
- Docker Compose configuration for the API and PostgreSQL, plus GitHub Actions
  test and lint checks.
- Configurable upload size limit, defaulting to 20,000,000 bytes.

The `/api/v1/datasets/profile` endpoint is a transient profiling operation.
`POST /api/v1/datasets` stores uploaded files outside the database and persists
dataset versions and profiles. Training reports measured metrics, but fitted
models from `/api/v1/training/run` are discarded after the request.
`/api/v1/models/train` persists model pipelines and metadata for the signed-in
account. Role-based authorization, experiment tracking, monitoring, and the
frontend are future work.

## Requirements

- Windows or another Python 3.11 environment
- The packages listed in `requirements.txt`

## Windows setup

Run these commands from the repository root in Windows CMD:

```cmd
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
copy .env.example .env
```

If the existing `.venv` is already active, install only dependencies that are
missing with `python -m pip install -r requirements.txt`.

## Run with Docker Compose

Copy `.env.example` to `.env`, then set `AUTH_SECRET_KEY` and
`POSTGRES_PASSWORD` to different URL-safe random values. Generate a value from
Windows CMD with `python -c "import secrets; print(secrets.token_urlsafe(48))"`.
The Compose file keeps PostgreSQL data, uploaded datasets, and model artifacts
in separate named volumes.

Build the API image, start PostgreSQL, and apply the database migration:

```cmd
docker compose build api
docker compose up -d db
docker compose run --rm api alembic upgrade head
docker compose up -d api
```

The API is available at `http://127.0.0.1:8000`. Check service health with
`docker compose ps` and view API logs with `docker compose logs -f api`.

## Database migrations

Set `DATABASE_URL` in `.env` to your PostgreSQL connection URL before running
migrations. The URL format is
`postgresql+psycopg://USERNAME:PASSWORD@HOST:5432/DATABASE_NAME`; replace each
placeholder with values for your own PostgreSQL instance.

Apply the schema:

```cmd
alembic upgrade head
```

Dataset ingestion and account authentication require a database connection;
configure `DATABASE_URL` before using those routes. Transient profiling and
training requests can run without one.

## Authentication

Set `AUTH_SECRET_KEY` in `.env` to a random secret of at least 32 bytes. Generate
one from Windows CMD with:

```cmd
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

Create an account (passwords must contain at least 12 characters):

```cmd
curl.exe -X POST "http://127.0.0.1:8000/api/v1/auth/register" -H "Content-Type: application/json" -d "{\"email\":\"researcher@example.test\",\"password\":\"choose a long password\",\"display_name\":\"Researcher\"}"
```

Login uses the same email and password at `POST /api/v1/auth/login`. Both
routes return a bearer token and account profile. Use the token to get the
current account:

```cmd
curl.exe "http://127.0.0.1:8000/api/v1/auth/me" -H "Authorization: Bearer YOUR_ACCESS_TOKEN"
```

## Run the API

```cmd
python -m uvicorn backend.main:app --reload
```

The interactive API documentation is available at `http://127.0.0.1:8000/docs`
when `DEBUG=true`.

## Profile a dataset

Send a multipart upload to the profile endpoint. Replace the example path with
the path to a local file:

```cmd
curl.exe -X POST "http://127.0.0.1:8000/api/v1/datasets/profile" -F "file=@D:\data\sample.csv"
```

Accepted formats are `.csv`, `.json`, `.parquet`, and `.xlsx`. JSON files must
contain an array of objects, for example:

```json
[{"age": 31, "group": "A"}, {"age": 27, "group": "B"}]
```

The endpoint returns the dataset shape, per-column data types, missing and
distinct counts, and summary statistics. Uploads larger than
`MAX_UPLOAD_SIZE_BYTES` are rejected. The default is 20,000,000 bytes.

## Persist a dataset and create a version

Set `DATABASE_URL` and apply the migrations first. Then upload a dataset:

```cmd
curl.exe -X POST "http://127.0.0.1:8000/api/v1/datasets" -H "Authorization: Bearer YOUR_ACCESS_TOKEN" -F "file=@D:\data\sample.csv"
```

This route requires a bearer token and stores the dataset under the signed-in
account. The response includes the dataset ID, version ID, SHA-256 hash, and
profile. Files are stored under `datasets/raw` by default. Uploading again
with the same dataset name creates another version for that account.

## Train a supervised model

List supported classifiers and regressors:

```cmd
curl.exe "http://127.0.0.1:8000/api/v1/training/algorithms"
```

Train a classifier with a CSV upload:

```cmd
curl.exe -X POST "http://127.0.0.1:8000/api/v1/training/run" -F "file=@D:\data\sample.csv" -F "task=classification" -F "algorithm=logistic_regression" -F "target_column=label"
```

The response contains the actual held-out metrics, confusion matrix, and
transformed feature names. You can optionally select the top transformed
features by mutual information, computed on the training partition only:

```cmd
curl.exe -X POST "http://127.0.0.1:8000/api/v1/training/run" -F "file=@D:\data\sample.csv" -F "task=classification" -F "algorithm=logistic_regression" -F "target_column=label" -F "top_k_features=5"
```

When `top_k_features` is provided, the response lists the selected names and
their measured mutual-information scores. The fitted estimator is kept only
for the duration of this transient training request.

## Register and use a model

With an account token and configured database, train a model and store its
complete preprocessing pipeline outside the database:

```cmd
curl.exe -X POST "http://127.0.0.1:8000/api/v1/models/train" -H "Authorization: Bearer YOUR_ACCESS_TOKEN" -F "file=@D:\data\sample.csv" -F "model_name=baseline-classifier" -F "task=classification" -F "algorithm=logistic_regression" -F "target_column=label" -F "top_k_features=5"
```

Registered artifacts are stored under `MODEL_STORAGE_DIR`, which defaults to
`artifacts/models`. `GET /api/v1/models` lists models owned by the account.
Each successful registration also records an experiment run under that model
name. `GET /api/v1/experiments` lists the account's runs, parameters, and
metrics.
Predict with a registered version by sending every training feature and no
target column:

```cmd
curl.exe -X POST "http://127.0.0.1:8000/api/v1/models/MODEL_ID/versions/1/predict" -H "Authorization: Bearer YOUR_ACCESS_TOKEN" -H "Content-Type: application/json" -d "{\"rows\":[{\"age\":31,\"income\":52000}]}"
```

Prediction inputs and outputs are not recorded by default. Set
`"log_predictions":true` in the JSON body to store them in the predictions
table.

## Health checks

- `GET /api/v1/health/live` confirms that the API process is running.
- `GET /api/v1/health/ready` currently confirms that the API can accept
  requests. Database and worker checks will be added with those integrations.

## Tests and lint

```cmd
python -m pytest -q
ruff check backend tests
```

GitHub Actions runs the same test and lint commands on pushes and pull
requests.

## Development roadmap

Next work includes further feature engineering, MLflow integration, AutoML,
explainability, model monitoring, role-based authorization, and the dashboard. Each
capability will be documented as it becomes functional.

## License

To be determined.
