# AGML-RIS

**Autonomous General-Purpose Machine Learning Research & Intelligence System**

AGML-RIS is an early-stage machine learning research platform. The current
backend provides a FastAPI foundation and a real dataset profiling workflow.
The broader training, experiment, model registry, and frontend capabilities are
planned and are not presented as implemented features.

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
- Configurable upload size limit, defaulting to 20,000,000 bytes.

The profiling endpoint does not persist uploaded files or dataset profiles.
Training reports measured metrics, but fitted models are discarded after the
request. The database schema is ready, but upload, profile, and training API
requests are not yet connected to persistent records. Authentication,
experiment tracking, model registration, and the frontend are future work.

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

## Database migrations

Set `DATABASE_URL` in `.env` to your PostgreSQL connection URL before running
migrations. The URL format is
`postgresql+psycopg://USERNAME:PASSWORD@HOST:5432/DATABASE_NAME`; replace each
placeholder with values for your own PostgreSQL instance.

Apply the schema:

```cmd
alembic upgrade head
```

The current API does not require a database connection because its dataset and
training operations are still in-memory.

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
transformed feature names. The fitted estimator is kept only for the duration
of the request; model persistence and prediction endpoints are planned.

## Health checks

- `GET /api/v1/health/live` confirms that the API process is running.
- `GET /api/v1/health/ready` currently confirms that the API can accept
  requests. Database and worker checks will be added with those integrations.

## Tests and lint

```cmd
python -m pytest -q
ruff check backend tests
```

## Development roadmap

Next work includes connecting the API to persistent dataset and experiment
records, feature engineering, experiment tracking, AutoML, explainability,
model artifact storage and monitoring, authentication, and the dashboard. Each
capability will be documented as it becomes functional.

## License

To be determined.
