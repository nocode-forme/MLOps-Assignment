# MLOps Assignment

This project is a multi-model machine learning application built with Python, Poetry, PyCaret, and Streamlit. It packages three prediction tools into one frontend:

- **CardioScreen:** interactive single-patient and batch heart-disease risk screening.
- **Mental Health Predictor:** estimates low, moderate, or high mental-health risk from demographic, psychological, and lifestyle inputs.
- **AI Salary Predictor:** estimates an AI/data job salary and displays model error metrics and feature-importance insights.

The Streamlit application uses `app/main-app.py` as its entry point. That file provides the horizontal navigation and loads the corresponding frontend module (`al_app.py`, `cy_app.py`, or `iz_app.py`). The prediction pipelines are stored alongside the app code and are loaded at runtime. Supporting datasets are kept in `datasets/`, while the notebooks in `mlops/processing/` contain exploratory data analysis, data processing, and model development work.

## Project Structure

```text
mlops/
├── app/
│   ├── main-app.py                 # Streamlit entry point and app navigation
│   ├── al_app.py                   # CardioScreen frontend
│   ├── cy_app.py                   # Mental Health Predictor frontend
│   ├── iz_app.py                   # AI Salary Predictor frontend
│   ├── model_utils.py              # CardioScreen loading, prediction, and validation helpers
│   ├── styling.py                  # Shared CardioScreen styling and UI helpers
│   └── *.pkl / model files         # Saved PyCaret prediction pipelines
├── datasets/
│   ├── ai_jobs.csv                 # AI and data jobs salary dataset
│   └── mental_health_risk_dataset.csv
├── mlops/processing/
│   ├── eda + processing.ipynb      # Exploratory analysis and processing
│   └── IT3385_242247L_Models.ipynb  # Model training and evaluation
├── Dockerfile                      # Multi-stage Streamlit container build
├── pyproject.toml                  # Poetry project metadata and dependencies
├── poetry.lock                     # Locked dependency versions
└── .gitlab-ci.yml                  # GitLab build and deployment pipeline
```

## Requirements

- Python 3.10
- Poetry
- Docker, for containerized execution

Install the project dependencies from the repository root with:

```bash
poetry install
```

## Running Locally

Navigate to the repository root, the directory containing `pyproject.toml` and `Dockerfile`, and run:

```bash
poetry run streamlit run app/main-app.py
```

Streamlit will start a local server and automatically load the corresponding frontend. Open the URL shown in the terminal, normally `http://localhost:8501`.

## Running with Docker

From the same repository root, build the image:

```bash
docker build -t streamlit .
```

Run the container and publish Streamlit's port:

```bash
docker run -p 8501:8501 streamlit
```

Open the published port, normally `http://localhost:8501`, to view the application. The trailing `.` in the build command is important because the Dockerfile, `pyproject.toml`, lockfile, app code, datasets, and model files are all copied from the repository root.

## CI/CD Deployment

The GitLab CI/CD pipeline runs automatically for commits pushed to `main`:`

1. The `build_docker` job builds the Docker image from the root `Dockerfile`.
2. The image is tagged and pushed to GitLab's built-in container registry using `$CI_REGISTRY_IMAGE:latest`.
3. The `deploy_app` job sends a `POST` request to `$DEPLOY_HOOK_URL`, which triggers the connected Render deployment.

To trigger the pipeline, commit and push a new file or change to the project on the `main` branch. Once the pipeline completes, Render pulls the registry image and redeploys the frontend through the configured deploy hook.