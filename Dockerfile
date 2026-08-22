# --- Stage 1: Build virtual environment ---
FROM python:3.10-slim AS builder

WORKDIR /app

# Added libgomp1 here
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    build-essential \
    libgomp1 \
    && curl -sSL https://install.python-poetry.org | python3 - \
    && rm -rf /var/lib/apt/lists/*

ENV PATH="/root/.local/bin:$PATH"

COPY pyproject.toml poetry.lock ./

RUN poetry config virtualenvs.in-project true \
    && poetry install --no-root --only main

# --- Stage 2: Runtime image ---
FROM python:3.10-slim AS runtime

WORKDIR /app

# CRITICAL: Install libgomp1 in runtime stage so C++ ML binaries (LightGBM/XGBoost) can load
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy virtual environment from Stage 1
COPY --from=builder /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:$PATH"

# Copy all project files into /app
COPY . .

EXPOSE 8501

CMD ["streamlit", "run", "app/main-app.py", "--server.port=8501", "--server.address=0.0.0.0"]