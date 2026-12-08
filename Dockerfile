# syntax=docker/dockerfile:1
# Fit artifacts with the same Python/dependencies used to serve them.
FROM python:3.11-slim AS builder
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/* \
    && python -m venv /opt/venv
COPY requirements*.txt ./
RUN pip install --no-cache-dir -r requirements-runtime.txt
ARG COLLABORATIVE_BACKEND=auto
# Surprise is optional. The existing auto backend handles an import/build failure.
RUN if [ "$COLLABORATIVE_BACKEND" != "scipy" ]; then \
      pip install --no-cache-dir -r requirements-surprise.txt || \
      echo "Surprise installation failed; auto mode will use sparse SVD."; fi
COPY src ./src
COPY pyproject.toml ./
RUN pip install --no-cache-dir --no-deps -e .
COPY scripts/prepare_demo.py ./scripts/prepare_demo.py
COPY reports/evaluation/selected_config.json reports/evaluation/protocol.json ./reports/evaluation/
# Public MovieLens only: no credentials, TMDB requests, or host model binaries.
RUN python -m movie_recommender.pipeline --skip-tmdb --no-progress \
    && python scripts/prepare_demo.py --backend "$COLLABORATIVE_BACKEND" \
    && pip freeze > models/runtime_versions.txt

FROM python:3.11-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" HOME=/home/app \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 SERVICE_ROLE=api
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 app \
    && mkdir -p /app/data/interim \
    && chown app:app /app/data/interim
COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /app/src ./src
COPY --from=builder /app/models ./models
COPY --from=builder /app/data/processed/movies_metadata.csv ./data/processed/movies_metadata.csv
COPY --from=builder /app/data/processed/movies_catalog.csv ./data/processed/movies_catalog.csv
COPY --from=builder /app/data/raw/ml-latest-small/README.txt ./data/MOVIELENS_README.txt
COPY api ./api
COPY app ./app
COPY .streamlit ./.streamlit
COPY scripts/serve.py scripts/healthcheck.py ./scripts/
USER app
EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD ["python", "scripts/healthcheck.py"]
CMD ["python", "scripts/serve.py"]
