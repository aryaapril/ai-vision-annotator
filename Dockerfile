# AI Vision Annotator
#
# CPU image (default):   docker compose up --build
# GPU image:             docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
FROM python:3.12-slim

# CPU wheels by default (~1 GB smaller). The GPU override uses PyPI's CUDA build.
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
# Which model weights to bake into the image: cpu | gpu | all
ARG MODEL_SET=cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DATA_DIR=/data \
    WEIGHTS_DIR=/app/weights \
    YOLO_CONFIG_DIR=/tmp/Ultralytics

RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 git curl \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN pip install torch==2.15.0 torchvision==0.29.2 --index-url ${TORCH_INDEX_URL}
COPY requirements.txt .
RUN pip install -r requirements.txt

# Weights are a separate layer so code changes do not re-download them.
COPY scripts/download_weights.py scripts/download_weights.py
RUN python scripts/download_weights.py --set ${MODEL_SET}

COPY app app
COPY frontend frontend
COPY eval eval
COPY scripts scripts
COPY tests tests
COPY pytest.ini .

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD curl -fs http://localhost:8000/api/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
