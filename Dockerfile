# syntax=docker/dockerfile:1
# FlogBoard: FastAPI backend + built Vue frontend, segmentation on an NVIDIA GPU (onnxruntime-gpu).
#   docker compose up -d --build     (see docker-compose.yml and README "Deployment")

# CUDA 13 runtime + cuDNN 9: what onnxruntime-gpu 1.31 is built against (12.x fails to load the CUDA provider). Ubuntu 24.04 ships Python 3.12.
ARG CUDA_IMAGE=nvidia/cuda:13.0.2-cudnn-runtime-ubuntu24.04

# ---- frontend ---------------------------------------------------------------------------------------------------
FROM node:22-bookworm-slim AS frontend
WORKDIR /src
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# ---- app --------------------------------------------------------------------------------------------------------
FROM ${CUDA_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-venv libgl1 libglib2.0-0 libxrender1 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Dependencies first (cached layer): everything from pyproject, with onnxruntime-gpu instead of the CPU build.
RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
WORKDIR /app
COPY pyproject.toml docker/constraints.txt ./
RUN python - <<'PY' > /tmp/requirements.txt
import tomllib
deps = tomllib.load(open("pyproject.toml", "rb"))["project"]["dependencies"]
print("\n".join("onnxruntime-gpu" if d == "onnxruntime" else d for d in deps))
PY
RUN pip install -r /tmp/requirements.txt -c constraints.txt \
    && python -c "import onnxruntime as ort; assert 'CUDAExecutionProvider' in ort.get_available_providers()"

COPY backend/ backend/
COPY --from=frontend /src/dist frontend/dist
ENV PYTHONPATH=/app/backend \
    FLOGBOARD_DATA_DIR=/data \
    FLOGBOARD_MODEL_DIR=/models \
    FLOGBOARD_DEVICE=cuda

# Run as an unprivileged user; /data and /models are volumes (named volumes inherit this ownership).
RUN useradd --uid 1000 --create-home flogboard 2>/dev/null || true \
    && mkdir -p /data /models && chown 1000:1000 /data /models
USER 1000
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4)"
CMD ["uvicorn", "--factory", "flogboard.api.app:create_app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
