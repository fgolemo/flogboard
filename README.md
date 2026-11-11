# FlogBoard

Photograph a tool on a sheet of US letter paper, get a 3D-printable holder for a 1" pegboard.

Specs: [specs/00-overview.md](specs/00-overview.md), plan: [specs/01-implementation-plan.md](specs/01-implementation-plan.md), status: [specs/progress.md](specs/progress.md).

## Development setup (macOS)

```bash
conda env create -f environment.yml
```

```bash
conda activate flogboard
```

```bash
pytest
```

Skip the model-based tests (~25 s) with `pytest -m "not slow"`.

Demos (one per component):

```bash
python scripts/demo_paper.py tests/data/20261110_130343.jpg
```

```bash
python scripts/demo_segment.py tests/data/20261110_130222.jpg
```

```bash
python scripts/demo_contour.py tests/data/20261110_130222.jpg --offset 1 --out /tmp/flogboard
```

```bash
python scripts/demo_holder.py pocket tests/data/outlines/20261110_130222.json --recess --out /tmp/holder.stl
```

```bash
python scripts/demo_holder.py shapes tests/data/shapes_scissors.json --out /tmp/pegs.stl
```

```bash
python scripts/demo_hooks.py --out data/coupon
```

```bash
python scripts/demo_pipeline.py tests/data/20261110_130222.jpg --out data/pipeline
```

```bash
ruff check .
```

```bash
ruff format .
```

To update an existing env after dependency changes:

```bash
conda env update -f environment.yml --prune
```

## Frontend

```bash
cd frontend && npm install
```

Development (Vite on :5173 proxies `/api` to the backend on :8000; run both):

```bash
FLOGBOARD_PASSWORD=dev uvicorn --factory flogboard.api.app:create_app --reload
```

```bash
npm --prefix frontend run dev
```

Production: build once, then FastAPI serves `frontend/dist` at `/`:

```bash
npm --prefix frontend run build
```

## Running the server

```bash
FLOGBOARD_PASSWORD=dev uvicorn --factory flogboard.api.app:create_app --reload
```

API docs at http://127.0.0.1:8000/docs (log in first via `POST /api/login`). The segmentation model loads in the background at startup; `GET /api/health` shows when it is ready.

## Deployment (Docker, NVIDIA GPU)

Needs Docker with Compose and the NVIDIA Container Toolkit (`docker info` lists the `nvidia` runtime).

```bash
echo "FLOGBOARD_PASSWORD=change-me" > .env
```

```bash
mkdir -p data && docker compose up -d --build
```

- Serves the app on port 8420 (`FLOGBOARD_PORT` in `.env` to change it). Single container: FastAPI with the built frontend, one uvicorn worker (jobs run in in-process thread pools).
- `./data` holds projects and the SQLite database; create it before the first start so it belongs to you (the container runs as uid 1000).
- Segmentation weights (~220 MB) go into the `models` volume on first start. `GET /api/health` shows `model_ready` and the ONNX Runtime `providers` (CUDA first when the GPU is used).
- Update: sync or pull the code, then `docker compose up -d --build`. Logs: `docker compose logs -f`.
- The image is CUDA 13.0 + cuDNN 9 (needs an NVIDIA driver ≥ 580) with `onnxruntime-gpu` (versions pinned in `docker/constraints.txt`). For another CUDA, build with `--build-arg CUDA_IMAGE=...`.
- Behind an HTTPS reverse proxy, set `FLOGBOARD_SECURE_COOKIE=1`.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `FLOGBOARD_DATA_DIR` | `./data` | Projects, images, exports, SQLite DB |
| `FLOGBOARD_PASSWORD` | unset (required) | Shared login password |
| `FLOGBOARD_MODEL` | `birefnet-general-lite` | rembg segmentation model |
| `FLOGBOARD_DEVICE` | `auto` | `auto` (CUDA if available, else CPU), `cuda`, `coreml`, `cpu` |
| `FLOGBOARD_MODEL_DIR` | `~/.u2net` | Model weights cache (downloaded on first use, ~220 MB) |
| `FLOGBOARD_GPU_MEM_MB` | `0` (no cap) | Cap for ONNX Runtime's CUDA memory arena. BiRefNet-lite needs ~6.4 GB; caps of 5 GB or less make analysis fail |
| `FLOGBOARD_MAX_UPLOAD_MB` | `25` | Photo upload limit |
| `FLOGBOARD_SESSION_DAYS` | `7` | Login cookie lifetime |
| `FLOGBOARD_SECURE_COOKIE` | `0` | Set to `1` behind HTTPS |

## Layout

```
backend/flogboard/  vision/ cad/ api/ db.py config.py
frontend/           Vue 3 + Vite app (M8+)
scripts/            standalone demos per component
tests/              pytest, fixture photos in tests/data/
docker/             deployment: version constraints for the image (Dockerfile, docker-compose.yml at the root)
```
