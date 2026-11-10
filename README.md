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
ruff check .
```

```bash
ruff format .
```

To update an existing env after dependency changes:

```bash
conda env update -f environment.yml --prune
```

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `FLOGBOARD_DATA_DIR` | `./data` | Projects, images, exports, SQLite DB |
| `FLOGBOARD_PASSWORD` | unset | Shared login password |
| `FLOGBOARD_MODEL` | `birefnet-general-lite` | rembg segmentation model |
| `FLOGBOARD_DEVICE` | `auto` | `auto` (CUDA if available, else CPU), `cuda`, `coreml`, `cpu` |
| `FLOGBOARD_MODEL_DIR` | `~/.u2net` | Model weights cache (downloaded on first use, ~220 MB) |

## Layout

```
backend/flogboard/  vision/ cad/ api/ db.py config.py
frontend/           Vue 3 + Vite app (M8+)
scripts/            standalone demos per component
tests/              pytest, fixture photos in tests/data/
docker/             deployment (M11)
```
