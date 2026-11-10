# Progress

## M0 — Scaffold (2026-11-10)

- Git repo, `.gitignore`, `environment.yml` (conda env `flogboard`, Python 3.12, installs the package editable with dev extras), `pyproject.toml` (setuptools, pytest, ruff).
- Package skeleton under `backend/flogboard/` (`vision/`, `cad/`, `api/`, `db.py`, `config.py`) with placeholder modules; `frontend/`, `scripts/`, `tests/data/`, `docker/` created.
- All runtime deps for M1–M7 (opencv, shapely, rembg + onnxruntime, build123d, fastapi) are installed up front so later milestones don't touch the env.
- `config.py`: `FLOGBOARD_DATA_DIR`, `FLOGBOARD_PASSWORD`, `FLOGBOARD_MODEL` (default `birefnet-general-lite`).
- Smoke tests pass; `ruff check` clean.
