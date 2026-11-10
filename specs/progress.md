# Progress

## M0 — Scaffold (2026-11-10)

- Git repo, `.gitignore`, `environment.yml` (conda env `flogboard`, Python 3.12, installs the package editable with dev extras), `pyproject.toml` (setuptools, pytest, ruff).
- Package skeleton under `backend/flogboard/` (`vision/`, `cad/`, `api/`, `db.py`, `config.py`) with placeholder modules; `frontend/`, `scripts/`, `tests/data/`, `docker/` created.
- All runtime deps for M1–M7 (opencv, shapely, rembg + onnxruntime, build123d, fastapi) are installed up front so later milestones don't touch the env.
- `config.py`: `FLOGBOARD_DATA_DIR`, `FLOGBOARD_PASSWORD`, `FLOGBOARD_MODEL` (default `birefnet-general-lite`).
- Smoke tests pass; `ruff check` clean.
- Follow-up: formatting and linting both via ruff (`ruff format`, `ruff check`), line length 120. No black.

## M1 — Paper detection and rectification (2026-11-10)

- `vision/imageio.py`: `load_image(path | bytes)` → upright BGR (EXIF rotation applied, HEIC via pillow-heif).
- `vision/paper.py`:
  - `detect_paper(img)` → `PaperDetection(corners TL/TR/BR/BL, confidence 0..1, orientation)`; raises `PaperNotFoundError`.
    Two Otsu masks at 1000 px (Lab lightness, and lightness minus chroma) → morphology (removes mat grid lines) → hull → quad.
    Each side is then refined at full resolution: strongest bright→dark edge along the side normal, sub-pixel peak, Huber line fit, corners = line intersections. Confidence = rectangularity × edge support × letter-aspect plausibility; candidates with weak edge contrast are rejected.
  - `rectify(img, corners, px_per_mm=10, orientation=None)` accepts user corners in any order; keeps the photo's orientation (portrait → 2159 × 2794 px). Returns image, homography (photo px → rectified px), corners, orientation.
  - `image_to_paper_mm(points, rectified)` maps photo px to sheet mm.
- `scripts/demo_paper.py <image> [--corners X,Y ×4] [--save out.png]`.
- Fixtures: 13 photos (wood floor and blue cutting mat; white, bluish, pink and orange-lit paper). All portrait.
- Results:
  - All 13 detected, confidence 0.92–1.00, ~40–100 ms per photo after loading.
  - Corners: verified by eye on 2× zoomed full-res crops, within ~1–3 px (≈0.3 mm). Stored as a regression baseline in `tests/data/paper_corners.json` (2 mm tolerance in tests). Note: the baseline came from the detector and was checked visually; it is not an independent hand annotation.
  - Independent accuracy check, synthetic images with exact corners (incl. strong perspective and rotated landscape): < 1.5 px error.
  - Scale: the cutting mat (2 cm grid, coplanar with the sheet) measured through the sheet's homography gives 20 mm ± 0.9 % in every direction, including areas outside the sheet; the test asserts < 1 % on three photos.
- Observations for M2: tools cast visible soft shadows on the sheet (e.g. tape measure on wood); segmentation must not include them.
- Tests: 26 passing (`pytest`, ~6 s).
