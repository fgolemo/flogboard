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

## M2 — Segmentation to silhouette (2026-11-10)

- `vision/segment.py`: `Segmenter(model, device)` lazily loads a rembg/ONNX Runtime session; weights cached in `FLOGBOARD_MODEL_DIR` (default `~/.u2net`); `weights_cached()` helper.
  `segment(rectified)` runs a full-sheet pass, then a second pass on a crop around the object (bbox + 15 %) whose output replaces the first, which roughly doubles the effective resolution. `Segmentation.mask()` thresholds at **0.8** (BiRefNet gives cast shadows soft alpha).
  Device: `auto` = CUDA if available, else CPU. `FLOGBOARD_DEVICE=coreml` is opt-in (see below).
- `vision/contour.py`: `mask_to_silhouette(mask, px_per_mm)` → `Silhouette` (shapely polygon in sheet mm, y down, holes kept).
  Steps: closing (0.5 mm), keep the largest component, fill holes < 20 mm², Gaussian smoothing of the outline (σ 0.3 mm), Douglas–Peucker with the smallest tolerance (≤ 1 mm) that fits ≤ 300 points, and repair any self-intersections.
  A tool running off the sheet is closed along the sheet edge (`touches_edge`). `to_dict`/`from_dict` for JSON, `silhouette_mask()` to rasterise.
  No morphological opening: it cut the key chain off the tape measure (130432).
- `scripts/demo_segment.py <image> [--model] [--device] [--no-refine] [--save] [--json]`.

### Model comparison (MacBook Pro M4 Pro, 24 GB, CPU, 13 fixtures, two passes)

| Model | Time per photo | Peak RSS | Quality |
|---|---|---|---|
| `birefnet-general-lite` | 11.3 s mean, 12.4 s max (≈ 4.5–6 s per pass) + 2.5 s load | 4.9–8 GB (varies run to run) | Clean outlines; scissor finger holes, chains and shiny metal correct |
| `isnet-general-use` | 1.4 s mean, 2.0 s max + 1 s load | 2.5–3.1 GB | Fills a scissor finger hole, includes tape-measure shadow, semi-transparent on shiny metal |

- **Choice: `birefnet-general-lite`.** Quality decides here; the isnet errors would each need manual fixing.
- **Done-criterion miss:** < 30 s is met, but < 4 GB RAM is not met on CPU. Peak RSS is set by BiRefNet's activations at 1024² and did not respond to ORT memory options: arena on/off and memory pattern on/off measured 6.1–8.0 GB for a single pass. On the Linux box this runs on the TITAN RTX (24 GB VRAM). isnet stays available via `FLOGBOARD_MODEL=isnet-general-use` for low-memory hosts.
- CoreML: isnet runs in 0.3 s; BiRefNet did not finish compiling within 10 min, so it is not a default.
- Single pass vs. refine: refine improves edges on most photos (IoU vs. single pass 0.92–0.99) and removes most of the blade shadow on 130411, at 2× the time.

### Fixture results

All 13 silhouettes were checked visually (overlay on the rectified sheet). Areas and hole counts are in `tests/data/silhouettes.json`; two of them are asserted in the slow tests (±3 %).
Remaining small flaws, to be fixed in the trace editor (M9):
- 130411: a ~2 mm shadow bump next to the blade near the pivot.
- 130253: a small squared bump beside the caliper body.
- Tape measures: the thin hook tab is traced as a short spike.

Hint for users: soft, overhead light reduces shadow bumps.

- Tests: 37 passing (`pytest`, ~29 s; `-m "not slow"` skips the 2 model tests, which also skip automatically when the weights are not cached).
