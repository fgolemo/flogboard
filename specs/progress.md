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

## M2 follow-up — adjustable anchor-point reduction (2026-11-10)

Requested: far fewer anchor points on straight runs and gentle curves, with a default that a UI slider can change, and no model re-run.

- `contour.py` is split into two steps:
  - `trace_mask(mask, px_per_mm)` → the dense, smoothed outline: one point per edge pixel, 2,700–8,000 points, ~10 ms. This is the "original" to store per project (M7). Reset and the slider both work from it.
  - `simplify(silhouette, tolerance_mm=0.5)` → Douglas–Peucker with `tolerance_mm` as the maximum deviation from the traced outline. 1–5 ms, so it can drive a live slider. Range `SIMPLIFY_RANGE_MM = (0, 3)`; 0 keeps every traced point.
  - `mask_to_silhouette(...)` = trace + simplify. The old fixed 300-point budget is gone.
- Default **0.5 mm**, chosen visually: straight edges collapse to their end points and the scissor finger holes stay round. At 1 mm they look polygonal.

| Fixture | Old (≤ 300 budget) | 0.3 mm | **0.5 mm** | 1.0 mm |
|---|---|---|---|---|
| Calipers (5 photos) | ~300 | 50–69 | 37–47 | 26–30 |
| Tape measures (4) | ~300 | 91–103 | 69–77 | 41–52 |
| Scissors (4) | ~300 | 105–122 | 84–92 | 58–64 |

- **Note for M4:** on convex curves the simplified chords lie up to `tolerance_mm` inside the traced outline, e.g. −1.25 % area at 1 mm on an ellipse. Pocket clearance should account for it: use the dense outline for CAD, or clearance ≥ tolerance.
- `scripts/demo_segment.py` has a tolerance slider (`--tolerance` sets the start value). It re-simplifies the stored traced outline and does not call the model.
- Tests: 39 passing; new tests cover straight edges collapsing, point count falling as tolerance grows, Hausdorff distance ≤ tolerance, and holes kept.

## M3 — Contour operations and 2D export (2026-11-10)

New modules (kept out of `contour.py`, which stays the mask → outline step):

- `vision/edit.py`: pure functions that return a new `Silhouette` and never modify the input, so the traced original stays available for reset.
  - `offset(sil, mm)`: true offset with round joins (enlarge > 0, shrink < 0). Holes shrink when the outline grows. If a shrink splits the shape, the largest piece is kept; shrinking it away entirely raises `EditError`.
  - `derive(original, offset_mm, tolerance_mm)`: offset on the dense traced outline, then simplify. Both values are slider-friendly and never touch the model. This is the intended source of the editable outline in M7/M9.
  - Point edits, addressed by (ring, index), with ring 0 = outline and 1.. = holes: `move_point`, `insert_point`, `insert_point_near` (edge closest to a click), `delete_point` (deleting from a 3-point hole removes the hole), `delete_hole`.
  - `repair()` runs after each edit (`fix=False` skips it while dragging). It uses GEOS `make_valid(method="structure")`, which keeps the union of the enclosed areas instead of cutting off a loop. Pieces touching at a point are fused by a 0.1 mm round closing, and otherwise the largest piece is kept.
  - `rotate(sil, deg)`: positive = clockwise on screen (y down).
- `vision/export2d.py`:
  - `to_svg(sil, frame="tight"|"sheet", margin_mm=5, style="fill"|"outline")`: width/height in mm and viewBox in mm, so it imports at 1:1. One subpath per ring with even-odd fill.
  - `to_png(sil, px_per_mm=10, ...)`: 1-bit, black tool on white (or `invert`), DPI metadata (254 at 10 px/mm) for true print size.
  - `to_mask(...)`: rasterises by pixel centre (scikit-image), exact on axis-aligned edges. It replaces `contour.silhouette_mask`; OpenCV's `fillPoly` added a 1-px boundary bias.
- `scripts/demo_contour.py <photo | silhouette.json> --offset 1 --tolerance 0.5 --out DIR [--save plot.png]` writes SVG + PNG and plots the original against the edited outline.
- `scikit-image` is now a direct dependency (it was only transitive via rembg).
- Tests: 59 passing. They cover offset round trips (±0.5/2/5 mm, Hausdorff < 0.05 mm), true-offset area, holes, neck splitting, self-intersection repair (drag across an edge, figure-8, a loop touching at a point), point edits, rotation direction, SVG mm dimensions parsed back with svgelements, and PNG size/DPI/area.
- Observed: a large positive offset narrows thin holes (e.g. between closed scissor blades) into slivers with a short spike. The editor can delete such holes (`delete_hole`).

## M4 — Holder block CAD (2026-11-10)

- `cad/holder.py` (build123d / OpenCascade, no external CAD):
  - **Frames.** Inputs are in photo mm. Parts come out in the *mount frame*: origin at the selection centre, x right, y = up on the pegboard, z out of the board. This is also the print orientation: back on the bed at z = 0, pocket opening up, no supports. `rotation_deg` is the pegboard-up direction in the photo, clockwise.
  - **Pocket mode.** `build_pocket_holder(silhouette, RectSelection | CircleSelection, PocketParams)`. The block is a rounded rectangle or circle extruded to floor + depth, with 0.6 mm chamfers on the outer top and bottom edges. The silhouette, grown by the clearance, is cut from the floor up. Silhouette holes become islands, and where the silhouette crosses the selection edge the pocket is open. Defaults: depth 15, floor 2, clearance 0.5.
  - **Recess (opt-in).** Stack from the bed: floor | cavity (= opening swept down by d) | 45° transition (d high) | lip (2 mm).
    - The transition is exact: opening ⊕ triangle T in the (y, z) plane = straight prism ∪ prism extruded along (0, −d, −d) ∪ one triangular prism per outline edge. The last part matters where the opening is thinner than d.
    - Holes too short (in y) to survive the sweep are filled, because their island would float in the lip.
    - Lip slivers cut off from everything (seen once: 0.17 mm³ next to a circle edge) are dropped, up to 1 % of the volume; above that it's an error.
    - Verified two ways: the removed volume equals the integral of the swept 2D slices to < 1e-4 (test), and a cross-section shows the 45° step on the island under the lip.
  - **Shapes mode.** `build_shapes_holder([CircleShape | RectShape], ShapesParams)`: pegs (with tip chamfers) on a back plate whose outline is the convex hull of the shapes + 4 mm, rounded. `plate_outline()` gives the 2D outline for the live UI preview.
  - Output: `Holder(solid, footprint, thickness, pocket, info)`. Footprint and thickness are what M6 needs to place rails.
  - `overhang_report()` works on the exact B-rep faces, not a mesh: STL facets on the small chamfer cones tilt to 47°, which gave false positives. A negative-control test confirms it catches a 20 mm shelf.
- `cad/mesh.py`: fast mesh through OCC's C++ STL writer plus a numpy parser (~20× faster than `Shape.tessellate()`), and `is_watertight()`.
- `scripts/demo_holder.py pocket|shapes <json> [--rect/--circle] [--rotation] [--depth] [--recess] --out x.stl [--save view.png]`: shaded 3D view and printability summary. Example shapes file: `tests/data/shapes_scissors.json`.
- Fixtures: `tests/data/outlines/*.json`, the 13 simplified outlines at 0.5 mm, so CAD tests don't need the model.
- **Done criteria met:**
  - Every fixture × rectangle/circle × recess on/off gives one valid, watertight solid with no overhang steeper than 45°: 52 cases, plus ±90°/30° rotations and shapes mode.
  - Build times: 0.1 s plain, 0.7–1.5 s with recess.
- Tests: 125 passing (~70 s in total, of which ~35 s is the CAD sweep).
- Not in M4: slot rails, hooks and short-holder rail extension (M5/M6). Peg end flanges (later).

## M5 — Pegboard hooks and joint (2026-11-10, software part; print test pending)

- `cad/hooks.py`.
  - **Hook:** a side profile (y-z) extruded 4.2 mm wide, printed lying on the profile.
  - **Arc pegs.** Both pegs are concentric arcs around one centre C (16 mm above the upper hole, mid-board), so the hook mounts and comes off by a single rotation about C: each arc slides along itself through its hole.
    - Everything else on the hook is below C, so it swings away from the board.
    - Gravity and the holder's moment act against removal.
    - The upper arc rises behind the board, so straight pull-out is blocked.
    - First attempt was a right-angle J tip. Rejected: a square peg in a round hole has only 2·√(r² − (w/2)²) = 4.76 mm of height at its side faces, and an L-bend cannot turn through a 4.76 × 4.76 mm tunnel. A motion search found no path.
  - **Sizing:** the arc bands are solved to fill that effective slot minus `peg_clearance` along the whole board thickness, centred on each hole.
  - **Joint (profile-only, so no x-variation is needed in the hook).** Above the upper peg the spine continues only as a front *tab* (3 mm), leaving a gap to the board. The holder's rail channel (open at the bottom) slides down over spine and tab, and the holder's *lip* (2.25 mm) drops behind the tab. The holder rests on the tab top; pulling away from the board catches the lip on the tab; it comes off only by lifting ~8 mm. The holder's back rests on the board and the channel is 5.75 mm deep (`standoff`).
  - `rail(x, y)` returns the boss (to add) and channels (to cut) in the holder's mount frame. `hook_x_positions(width)` puts as many hooks on the 1" grid as fit, centred, minimum 1. `PegboardConfig` / `JointConfig` are frozen dataclasses; `hook_solid` is cached per config.
  - `removal_check`, `pull_out_blocked`: 2D checks against a board with effective-height slots.
  - `overhang_report` now reports the bridge span as the narrower extent of a face (a channel ceiling 30 × 4.7 mm bridges 4.7 mm).
- **Verified in software** (tests):
  - mounting rotation is collision-free and clears the board at ~46°, in 2D for 1/8", 3/16" and 1/4" boards and in 3D with real round holes;
  - straight pull-out is blocked;
  - hook and rail have no interference at rest; 0.25 mm play, then capture when pulled out or pushed sideways; free once lifted past the tab;
  - all parts are valid and watertight; hooks have no overhangs; the rail/coupon only has 4.7 mm bridges.
- `scripts/demo_hooks.py --out data/coupon` writes the hook, the coupon block (3 rails, fit 0.15/0.25/0.35 = 1/2/3 dimples), 3 hooks (peg clearance 0.15/0.25/0.35 = 1/2/3 dimples), a combined plate STL and `mounting.png`.
- Tests: 152 passing.

### Human gate — print test

1. Print `data/coupon/coupon_plate.stl` (or the individual STLs) on the P1S: PLA or PETG, 0.2 mm layers, hooks exactly as exported (lying on their side), 4+ walls, no supports.
2. Hooks: mount each in the board as shown in `mounting.png`. Pick the one with the least play that still goes in and out without force. Its peg clearance becomes `JointConfig.peg_clearance`.
3. Rails: with one good hook mounted, slide each rail of the block down onto it. Pick the smallest fit that slides freely and seats fully. It becomes `JointConfig.fit`.
4. Also report: does the lip catch when pulling the block straight away from the board? Does anything feel weak?
- Follow-up (2026-11-10): the board hangs only 12 mm in front of the wall. The hook reaches 8.0 mm behind the board's back face (7.95–8.05 for 1/8"–1/4" boards), and the mounting rotation never goes deeper, since it slides the arcs forward along themselves. Now enforced: `JointConfig.max_behind = 10` (geometry raises beyond it) and a test covering rest and mounting with the board model's wall at 12 mm. Coupon geometry unchanged.

## M6 (core) — Assembly and export (2026-11-10)

Built ahead of M7 because the M7 done criterion (upload → 3MF) needs it. Not done yet: the Bambu Studio check (see below).

- `cad/assemble.py`: `assemble(holder, pegboard, joint)`.
  - The back of the holder is filled down to the board over the whole footprint (5.75 mm = `standoff`), so it prints flat on its back. Leaving gaps between the rail bosses would have left the block overhanging.
  - Rails go on the 1" grid (`hook_x_positions`), centred vertically on the footprint.
  - Channels run out of the holder's bottom edge, so it slides onto hooks from above (tested by lowering it from 40 mm).
  - Rails longer than the block stick out with their own roof.
  - Returns the holder (mount frame = print orientation), hooks in place, one hook in print orientation, and hook positions.
- `cad/export.py`:
  - `print_parts` (holder + N hooks, or holder only); `arrange` (shelf packing on a 256 × 256 mm plate, raises `PlateError`).
  - `write_3mf`: plain multi-object 3MF via build123d `Mesher`, one object per part.
  - `write_stl_zip`: `holder.stl` + `hook_xN.stl`.
  - `write_preview`: binary glTF of the assembled state in the mount frame (y up, like three.js), holder and hooks as separate coloured nodes.
- `scripts/demo_pipeline.py <photo>`: photo → 3MF/zip/glb, about 12 s vision + 5 s CAD on the MacBook.
- Open:
  - Check that the 3MF opens in Bambu Studio as separate, correctly oriented objects and slices without supports (human check).
  - Hook count follows the spec ("as many as fit"): an 87 mm wide holder gets 4 hooks, which may be more than wanted. A max-hooks setting is easy to add if so.

## M7 — Backend API (2026-11-10)

- `db.py`: stdlib sqlite3, one `projects` table (`step`, `status`, `error`, JSON columns `photo`/`paper`/`trace`/`mount`/`model`, timestamps), schema created on startup. Jobs left running by a restart are marked failed.
- `api/auth.py`:
  - `FLOGBOARD_PASSWORD` is required (the app refuses to start without it) and compared in constant time.
  - Session cookie: signed (itsdangerous, random secret in `data/secret.key`, mode 0600), HTTP-only, SameSite=Lax, 7 days, `Secure` via `FLOGBOARD_SECURE_COOKIE=1`. The signing salt includes a password hash, so changing the password logs everyone out.
  - 10 failed logins per 10 min per client → 429.
  - Middleware: everything under `/api` except `/api/login` and `/api/health` → 401 without a valid cookie.
- `api/projects.py` (service) and `api/routes_projects.py` (routes).
  - Files live in `data/projects/<id>/`. Project ids are checked against `^[0-9a-f]{12}$` and file names against a whitelist (no path traversal).
  - Upload hardening: streamed size limit (413), Pillow verify plus a format whitelist JPEG/MPO/PNG/WebP/HEIF (415), 50 MP limit. The photo is stored upright (EXIF) as `photo.jpg` with a thumbnail.
  - Jobs: analysis in a 1-worker pool (memory-heavy model), CAD in a 2-worker pool. State goes to the DB and the UI polls `GET /api/projects/{id}`.
  - Paper not found → `status=error` with guessed corners, so the user can fix them and `POST /analyze {corners}`.
  - Going back invalidates later results: changing the trace or the mount deletes generated files, and the response says `"invalidated": ["model"]`.
  - The model loads once, in a background thread at startup; `/api/health` reports `model_ready`.
- Endpoints (all `/api/...`):
  - `login`, `logout`, `session`, `health`
  - `GET/POST projects`, `GET/PATCH/DELETE projects/{id}`
  - `POST projects/{id}/photo`, `POST projects/{id}/analyze`, `GET projects/{id}/files/{photo.jpg|thumb.jpg|rectified.jpg|alpha.png}`
  - `GET/PUT projects/{id}/trace`, `POST projects/{id}/trace/reset`; PUT takes `offset_mm`, `tolerance_mm` and an optional edited `polygon`, which is repaired server-side
  - `GET projects/{id}/export.svg|export.png`
  - `PUT projects/{id}/mount`; validated pocket/shapes params with spec ranges (depth 1–50, …)
  - `POST projects/{id}/generate`, `GET projects/{id}/download/{3mf|zip}`, `GET projects/{id}/preview.glb`
  - `GET hook.stl?hole_d&board_t&pitch`: standalone hook, cached per pegboard config
- Run: `FLOGBOARD_PASSWORD=… uvicorn --factory flogboard.api.app:create_app`. Smoke-tested live: health, 401 without login, login, model ready ~4 s after start.
- Tests (`tests/test_api.py`, `tests/test_assemble.py`):
  - auth: 401s, cookie flags, forged cookie, cookie from another password, rate limit, no password → refuse to start;
  - CRUD and path traversal;
  - full pocket flow: upload, analysis, trace edits including repair, exports, mount, generate, 3MF with 1 + N objects, zip, glb, invalidation;
  - shapes mode without hooks; validation errors; non-image, GIF, oversize and HEIC-with-rotation uploads; paper not found → manual corners; hook download;
  - **real-model end-to-end upload → 3MF (slow, 25 s).**
  - Fast API tests use a fake segmenter that returns the fixture outline.
- Tests total: 178 passing (~2 min).
- Follow-up (2026-11-10): **max hooks** setting. `hook_x_positions(..., max_hooks=2)` and `assemble(..., max_hooks)`, API `mount.max_hooks` (1–8, default 2). Hooks stay 1" apart and centred; the width still caps the count. The default of 2 follows the spec's "two when width allows"; before this, an 87 mm holder got 4 hooks.

## M8 — Frontend shell (2026-11-10)

- `frontend/`: Vite 8 + Vue 3.5 + vue-router 5, plain CSS with tokens (light and dark mode via `prefers-color-scheme`), no UI framework. Production bundle is 108 kB JS (41 kB gzip).
  - Hash routing (`#/projects/<id>`), so FastAPI's static mount needs no SPA fallback.
  - Dev: Vite on :5173 proxies `/api` to uvicorn on :8000. Prod: `npm run build`, and `create_app` mounts `frontend/dist` at `/` when it exists.
  - `src/api.js`: fetch wrapper (same-origin cookie). Any 401 sends you to the login page with `?next=`.
  - Login page.
  - Home: grid of project cards (thumbnail, name, status, last step, relative time, delete with confirm) and a new-project card (optional name + choose or drop a photo → create + upload → open wizard; HEIC accepted).
  - Wizard (`ProjectView`): editable name; a step bar (Photo · Trace · Mount · Download) enabled by what exists; Back/Next; the step is saved to the server (PATCH), so a project reopens where it was left. Polls every 1.5 s while analysing or generating. A toast says when later results were discarded.
  - Steps:
    - Photo: photo with the detected paper quad, analysis progress and errors, replace / retry.
    - Trace: read-only preview of the outline over the straightened sheet, plus SVG/PNG export.
    - Mount: placeholder (M10).
    - Download: links once a model exists.
- `.claude/launch.json`: `api` (uvicorn, dev password `dev`) and `web` (Vite) for the in-app browser preview.
- **Verified in the browser:**
  - login (wrong/right), then upload of a fixture photo through the real file-input handler;
  - real-model analysis → wizard moves to Trace with the outline overlaid;
  - Next → Mount, full page reload → reopens at Mount; home after reload lists the project card with thumbnail and status;
  - rename persists; phone width (375 px, light mode) has no horizontal scroll;
  - FastAPI-served production build: a deep link redirects to login with `next`.
  - Console: only the expected 401 from the session check before login.
- Not covered by automated tests (no JS test runner yet); the API it uses is covered by `tests/test_api.py`.

## M9 — Trace editor (2026-11-10)

- **Plain SVG instead of Konva** (deviation from the plan): a few hundred handles render and drag fine, coordinates stay in sheet mm, and no extra dependency. Shared `components/ZoomStage.vue`: wheel/trackpad-pinch zoom about the cursor, drag to pan, two-finger pinch on touch, −/%/+ buttons (% = fit). Slot props `px` (units per screen pixel, keeps handles a constant size) and `toSvg(event)`.
- `steps/StepTrace.vue`:
  - drag points; double-click the outline to insert a point on the nearest segment; select + Delete/Backspace (or the button) to delete; deleting a hole's third-last point removes the hole; "Remove hole" button;
  - grow/shrink slider (−5…+5 mm, live value) and simplify slider (0–3 mm), debounced 250 ms; both re-derive from the traced original on the server, so they replace hand edits (a note says so when the outline is edited);
  - undo (⌘Z / Ctrl+Z, 100 steps, in memory) covering point edits, sliders and reset; Reset back to the outline as traced;
  - the traced original is shown dashed (toggle); SVG/PNG export links.
  - Every edit is PUT immediately (saves are serialised); the server repairs invalid outlines and the editor takes its result.
- `steps/StepPhoto.vue`: "Fix paper corners" mode with four draggable corner handles on the zoomable photo → `POST /analyze {corners}` re-rectifies and re-traces. Opens automatically when the paper was not found. The submitted corners stay visible while it re-analyses.
- **Verified in the browser** (Vite dev, real backend):
  - zoom, drag a point, insert by double-click, delete by key; after a full reload the outline is unchanged and `edited` is true;
  - exported SVG (`frame=sheet`) has the same 94 points as the saved outline (max deviation 0.0006 mm, rounding);
  - three slider steps produce one save (offset 1.5 mm); Undo restores the hand-edited outline;
  - corner fix: moved the top-left corner, re-analysis with the real model used exactly those corners and re-traced;
  - phone width: no horizontal scroll.
- Not checked: the paper-not-found auto-open path in the browser (API side covered by `test_api.py`); touch pinch on a real phone.

## M10 — Mount designer and download (2026-11-10)

- **Backend:** `cad/layout.py`:
  - `mount_layout(mount, silhouette)` is a pure-shapely 2D preview (no OpenCascade; a few ms). It returns the following in photo-frame mm:
    - holder + rail outline, footprint, rails, pocket opening;
    - two rows of pegboard holes on the hooks' grid, flagged as used or not;
    - origin, size W × H × D (D = standoff + floor + depth [+ drop + lip]), hook count;
    - warnings: the selection misses the tool, or the tool fills the whole selection.
  - Also contains the shared mount-dict → CAD-input helpers (`selection_from`, `shapes_from`, `pocket_params`, `shapes_params`, `from_mount_frame`). `_generate` now uses them.
  - `assemble.hook_layout()` and `hooks.rail_outline()` were factored out so the preview and the CAD use the same placement.
  - `POST /api/projects/{id}/mount/layout` (body = `MountIn`) has no side effects.
  - Tests: `tests/test_layout.py` checks that the layout's used holes are exactly the assembled hooks' upper and lower holes at 30° rotation, and that the sizes match the CAD bounding box. There is also an API test. 185 tests pass.
- **`StepMount.vue`:**
  - Pocket / Pegs mode switch.
  - Pocket mode: rectangle or circle with corner radius; drag to move; corner/rim handles resize symmetrically about the centre.
  - Pegs mode: "+ Circle" / "+ Rectangle" then drag on the photo to draw (rectangles align with the mount's up direction). Select, move, resize, turn (rectangles), Delete. The outline is dimmed or hidden.
  - "Up on the pegboard" arrow with a drag handle (1° steps, snaps to 15°), ±90° buttons and a slider.
  - Settings:
    - depth / peg length 1–50 mm;
    - floor / back plate; clearance;
    - recess + drop;
    - hooks in download; max hooks;
    - pegboard (collapsed).
  - Live server layout overlay (debounced 120 ms, dimmed while stale), size, hook count and warnings. Warnings block Generate.
  - Settings are saved debounced (700 ms), only on change, so opening the step doesn't discard an existing model. Controls are locked while generating.
- **`StepDownload.vue` + `components/ModelPreview.vue`:**
  - three.js 0.180, lazy-loaded (614 kB chunk; main bundle stays 142 kB).
  - GLB from build123d is in metres with OCC's Z-up→Y-up root rotation; both are undone so the scene is in the mount frame.
  - Shows a pegboard slab with holes on the hooks' grid, a board toggle, 3D/Front/Side views and orbit controls.
  - Also: sizes, volume, hook note, 3MF and STL zip links, and how to hang it.
- **Verified in the browser** (dev server, real backend):
  - live layout and rotation handle; pegs mode: drew a circle and a rectangle, the back plate updated;
  - generated in pegs mode → Download with 3D preview; side view shows the holder standing off the board;
  - opened Mount again without changes (model kept), then switched to pocket and set depth 6 → toast "Later results were discarded…", model gone;
  - regenerated: 87.6 × 70 × 13.8 mm, exactly the live layout's prediction;
  - 3MF download 200, a valid zip (67 kB);
  - phone width: no horizontal scroll on Mount and Download; no console errors.
- Not checked: opening the 3MF in Bambu Studio (human); touch gestures on a real phone.
- Follow-up (2026-11-10): removed the chamfer on the pocket block's back edge. In the assembly the block sits on the rail base, so that chamfer left a 0.6 mm groove around the holder at the seam. Only the front edge is chamfered now; `test_no_groove_between_base_and_block` checks the section just above the seam is the full footprint.
- Follow-up (2026-11-10), UI feedback:
  - The last step shows **Done** (back to the project list) instead of a disabled Next.
  - Mount overlay colours are now distinct, with a legend under the photo:
    - tool outline magenta;
    - your selection / pegs orange;
    - holder blue;
    - pocket dark;
    - hook slots (rails) purple;
    - holes the hooks use green; other holes grey.
  - **Movable hook grid:**
    - New mount setting `hook_offset` [dx, dy] (mm, mount frame, y up), relative to the default (centred sideways, rails centred vertically). It is passed through `hook_layout` / `assemble` / `_generate`.
    - Drag the purple slots or green holes on the photo (0.5 mm steps; the overlay shifts locally until the server layout catches up). There are also Top / Middle / Bottom presets (from the layout's `hook_presets`: rails flush with the holder's top / centred / flush with its bottom) and a ↔ Centre button.
    - The layout warns, and Generate is blocked, when a rail is less than half on the holder.
  - Tests: presets match the assembled hook positions and keep the outline height; too-far warning; API validation. 189 pass. Verified in the browser: drag, Top + Centre, generate (upper hole moved up 24.6 mm, same outer size), Done → project list.

## M11 — Deployment (2026-11-10)

- **Files:**
  - `Dockerfile` (multi-stage):
    - `node:22` builds the frontend;
    - the app runs on `nvidia/cuda:13.0.2-cudnn-runtime-ubuntu24.04` (Python 3.12 venv), as uid 1000 with a healthcheck;
    - the dependencies come from `pyproject.toml` with `onnxruntime-gpu` swapped in for `onnxruntime`, and versions are pinned to the Mac env in `docker/constraints.txt`.
  - `docker-compose.yml`:
    - GPU reservation;
    - `./data:/data` and a named `models` volume for the weights;
    - the password from `.env` (required);
    - port `${FLOGBOARD_PORT:-8420}`.
  - `.dockerignore`.
  - README "Deployment" section.
- **CUDA version:** `onnxruntime-gpu` 1.31 is built for **CUDA 13** (`libcublasLt.so.13`). On a CUDA 12.8 base, ONNX Runtime silently fell back to the CPU.
  - `/api/health` now reports the active `providers`.
  - With `FLOGBOARD_DEVICE=cuda` (the image default), a CPU fallback is shown as `model_error` and logged.
- **CUDA provider options:** `arena_extend_strategy=kSameAsRequested` and `cudnn_conv_algo_search=HEURISTIC` brought analysis from 1.8 s to 1.3 s.
  - GPU memory stays at ~6.4 GB; that is what BiRefNet-lite needs. With `FLOGBOARD_GPU_MEM_MB` caps of 2, 3 and 5 GB, inference runs out of memory, so the cap is optional and off by default (documented).
- **Verified on flobuntu** (Ubuntu 24.04, Docker 29.5, driver 595, **RTX 2080 Ti 11 GB**, not the TITAN RTX the plan mentions):
  - `docker compose up -d --build`: the image is 6.6 GB; the weights download once into the volume and are kept across restarts;
  - health is `healthy` with providers `[CUDA, CPU]`;
  - API end to end:
    - login; 401 without the cookie;
    - upload → analysis in 1.3 s (10–20 s on the Mac CPU);
    - mount → generate in 2.2 s → a 3MF zip with a model;
  - `/` serves the frontend, also from the Mac at `http://flobuntu:8420/`; `data/` files are owned by uid 1000.
  - The test project was deleted afterwards.
  - The deployment lives in `~/dev/flogboard` on flobuntu; its `.env` holds a random password (mode 600).
- Not done: HTTPS / reverse proxy (set `FLOGBOARD_SECURE_COOKIE=1` behind one).
- Follow-up (2026-11-11), **coupon v2**:
  - First print: every option was too loose. Even 0.15 mm peg clearance wobbled in the holes, and the 0.15–0.35 mm rail fits were far too wide.
  - New `COUPON_FITS` = 0.10 / 0.06 / 0.03 / 0.00 / −0.03 mm (5 rails).
  - New `COUPON_PEG_CLEARANCES` = 0.10 … −0.50 mm in 0.1 steps (7 hooks). Negative means the peg's corners reach past a nominal 6.35 mm hole: −0.50 is snug in a 7.13 mm hole, which covers 0.28" holes.
  - `demo_hooks.py` writes `coupon.txt` mapping dimple counts to values. The plate is 167 × 71 mm.
  - `JointConfig` defaults (0.2 / 0.25) are unchanged until the v2 results are in.
- Follow-up (2026-11-11), **coupon v2 results → new defaults**:
  - Board holes measure ~6.63 mm. Hook 6 (−0.40) snug with some friction, hook 5 (−0.30) good but wobbles in some holes → `peg_clearance = −0.35`.
  - Rail 4 (0.00) grips the sides right but the lip would not go in; rail 3 (0.03) lip fine but stiff. The lip is the holder's first layers (it prints on its back), so the z clearance needs more than x.
  - `JointConfig.fit` is now sideways only (0.0). New `depth_fit` (0.08) sets the channel depth (standoff) and the lip-to-tab gap. The coupon still varies both together, as printed.
  - Kinematic mounting tests use a loose config (peg clearance +0.05): the default is a slight press fit by design.
