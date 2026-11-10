# FlogBoard — Implementation Plan

Derived from [00-overview.md](00-overview.md) plus clarifications from 2026-11-10. No code exists yet.

## 1. Decisions

### Clarified by Florian

| Topic | Decision |
|---|---|
| Holder orientation | Block lies parallel to the pegboard. Tool sits in a silhouette-shaped **pocket with a printed floor** (never touches the board). |
| Drop-in recess | Optional, **off by default**. Tool is inserted from the front, then slides down a few mm behind a retaining lip. |
| Mount system | Own parametric design, same idea as the Printables model. **One standard hook**, generated once per pegboard config: a vertical double hook spanning two rows (two pegs, 1" apart), printed flat on its side. The holder's back has one or more vertical slots; the holder slides down onto the hooks and is held by gravity. Not dimensionally compatible with the Printables parts. |
| Vertical footprint | Every mount uses exactly **two pegboard rows**. Wider mounts get more hooks side by side (1" multiples), never more rows. Mounts are meant to be small and hold the tool at a few points. |
| Holder modes | **Pocket mode**: selection extruded, silhouette left as a pocket. **Shapes mode**: silhouette discarded; user draws circles and rectangles on the photo, which are extruded as pegs from a thin back plate (e.g. two cylinders through scissor finger holes). |
| Pegboard | Configurable. Defaults: 1/4" (6.35 mm) holes, 3/16" (4.76 mm) board, 1" (25.4 mm) pitch. |
| Tools per photo | One. Largest foreground object on the paper wins. |

### Chosen by the planner (change if you disagree)

| Topic | Choice | Why |
|---|---|---|
| Segmentation | BiRefNet (`birefnet-general-lite`) through `rembg`; `isnet-general-use` as low-memory fallback; model name is a config value | Best free edge quality; rembg gives one API over ONNX Runtime for CPU, CoreML and CUDA. SAM is prompt-driven and not built for automatic foreground extraction. |
| Paper detection | Classical OpenCV (bright quad → `approxPolyDP` → homography), manual corner correction in UI | No model needed; the user can always fix corners. |
| 2D geometry | `shapely` + `opencv` | Offsetting, simplification, booleans, validity checks. |
| CAD kernel | `build123d` (pure pip install, OpenCascade based) | Python-native, exports STL and 3MF, no external CAD binary. OpenSCAD only as a fallback if a boolean proves unreliable. |
| Frontend | Vue 3 + Vite, Konva for 2D editing, three.js for the 3D preview | Multi-step wizard with canvas editing justifies a framework. |
| DB | stdlib `sqlite3`, one `projects` table, per-step state as JSON columns, schema created on startup | Matches "no ORM, no migrations". |
| Files | `data/projects/<id>/` (original, rectified image, mask, exports) | Keeps SQLite small. |
| Auth | Single password from `FLOGBOARD_PASSWORD`, signed HTTP-only cookie, 7 days, constant-time compare, login rate limit | Matches the spec. |
| Output | Generic multi-object 3MF (each part pre-oriented for printing) and a ZIP of STLs | Bambu Studio opens generic 3MF; avoids its undocumented project format. |

### Confirmed details

1. **Recess** (opt-in): the pocket cavity is the silhouette swept downward by `d` mm (default 3, adjustable). The front lip only has the un-shifted silhouette opening. The tool goes in high, drops `d`, and the lip holds its lower edge. The lip underside gets a 45° chamfer so it prints without supports.
2. **Height slider (1–50 mm) = pocket depth** (peg length in shapes mode). Floor thickness is a separate adjustable setting, default **2 mm**. Total block thickness = floor + pocket depth (+ lip).
3. **Clearance**: adjustable, default 0.5 mm outward offset of the silhouette for the pocket. In shapes mode the pegs are drawn at the size the user wants; no automatic offset.
4. All four paper corners are in the photo. If the tool extends past the paper, only the part on the paper is traced; the contour is clipped along the paper edge.
5. Where the tool crosses the edge of the selected rectangle/circle, the pocket is simply open at that edge.
6. Node.js is used on the Mac for frontend development.

### Open design points (settled in M5 by test print)

- **Slot geometry**: dovetail or T-profile, open at the bottom of the holder and closed at the top, so the holder rests on the hook.
- **Shapes-mode back plate**: auto-generated rounded hull around the drawn shapes, at floor thickness, extended where needed to carry the slots.

### Known risks

- **Parallax**: thick tools photographed from close range produce oversized silhouettes. Mitigation: UI hint to shoot from far and straight above, plus the shrink control.
- **Hook joint tolerances** cannot be validated in software. M5 contains a physical test print and is a human gate.
- **Back-face slots** on a part printed back-down are bridged overhangs, and a 2 mm floor is too thin to hold a slot. The slot therefore lives in a local rail/boss on the back, which also sets the stand-off from the board.
- **Small holders** shorter than the hook (about 35 mm) still need enough slot engagement. The rail is extended above or below the block to a minimum length.
- **Leverage**: with only two rows, a deep (50 mm) holder with a heavy tool puts a real moment on the hooks. Mitigation: two or more hooks whenever width allows, and a UI warning for deep, narrow mounts.

## 2. Repository layout

```
flogboard/
  backend/flogboard/
    vision/      paper.py, segment.py, contour.py
    cad/         holder.py, hooks.py, assemble.py, export.py
    api/         app.py, auth.py, projects.py, routes_*.py
    db.py, config.py
  frontend/      Vue 3 + Vite app
  scripts/       standalone demos (one per component)
  tests/         pytest, with fixture photos in tests/data/
  data/          runtime storage (gitignored)
  docker/        Dockerfile, compose file
  specs/
```

## 3. Milestones

Each milestone is one agent session. It ends with passing tests, a runnable demo script and a short note appended to `specs/progress.md`. Milestones M1–M6 have no web dependencies; M7–M10 build the app on top of them.

### M0 — Scaffold
- `git init`, `.gitignore`, `environment.yml` (conda env `flogboard`, Python 3.12), `pyproject.toml`, pytest, ruff.
- Empty package layout as above, `README.md` with setup commands.
- **Done when**: `conda env create` works on macOS arm64 and `pytest` runs (zero tests is fine).

### M1 — Paper detection and rectification
- `vision/paper.py`: find the letter sheet's four corners, order them, detect portrait/landscape, warp to a fixed scale (10 px/mm).
- Returns corners plus a confidence value; accepts user-supplied corners to re-warp.
- `scripts/demo_paper.py <image>`: shows detected quad and rectified image.
- **Needs from Florian**: 5–10 real phone photos in `tests/data/` (varied lighting, backgrounds, tools).
- **Done when**: corners are within 2 mm on all fixture photos, and a ruler in a test photo measures correctly within 1%.

### M2 — Segmentation to silhouette
- `vision/segment.py`: rembg session wrapper (model from config, lazy load, device auto-select), runs on the rectified image, returns a binary mask restricted to the paper area.
- A tool that extends past the sheet is traced only where it lies on the paper; the contour is closed along the paper edge.
- `vision/contour.py`: largest component, hole handling, smoothing, simplification to an editable polygon (target 50–300 points) in mm coordinates.
- `scripts/demo_segment.py <image>`: shows mask and contour overlay, prints timing and peak memory.
- **Done when**: clean silhouettes on all fixtures, under 30 s and under 4 GB RAM on the MacBook. Record model comparison (lite vs. isnet) in `progress.md`.

### M3 — Contour operations and 2D export
- Offset (shrink/enlarge), reset, point move/insert/delete, validity repair, rotation.
- Export to SVG (true mm units) and black-and-white PNG (tool only).
- `scripts/demo_contour.py`: offsets a contour and writes SVG and PNG.
- **Done when**: unit tests cover offset round trips, self-intersection repair and SVG dimensions.

### M4 — Holder block CAD
- `cad/holder.py`: inputs are the silhouette (mm), selection shape (rectangle or circle), rotation, pocket depth, floor thickness, clearance, recess on/off and recess drop `d`.
- Produces block = selection extruded, minus pocket; with recess enabled, swept cavity plus chamfered front lip (assumption 1).
- **Shapes mode**: inputs are a list of circles and rectangles (mm) and a peg length; output is the auto-generated back plate with the shapes extruded as pegs. Optional small end flange on pegs is a later nicety, not v1.
- Optional small fillets/chamfers on outer edges.
- `scripts/demo_holder.py`: writes an STL from a saved contour (pocket mode) or a shapes JSON (shapes mode) and opens a viewer.
- **Done when**: output is a single watertight solid for all fixtures, both modes, both selection shapes, recess on and off; no overhang steeper than 45° when printed back-down except bridges under 10 mm (checked by a test that inspects face normals).

### M5 — Pegboard hooks and joint (human gate)
- `cad/hooks.py`: one parametric double hook (hole diameter, board thickness, pitch, tolerance): two pegs 1" apart on a vertical spine, the **upper peg curved upward** behind the board and the lower peg straight for stability, with a slide profile along the spine. Printed flat on its side. Identical for every project, so it is cached per pegboard config and can be downloaded on its own.
- Matching slot rail for the holder back: open at the bottom, closed at the top, gravity-held.
- Layout rule: always two rows. Slots sit on the 1" grid horizontally; count = as many as fit the holder width (minimum one, two when width allows); rail extended for short holders.
- `scripts/demo_hooks.py`: writes a **test coupon** (small block with slots, hooks in three tolerance steps).
- **Human gate**: Florian prints the coupon on the P1S, reports which tolerance fits. That value becomes the default.
- **Done when**: coupon fits the real pegboard and the joint holds by hand.

### M6 — Assembly and export
- `cad/assemble.py`: add slot rails to the holder (either mode) and place the required number of hooks.
- `cad/export.py`: multi-object 3MF (holder plus N copies of the hook, or holder only if the user already has hooks) with each part in print orientation and arranged on a 256 × 256 mm plate; ZIP of separate STLs; a preview mesh (binary STL or GLB) of the assembled state.
- `scripts/demo_pipeline.py <image>`: photo in, 3MF out, no UI.
- **Done when**: the 3MF opens in Bambu Studio with correctly oriented, separate objects and slices without supports for the fixtures.

### M7 — Backend API
- `db.py`: `projects` table (id, name, status, current step, JSON state per step, timestamps).
- Auth middleware and `/api/login`, `/api/logout`.
- Endpoints: list/create/delete project, upload image, run analysis (background task with status polling), get/put trace state, export SVG/PNG, put mount parameters, generate model, download 3MF/ZIP, fetch preview mesh.
- Segmentation model loaded once at startup; CAD generation runs in a worker thread.
- Upload hardening: size limit, image-type check, EXIF rotation handling, HEIC support.
- **Done when**: API tests drive a full project from upload to 3MF with a fixture photo; unauthenticated requests get 401.

### M8 — Frontend shell
- Vite + Vue 3 app, served by FastAPI in production and by the Vite dev server (with proxy) in development.
- Login page, home page with project cards (thumbnail, status, resume, delete), new-project upload, wizard frame with back/next and step persistence.
- **Done when**: a project can be created, appears on the home page after reload, and can be reopened at its last step.

### M9 — Trace editor
- Rectified photo with contour overlay on a Konva stage, zoom and pan.
- Drag contour points, add/delete points, shrink/enlarge with live value in mm, reset to original.
- "Fix paper corners" mode on the original photo; changing corners re-runs rectification and segmentation.
- SVG and PNG export buttons.
- **Done when**: every edit survives a reload, and exported SVG matches the edited contour.

### M10 — Mount designer and download
- Mode switch: **pocket** or **shapes**.
- Pocket mode: draw, move and resize one rectangle or circle over the silhouette.
- Shapes mode: silhouette hidden or dimmed; draw, move, resize and delete any number of circles and rectangles on the photo; back plate outline previewed live.
- Both modes: rotate by ±90° and freely; two-row pegboard hole overlay showing where the hooks land.
- Controls: depth slider (1–50 mm), floor thickness (default 2 mm), clearance (default 0.5 mm), recess toggle (default off) and drop, "include hooks in download" toggle, pegboard settings (collapsed by default).
- "Generate" calls the backend, then a three.js preview shows holder and hooks assembled; download buttons for 3MF and STL ZIP.
- Going back to any earlier step invalidates later results and says so.
- **Done when**: the full flow from photo to downloaded 3MF works in the browser on the Mac, including going back and regenerating.

### M11 — Deployment
- Dockerfile (CUDA runtime base, `onnxruntime-gpu`, built frontend), compose file with GPU reservation, `data/` volume, password via env.
- Model weights cached in a volume; health endpoint.
- **Done when**: `docker compose up` on the Linux box serves the app and segmentation runs on the TITAN RTX.

## 4. Order and dependencies

```
M0 → M1 → M2 → M3 ─┬→ M4 → M5* → M6 ─┐
                   └→ M7 (vision endpoints first) → M8 → M9 → M10 → M11
```

`*` M5 blocks on a physical test print. M7–M9 can proceed in parallel with M4–M6; M10 needs M6.

## 5. Out of scope for v1

Multi-user accounts, several tools per photo, mounts taller than two pegboard rows, non-letter paper, Bambu-specific project 3MF, automatic tool-thickness estimation.
