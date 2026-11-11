import io
import json
import zipfile
from pathlib import Path

import build123d as bd
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from flogboard.api.app import create_app
from flogboard.config import Settings
from flogboard.vision.contour import Silhouette
from flogboard.vision.export2d import to_mask
from flogboard.vision.segment import Segmentation, weights_cached

DATA = Path(__file__).parent / "data"
PHOTO = DATA / "20261110_130222.jpg"  # scissors
OUTLINE = DATA / "outlines" / "20261110_130222.json"
PASSWORD = "correct horse"


class FakeSegmenter:
    """Returns the stored fixture outline as the 'model output' (the vision pipeline has its own tests)."""

    model_name = "fake"

    def __init__(self, outline: Path = OUTLINE):
        self.sil = Silhouette.from_dict(json.loads(outline.read_text()))

    @property
    def session(self):
        return self

    def segment(self, image, refine=True):
        mask = to_mask(self.sil, 10.0, frame="sheet")
        assert mask.shape == image.shape[:2]
        return Segmentation(mask.astype(np.float32), {"pass1": 0.0})


def make_client(tmp_path, segmenter=None, **settings) -> TestClient:
    s = Settings(data_dir=tmp_path, password=PASSWORD, **settings)
    app = create_app(s, segmenter=segmenter or FakeSegmenter(), warm_model=segmenter is not None)
    return TestClient(app)


@pytest.fixture
def client(tmp_path):
    with make_client(tmp_path) as c:
        c.post("/api/login", json={"password": PASSWORD}).raise_for_status()
        yield c


def wait(client, pid):
    client.app.state.service.wait(pid, timeout=600)
    return client.get(f"/api/projects/{pid}").json()


def new_project(client, photo: Path | bytes = PHOTO, name="Scissors"):
    pid = client.post("/api/projects", json={"name": name}).json()["id"]
    data = photo if isinstance(photo, bytes) else photo.read_bytes()
    r = client.post(f"/api/projects/{pid}/photo", files={"file": ("photo.jpg", data, "image/jpeg")})
    assert r.status_code == 202, r.text
    return pid, wait(client, pid)


POCKET_MOUNT = {
    "mode": "pocket",
    "selection": {"kind": "rect", "cx": 107.5, "cy": 82, "w": 87, "h": 70},
    "depth": 8,
    "recess": False,
}


# ---------------------------------------------------------------------------- auth


def test_requires_login(tmp_path):
    with make_client(tmp_path) as c:
        assert c.get("/api/health").status_code == 200
        for method, url in [("get", "/api/projects"), ("post", "/api/projects"), ("get", "/api/hook.stl")]:
            assert getattr(c, method)(url).status_code == 401
        assert c.post("/api/login", json={"password": "nope"}).status_code == 401
        r = c.post("/api/login", json={"password": PASSWORD})
        assert r.status_code == 200
        cookie = r.headers["set-cookie"].lower()
        assert "httponly" in cookie and "samesite=lax" in cookie and "max-age=604800" in cookie
        assert c.get("/api/projects").status_code == 200
        c.post("/api/logout")
        assert c.get("/api/projects").status_code == 401


def test_tampered_or_foreign_cookie_rejected(tmp_path):
    with make_client(tmp_path) as c:
        c.cookies.set("flogboard_session", "eyJ2IjoxfQ.forged.signature")
        assert c.get("/api/projects").status_code == 401
    # A cookie signed for another password (another deployment / old password) is rejected too.
    with make_client(tmp_path) as a:
        a.post("/api/login", json={"password": PASSWORD})
        token = a.cookies.get("flogboard_session")
    s = Settings(data_dir=tmp_path, password="new password")
    with TestClient(create_app(s, segmenter=FakeSegmenter(), warm_model=False)) as b:
        b.cookies.set("flogboard_session", token)
        assert b.get("/api/projects").status_code == 401


def test_login_rate_limit(tmp_path):
    with make_client(tmp_path) as c:
        for _ in range(10):
            assert c.post("/api/login", json={"password": "x"}).status_code == 401
        assert c.post("/api/login", json={"password": PASSWORD}).status_code == 429


def test_refuses_to_start_without_password(tmp_path):
    with pytest.raises(RuntimeError, match="FLOGBOARD_PASSWORD"):
        create_app(Settings(data_dir=tmp_path, password=None), segmenter=FakeSegmenter())


# ---------------------------------------------------------------------------- projects


def test_project_crud(client):
    p = client.post("/api/projects", json={"name": "Calipers"}).json()
    assert p["status"] == "new" and p["step"] == "upload"
    assert [x["id"] for x in client.get("/api/projects").json()] == [p["id"]]
    assert (
        client.patch(f"/api/projects/{p['id']}", json={"name": "Calipers 2", "step": "trace"}).json()["name"]
        == "Calipers 2"
    )
    assert client.get(f"/api/projects/{p['id']}").json()["step"] == "trace"
    assert client.delete(f"/api/projects/{p['id']}").status_code == 204
    assert client.get(f"/api/projects/{p['id']}").status_code == 404
    assert client.get("/api/projects/../../etc").status_code == 404


def test_full_pocket_flow(client, tmp_path):
    pid, p = new_project(client)
    assert p["status"] == "ready", p["error"]
    assert p["step"] == "trace"
    assert p["photo"]["width"] == 3000 and p["photo"]["height"] == 4000  # EXIF rotation applied
    assert p["paper"]["found"] and p["paper"]["confidence"] > 0.9
    for name in ("photo.jpg", "thumb.jpg", "rectified.jpg", "alpha.png"):
        assert client.get(f"/api/projects/{pid}/files/{name}").status_code == 200
    assert client.get(f"/api/projects/{pid}/files/secret.key").status_code == 404

    # Trace: derived outline, offset, edited polygon with repair, reset.
    t = client.get(f"/api/projects/{pid}/trace", params={"include_original": True}).json()
    base = Silhouette.from_dict(t["trace"]["polygon"])
    assert len(t["original"]["exterior"]) > 1000 and 30 < base.n_points < 300
    grown = client.put(f"/api/projects/{pid}/trace", json={"offset_mm": 1.0, "tolerance_mm": 0.5}).json()
    assert Silhouette.from_dict(grown["trace"]["polygon"]).area_mm2 > base.area_mm2 + 300
    bowtie = {"exterior": [[80, 60], [140, 60], [80, 120], [140, 120]], "holes": []}
    edited = client.put(f"/api/projects/{pid}/trace", json={"polygon": bowtie}).json()["trace"]
    assert edited["edited"] and Silhouette.from_dict(edited["polygon"]).polygon.is_valid
    client.post(f"/api/projects/{pid}/trace/reset").raise_for_status()

    # 2D exports.
    svg = client.get(f"/api/projects/{pid}/export.svg")
    assert svg.status_code == 200 and 'width="' in svg.text and 'mm"' in svg.text
    png = client.get(f"/api/projects/{pid}/export.png", params={"px_per_mm": 5})
    assert Image.open(io.BytesIO(png.content)).mode == "1"

    # Mount + generate.
    r = client.put(f"/api/projects/{pid}/mount", json=POCKET_MOUNT)
    assert r.status_code == 200 and client.get(f"/api/projects/{pid}").json()["step"] == "mount"
    assert client.post(f"/api/projects/{pid}/generate").status_code == 202
    p = wait(client, pid)
    assert p["status"] == "generated", p["error"]
    assert p["step"] == "download" and p["model"]["hooks"] >= 2

    path = tmp_path / "out.3mf"
    path.write_bytes(client.get(f"/api/projects/{pid}/download/3mf").content)
    objects = bd.Mesher().read(str(path))
    assert len(objects) == 1 + p["model"]["hooks"]
    names = zipfile.ZipFile(io.BytesIO(client.get(f"/api/projects/{pid}/download/zip").content)).namelist()
    assert names == ["holder.stl", f"hook_x{p['model']['hooks']}.stl"]
    assert client.get(f"/api/projects/{pid}/preview.glb").content[:4] == b"glTF"

    # Going back invalidates the model.
    r = client.put(f"/api/projects/{pid}/trace", json={"offset_mm": 0.5}).json()
    assert r["invalidated"] == ["model"]
    p = client.get(f"/api/projects/{pid}").json()
    assert p["model"] is None and p["status"] == "ready"
    assert client.get(f"/api/projects/{pid}/download/3mf").status_code == 404


def test_shapes_mode_without_hooks(client):
    pid, _ = new_project(client)
    mount = {
        "mode": "shapes",
        "shapes": [{"kind": "circle", "cx": 84, "cy": 75, "r": 6}, {"kind": "circle", "cx": 126, "cy": 66, "r": 7}],
        "depth": 12,
        "include_hooks": False,
    }
    assert client.put(f"/api/projects/{pid}/mount", json=mount).status_code == 200
    client.post(f"/api/projects/{pid}/generate")
    p = wait(client, pid)
    assert p["status"] == "generated", p["error"]
    zf = zipfile.ZipFile(io.BytesIO(client.get(f"/api/projects/{pid}/download/zip").content))
    assert zf.namelist() == ["holder.stl"]


def test_mount_layout(client):
    pid, _ = new_project(client)
    before = client.get(f"/api/projects/{pid}").json()
    lay = client.post(f"/api/projects/{pid}/mount/layout", json=POCKET_MOUNT).json()
    assert lay["hook_count"] == 2 and sum(h[2] for h in lay["holes"]) == 4
    assert lay["outline"] and lay["pocket"] and not lay["warnings"]
    after = client.get(f"/api/projects/{pid}").json()
    assert after["mount"] is None and after["updated_at"] == before["updated_at"]  # no side effects
    top = lay["hook_presets"]["top"]
    moved = client.post(f"/api/projects/{pid}/mount/layout", json={**POCKET_MOUNT, "hook_offset": [0, top]}).json()
    assert moved["hook_offset"] == [0, top] and not moved["warnings"]
    bad = {**POCKET_MOUNT, "hook_offset": [0, 500]}
    assert client.post(f"/api/projects/{pid}/mount/layout", json=bad).status_code == 422
    away = {**POCKET_MOUNT, "selection": {**POCKET_MOUNT["selection"], "cx": 20, "cy": 250}}
    assert client.post(f"/api/projects/{pid}/mount/layout", json=away).json()["warnings"]


def test_bad_mount_input(client):
    pid, _ = new_project(client)
    bad = [
        {"mode": "pocket"},  # no selection
        {"mode": "shapes", "shapes": []},
        {**POCKET_MOUNT, "depth": 80},
        {**POCKET_MOUNT, "selection": {"kind": "rect", "cx": 0, "cy": 0}},
    ]
    for m in bad:
        assert client.put(f"/api/projects/{pid}/mount", json=m).status_code == 422, m
    # Valid input that cannot be built: selection away from the tool -> error state with a message.
    client.put(
        f"/api/projects/{pid}/mount", json={**POCKET_MOUNT, "selection": {"kind": "circle", "cx": 10, "cy": 10, "r": 5}}
    )
    client.post(f"/api/projects/{pid}/generate")
    p = wait(client, pid)
    assert p["status"] == "error" and "overlap" in p["error"]


def test_generate_needs_trace_and_mount(client):
    pid = client.post("/api/projects", json={"name": "x"}).json()["id"]
    assert client.post(f"/api/projects/{pid}/generate").status_code == 409
    assert client.post(f"/api/projects/{pid}/analyze", json={}).status_code == 409  # no photo yet


# ---------------------------------------------------------------------------- uploads


def test_upload_rejects_non_images_and_large_files(tmp_path):
    with make_client(tmp_path, max_upload_mb=1) as c:
        c.post("/api/login", json={"password": PASSWORD})
        pid = c.post("/api/projects", json={"name": "x"}).json()["id"]
        r = c.post(f"/api/projects/{pid}/photo", files={"file": ("x.jpg", b"not an image", "image/jpeg")})
        assert r.status_code == 415
        gif = io.BytesIO()
        Image.new("RGB", (50, 50)).save(gif, "GIF")
        r = c.post(f"/api/projects/{pid}/photo", files={"file": ("x.gif", gif.getvalue(), "image/gif")})
        assert r.status_code == 415 and "unsupported" in r.json()["detail"]
        r = c.post(f"/api/projects/{pid}/photo", files={"file": ("big.jpg", PHOTO.read_bytes(), "image/jpeg")})
        assert r.status_code == 413


def test_heic_upload_with_rotation(client):
    pillow_heif = pytest.importorskip("pillow_heif")
    pillow_heif.register_heif_opener()
    img = Image.open(PHOTO)  # landscape pixels + EXIF orientation 6
    buf = io.BytesIO()
    try:
        img.save(buf, format="HEIF", exif=img.getexif().tobytes(), quality=80)
    except (KeyError, OSError, ValueError) as e:
        pytest.skip(f"no HEIF encoder: {e}")
    pid, p = new_project(client, buf.getvalue())
    assert p["photo"]["format"] == "HEIF"
    assert (p["photo"]["width"], p["photo"]["height"]) == (3000, 4000)
    assert p["status"] == "ready", p["error"]


def test_paper_not_found_then_manual_corners(client):
    noise = (np.random.default_rng(0).random((800, 600, 3)) * 60).astype(np.uint8)  # dark, no sheet
    buf = io.BytesIO()
    Image.fromarray(noise).save(buf, "JPEG")
    pid, p = new_project(client, buf.getvalue())
    assert p["status"] == "error" and "corners" in p["error"]
    assert p["paper"]["found"] is False and len(p["paper"]["corners"]) == 4
    # The user drags the corners onto the (here: invented) sheet and re-runs.
    corners = [[100, 100], [500, 100], [500, 618], [100, 618]]
    assert client.post(f"/api/projects/{pid}/analyze", json={"corners": corners}).status_code == 202
    p = wait(client, pid)
    assert p["status"] == "ready", p["error"]
    assert p["paper"]["auto"] is False


def test_standalone_hook_download(client):
    r = client.get("/api/hook.stl", params={"board_t": 3.2})
    assert r.status_code == 200 and len(r.content) > 10_000
    assert client.get("/api/hook.stl", params={"hole_d": 4.1}).status_code == 422


# ---------------------------------------------------------------------------- end to end with the real model


@pytest.mark.slow
@pytest.mark.skipif(not weights_cached(), reason="segmentation weights not downloaded")
def test_end_to_end_real_model(tmp_path):
    from flogboard.vision.segment import Segmenter

    with make_client(tmp_path, segmenter=Segmenter()) as c:
        c.post("/api/login", json={"password": PASSWORD}).raise_for_status()
        pid, p = new_project(c)
        assert p["status"] == "ready", p["error"]
        assert c.get("/api/health").json()["model_ready"]
        c.put(f"/api/projects/{pid}/mount", json={**POCKET_MOUNT, "recess": True}).raise_for_status()
        c.post(f"/api/projects/{pid}/generate")
        p = wait(c, pid)
        assert p["status"] == "generated", p["error"]
        path = tmp_path / "out.3mf"
        path.write_bytes(c.get(f"/api/projects/{pid}/download/3mf").content)
        assert len(bd.Mesher().read(str(path))) == 1 + p["model"]["hooks"]


def test_max_hooks_setting(client):
    pid, _ = new_project(client)
    for n in (1, 3):
        client.put(f"/api/projects/{pid}/mount", json={**POCKET_MOUNT, "max_hooks": n}).raise_for_status()
        client.post(f"/api/projects/{pid}/generate")
        assert wait(client, pid)["model"]["hooks"] == n
    assert client.put(f"/api/projects/{pid}/mount", json={**POCKET_MOUNT, "max_hooks": 0}).status_code == 422
