"""API tests for the FastAPI web app."""

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from mole_analyzer.web.app import app

from test_features import make_circle_image


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


def png_bytes(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def test_index_and_static(client):
    assert "DermaVision" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200


def test_samples_are_listed_with_attribution(client):
    samples = client.get("/api/samples").json()
    assert len(samples) >= 4
    for s in samples:
        assert s["license"] == "CC-0"
        assert client.get(s["url"]).status_code == 200


def test_analyze_sample(client):
    sample = client.get("/api/samples").json()[0]
    r = client.post("/api/analyze", data={"sample_id": sample["id"]})
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["overall_band"] in {"Low concern", "Moderate concern", "Elevated concern"}
    assert len(data["contour"]) >= 8
    assert [s["title"] for s in data["pipeline"]] == ["Input", "Hair detection", "Segmentation", "Contour"]
    assert data["features"]["color_palette"]


def test_analyze_upload_with_box_returns_image_coordinates(client):
    img = make_circle_image(size=400, radius=50)
    r = client.post(
        "/api/analyze",
        files={"file": ("lesion.png", png_bytes(img), "image/png")},
        data={"box": "100,100,300,300", "pixels_per_mm": "10"},
    )
    assert r.status_code == 200, r.text
    data = r.json()
    circle = data["enclosing_circle"]
    assert circle["cx"] == pytest.approx(200, abs=3)
    assert circle["cy"] == pytest.approx(200, abs=3)
    assert circle["r"] == pytest.approx(50, abs=3)
    assert data["features"]["diameter_mm"] == pytest.approx(10, abs=0.5)


def test_large_upload_is_downscaled_but_geometry_stays_in_original_pixels(client):
    img = make_circle_image(size=2400, radius=500)
    r = client.post("/api/analyze", files={"file": ("big.png", png_bytes(img), "image/png")},
                    data={"pixels_per_mm": "100"})
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["enclosing_circle"]["r"] == pytest.approx(500, rel=0.02)
    assert data["features"]["diameter_mm"] == pytest.approx(10, rel=0.02)


def test_rejects_non_image(client):
    r = client.post("/api/analyze", files={"file": ("x.png", b"not an image", "image/png")})
    assert r.status_code == 400


def test_blank_image_is_422(client):
    blank = make_circle_image(radius=0)
    r = client.post("/api/analyze", files={"file": ("b.png", png_bytes(blank), "image/png")})
    assert r.status_code == 422


def test_tiny_box_is_rejected(client):
    sample = client.get("/api/samples").json()[0]
    r = client.post("/api/analyze", data={"sample_id": sample["id"], "box": "10,10,12,12"})
    assert r.status_code == 400
