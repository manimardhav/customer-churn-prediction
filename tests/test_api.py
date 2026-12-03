import json
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)
fixture = json.loads((Path(__file__).resolve().parents[1] / "artifacts/prediction_fixture.json").read_text())

def test_health():
    assert client.get("/health").json() == {"status": "ok"}

def test_prediction_parity():
    r = client.post("/predict", json={"customer": fixture["customer"]})
    assert r.status_code == 200
    assert r.json()["score"] == pytest.approx(fixture["score"], abs=1e-6)
    assert r.json()["prediction"] == fixture["prediction"]

def test_missing_fields():
    assert client.post("/predict", json={"customer": {}}).status_code == 422

def test_invalid_category():
    customer = dict(fixture["customer"], Contract="invalid")
    assert client.post("/predict", json={"customer": customer}).status_code == 422

def test_invalid_number():
    customer = dict(fixture["customer"], tenure=-1)
    assert client.post("/predict", json={"customer": customer}).status_code == 422
