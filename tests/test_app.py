import os
import sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from app import create_app  # noqa: E402
from train import train  # noqa: E402

SAMPLE = [14.23, 1.71, 2.43, 15.6, 127, 2.8, 3.06, 0.28, 2.29, 5.64, 1.04, 3.92, 1065]

@pytest.fixture(scope="module")
def metrics_and_client(tmp_path_factory):
    out = tmp_path_factory.mktemp("model")
    metrics = train(str(out))
    client = create_app(str(out / "model.joblib")).test_client()
    return metrics, client

def test_accuracy_is_reasonable(metrics_and_client):
    metrics, _ = metrics_and_client
    assert metrics["accuracy"] >= 0.9

def test_health(metrics_and_client):
    _, client = metrics_and_client
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.get_json() == {"status": "ok"}

def test_predict_ok(metrics_and_client):
    _, client = metrics_and_client
    resp = client.post("/predict", json={"features": SAMPLE})
    assert resp.status_code == 200
    assert resp.get_json()["prediction"] in (0, 1, 2)

def test_predict_bad_input(metrics_and_client):
    _, client = metrics_and_client
    resp = client.post("/predict", json={"features": [1, 2, 3]})
    assert resp.status_code == 400