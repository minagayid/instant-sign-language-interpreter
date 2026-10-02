from pathlib import Path

from fastapi.testclient import TestClient

from signlang.api import app
from signlang.inference import PredictionSmoother


def test_smoother_returns_majority_label():
    smoother = PredictionSmoother(window=3)
    assert smoother.update("2") == "2"
    smoother.update("5")
    assert smoother.update("2") == "2"


def test_smoother_rejects_bad_window():
    try:
        PredictionSmoother(0)
        assert False
    except ValueError:
        pass


def test_health_without_checkpoint_is_explicit():
    response = TestClient(app).get("/health")
    assert response.status_code == 200
    assert "model_loaded" in response.json()
