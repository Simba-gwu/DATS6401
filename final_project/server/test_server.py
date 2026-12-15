"""Endpoint tests for the demand server.

Run from the repository root:   python -m pytest final_project/server -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent))
from server import app  # noqa: E402

VALID = {"date": "2026-07-15", "rider_category": "member", "prev_day_trips": 15234,
         "prev_7day_avg_trips": 14810.4, "same_weekday_last_week_trips": 15020}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # runs the startup hook, so the model is loaded once
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] is True
    assert body["model_version"].startswith("nextday-demand-rf-")


def test_predict_valid(client):
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["prediction"] in ("high", "low")
    assert 0 <= b["probability_high"] <= 1
    assert abs(b["probability_high"] + b["probability_low"] - 1) < 1e-3
    assert (b["prediction"] == "high") == (b["probability_high"] >= 0.5)
    assert b["demand_threshold"]["value"] > 0 and "trips per day" in b["demand_threshold"]["units"]
    assert b["data_period"] == "test"
    assert b["features_used"]["is_member"] == 1 and b["features_used"]["day_of_week"] == 2  # Wednesday


def test_predict_casual_and_training_period(client):
    r = client.post("/predict", json={**VALID, "rider_category": "casual", "date": "2024-07-04",
                                      "prev_day_trips": 6000, "prev_7day_avg_trips": 6500,
                                      "same_weekday_last_week_trips": 7000})
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["data_period"] == "train" and b["features_used"]["is_federal_holiday"] == 1
    assert "TRAINING" in b["notes"][0]


def test_model_info(client):
    r = client.get("/model-info")
    assert r.status_code == 200
    b = r.json()
    assert {"metadata", "evaluation"} <= set(b)
    assert "random_forest" in b["metadata"]["metrics"]["test"]
    assert "random_forest" in b["evaluation"]["roc_curves_test"]


@pytest.mark.parametrize("bad", [
    {**VALID, "rider_category": "tourist"},                 # unknown category
    {**VALID, "prev_day_trips": -5},                        # negative count
    {**VALID, "prev_day_trips": 12.5},                      # not a whole number
    {**VALID, "date": "2026-13-01"},                        # impossible date
    {**VALID, "date": "2023-06-01"},                        # before the supported range
    {**VALID, "prev_7day_avg_trips": 100},                  # inconsistent 7-day window
    {k: v for k, v in VALID.items() if k != "prev_day_trips"},  # missing field
    {**VALID, "temperature": 30},                           # unknown extra field
])
def test_predict_invalid_returns_422(client, bad):
    r = client.post("/predict", json=bad)
    assert r.status_code == 422, r.text
    assert "detail" in r.json()


def test_predict_not_json_returns_422(client):
    r = client.post("/predict", content="not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 422
