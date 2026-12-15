"""FastAPI server for the next-day Capital Bikeshare demand classifier.

Start it from the repository root:

    python -m uvicorn server:app --app-dir final_project/server --port 8000

or from this folder (this is also the Render start command, with --host 0.0.0.0 --port $PORT):

    python -m uvicorn server:app --port 8000

Endpoints
    GET  /health       is the server up and the model loaded?
    GET  /model-info   model version, thresholds, splits, held-out metrics and evaluation data
    POST /predict      high/low demand prediction for one day and one rider category
    GET  /docs         interactive OpenAPI documentation (FastAPI built-in)

The model is loaded once at startup from model/demand_model.joblib. It is never
retrained per request. Train it with:  python final_project/server/train_model.py
"""
from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
import datetime as dt
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
import sklearn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

from features import FEATURES, build_feature_row

BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / "model"
MIN_DATE, MAX_DATE = dt.date(2024, 1, 8), dt.date(2027, 12, 31)
MAX_TRIPS = 100_000
log = logging.getLogger("demand-server")
STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    bundle = joblib.load(MODEL_DIR / "demand_model.joblib")
    meta = json.loads((MODEL_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    evaluation = json.loads((MODEL_DIR / "evaluation.json").read_text(encoding="utf-8"))
    if bundle["features"] != FEATURES:
        raise RuntimeError("Saved model's feature order does not match features.py; retrain the model.")
    if bundle["model_version"] != meta["model_version"]:
        raise RuntimeError("demand_model.joblib and model_metadata.json come from different training runs.")
    trained_with = meta["environment"]["scikit_learn"]
    if trained_with != sklearn.__version__:
        log.warning("Model trained with scikit-learn %s but %s is installed; predictions may differ. "
                    "Install the pinned version from requirements.txt.", trained_with, sklearn.__version__)
    STATE.update(model=bundle["model"], meta=meta, evaluation=evaluation)
    yield
    STATE.clear()


app = FastAPI(
    title="DC Bikeshare next-day demand classifier",
    version="1.0.0",
    description=("Predicts whether a day will be a high-demand day for Capital Bikeshare member or casual "
                 "trips, using only information available before that day. Part of the DATS 6401 final "
                 "project 'DC Mobility Intelligence'."),
    lifespan=lifespan,
)


class PredictRequest(BaseModel):
    """One prediction request. Trip counts are for the chosen rider category, all bike types combined."""
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [{
        "date": "2026-07-15", "rider_category": "member", "prev_day_trips": 15234,
        "prev_7day_avg_trips": 14810.4, "same_weekday_last_week_trips": 15020}]})

    date: dt.date = Field(description="The day to predict (YYYY-MM-DD), between 2024-01-08 and 2027-12-31.",
                       ge=MIN_DATE, le=MAX_DATE)
    rider_category: Literal["member", "casual"] = Field(description="Capital Bikeshare payment category.")
    prev_day_trips: int = Field(ge=0, le=MAX_TRIPS, description="Trips on the day before `date`.")
    prev_7day_avg_trips: float = Field(ge=0, le=MAX_TRIPS,
                                       description="Mean daily trips over the 7 days before `date` (D-7 to D-1).")
    same_weekday_last_week_trips: int = Field(ge=0, le=MAX_TRIPS,
                                              description="Trips exactly 7 days before `date` (D-7).")

    @model_validator(mode="after")
    def window_is_consistent(self):
        # D-1 and D-7 are both inside the 7-day window, so its total must cover them both.
        if self.prev_7day_avg_trips * 7 + 0.5 < self.prev_day_trips + self.same_weekday_last_week_trips:
            raise ValueError("prev_7day_avg_trips x 7 must be at least prev_day_trips + "
                             "same_weekday_last_week_trips, because both days are part of the 7-day window.")
        return self


class Threshold(BaseModel):
    value: float
    units: str
    definition: str


class PredictResponse(BaseModel):
    prediction: Literal["high", "low"]
    probability_high: float
    probability_low: float
    decision_rule: str
    demand_threshold: Threshold
    model_version: str
    model_type: str
    data_period: str = Field(description="Which part of the model's data the date falls in: train, validation, "
                                         "test (held out) or outside the data.")
    features_used: dict
    notes: list[str]


def _period(d: dt.date) -> str:
    for name, info in STATE["meta"]["splits"].items():
        if dt.date.fromisoformat(info["start"]) <= d <= dt.date.fromisoformat(info["end"]):
            return name
    return "outside_data"


@app.get("/health")
def health() -> dict:
    loaded = "model" in STATE
    return {"status": "ok" if loaded else "starting", "model_loaded": loaded,
            "model_version": STATE["meta"]["model_version"] if loaded else None}


@app.get("/model-info")
def model_info() -> dict:
    if "meta" not in STATE:
        raise HTTPException(status_code=503, detail="Model not loaded yet.")
    return {"metadata": STATE["meta"], "evaluation": STATE["evaluation"]}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    if "model" not in STATE:
        raise HTTPException(status_code=503, detail="Model not loaded yet.")
    meta = STATE["meta"]
    row = build_feature_row(req.date, req.rider_category, req.prev_day_trips,
                            req.prev_7day_avg_trips, req.same_weekday_last_week_trips)
    x = pd.DataFrame([row], columns=FEATURES)
    model = STATE["model"]
    p_high = float(model.predict_proba(x)[0, list(model.classes_).index(1)])
    thr = meta["target"]["thresholds"][req.rider_category]
    period = _period(req.date)
    notes = [
        "The probability is the share of the forest's 500 trees that vote 'high'. On held-out 2026 data, "
        "mid-range probabilities (0.5-0.8) were somewhat over-confident; see /model-info calibration.",
        "The model has no weather input and cannot anticipate storms, heat or snow.",
        "This describes association with past patterns, not a cause.",
    ]
    if period == "train":
        notes.insert(0, "This date is in the TRAINING period: the model has already seen it, so this is an "
                        "in-sample prediction and looks better than a true forecast would.")
    elif period == "validation":
        notes.insert(0, "This date is in the VALIDATION period, used to choose the model's settings.")
    elif period == "test":
        notes.insert(0, "This date is in the held-out TEST period (2026): the model never saw it.")
    else:
        notes.insert(0, "This date is after the model's data (ends 2026-10-31); treat the result as extrapolation.")
    return PredictResponse(
        prediction="high" if p_high >= meta["decision_probability"] else "low",
        probability_high=round(p_high, 4),
        probability_low=round(1 - p_high, 4),
        decision_rule=meta["decision_rule"],
        demand_threshold=Threshold(value=thr["value"], units=thr["units"],
                                   definition=meta["target"]["definition"]),
        model_version=meta["model_version"],
        model_type=meta["model_type"],
        data_period=period,
        features_used={k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()},
        notes=notes,
    )
