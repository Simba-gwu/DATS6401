# Model and client–server test report

Date: 2026-12-14. Model `nextday-demand-rf-1.0.0+data.09c9e89da405`. Trained
with Python 3.12.13, scikit-learn 1.9.0, numpy 2.5.2 and pandas 3.0.5.

All numbers below come from `final_project/server/model/model_metadata.json`
and `evaluation.json`, which `train_model.py` writes. Running the training
script again gave identical metrics and identical evaluation data (seed 42).

**Rounding.** Every value in this report is rounded once, to 3 decimals, from the
unrounded calculation. The JSON files store values already rounded to 4 decimals,
so a stored value that ends in 5 is not re-rounded: it is checked against the
unrounded calculation instead. Two values were corrected on 2026-12-15 for this
reason:

* test calibration error 0.0564765 → **0.056** (was 0.057)
* casual test Brier score 0.1624934 → **0.162** (was 0.163)

## 1. Task and data

* **Rows:** one per calendar day × rider category, built from
  `data/processed/daily_trips.parquet`. Trips are summed over bike types.
* **Target:** "high demand" means trips that day are at or above the
  category's **training-period median**. That is **11,817.5** member trips or
  **5,520.5** casual trips per day.
* **Features:** all are known before the day.
  * Calendar: day of week, weekend, US federal holiday, month, season
    (day-of-year sine and cosine).
  * Rider category.
  * Trips on D-1, the mean of D-7 to D-1, and trips on D-7.
* **Split:** chronological and never shuffled.
* **Fitted on training rows only:** the thresholds, the scaler and encoder of
  the logistic regression, and all models.

| Period | Dates | Rows | Share high: member | Share high: casual |
|---|---|---|---|---|
| Train | 2024-01-08 – 2025-06-30 | 1,080 | 0.500 | 0.500 |
| Validation | 2025-07-01 – 2025-12-31 | 368 | 0.669 | 0.462 |
| Test | 2026-01-01 – 2026-10-31 | 608 | 0.661 | 0.428 |

**Model selection.** I tried 48 Random Forest settings (500 trees each) and
chose by validation log loss. The best had max depth 8, minimum leaf size 1
and `sqrt` features per split, with validation log loss 0.3377 and ROC-AUC
0.9431. The test period was not used for any choice.

## 2. Held-out performance

"High" is the positive class, and the decision rule is P(high) ≥ 0.5.

* **Persistence** means "high if yesterday's trips were at or above the
  threshold". Its ROC-AUC uses yesterday's trips relative to the threshold as
  the score. It outputs no probability, so its Brier score equals its error
  rate and it has no log loss.
* **Majority class:** training was split 50/50 by construction, so this
  baseline predicts "low" every time.

**Test period (2026, held out)**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Brier | Log loss | TN / FP / FN / TP |
|---|---|---|---|---|---|---|---|---|
| **Random Forest** | **0.811** | 0.767 | **0.937** | **0.844** | **0.902** | **0.128** | **0.393** | 183 / 94 / 21 / 310 |
| Logistic regression | 0.803 | 0.784 | 0.879 | 0.829 | 0.889 | 0.134 | 0.403 | 197 / 80 / 40 / 291 |
| Persistence (yesterday) | 0.793 | **0.812** | 0.807 | 0.809 | 0.849 | 0.207 | – | 215 / 62 / 64 / 267 |
| Majority class | 0.456 | 0.000 | 0.000 | 0.000 | 0.500 | 0.544 | – | 277 / 0 / 331 / 0 |

**Validation period (Jul–Dec 2025)**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Brier | Log loss |
|---|---|---|---|---|---|---|---|
| Random Forest | 0.864 | 0.809 | 0.995 | 0.892 | 0.943 | 0.104 | 0.338 |
| Logistic regression | 0.823 | 0.787 | 0.942 | 0.858 | 0.922 | 0.110 | 0.346 |
| Persistence (yesterday) | 0.826 | 0.843 | 0.851 | 0.847 | 0.884 | 0.174 | – |
| Majority class | 0.435 | 0.000 | 0.000 | 0.000 | 0.500 | 0.565 | – |

**Random Forest by rider category, test period**

| Category | Accuracy | Precision | Recall | F1 | ROC-AUC | Brier | Observed high | Predicted high |
|---|---|---|---|---|---|---|---|---|
| Member | 0.885 | 0.877 | 0.960 | 0.917 | 0.917 | 0.094 | 0.661 | 0.724 |
| Casual | 0.737 | 0.636 | 0.900 | 0.745 | 0.871 | 0.162 | 0.428 | 0.605 |

**Calibration.** The expected calibration error, over 10 equal-width bins, is
0.085 on validation and 0.056 on test. On test, the 0.5–0.6, 0.6–0.7 and 0.7–0.8
bins were observed high 41%, 57% and 64% of the time. Their mean predicted
probabilities were 0.56, 0.65 and 0.75, so mid-range probabilities run high.

**Feature importance.** This is permutation importance on test: the drop in
ROC-AUC when a feature is shuffled, averaged over 30 repeats.

| Feature | Mean drop (± SD) |
|---|---|
| Trips on the previous day | 0.072 ± 0.008 |
| Season (day-of-year cosine) | 0.044 ± 0.012 |
| Rider category | 0.021 ± 0.006 |
| 7-day average | 0.019 ± 0.007 |
| Day of week | 0.019 ± 0.003 |
| Same weekday last week | 0.014 ± 0.005 |

Month, weekend, holiday and day-of-year sine each scored at most 0.006.

## 3. Honest reading

* **The model works, but the gain over simple rules is modest.**
  * Against persistence on test, accuracy is +0.018, ROC-AUC +0.053 and Brier
    score 0.079 lower.
  * Against logistic regression, the gains are small: accuracy +0.008 and
    ROC-AUC +0.013.
* **It over-predicts "high".**
  * Its 94 false positives outnumber its 21 false negatives.
  * Casual riders are hit hardest: casual trips in 2026 ran below the
    2024–mid-2025 level the model learned from.
* **It overfits somewhat.** Training accuracy is 0.939 and ROC-AUC 0.990,
  against 0.811 and 0.902 on test.
* **No weather input.** Weather is the most obvious missing predictor.

## 4. Server tests

`final_project/server/test_server.py` has 13 test cases. All 13 passed with
FastAPI's TestClient, which runs the real startup hook and loads the model
once.

The tests cover:

* `/health`
* a valid member prediction (test period)
* a casual July 4 prediction, which is in the training period and a federal
  holiday
* `/model-info`
* 8 invalid inputs that must each return **422**:
  * unknown category
  * negative count
  * fractional count
  * impossible date
  * date before the supported range
  * 7-day average inconsistent with the other counts
  * missing field
  * unknown extra field
* a body that is not JSON, which also returns 422

I also tested over real HTTP with uvicorn on port 8000:

* `GET /health` returned 200: `{"status":"ok","model_loaded":true,...}`.
* `POST /predict` (2026-07-15, member) returned 200: `high`, probability_high
  0.9786, `data_period` `test`.
* `POST /predict` with `rider_category: "tourist"` and `prev_day_trips: -5`
  returned **422**, listing both errors.
* `GET /model-info` returned 200 (128 KB).

## 5. Streamlit client tests (real server running)

* **Default run:** 0 exceptions and 0 error messages in all 6 tabs. Tab 6
  showed "Connected to the prediction server".
* **Member prediction through the client.** I clicked "Predict with the
  server" for 2026-07-15. The client sent `prev_day_trips 16198`,
  `prev_7day_avg_trips 14383.29` and `same_weekday_last_week_trips 16167`. The
  server returned 200: **high**, P(high) **0.9605**, P(low) 0.0395.
  * This equals the probability stored for that day in `evaluation.json`, so
    the client builds exactly the training features.
  * The observed trips were 16,029, which is high, so the prediction was
    correct.
* **Training-period example:** casual, 2024-07-04. The server returned 200:
  high, P(high) 0.9174. Tab 6 showed the in-sample warning.
* **Validation view:** 0 exceptions.
* **Real browser** (headless Chrome against `streamlit run` and
  `uvicorn`):
  * The server log shows `POST /predict 200`.
  * The KPI cards, probability bars, ROC curve, confusion matrix, feature
    importance, calibration and timeline charts all rendered.
* **Server offline:** 0 exceptions. A warning states the server is not
  reachable and gives the start command. The Predict button is disabled and
  no prediction is shown.
* **Historical tabs:** the 24 earlier interaction scenarios all pass, and the
  5 data checks are all `True`.

## 6. Fresh-environment check

I copied only the files git would upload (72 files) into an empty folder. That
folder had no raw ZIPs, no interim cache and no `__pycache__`. I then made two
new virtual environments with Python 3.12.13, one per requirements file.

* **Server env** (`server/requirements.txt`): fastapi 0.168.1, uvicorn 0.57.0,
  pydantic 2.14.4, scikit-learn 1.9.0, numpy 2.5.5, pandas 3.1.2, pyarrow 26.0.1.
  * `pytest final_project/server`: **13 passed**.
  * Retraining there reproduced the committed metrics, thresholds and model
    version **exactly**, even with newer numpy and pandas.
* **Client env** (`requirements.txt`): streamlit 1.68.0, plotly 7.2.0,
  pandas 3.1.2, requests 2.34.2.
* **Two terminals.** I ran `uvicorn server:app --app-dir final_project/server`
  and `API_URL=http://localhost:8001 streamlit run final_project/app.py`. Then:
  * `/health` returned ok.
  * Three invalid requests each returned **422**: an inconsistent 7-day
    average, missing fields, and a date before 2024-01-08.
  * In a real browser, Tab 6 sent `POST /predict` and got 200: high, P(high)
    0.9605, threshold 11,817.5.
  * The charts rendered and no exceptions were logged.
* **AppTest** in the client env, on the clean copy: all 24 historical-tab
  scenarios pass and the 5 data checks are `True`.

No step needed `data/raw/`, `data/interim/` or an absolute path.
