# DC Mobility Intelligence

### Two Cities, Two Trajectories: The Changing Face of DC Bikeshare

*DATS 6401 Data Visualization: final project*

An interactive Streamlit application with a FastAPI prediction service. It is
built on Capital Bikeshare's public trip history from January 2024 to
October 2026: 17,871,304 valid trips over 1,035 days.

---

## Contents

1. [What the Application Does](#1-what-the-application-does)
2. [Where the Application Runs](#2-where-the-application-runs)
3. [Repository Contents](#3-repository-contents)
4. [How to Run Locally](#4-how-to-run-locally)
5. [Model Performance, Limitations and Uncertainty](#5-model-performance-limitations-and-uncertainty)
6. [AI Use and Development Process](#6-ai-use-and-development-process)
7. [Data Source, Attribution and Licensing](#data-source-attribution-and-licensing)

---

## 1. What the Application Does

### Research question

> **How did Capital Bikeshare ridership change between 2024 and October 2026,
> and how did these changes differ between members and casual riders?**

The application also asks *why* the two groups differ, but only as an
exploratory question. Trip records show **what** changed, **when** and
**where**. They cannot show what caused a change. For that reason, every panel
separates *observed evidence* from *hypotheses*, and external events are
labelled as context, never as causes.

### Architecture

The project consists of two programs that communicate over HTTP:

| Component | File | Role |
|---|---|---|
| **Streamlit client** | `final_project/app.py` | Six interactive tabs. Tabs 1–5 read prepared tables from the repository. Tab 6 sends requests to the API. |
| **FastAPI server** | `final_project/server/server.py` | Loads a trained Random Forest classifier once at startup and returns next-day high/low demand predictions with probabilities. |

The Streamlit client never makes predictions itself. If the server is not
running, Tab 6 says so and shows no prediction. Tabs 1–5 continue to work.

### The six tabs

| # | Tab | What it shows |
|---|---|---|
| 1 | **The Record** | Data coverage, an interactive monthly trend, and January–October totals by year. A "record" means the highest January–October period; full calendar years are reported separately. |
| 2 | **Two Riding Patterns** | Trips per day by start hour on weekdays versus weekends and holidays, plus day-of-week × hour heatmaps. Also: day-type comparisons across years and median trip duration. |
| 3 | **The Divergence** | Monthly year-over-year (YoY) change for each rider category, with sustained declines shaded. Also: an index relative to the same month of 2024, and trips split by bike type and by whether they started at a station. The 1 August 2025 price change is marked and sourced as context. |
| 4 | **Geography** | A map of change in **all** trip starts on a 0.01° grid (about 1 km), by category and period. Also: change by jurisdiction (DC, Maryland, Virginia) and the cells with the largest decreases and increases. |
| 5 | **Recovery & Insights** | 2026 compared with both 2025 and 2024, and the decline and recovery dates for each group. Also: key findings computed from the data, limitations, pipeline warnings, a **Data checks** panel and sources. |
| 6 | **Demand Predictor** | The user picks a real date and a rider category, and the client sends trip counts from the seven preceding days to `/predict`. It shows the predicted class, both class probabilities, the threshold and the observed outcome. It also shows held-out evaluation from `/model-info`: metrics against baselines, ROC curve, confusion matrix, feature importance, a calibration chart and predictions over time. |

**Controls.**

* The sidebar controls apply to Tabs 1–5:
  * trip category (member and/or casual)
  * an optional "all trips" line
  * bike type (all, classic, electric)
  * colour mode, including a grayscale/print mode
* Each tab also has its own controls.
* Tab 6 always uses all bike types.

### Main findings

All figures come from `analysis/yearly_jan_oct.csv`,
`analysis/decline_recovery_summary.csv` and `analysis/story_findings.md`. They
compare matched January–October periods, because 2026 data ends in October.

| Rider category | Jan–Oct 2024 | Jan–Oct 2025 | Jan–Oct 2026 | 2026 vs 2024 |
|---|---:|---:|---:|---:|
| Member | 3,317,459 | 4,076,740 | 3,852,812 | **+16.1%** |
| Casual | 1,761,635 | 1,707,788 | 1,516,590 | **−13.9%** |
| All trips | 5,079,094 | 5,784,528 | 5,369,402 | +5.7% |

1. **Two trajectories, not one.**
   * Member trips rose 22.9% from 2024 to 2025, then fell 5.5% in 2026.
   * They remained 16.1% above 2024.
   * Casual trips fell in both years and ended 13.9% below 2024.
2. **Both groups had a sustained decline, starting at different times.** A
   sustained decline is three or more consecutive months below the same month
   of the previous year.
   * Members: October 2025 to July 2026.
   * Casual riders: June 2025 to August 2026.
   * Both reached their lowest point in February 2026: −33.3% YoY for members
     and −44.1% for casual riders.
3. **Similar rebound speed, different end points.**
   * From the February 2026 trough to October 2026, YoY change improved by
     44.8 percentage points for members and 44.7 for casual riders.
   * Members were back at or above the prior-year level from August 2026, and
     casual riders from September 2026.
   * In August–October 2026, member trips were 9.2% *above* 2024 and casual
     trips 18.8% *below*.
   * Casual trips did not reach the 2024 level in any month of 2026.
4. **The member decline is concentrated in e-bike trips that started away from
   a station.**
   * Member e-bike trips starting away from a station fell from 152,628 in
     July 2025 to 58,358 in August 2025 (−61.8%).
   * Member trips that started at a station stayed above the previous year in
     every month from January 2025 to October 2026, except February 2026.
5. **The casual decline is a classic-bike decline.**
   * From January–October 2024 to 2026, casual classic-bike trips fell 44.8%.
   * Casual e-bike trips rose 15.0% over the same period.

Capital Bikeshare's announced price changes took effect on 1 August 2025
([source](https://capitalbikeshare.com/blog/2025priceupdate)). The application
shows this date as **context only**. The timing coincides with finding 4, but
the trip data cannot show that the price change caused it.

### Who could use it

* **Transportation planners and policy analysts** (for example, in DC, Arlington
  or Montgomery County): to see which rider groups and areas changed, and when.
* **Bikeshare operations and outreach staff:** to compare station-based and
  dockless e-bike use, and member and casual demand.
* **Researchers, students and journalists:** a reproducible, documented example
  of matched-period comparison that separates observation from causation.
* **Members of the public** who want a clear, accessible view of how the
  region's bikeshare system has been used.

The demand predictor is a teaching and exploration tool. It is not an
operational forecasting system (see [Section 5](#5-model-performance-limitations-and-uncertainty)).

### Design principles

* **Events are context, not causes.**
* **Member and casual are payment categories, not trip purposes.** Membership
  status does not reveal why someone rode.
* **Trips are not people.** The data has no rider identities.
* **Every number in the text is computed from the data when the app runs.** The
  **Data checks** panel in Tab 5 compares the app's calculations with the
  analysis outputs.
* **Rounding:** every reported value is rounded once, from the unrounded value.
* **Accessibility:**
  * The member blue (`#257de0`) and casual orange (`#f47230`) were checked for
    colour-vision deficiency (protanopia, deuteranopia, tritanopia).
  * Lines are directly labelled, and categories use different markers.
  * Every chart has a data table or a text summary.
  * A grayscale mode is available.

---

## 2. Where the Application Runs

### Local addresses

| Service | Address |
|---|---|
| Streamlit application | <http://localhost:8501> |
| FastAPI server | <http://localhost:8000> |
| Interactive API documentation (Swagger UI) | <http://localhost:8000/docs> |

### Online deployment (optional)

The project runs entirely locally. Online deployment is optional, and **no
public URL exists at present**. Public URLs will be added here only after the
applications have actually been deployed.

| Service | Public URL |
|---|---|
| Streamlit client | *Not yet deployed* |
| FastAPI server | *Not yet deployed* |

The code is prepared for these two hosts:

* **Streamlit Community Cloud** (client).
  * Settings: repository `Simba-gwu/DATS6401`, branch `main`, main file
    `final_project/app.py`, Python 3.12.
  * Community Cloud installs `final_project/requirements.txt`, the
    dependencies file next to the entrypoint.
  * Set a secret `API_URL` to the server's public address.
* **Render** (server).
  * Root directory: `final_project/server`
  * Build command: `pip install -r requirements.txt`
  * Start command: `uvicorn server:app --host 0.0.0.0 --port $PORT`
  * Set `PYTHON_VERSION` to a 3.12 release.

**How the client finds the server:**

1. the `API_URL` environment variable
2. then the Streamlit secret `API_URL`
3. then `http://localhost:8000`

The address can also be changed in Tab 6 under **Server connection**.

### API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Reports whether the server is running and the model is loaded, and gives the model version. |
| `POST` | `/predict` | Returns a high/low demand prediction for one day and one rider category. |
| `GET` | `/model-info` | Returns model metadata (version, thresholds, splits, settings, metrics) and evaluation data. Tab 6 draws its charts from this data. |
| `GET` | `/docs` | FastAPI's automatically generated interactive documentation. |

**`/health` response**

```json
{"status": "ok", "model_loaded": true, "model_version": "nextday-demand-rf-1.0.0+data.09c9e89da405"}
```

**`/predict` request.** Trip counts refer to the selected rider category, with
all bike types combined:

```json
{
  "date": "2026-07-15",
  "rider_category": "member",
  "prev_day_trips": 16198,
  "prev_7day_avg_trips": 14383.29,
  "same_weekday_last_week_trips": 16167
}
```

| Field | Meaning | Validation |
|---|---|---|
| `date` | Day to predict (`YYYY-MM-DD`) | Between 2024-01-08 and 2027-12-31 |
| `rider_category` | `member` or `casual` | Only these two values |
| `prev_day_trips` | Trips on the previous day (D−1) | Whole number, 0–100,000 |
| `prev_7day_avg_trips` | Mean daily trips over D−7 to D−1 | Number, 0–100,000 |
| `same_weekday_last_week_trips` | Trips on D−7 | Whole number, 0–100,000 |

Two further checks apply:

* `prev_7day_avg_trips × 7` must be at least `prev_day_trips +
  same_weekday_last_week_trips`, because both days fall inside the 7-day
  window.
* Unknown fields are rejected.

Invalid input returns **HTTP 422** with a list of the problems.

**`/predict` response fields:**

* `prediction` (`high` or `low`)
* `probability_high` and `probability_low`
* `decision_rule`
* `demand_threshold`: value, units and definition
* `model_version` and `model_type`
* `data_period`: `train`, `validation`, `test` or `outside_data`. A `train`
  result is an in-sample prediction.
* `features_used`: the full feature row the model received
* `notes`: caveats

---

## 3. Repository Contents

All paths below are inside `final_project/`. Every file listed here is tracked
for version control. The only exceptions are the git-ignored folders named at
the end of this section.

```
final_project/
├── README.md                      This file
├── app.py                         Streamlit client: Tabs 1–5 (history) and Tab 6 (calls the API)
├── requirements.txt               Client dependencies (Streamlit app; also used by the data pipeline)
├── requirements-analysis.txt      Adds geopandas, needed only by analyze_story.py
├── .streamlit/config.toml         Theme for this app only (blue accent, light base)
├── .gitignore                     Excludes data/raw/, data/interim/, *.zip.part, __pycache__/
├── prepare_data.py                Phase 1: data pipeline command-line entry point
├── cabi_pipeline/                 Phase 1: pipeline modules
│   ├── __init__.py
│   ├── config.py                  Analysis window, validity rules, paths, PIPELINE_VERSION = "1.0.1"
│   ├── download.py                Reads the official bucket listing, downloads ZIPs, records SHA-256
│   ├── aggregate_month.py         Aggregates one monthly ZIP in 200,000-row chunks
│   ├── combine.py                 Combines months into the prepared tables
│   └── validate.py                Consistency checks and the validation report
├── analyze_story.py               Phase 2: exploratory analysis -> analysis/
├── data/processed/                Prepared tables (about 4 MB) read by the app and the training script
├── analysis/                      Analysis outputs (about 0.6 MB) and project reports
│   ├── story_findings.md          Exploratory findings with every number sourced
│   ├── app_test_report.md         Streamlit application tests and deployment audit
│   ├── model_test_report.md       Model evaluation and client–server test results
│   ├── key_numbers.json           Headline numbers in machine-readable form
│   ├── *.csv                      26 analysis tables (yearly totals, YoY, segments, geography, …)
│   └── figures/                   5 exploratory HTML charts (01_monthly_trips … 05_station_change_map)
└── server/                        FastAPI prediction service
    ├── server.py                  FastAPI app: GET /health, GET /model-info, POST /predict
    ├── features.py                Feature definitions shared by training and serving
    ├── train_model.py             Trains and evaluates the model; writes server/model/
    ├── test_server.py             Endpoint tests (pytest)
    ├── requirements.txt           Server dependencies (scikit-learn pinned to 1.9.0)
    └── model/
        ├── demand_model.joblib    Trained Random Forest (1.2 MB)
        ├── model_metadata.json    Version, thresholds, splits, hyperparameters, all metrics
        └── evaluation.json        ROC points, calibration bins, feature importance, held-out predictions
```

### Prepared data (`data/processed/`)

| File | Contents |
|---|---|
| `daily_trips.parquet` | Date × rider type × bike type: trips, total duration, station-based counts. This is also the model's training data. |
| `hourly_trips.parquet` | Date × start hour × rider type × bike type: trips |
| `monthly_summary.parquet` | Month × rider type × bike type: totals, mean and median duration, calendar completeness |
| `yoy_matched_months.parquet` | Calendar month × rider type: this year vs the previous year, complete months only |
| `duration_hist_monthly.parquet` | Month × rider type × bike type × duration bin |
| `station_activity_monthly.parquet` | Month × station × rider type × bike type: departures and arrivals |
| `stations.parquet` | Station ID, name, coordinates, first and last active month |
| `routes_monthly.parquet` | Station-to-station routes with at least 5 trips per month and rider type |
| `route_coverage_monthly.parquet` | Share of station-to-station trips covered by the retained routes |
| `dockless_grid_monthly.parquet` | Trips without a station, aggregated on the 0.01° grid |
| `calendar_coverage.csv` | Days with trips per month |
| `file_coverage.csv` | Per source file: rows, valid trips, exclusions, duplicates, split convention |
| `provenance.json` | Source URLs, licence, ETag and SHA-256 of every file, rules, run environment |
| `validation_report.md` / `.json` | Every pipeline check, with pass/warn/fail/info status |

### What each program reads at run time

* **Streamlit client:**
  * `app.py`
  * nine files in `data/processed/`
  * five CSVs in `analysis/`
  * `.streamlit/config.toml`
* **FastAPI server:**
  * `server.py` and `features.py`
  * the three files in `server/model/`
* **Retraining** (`train_model.py`): reads only
  `data/processed/daily_trips.parquet`.

**Not in the repository:** `data/raw/` (the original monthly ZIP files, about
682 MB) and `data/interim/` (the per-month cache).

* Both are git-ignored and can be rebuilt from the official source with
  `prepare_data.py`.
* Neither application needs them.
* No code uses absolute file paths.

---

## 4. How to Run Locally

**Requirements:**

* Python **3.11 or newer**; the project was tested with **Python 3.12**.
* `git`.
* An internet connection for installing packages. The map's basemap tiles
  also need one.

Run every command from the **repository root**, the folder that contains
`final_project/`.

### Step 1: Clone the repository

```bash
git clone https://github.com/Simba-gwu/DATS6401.git
cd DATS6401
```

### Step 2: Terminal 1, the FastAPI server

```bash
python3 -m venv .venv-server
source .venv-server/bin/activate          # Windows: .venv-server\Scripts\activate
python -m pip install -r final_project/server/requirements.txt
python -m uvicorn server:app --app-dir final_project/server --port 8000
```

Wait for `Application startup complete.`. Then open
<http://localhost:8000/health> (expect `"status": "ok"`) or
<http://localhost:8000/docs>.

### Step 3: Terminal 2, the Streamlit client

Open a **second** Terminal window in the same repository root:

```bash
python3 -m venv .venv-client
source .venv-client/bin/activate          # Windows: .venv-client\Scripts\activate
python -m pip install -r final_project/requirements.txt
API_URL=http://localhost:8000 python -m streamlit run final_project/app.py
```

Open <http://localhost:8501>.

* `API_URL` is optional locally, because `http://localhost:8000` is the
  default.
* On Windows PowerShell, set it first with `$env:API_URL="http://localhost:8000"`,
  then run `python -m streamlit run final_project/app.py`.
* Stop either program with `Ctrl+C`.

Separate environments for client and server were each tested from a clean
copy. A single environment, such as a conda environment with both requirements
files installed, also works.

The `.venv-server/` and `.venv-client/` folders are not listed in any
`.gitignore`, so do not commit them. You can also create them outside the
repository.

### Step 4: Test a prediction

**In the application.**

1. Open **6 · Demand Predictor**. A green banner confirms the connection to
   the server.
2. Choose a date and a rider category, then click **Predict with the server**.
3. The response appears below: the class, both probabilities and the
   threshold.
4. Expand **Details returned by the server** to see the raw request and
   response JSON.

**From the command line** (with the server running):

```bash
curl http://localhost:8000/health

curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"date":"2026-07-15","rider_category":"member","prev_day_trips":16198,"prev_7day_avg_trips":14383.29,"same_weekday_last_week_trips":16167}'

# An invalid request: returns HTTP 422 with an explanation
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"date":"2026-07-15","rider_category":"tourist","prev_day_trips":-5,"prev_7day_avg_trips":100,"same_weekday_last_week_trips":0}'
```

### Step 5: Run the server tests

In the server environment, from the repository root:

```bash
python -m pytest final_project/server -q
```

The 13 tests cover:

* `/health` and `/model-info`
* valid member and casual predictions
* eight invalid inputs that must each return HTTP 422
* a request body that is not JSON

The server does not need to be running: the tests use FastAPI's test client,
which loads the model itself.

### Optional: retrain the model or rebuild the data

```bash
# Retrain and re-evaluate the model (about 1 minute; overwrites final_project/server/model/)
python final_project/server/train_model.py

# Rebuild the prepared data from the official source (about 8 minutes; downloads about 0.7 GB)
python final_project/prepare_data.py                   # January 2024 – October 2026 (default)
python final_project/prepare_data.py --combine-only    # rebuild tables from the local cache, offline
python final_project/prepare_data.py --delete-zips     # delete each ZIP after aggregation
python final_project/prepare_data.py --force           # re-download and rebuild everything

# Rebuild the analysis outputs (needs geopandas)
python -m pip install -r final_project/requirements-analysis.txt
python final_project/analyze_story.py
```

The training script uses a fixed random seed (42). Retraining on the same data
reproduced every reported metric exactly. It also reproduced the model version,
which embeds a hash of the training data. This held both in the original
environment and in a fresh one with newer numpy and pandas.

---

## 5. Model Performance, Limitations and Uncertainty

### The classifier

| Item | Specification |
|---|---|
| **Task** | Predict whether a day will be a **high-demand** or **low-demand** day for one rider category |
| **Unit of analysis** | One calendar day × one rider category (member or casual), with trips summed over bike types |
| **Model** | `RandomForestClassifier` (scikit-learn 1.9.0): 500 trees, max depth 8, minimum leaf size 1, `sqrt` features per split, random seed 42 |
| **Model version** | `nextday-demand-rf-1.0.0+data.09c9e89da405` |
| **Decision rule** | Predict "high" when P(high) ≥ 0.5 |

**Demand thresholds.** A day is "high demand" when that category's trips are
at or above its **median daily trips in the training period**. The threshold
is computed from training data only.

| Rider category | Threshold (trips per day, all bike types) |
|---|---:|
| Member | 11,817.5 |
| Casual | 5,520.5 |

**Features.** All are available *before* the day being predicted:

| Feature | Source |
|---|---|
| Rider category (member = 1) | User input |
| Day of week, weekend, US federal holiday | Calendar, known in advance |
| Month; season (day-of-year sine and cosine) | Calendar, known in advance |
| Trips on the previous day (D−1) | Observed history |
| Average daily trips over the previous 7 days (D−7 to D−1) | Observed history |
| Trips on the same weekday last week (D−7) | Observed history |

**Chronological split.** The data was never shuffled. Training starts on
8 January 2024 so that every day has seven preceding days.

| Period | Dates | Rows | Use |
|---|---|---:|---|
| Training | 2024-01-08 – 2025-06-30 | 1,080 | Fit the thresholds, preprocessing and models |
| Validation | 2025-07-01 – 2025-12-31 | 368 | Choose the Random Forest settings: lowest log loss over a 48-setting grid |
| Test | 2026-01-01 – 2026-10-31 | 608 | Held out; used only for the final evaluation |

**Baselines**, each fitted on training data only:

* **majority class:** always predicts the more common training class
* **persistence:** high if yesterday was high
* **logistic regression:** with one-hot encoding and standard scaling

### Held-out test results (2026, 608 rows)

These values were checked against `server/model/model_metadata.json` and
`analysis/model_test_report.md`.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Brier | Log loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Random Forest** | **0.811** | 0.767 | **0.937** | **0.844** | **0.902** | **0.128** | **0.393** |
| Logistic regression | 0.803 | 0.784 | 0.879 | 0.829 | 0.889 | 0.134 | 0.403 |
| Persistence (yesterday's level) | 0.793 | **0.812** | 0.807 | 0.809 | 0.849 | 0.207 | – |
| Majority class | 0.456 | 0.000 | 0.000 | 0.000 | 0.500 | 0.544 | – |

How to read the table:

* "High demand" is the positive class.
* Brier score and log loss measure probability quality; lower is better.
* The persistence rule outputs no probability, so:
  * its ROC-AUC uses yesterday's trips relative to the threshold as the score
  * its Brier score equals its error rate
  * it has no log loss
* The training data was split exactly 50/50 by construction, so the
  majority-class baseline predicts "low" every time.

Random Forest results by period and category:

| Period / group | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Training (in-sample) | 0.939 | 0.906 | 0.980 | 0.941 | 0.990 |
| Validation | 0.864 | 0.809 | 0.995 | 0.892 | 0.943 |
| Test, member riders | 0.885 | 0.877 | 0.960 | 0.917 | 0.917 |
| Test, casual riders | 0.737 | 0.636 | 0.900 | 0.745 | 0.871 |

**Feature importance.** This is permutation importance on the test set, the
drop in ROC-AUC when a feature is shuffled. Trips on the previous day matter
most (0.072). Next come season (0.044), rider category (0.021), the 7-day
average (0.019) and day of week (0.019).

### Interpretation and limitations

**The improvement over simple rules is real but modest.**

| Measure | Random Forest vs persistence | Random Forest vs logistic regression |
|---|---:|---:|
| Accuracy | +0.018 | +0.008 |
| ROC-AUC | +0.053 | +0.013 |

* Much of the predictive signal comes from recent ridership, which persistence
  already captures.
* The forest's main advantages are better ranking (ROC-AUC) and better
  probabilities (Brier 0.128 vs 0.207).

**False positives and false negatives.** On the test set, the model:

* made **94 false positives** (predicted high, observed low)
* made **21 false negatives** (predicted low, observed high)
* predicted "high" on 66% of test rows, when only 54% were actually high

It errs strongly towards over-predicting demand. High recall (0.937) is
achieved at the cost of lower precision (0.767).

**Weaker performance for casual riders.**

* Test accuracy is 0.737 for casual riders, against 0.885 for members.
* Casual precision is 0.636: when the model predicts a high-demand casual day,
  it is correct only about two times in three.
* Casual ridership in 2026 was well below the 2024 to mid-2025 levels the model
  learned from. This is a form of distribution shift that a fixed training
  threshold cannot absorb.

**Probability calibration and uncertainty.**

* Every prediction comes with P(high) and P(low). This is the share of the 500
  trees that vote for each class, not a guaranteed frequency.
* On the test set, the expected calibration error is **0.057** (10 bins).
* Mid-range probabilities are over-confident. Days given a mean predicted
  probability of 0.56, 0.65 and 0.75 were observed high only 41%, 57% and 64%
  of the time.
* Tab 6 shows the calibration chart so users can judge this themselves.
* The model gives no prediction interval for the trip count itself.

**Overfitting and generalisation.**

| Period | Accuracy | ROC-AUC |
|---|---:|---:|
| Training | 0.939 | 0.990 |
| Test | 0.811 | 0.902 |

* The gap shows some overfitting to the training period.
* Predictions for dates in the training period are in-sample and look better
  than a real forecast would. The API and Tab 6 label these dates explicitly.
* Dates after October 2026 would be extrapolation.

**Missing weather data.** Weather is a major driver of daily cycling demand:

* rain
* snow
* extreme heat
* storms

The model has **no weather input**, so it cannot anticipate weather-related
drops. One example is the unusually low ridership on 25–26 January 2026; the
trip data does not record why it occurred. This is the most important missing
predictor.

**Other limitations of the model:**

* Thresholds are fixed medians from the training period, so the share of
  "high" days differs between periods. It was 66% for members in the test
  period.
* The model predicts a binary class, not a trip count.
* It describes association with past patterns, not causal effects.

**Data-quality limitations.**

* **Source gaps.** At the month boundaries 202603→202604 and 202609→202610, a
  small number of rides that started before midnight and ended after it appear
  in neither monthly file. They cannot be recovered.
* **Duplicates.** Some rides were published in two adjacent monthly files.
  They were removed once: 141 rides at 202405/202406 and 64 at 202604/202605.
* **Exclusions.** Rides under 1 minute or over 24 hours, with negative
  duration, or with an unknown rider type are excluded. The counts are in
  `data/processed/file_coverage.csv`.
* **Unusually low days.** Three days were flagged as under 25% of the
  surrounding median: 2025-01-06, 2026-01-25 and 2026-01-26. They were kept,
  but they are not interpreted.
* **Time zone.** Timestamps are local clock times with no time zone, so
  daylight-saving transitions are not adjusted.
* **Changing network and fleet.** The station network and the availability of
  each bike type changed over time. Fleet size by bike type is not in the data.
* **Trips, not people.** A change in trips may reflect fewer riders or fewer
  trips per rider.
* **Changing categories.** Riders can switch between casual and member, which
  moves trips between categories without any change in behaviour.

The pipeline's validation status is **WARN, with 0 failures**; full details
are in `data/processed/validation_report.md`.

### Why these changes do not establish causation

The data is observational. It records trips, not the reasons for them, and
contains no comparison group that did not experience a given event.

* Several plausible influences overlap in time:
  * price changes (1 August 2025)
  * changes to the e-bike fleet and parking options
  * changes in employment and commuting patterns
  * weather and seasonality
  * possible changes in how trips are recorded
* Their effects cannot be separated with trip records alone.
* The application therefore presents event timing as context and labels
  explanations as hypotheses.
* The demand model likewise identifies statistical association, not cause and
  effect.

---

## 6. AI Use and Development Process

### Use of AI tools

This project was developed with substantial assistance from AI tools,
specifically **Claude (Anthropic)** and **ChatGPT (OpenAI)**. They assisted
with:

* **Project planning:** structuring the research question, project phases and
  application design.
* **Code development:**
  * the data pipeline (`prepare_data.py`, `cabi_pipeline/`)
  * the analysis script (`analyze_story.py`)
  * the Streamlit application (`app.py`)
  * the FastAPI server, feature definitions and training script (`server/`)
* **Debugging:** diagnosing errors and compatibility issues across library
  versions.
* **Data analysis:** computing and checking matched-period comparisons,
  decline and recovery measures, and model evaluation metrics.
* **Testing:** writing and running automated tests and fresh-environment
  checks.
* **Documentation:** drafting this README, the findings report and the test
  reports.

Not everything in this repository was written manually or without AI
assistance. The project's direction, framing decisions and final review were
the author's responsibility.

### Automated checks performed

The verification described below is documented in the repository's reports.

| Area | Checks | Where documented |
|---|---|---|
| **Data pipeline** | Totals reconciled across all prepared tables; duplicates removed; calendar completeness; month-boundary gaps flagged. Status WARN, 0 failures. | `data/processed/validation_report.md`, `provenance.json` |
| **Analysis consistency** | The app's **Data checks** panel recomputes five key results (yearly totals, decline and recovery dates, peak-hour figures, map coverage, monthly totals) and compares them with the analysis outputs. All five pass. | Tab 5; `analysis/app_test_report.md` |
| **Streamlit application** | Automated app tests across 24 interaction scenarios (filters, colour modes, tab controls) with no exceptions, plus screenshot review of all tabs. | `analysis/app_test_report.md` |
| **Model evaluation** | Chronological split; held-out test metrics; comparison with three baselines; calibration analysis; permutation importance; retraining reproduced identical metrics. | `analysis/model_test_report.md`, `server/model/model_metadata.json` |
| **Client–server communication** | 13 endpoint tests passing, including eight invalid inputs returning HTTP 422. A real prediction was sent through the Streamlit client to the running server, and the offline-server behaviour was checked. Both programs were also run from a clean copy of the repository files in fresh environments. | `analysis/model_test_report.md` |

Automated checks confirm internal consistency and correct behaviour. They do
not replace human judgement about whether the analysis answers the research
question appropriately.

### Personal Reflection

I used AI tools, including Claude and ChatGPT, to help me write and organize the code for this project. AI also assisted me with debugging and running tests on the data-processing pipeline, machine-learning model, FastAPI backend, and Streamlit client. I used these tools to test the communication between the client and server, check that the API endpoints worked correctly, and verify the model's results. AI helped me develop and test the application more efficiently, while I guided the project requirements and reviewed the findings.

---

## Data Source, Attribution and Licensing

* **Trip data:** Capital Bikeshare System Data, <https://capitalbikeshare.com/system-data>.
  * Monthly files: `https://s3.amazonaws.com/capitalbikeshare-data/YYYYMM-capitalbikeshare-tripdata.zip`,
    January 2024 to October 2026 (34 files).
* **Licence:** the data is used under the Capital Bikeshare Data License
  Agreement, <https://capitalbikeshare.com/data-license-agreement>. The URL,
  ETag and SHA-256 checksum of every source file are recorded in
  `data/processed/provenance.json`. This project is an independent academic
  analysis and is not affiliated with or endorsed by Capital Bikeshare.
* **Pricing context:** Capital Bikeshare, "2025 price update",
  <https://capitalbikeshare.com/blog/2025priceupdate>.
* **Jurisdiction boundaries** (analysis step only): US Census Bureau
  cartographic boundary file, states, 2023.
* **Basemap tiles** in the Geography tab: © OpenStreetMap contributors,
  © CARTO.
* **Holidays:** US federal holiday calendar from pandas
  (`USFederalHolidayCalendar`).
