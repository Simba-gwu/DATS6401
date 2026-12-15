# App validation and test report: Phase 3

**App:** `final_project/app.py`
**Test date:** 2026-12-14
**Environment:** conda `dataviz`, Python 3.12, streamlit 1.62.0, plotly 7.0.0, pandas 3.0.5.

## 1. Startup

| Test | Result |
|---|---|
| `python -m streamlit run final_project/app.py` from the repository root | Starts; `/_stcore/health` returns `ok` |
| Headless run of the full script (`streamlit.testing.v1.AppTest`), default settings | 0 exceptions, 0 error messages, 5 tabs rendered |
| `py_compile` | Pass |
| Network use when the app runs | None from Python. Only the browser loads basemap tiles (CARTO/OSM) for the map. |
| Missing-data handling | If the prepared files cannot be loaded, the app shows an error panel with the rebuild commands and stops cleanly. |

## 2. Interaction tests

Each test changes one or more controls and re-runs the script headlessly. All 24 passed with no exceptions.

| Area | Cases |
|---|---|
| Sidebar | bike type = classic, e-bike; grayscale mode; member only + "all trips" line; casual only; **no category selected** (falls back to both, with a notice) |
| Tab 1 | "Average trips per day" measure |
| Tab 2 | period 2024 and 2025, each with "Share of the day's trips" |
| Tab 3 | 3-month rolling YoY; per-day YoY; start-location chart for casual |
| Tab 4 | {member, all trips} × {2025 → 2026, 2024 → 2025} × {% change, change in starts}; minimum-starts slider at 5,000; Maryland only; **no jurisdiction selected** (falls back to all) |
| Combined | classic bikes + grayscale + casual only |

## 3. Numeric validation (the "Data checks" panel, Tab 5)

The app recomputes its numbers from `data/processed/` and compares them with the
Phase 2 outputs. All checks pass.

| Check | Passed |
|---|---|
| Jan–Oct totals by year and category = `analysis/yearly_jan_oct.csv` | ✅ |
| Decline start and end, trough month, recovery month and Aug–Oct 2026 vs 2024 = `analysis/decline_recovery_summary.csv` | ✅ |
| Weekday AM-peak trips per weekday = `analysis/weekday_peak_summary.csv` | ✅ |
| Map grid starts = all Jan–Oct trips (nothing is missing from the map) | ✅ |
| Monthly totals = pipeline valid trips (17,871,304) | ✅ |

**Spot checks.** I compared the text rendered in the headless run with
`story_findings.md`. They match:

* Jan–Oct 2025: 5,784,528 trips
* members: −61.8% in Aug 2025 for trips started away from a station
* member trips started at a station: above the prior year in 21 of 22 months
* casual classic-bike trips: −44.8%

The casual weekend-to-weekday ratio for 2026 is 1.404974 at full precision.
The app shows 1.40×. `story_findings.md` showed 1.41 because it re-rounded the
4-decimal CSV value (1.4050). It now shows 1.40.

**Rounding rule, used everywhere:** round once, from the unrounded value, to
the precision shown.

## 4. Visual review

I rendered and reviewed screenshots of every tab in headless Chrome at 1440 px
wide, in colour and grayscale modes.

**Issues found and fixed during review:**

* The header kicker was hidden under the Streamlit toolbar.
* The Tab 1 "Peak" label collided with the line's end label.
* The Tab 2 legend overlapped the subplot title.
* The Tab 3 event label covered the facet title.
* The Tab 3 end labels were clipped.
* The "2024 level" label sat on the data lines.
* The Tab 5 end labels overlapped; a label-spreading step was added.
* The Tab 4 tables were truncated and are now stacked full width, with number
  formatting.
* Streamlit's default red accent competed with the red "decline" colour. It is
  now replaced by the app-level theme.

**Headless rendering note.** The map needs WebGL. In headless Chrome *without*
GPU emulation it renders blank; with software WebGL it renders correctly. Normal
desktop browsers are not affected.

## 5. Known limitations of the app

* **Bike-type filter scope.** The map and the start-location chart always use
  all bikes. The processed grid is not split by bike type, and the
  start-location chart compares bike types itself. Both captions say so.
* **Heatmap scales.** Each heatmap has its own colour scale because the two
  categories differ in volume. The caption tells readers to compare shapes, not
  colours.
* **Event markers.** Only one event is marked: the 1 Aug 2025 price change,
  sourced from Capital Bikeshare. No other events were verified, so none were
  added.

## 6. Phase 4: deployment-readiness audit (2026-12-14)

**Clean-room test.** I copied only the files git would upload (63 files, 4.8 MB)
into an empty folder. I created a new virtual environment there, installed only
`final_project/requirements.txt`, and ran the app from that folder's root, which
is how Community Cloud runs it. pip resolved streamlit 1.68.0, plotly 7.2.0,
pandas 3.1.2, pyarrow 26.0.1, numpy 2.5.5 and Python 3.12.13.

| Check | Result |
|---|---|
| Startup and health endpoint | `ok` |
| Default run: exceptions / error messages | 0 / 0 |
| 24 interaction scenarios | All pass |
| Data checks panel | 5 / 5 pass |
| Server log warnings (after the fix below) | 0 |
| Peak memory, full headless run | about 240 MB |
| Re-test under local streamlit 1.62.0 | All pass |

**Problems found and fixed.**

1. `geopandas` was in the deployment requirements but the app does not use it.
   It moved to `requirements-analysis.txt`. Upper bounds were added
   (`streamlit<2`, `plotly<8`, `pandas<4`).
2. pandas 3.1 deprecates `Series.dt.dayofweek`. It is replaced with
   `dt.day_of_week` (5 places), which removes all warnings.
3. Fixed wording that was only true under the default filters:
   * Tab 1 said "The 2025 gain came from member trips", even when that change
     was negative.
   * Tab 5 headings "Two trajectories", "Different timing" and "Similar rebound
     speed" are now neutral or computed.
   * "mostly a shift in where e-bike trips started" implied that riders switched
     behaviour. It now reads "concentrated in e-bike trips that started away
     from a station".
4. Rounding. The weekend/weekday ratio was 1.40 in the app and 1.41 in the
   report; the true value is 1.404974. The report now says 1.40, and the rule
   "round once, from unrounded values" is documented. No other reported number
   sits on a rounding boundary.
5. Geography now carries a prominent notice that bike type is not broken down
   and the sidebar bike filter does not apply there.
6. Accessibility: data tables were added for the start-hour chart, the
   heatmaps, every map cell, and the 2026 baseline chart. Every chart now has a
   table.
7. Two Tab 4 controls were clipped under Streamlit 1.68, so the column widths
   were adjusted.

**Not changed (by design).** No FastAPI or other server, no machine learning,
no runtime downloads. The map's basemap tiles load in the visitor's browser.

## 7. Update: Tab 6 and the FastAPI server (2026-12-14)

Section 6 said "no FastAPI, no machine learning". That is no longer true. The
course's written requirements call for a FastAPI server that serves a trained
model, and a Streamlit client that calls it. Both were added without changing
tabs 1–5:

* `final_project/server/`: the trained model, `server.py`, the training script
  and endpoint tests.
* Tab 6 "Demand Predictor" in `app.py`.

Model performance and the client–server tests are in `model_test_report.md`.
Tabs 1–5 were re-tested after the change: the 24 interaction scenarios pass
and the 5 data checks are `True`.
