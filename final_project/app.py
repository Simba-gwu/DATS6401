"""DC Mobility Intelligence: Two Cities, Two Trajectories.

DATS 6401 final project. A Streamlit app built on Capital Bikeshare trip history,
January 2024 – October 2026.

Run from the repository root:
    python -m streamlit run final_project/app.py

The app reads only the prepared tables in final_project/data/processed/ and the
Phase 2 outputs in final_project/analysis/. It never downloads raw trip files.

Tab 6 (Demand Predictor) is a client for the FastAPI server in final_project/server/.
It sends requests to API_URL (environment variable or Streamlit secret; default
http://localhost:8000). Start the server first:
    python -m uvicorn server:app --app-dir final_project/server --port 8000
Tabs 1-5 work without the server.
Every number shown in the text is computed from those tables when the app runs.
The "Data checks" panel in the last tab compares the app's own calculations
with the Phase 2 analysis outputs.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from pandas.tseries.holiday import USFederalHolidayCalendar
from plotly.subplots import make_subplots

st.set_page_config(page_title="DC Mobility Intelligence", page_icon="🚲", layout="wide",
                   initial_sidebar_state="expanded")

BASE = Path(__file__).resolve().parent
PROCESSED = BASE / "data" / "processed"
ANALYSIS = BASE / "analysis"

RIDERS = ("member", "casual")
LABEL = {"member": "Member", "casual": "Casual", "all": "All trips"}
BIKES = {"All bikes": "all", "Classic bikes": "classic_bike", "E-bikes": "electric_bike"}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
WINDOW = list(range(1, 11))        # January–October: the matched comparison period
AM_PEAK, PM_PEAK = (7, 8, 9), (16, 17, 18)
FONT = "Inter, 'Segoe UI', -apple-system, BlinkMacSystemFont, Helvetica, Arial, sans-serif"
PRICE_SOURCE = "https://capitalbikeshare.com/blog/2025priceupdate"
EVENTS = [{
    "date": "2025-08-01",
    "short": "Aug 1, 2025: new prices",
    "detail": ("Capital Bikeshare's announced price changes took effect on August 1, 2025. "
               "Examples: annual membership $95 to $120; members' e-bike rate $0.10 to $0.15 per minute; "
               "non-member e-bike rate $0.15 to $0.35 per minute. The announcement says the $2 member fee "
               "for parking an e-bike outside a station did not change."),
}]

# ------------------------------------------------------------------ themes
# Colour theme: validated with the dataviz palette checker (CVD separation and
# normal-vision floors pass). Orange, aqua and yellow are below 3:1 contrast on
# white, so every chart also has direct labels or a data table.
THEMES = {
    "Colour (colour-blind safe)": {
        "member": "#257de0", "casual": "#f47230", "all": "#4d4d4d",
        "member_ramp": ["#9dc8f7", "#519ced", "#0f4a96"], "casual_ramp": ["#f9c3a4", "#f47230", "#a8461c"],
        "seg": {"e_station": "#6a4ce2", "e_dockless": "#00b894", "classic": "#f2a600"},
        "diverging": [[0, "#9b1c1f"], [0.25, "#ec4647"], [0.5, "#efefef"], [0.75, "#519ced"], [1, "#0f4a96"]],
        "seq": {"member": ["#f3f8fe", "#9dc8f7", "#257de0", "#0e3d7e"],
                "casual": ["#fff6f0", "#f9c3a4", "#f47230", "#7a300f"]},
        "dash": {"member": "solid", "casual": "solid"},
        "accent": "#0f4a96", "hyp": "#a15c00", "shade": "rgba(236,70,71,0.10)", "win": "rgba(37,125,224,0.07)",
        "map_note": "Red = fewer starts, grey = little change, blue = more starts.",
    },
    "Grayscale / print": {
        "member": "#1a1a1a", "casual": "#8c8c8c", "all": "#4d4d4d",
        "member_ramp": ["#c4c4c4", "#7a7a7a", "#1a1a1a"], "casual_ramp": ["#d9d9d9", "#a6a6a6", "#595959"],
        "seg": {"e_station": "#1a1a1a", "e_dockless": "#7a7a7a", "classic": "#b8b8b8"},
        "diverging": [[0, "#111111"], [0.5, "#bdbdbd"], [1, "#f7f7f7"]],
        "seq": {"member": ["#ffffff", "#bdbdbd", "#636363", "#111111"],
                "casual": ["#ffffff", "#bdbdbd", "#636363", "#111111"]},
        "dash": {"member": "solid", "casual": "dash"},
        "accent": "#333333", "hyp": "#333333", "shade": "rgba(0,0,0,0.08)", "win": "rgba(0,0,0,0.05)",
        "map_note": "Dark = fewer starts, light = more starts (lightness increases with % change).",
    },
}
SYMBOL = {"member": "circle", "casual": "diamond", "all": "square"}
YEAR_DASH = {2024: "dot", 2025: "dash", 2026: "solid"}


# ------------------------------------------------------------------ helpers
def fmt_int(x) -> str:
    return "–" if pd.isna(x) else f"{int(round(x)):,}"


def fmt_pct(x, digits=1, signed=True) -> str:
    if pd.isna(x):
        return "–"
    return f"{x:+.{digits}f}%" if signed else f"{x:.{digits}f}%"


def fmt_compact(x) -> str:
    return f"{x / 1e6:.2f}M" if abs(x) >= 1e6 else f"{x / 1e3:.0f}K" if abs(x) >= 1e4 else fmt_int(x)


def month_label(m: str) -> str:
    p = pd.Period(m, "M")
    return f"{MONTHS[p.month - 1]} {p.year}"


def pct(new, old):
    return 100.0 * (new - old) / old


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    """Plain numpy dtypes (the parquet files use nullable/pyarrow types)."""
    for col in df.columns:
        dt = str(df[col].dtype)
        if dt in ("Int64", "int64[pyarrow]", "Int32", "Int16", "Int8"):
            df[col] = df[col].astype("int64")
        elif dt in ("Float64",):
            df[col] = df[col].astype("float64")
        elif dt in ("string", "str") or dt.startswith("string"):
            df[col] = df[col].astype(object)
        elif dt == "boolean":
            df[col] = df[col].astype(bool)
    return df


# ------------------------------------------------------------------ data
@st.cache_data(show_spinner="Loading prepared data…")
def load_data() -> dict:
    d = {
        "monthly": _clean(pd.read_parquet(PROCESSED / "monthly_summary.parquet")),
        "daily": _clean(pd.read_parquet(PROCESSED / "daily_trips.parquet",
                                        columns=["date", "member_casual", "rideable_type", "trips"])),
        "hourly": _clean(pd.read_parquet(PROCESSED / "hourly_trips.parquet")),
        "hist": _clean(pd.read_parquet(PROCESSED / "duration_hist_monthly.parquet")),
        "stations": _clean(pd.read_parquet(PROCESSED / "stations.parquet")),
        "activity": _clean(pd.read_parquet(PROCESSED / "station_activity_monthly.parquet",
                                           columns=["month", "station_id", "departures"])),
        "grid": pd.read_csv(ANALYSIS / "grid_all_starts_change.csv"),
        "jur": pd.read_csv(ANALYSIS / "jurisdiction_all_starts.csv"),
        "ref_yearly": pd.read_csv(ANALYSIS / "yearly_jan_oct.csv"),
        "ref_decline": pd.read_csv(ANALYSIS / "decline_recovery_summary.csv"),
        "ref_peaks": pd.read_csv(ANALYSIS / "weekday_peak_summary.csv"),
        "calendar": pd.read_csv(PROCESSED / "calendar_coverage.csv"),
        "provenance": json.loads((PROCESSED / "provenance.json").read_text(encoding="utf-8")),
        "validation": json.loads((PROCESSED / "validation_report.json").read_text(encoding="utf-8")),
    }
    # Label each 0.01-degree cell with its busiest station (Jan–Oct departures, all years).
    act = d["activity"]
    act = act.loc[act["month"].str[5:].astype(int).isin(WINDOW)]
    vol = act.groupby("station_id")["departures"].sum().rename("departures").reset_index()
    stn = d["stations"].merge(vol, on="station_id", how="inner").dropna(subset=["lat", "lon"])
    stn["cell"] = stn["lat"].round(2).map("{:.2f}".format) + "_" + stn["lon"].round(2).map("{:.2f}".format)
    top = stn.sort_values("departures", ascending=False).groupby("cell").agg(
        top_station=("station_name", "first"), stations_in_cell=("station_id", "size")).reset_index()
    g = d["grid"]
    g["cell"] = g["lat"].map("{:.2f}".format) + "_" + g["lon"].map("{:.2f}".format)
    g = g.merge(top, on="cell", how="left")
    g["stations_in_cell"] = g["stations_in_cell"].fillna(0).astype(int)
    g["top_station"] = g["top_station"].fillna("No station in this cell (dockless starts only)")
    for y in (2024, 2025, 2026):
        g[f"all_{y}"] = g[f"member_{y}"] + g[f"casual_{y}"]
    d["grid"] = g
    return d


@st.cache_data
def monthly_long(bike: str) -> pd.DataFrame:
    m = load_data()["monthly"]
    if bike != "all":
        m = m.loc[m["rideable_type"] == bike]
    cols = ["trips", "trips_with_start_station"]
    g = m.groupby(["month", "year", "month_num", "member_casual"], as_index=False)[cols].sum()
    tot = g.groupby(["month", "year", "month_num"], as_index=False)[cols].sum().assign(member_casual="all")
    g = pd.concat([g, tot], ignore_index=True).rename(columns={"member_casual": "rider"})
    g["date"] = pd.to_datetime(g["month"])
    g["days"] = g["date"].dt.days_in_month
    g["per_day"] = g["trips"] / g["days"]
    return g.sort_values(["rider", "date"]).reset_index(drop=True)


@st.cache_data
def yoy_long(bike: str) -> pd.DataFrame:
    """Same calendar month one year earlier is always the denominator."""
    g = monthly_long(bike).copy()
    prior = g[["year", "month_num", "rider", "trips", "days", "trips_with_start_station"]].assign(year=lambda x: x["year"] + 1) \
        .rename(columns={"trips": "prior", "days": "prior_days", "trips_with_start_station": "prior_station"})
    y = g.merge(prior, on=["year", "month_num", "rider"], how="inner")
    y["yoy"] = pct(y["trips"], y["prior"])
    y["yoy_day"] = pct(y["trips"] / y["days"], y["prior"] / y["prior_days"])
    y["yoy_station"] = pct(y["trips_with_start_station"], y["prior_station"])
    base = g.loc[g["year"] == 2024, ["month_num", "rider", "trips"]].rename(columns={"trips": "t2024"})
    y = y.merge(base, on=["month_num", "rider"], how="left")
    y["index24"] = 100 * y["trips"] / y["t2024"]
    g["r3"] = g.groupby("rider")["trips"].transform(lambda s: s.rolling(3).sum())
    r3p = g[["year", "month_num", "rider", "r3"]].assign(year=lambda x: x["year"] + 1).rename(columns={"r3": "r3_prior"})
    y = y.merge(g[["year", "month_num", "rider", "r3"]], on=["year", "month_num", "rider"]) \
         .merge(r3p, on=["year", "month_num", "rider"], how="left")
    y["yoy_r3"] = pct(y["r3"], y["r3_prior"])
    return y.sort_values(["rider", "date"]).reset_index(drop=True)


def decline_summary(y: pd.DataFrame, rider: str) -> dict:
    """Apply the project definitions (same rules as analyze_story.py)."""
    s = y.loc[y["rider"] == rider].sort_values("date").reset_index(drop=True)
    out = {"rider": rider, "sustained": False}
    if s.empty:
        return out
    neg = s["yoy"] < 0
    run_id = (neg != neg.shift()).cumsum()
    runs = s.loc[neg].groupby(run_id[neg]).agg(start=("month", "first"), end=("month", "last"), n=("month", "size"))
    out["runs"] = runs.loc[runs["n"] >= 3].to_dict(orient="records")
    sustained = runs.loc[runs["n"] >= 3]
    y26 = s.loc[s["year"] == 2026]
    late = y26.loc[y26["month_num"].between(8, 10)]
    out.update({
        "latest_month": s["month"].iloc[-1], "latest_yoy": s["yoy"].iloc[-1], "latest_index24": s["index24"].iloc[-1],
        "months26_ge_2024": int((y26["index24"] >= 100).sum()), "months26_ge_2025": int((y26["yoy"] >= 0).sum()),
        "n26": len(y26),
        "aug_oct_vs_2025": pct(late["trips"].sum(), late["prior"].sum()) if len(late) else np.nan,
        "aug_oct_vs_2024": pct(late["trips"].sum(), late["t2024"].sum()) if len(late) else np.nan,
        "best26_index": y26["index24"].max() if len(y26) else np.nan,
        "best26_month": y26.loc[y26["index24"].idxmax(), "month"] if len(y26) else None,
    })
    if sustained.empty:
        return out
    first = sustained.iloc[0]
    seg = s.loc[(s["month"] >= first["start"]) & (s["month"] <= first["end"])]
    trough = seg.loc[seg["yoy"].idxmin()]
    seg3 = s.loc[(s["month"] >= first["start"]) & (s["month"] <= first["end"])].dropna(subset=["yoy_r3"])
    after = s.loc[s["month"] > first["end"]].reset_index(drop=True)
    rec = None
    for i in range(len(after) - 1):
        if after.loc[i, "yoy"] >= 0 and after.loc[i + 1, "yoy"] >= 0:
            rec = after.loc[i, "month"]
            break
    out.update({
        "sustained": True, "start": first["start"], "end": first["end"], "n": int(first["n"]),
        "trough_month": trough["month"], "trough": trough["yoy"],
        "trough_r3": seg3["yoy_r3"].min() if len(seg3) else np.nan,
        "trough_r3_month": seg3.loc[seg3["yoy_r3"].idxmin(), "month"] if len(seg3) else None,
        "lost": int((seg["trips"] - seg["prior"]).sum()),
        "recovered_prior": rec,
        "pp_trough_to_latest": s["yoy"].iloc[-1] - trough["yoy"],
    })
    return out


@st.cache_data
def janoct(bike: str) -> pd.DataFrame:
    g = monthly_long(bike)
    w = g.loc[g["month_num"].isin(WINDOW)]
    t = w.groupby(["year", "rider"], as_index=False).agg(trips=("trips", "sum"), days=("days", "sum"))
    t["per_day"] = t["trips"] / t["days"]
    return t


def holidays() -> set:
    return set(USFederalHolidayCalendar().holidays("2024-01-01", "2026-10-31"))


@st.cache_data
def hourly_profile(bike: str, year: int) -> pd.DataFrame:
    """Average trips per calendar day at each start hour, weekdays vs weekends/holidays."""
    h = load_data()["hourly"]
    h = h.loc[(h["date"].dt.year == year) & h["date"].dt.month.isin(WINDOW)]
    if bike != "all":
        h = h.loc[h["rideable_type"] == bike]
    h = h.groupby(["date", "hour", "member_casual"], as_index=False)["trips"].sum()
    hol = holidays()
    h["day_type"] = np.where(h["date"].isin(hol) | (h["date"].dt.day_of_week >= 5), "Weekend or holiday", "Weekday")
    cal = pd.DataFrame({"date": pd.date_range(f"{year}-01-01", f"{year}-10-31")})
    cal["day_type"] = np.where(cal["date"].isin(hol) | (cal["date"].dt.day_of_week >= 5), "Weekend or holiday", "Weekday")
    ndays = cal.groupby("day_type").size().rename("days").reset_index()
    p = h.groupby(["member_casual", "day_type", "hour"], as_index=False)["trips"].sum().merge(ndays, on="day_type")
    p["per_day"] = p["trips"] / p["days"]
    p["share"] = 100 * p["trips"] / p.groupby(["member_casual", "day_type"])["trips"].transform("sum")
    return p


@st.cache_data
def dow_hour(bike: str, year: int) -> pd.DataFrame:
    h = load_data()["hourly"]
    h = h.loc[(h["date"].dt.year == year) & h["date"].dt.month.isin(WINDOW)]
    if bike != "all":
        h = h.loc[h["rideable_type"] == bike]
    h = h.assign(dow=h["date"].dt.day_of_week).groupby(["member_casual", "dow", "hour"], as_index=False)["trips"].sum()
    cal = pd.Series(pd.date_range(f"{year}-01-01", f"{year}-10-31")).dt.day_of_week.value_counts().rename("days")
    h = h.merge(cal, left_on="dow", right_index=True)
    h["per_day"] = h["trips"] / h["days"]
    return h


@st.cache_data
def day_types(bike: str) -> pd.DataFrame:
    d = load_data()["daily"]
    d = d.loc[d["date"].dt.month.isin(WINDOW)]
    if bike != "all":
        d = d.loc[d["rideable_type"] == bike]
    d = d.groupby(["date", "member_casual"], as_index=False)["trips"].sum()
    hol = holidays()
    d["day_type"] = np.where(d["date"].isin(hol), "Federal holiday", np.where(d["date"].dt.day_of_week >= 5, "Weekend", "Weekday"))
    d["year"] = d["date"].dt.year
    g = d.groupby(["year", "member_casual", "day_type"]).agg(trips=("trips", "sum"), days=("date", "nunique")).reset_index()
    g["per_day"] = g["trips"] / g["days"]
    return g


@st.cache_data
def median_duration(bike: str, year: int) -> dict:
    h = load_data()["hist"]
    h = h.loc[(h["month"].str[:4].astype(int) == year) & h["month"].str[5:].astype(int).isin(WINDOW)]
    if bike != "all":
        h = h.loc[h["rideable_type"] == bike]
    out = {}
    for r, g in h.groupby("member_casual"):
        s = g.groupby("duration_bin_min")["trips"].sum().sort_index()
        out[r] = int(s.index[(s.cumsum() >= s.sum() / 2).argmax()])
    return out


@st.cache_data
def segments(rider: str) -> pd.DataFrame:
    """Monthly trips split by bike type and whether the trip started at a station."""
    m = load_data()["monthly"]
    if rider != "all":
        m = m.loc[m["member_casual"] == rider]
    g = m.groupby(["month", "rideable_type"], as_index=False)[["trips", "trips_with_start_station"]].sum()
    c = g.loc[g["rideable_type"] == "classic_bike"].set_index("month")
    e = g.loc[g["rideable_type"] == "electric_bike"].set_index("month")
    out = pd.DataFrame({
        "classic": c["trips"],
        "classic_no_station": c["trips"] - c["trips_with_start_station"],
        "e_station": e["trips_with_start_station"],
        "e_dockless": e["trips"] - e["trips_with_start_station"],
    }).fillna(0).reset_index()
    out["date"] = pd.to_datetime(out["month"])
    out["total"] = out["classic"] + out["e_station"] + out["e_dockless"]
    out["station_share"] = 100 * (out["classic"] - out["classic_no_station"] + out["e_station"]) / out["total"]
    return out


@st.cache_data
def grid_geojson() -> dict:
    g = load_data()["grid"]
    feats = []
    for cell, lat, lon in g[["cell", "lat", "lon"]].itertuples(index=False):
        h = 0.005
        feats.append({"type": "Feature", "id": cell, "properties": {},
                      "geometry": {"type": "Polygon", "coordinates": [[
                          [lon - h, lat - h], [lon + h, lat - h], [lon + h, lat + h], [lon - h, lat + h], [lon - h, lat - h]]]}})
    return {"type": "FeatureCollection", "features": feats}


# ------------------------------------------------------------------ presentation helpers
def css(theme: dict) -> None:
    st.markdown(f"""
<style>
  html, body, [class*="css"], .stMarkdown, .stText {{ font-family: {FONT}; }}
  .block-container {{ padding-top: 3.4rem; padding-bottom: 3rem; max-width: 1380px; }}
  h1, h2, h3, h4 {{ letter-spacing: -0.01em; color: #191919; }}
  h3 {{ margin-top: .6rem; }}
  .hero {{ border-bottom: 1px solid #e3e3e3; padding: .2rem 0 1rem 0; margin-bottom: .6rem; }}
  .hero .kicker {{ text-transform: uppercase; font-size: .78rem; letter-spacing: .09em; color: #5f6368; font-weight: 650; }}
  .hero h1 {{ font-size: 2.15rem; line-height: 1.15; margin: .15rem 0 .25rem 0; padding: 0; }}
  .hero .sub {{ font-size: 1.18rem; color: #333; margin-bottom: .45rem; }}
  .hero .q {{ font-size: .98rem; color: #333; max-width: 980px; }}
  .kpi {{ border: 1px solid #e3e3e3; border-radius: 10px; padding: .75rem .95rem; background: #fff; height: 100%; }}
  .kpi .l {{ font-size: .76rem; color: #5f6368; text-transform: uppercase; letter-spacing: .05em; font-weight: 600; }}
  .kpi .v {{ font-size: 1.55rem; font-weight: 680; color: #191919; font-variant-numeric: tabular-nums; line-height: 1.25; }}
  .kpi .s {{ font-size: .84rem; color: #5f6368; }}
  .kpi .sw {{ display: inline-block; width: .7rem; height: .7rem; border-radius: 2px; margin-right: .35rem; vertical-align: baseline; }}
  .note {{ border-left: 4px solid #999; padding: .55rem .9rem; border-radius: 6px; background: #f7f8fa; margin: .35rem 0 .7rem 0; font-size: .95rem; }}
  .note .tag {{ font-size: .7rem; font-weight: 750; text-transform: uppercase; letter-spacing: .07em; margin-right: .5rem; }}
  .note.observed {{ border-left-color: {theme['accent']}; }}
  .note.observed .tag {{ color: {theme['accent']}; }}
  .note.hypothesis {{ border-left-color: {theme['hyp']}; background: #fffaf3; }}
  .note.hypothesis .tag {{ color: {theme['hyp']}; }}
  .note.caution {{ border-left-color: #777; }}
  .note.caution .tag {{ color: #555; }}
  .chart-title {{ font-size: 1.08rem; font-weight: 650; margin: .4rem 0 0 0; color: #191919; }}
  .chart-sub {{ font-size: .88rem; color: #5f6368; margin: 0 0 .2rem 0; }}
  .stTabs [data-baseweb="tab-list"] {{ gap: .25rem; }}
  .stTabs [data-baseweb="tab"] {{ font-weight: 600; padding: .5rem .9rem; }}
  [data-testid="stTab"] p {{ font-weight: 600; }}
  [data-testid="stTab"][aria-selected="true"] p {{ color: {theme['accent']} !important; }}
  .stTabs .react-aria-SelectionIndicator {{ background-color: {theme['accent']} !important; }}
  [data-baseweb="tag"] {{ background-color: {theme['accent']} !important; }}
  .stButtonGroup button[data-selected="true"] {{ color: {theme['accent']} !important;
      border-color: {theme['accent']} !important; background: rgba(15,74,150,0.07) !important; }}
  .stButtonGroup button[data-selected="true"] p {{ color: {theme['accent']} !important; }}
  .src {{ font-size: .82rem; color: #5f6368; }}
</style>""", unsafe_allow_html=True)


def note(kind: str, text: str) -> None:
    tag = {"observed": "Observed in the data", "hypothesis": "Hypothesis — not tested", "caution": "Caution"}[kind]
    icon = {"observed": "●", "hypothesis": "?", "caution": "!"}[kind]
    st.markdown(f'<div class="note {kind}"><span class="tag">{icon} {tag}</span>{text}</div>', unsafe_allow_html=True)


def kpi(label: str, value: str, sub: str = "", swatch: str | None = None) -> None:
    sw = f'<span class="sw" style="background:{swatch}"></span>' if swatch else ""
    st.markdown(f'<div class="kpi"><div class="l">{sw}{label}</div><div class="v">{value}</div>'
                f'<div class="s">{sub}</div></div>', unsafe_allow_html=True)


def chart_title(title: str, sub: str = "") -> None:
    st.markdown(f'<div class="chart-title">{title}</div>' + (f'<div class="chart-sub">{sub}</div>' if sub else ""),
                unsafe_allow_html=True)


def style(fig: go.Figure, height: int = 420, legend: bool = True) -> go.Figure:
    fig.update_layout(
        template="plotly_white", height=height, margin=dict(l=8, r=16, t=36 if legend else 12, b=8),
        font=dict(family=FONT, size=13, color="#191919"),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0, title=None, font=dict(size=12.5)),
        showlegend=legend, hoverlabel=dict(bgcolor="white", font_size=13, font_family=FONT, bordercolor="#ccc"),
        plot_bgcolor="white", paper_bgcolor="white", hovermode="closest",
    )
    fig.update_xaxes(showgrid=False, linecolor="#bdbdbd", ticks="outside", tickcolor="#bdbdbd")
    fig.update_yaxes(gridcolor="#ececec", zeroline=False, linecolor="#bdbdbd")
    return fig


def add_event(fig: go.Figure, label: str = "Aug 1, 2025: new prices (context)") -> None:
    for ev in EVENTS:
        fig.add_shape(type="line", x0=ev["date"], x1=ev["date"], y0=0, y1=1, yref="paper", xref="x",
                      line=dict(color="#444", width=1.4, dash="dot"), layer="above")
        fig.add_annotation(x=ev["date"], y=1.0, yref="paper", xref="x", text=label, showarrow=False,
                           xanchor="left", yanchor="top", xshift=4, yshift=-2, font=dict(size=11, color="#444"),
                           bgcolor="rgba(255,255,255,0.85)")


def spread(values: dict, gap: float) -> dict:
    """Nudge end-of-line label positions apart so they never overlap (keeps order)."""
    items = sorted(values.items(), key=lambda kv: kv[1])
    out, last = {}, None
    for k_, v in items:
        v = v if last is None else max(v, last + gap)
        out[k_], last = v, v
    return out


def show_plot(fig: go.Figure, key: str) -> None:
    st.plotly_chart(fig, width="stretch", key=key,
                    config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"],
                            "toImageButtonOptions": {"format": "png", "scale": 2}})


def table(df: pd.DataFrame, label: str = "Show data table", key: str | None = None) -> None:
    with st.expander(label):
        st.dataframe(df, hide_index=True, width="stretch", key=key)


# ================================================================== app
try:
    D = load_data()
except Exception as error:  # missing or unreadable prepared data
    st.error("The prepared data could not be loaded. Run the pipeline and the analysis script first.")
    st.code("python final_project/prepare_data.py\npython final_project/analyze_story.py\n"
            "python -m streamlit run final_project/app.py", language="bash")
    with st.expander("Error details"):
        st.exception(error)
    st.stop()

# ---- sidebar: global controls
with st.sidebar:
    st.markdown("### Controls")
    rider_sel = st.multiselect("Trip categories", options=list(RIDERS), default=list(RIDERS),
                               format_func=lambda r: LABEL[r],
                               help="Member and casual are payment/subscription categories, not trip purposes.")
    if not rider_sel:
        st.info("Select at least one category. Showing both.")
        rider_sel = list(RIDERS)
    show_total = st.toggle("Also show all trips combined", value=False)
    bike_label = st.radio("Bike type", list(BIKES), index=0, horizontal=False,
                          help="Applies to trend, pattern, divergence and recovery charts. "
                               "The map and the start-location chart use all bikes.")
    bike = BIKES[bike_label]
    theme_name = st.radio("Colour mode", list(THEMES), index=0,
                          help="Grayscale uses line styles and lightness instead of hue, for printing.")
    T = THEMES[theme_name]
    st.divider()
    prov = D["provenance"]
    st.markdown(f"<div class='src'><b>Data:</b> Capital Bikeshare trip history, "
                f"{prov['coverage']['first_trip_date']} to {prov['coverage']['last_trip_date']}. "
                f"{fmt_int(prov['coverage']['valid_trips_in_window'])} valid trips in "
                f"{len(prov['files'])} monthly files.<br><b>Pipeline validation:</b> "
                f"{D['validation']['overall_status'].upper()} (no failures).<br>"
                f"<a href='{prov['source_page']}'>Source</a> · <a href='{prov['license']}'>License</a></div>",
                unsafe_allow_html=True)

css(T)
COL = {"member": T["member"], "casual": T["casual"], "all": T["all"]}
series = list(rider_sel) + (["all"] if show_total else [])

st.markdown("""
<div class="hero">
  <div class="kicker">DC Mobility Intelligence · Capital Bikeshare, Jan 2024 – Oct 2026</div>
  <h1>Two Cities, Two Trajectories</h1>
  <div class="sub">The changing face of DC Bikeshare</div>
  <div class="q"><b>Research question.</b> How did Capital Bikeshare ridership change from 2024 through October 2026,
  and why do the patterns differ between member and casual trips? "Why" is asked as an exploratory question.
  Trip records can show <i>what</i> changed, <i>when</i> and <i>where</i>, but not what caused it. Every panel
  separates <b>observed evidence</b> from <b>hypotheses</b>.</div>
</div>""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["1 · The Record", "2 · Two Riding Patterns", "3 · The Divergence",
                                              "4 · Geography", "5 · Recovery & Insights", "6 · Demand Predictor"])

ml = monthly_long(bike)
yl = yoy_long(bike)
jo = janoct(bike)
dec = {r: decline_summary(yl, r) for r in ("member", "casual", "all")}
bike_note = "" if bike == "all" else f" ({bike_label.lower()} only)"

# ================================================================== TAB 1
with tab1:
    st.markdown("### The record: three years, compared on the same months")
    cov = prov["coverage"]
    c = st.columns(5)
    with c[0]:
        kpi("Valid trips", fmt_compact(cov["valid_trips_in_window"]), f"{fmt_int(cov['valid_trips_in_window'])} rides")
    with c[1]:
        kpi("Period", "34 months", f"{cov['first_trip_date']} → {cov['last_trip_date']}")
    with c[2]:
        kpi("Days with data", f"{int(D['calendar']['days_with_trips'].sum()):,}",
            f"of {int(D['calendar']['days_in_month'].sum()):,} calendar days")
    with c[3]:
        kpi("Stations", fmt_int(cov["stations_total"]), "all with coordinates")
    with c[4]:
        kpi("Validation", D["validation"]["overall_status"].upper(),
            f"{sum(x['status'] == 'pass' for x in D['validation']['checks'])} checks pass · 0 fail")

    tot = jo.loc[jo["rider"] == "all"].set_index("year")["trips"]
    best_year = int(tot.idxmax())
    full = ml.loc[(ml["rider"] == "all")].groupby("year")["trips"].sum()

    left, right = st.columns([2.15, 1])
    with left:
        mode = st.segmented_control("Measure", ["Monthly trips", "Average trips per day"], default="Monthly trips",
                                    key="t1_mode", help="Trips per day removes the effect of month length (28–31 days).")
        mode = mode or "Monthly trips"
        ycol = "trips" if mode == "Monthly trips" else "per_day"
        chart_title(f"{mode} by trip category{bike_note}",
                    f"Shaded band: January–October {best_year}, the highest of the three matched periods.")
        fig = go.Figure()
        fig.add_vrect(x0=f"{best_year}-01-01", x1=f"{best_year}-10-31", fillcolor=T["win"], line_width=0, layer="below")
        for r in series:
            s = ml.loc[ml["rider"] == r]
            pk = s.loc[s[ycol].idxmax()]
            end_label = LABEL[r] + (f" (peak: {month_label(pk['month'])})" if pk["month"] == s["month"].iloc[-1] else "")
            fig.add_trace(go.Scatter(
                x=s["date"], y=s[ycol], name=LABEL[r], mode="lines+markers",
                line=dict(color=COL[r], width=2.2, dash=T["dash"].get(r, "solid")),
                marker=dict(size=6, symbol=SYMBOL[r]),
                customdata=np.stack([s["month"].map(month_label), s["trips"], s["per_day"]], axis=-1),
                hovertemplate="<b>%{customdata[0]}</b> · " + LABEL[r] +
                              "<br>Trips: %{customdata[1]:,.0f}<br>Per day: %{customdata[2]:,.0f}<extra></extra>"))
            last = s.iloc[-1]
            fig.add_annotation(x=last["date"], y=last[ycol], text=end_label, showarrow=False, xanchor="left",
                               xshift=8, font=dict(size=12, color="#333"))
        # Label the highest single month of each shown series (skip if it is the last point, already labelled).
        for r in series:
            s = ml.loc[ml["rider"] == r]
            pk = s.loc[s[ycol].idxmax()]
            if pk["month"] == s["month"].iloc[-1]:
                continue
            fig.add_annotation(x=pk["date"], y=pk[ycol], text=f"Peak: {month_label(pk['month'])}",
                               showarrow=True, arrowhead=0, ax=0, ay=-26, font=dict(size=11, color="#333"),
                               bgcolor="rgba(255,255,255,0.85)")
        fig.add_annotation(x=f"{best_year}-05-31", y=1.0, yref="paper", text=f"Jan–Oct {best_year}", showarrow=False,
                           yanchor="top", font=dict(size=11, color="#555"))
        style(fig, 440)
        fig.update_yaxes(title=mode, tickformat=",.0f", rangemode="tozero")
        fig.update_xaxes(dtick="M3", tickformat="%b\n%Y", range=["2023-12-15", "2027-03-15"])
        show_plot(fig, "t1_trend")
    with right:
        chart_title("January–October totals", "The same 10 months each year (Oct 2026 is the latest complete month)")
        bars = jo.loc[jo["rider"].isin(series)].copy()
        fig = go.Figure()
        for r in series:
            b = bars.loc[bars["rider"] == r]
            fig.add_trace(go.Bar(x=b["year"].astype(str), y=b["trips"], name=LABEL[r], marker_color=COL[r],
                                 marker_line=dict(color="white", width=2),
                                 marker_pattern_shape="/" if (theme_name.startswith("Gray") and r == "casual") else "",
                                 text=b["trips"].map(fmt_compact), textposition="outside", cliponaxis=False,
                                 hovertemplate="Jan–Oct %{x} · " + LABEL[r] + "<br>%{y:,.0f} trips<extra></extra>"))
        style(fig, 440)
        fig.update_layout(barmode="group", bargap=0.25)
        fig.update_yaxes(tickformat=".2s", title="Trips, Jan–Oct")
        show_plot(fig, "t1_bars")

    a = jo.set_index(["year", "rider"])["trips"]
    peak_all = ml.loc[ml["rider"] == "all"].sort_values("trips").iloc[-1]
    note("observed",
         f"Jan–Oct {best_year} had the most trips of the three matched periods{bike_note}: "
         f"<b>{fmt_int(a[(best_year, 'all')])}</b>. Compared with Jan–Oct 2024 that is "
         f"<b>{fmt_pct(pct(a[(2025, 'all')], a[(2024, 'all')]))}</b> for 2025. Jan–Oct 2026 was "
         f"<b>{fmt_pct(pct(a[(2026, 'all')], a[(2025, 'all')]))}</b> vs 2025 and "
         f"<b>{fmt_pct(pct(a[(2026, 'all')], a[(2024, 'all')]))}</b> vs 2024. "
         f"From Jan–Oct 2024 to Jan–Oct 2025, member trips changed by "
         f"<b>{fmt_pct(pct(a[(2025, 'member')], a[(2024, 'member')]))}</b> and casual trips by "
         f"<b>{fmt_pct(pct(a[(2025, 'casual')], a[(2024, 'casual')]))}</b>.")
    note("caution",
         f"A “record” here means the highest <b>January–October</b> total. Full calendar years: 2024 = "
         f"{fmt_int(full[2024])} trips and 2025 = {fmt_int(full[2025])} trips (12 months each). 2026 has only "
         f"10 complete months, so its full-year total does not exist yet. The highest single month in the data{bike_note} is "
         f"{month_label(peak_all['month'])} ({fmt_int(peak_all['trips'])} trips), which is a different statement from "
         f"the highest January–October period.")
    st.markdown(
        "**Why compare 2024, 2025 and 2026 on matching months?** Ridership is strongly seasonal; in every year "
        "trips rise from February to the autumn. Comparing a month with the same month of another year removes "
        "most of that seasonal swing. A month-to-month rise (for example February → March) is the "
        "season, not a change in demand.")
    t = ml.loc[ml["rider"].isin(series), ["month", "rider", "trips", "days", "per_day"]].copy()
    t["rider"] = t["rider"].map(LABEL)
    t["per_day"] = t["per_day"].round(0)
    table(t.rename(columns={"month": "Month", "rider": "Category", "trips": "Trips", "days": "Days",
                            "per_day": "Trips per day"}), "Monthly data table", "t1_tbl")

# ================================================================== TAB 2
with tab2:
    st.markdown("### Two riding patterns: when member and casual trips happen")
    st.markdown("Member and casual are **payment categories**: a subscription versus a single ride or pass. "
                "They describe how a trip was paid for, not why it was made. The charts below describe "
                "*timing*, normalised to trips per calendar day so that periods with more weekend days are not favoured.")
    cc = st.columns([1, 1.5, 1.5])
    with cc[0]:
        year = st.segmented_control("Period (Jan–Oct of)", [2024, 2025, 2026], default=2026, key="t2_year") or 2026
    with cc[1]:
        measure = st.segmented_control("Show", ["Trips per day", "Share of the day's trips"],
                                       default="Trips per day", key="t2_measure") or "Trips per day"
    prof = hourly_profile(bike, year)
    ycol = "per_day" if measure == "Trips per day" else "share"
    chart_title(f"Trips by start hour, Jan–Oct {year}{bike_note}",
                "Average per calendar day. Federal holidays are grouped with weekends.")
    fig = make_subplots(rows=1, cols=2, subplot_titles=["Weekdays", "Weekends and federal holidays"],
                        shared_yaxes=True, horizontal_spacing=0.05)
    for i, dt in enumerate(["Weekday", "Weekend or holiday"], start=1):
        for r in rider_sel:
            s = prof.loc[(prof["day_type"] == dt) & (prof["member_casual"] == r)].sort_values("hour")
            fig.add_trace(go.Scatter(
                x=s["hour"], y=s[ycol], name=LABEL[r], legendgroup=r, showlegend=(i == 1), mode="lines+markers",
                line=dict(color=COL[r], width=2.2, dash=T["dash"][r]), marker=dict(size=6, symbol=SYMBOL[r]),
                customdata=np.stack([s["per_day"], s["share"]], axis=-1),
                hovertemplate=f"<b>{LABEL[r]}</b> · {dt}<br>%{{x}}:00–%{{x}}:59<br>"
                              "Trips per day: %{customdata[0]:,.0f}<br>Share of day: %{customdata[1]:.1f}%<extra></extra>"),
                row=1, col=i)
    style(fig, 420)
    fig.update_layout(legend=dict(y=1.13), margin=dict(t=70))
    fig.update_xaxes(tickvals=[0, 3, 6, 9, 12, 15, 18, 21], ticktext=["0:00", "3:00", "6:00", "9:00", "12:00",
                                                                       "15:00", "18:00", "21:00"], title="Start hour")
    fig.update_yaxes(title=measure + ("" if measure == "Trips per day" else " (%)"), col=1, tickformat=",.0f")
    fig.update_annotations(font=dict(size=13, color="#333"))
    show_plot(fig, "t2_profile")
    tp = prof.loc[prof["member_casual"].isin(rider_sel)].assign(
        member_casual=lambda x: x["member_casual"].map(LABEL), per_day=lambda x: x["per_day"].round(1),
        share=lambda x: x["share"].round(2))[["member_casual", "day_type", "hour", "trips", "days", "per_day", "share"]]
    table(tp.rename(columns={"member_casual": "Category", "day_type": "Day type", "hour": "Start hour",
                             "trips": "Trips", "days": "Days", "per_day": "Trips per day",
                             "share": "Share of day's trips (%)"}), "Start-hour data table", "t2_tbl_hours")

    wk = prof.loc[prof["day_type"] == "Weekday"]
    am = wk.loc[wk["hour"].isin(AM_PEAK)].groupby("member_casual")["share"].sum()
    pm = wk.loc[wk["hour"].isin(PM_PEAK)].groupby("member_casual")["share"].sum()
    busiest = wk.loc[wk.groupby("member_casual")["per_day"].idxmax()].set_index("member_casual")["hour"]
    dtp = day_types(bike)
    ratio = dtp.pivot_table(index=["year", "member_casual"], columns="day_type", values="per_day")
    ratio = (ratio["Weekend"] / ratio["Weekday"]).rename("ratio")
    med = median_duration(bike, year)

    st.markdown(f"##### Summary indicators, Jan–Oct {year}{bike_note}")
    k = st.columns(4)
    for i, r in enumerate(RIDERS):
        with k[i * 2]:
            kpi(f"{LABEL[r]}: weekend ÷ weekday", f"{ratio[(year, r)]:.2f}×",
                "trips per weekend day relative to a weekday", COL[r])
        with k[i * 2 + 1]:
            kpi(f"{LABEL[r]}: weekday 07:00–09:59 share", fmt_pct(am[r], signed=False),
                f"busiest hour {busiest[r]}:00 · median trip {med.get(r, '–')} min", COL[r])
    note("observed",
         f"On weekdays, <b>{fmt_pct(am['member'], signed=False)}</b> of member trips start between 07:00 and 09:59, "
         f"compared with <b>{fmt_pct(am['casual'], signed=False)}</b> of casual trips. Casual trips are "
         f"{ratio[(year, 'casual')]:.2f}× as frequent per day on weekends as on weekdays; member trips are "
         f"{ratio[(year, 'member')]:.2f}×. Median trip length: member {med.get('member', '–')} min, "
         f"casual {med.get('casual', '–')} min (1-minute bins).")
    note("caution", "Morning and evening peaks are <i>consistent with</i> commuting, but the data records only start "
                    "and end times and places. It does not record why anyone rode. Some members ride for leisure "
                    "and some casual riders commute.")

    st.markdown("#### Week-hour heatmaps")
    st.caption(f"Average trips per calendar day for each weekday and start hour, Jan–Oct {year}{bike_note}. "
               "Each category has its own colour scale, because members take more trips overall. Compare the "
               "*shape* of each heatmap, not its colours across the two.")
    hm = dow_hour(bike, year)
    hc = st.columns(len(rider_sel))
    for i, r in enumerate(rider_sel):
        with hc[i]:
            z = hm.loc[hm["member_casual"] == r].pivot(index="dow", columns="hour", values="per_day").reindex(range(7))
            fig = go.Figure(go.Heatmap(
                z=z.values, x=[f"{h}:00" for h in z.columns], y=DOW, colorscale=T["seq"][r],
                colorbar=dict(title=dict(text="Trips/day", side="right"), thickness=12, len=0.9),
                xgap=1.5, ygap=1.5,
                hovertemplate=f"<b>{LABEL[r]}</b><br>%{{y}} %{{x}}<br>%{{z:,.0f}} trips per day<extra></extra>"))
            style(fig, 330, legend=False)
            fig.update_layout(title=dict(text=f"{LABEL[r]} trips", x=0, font=dict(size=14)), margin=dict(t=40))
            fig.update_yaxes(autorange="reversed", showgrid=False)
            fig.update_xaxes(tickvals=[f"{h}:00" for h in (0, 6, 9, 12, 17, 21)])
            show_plot(fig, f"t2_hm_{r}")
    th = hm.loc[hm["member_casual"].isin(rider_sel)].assign(
        member_casual=lambda x: x["member_casual"].map(LABEL), dow=lambda x: x["dow"].map(lambda d: DOW[d]),
        per_day=lambda x: x["per_day"].round(1))[["member_casual", "dow", "hour", "trips", "days", "per_day"]]
    table(th.rename(columns={"member_casual": "Category", "dow": "Weekday", "hour": "Start hour", "trips": "Trips",
                             "days": "Days of that weekday", "per_day": "Trips per day"}),
          "Heatmap data table", "t2_tbl_hm")
    st.markdown("#### Weekdays, weekends and holidays across years")
    dsel = dtp.loc[dtp["member_casual"].isin(rider_sel)].copy()
    fig = px.bar(dsel, x="day_type", y="per_day", color="member_casual", barmode="group", facet_col="year",
                 color_discrete_map=COL, category_orders={"day_type": ["Weekday", "Weekend", "Federal holiday"]},
                 labels={"per_day": "Trips per day", "day_type": "", "member_casual": ""},
                 custom_data=["days", "trips"])
    fig.update_traces(marker_line=dict(color="white", width=2),
                      hovertemplate="%{x}<br>%{y:,.0f} trips per day<br>%{customdata[0]} days, %{customdata[1]:,} trips<extra></extra>")
    fig.for_each_trace(lambda tr: tr.update(name=LABEL[tr.name]))
    fig.for_each_annotation(lambda an: an.update(text=f"Jan–Oct {an.text.split('=')[-1]}"))
    style(fig, 330)
    show_plot(fig, "t2_daytype")
    tt = dsel.assign(member_casual=dsel["member_casual"].map(LABEL), per_day=dsel["per_day"].round(0))
    table(tt.rename(columns={"year": "Year (Jan–Oct)", "member_casual": "Category", "day_type": "Day type",
                             "trips": "Trips", "days": "Days", "per_day": "Trips per day"}), "Day-type data table", "t2_tbl")

# ================================================================== TAB 3
with tab3:
    st.markdown("### The divergence: same system, different trajectories")
    st.markdown("**Definitions.** *YoY %* compares a month with the **same calendar month one year earlier**; that "
                "earlier month is always the denominator. A **decline** is a month below its prior-year month. "
                "A **sustained decline** is 3 or more such months in a row (shaded red below).")
    cc = st.columns([1.3, 1, 1])
    with cc[0]:
        yo_mode = st.segmented_control("Year-over-year measure", ["Monthly", "3-month rolling", "Per day"],
                                       default="Monthly", key="t3_mode",
                                       help="3-month rolling smooths single unusual months such as Feb 2026. "
                                            "Per day adjusts for the 29-day February 2024.") or "Monthly"
    ycol = {"Monthly": "yoy", "3-month rolling": "yoy_r3", "Per day": "yoy_day"}[yo_mode]
    chart_title(f"Year-over-year change by month{bike_note}",
                "Bars above zero mean more trips than the same month a year earlier. Dotted line: a sourced pricing event, shown as context.")
    rows = list(rider_sel)
    fig = make_subplots(rows=len(rows), cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=[f"{LABEL[r]} trips" for r in rows])
    for i, r in enumerate(rows, start=1):
        s = yl.loc[yl["rider"] == r].dropna(subset=[ycol])
        fig.add_trace(go.Bar(
            x=s["date"], y=s[ycol], name=LABEL[r], marker_color=COL[r], marker_line=dict(color="white", width=1),
            customdata=np.stack([s["month"].map(month_label), s["trips"], s["prior"], s["yoy"]], axis=-1),
            hovertemplate="<b>%{customdata[0]}</b> · " + LABEL[r] +
                          "<br>This month: %{customdata[1]:,.0f}<br>Same month last year: %{customdata[2]:,.0f}"
                          "<br>Change: %{y:+.1f}%<extra></extra>"), row=i, col=1)
        for run in dec[r].get("runs", []):
            fig.add_vrect(x0=pd.Timestamp(run["start"]) - pd.Timedelta(days=15),
                          x1=pd.Timestamp(run["end"]) + pd.Timedelta(days=16),
                          fillcolor=T["shade"], line_width=0, layer="below", row=i, col=1)
        fig.add_hline(y=0, line_color="#555", line_width=1, row=i, col=1)
    style(fig, 250 + 190 * len(rows), legend=False)
    fig.update_annotations(font=dict(size=13.5, color="#191919"), x=0, xanchor="left", xref="paper")
    add_event(fig)
    fig.update_layout(margin=dict(t=40))
    fig.update_yaxes(ticksuffix="%", title="YoY change")
    fig.update_xaxes(dtick="M2", tickformat="%b\n%Y")
    show_plot(fig, "t3_yoy")

    k = st.columns(len(rows))
    for i, r in enumerate(rows):
        d_ = dec[r]
        with k[i]:
            if d_["sustained"]:
                kpi(f"{LABEL[r]}: sustained decline",
                    f"{month_label(d_['start'])} – {month_label(d_['end'])}",
                    f"{d_['n']} months · deepest month {fmt_pct(d_['trough'])} ({month_label(d_['trough_month'])}) · "
                    f"deepest 3-month {fmt_pct(d_['trough_r3'])}", COL[r])
            else:
                kpi(f"{LABEL[r]}: sustained decline", "None", "no run of 3+ months below the prior year", COL[r])

    chart_title(f"Compared with the same month of 2024 (2024 = 100){bike_note}",
                "Above 100 means more trips than in that month of 2024. This baseline comes before both declines.")
    fig = go.Figure()
    fig.add_hline(y=100, line_color="#555", line_width=1)
    fig.add_annotation(x="2025-10-15", y=100, text="2024 level = 100", showarrow=False, yshift=9, xanchor="center",
                       font=dict(size=11, color="#555"))
    for r in series:
        s = yl.loc[(yl["rider"] == r) & (yl["year"] >= 2025)]
        fig.add_trace(go.Scatter(
            x=s["date"], y=s["index24"], name=LABEL[r], mode="lines+markers",
            line=dict(color=COL[r], width=2.2, dash=T["dash"].get(r, "solid")), marker=dict(size=7, symbol=SYMBOL[r]),
            customdata=np.stack([s["month"].map(month_label), s["trips"], s["t2024"]], axis=-1),
            hovertemplate="<b>%{customdata[0]}</b> · " + LABEL[r] + "<br>Index: %{y:.1f}"
                          "<br>Trips: %{customdata[1]:,.0f}<br>Same month 2024: %{customdata[2]:,.0f}<extra></extra>"))
        last = s.iloc[-1]
        fig.add_annotation(x=last["date"], y=last["index24"], text=f"{LABEL[r]} {last['index24']:.0f}",
                           showarrow=False, xanchor="left", xshift=8, font=dict(size=12, color="#333"))
    add_event(fig)
    style(fig, 400)
    fig.update_yaxes(title="Index (same month of 2024 = 100)")
    fig.update_xaxes(dtick="M2", tickformat="%b\n%Y", range=["2024-12-10", "2026-12-15"])
    show_plot(fig, "t3_index")

    # ---- start location
    st.markdown("#### Where trips started: at a station, or away from one")
    st.markdown("A trip with no start station ID is **not a missing trip**. It is an e-bike unlocked where it was "
                "parked, away from a dock. These trips are counted in every total above. Classic bikes always start "
                "at a station.")
    seg_r = st.segmented_control("Category for this chart", ["member", "casual"], default="member",
                                 format_func=lambda r: LABEL[r], key="t3_seg") or "member"
    sg = segments(seg_r)
    names = {"e_station": "E-bike, started at a station", "e_dockless": "E-bike, started away from a station",
             "classic": "Classic bike (station)"}
    c1, c2 = st.columns([1.6, 1])
    with c1:
        chart_title(f"{LABEL[seg_r]} trips by bike type and start location (all bikes)")
        fig = go.Figure()
        for key_, nm in names.items():
            fig.add_trace(go.Scatter(x=sg["date"], y=sg[key_], name=nm, mode="lines+markers",
                                     line=dict(color=T["seg"][key_], width=2.2,
                                               dash={"e_station": "solid", "e_dockless": "dash", "classic": "dot"}[key_]),
                                     marker=dict(size=5),
                                     customdata=sg["month"].map(month_label),
                                     hovertemplate="<b>%{customdata}</b><br>" + nm + ": %{y:,.0f}<extra></extra>"))
            last = sg.iloc[-1]
            fig.add_annotation(x=last["date"], y=last[key_], text=nm.split(",")[0] if key_ == "classic" else
                               ("E-bike · station" if key_ == "e_station" else "E-bike · away"),
                               showarrow=False, xanchor="left", xshift=8, font=dict(size=11, color="#333"))
        add_event(fig)
        style(fig, 400)
        fig.update_layout(margin=dict(r=110))
        fig.update_yaxes(title="Trips per month", tickformat=",.0f", rangemode="tozero")
        fig.update_xaxes(dtick="M3", tickformat="%b\n%Y", range=["2023-12-15", "2026-11-20"])
        show_plot(fig, "t3_seg_chart")
    with c2:
        chart_title("Share of trips that started at a station")
        fig = go.Figure()
        for r in RIDERS:
            s = segments(r)
            fig.add_trace(go.Scatter(x=s["date"], y=s["station_share"], name=LABEL[r], mode="lines+markers",
                                     line=dict(color=COL[r], width=2.2, dash=T["dash"][r]),
                                     marker=dict(size=5, symbol=SYMBOL[r]),
                                     customdata=s["month"].map(month_label),
                                     hovertemplate="<b>%{customdata}</b> · " + LABEL[r] + "<br>%{y:.1f}% started at a station<extra></extra>"))
        add_event(fig, "Aug 2025")
        style(fig, 400)
        fig.update_yaxes(ticksuffix="%", title="Started at a station", range=[50, 100])
        fig.update_xaxes(dtick="M6", tickformat="%b\n%Y")
        show_plot(fig, "t3_share")

    # Observed facts about the step, computed.
    mem = segments("member").set_index("month")
    step = mem["e_dockless"].pct_change() * 100
    sm = step.idxmin()
    prev = (pd.Period(sm, "M") - 1).strftime("%Y-%m")
    st_yoy = yoy_long("all")
    st_yoy = st_yoy.loc[(st_yoy["rider"] == "member")]
    pos = int((st_yoy["yoy_station"] > 0).sum())
    neg_months = st_yoy.loc[st_yoy["yoy_station"] <= 0, "month"].map(month_label).tolist()
    cas = segments("casual")
    cas["year"] = cas["date"].dt.year
    cw = cas.loc[cas["date"].dt.month.isin(WINDOW)].groupby("year")[["classic", "e_station", "e_dockless"]].sum()
    cw["ebike"] = cw["e_station"] + cw["e_dockless"]

    ev_l, ev_r = st.columns(2)
    with ev_l:
        note("observed",
             f"Member e-bike trips that started away from a station fell from <b>{fmt_int(mem.loc[prev, 'e_dockless'])}</b> "
             f"in {month_label(prev)} to <b>{fmt_int(mem.loc[sm, 'e_dockless'])}</b> in {month_label(sm)} "
             f"(<b>{fmt_pct(step.min())}</b>), the largest one-month change in the series. In the same months, member "
             f"e-bike trips starting at a station went from {fmt_int(mem.loc[prev, 'e_station'])} to "
             f"{fmt_int(mem.loc[sm, 'e_station'])}, and the station share of member trips went from "
             f"{mem.loc[prev, 'station_share']:.1f}% to {mem.loc[sm, 'station_share']:.1f}%.")
        note("observed",
             f"Member trips (all bikes) that <b>started at a station</b> were above the same month a year earlier in "
             f"<b>{pos} of {len(st_yoy)}</b> months from {month_label(st_yoy['month'].iloc[0])} to "
             f"{month_label(st_yoy['month'].iloc[-1])}"
             + (f" (not in {', '.join(neg_months)})" if neg_months else "") +
             ". The member decline in total trips is concentrated in trips that started away from a station.")
        note("observed",
             f"Casual classic-bike trips, Jan–Oct: {fmt_int(cw.loc[2024, 'classic'])} (2024) → "
             f"{fmt_int(cw.loc[2026, 'classic'])} (2026), <b>{fmt_pct(pct(cw.loc[2026, 'classic'], cw.loc[2024, 'classic']))}</b>. "
             f"Casual e-bike trips: {fmt_int(cw.loc[2024, 'ebike'])} → {fmt_int(cw.loc[2026, 'ebike'])} "
             f"(<b>{fmt_pct(pct(cw.loc[2026, 'ebike'], cw.loc[2024, 'ebike']))}</b>).")
    with ev_r:
        note("hypothesis",
             f"<b>Pricing.</b> {EVENTS[0]['detail']} <a href='{PRICE_SOURCE}'>Source: Capital Bikeshare</a>. "
             "The timing matches the August 2025 shift, but a match in timing is not evidence of cause. The unchanged "
             "member parking fee means the announcement does not, by itself, account for the drop in member trips "
             "started away from stations.")
        note("hypothesis",
             "<b>Other possible explanations, none tested here:</b> changes to e-bike operations or how trips are recorded; "
             "riders switching between casual and member; the number of classic bikes and e-bikes available; "
             "weather (Feb 2026 is low for every group); and wider economic or employment changes in the region.")
    tt = yl.loc[yl["rider"].isin(rows), ["month", "rider", "prior", "trips", "yoy", "yoy_r3", "yoy_day", "index24"]].copy()
    tt["rider"] = tt["rider"].map(LABEL)
    tt[["yoy", "yoy_r3", "yoy_day", "index24"]] = tt[["yoy", "yoy_r3", "yoy_day", "index24"]].round(1)
    table(tt.rename(columns={"month": "Month", "rider": "Category", "prior": "Same month last year", "trips": "Trips",
                             "yoy": "YoY %", "yoy_r3": "3-mo rolling YoY %", "yoy_day": "Per-day YoY %",
                             "index24": "Index vs 2024"}), "Year-over-year data table", "t3_tbl")
    sg2 = sg[["month", "classic", "e_station", "e_dockless", "station_share"]].round(1)
    table(sg2.rename(columns={"month": "Month", "classic": "Classic", "e_station": "E-bike at station",
                              "e_dockless": "E-bike away from station", "station_share": "% started at station"}),
          f"Start-location data table ({LABEL[seg_r]})", "t3_tbl2")

# ================================================================== TAB 4
with tab4:
    st.markdown("### Geography: where trip starts changed")
    st.markdown("Each square is a **0.01° grid cell**, about 1.1 km north–south by 0.9 km east–west. Cells count "
                "**all trip starts**: trips starting at stations (placed at the station's coordinates) and trips "
                "starting away from stations (the source already rounds those coordinates to 0.01°). Every trip "
                "is counted once, so a move between station and non-station starts does not show up as a false "
                "geographic change. Each period is January–October.")
    st.info(f"**Bike type is not broken down on this tab.** The prepared grid of trip starts combines classic "
            f"bikes and e-bikes, so the map, the jurisdiction chart and the tables always show **all bikes**"
            + (f". The sidebar's “{bike_label}” filter is **not applied here**." if bike != "all" else
               ". The sidebar's bike-type filter does not apply here."), icon="ℹ️")
    g = D["grid"]
    cc = st.columns([1.35, 1, 1.55, 1.2])
    with cc[0]:
        g_r = st.segmented_control("Category", ["member", "casual", "all"], default="casual",
                                   format_func=lambda r: LABEL[r], key="t4_r") or "casual"
    with cc[1]:
        period = st.selectbox("Comparison", ["2024 → 2026", "2025 → 2026", "2024 → 2025"], key="t4_p")
    with cc[2]:
        g_measure = st.segmented_control("Colour by", ["% change", "Change in starts"], default="% change",
                                         key="t4_m") or "% change"
    with cc[3]:
        min_base = st.slider("Minimum starts in the earlier period", 100, 5000, 500, step=100, key="t4_min",
                             help="Cells with very few starts give unstable percentages; they are hidden.")
    jur_sel = st.multiselect("Jurisdiction (by Census 2023 state boundary)", ["DC", "VA", "MD"],
                             default=["DC", "VA", "MD"], key="t4_j")
    a_, b_ = [int(x) for x in period.split(" → ")]
    gg = g.loc[g["jurisdiction"].isin(jur_sel or ["DC", "VA", "MD"])].copy()
    gg["before"], gg["after"] = gg[f"{g_r}_{a_}"], gg[f"{g_r}_{b_}"]
    gg["change"] = gg["after"] - gg["before"]
    gg["pct"] = np.where(gg["before"] > 0, pct(gg["after"], gg["before"].where(gg["before"] > 0)), np.nan)
    shown = gg.loc[gg["before"] >= min_base].copy()
    if shown.empty:
        st.warning("No cells meet the minimum-starts filter. Lower the slider.")
    else:
        if g_measure == "% change":
            cap = float(min(100, max(20, np.nanpercentile(shown["pct"].abs(), 95))))
            shown["value"], rng, ctitle = shown["pct"].clip(-cap, cap), (-cap, cap), "% change"
        else:
            cap = float(np.nanpercentile(shown["change"].abs(), 95))
            shown["value"], rng, ctitle = shown["change"].clip(-cap, cap), (-cap, cap), "Change in starts"
        m1, m2 = st.columns([2.6, 1])
        with m1:
            chart_title(f"{LABEL[g_r]} trip starts, Jan–Oct {a_} → Jan–Oct {b_}",
                        f"{len(shown)} cells with ≥ {min_base:,} starts in {a_}. {T['map_note']} "
                        f"The colour scale is capped at ±{cap:,.0f}{'%' if g_measure == '% change' else ''}; hover for exact values.")
            fig = go.Figure(go.Choroplethmap(
                geojson=grid_geojson(), locations=shown["cell"], z=shown["value"], featureidkey="id",
                colorscale=T["diverging"], zmin=rng[0], zmax=rng[1], marker_opacity=0.78, marker_line_width=0.4,
                marker_line_color="white",
                colorbar=dict(title=dict(text=ctitle, side="right"), thickness=13, len=0.75,
                              ticksuffix="%" if g_measure == "% change" else ""),
                customdata=np.stack([shown["top_station"], shown["jurisdiction"],
                                     shown["lat"].map("{:.2f}".format) + "°N, " + (-shown["lon"]).map("{:.2f}".format) + "°W",
                                     shown["before"], shown["after"], shown["change"], shown["pct"],
                                     shown["stations_in_cell"]], axis=-1),
                hovertemplate=("<b>%{customdata[0]}</b><br>%{customdata[1]} · cell centre %{customdata[2]}"
                               "<br>Stations in cell: %{customdata[7]}"
                               f"<br>Starts Jan–Oct {a_}: %{{customdata[3]:,.0f}}"
                               f"<br>Starts Jan–Oct {b_}: %{{customdata[4]:,.0f}}"
                               "<br>Change: %{customdata[5]:+,.0f} (%{customdata[6]:+.1f}%)<extra></extra>")))
            fig.update_layout(map=dict(style="carto-positron", center=dict(lat=38.90, lon=-77.05), zoom=10.3),
                              height=600, margin=dict(l=0, r=0, t=0, b=0), font=dict(family=FONT))
            show_plot(fig, "t4_map")
            tm = shown[["top_station", "jurisdiction", "lat", "lon", "before", "after", "change", "pct"]].round(
                {"pct": 1}).sort_values("pct")
            table(tm.rename(columns={"top_station": "Busiest station in cell", "jurisdiction": "State",
                                     "lat": "Cell centre lat", "lon": "Cell centre lon", "before": f"Starts {a_}",
                                     "after": f"Starts {b_}", "change": "Change", "pct": "% change"}),
                  "Map data table (all cells shown)", "t4_tbl_map")
            st.caption("Map tiles © CARTO, © OpenStreetMap contributors. Basemap labels come from OpenStreetMap. "
                       "Hover labels name the busiest station in each cell, for orientation only.")
        with m2:
            dec_share = 100 * (shown["after"] < shown["before"]).mean()
            kpi("Cells shown", fmt_int(len(shown)), f"{100 * shown['before'].sum() / max(gg['before'].sum(), 1):.1f}% of {a_} starts in the selected area")
            st.write("")
            kpi("Cells with fewer starts", fmt_pct(dec_share, signed=False), f"Jan–Oct {b_} vs {a_}")
            st.write("")
            kpi("Median cell change", fmt_pct(shown["pct"].median()), "half the cells changed more, half less")
            st.write("")
            kpi("Total change, selected area", fmt_pct(pct(gg["after"].sum(), gg["before"].sum())),
                f"{fmt_int(gg['before'].sum())} → {fmt_int(gg['after'].sum())} starts (all cells)")
        note("observed",
             f"{LABEL[g_r]} trip starts were lower in Jan–Oct {b_} than in Jan–Oct {a_} in <b>{dec_share:.0f}%</b> of the "
             f"{len(shown)} cells shown, with a median change of <b>{fmt_pct(shown['pct'].median())}</b>.")
        note("caution", "Cells are equal-sized map squares, not neighbourhoods, and a cell can straddle several. "
                        "The busiest-station label is there to help you find your way on the map; it does not "
                        "describe the area. Use the map to see <i>where</i> starts changed. It does not show why.")

    chart_title("Change in trip starts by jurisdiction (all starts, Jan–Oct)",
                "Jurisdiction is assigned from each cell's centre point using 2023 Census state boundaries.")
    j = D["jur"].copy()
    jj = j.loc[j["year"].isin([a_, b_])].pivot_table(index=["jurisdiction", "member_casual"], columns="year", values="starts").reset_index()
    jj["pct"] = pct(jj[b_], jj[a_])
    jj = jj.loc[jj["member_casual"].isin(rider_sel)]
    fig = go.Figure()
    for r in rider_sel:
        s = jj.loc[jj["member_casual"] == r]
        fig.add_trace(go.Bar(y=s["jurisdiction"], x=s["pct"], name=LABEL[r], orientation="h", marker_color=COL[r],
                             marker_line=dict(color="white", width=2), text=s["pct"].map(fmt_pct), textposition="outside",
                             cliponaxis=False, customdata=np.stack([s[a_], s[b_]], axis=-1),
                             hovertemplate="%{y} · " + LABEL[r] + f"<br>{a_}: %{{customdata[0]:,.0f}}<br>{b_}: "
                                                                  "%{customdata[1]:,.0f}<br>%{x:+.1f}%<extra></extra>"))
    fig.add_vline(x=0, line_color="#555", line_width=1)
    style(fig, 280)
    fig.update_layout(barmode="group")
    fig.update_xaxes(ticksuffix="%", title=f"% change, Jan–Oct {a_} → {b_}")
    fig.update_yaxes(categoryorder="array", categoryarray=["MD", "VA", "DC"],
                     ticktext=["Maryland", "Virginia", "District of Columbia"], tickvals=["MD", "VA", "DC"])
    show_plot(fig, "t4_jur")
    if not shown.empty:
        cols = ["top_station", "jurisdiction", "before", "after", "change", "pct"]
        ren = {"top_station": "Busiest station in cell", "jurisdiction": "State", "before": f"Starts {a_}",
               "after": f"Starts {b_}", "change": "Change", "pct": "% change"}
        cfg = {f"Starts {a_}": st.column_config.NumberColumn(format="localized"),
               f"Starts {b_}": st.column_config.NumberColumn(format="localized"),
               "Change": st.column_config.NumberColumn(format="localized"),
               "% change": st.column_config.NumberColumn(format="%.1f%%"),
               "Busiest station in cell": st.column_config.TextColumn(width="medium"),
               "State": st.column_config.TextColumn(width="small")}
        t1c, t2c = st.container(), st.container()
        with t1c:
            st.markdown("**Largest decreases in starts (cells shown on the map)**")
            st.dataframe(shown.nsmallest(10, "change")[cols].round(1).rename(columns=ren), hide_index=True,
                         width="stretch", column_config=cfg)
        with t2c:
            st.markdown("**Largest increases in starts (cells shown on the map)**")
            st.dataframe(shown.nlargest(10, "change")[cols].round(1).rename(columns=ren), hide_index=True,
                         width="stretch", column_config=cfg)

# ================================================================== TAB 5
with tab5:
    st.markdown("### Recovery and insights")
    st.markdown("Two different questions are often both called “recovery”. "
                "**(1) Back to the prior-year level:** after a sustained decline, two consecutive months at or above "
                "the same month one year earlier. **(2) Back to the 2024 level:** a month at or above the same month of "
                "2024, before either category's decline. A rise from one month to the next is not recovery, because "
                "ridership is seasonal.")
    k = st.columns(len(rider_sel))
    for i, r in enumerate(rider_sel):
        d_ = dec[r]
        with k[i]:
            st.markdown(f"<div class='chart-title'><span style='display:inline-block;width:.8rem;height:.8rem;"
                        f"border-radius:2px;margin-right:.45rem;background:{COL[r]}'></span>{LABEL[r]} trips{bike_note}</div>",
                        unsafe_allow_html=True)
            a1, a2 = st.columns(2)
            with a1:
                kpi("Aug–Oct 2026 vs 2025", fmt_pct(d_["aug_oct_vs_2025"]), "vs Aug–Oct 2025")
            with a2:
                kpi("Aug–Oct 2026 vs 2024", fmt_pct(d_["aug_oct_vs_2024"]), "vs Aug–Oct 2024")
            a3, a4 = st.columns(2)
            with a3:
                kpi("Back to prior-year level", month_label(d_["recovered_prior"]) if d_.get("recovered_prior") else "Not yet",
                    "2 months in a row ≥ prior year" if d_.get("sustained") else "no sustained decline")
            with a4:
                kpi("2026 months ≥ 2024 level", f"{d_['months26_ge_2024']} of {d_['n26']}",
                    f"latest: {month_label(d_['latest_month'])}, index {d_['latest_index24']:.1f}")

    chart_title(f"Each month of 2026 against two baselines{bike_note}",
                "Solid line: change vs the same month of 2025. Dotted line: change vs the same month of 2024.")
    y26 = yl.loc[(yl["year"] == 2026) & yl["rider"].isin(rider_sel)].copy()
    y26["vs24"] = y26["index24"] - 100
    fig = go.Figure()
    fig.add_hline(y=0, line_color="#555", line_width=1)
    ends = {}
    for r in rider_sel:
        s = y26.loc[y26["rider"] == r]
        for col_, nm in [("yoy", "vs 2025"), ("vs24", "vs 2024")]:
            ends[(r, col_, nm)] = s[col_].iloc[-1]
    yspan = float(np.nanmax(y26[["yoy", "vs24"]].values) - np.nanmin(y26[["yoy", "vs24"]].values))
    ends_pos = spread(ends, 0.07 * yspan)
    for r in rider_sel:
        s = y26.loc[y26["rider"] == r]
        for col_, nm, dash in [("yoy", "vs 2025", "solid"), ("vs24", "vs 2024", "dot")]:
            fig.add_trace(go.Scatter(
                x=s["month_num"].map(lambda m: MONTHS[m - 1]), y=s[col_], name=f"{LABEL[r]} {nm}", mode="lines+markers",
                line=dict(color=COL[r], width=2.4 if dash == "solid" else 2, dash=dash),
                marker=dict(size=7, symbol=SYMBOL[r] if dash == "solid" else SYMBOL[r] + "-open"),
                customdata=np.stack([s["trips"], s["prior"], s["t2024"]], axis=-1),
                hovertemplate="<b>%{x} 2026</b> · " + LABEL[r] + f" {nm}<br>Change: %{{y:+.1f}}%"
                              "<br>2026: %{customdata[0]:,.0f} · 2025: %{customdata[1]:,.0f} · 2024: %{customdata[2]:,.0f}<extra></extra>"))
            fig.add_annotation(x=MONTHS[int(s["month_num"].iloc[-1]) - 1], y=ends_pos[(r, col_, nm)],
                               text=f"{LABEL[r]} {nm}: {fmt_pct(s[col_].iloc[-1])}", showarrow=False, xanchor="left",
                               xshift=10, font=dict(size=11.5, color="#333"))
    style(fig, 430)
    fig.update_yaxes(ticksuffix="%", title="% change vs baseline month")
    fig.update_xaxes(title="Month of 2026", range=[-0.4, 12.2])
    show_plot(fig, "t5_baselines")
    t5 = y26.assign(rider=y26["rider"].map(LABEL), yoy=y26["yoy"].round(1), vs24=y26["vs24"].round(1))[
        ["month", "rider", "t2024", "prior", "trips", "yoy", "vs24"]]
    table(t5.rename(columns={"month": "Month", "rider": "Category", "t2024": "Same month 2024",
                             "prior": "Same month 2025", "trips": "Trips 2026", "yoy": "% vs 2025",
                             "vs24": "% vs 2024"}), "2026 baseline data table", "t5_tbl")

    # ---- strongest findings, computed
    st.markdown("#### Strongest findings")
    m_, c_ = dec["member"], dec["casual"]
    a = jo.set_index(["year", "rider"])["trips"]
    findings = [
        f"**Change since 2024.** Jan–Oct 2026 vs Jan–Oct 2024{bike_note}: member trips "
        f"**{fmt_pct(pct(a[(2026, 'member')], a[(2024, 'member')]))}**, casual trips "
        f"**{fmt_pct(pct(a[(2026, 'casual')], a[(2024, 'casual')]))}**.",
    ]
    if m_.get("sustained") and c_.get("sustained"):
        findings.append(
            f"**{'Same onset' if c_['start'] == m_['start'] else 'Different timing'}.** Casual trips fell below the prior year from **{month_label(c_['start'])}** for "
            f"{c_['n']} months; member trips from **{month_label(m_['start'])}** for {m_['n']} months. "
            f"Deepest 3-month YoY: casual {fmt_pct(c_['trough_r3'])}, member {fmt_pct(m_['trough_r3'])}.")
        findings.append(
            f"**Rebound and end point.** From each category's lowest month to "
            f"{month_label(m_['latest_month'])}, YoY improved by {m_['pp_trough_to_latest']:.1f} points (member) and "
            f"{c_['pp_trough_to_latest']:.1f} points (casual). In Aug–Oct 2026, members were "
            f"{fmt_pct(m_['aug_oct_vs_2024'])} vs 2024 and casual trips {fmt_pct(c_['aug_oct_vs_2024'])}.")
    findings.append(
        f"**The member decline is concentrated in e-bike trips that started away from a station.** Member trips (all bikes) that started at a "
        f"station were above the prior year in {pos} of {len(st_yoy)} months, while member e-bike trips started "
        f"away from a station changed by {fmt_pct(step.min())} from {month_label(prev)} to {month_label(sm)}.")
    findings.append(
        f"**The casual decline is concentrated in classic bikes:** "
        f"{fmt_pct(pct(cw.loc[2026, 'classic'], cw.loc[2024, 'classic']))} Jan–Oct 2024 → 2026, while casual "
        f"e-bike trips changed {fmt_pct(pct(cw.loc[2026, 'ebike'], cw.loc[2024, 'ebike']))}.")
    for f_ in findings:
        st.markdown(f"- {f_}")
    st.caption("The last two findings always use all bikes, because they compare bike types or start locations. "
               "Each finding describes what changed; none identifies a cause.")

    lim_l, lim_r = st.columns(2)
    with lim_l:
        st.markdown("#### Limitations")
        st.markdown(
            "- **Trips are not people.** The data has no rider identities, so fewer trips could mean fewer riders "
            "or fewer trips per rider.\n"
            "- **Categories can change.** Riders who switch from casual to member lower casual counts and raise "
            "member counts without any change in how they ride.\n"
            "- **Not in the data:** fleet size by bike type, prices, weather and employment. Events are shown as "
            "context only.\n"
            "- **Network growth:** the number of active stations changed over the period. The map uses all "
            "starts on a fixed grid to stay comparable.\n"
            "- **Local clock time** with no time zone; holidays come from the US federal calendar.")
    with lim_r:
        st.markdown("#### Data quality warnings carried from the pipeline")
        for chk in D["validation"]["checks"]:
            if chk["status"] in ("warn", "info") and ("boundar" in chk["check"] or "low days" in chk["check"]
                                                      or "adjacent" in chk["check"]):
                st.markdown(f"- **{chk['check'].capitalize()}:** {chk['detail']}")

    # ---- data checks
    with st.expander("Data checks: the app's calculations compared with the Phase 2 analysis outputs"):
        checks = []
        ref = D["ref_yearly"].set_index(["year", "rider"])["trips"]
        mine = janoct("all").set_index(["year", "rider"])["trips"]
        checks.append(("Jan–Oct totals by year and category", bool((ref.sort_index() == mine.sort_index()).all())))
        rd = D["ref_decline"].set_index("rider")
        yl_all = yoy_long("all")
        ok = True
        for r in ("member", "casual", "all"):
            s = decline_summary(yl_all, r)
            ok &= (s["start"] == rd.loc[r, "decline_start"] and s["end"] == rd.loc[r, "decline_end"]
                   and s["trough_month"] == rd.loc[r, "trough_month"]
                   and s["recovered_prior"] == rd.loc[r, "recovered_to_prior_year_from"]
                   and abs(s["aug_oct_vs_2024"] - rd.loc[r, "aug_oct_2026_vs_2024_pct"]) < 0.01)
        checks.append(("Decline and recovery dates, troughs and Aug–Oct comparisons", bool(ok)))
        rp = D["ref_peaks"].set_index(["year", "member_casual"])
        ok = True
        for y_ in (2024, 2025, 2026):
            p = hourly_profile("all", y_)
            w = p.loc[(p["day_type"] == "Weekday") & p["hour"].isin(AM_PEAK)].groupby("member_casual")["per_day"].sum()
            for r in RIDERS:
                ok &= abs(w[r] - rp.loc[(y_, r), "am_peak_trips_per_weekday"]) < 0.01
        checks.append(("Weekday AM-peak trips per weekday (hour profile)", bool(ok)))
        gsum = D["grid"][[f"{r}_{y}" for r in RIDERS for y in (2024, 2025, 2026)]].sum()
        ok = all(int(gsum[f"{r}_{y}"]) == int(mine[(y, r)]) for r in RIDERS for y in (2024, 2025, 2026))
        checks.append(("Map grid starts equal all Jan–Oct trips (no trips missing from the map)", ok))
        checks.append(("Monthly totals equal pipeline valid trips",
                       int(monthly_long("all").query("rider == 'all'")["trips"].sum()) == prov["coverage"]["valid_trips_in_window"]))
        st.dataframe(pd.DataFrame(checks, columns=["Check", "Passed"]), hide_index=True, width="stretch")
        if not all(c[1] for c in checks):
            st.error("At least one check failed. Re-run the pipeline and analysis scripts.")

    st.markdown("#### Sources and method")
    st.markdown(
        f"- Trip data: [Capital Bikeshare System Data]({prov['source_page']}), monthly files "
        f"{prov['requested_window'][0]}–{prov['requested_window'][1]}, used under the "
        f"[Data License Agreement]({prov['license']}). File checksums are in `data/processed/provenance.json`.\n"
        f"- Pricing context: [Capital Bikeshare 2025 price update]({PRICE_SOURCE}).\n"
        "- Jurisdictions: US Census Bureau cartographic boundary file, states 2023.\n"
        "- Processing: `final_project/prepare_data.py` (validation report in `data/processed/validation_report.md`); "
        "analysis: `final_project/analyze_story.py` (findings in `analysis/story_findings.md`).\n"
        "- Each ride is counted once, on the date and hour it started. Rides under 1 minute or over 24 hours are "
        "excluded.")


# ================================================================== TAB 6
# Demand Predictor: a client for the FastAPI server in final_project/server/.
# Streamlit never predicts by itself. It builds the request from the prepared
# daily table and shows what the server returns. If the server is offline, no
# prediction is shown.
@st.cache_data
def daily_totals() -> pd.DataFrame:
    """Trips per day for each rider category, all bike types combined."""
    t = D["daily"].groupby(["date", "member_casual"])["trips"].sum().unstack("member_casual").sort_index()
    t.index = pd.to_datetime(t.index).normalize()
    return t


def lag_inputs(day: pd.Timestamp, cat: str) -> dict:
    """Request fields for `day`, built only from days before it (D-7 ... D-1)."""
    s = daily_totals()[cat]
    window = s.loc[day - pd.Timedelta(days=7): day - pd.Timedelta(days=1)]
    if len(window) != 7:
        raise ValueError("Seven earlier days of data are needed.")
    return {
        "date": day.strftime("%Y-%m-%d"),
        "rider_category": cat,
        "prev_day_trips": int(s.loc[day - pd.Timedelta(days=1)]),
        "prev_7day_avg_trips": round(float(window.mean()), 2),
        "same_weekday_last_week_trips": int(s.loc[day - pd.Timedelta(days=7)]),
    }


def default_api_url() -> str:
    """API_URL from the environment, then Streamlit secrets, then the local default."""
    url = os.environ.get("API_URL")
    if not url:
        try:
            url = st.secrets["API_URL"]
        except Exception:  # no secrets file or no key
            url = None
    return (url or "http://localhost:8000").rstrip("/")


def api_get(url: str, path: str, timeout: float) -> tuple[dict | None, str | None]:
    try:
        r = requests.get(f"{url}{path}", timeout=(4, timeout))
        r.raise_for_status()
        return r.json(), None
    except requests.ConnectionError:
        return None, "offline"
    except requests.Timeout:
        return None, "timeout"
    except (requests.RequestException, ValueError) as err:
        return None, str(err)


@st.cache_data(ttl=20, show_spinner=False)
def api_health(url: str):
    return api_get(url, "/health", 60)


@st.cache_data(ttl=600, show_spinner="Loading model evaluation from the server…")
def api_model_info(url: str):
    return api_get(url, "/model-info", 60)


def fmt_thr(v: float) -> str:
    """Thresholds are medians and can end in .5; show them exactly (no re-rounding)."""
    return f"{v:,.0f}" if float(v).is_integer() else f"{v:,.1f}"


def ece_from_predictions(ev: dict, split: str) -> float:
    """Expected calibration error from the server's per-day held-out predictions.

    Same definition as train_model.py (10 equal-width bins, row-weighted |mean P - observed share|).
    The stored summary value is already rounded to 4 decimals (0.0565 for test), and rounding that
    again to 3 decimals gives 0.057; the unrounded value is 0.05648, i.e. 0.056. Recomputing from the
    predictions keeps the "round once" rule used everywhere else in the app.
    """
    hp = [r for r in ev["held_out_predictions"] if r["split"] == split]
    p = np.array([r["p_high"] for r in hp], dtype=float)
    y = np.array([r["observed_high"] for r in hp], dtype=float)
    idx = np.clip(np.digitize(p, np.linspace(0, 1, 11)[1:-1]), 0, 9)
    return float(sum((idx == b).sum() / len(y) * abs(p[idx == b].mean() - y[idx == b].mean())
                     for b in range(10) if (idx == b).any()))


MODEL_NAMES = {"random_forest": "Random Forest", "logistic_regression": "Logistic regression",
               "persistence": "Persistence (yesterday's level)", "majority_class": "Majority class"}


def model_style() -> dict:
    seg = T["seg"]
    return {"random_forest": (seg["e_station"], "solid"), "logistic_regression": (seg["e_dockless"], "dash"),
            "persistence": (seg["classic"], "dot")}


with tab6:
    st.markdown("### Demand predictor: will a day be a high-demand day?")
    st.markdown(
        "This tab is a **client** for a separate FastAPI server that hosts a trained Random Forest classifier. "
        "Pick a real date and a rider category. The app builds the request from trips on the **seven days "
        "before** that date and sends it to the server's `/predict` endpoint. Everything shown below comes back "
        "from the server; the app does not make predictions itself.")
    st.caption("This tab always uses all bike types. The sidebar's trip-category and bike-type filters do not apply here.")

    with st.expander("Server connection", expanded=False):
        api_url = st.text_input("API_URL", value=default_api_url(), key="t6_api",
                                help="Set the API_URL environment variable or Streamlit secret to change the "
                                     "default, for example the address of a Render deployment.").strip().rstrip("/")
        if st.button("Check the server again", key="t6_recheck"):
            api_health.clear()
            api_model_info.clear()
    health, herr = api_health(api_url)
    online = health is not None and health.get("model_loaded")
    if online:
        st.success(f"Connected to the prediction server at `{api_url}` · model `{health['model_version']}`")
    else:
        why = {"offline": "nothing is answering at that address",
               "timeout": "it did not answer in time (a sleeping cloud server can take up to a minute to wake)"}
        st.warning(f"**The prediction server is not reachable** at `{api_url}`: {why.get(herr, herr or 'model not loaded')}. "
                   "Start it in a second terminal from the repository root, then press *Check the server again* "
                   "under **Server connection**:")
        st.code("python -m uvicorn server:app --app-dir final_project/server --port 8000", language="bash")
        st.caption("The historical tabs (1–5) work without the server.")

    totals = daily_totals()
    first_day = (totals.index.min() + pd.Timedelta(days=7)).date()
    last_day = totals.index.max().date()
    c1, c2, c3 = st.columns([1.1, 1, 1.2])
    with c1:
        pick = st.date_input("Day to predict", value=pd.Timestamp("2026-07-15").date(), min_value=first_day,
                             max_value=last_day, key="t6_date",
                             help=f"Any day from {first_day:%d %b %Y} to {last_day:%d %b %Y}; the first week is "
                                  "excluded because it has no seven earlier days.")
    with c2:
        cat = st.radio("Rider category", list(RIDERS), format_func=lambda r: LABEL[r], horizontal=True, key="t6_cat")
    day = pd.Timestamp(pick)
    payload = lag_inputs(day, cat)
    with c3:
        st.markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
        go_ = st.button("Predict with the server", type="primary", key="t6_go", disabled=not online,
                        width="stretch")

    st.markdown("#### Request sent to `/predict`")
    st.dataframe(pd.DataFrame([
        ("Day to predict", f"{day:%A, %d %B %Y}", "date"),
        ("Rider category", LABEL[cat], "rider_category"),
        ("Trips on the previous day", fmt_int(payload["prev_day_trips"]), "prev_day_trips"),
        ("Average daily trips, previous 7 days", f"{payload['prev_7day_avg_trips']:,.2f}", "prev_7day_avg_trips"),
        ("Trips on the same weekday last week", fmt_int(payload["same_weekday_last_week_trips"]),
         "same_weekday_last_week_trips"),
    ], columns=["Input", "Value", "JSON field"]), hide_index=True, width="stretch")
    st.caption("All three counts come from days **before** the chosen date, so the request uses no information "
               "from the day itself. The server adds calendar features (day of week, season, federal holiday).")

    if go_ and online:
        try:
            r = requests.post(f"{api_url}/predict", json=payload, timeout=(4, 60))
            body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {"detail": r.text}
            st.session_state["t6_result"] = {"payload": payload, "status": r.status_code, "body": body}
        except requests.RequestException as err:
            st.session_state["t6_result"] = {"payload": payload, "status": None, "body": {"detail": str(err)}}

    res = st.session_state.get("t6_result")
    if res and res["payload"] != payload:
        st.info("The inputs changed since the last prediction. Press **Predict with the server** to update it.")
    elif res and res["status"] == 200:
        b = res["body"]
        thr = b["demand_threshold"]
        high = b["prediction"] == "high"
        st.markdown("#### Server response")
        k = st.columns(4)
        with k[0]:
            kpi("Prediction", "High demand" if high else "Low demand",
                f"P(high) {'≥' if high else '<'} 0.5 decision rule")
        with k[1]:
            kpi("Probability of high demand", f"{b['probability_high']:.0%}", f"exact: {b['probability_high']:.4f}")
        with k[2]:
            kpi("Probability of low demand", f"{b['probability_low']:.0%}", f"exact: {b['probability_low']:.4f}")
        with k[3]:
            kpi("Demand threshold", f"{fmt_thr(thr['value'])}", thr["units"])

        pc1, pc2 = st.columns([1.25, 1])
        with pc1:
            chart_title("Predicted class probabilities", "Bars sum to 100%. The dotted line is the 50% decision rule.")
            fig = go.Figure(go.Bar(
                y=["High demand", "Low demand"], x=[b["probability_high"], b["probability_low"]], orientation="h",
                marker=dict(color=[T["accent"], "#9e9e9e"], line=dict(color="white", width=2)),
                text=[f"{b['probability_high']:.1%}", f"{b['probability_low']:.1%}"], textposition="outside",
                hovertemplate="%{y}: %{x:.1%}<extra></extra>", width=0.5))
            fig.add_vline(x=0.5, line=dict(color="#444", width=1.4, dash="dot"))
            fig.update_xaxes(range=[0, 1.12], tickformat=".0%", title="Probability")
            fig.update_yaxes(autorange="reversed")
            show_plot(style(fig, height=230, legend=False), "t6_prob")
        with pc2:
            per = b["data_period"]
            msg = b["notes"][0]
            (st.warning if per in ("train", "outside_data") else st.info)(msg)
            obs = int(totals.loc[day, cat])
            obs_high = obs >= thr["value"]
            note("observed", f"For comparison after the fact: {LABEL[cat].lower()} riders took "
                             f"<b>{fmt_int(obs)}</b> trips on {day:%d %b %Y}, which is "
                             f"<b>{'at or above' if obs_high else 'below'}</b> the {fmt_thr(thr['value'])} threshold "
                             f"(observed {'high' if obs_high else 'low'} demand). The prediction was "
                             f"<b>{'correct' if obs_high == high else 'wrong'}</b> for this day.")
        with st.expander("Details returned by the server: features, notes and raw JSON"):
            st.markdown(f"**Model:** {b['model_type']} · version `{b['model_version']}`  \n"
                        f"**Decision rule:** {b['decision_rule']}  \n**Threshold definition:** {thr['definition']}")
            st.markdown("\n".join(f"- {n}" for n in b["notes"]))
            st.dataframe(pd.DataFrame(b["features_used"].items(), columns=["Feature", "Value"]),
                         hide_index=True, width="stretch")
            st.json({"request": res["payload"], "response": b}, expanded=False)
    elif res and res["status"] == 422:
        st.error("The server rejected the request as invalid (HTTP 422).")
        st.json(res["body"])
    elif res:
        st.error(f"The prediction request failed ({res['status'] or 'no response'}). No prediction is shown.")
        st.json(res["body"])

    # ---- model evaluation, from /model-info
    st.divider()
    st.markdown("### How good is the model? Held-out evaluation")
    info, ierr = api_model_info(api_url) if online else (None, "offline")
    if info is None:
        st.info("Model evaluation is loaded from the server's `/model-info` endpoint. Start the server to see it.")
    else:
        meta, ev = info["metadata"], info["evaluation"]
        sp = meta["splits"]
        thr_m, thr_c = (meta["target"]["thresholds"][c]["value"] for c in ("member", "casual"))
        st.markdown(
            f"**What “high demand” means.** {meta['target']['definition']} "
            f"Thresholds: **{fmt_thr(thr_m)}** member trips per day and **{fmt_thr(thr_c)}** casual trips per day.  \n"
            f"**Chronological split, never shuffled:** train {sp['train']['start']} to {sp['train']['end']} "
            f"({sp['train']['rows']:,} rows), validation {sp['validation']['start']} to {sp['validation']['end']} "
            f"({sp['validation']['rows']:,} rows, used to choose settings), test {sp['test']['start']} to "
            f"{sp['test']['end']} ({sp['test']['rows']:,} rows, never used for any choice). One row = one day × one "
            f"rider category.")
        split_sel = st.segmented_control("Evaluation period", ["test", "validation"], default="test",
                                         format_func=lambda s: {"test": "Test (2026, held out)",
                                                                "validation": "Validation (Jul–Dec 2025)"}[s],
                                         key="t6_split") or "test"
        m = meta["metrics"][split_sel]
        rows = []
        for name in ("random_forest", "logistic_regression", "persistence", "majority_class"):
            v = m[name]
            rows.append({"Model": MODEL_NAMES[name], "Accuracy": v["accuracy"], "Precision": v["precision"],
                         "Recall": v["recall"], "F1": v["f1"], "ROC-AUC": v["roc_auc"], "Brier": v["brier"],
                         "Log loss": v["log_loss"] if v["log_loss"] is not None else np.nan})
        num = st.column_config.NumberColumn(format="%.3f")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                     column_config={c: num for c in ("Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "Brier",
                                                     "Log loss")})
        rf_t, pe_t = meta["metrics"]["test"]["random_forest"], meta["metrics"]["test"]["persistence"]
        bc = meta["metrics_by_category"]["test"]
        st.caption(
            "“High demand” is the positive class. Precision, recall and F1 use the 0.5 decision rule. Brier score "
            "and log loss measure probability quality (lower is better). The persistence rule outputs no probability: "
            "its ROC uses yesterday's trips relative to the threshold, and its Brier score equals its error rate. The "
            "majority-class baseline predicts the more common training class for every day; training was split 50/50 "
            "by construction, so it predicts “low” every time.")
        note("observed",
             f"On the held-out 2026 test days, the Random Forest's accuracy is {rf_t['accuracy']:.3f} against "
             f"{pe_t['accuracy']:.3f} for simply repeating yesterday's level, and its ROC-AUC is {rf_t['roc_auc']:.3f} "
             f"against {pe_t['roc_auc']:.3f}. That is a real but <b>modest</b> gain. It is weaker for casual riders "
             f"(accuracy {bc['casual']['accuracy']:.3f}, precision {bc['casual']['precision']:.3f}) than for members "
             f"(accuracy {bc['member']['accuracy']:.3f}). It predicts “high” on {rf_t['predicted_high_share']:.0%} of "
             f"test rows while {rf_t['observed_high_share']:.0%} were high, so most of its errors are false alarms.")

        e1, e2 = st.columns(2)
        with e1:
            chart_title("ROC curve, test period", "Higher and further left is better; the diagonal is guessing.")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance (AUC 0.5)",
                                     line=dict(color="#9e9e9e", width=1.4, dash="dot"), hoverinfo="skip"))
            for name, (col, dash) in model_style().items():
                cv = ev["roc_curves_test"][name]
                auc = meta["metrics"]["test"][name]["roc_auc"]
                fig.add_trace(go.Scatter(x=cv["fpr"], y=cv["tpr"], mode="lines", name=f"{MODEL_NAMES[name]} (AUC {auc:.3f})",
                                         line=dict(color=col, width=2.4 if name == "random_forest" else 2, dash=dash),
                                         hovertemplate=f"{MODEL_NAMES[name]}<br>False-positive rate %{{x:.2f}}"
                                                       f"<br>True-positive rate %{{y:.2f}}<extra></extra>"))
            fig.update_xaxes(title="False-positive rate", range=[0, 1], tickformat=".0%")
            fig.update_yaxes(title="True-positive rate", range=[0, 1.02], tickformat=".0%")
            style(fig, height=420).update_layout(
                margin=dict(t=12), legend=dict(orientation="v", yanchor="bottom", y=0.03, xanchor="right", x=0.98,
                                               bgcolor="rgba(255,255,255,0.92)", bordercolor="#e3e3e3", borderwidth=1))
            show_plot(fig, "t6_roc")
            table(pd.DataFrame([{"Model": MODEL_NAMES[n], "Test ROC-AUC": round(meta["metrics"]["test"][n]["roc_auc"], 4)}
                                for n in model_style()]), key="t6_tbl_roc")
        with e2:
            cm = m["random_forest"]["confusion_matrix"]
            chart_title(f"Confusion matrix, Random Forest, {split_sel} period",
                        f"{m['random_forest']['n']:,} day × category rows; 0.5 decision rule.")
            z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
            tot = sum(sum(r) for r in z)
            txt = [[f"<b>{v:,}</b><br>{v / tot:.1%}" for v in r] for r in z]
            seq = T["seq"]["member"]
            fig = go.Figure(go.Heatmap(z=z, x=["Predicted low", "Predicted high"], y=["Observed low", "Observed high"],
                                       text=txt, texttemplate="%{text}", textfont=dict(size=15),
                                       colorscale=[[0, seq[0]], [0.5, seq[1]], [1, seq[2]]], showscale=False,
                                       xgap=2, ygap=2, hovertemplate="%{y}, %{x}: %{z:,} rows<extra></extra>"))
            fig.update_yaxes(autorange="reversed")
            show_plot(style(fig, height=420, legend=False), "t6_cm")
            table(pd.DataFrame({"": ["Observed low", "Observed high"], "Predicted low": [cm["tn"], cm["fn"]],
                                "Predicted high": [cm["fp"], cm["tp"]]}), key="t6_tbl_cm")

        e3, e4 = st.columns(2)
        with e3:
            fi = pd.DataFrame(ev["feature_importance"]).sort_values("permutation_mean")
            chart_title("Feature importance, test period",
                        "Drop in test ROC-AUC when one feature is shuffled (30 repeats; bars show ± 1 SD).")
            fig = go.Figure(go.Bar(y=fi["label"], x=fi["permutation_mean"], orientation="h",
                                   error_x=dict(type="data", array=fi["permutation_std"], color="#555", thickness=1.2),
                                   marker=dict(color=T["seg"]["e_station"], line=dict(color="white", width=1)),
                                   hovertemplate="%{y}<br>ROC-AUC drop %{x:.4f}<extra></extra>"))
            fig.add_vline(x=0, line=dict(color="#9e9e9e", width=1))
            fig.update_xaxes(title="Drop in ROC-AUC when shuffled")
            show_plot(style(fig, height=420, legend=False), "t6_fi")
            table(fi.sort_values("permutation_mean", ascending=False)[["label", "permutation_mean", "permutation_std",
                                                                         "impurity"]]
                  .rename(columns={"label": "Feature", "permutation_mean": "Permutation (mean ROC-AUC drop)",
                                   "permutation_std": "Permutation SD", "impurity": "Impurity importance (training)"}),
                  key="t6_tbl_fi")
        with e4:
            cal = ev["calibration"][split_sel]
            cb = pd.DataFrame(cal["bins"])
            chart_title(f"Calibration, Random Forest, {split_sel} period",
                        f"Do days given probability p turn out high p of the time? Expected calibration error "
                        f"{ece_from_predictions(ev, split_sel):.3f}. Marker size = number of rows.")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect calibration",
                                     line=dict(color="#9e9e9e", width=1.4, dash="dot"), hoverinfo="skip"))
            fig.add_trace(go.Scatter(
                x=cb["mean_predicted"], y=cb["observed_high_share"], mode="lines+markers", name="Random Forest",
                line=dict(color=T["seg"]["e_station"], width=2),
                marker=dict(size=np.clip(np.sqrt(cb["n"]) * 1.6, 8, 24), color=T["seg"]["e_station"],
                            line=dict(color="white", width=2)),
                customdata=cb[["n", "bin_low", "bin_high"]].values,
                hovertemplate="Predicted %{customdata[1]:.1f}–%{customdata[2]:.1f} (mean %{x:.2f})<br>"
                              "Observed high share %{y:.2f}<br>%{customdata[0]} rows<extra></extra>"))
            fig.update_xaxes(title="Mean predicted probability of high demand", range=[0, 1])
            fig.update_yaxes(title="Observed share of high-demand days", range=[0, 1.02])
            style(fig, height=420).update_layout(
                margin=dict(t=12), legend=dict(orientation="v", yanchor="bottom", y=0.03, xanchor="right", x=0.98,
                                               bgcolor="rgba(255,255,255,0.92)", bordercolor="#e3e3e3", borderwidth=1))
            show_plot(fig, "t6_cal")
            table(cb.rename(columns={"bin_low": "From", "bin_high": "To", "n": "Rows", "mean_predicted": "Mean predicted",
                                     "observed_high_share": "Observed high share"}), key="t6_tbl_cal")

        hp = pd.DataFrame(ev["held_out_predictions"])
        hp["date"] = pd.to_datetime(hp["date"])
        hp = hp.loc[hp["rider_category"] == cat]
        chart_title(f"Held-out predictions over time, {LABEL[cat].lower()} riders",
                    "Each point is one day's predicted probability of high demand (validation and test periods). "
                    "Filled circles: the day was observed high; open diamonds: observed low.")
        fig = go.Figure()
        for flag, nm, sym, col in ((1, "Observed high", "circle", T["accent"]),
                                   (0, "Observed low", "diamond-open", "#7a7a7a")):
            s_ = hp.loc[hp["observed_high"] == flag]
            fig.add_trace(go.Scatter(x=s_["date"], y=s_["p_high"], mode="markers", name=nm,
                                     marker=dict(symbol=sym, size=7, color=col, line=dict(width=1.2, color=col)),
                                     customdata=s_[["trips", "split"]].values,
                                     hovertemplate="%{x|%a %d %b %Y}<br>P(high) %{y:.2f}<br>Observed %{customdata[0]:,} "
                                                   "trips (%{customdata[1]})<extra>" + nm + "</extra>"))
        fig.add_hline(y=0.5, line=dict(color="#444", width=1.2, dash="dot"))
        fig.add_vline(x=pd.Timestamp(sp["test"]["start"]).timestamp() * 1000,
                      line=dict(color="#444", width=1, dash="dash"))
        fig.add_annotation(x=pd.Timestamp(sp["test"]["start"]), y=1.08, text="Test period begins", showarrow=False,
                           xanchor="left", xshift=4, font=dict(size=11, color="#444"))
        if day >= hp["date"].min():
            fig.add_vline(x=day.timestamp() * 1000, line=dict(color=T["casual"] if theme_name.startswith("Colour") else "#000",
                                                               width=1.6))
        fig.update_yaxes(title="Predicted probability of high demand", range=[-0.03, 1.13], tickformat=".0%")
        show_plot(style(fig, height=380), "t6_time")
        table(hp[["date", "trips", "observed_high", "p_high", "split"]]
              .rename(columns={"date": "Date", "trips": "Observed trips", "observed_high": "Observed high (1 = yes)",
                               "p_high": "Predicted P(high)", "split": "Period"}), key="t6_tbl_time")
        if day >= hp["date"].min():
            st.caption(f"The solid vertical line marks the selected day, {day:%d %b %Y}.")

        st.markdown("#### Limitations")
        st.markdown("\n".join(f"- {t_}" for t_ in meta["limitations"]) +
                    f"\n- Settings were chosen by {meta['hyperparameters']['selected_by']}: max depth {meta['hyperparameters']['max_depth']}, minimum leaf size "
                    f"{meta['hyperparameters']['min_samples_leaf']}, features per split "
                    f"“{meta['hyperparameters']['max_features']}”, {meta['hyperparameters']['n_estimators']} trees.")
