"""Feature definitions shared by the training script and the FastAPI server.

Every feature is known *before* the day being predicted:

* calendar features of the target day (day of week, month, season, federal holiday),
  which are known in advance;
* the rider category (member or casual), chosen by the user;
* three counts of trips that happened *before* the target day, all bike types combined,
  for the same rider category:
    - prev_day_trips                : trips on day D-1
    - prev_7day_avg_trips           : mean daily trips over D-7 ... D-1
    - same_weekday_last_week_trips  : trips on day D-7

The Streamlit client computes the three counts from the prepared daily table and sends
them to the server; the server adds the calendar features with build_feature_row().
"""
from __future__ import annotations

from datetime import date
from functools import lru_cache

import numpy as np
from pandas.tseries.holiday import USFederalHolidayCalendar

FEATURES = [
    "is_member",
    "day_of_week",
    "is_weekend",
    "is_federal_holiday",
    "month",
    "day_of_year_sin",
    "day_of_year_cos",
    "prev_day_trips",
    "prev_7day_avg_trips",
    "same_weekday_last_week_trips",
]

FEATURE_LABELS = {
    "is_member": "Rider category (member = 1)",
    "day_of_week": "Day of week",
    "is_weekend": "Weekend",
    "is_federal_holiday": "US federal holiday",
    "month": "Month",
    "day_of_year_sin": "Season (day of year, sine)",
    "day_of_year_cos": "Season (day of year, cosine)",
    "prev_day_trips": "Trips on the previous day",
    "prev_7day_avg_trips": "Average daily trips, previous 7 days",
    "same_weekday_last_week_trips": "Trips on the same weekday last week",
}


@lru_cache(maxsize=1)
def federal_holidays() -> frozenset:
    hol = USFederalHolidayCalendar().holidays(start="2023-01-01", end="2030-12-31")
    return frozenset(d.date() for d in hol)


def calendar_features(day: date) -> dict:
    doy = day.timetuple().tm_yday
    days_in_year = 366 if (day.year % 4 == 0 and (day.year % 100 != 0 or day.year % 400 == 0)) else 365
    angle = 2 * np.pi * (doy - 1) / days_in_year
    return {
        "day_of_week": day.weekday(),            # Monday = 0
        "is_weekend": int(day.weekday() >= 5),
        "is_federal_holiday": int(day in federal_holidays()),
        "month": day.month,
        "day_of_year_sin": float(np.sin(angle)),
        "day_of_year_cos": float(np.cos(angle)),
    }


def build_feature_row(day: date, rider_category: str, prev_day_trips: float,
                      prev_7day_avg_trips: float, same_weekday_last_week_trips: float) -> dict:
    row = {"is_member": int(rider_category == "member")}
    row.update(calendar_features(day))
    row.update({
        "prev_day_trips": float(prev_day_trips),
        "prev_7day_avg_trips": float(prev_7day_avg_trips),
        "same_weekday_last_week_trips": float(same_weekday_last_week_trips),
    })
    return row
