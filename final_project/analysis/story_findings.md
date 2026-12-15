# Story findings: Phase 2 exploratory analysis

**Project:** DC Mobility Intelligence. **Data:** Capital Bikeshare official trip
history, 1 January 2024 to 31 October 2026, 17,871,304 valid trips (Phase 1
pipeline v1.0.1).

**Source of every number:** the CSV files in this folder, produced by
`final_project/analyze_story.py`. Nothing here is estimated by hand.

**Wording rules.** "Member" and "casual" are subscription categories. They are
not trip purposes. No event mentioned here has been shown to cause anything.

---

## 0. Definitions used

| Term | Meaning |
|---|---|
| **Matched period** | January–October of each year. October 2026 is the last complete month, so whole-year totals would compare 12 months with 10. |
| **YoY %** | (trips in month *m* of year *y* − trips in month *m* of year *y−1*) ÷ trips in month *m* of year *y−1* × 100. The denominator is always the same calendar month of the earlier year. |
| **Index vs 2024** | Trips ÷ trips in the same calendar month of 2024 × 100. A value of 100 means the 2024 level. |
| **Decline** | A month below the same month one year earlier. A **sustained decline** is 3 or more consecutive such months. |
| **Recovered to the prior-year level** | After a sustained decline, YoY ≥ 0 for at least 2 consecutive months. |
| **Recovered to the 2024 level** | Trips ≥ the same calendar month of 2024. |
| **Not recovery** | A rise from one month to the next. Ridership is strongly seasonal; for example, every year rises from February to March. |
| **Rounding** | Every reported value is rounded **once**, from the unrounded calculation, to the precision shown. The CSVs in this folder store 4 decimals; do not round those again (re-rounding 1.4050 gave a wrong 1.41 for a true value of 1.404974). |
| **Station start / dockless start** | Whether the trip began at a station (it has a start station ID) or away from a dock (no start station ID; the source still gives coordinates rounded to 0.01°). |

---

## 1. Data verification (Task 1)

**Phase 1 validation:** status WARN, with 0 failures. All 1,035 calendar days
are present. Rider values are only `member` and `casual`. Bike values are only
`classic_bike` and `electric_bike`.

### Warnings carried forward

* At two month boundaries, rides that cross midnight are missing from the source
  files. Based on other boundaries, this is probably no more than a few hundred
  rides each.
  * 2026-03 → 2026-04
  * 2026-09 → 2026-10
* 205 rides that were published twice were removed in Phase 1.

### Days flagged as unusually low

These are not interpreted here:

* 2025-01-06
* 2026-01-25
* 2026-01-26

February 2026 is also unusually low for **every** segment, including station
starts by members (−20.4% YoY, the only negative month for that segment). Any
"trough" that falls in February 2026 should be read with caution. That is why a
3-month rolling YoY is also reported.

### Leap year

February 2024 has 29 days. Raw YoY for February 2025 is +15.1%; per day it is
+19.2%. Over Jan–Oct, 2024 has 305 days and 2025/2026 have 304. Both raw and
per-day figures are saved.

### Station network growth

Stations with departures grew from 761 (Jan 2024) to 872 (Oct 2026). Geographic
comparisons therefore use either:

* a **stable panel** of 696 stations with departures in all 30 Jan–Oct months
  (360 in DC, 242 in VA, 94 in MD), or
* **all trip starts** on the 0.01° grid. This includes dockless starts and
  covers 100% of trips.

The panel holds 94.1% (casual) and 96.0% (member) of 2024 station departures,
falling to 90.7% and 91.7% in 2026.

### Comparisons rated reliable

* Matched-month and Jan–Oct totals by rider type and bike type.
* Day-type and hour profiles, normalised per calendar day.
* All-starts grid comparisons.

### Comparisons that need a caveat

* **Station-only geography.** The share of member trips that start at a station
  changed sharply (see §3). A rise in station departures therefore does not mean
  more member trips in that area.
* Any single-month figure for February 2026.

---

## 2. Results (Task 2)

### 2.1 Totals for the matched period (January–October)

| Rider | 2024 | 2025 | 2026 | 2025 vs 2024 | 2026 vs 2025 | 2026 vs 2024 |
|---|---:|---:|---:|---:|---:|---:|
| All | 5,079,094 | 5,784,528 | 5,369,402 | +13.89% | −7.18% | +5.72% |
| Member | 3,317,459 | 4,076,740 | 3,852,812 | +22.89% | −5.49% | +16.14% |
| Casual | 1,761,635 | 1,707,788 | 1,516,590 | −3.06% | −11.20% | −13.91% |

* **2025 vs 2024:** members gained 759,281 trips and casual riders lost 53,847.
* **2026 vs 2025:** members lost 223,928 and casual riders lost 191,198.

Casual riders lost trips in both comparisons. Members first gained, then gave
back about 29% of that gain.

### 2.2–2.3 Monthly trips

Full series: `monthly_trips.csv`.

* **Highest months:** October 2024 for all riders (710,523) and for casual
  riders (236,804). The highest member month is October 2026 (485,267).
* **Lowest month:** February 2026 (231,522 total).

### 2.4 Year-over-year by month and rider

Full table: `yoy_by_month.csv`.

| Month | Member YoY | Casual YoY | Member index vs 2024 | Casual index vs 2024 |
|---|---:|---:|---:|---:|
| 2025-03 | +56.8% | +18.1% | 156.8 | 118.1 |
| 2025-06 | +29.2% | −3.3% | 129.2 | 96.7 |
| 2025-08 | +8.4% | −4.1% | 108.4 | 95.9 |
| 2025-09 | +1.0% | −19.3% | 101.0 | 80.7 |
| 2025-10 | −8.2% | −24.7% | 91.8 | 75.3 |
| 2025-12 | −18.2% | −34.2% | 81.8 | 65.8 |
| 2026-02 | −33.3% | −44.0% | 83.3 | 50.5 |
| 2026-04 | −8.5% | −11.4% | 134.8 | 99.8 |
| 2026-07 | −7.3% | −7.0% | 121.1 | 90.8 |
| 2026-08 | +6.9% | −11.6% | 115.8 | 84.8 |
| 2026-09 | +9.7% | +3.3% | 110.8 | 83.3 |
| 2026-10 | +11.6% | +0.6% | 102.4 | 75.7 |

**Decline and recovery, applying the definitions** (`decline_recovery_summary.csv`):

| | Member | Casual | All |
|---|---|---|---|
| Sustained decline | 2025-10 to 2026-07 (10 months) | 2025-06 to 2026-08 (15 months) | 2025-09 to 2026-07 (11 months) |
| Deepest monthly YoY | −33.3% (2026-02) | −44.0% (2026-02) | −35.7% (2026-02) |
| Deepest 3-month rolling YoY | −20.2% (2026-02) | −33.8% (2026-02) | −23.3% (2026-02) |
| Trips below prior year during the run | 494,463 | 400,244 | 844,533 |
| Back to prior-year level | from 2026-08 | from 2026-09 | from 2026-08 |
| Aug–Oct 2026 vs Aug–Oct 2025 | +9.43% | −3.09% | +5.56% |
| Aug–Oct 2026 vs Aug–Oct 2024 | +9.23% | −18.84% | −0.52% |
| 2026 months at or above the 2024 level | 9 of 10 (not Feb) | 0 of 10 (best: Apr, 99.8) | 8 of 10 |

Casual YoY was also negative in January (−2.9%) and February (−9.7%) of 2025.
That is a 2-month run, so it does not meet the "sustained" rule.

### 2.5 Rider-category shares

* **Casual share of Jan–Oct trips:** 34.68% (2024), 29.52% (2025), 28.25% (2026).
* **Monthly range:** from 37.28% (July 2024) to 18.62% (January 2026).

### 2.6 Weekdays and weekends

Figures are trips per calendar day, Jan–Oct. Federal holidays are separated out
(`daytype_jan_oct.csv`).

| Rider | Day type | 2024 | 2025 | 2026 | 2025 vs 24 | 2026 vs 25 |
|---|---|---:|---:|---:|---:|---:|
| Member | Weekday | 11,509 | 14,146 | 13,599 | +22.9% | −3.9% |
| Member | Weekend | 9,588 | 11,956 | 10,746 | +24.7% | −10.1% |
| Casual | Weekday | 5,212 | 5,001 | 4,461 | −4.0% | −10.8% |
| Casual | Weekend | 7,171 | 7,144 | 6,268 | −0.4% | −12.3% |

The weekend-to-weekday ratio is stable:

* casual: 1.38, 1.43, 1.40
* member: 0.83, 0.85, 0.79

Casual riders take more trips per day on weekends, and members take more on
weekdays, in every year. The member weekday/weekend gap widened in 2026.

### 2.7 Hour of day

Figures are weekday trips per weekday, Jan–Oct (`weekday_peak_summary.csv`).
The AM peak is starts from 07:00 to 09:59 and the PM peak is 16:00 to 18:59.

| Rider | Window | 2024 | 2025 | 2026 | 2026 vs 2025 | 2026 vs 2024 |
|---|---|---:|---:|---:|---:|---:|
| Member | AM peak | 2,259 | 2,643 | 2,775 | +5.0% | +22.8% |
| Member | PM peak | 3,290 | 4,087 | 3,985 | −2.5% | +21.1% |
| Member | Off-peak | 5,960 | 7,417 | 6,839 | −7.8% | +14.8% |
| Casual | AM peak | 690 | 641 | 572 | −10.8% | −17.2% |
| Casual | PM peak | 1,516 | 1,446 | 1,274 | −11.9% | −16.0% |
| Casual | Off-peak | 3,005 | 2,914 | 2,616 | −10.2% | −13.0% |

* **Busiest start hour:** 17:00 for both groups in all three years.
* **Members:** the AM peak takes 19.6%, 18.7% and 20.4% of weekday trips (2024,
  2025, 2026).
* **Casual riders:** the AM peak takes about 13% of weekday trips.

### 2.8 Geography

**All trip starts by jurisdiction** (station + dockless, Jan–Oct;
`jurisdiction_all_starts.csv`), as % change vs 2024:

| | DC 2025 | DC 2026 | VA 2025 | VA 2026 | MD 2025 | MD 2026 |
|---|---:|---:|---:|---:|---:|---:|
| Member | +18.5% | +17.4% | +52.6% | +7.7% | +66.8% | +4.0% |
| Casual | −4.5% | −14.6% | +1.3% | −7.5% | +14.0% | −18.2% |

**How widespread the change was, 2024 → 2026:**

| Measure | Casual | Member |
|---|---|---|
| Grid cells declining (cells with ≥ 500 starts in the base year) | 80.6% of 216, median −15.3% | 43.3% of 245, median +8.0% |
| Panel stations declining (stations with ≥ 200 departures) | 77.0% of 591, median −16.0% | 21.8% of 574, median +16.7% |

The member station figure is inflated by the docked/dockless shift (§3).

**Station-level co-movement.** Across 378 high-volume panel stations, a
station's member % change and its casual % change are only moderately related.
The Spearman correlation was 0.49 for 2024 → 2025 and 0.43 for 2025 → 2026.

**Largest casual losses, 2024 → 2025** (panel stations with ≥ 2,000 departures
in 2024). These are clustered at memorial and Mall stations:

* Lincoln Memorial: −21.9%
* Jefferson Dr & 14th St SW: −24.6%
* Henry Bacon Dr & Lincoln Memorial Circle: −25.8%
* 17th St & Independence Ave SW: −22.3%
* Arlington National Cemetery: −23.6%

**Largest member losses and gains, 2024 → 2025.**

* Largest losses, at downtown stations:
  * Thomas Circle: −13.3%
  * 7th & F St NW: −17.5%
  * 20th & L St NW: −17.5%
* Largest gains, in residential neighbourhoods:
  * 7th & R St NW / Shaw Library: +83.4%
  * 4th & Florida Ave NE: +33.1%
  * 14th & Belmont St NW: +32.3%

These are top-10 lists, not a systematic test of "downtown vs neighbourhoods"
(see §6).

### 2.9 Did members and casual riders recover at different rates in 2026?

**Yes, in level, though not in speed.**

* **Speed.** From the February 2026 trough to October 2026, YoY improved by
  almost the same amount for both groups: +44.8 percentage points for members
  and +44.7 for casual riders. Members got back to the prior-year level one
  month earlier (August vs September 2026).
* **Level.** Members are above the 2024 level, at index 102.4 in October 2026
  and above 100 in 9 of 10 months of 2026. Casual riders are at index 75.7 in
  October 2026 and did not reach the 2024 level in any month of 2026.
  * Casual "recovery to the prior-year level" means only returning to the 2025
    level, which was already depressed (2025-10 casual index: 75.3).

---

## 3. The strongest surprising results

### A. The member decline sits almost entirely in dockless e-bike trips

* **Station starts kept growing.** Member trips that **start at a station** were
  above the same month a year earlier in every month from January 2025 to
  October 2026, except February 2026 (−20.4%). For example:
  * October 2025: +7.2%
  * December 2025: +5.6%
  * April 2026: +13.2%
  * October 2026: +8.8%
* **Jan–Oct station starts by members:** 2,664,601 (2024), 3,021,182 (2025),
  3,308,951 (2026). That is +13.4% and then +9.5%.
* **Dockless member e-bike trips:**
  * Jan–Oct totals: 652,858 (2024), 1,055,558 (2025), 543,861 (2026). That is
    +61.7% and then −48.5%.
  * Between July and August 2025 they fell from 152,628 to 58,358 in a single
    month (−61.8%).
  * In that same month, member e-bike trips **starting at a station** rose from
    154,049 to 193,930.
  * The share of member trips starting at a station jumped from 67.9% to 85.9%.

**Why it matters.** The "member decline" from October 2025 to July 2026 matches
a change in where e-bike trips begin (or are recorded as beginning). It does not
match a general fall in member riding. Something changed around August 2025 in
docked versus dockless e-bike use. Possible explanations include a pricing or
parking-rule change, or a recording change. **This must be sourced before it is
described in the app;** the data alone cannot say which.

### B. The casual decline is a classic-bike decline

Casual trips by bike type, Jan–Oct:

| Casual bike type | 2024 | 2025 | 2026 | 2026 vs 2024 |
|---|---:|---:|---:|---:|
| Classic | 851,236 | 722,586 | 469,810 | −44.8% |
| Electric | 910,399 | 985,202 | 1,046,780 | +15.0% |

* Member classic-bike trips also fell, by 22.8% from 2024 to 2026.
* E-bike share of trips rose for both groups:
  * casual: 51.7% → 57.7% → 69.0%
  * member: 53.9% → 64.2% → 69.3%

**Why it matters.** Several things fit this pattern, and the trip data cannot
tell them apart:

* lower demand
* fewer classic bikes available
* different relative prices
* riders switching bike type

### C. The 2025 "record" was a member and e-bike surge, not a system-wide one

* In March 2025, member trips were 56.8% above March 2024.
* Casual trips grew in only three months of 2025 (March–May). Over Jan–Oct 2025,
  casual trips were 3.1% below 2024.
* The 2025 member gain (+759,281) split roughly evenly between:
  * dockless e-bike starts: +402,700
  * station e-bike starts: +426,531

### D. Weekday morning member trips kept growing while other member trips fell

* In 2026, member AM-peak trips per weekday rose 5.0% vs 2025.
* Off-peak member trips fell 7.8% and weekend member trips fell 10.1%.

Neither membership status nor start hour shows why someone rode. These figures
describe timing only.

---

## 4. Evidence for and against "Two Cities, One Shock"

I read "two cities" as the member and casual populations: two groups that use
the same system differently. A geographic reading (DC vs suburbs) is covered in
§2.8.

### Supports "two cities"

* **Different timing.** Casual riders are about 40% busier per day on weekends
  than weekdays (ratio about 1.4). Members are about 20% less busy on weekends
  (ratio about 0.8). 19–20% of members' weekday trips start between 07:00 and
  09:59, compared with about 13% for casual riders. Both groups' single busiest
  start hour is 17:00.
* **Different paths.** By October 2026, casual riders are 24% below October 2024
  while members are 2.4% above.
* **Different breadth of change.** From 2024 to 2026, casual starts fell in 81%
  of grid cells, compared with 43% for members.
* **Weak station-level link.** Member and casual change at the same station are
  only moderately correlated (0.43–0.49).

### Contradicts "one shock"

* **No shared onset.** Casual YoY turned persistently negative in June 2025.
  Member YoY did so in October 2025, after the August 2025 step change in
  dockless starts. Different months for each group do not fit a single shared
  shock.
* **No member drop at stations.** Member trips starting at stations did not
  decline at all, apart from February 2026.
* **Two separate shifts in bike and parking type.** One is the dockless
  e-bike step in August 2025. The other is the steady fall in classic-bike
  trips, especially casual. Together these explain most of both groups' changes.
* **Uniform casual losses.** The casual decline is spread across all hours and
  day types (−10% to −12% in 2026 vs 2025). It is not concentrated at weekday
  peaks. That pattern is what a work-schedule shock would be expected to show,
  and it does not appear here.

### Not testable with this data

Whether federal employment changes, fare changes, tourism levels or weather
affected these numbers. They can only be shown as **sourced context** next to
the data.

---

## 5. Five recommended visualisations

1. **Index vs 2024, member and casual lines (2025 and 2026, 100 = same month of
   2024).**
   * Removes seasonality without modelling.
   * Shows the defining fact directly: members return above 100 while casual
     riders stay below it.
   * Preview: `figures/03_index_vs_2024.html`.
2. **Monthly YoY % bars (or a month × rider heatmap) with a zero line and the
   sustained-decline runs shaded.**
   * Makes the decline and recovery definitions visible.
   * Shows the different onset months: June 2025 for casual riders, October 2025
     for members.
   * Preview: `figures/02_yoy_pct.html`.
3. **Segment decomposition: monthly trips by rider × bike × station/dockless,
   as small multiples.**
   * The most important new chart. It reveals the August 2025 dockless step and
     the slide in casual classic-bike trips, which aggregate lines hide.
   * Data: `segments_monthly.csv`.
4. **Weekday hour-of-day profile, trips per weekday, member vs casual, one line
   per year.**
   * Shows the "two riding patterns" on a per-day basis.
   * Shows that the member AM peak held up in 2026.
   * Preview: `figures/04_weekday_hours.html`.
5. **Map of % change in all trip starts per 0.01° cell, 2024 → 2026, member and
   casual side by side.**
   * Uses station and dockless starts together, so the docked/dockless shift
     does not show up as a false geographic change.
   * Shows casual losses spread across the map, including the Mall and memorial
     cluster.
   * Data: `grid_all_starts_change.csv`. The panel-station preview is
     `figures/05_station_change_map.html`; use it only with the dockless caveat.

All previews use Okabe–Ito colours (member blue, casual orange). They are quick
looks, not final designs.

---

## 6. Limitations and possible confounding factors

* **Trips are not riders.** Fewer trips could mean fewer people or fewer trips
  per person. The data cannot distinguish these.
* **Riders can switch category.** If casual riders became members, for example
  after a pricing change, casual trips fall and member trips rise with no change
  in behaviour. This is a strong alternative explanation for part of the 2025
  divergence and cannot be ruled out.
* **Bike supply is unknown.** There is no data on fleet size by bike type, so
  the classic-bike decline cannot be separated from classic-bike availability.
* **Pricing and parking rules are not in the data.** The August 2025 dockless
  step needs a documented source. It should be shown as context, not as a cause.
* **No weather data.** February 2026 and the flagged January days may be
  weather-related; this is unverified.
* **The station network grew** by 111 stations. This is handled with the stable
  panel and the all-starts grid, but new stations can draw trips away from
  panel stations.
* **Small source gaps** at two month boundaries, as described in §1.
* **Jurisdiction is assigned with 2023 Census state boundaries.** Each grid cell
  is assigned by its centre point, so cells along borders may be misassigned.
* **The geographic "downtown vs neighbourhoods" pattern** comes from top-10
  lists only. Testing it needs a defined area, for example the DC Central
  Business District boundary from Open Data DC.
* **Duration medians** come from 1-minute bins. Medians are 8 minutes for
  members in all years and 12 → 11 → 10 minutes for casual riders (lower bin
  edge).

---

## 7. Suggested narrative based on these findings

1. **The record.** Jan–Oct 2025 was 13.9% above Jan–Oct 2024, the highest of the
   three matched periods. The increase came from members (+22.9%) riding
   e-bikes. Casual trips were already 3.1% lower.
2. **Two riding patterns.** Casual riders are about 40% busier per day on
   weekends, while members ride more on weekdays with morning and evening
   peaks. These patterns stayed the same through every change below.
3. **The decline.** The two groups declined at different times:
   * Casual riders went below the prior year from June 2025 for 15 months.
   * Members followed from October 2025.
   * The member fall lines up with an abrupt August 2025 drop in dockless e-bike
     starts. Station-based member riding kept growing.
4. **Geography.** Casual starts fell almost everywhere, including the Mall and
   memorial stations. Member starts grew in DC (+17.4% vs 2024) and returned
   close to 2024 levels in VA and MD after a 2025 spike.
5. **Recovery and takeaways.**
   * By August–October 2026, member trips were 9.2% above the same months of
     2024. Casual trips were 18.8% below.
   * Casual riders are back to their 2025 level, but not to their 2024 level.
   * Closing message: "one system, two trajectories", with context events
     labelled as possible contributors only.

**Title options.** The data supports "two trajectories" more than "one shock".
Possible titles:

* "Two Riders, Two Bikes: How Capital Bikeshare Changed, 2024–2026"
* Keep the current title and answer "One Shock?" with the evidence above.

Either is defensible; the decision is yours.
