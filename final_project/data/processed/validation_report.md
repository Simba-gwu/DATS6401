# Validation report

Overall status: **WARN**

| Status | Check | Detail |
|---|---|---|
| pass | requested months published on official source | all published |
| pass | requested months processed | 34 of 34 processed |
| pass | every raw row is either valid, excluded, or a removed duplicate | all files reconcile |
| pass | duplicate ride_id within a file | none found |
| warn | same ride published in two adjacent monthly files | checked 33 file boundaries; duplicates removed: {'202406': 141, '202605': 64} |
| info | first file has no previous file to compare against | 202401 not compared with 2023-12; rides starting before the window are dropped anyway |
| info | monthly file split convention | split_by_end_time: 27 files; split_by_start_time: 7 files |
| warn | month boundaries where cross-midnight rides may be absent from the source | ['202603->202604', '202609->202610']: rides starting late on the last day of the first month and ending in the next month are in neither file and cannot be recovered; at other boundaries, files split by end time carried 12–188 cross-month rides, a rough guide to the size of each gap |
| pass | last day of window completeness | 202610 is split_by_start_time; rides starting on its last day are included |
| pass | valid trips in files minus out-of-window = trips in app tables | 17,871,304 - 0 = 17,871,304; tables: 17,871,304 |
| pass | hourly total equals daily total | 17,871,304 vs 17,871,304 |
| pass | monthly total equals daily total | 17,871,304 vs 17,871,304 |
| pass | duration histogram total equals daily total | 17,871,304 vs 17,871,304 |
| pass | station departures equal trips with a start station | 14,596,985 vs 14,596,985 |
| pass | station arrivals equal trips with an end station | 14,523,417 vs 14,523,417 |
| pass | route totals equal station-to-station trips | 13,018,226 vs 13,018,226 |
| info | kept routes cover share of station-to-station trips | routes with >= 5 trips per month and rider type cover 25%–74% of those trips (overall 65%) |
| pass | trips without a start station are mapped on the dockless grid | 3,274,319 of 3,274,319 (100.00%) have usable start coordinates |
| pass | rider types limited to member/casual | values: ['casual', 'member'] |
| pass | every calendar day in the window has trips | no gaps |
| info | unusually low days (under 25% of surrounding 29-day median) | flagged for review, may be weather or data gaps (NOT interpreted): 2025-01-06 (1,798), 2026-01-25 (833), 2026-01-26 (938) |
| pass | stations with coordinates | 912 of 912 stations geolocated |
