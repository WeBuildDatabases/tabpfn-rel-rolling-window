# Fresh Snow — pre-registration

Written 15 Dec 2026, before any model has been scored on the test winter (2024–25).
Results seen so far: a free LightGBM gate and one TabPFN-Rel fit, both on 500
stations scored on the 2023–24 winter (the validation winter). Neither looked at 2024–25.

## Question

Does giving TabPFN-Rel recency windows over linked tables (its own station's last
7/30 days and last 3 readings, and the same for the 5 nearest stations) improve a
7-day snow-on-the-ground forecast?

## Data and task

- NOAA GHCN-Daily, US and Canada. Three tables: `stations`, `daily_obs`
  (snow depth, snowfall, precipitation, max/min temperature) and
  `station_neighbors` (each target's 5 nearest stations within 100 km).
- Stations: a seeded random sample of 2,500 targets among stations that reported
  snow depth on at least 80% of core winter days (15 Nov–15 Mar) in every training
  winter (2019–20 to 2022–23), and that have at least 3 such stations within 100 km.
  Neighbours are chosen by distance among those same stations. The test winter plays
  no part in choosing stations or neighbours.
- Label: snow depth ≥ 25 mm on exactly the 7th day after the issue date D. Anchors
  are D+1 00:00 so that features see readings up to and including D. Weekly anchors,
  target dates 15 Nov–15 Mar.
- Train on winters 2019–20 to 2023–24 (the last one doubles as the early-stopping
  set for LightGBM). Test on every weekly anchor of 2024–25.

## Rungs (identical rows and cutoffs; checked by row count and key hash)

| Rung | Features |
|---|---|
| R1 stock | TabPFN-Rel's current hosted recipe (`tabpfn-rel-client-latest`) |
| R2 +lags | R1 + its own past-label option (`with_history_features`) |
| R3 +own | R2 + windows over the station's own readings |
| R4 +nbr | R3 + windows over the nearby stations' readings (Fresh Snow) |

Each rung runs on TabPFN-Rel (hosted TabPFN-4) with seeds 0, 1, 2, and on LightGBM
(one seed) with the same feature matrix. References: training base rate,
persistence (snow depth on D ≥ 25 mm), station climatology (training-winter share
of snowy labels for the station and calendar month).

## Evaluation

- **Main regime (whole winter):** one fit per rung and seed on all training labels; the
  database runs to the end of the test winter, and every row's features are cut off at
  its own anchor (strict `<`). Label history includes earlier test weeks, all dated
  before each anchor. This differs from RelArena's frozen-snapshot rule; we say so.
- **Strict check:** RelArena's protocol unchanged (database frozen at the test date,
  one anchor) on three dates chosen now: 2024-12-14, 2025-01-11, 2025-02-08, for R1–R4,
  seed 0.
- **Metric:** Brier score. Also reported: AUC, reliability.
- **Uncertainty:** paired bootstrap over stations (1,000 resamples) and over
  week × 5° region blocks.
- **Slices, defined from inputs only:** "bare at issue date" (own snow depth on the last
  reading before the anchor < 25 mm or missing); "no own report in the last 7 days".

## Success bar (primary: R4 vs R3 on TabPFN-Rel, mean of 3 seeds)

Fresh Snow's neighbour windows **help** if the 95% station-bootstrap interval of
ΔBrier (R4 − R3) lies below 0 **and** the relative gain is at least 1% over all rows
**or** at least 3% on the bare-at-issue-date slice. Otherwise we report "no meaningful
neighbour effect" and lead with the memory result (R3 vs R2).

Secondary, reported either way: R3 vs R2 (own memory), R2 vs R1, R4 vs R1, and the
same comparisons on LightGBM.

## Storm example rule (for the video)

Among 2024–25 test rows where the station's own snowfall on D was 0 or missing, take the
row with the largest snowfall on D at any of its neighbours. Show that row whatever the
models said, with both R3 and R4 forecasts and the outcome. Also report how many
rows had a neighbour snowfall on D of at least 50 mm with none at the station, and
R3 and R4 Brier scores on those rows, plus the single row in that set where R4 did
worst relative to R3.

## Things we will not do

Change the stations, neighbours, windows, label, dates or success bar after seeing
any 2024–25 result. Any change for a technical failure is logged here with a date.
