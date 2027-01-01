# Fresh Snow: rolling windows on a 7-day snow forecast

This folder holds the experiment behind the rolling time-window feature
(`window_days`, see `src/tabpfn_rel/windows.py`). It is not part of the
package.

> The station next door got 9 inches yesterday. Stock TabPFN-Rel never noticed.
> With a 7-day memory for linked tables, it can see the storm one town over.

## Task

- **Data:** NOAA GHCN-Daily (public domain, from the `noaa-ghcn-pds` AWS Open Data
  bucket), US and Canada, in three tables:
  - `stations` (lat, lon, elevation, state);
  - `daily_obs` (snow depth, snowfall, precipitation, max/min temperature);
  - `station_neighbors` (each station's 5 nearest stations within 100 km).
- **Question:** will a station have at least 1 inch (25 mm) of snow on the
  ground exactly 7 days after the issue date? Target dates 15 Nov to 15 Mar,
  one anchor a week.
- **Sample:** 2,500 target stations (5,387 stations in the database, 5.7M
  readings). Fit on winters 2019–20 to 2023–24, score all of 2024–25: 40,439
  forecasts. Stations were chosen on the training winters only.

The analysis was pre-registered before any 2024–25 result:
[`PREREGISTRATION.md`](PREREGISTRATION.md).

## Results

Hosted TabPFN-4 (`client-2026-12-01` settings), 3 seeds, identical rows and
cutoffs for every rung. CIs are 95% paired bootstraps over stations.

| Rung | Brier ↓ | AUC |
|---|---|---|
| Persistence (snow now → snow in 7 days) | 0.159 | |
| Climatology (station's usual rate) | 0.121 | |
| R1 stock (`client-latest`) | 0.137 | 0.901 |
| R2 + `with_history_features` | 0.117 | 0.918 |
| R3 + own windows (`window_linked: False`) | 0.104 | 0.923 |
| R4 + linked windows (`client-windows`) | **0.102** | **0.926** |

| Comparison | Gain | 95% CI |
|---|---|---|
| Windows vs the best existing setting (R4 vs R2) | **12.8%** | 11.7% to 13.9% |
| Own windows vs R2 | 11.3% | 10.4% to 12.4% |
| Linked vs own windows (pre-registered primary) | 1.6% | 1.3% to 1.9% |
| Windows vs plain stock | 25.6% | 23.7% to 27.7% |

On three pre-chosen dates under the strict frozen-snapshot protocol, linked
windows scored best each time (0.095, 0.109, 0.172 against own windows' 0.101,
0.111, 0.184). On 1,270 forecasts where a neighbor got at least 2 inches of new
snow and the station got none, linked windows cut error by 9.5% against own
windows.

**Example.** Eaton Rapids, Michigan, forecast issued 10 Jan 2025 for 17 Jan. The
station was bare; neighbors had 2.5 to 4.3 in of new snow. Stock said 19%, own
windows 37%, linked windows 41%. There were 4 in on the ground on 17 Jan.

Result files: [`results/`](results/) (`results.json` holds every number above).

The linked-window rung (R4) was refit after review fixes to `windows.py`
(a neighbor with no recent readings now counts as zero, and duplicate links
count once). The numbers above come from the fixed code. The three strict-check
dates used the earlier version.

## How long does a neighbor's news last?

Added after the pre-registered study, so treat it as exploratory. Same rows and
window features; the label moves to 1, 3 and 7 days ahead. TabPFN-Rel on hosted
TabPFN-4 (3 seeds; 3 days is one seed). CIs resample whole stations. "Storm next
door" means the station was bare on the issue date and a linked neighbor got
2 inches (51 mm) or more of new snow that day (about 430 forecasts).

| Forecast for | Gain from neighbors, all forecasts | After a storm next door |
|---|---|---|
| Tomorrow | 7.9% (6.7 to 9.2) | 30% (20 to 41) |
| 3 days | 1.5% (0.9 to 2.1) | 11% (5 to 17) |
| A week | 1.6% (1.3 to 1.9) | 5% (3 to 7) |

The neighbors' news is worth most tomorrow and fades within three days. A
LightGBM check on the same features (1, 2, 3, 5 and 7 days) shows the same
shape: 7.5%, 3.7%, 3.5%, 1.1%, 1.4%. A hand-built baseline (53 analyst-style
features plus stock DFS) did worse than the generic windows at every horizon.

Eaton Rapids on 10 Jan 2025, asked about the next day: TabPFN-Rel gave 21% on
its own history and 68% with the neighbors. It had 3 in on 11 Jan.

Scripts: `src/horizon_lgbm.py`, `src/hand_baseline.py`, `src/build_cases.py`,
`src/tabpfn_horizon.py`. Results: `results/horizon/`. The extra TabPFN runs
(1 and 3 days) cost about 1.49M credits.

## Live test: Christmas 2026

On 20 Dec 2026 we forecast 23, 24 and 25 Dec for all 2,500 stations (one
seed each of own windows and with neighbors, about 504k credits), saved the
file with a SHA-256 fingerprint and graded it on 29 Dec against NOAA. Both
versions scored 0.118 overall against 0.248 for the usual rate. The neighbors
tied a week ahead, as the horizon study predicts. Of 353 stations given 80% or
more for Christmas Eve, 99% had snow.

## The page

`docs/index.html` is built by `page/build_page.py` from `page/page_template.html`.
It reads the result files and per-row predictions from the full working
directory (the `.npy` prediction files are not committed).

## Reproduce

Run from this folder, with the package installed (`pip install -e "../..[api]"`)
plus `duckdb lightgbm scikit-learn pyarrow`, and `TABPFN_ACCESS_TOKEN` set.

```bash
python src/download.py                       # about 700 MB into data/raw
python src/build_tables.py                   # 500-station dev set (winters 2019–23)
python src/smoke_dfs.py && python src/gate.py && python src/check_windows.py
python src/build_tables.py --last-winter 2024 --select-last-winter 2023 \
    --n-targets 2500 --out data/tables_full
python src/run_ladder.py                     # R1–R4 × 3 seeds, about 2.1M credits
python src/run_strict.py                     # strict check, about 1.8M credits
python src/evaluate.py                       # writes results/final/results.json
```

`smoke_dfs.py`, `gate.py` and `check_windows.py` use LightGBM only and cost no
credits.
