"""Free LightGBM gate for Fresh Snow (no TabPFN calls, no credits).

Rungs, all on identical rows (train winters 2019-20..2022-23, scored on the
2023-24 winter with each row's own cutoff):
  stock      stock TabPFN-Rel DFS features (whole-history aggregates)
  +lags      + the station's own past labels (what TabPFN-Rel's history option adds)
  +own       + 7/30-day and last-3 windows over the station's own readings
  +nbr       + the same windows over the 5 nearby stations' readings (Fresh Snow)
Every window uses readings dated before the anchor (anchor = issue date + 1 day).
"""
from __future__ import annotations

import json
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

SM = Path("results/smoke")
OUT = Path("results/gate")
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)

lab = {s: pd.read_parquet(SM / f"labels_{s}.parquet") for s in ("train", "val")}
dfs = {s: pd.read_parquet(SM / f"dfs_{s}.parquet") for s in ("train", "val")}
for s in lab:
    assert len(lab[s]) == len(dfs[s])
    lab[s]["split"] = s

anchors = pd.concat([lab["train"], lab["val"]], ignore_index=True)[["station", "timestamp", "snow_on_ground", "split"]]
con = duckdb.connect()
con.register("anchors", anchors)
con.sql("CREATE TABLE obs AS SELECT * FROM 'data/tables/daily_obs.parquet'")
con.sql("CREATE TABLE nb AS SELECT * FROM 'data/tables/station_neighbors.parquet'")

# Windowed summaries of a station's readings before each cutoff. Used for the
# station itself (own) and for every neighbour (then averaged / maxed across them).
WIN = """
SELECT a.station AS key_station, a.timestamp, o.station_id AS src,
  arg_max(o.snwd, o.obs_date) FILTER (WHERE o.snwd IS NOT NULL)            AS snwd_last,
  date_diff('day', max(o.obs_date) FILTER (WHERE o.snwd IS NOT NULL), a.timestamp) AS snwd_age,
  max(o.snwd)  FILTER (WHERE o.obs_date >= a.timestamp - INTERVAL 7 DAY)  AS snwd_max_7,
  avg(o.snwd)  FILTER (WHERE o.obs_date >= a.timestamp - INTERVAL 7 DAY)  AS snwd_mean_7,
  sum(o.snow)  FILTER (WHERE o.obs_date >= a.timestamp - INTERVAL 3 DAY)  AS snow_sum_3,
  sum(o.snow)  FILTER (WHERE o.obs_date >= a.timestamp - INTERVAL 7 DAY)  AS snow_sum_7,
  sum(o.snow)                                                             AS snow_sum_30,
  sum(o.prcp)  FILTER (WHERE o.obs_date >= a.timestamp - INTERVAL 7 DAY)  AS prcp_sum_7,
  avg(o.tmax)  FILTER (WHERE o.obs_date >= a.timestamp - INTERVAL 7 DAY)  AS tmax_mean_7,
  avg(o.tmin)  FILTER (WHERE o.obs_date >= a.timestamp - INTERVAL 7 DAY)  AS tmin_mean_7,
  count(*)     FILTER (WHERE o.obs_date >= a.timestamp - INTERVAL 7 DAY AND o.tmin < 0) AS frost_7,
  avg(o.tmax)                                                             AS tmax_mean_30,
  avg(o.snwd)                                                             AS snwd_mean_30,
  count(o.snwd) FILTER (WHERE o.obs_date >= a.timestamp - INTERVAL 7 DAY) AS snwd_n_7
FROM {src_join}
JOIN obs o ON o.station_id = {src_col}
  AND o.obs_date < a.timestamp AND o.obs_date >= a.timestamp - INTERVAL 30 DAY
GROUP BY a.station, a.timestamp, o.station_id
"""
own = con.sql(WIN.format(src_join="anchors a", src_col="a.station")).df().drop(columns="src")
# Last three snow-depth readings, in order (a short sequence, not a summary).
last3 = con.sql("""
SELECT station AS key_station, timestamp,
  max(snwd) FILTER (WHERE rn = 1) AS snwd_r1, max(snwd) FILTER (WHERE rn = 2) AS snwd_r2,
  max(snwd) FILTER (WHERE rn = 3) AS snwd_r3
FROM (
  SELECT a.station, a.timestamp, o.snwd,
         row_number() OVER (PARTITION BY a.station, a.timestamp ORDER BY o.obs_date DESC) AS rn
  FROM anchors a JOIN obs o ON o.station_id = a.station AND o.obs_date < a.timestamp
   AND o.obs_date >= a.timestamp - INTERVAL 30 DAY AND o.snwd IS NOT NULL
) WHERE rn <= 3 GROUP BY 1, 2
""").df()
own = own.merge(last3, on=["key_station", "timestamp"], how="left")
own = own.rename(columns={c: f"own_{c}" for c in own.columns if c not in ("key_station", "timestamp")})

per_nb = con.sql(WIN.format(src_join="anchors a JOIN nb ON nb.station_id = a.station",
                            src_col="nb.neighbor_id")).df()
per_nb = per_nb.merge(con.sql("SELECT station_id AS key_station, neighbor_id AS src, dist_km FROM nb").df(),
                      on=["key_station", "src"])
vals = [c for c in per_nb.columns if c not in ("key_station", "timestamp", "src", "dist_km")]
g = per_nb.groupby(["key_station", "timestamp"])
nbr = pd.concat([g[vals].mean().add_prefix("nbr_mean_"), g[vals].max().add_prefix("nbr_max_")], axis=1)
w = 1 / per_nb.dist_km.clip(lower=5)
per_nb["_w"] = w
per_nb["_wsnwd"] = per_nb.snwd_last * w
per_nb["_wsnow7"] = per_nb.snow_sum_7 * w
agg = per_nb.groupby(["key_station", "timestamp"]).agg(_w=("_w", "sum"), _ws=("_wsnwd", "sum"),
                                                       _wn=("_wsnow7", "sum"))
nbr["nbr_idw_snwd_last"] = agg._ws / agg._w
nbr["nbr_idw_snow_sum_7"] = agg._wn / agg._w
nbr["nbr_n_covered"] = per_nb.assign(c=per_nb.snwd_last >= 25).groupby(["key_station", "timestamp"]).c.sum()
nbr = nbr.reset_index()

# The station's own past labels at the previous 5 weekly anchors (label history).
allab = anchors[["station", "timestamp", "snow_on_ground"]]
lags = anchors[["station", "timestamp"]].copy()
for k in range(1, 6):
    prev = allab.assign(timestamp=allab.timestamp + pd.Timedelta(days=7 * k)).rename(
        columns={"snow_on_ground": f"lag{k}"})
    lags = lags.merge(prev, on=["station", "timestamp"], how="left")

def frame(split: str) -> pd.DataFrame:
    base = lab[split][["station", "timestamp", "snow_on_ground"]].reset_index(drop=True)
    x = base.merge(lags, on=["station", "timestamp"], how="left")
    x = x.merge(own, left_on=["station", "timestamp"], right_on=["key_station", "timestamp"], how="left").drop(columns="key_station")
    x = x.merge(nbr, left_on=["station", "timestamp"], right_on=["key_station", "timestamp"], how="left").drop(columns="key_station")
    assert len(x) == len(base) and (x.station.values == base.station.values).all()
    return pd.concat([dfs[split].reset_index(drop=True), x], axis=1)

tr, va = frame("train"), frame("val")
stock = [c for c in dfs["train"].columns if c != "d1__stations.is_target"]
lagc = [f"lag{k}" for k in range(1, 6)]
ownc = [c for c in tr.columns if c.startswith("own_")]
nbrc = [c for c in tr.columns if c.startswith("nbr_")]
rungs = {"stock": stock, "+lags": stock + lagc, "+own": stock + lagc + ownc, "+nbr": stock + lagc + ownc + nbrc,
         "own+nbr without stock": lagc + ownc + nbrc + ["d1__stations.lat", "d1__stations.lon", "d1__stations.elev"]}

y_tr, y_va = tr.snow_on_ground.to_numpy(), va.snow_on_ground.to_numpy()
# Early stopping on the last training winter only, never on the scored winter.
last_tr = tr.timestamp >= "2022-11-01"
params = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_data_in_leaf=50,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=0)
preds, out = {}, {}
for name, cols in rungs.items():
    X_tr = tr[cols].apply(pd.to_numeric, errors="coerce")
    X_va = va[cols].apply(pd.to_numeric, errors="coerce")
    X_tr.columns = X_va.columns = [f"f{i}" for i in range(len(cols))]  # LightGBM rejects DFS names
    m = lgb.train(params, lgb.Dataset(X_tr[~last_tr], y_tr[~last_tr]), 3000,
                  valid_sets=[lgb.Dataset(X_tr[last_tr], y_tr[last_tr])],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    best = m.best_iteration
    m = lgb.train(params, lgb.Dataset(X_tr, y_tr), best)
    p = m.predict(X_va)
    preds[name] = p
    out[name] = {"n_features": len(cols), "rounds": best,
                 "brier": float(np.mean((p - y_va) ** 2)), "auc": float(roc_auc_score(y_va, p))}
    print(name, out[name], flush=True)

# Reference lines: base rate from training, and persistence on the last own reading.
base_rate = y_tr.mean()
pers = (va.own_snwd_last.astype(float) >= 25).astype(float).where(va.own_snwd_last.notna(), base_rate).to_numpy()
out["ref: base rate"] = {"brier": float(np.mean((base_rate - y_va) ** 2))}
out["ref: persistence"] = {"brier": float(np.mean((pers - y_va) ** 2))}

# Slices defined from inputs only.
slices = {
    "all": np.ones(len(va), bool),
    "bare at issue date": ~(va.own_snwd_last.astype(float) >= 25).to_numpy(dtype=bool),
    "no own report in last 7 days": (va.own_snwd_n_7.astype(float).fillna(0) == 0).to_numpy(dtype=bool),
}
st = va.station.to_numpy()
ust = np.unique(st)
idx_by = {s: np.flatnonzero(st == s) for s in ust}

def paired(a: str, b: str, mask: np.ndarray, n_boot: int = 1000) -> dict:
    d = (preds[b] - y_va) ** 2 - (preds[a] - y_va) ** 2
    base = np.mean((preds[a][mask] - y_va[mask]) ** 2)
    bs = []
    for _ in range(n_boot):
        pick = np.concatenate([idx_by[s] for s in rng.choice(ust, len(ust))])
        pick = pick[mask[pick]]
        bs.append(d[pick].mean())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"n": int(mask.sum()), "brier_a": float(base), "delta": float(d[mask].mean()),
            "ci95": [float(lo), float(hi)], "rel_gain_pct": float(-d[mask].mean() / base * 100)}

comp = {}
for a, b in [("stock", "+lags"), ("+lags", "+own"), ("+own", "+nbr"), ("stock", "+nbr")]:
    for sname, mask in slices.items():
        comp[f"{b} vs {a} | {sname}"] = paired(a, b, mask)
        print(f"{b} vs {a} | {sname}: {comp[f'{b} vs {a} | {sname}']}", flush=True)

g = comp["+nbr vs +own | all"]
gb = comp["+nbr vs +own | bare at issue date"]
passed = (g["ci95"][1] < 0 and g["rel_gain_pct"] >= 1) or (gb["ci95"][1] < 0 and gb["rel_gain_pct"] >= 3)
result = {"rungs": out, "comparisons": comp, "gate_passed": bool(passed),
          "gate_rule": "neighbour windows beat own windows: 95% CI of the Brier change below 0 and relative gain >= 1% overall or >= 3% on bare-at-issue-date rows",
          "rows": {"train": int(len(tr)), "val": int(len(va)), "stations": int(len(ust))}}
(OUT / "gate.json").write_text(json.dumps(result, indent=1))
pd.DataFrame({"station": va.station, "timestamp": va.timestamp, "y": y_va, **{k: v for k, v in preds.items()}}).to_parquet(OUT / "val_preds.parquet")
print("GATE PASSED" if passed else "GATE FAILED")
