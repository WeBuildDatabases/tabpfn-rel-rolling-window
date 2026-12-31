"""Hand-engineered baseline (no credits): the features an analyst would build by
hand from the three tables (own and neighbour windows, inverse-distance-weighted
neighbour snow, the station's own past labels) plus the stock DFS columns, fed to
LightGBM. Same rows as the main ladder; label = snow depth >= 25 mm on D + h.
"""
from __future__ import annotations

import json
import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd

L, OUT = "results/ladder", "results/horizon"
st = pd.read_parquet("data/tables_full/stations.parquet")
ids = st.station_id.to_numpy()
fitk, keys = pd.read_parquet(f"{L}/fit_keys.parquet"), pd.read_parquet(f"{L}/test_keys.parquet")
fa = pd.DataFrame({"station": ids[fitk.station_id.astype(int)], "timestamp": pd.to_datetime(fitk.timestamp),
                   "snow_on_ground": fitk.snow_on_ground.to_numpy(), "split": "fit"})
ta = pd.DataFrame({"station": keys.station.to_numpy(), "timestamp": pd.to_datetime(keys.timestamp),
                   "snow_on_ground": keys.y.to_numpy(), "split": "test"})
anchors = pd.concat([fa, ta], ignore_index=True)
con = duckdb.connect()
con.register("anchors", anchors)
con.sql("CREATE TABLE obs AS SELECT * FROM 'data/tables_full/daily_obs.parquet'")
con.sql("CREATE TABLE nb AS SELECT * FROM 'data/tables_full/station_neighbors.parquet'")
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


hand = anchors[["station", "timestamp", "split"]].merge(lags, on=["station", "timestamp"], how="left")
hand = hand.merge(own, left_on=["station", "timestamp"], right_on=["key_station", "timestamp"], how="left").drop(columns="key_station")
hand = hand.merge(nbr, left_on=["station", "timestamp"], right_on=["key_station", "timestamp"], how="left").drop(columns="key_station")
assert len(hand) == len(anchors)
Xs_tr = pd.read_parquet(f"{L}/X_train_R1_stock.parquet").apply(pd.to_numeric, errors="coerce")
Xs_te = pd.read_parquet(f"{L}/X_test_R1_stock.parquet")[Xs_tr.columns].apply(pd.to_numeric, errors="coerce")
hc = [c for c in hand.columns if c not in ("station", "timestamp", "split")]
H_tr = hand[hand.split == "fit"][hc].reset_index(drop=True).apply(pd.to_numeric, errors="coerce")
H_te = hand[hand.split == "test"][hc].reset_index(drop=True).apply(pd.to_numeric, errors="coerce")
A = pd.concat([Xs_tr.reset_index(drop=True), H_tr], axis=1); B = pd.concat([Xs_te.reset_index(drop=True), H_te], axis=1)
A.columns = B.columns = [f"f{i}" for i in range(A.shape[1])]
print("hand features", len(hc), "total", A.shape[1], flush=True)
ob = pd.read_parquet("data/tables_full/daily_obs.parquet", columns=["station_id", "obs_date", "snwd"]).dropna(subset=["snwd"]).set_index(["station_id", "obs_date"]).snwd
def label(st_, ts, h):
    idx = pd.MultiIndex.from_arrays([st_, ts + pd.Timedelta(days=h - 1)])
    v = ob.reindex(idx).to_numpy(); return (v >= 25).astype(float), ~np.isnan(v)
es = (fa.timestamp >= "2023-11-01").to_numpy()
res = []
for h in (1, 2, 3, 5, 7):
    ytr, mtr = label(fa.station.to_numpy(), fa.timestamp, h); yte, mte = label(ta.station.to_numpy(), ta.timestamp, h)
    ps = []
    for seed in (0, 1, 2):
        prm = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_data_in_leaf=50,
                   feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=seed)
        tr, va = mtr & ~es, mtr & es
        m = lgb.train(prm, lgb.Dataset(A[tr], ytr[tr]), 3000, valid_sets=[lgb.Dataset(A[va], ytr[va])],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        m = lgb.train(prm, lgb.Dataset(A[mtr], ytr[mtr]), m.best_iteration)
        ps.append(m.predict(B[mte]))
    p = np.mean(ps, axis=0); y = yte[mte]
    rec = {"h": h, "n": int(mte.sum()), "brier_hand_gbdt": float(np.mean((p - y) ** 2))}
    print(json.dumps(rec), flush=True); res.append(rec)
    np.save(f"{OUT}/hand_h{h}.npy", p)
json.dump(res, open(f"{OUT}/hand.json", "w"), indent=1)
