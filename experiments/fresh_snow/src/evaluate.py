"""Score the pre-registered ladder: TabPFN-Rel (3 seeds), LightGBM mirror, references,
paired bootstraps (stations; week x 5-degree region blocks), input-defined slices,
the strict-rule check, and the pre-registered storm example.
"""
from __future__ import annotations

import json
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

L, S, OUT = Path("results/ladder"), Path("results/strict"), Path("results/final")
OUT.mkdir(parents=True, exist_ok=True)
RUNGS = ["R1_stock", "R2_lags", "R3_own", "R4_nbr"]
NAMES = {"R1_stock": "stock", "R2_lags": "+lags", "R3_own": "+own windows", "R4_nbr": "+neighbour windows"}
keys = pd.read_parquet(L / "test_keys.parquet")
fitk = pd.read_parquet(L / "fit_keys.parquet")
y = keys.y.to_numpy().astype(float)
rng = np.random.default_rng(0)

# -- predictions ---------------------------------------------------------------
tab = {r: np.mean([np.load(L / f"pred_{r}_s{s}.npy") for s in (0, 1, 2)], axis=0) for r in RUNGS}
tab_seed = {r: [float(np.mean((np.load(L / f"pred_{r}_s{s}.npy") - y) ** 2)) for s in (0, 1, 2)] for r in RUNGS}

lgbm = {}
params = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_data_in_leaf=50,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=0)
y_fit = fitk.snow_on_ground.to_numpy()
es = (pd.to_datetime(fitk.timestamp) >= "2023-11-01").to_numpy()
for r in RUNGS:
    Xtr = pd.read_parquet(L / f"X_train_{r}.parquet")
    Xte = pd.read_parquet(L / f"X_test_{r}.parquet")[Xtr.columns]
    Xtr = Xtr.apply(pd.to_numeric, errors="coerce")
    Xte = Xte.apply(pd.to_numeric, errors="coerce")
    Xtr.columns = Xte.columns = [f"f{i}" for i in range(Xtr.shape[1])]
    m = lgb.train(params, lgb.Dataset(Xtr[~es], y_fit[~es]), 3000,
                  valid_sets=[lgb.Dataset(Xtr[es], y_fit[es])],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    m = lgb.train(params, lgb.Dataset(Xtr, y_fit), m.best_iteration)
    lgbm[r] = m.predict(Xte)

# -- inputs for slices, references and the storm rule ---------------------------
X3 = pd.read_parquet(L / "X_test_R3_own.parquet")
own_last = pd.to_numeric(X3["win[daily_obs].snwd_last1"], errors="coerce").to_numpy()
own_max7 = pd.to_numeric(X3["win[daily_obs].snwd_max_7d"], errors="coerce").to_numpy()
slices = {
    "all": np.ones(len(y), bool),
    "bare at issue date": ~(own_last >= 25),
    "no own report in last 7 days": np.isnan(own_max7),
}
base_rate = y_fit.mean()
pers = np.where(np.isnan(own_last), base_rate, (own_last >= 25).astype(float))
km = keys.assign(month=(pd.to_datetime(keys.timestamp) + pd.Timedelta(days=6)).dt.month)
fk_month = (pd.to_datetime(fitk.timestamp) + pd.Timedelta(days=6)).dt.month
clim_tab = fitk.assign(month=fk_month).groupby(["station_id", "month"]).snow_on_ground.mean()
clim = km.join(clim_tab.rename("c"), on=["station_id", "month"]).c.fillna(base_rate).to_numpy()

st = pd.read_parquet("data/tables_full/stations.parquet").set_index("station_id")
lat = st.loc[keys.station, "lat"].to_numpy()
lon = st.loc[keys.station, "lon"].to_numpy()
block = (pd.to_datetime(keys.timestamp).dt.strftime("%Y%m%d") + "_" +
         (np.floor(lat / 5)).astype(int).astype(str) + "_" + (np.floor(lon / 5)).astype(int).astype(str)).to_numpy()

def groups(labels: np.ndarray) -> list[np.ndarray]:
    _, inv = np.unique(labels, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    return np.split(order, np.cumsum(np.bincount(inv))[:-1])

G_station, G_block = groups(keys.station.to_numpy()), groups(block)

def brier(p, m=None):
    m = slices["all"] if m is None else m
    return float(np.mean((p[m] - y[m]) ** 2))

def paired(pa, pb, mask, G, n=1000):
    d = (pb - y) ** 2 - (pa - y) ** 2
    bs = []
    for _ in range(n):
        pick = np.concatenate([G[i] for i in rng.integers(0, len(G), len(G))])
        pick = pick[mask[pick]]
        bs.append(d[pick].mean())
    base = brier(pa, mask)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"n": int(mask.sum()), "brier_a": base, "brier_b": brier(pb, mask), "delta": float(d[mask].mean()),
            "ci95": [float(lo), float(hi)], "rel_gain_pct": float(-d[mask].mean() / base * 100),
            "rel_ci95_pct": [float(-hi / base * 100), float(-lo / base * 100)]}

res = {"rows": int(len(y)), "stations": int(keys.station.nunique()), "anchors": int(keys.timestamp.nunique()),
       "positive_rate": float(y.mean()),
       "references": {"base rate": brier(np.full(len(y), base_rate)), "persistence": brier(pers),
                      "climatology": brier(clim)},
       "tabpfn": {r: {"brier_mean_of_seeds": float(np.mean(tab_seed[r])), "brier_per_seed": tab_seed[r],
                      "brier_seed_avg_pred": brier(tab[r]), "auc": float(roc_auc_score(y, tab[r]))} for r in RUNGS},
       "lightgbm": {r: {"brier": brier(lgbm[r]), "auc": float(roc_auc_score(y, lgbm[r]))} for r in RUNGS},
       "comparisons": {}}
pairs = [("R3_own", "R4_nbr"), ("R2_lags", "R3_own"), ("R1_stock", "R2_lags"), ("R1_stock", "R4_nbr"), ("R2_lags", "R4_nbr")]
for fam, P in [("tabpfn", tab), ("lightgbm", lgbm)]:
    for a, b in pairs:
        for sname, m in slices.items():
            out = {"station": paired(P[a], P[b], m, G_station)}
            if sname == "all":
                out["week_x_region"] = paired(P[a], P[b], m, G_block)
            res["comparisons"][f"{fam}: {NAMES[b]} vs {NAMES[a]} | {sname}"] = out
prim = res["comparisons"]["tabpfn: +neighbour windows vs +own windows | all"]["station"]
bare = res["comparisons"]["tabpfn: +neighbour windows vs +own windows | bare at issue date"]["station"]
res["primary_success"] = bool((prim["ci95"][1] < 0 and prim["rel_gain_pct"] >= 1)
                              or (bare["ci95"][1] < 0 and bare["rel_gain_pct"] >= 3))

# -- strict check ---------------------------------------------------------------
strict = {}
for line in open(S / "runs.jsonl"):
    r = json.loads(line)
    strict.setdefault(r["date"], {})[r["rung"]] = {"brier": r["brier"], "n": r["n"], "credits": r["credits"]}
res["strict"] = strict

# -- storm example (pre-registered rule) ------------------------------------------
con = duckdb.connect()
k2 = keys[["station", "timestamp"]].assign(row=np.arange(len(keys)), D=pd.to_datetime(keys.timestamp) - pd.Timedelta(days=1))
con.register("k", k2)
storm = con.sql("""
WITH own AS (SELECT k.row, o.snow AS own_snow, o.snwd AS own_snwd FROM k
             LEFT JOIN 'data/tables_full/daily_obs.parquet' o ON o.station_id = k.station AND o.obs_date = k.D),
nb AS (SELECT k.row, max(o.snow) AS nb_snow, arg_max(n.neighbor_id, o.snow) AS nb_id, arg_max(n.dist_km, o.snow) AS nb_km
       FROM k JOIN 'data/tables_full/station_neighbors.parquet' n ON n.station_id = k.station
       JOIN 'data/tables_full/daily_obs.parquet' o ON o.station_id = n.neighbor_id AND o.obs_date = k.D
       GROUP BY k.row)
SELECT own.row, own.own_snow, own.own_snwd, nb.nb_snow, nb.nb_id, nb.nb_km FROM own JOIN nb USING (row)
""").df().set_index("row").sort_index()
cand = storm[(storm.own_snow.fillna(0) == 0) & storm.nb_snow.notna()]
pick = int(cand.nb_snow.idxmax())
row = keys.iloc[pick]
res["storm_example"] = {
    "station": row.station, "neighbour": cand.loc[pick, "nb_id"], "neighbour_km": float(cand.loc[pick, "nb_km"]),
    "issue_date": str((pd.Timestamp(row.timestamp) - pd.Timedelta(days=1)).date()),
    "target_date": str((pd.Timestamp(row.timestamp) + pd.Timedelta(days=6)).date()),
    "neighbour_snow_mm": float(cand.loc[pick, "nb_snow"]), "own_snow_mm": None if pd.isna(cand.loc[pick, "own_snow"]) else float(cand.loc[pick, "own_snow"]),
    "own_snwd_mm_on_D": None if pd.isna(cand.loc[pick, "own_snwd"]) else float(cand.loc[pick, "own_snwd"]),
    "outcome": int(row.y), "R3_own": float(tab["R3_own"][pick]), "R4_nbr": float(tab["R4_nbr"][pick]),
    "station_name_lat_lon": [float(st.loc[row.station, "lat"]), float(st.loc[row.station, "lon"])],
}
big = cand[cand.nb_snow >= 50].index.to_numpy()
if len(big):
    worse = ((tab["R4_nbr"][big] - y[big]) ** 2) - ((tab["R3_own"][big] - y[big]) ** 2)
    w = big[int(np.argmax(worse))]
    res["storm_rows"] = {"n": int(len(big)), "positive_rate": float(y[big].mean()),
                         "brier_R3": float(np.mean((tab["R3_own"][big] - y[big]) ** 2)),
                         "brier_R4": float(np.mean((tab["R4_nbr"][big] - y[big]) ** 2)),
                         "worst_for_R4": {"station": keys.station.iloc[w], "issue_date": str((pd.Timestamp(keys.timestamp.iloc[w]) - pd.Timedelta(days=1)).date()),
                                          "neighbour_snow_mm": float(storm.loc[w, "nb_snow"]), "outcome": int(y[w]),
                                          "R3_own": float(tab["R3_own"][w]), "R4_nbr": float(tab["R4_nbr"][w])}}
credits = [json.loads(line)["credits"] for line in open(L / "runs.jsonl")] + \
          [json.loads(line)["credits"] for line in open(S / "runs.jsonl")]
res["credits_total"] = int(sum(credits))
(OUT / "results.json").write_text(json.dumps(res, indent=1, default=str))
print(json.dumps({k: res[k] for k in ("references", "tabpfn", "lightgbm", "primary_success", "storm_example", "storm_rows", "credits_total") if k in res}, indent=1, default=str))
for k, v in res["comparisons"].items():
    s = v["station"]
    print(f"{k}: {s['rel_gain_pct']:.1f}% [{s['rel_ci95_pct'][0]:.1f}, {s['rel_ci95_pct'][1]:.1f}] n={s['n']}"
          + (f"  block CI [{v['week_x_region']['rel_ci95_pct'][0]:.1f}, {v['week_x_region']['rel_ci95_pct'][1]:.1f}]" if "week_x_region" in v else ""))
