"""Horizon study (LightGBM, no credits): does the neighbour-window gain grow at
shorter horizons? Same rows and feature matrices as the main ladder (R3 own windows,
R4 + neighbour windows); only the label changes: snow depth >= 25 mm on D + h,
for h in 1, 2, 3, 5, 7 days (anchor = D + 1 00:00, so features see up to D).
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
import lightgbm as lgb

L, OUT = "results/ladder", "results/horizon"
st = pd.read_parquet("data/tables_full/stations.parquet")
ob = pd.read_parquet("data/tables_full/daily_obs.parquet", columns=["station_id", "obs_date", "snwd"])
ob = ob.dropna(subset=["snwd"]).set_index(["station_id", "obs_date"]).snwd
ids = st.station_id.to_numpy()
fitk, keys = pd.read_parquet(f"{L}/fit_keys.parquet"), pd.read_parquet(f"{L}/test_keys.parquet")
X = {r: (pd.read_parquet(f"{L}/X_train_{r}.parquet").apply(pd.to_numeric, errors="coerce"),
         pd.read_parquet(f"{L}/X_test_{r}.parquet")) for r in ("R3_own", "R4_nbr")}
for r, (a, b) in X.items():
    b = b[a.columns].apply(pd.to_numeric, errors="coerce")
    a.columns = b.columns = [f"f{i}" for i in range(a.shape[1])]
    X[r] = (a, b)

def label(k, h):
    idx = pd.MultiIndex.from_arrays([ids[k.station_id.astype(int)], pd.to_datetime(k.timestamp) + pd.Timedelta(days=h - 1)])
    return (ob.reindex(idx).to_numpy() >= 25).astype(float), ob.reindex(idx).notna().to_numpy()

rng = np.random.default_rng(0)
res = []
for h in (1, 2, 3, 5, 7):
    ytr, mtr = label(fitk, h); yte, mte = label(keys, h)
    es = (pd.to_datetime(fitk.timestamp) >= "2023-11-01").to_numpy()
    P = {}
    for r, (a, b) in X.items():
        ps = []
        for seed in (0, 1, 2):
            prm = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_data_in_leaf=50,
                       feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=seed)
            tr, va = mtr & ~es, mtr & es
            m = lgb.train(prm, lgb.Dataset(a[tr], ytr[tr]), 3000, valid_sets=[lgb.Dataset(a[va], ytr[va])],
                          callbacks=[lgb.early_stopping(100, verbose=False)])
            m = lgb.train(prm, lgb.Dataset(a[mtr], ytr[mtr]), m.best_iteration)
            ps.append(m.predict(b[mte]))
        P[r] = np.mean(ps, axis=0)
    y = yte[mte]; stn = keys.station.to_numpy()[mte]
    d = (P["R4_nbr"] - y) ** 2 - (P["R3_own"] - y) ** 2
    u, inv = np.unique(stn, return_inverse=True); s, n = np.bincount(inv, d), np.bincount(inv)
    base = np.mean((P["R3_own"] - y) ** 2)
    bs = [(lambda i: s[i].sum() / n[i].sum())(rng.integers(0, len(u), len(u))) for _ in range(1000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    # bare-at-issue slice: own snow depth on D below 25 mm
    rec = {"h": h, "n": int(mte.sum()), "pos": float(y.mean()), "brier_R3": float(base),
           "brier_R4": float(np.mean((P["R4_nbr"] - y) ** 2)),
           "gain_pct": float(-d.mean() / base * 100), "ci": [float(-hi / base * 100), float(-lo / base * 100)]}
    print(json.dumps(rec), flush=True); res.append(rec)
    np.save(f"{OUT}/lgbm_h{h}_R3.npy", P["R3_own"]); np.save(f"{OUT}/lgbm_h{h}_R4.npy", P["R4_nbr"])
    np.save(f"{OUT}/mask_h{h}.npy", mte)
json.dump(res, open(f"{OUT}/lgbm.json", "w"), indent=1)
