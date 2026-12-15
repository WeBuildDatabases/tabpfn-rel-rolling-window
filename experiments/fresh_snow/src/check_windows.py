"""Does the generic window step reproduce the hand-written gate? (LightGBM, no credits)

Uses the forked TabPFN-Rel `FeaturePipeline` with the new window knobs on the same
snow database, rows and DFS matrices as `gate.py`. Whole-winter evaluation: the
label-history pool for val rows includes earlier val weeks (every pooled label is
dated before the row's cutoff), matching the gate.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from relarena_core.dataset import concat_tables
from sklearn.metrics import roc_auc_score
from tabpfn_rel import PredictiveContext
from tabpfn_rel.features import FeaturePipeline, build_history_pool

SM, OUT = Path("results/smoke"), Path("results/windows_check")
OUT.mkdir(parents=True, exist_ok=True)
ctx = PredictiveContext.from_yaml("task.yaml", data_dir="data/tables")
src = ctx._source
task, db = src.task, src._db
train, val = src._tables["train"], src._tables["val"]
dfs = {s: pd.read_parquet(SM / f"dfs_{s}.parquet") for s in ("train", "val")}
pool = build_history_pool(concat_tables(train, val).df, entity_col=task.entity_col,
                          time_col=task.time_col, target_col=task.target_col)

def features(config: dict) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    t0 = time.time()
    pipe = FeaturePipeline(config)
    tr = pipe.fit_transform(dfs["train"].copy(), task, train, db)
    pipe._history_pool = pool
    va = pipe.transform(dfs["val"].copy(), task, val, db)
    return tr, va, time.time() - t0

rungs = {
    "stock": {},
    "+lags": {"with_history_features": True},
    "+own windows": {"with_history_features": True, "window_days": [7, 30], "window_last_k": 3,
                     "window_linked": False},
    "+neighbour windows (Fresh Snow)": {"with_history_features": True, "window_days": [7, 30],
                                        "window_last_k": 3},
}
y_tr = train.df[task.target_col].to_numpy()
y_va = val.df[task.target_col].to_numpy()
last_tr = (train.df[task.time_col] >= "2022-11-01").to_numpy()
params = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_data_in_leaf=50,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=0)
res, preds = {}, {}
for name, cfg in rungs.items():
    tr, va, secs = features(cfg)
    assert list(tr.columns) == list(va.columns)
    X_tr = tr.drop(columns=["d1__stations.is_target"], errors="ignore").apply(pd.to_numeric, errors="coerce")
    X_va = va[X_tr.columns].apply(pd.to_numeric, errors="coerce")
    X_tr.columns = X_va.columns = [f"f{i}" for i in range(X_tr.shape[1])]
    m = lgb.train(params, lgb.Dataset(X_tr[~last_tr], y_tr[~last_tr]), 3000,
                  valid_sets=[lgb.Dataset(X_tr[last_tr], y_tr[last_tr])],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    m = lgb.train(params, lgb.Dataset(X_tr, y_tr), m.best_iteration)
    p = m.predict(X_va)
    preds[name] = p
    res[name] = {"n_features": X_tr.shape[1], "feature_seconds": round(secs, 1),
                 "brier": float(np.mean((p - y_va) ** 2)), "auc": float(roc_auc_score(y_va, p))}
    print(name, res[name], flush=True)

st = val.df[task.entity_col].to_numpy()
ust = np.unique(st)
idx = {s: np.flatnonzero(st == s) for s in ust}
rng = np.random.default_rng(0)
a, b = preds["+own windows"], preds["+neighbour windows (Fresh Snow)"]
d = (b - y_va) ** 2 - (a - y_va) ** 2
bs = [d[np.concatenate([idx[s] for s in rng.choice(ust, len(ust))])].mean() for _ in range(1000)]
base = np.mean((a - y_va) ** 2)
res["neighbour vs own"] = {"delta": float(d.mean()), "ci95": [float(x) for x in np.percentile(bs, [2.5, 97.5])],
                           "rel_gain_pct": float(-d.mean() / base * 100)}
print(res["neighbour vs own"])
(OUT / "check.json").write_text(json.dumps(res, indent=1))
