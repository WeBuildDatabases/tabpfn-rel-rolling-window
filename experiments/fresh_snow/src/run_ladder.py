"""Main ladder (pre-registered): R1 stock, R2 +lags, R3 +own windows, R4 +neighbour windows.

TabPFN-Rel (hosted TabPFN-4, the current client recipe) fits on winters 2019-20..2023-24
and scores every weekly anchor of 2024-25. Whole-winter regime: the database runs to
the end of the test winter and every row's features are cut off at its own anchor;
label history for test rows includes earlier test weeks (all dated before each anchor).

Saves predictions per rung and seed, the seed-0 feature matrices (for the LightGBM
mirror), and the credits each fit used.

Usage: python src/run_ladder.py [seeds...]   (default 0 1 2)
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tabpfn_client as tc
from relarena_core import discover_models
from relarena_core.dataset import clean_database, concat_tables
from relarena_core.registry import registry
from relarena_core.tfm import predict_tfm
from tabpfn_rel import PredictiveContext
from tabpfn_rel.features import build_history_pool

OUT = Path("results/ladder")
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [int(s) for s in sys.argv[1:]] or [0, 1, 2]
tc.set_access_token(os.environ["TABPFN_ACCESS_TOKEN"])
used = lambda: int(re.search(r"used (\d+)", tc.get_api_usage()).group(1))  # noqa: E731

discover_models()
BASE_NAME = "tabpfn-rel-client-latest"
base_cls = registry.get(BASE_NAME)
base = dict(registry.search_space(BASE_NAME).default_overrides)
win = {"window_days": [7, 30], "window_last_k": 3}
RUNGS = {
    "R1_stock": base,
    "R2_lags": {**base, "with_history_features": True},
    "R3_own": {**base, "with_history_features": True, **win, "window_linked": False},
    "R4_nbr": {**base, "with_history_features": True, **win, "window_linked": True},
}

ctx = PredictiveContext.from_yaml("task_full.yaml", data_dir="data/tables_full")
src = ctx._source
task = src.task
db = clean_database(src._dataset.get_db(upto_test_timestamp=False))
train, val = src._tables["train"], src._tables["val"]
test = task.get_table("test", mask_input_cols=False)
fit_table = concat_tables(train, val)
history = concat_tables(fit_table, test)
pool = build_history_pool(history.df, entity_col=task.entity_col,
                          time_col=task.time_col, target_col=task.target_col)
keys = test.df[[task.time_col, task.entity_col]].reset_index(drop=True)
ids = pd.read_parquet("data/tables_full/stations.parquet").station_id
keys["station"] = ids.iloc[keys[task.entity_col].astype(int).to_numpy()].to_numpy()
keys["y"] = test.df[task.target_col].to_numpy()
keys.to_parquet(OUT / "test_keys.parquet")
fit_keys = fit_table.df[[task.time_col, task.entity_col, task.target_col]].reset_index(drop=True)
fit_keys.to_parquet(OUT / "fit_keys.parquet")
print(f"fit rows {len(fit_table.df):,}, test rows {len(test.df):,}, "
      f"test anchors {test.df[task.time_col].nunique()}, test positive rate {keys.y.mean():.3f}", flush=True)

log_path = OUT / "runs.jsonl"
for seed in SEEDS:
    for rung, cfg in RUNGS.items():
        tag = f"{rung}_s{seed}"
        if (OUT / f"pred_{tag}.npy").exists():
            print("skip", tag)
            continue
        model = base_cls(dict(cfg))
        u0, t0 = used(), time.time()
        captured = {}
        orig = model._fit_backend

        def capture(df, y, *a, _orig=orig, **k):
            captured["train"] = df
            return _orig(df, y, *a, **k)

        model._fit_backend = capture
        model.fit(task, db, fit_table, None, seed=seed)
        t_fit = time.time() - t0
        model._history_table = history
        if model._features.n_lags:
            model._features._history_pool = pool
        df_test = model._features.transform(model._dfs(task, db, test), task, test, db)
        p = np.asarray(predict_tfm(model._fitted, df_test))
        if p.ndim == 2:
            p = p[:, 1]
        time.sleep(3)
        rec = {"tag": tag, "rung": rung, "seed": seed, "credits": used() - u0,
               "fit_s": round(t_fit), "total_s": round(time.time() - t0),
               "n_features": int(df_test.shape[1]),
               "brier": float(np.mean((p - keys.y.to_numpy()) ** 2))}
        print(json.dumps(rec), flush=True)
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        np.save(OUT / f"pred_{tag}.npy", p)
        if seed == SEEDS[0]:
            captured["train"].reset_index(drop=True).to_parquet(OUT / f"X_train_{rung}.parquet")
            df_test.reset_index(drop=True).to_parquet(OUT / f"X_test_{rung}.parquet")
