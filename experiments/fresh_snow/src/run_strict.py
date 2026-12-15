"""Strict-rule check (pre-registered): RelArena's frozen-snapshot protocol, unchanged.

For each pre-chosen test date, the database is frozen at that date, the model fits on
every earlier label and predicts that one anchor. R1-R4, seed 0.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tabpfn_client as tc
import yaml
from relarena_core import discover_models
from relarena_core.dataset import concat_tables
from relarena_core.registry import registry
from tabpfn_rel import PredictiveContext

OUT = Path("results/strict")
OUT.mkdir(parents=True, exist_ok=True)
DATES = ["2024-12-14", "2025-01-11", "2025-02-08"]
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
spec = yaml.safe_load(open("task_full.yaml"))
for date in DATES:
    t = pd.Timestamp(date)
    s = dict(spec, database=str(Path("database.yaml").resolve()), test_timestamp=f"{date} 00:00:00",
             val_timestamp=str(t - pd.Timedelta(days=14)), num_eval_timestamps=1)
    path = OUT / f"task_{date}.yaml"
    path.write_text(yaml.safe_dump(s, sort_keys=False))
    ctx = PredictiveContext.from_yaml(path, data_dir="data/tables_full")
    src = ctx._source
    task = src.task
    outer = src.outer_split()
    fit_table = concat_tables(outer.train_table, outer.val_table)
    labels = task.get_table("test", mask_input_cols=False)
    masked = outer.eval_table
    assert (masked.df[task.entity_col].to_numpy() == labels.df[task.entity_col].to_numpy()).all()
    y = labels.df[task.target_col].to_numpy()
    for rung, cfg in RUNGS.items():
        tag = f"{date}_{rung}"
        if (OUT / f"pred_{tag}.npy").exists():
            continue
        model = base_cls(dict(cfg))
        u0, t0 = used(), time.time()
        model.fit(task, outer.db_state, fit_table, None, seed=0)
        p = np.asarray(model.predict(task, outer.db_state, masked))
        if p.ndim == 2:
            p = p[:, 1]
        time.sleep(3)
        rec = {"date": date, "rung": rung, "credits": used() - u0, "secs": round(time.time() - t0),
               "n": int(len(y)), "brier": float(np.mean((p - y) ** 2))}
        print(json.dumps(rec), flush=True)
        with open(OUT / "runs.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        np.save(OUT / f"pred_{tag}.npy", p)
        np.save(OUT / f"y_{date}.npy", y)
