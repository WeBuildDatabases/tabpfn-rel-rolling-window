"""One real TabPFN-Rel fit to measure credits: the windows variant, train -> 2023-24 winter.

Same rows as the gate (500 stations; train winters 2019-20..2022-23; scored on
8,715 forecasts from 2023-24). Whole-winter evaluation as in the gate: label
history for val rows includes earlier val weeks, all dated before each cutoff.
Records credits used (API usage before/after) next to the quote.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import tabpfn_client as tc
from relarena_core import discover_models
from relarena_core.dataset import concat_tables
from relarena_core.registry import registry
from sklearn.metrics import roc_auc_score
from tabpfn_rel import PredictiveContext
from tabpfn_rel.features import build_history_pool

MODEL = sys.argv[1] if len(sys.argv) > 1 else "tabpfn-rel-client-windows"
OUT = Path("results/tabpfn")
OUT.mkdir(parents=True, exist_ok=True)
tc.set_access_token(os.environ["TABPFN_ACCESS_TOKEN"])
used = lambda: int(re.search(r"used (\d+)", tc.get_api_usage()).group(1))  # noqa: E731

discover_models()
ctx = PredictiveContext.from_yaml("task.yaml", data_dir="data/tables")
src = ctx._source
task, db = src.task, src._db
train, val = src._tables["train"], src._tables["val"]
config = dict(registry.search_space(MODEL).default_overrides)
model = registry.get(MODEL)(config)

before = used()
t0 = time.time()
model.fit(task, db, train, None, seed=0)
t_fit = time.time() - t0
both = concat_tables(train, val)
model._history_table = both  # DFS label history through earlier val weeks
if model._features.n_lags:
    model._features._history_pool = build_history_pool(
        both.df, entity_col=task.entity_col, time_col=task.time_col, target_col=task.target_col)
t1 = time.time()
p = np.asarray(model.predict(task, db, val))
t_pred = time.time() - t1
time.sleep(5)
after = used()
if p.ndim == 2:
    p = p[:, 1]
y = val.df[task.target_col].to_numpy()
res = {"model": MODEL, "config": config, "train_rows": len(train.df), "val_rows": len(val.df),
       "credits_used": after - before, "fit_seconds": round(t_fit), "predict_seconds": round(t_pred),
       "brier": float(np.mean((p - y) ** 2)), "auc": float(roc_auc_score(y, p))}
print(json.dumps(res, indent=1, default=str))
(OUT / f"{MODEL}.json").write_text(json.dumps(res, indent=1, default=str))
np.save(OUT / f"{MODEL}_val_preds.npy", p)
