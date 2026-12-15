"""Smoke test: build stock TabPFN-Rel (DFS) features for train and val, list them, time it.

No TabPFN calls; no credits. Saves the matrices plus the label tables (with the
original station ids) for the LightGBM gate.
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import pandas as pd
from relarena_core.dataset import concat_tables
from relarena_core.featurization import build_dfs_features
from tabpfn_rel import PredictiveContext

OUT = Path("results/smoke")
OUT.mkdir(parents=True, exist_ok=True)
MAX_DEPTH = int(sys.argv[1]) if len(sys.argv) > 1 else 4

t0 = time.time()
ctx = PredictiveContext.from_yaml("task.yaml", data_dir="data/tables")
src = ctx._source
task, db = src.task, src._db
train, val = src._tables["train"], src._tables["val"]
print(f"context {time.time()-t0:.0f}s; train {len(train.df):,} rows "
      f"({train.df.timestamp.nunique()} anchors), val {len(val.df):,} rows "
      f"({val.df.timestamp.nunique()} anchors); train positive rate "
      f"{train.df.snow_on_ground.mean():.3f}, val {val.df.snow_on_ground.mean():.3f}", flush=True)

# Whole-winter evaluation: the label history includes earlier val weeks, and each
# row's DFS cutoff is its own anchor, so nothing after the anchor is visible.
history = concat_tables(train, val)
mats = {}
for name, table in [("train", train), ("val", val)]:
    t1 = time.time()
    feats, cats = build_dfs_features(task, db, table, depth=MAX_DEPTH, max_depth=MAX_DEPTH,
                                     history_table=history)
    print(f"DFS {name}: {feats.shape[1]} columns, {time.time()-t1:.0f}s", flush=True)
    mats[name] = feats

cols = list(mats["train"].columns)
groups = {
    "neighbour readings (station -> neighbours -> neighbour station -> daily_obs)":
        [c for c in cols if "station_neighbors" in c and "daily_obs" in c],
    "neighbour links only (distances, neighbour lat/lon/elev)":
        [c for c in cols if "station_neighbors" in c and "daily_obs" not in c],
    "own readings (daily_obs)": [c for c in cols if "daily_obs" in c and "station_neighbors" not in c],
    "label history": [c for c in cols if "target_history" in c.lower()],
}
groups["other"] = [c for c in cols if not any(c in g for g in groups.values())]
summary = {k: {"n": len(v), "examples": v[:12]} for k, v in groups.items()}
print(json.dumps(summary, indent=1))
(OUT / "dfs_columns.json").write_text(json.dumps({"all": cols, "groups": summary}, indent=1))

# Original station ids: the stations table has no time column, so ingest keeps row order.
ids = pd.read_parquet("data/tables/stations.parquet").station_id
for name, table in [("train", train), ("val", val)]:
    lab = table.df[["timestamp", "station_id", "snow_on_ground"]].copy()
    lab["station"] = ids.iloc[lab.station_id.astype(int).to_numpy()].to_numpy()
    lab.reset_index(drop=True).to_parquet(OUT / f"labels_{name}.parquet")
    mats[name].reset_index(drop=True).to_parquet(OUT / f"dfs_{name}.parquet")
print(f"total {time.time()-t0:.0f}s")
