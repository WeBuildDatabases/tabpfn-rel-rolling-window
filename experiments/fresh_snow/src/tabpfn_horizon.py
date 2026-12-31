"""TabPFN-Rel horizon results (h = 1, 3 from the extra runs; h = 7 from the main ladder).

For each horizon: Brier of own windows (R3) and + neighbor windows (R4), averaged over
the available seeds; the gain with a station bootstrap CI; the same on storm rows
(station bare on D, a linked neighbor with >= 51 mm new snow on D); and the
per-row predictions for the page's storm cases. Writes results/horizon/tabpfn.json.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

SRC = {1: ("results/tabpfn_h/h1", (0, 1, 2)), 3: ("results/tabpfn_h/h3", (0,)), 7: ("results/ladder", (0, 1, 2))}
ob = pd.read_parquet("data/tables_full/daily_obs.parquet", columns=["station_id", "obs_date", "snwd", "snow"])
ob["obs_date"] = pd.to_datetime(ob.obs_date)
snwd = ob.dropna(subset=["snwd"]).set_index(["station_id", "obs_date"]).snwd
snow = ob.dropna(subset=["snow"]).set_index(["station_id", "obs_date"]).snow
nb = pd.read_parquet("data/tables_full/station_neighbors.parquet")
cases = json.load(open("results/horizon/cases.json"))["cases"]


def storm_flags(k: pd.DataFrame) -> np.ndarray:
    d = pd.to_datetime(k.timestamp) - pd.Timedelta(days=1)
    own = snwd.reindex(pd.MultiIndex.from_arrays([k.station, d])).to_numpy()
    kk = pd.DataFrame({"station_id": k.station.to_numpy(), "d": d.to_numpy(), "row": np.arange(len(k))})
    j = kk.merge(nb[["station_id", "neighbor_id"]], on="station_id")
    j["sn"] = snow.reindex(pd.MultiIndex.from_arrays([j.neighbor_id, j.d])).to_numpy()
    mx = j.groupby("row").sn.max().reindex(range(len(k))).to_numpy()
    return (own < 25) & (mx >= 51)


def boot(stn, d, base, rng):
    u, inv = np.unique(stn, return_inverse=True)
    s, n = np.bincount(inv, d), np.bincount(inv)
    bs = [(lambda i: s[i].sum() / n[i].sum())(rng.integers(0, len(u), len(u))) for _ in range(1000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(-d.mean() / base * 100), [float(-hi / base * 100), float(-lo / base * 100)]


rng = np.random.default_rng(0)
out = {}
for h, (path, seeds) in SRC.items():
    k = pd.read_parquet(f"{path}/test_keys.parquet")
    y = k.y.to_numpy().astype(float)
    p3 = np.mean([np.load(f"{path}/pred_R3_own_s{s}.npy") for s in seeds], axis=0)
    p4 = np.mean([np.load(f"{path}/pred_R4_nbr_s{s}.npy") for s in seeds], axis=0)
    d = (p4 - y) ** 2 - (p3 - y) ** 2
    b3 = np.mean((p3 - y) ** 2)
    stn = k.station.to_numpy()
    g, ci = boot(stn, d, b3, rng)
    st = storm_flags(k)
    sg, sci = boot(stn[st], d[st], np.mean((p3[st] - y[st]) ** 2), rng)
    ts = pd.to_datetime(k.timestamp).dt.strftime("%Y-%m-%d").to_numpy()
    idx = {(a, b): i for i, (a, b) in enumerate(zip(stn, ts))}
    cp = {}
    for c in cases:
        i = idx.get((c["station"], c["anchor"]))
        if i is not None:
            cp[f'{c["station"]}|{c["anchor"]}'] = [round(float(p3[i]) * 100), round(float(p4[i]) * 100), int(y[i])]
    out[h] = {"n": len(k), "seeds": list(seeds), "brier_R3": float(b3), "brier_R4": float(np.mean((p4 - y) ** 2)),
              "gain_pct": g, "ci": ci, "storm": {"n": int(st.sum()), "gain_pct": sg, "ci": sci}, "cases": cp}
    print(h, {kk: v for kk, v in out[h].items() if kk != "cases"}, len(cp), "cases")
json.dump(out, open("results/horizon/tabpfn.json", "w"), indent=1)
