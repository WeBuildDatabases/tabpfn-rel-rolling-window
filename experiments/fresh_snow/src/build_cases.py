"""Storm cases for the page (LightGBM horizon predictions, no credits).

A storm case is a test forecast where the target station was bare on the issue
date D (snow depth below 25 mm) and at least one of its linked neighbors
reported 2 inches (51 mm) or more of new snow on D. Writes:
  results/horizon/storm_slice.json  gain from neighbors per horizon on these rows
  results/horizon/cases.json        a random sample of cases for the page
"""
from __future__ import annotations

import json
import math
import re

import numpy as np
import pandas as pd

R = "results/horizon"
HS = (1, 2, 3, 5, 7)
ER = ("USC00202437", "2025-01-11")

keys = pd.read_parquet("results/ladder/test_keys.parquet")
keys["timestamp"] = pd.to_datetime(keys.timestamp)
st = pd.read_parquet("data/tables_full/stations.parquet").set_index("station_id")
nb = pd.read_parquet("data/tables_full/station_neighbors.parquet")
ob = pd.read_parquet("data/tables_full/daily_obs.parquet", columns=["station_id", "obs_date", "snwd", "snow"])
ob["obs_date"] = pd.to_datetime(ob.obs_date)
ob = ob.set_index(["station_id", "obs_date"])
names = pd.read_fwf("data/raw/ghcnd-stations.txt", colspecs=[(0, 11), (41, 71)], header=None,
                    names=["id", "name"]).set_index("id").name


def nice(n: str) -> str:
    n = n.title().replace(" Ap", " Airport").replace(" Intl", "").replace(" Rgnl", "")
    for w in (" Wsfo", " Wfo", " Cs", " Ws", " Wwtp", " Fltr Plt", " Fltr"):
        n = n.replace(w, "")
    n = re.sub(r"\s+-\s+.*$", "", n)
    n = re.sub(r"\s+\d+(\.\d+)?\s*[NnSsEeWw]{1,3}\b.*$", "", n)
    n = re.sub(r"\s+\(.*$", "", n)
    n = re.sub(r"\s+(#\d+|\d+[NnSsEeWw]{1,3})$", "", n)
    n = re.sub(r"^S ", "South ", re.sub(r"^N ", "North ", n))
    n = re.sub(r"^(\S+)\s.*Airport$", r"\1 airport", n) if len(n) > 20 else n
    n = n.replace("Mtn", "Mountain").replace("Mcc", "McC")
    n = re.sub(r" A$", " Airport", re.sub(r" \d$", "", n))
    return n.strip()


def val(sid, d, col):
    try:
        v = ob.at[(sid, d), col]
        return None if pd.isna(v) else float(v)
    except KeyError:
        return None


D = keys.timestamp - pd.Timedelta(days=1)
own_d = np.array([val(s, d, "snwd") for s, d in zip(keys.station, D)], dtype=float)
nbrs = nb.groupby("station_id")
nmax = []
for s, d in zip(keys.station, D):
    vs = [val(n, d, "snow") for n in nbrs.get_group(s).neighbor_id] if s in nbrs.groups else []
    vs = [v for v in vs if v is not None]
    nmax.append(max(vs) if vs else np.nan)
nmax = np.array(nmax)
storm = (own_d < 25) & (nmax >= 51)
print("storm rows", storm.sum())

rng = np.random.default_rng(0)
P = {h: (np.load(f"{R}/mask_h{h}.npy"), np.load(f"{R}/lgbm_h{h}_R3.npy"), np.load(f"{R}/lgbm_h{h}_R4.npy")) for h in HS}
yfull = {}
for h in HS:
    lab = [val(s, t + pd.Timedelta(days=h - 1), "snwd") for s, t in zip(keys.station, keys.timestamp)]
    yfull[h] = np.array([np.nan if v is None else float(v) for v in lab])

slice_res = {}
for h in HS:
    m, p3, p4 = P[h]
    full3 = np.full(len(keys), np.nan); full4 = full3.copy()
    full3[m], full4[m] = p3, p4
    sel = storm & m
    y = (yfull[h][sel] >= 25).astype(float)
    d = (full4[sel] - y) ** 2 - (full3[sel] - y) ** 2
    base = np.mean((full3[sel] - y) ** 2)
    stn = keys.station.to_numpy()[sel]
    u, inv = np.unique(stn, return_inverse=True)
    s, n = np.bincount(inv, d), np.bincount(inv)
    bs = [(lambda i: s[i].sum() / n[i].sum())(rng.integers(0, len(u), len(u))) for _ in range(1000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    slice_res[h] = {"n": int(sel.sum()), "pos": float(y.mean()), "brier_own": float(base),
                    "brier_nbr": float(np.mean((full4[sel] - y) ** 2)),
                    "gain_pct": float(-d.mean() / base * 100), "ci": [float(-hi / base * 100), float(-lo / base * 100)]}
    print(h, slice_res[h])
json.dump(slice_res, open(f"{R}/storm_slice.json", "w"), indent=1)

# sample: one case per station, all horizons scored
allh = np.logical_and.reduce([P[h][0] for h in HS])
cand = np.flatnonzero(storm & allh & (keys.timestamp >= "2024-11-16").to_numpy())  # rows the TabPFN horizon runs also scored
er_i = int(np.flatnonzero((keys.station == ER[0]).to_numpy() & (keys.timestamp == ER[1]).to_numpy())[0])
assert er_i in set(cand), "Eaton Rapids is not a storm case"
rng = np.random.default_rng(2025)
rng.shuffle(cand)
pick, seen = [er_i], {ER[0]}
for i in cand:
    s = keys.station.iat[i]
    if s in seen:
        continue
    seen.add(s); pick.append(int(i))
    if len(pick) == 24:
        break
pos = {h: np.cumsum(P[h][0]) - 1 for h in HS}

cases = []
for i in pick:
    s, t = keys.station.iat[i], keys.timestamp.iat[i]
    d = t - pd.Timedelta(days=1)
    lat0, lon0 = st.at[s, "lat"], st.at[s, "lon"]
    kx = 111.32 * math.cos(math.radians(lat0))
    pts = []
    for _, r in nbrs.get_group(s).sort_values("rank").iterrows():
        n = r.neighbor_id
        sn = val(n, d, "snow")
        pts.append({"name": nice(names.get(n, n)), "mi": round(r.dist_km / 1.609),
                    "dx": (st.at[n, "lon"] - lon0) * kx, "dy": (st.at[n, "lat"] - lat0) * 111.32,
                    "snow": None if sn is None else round(sn / 25.4, 1)})
    hz = {}
    for h in HS:
        j = int(pos[h][i])
        hz[h] = {"own": round(float(P[h][1][j]) * 100), "nbr": round(float(P[h][2][j]) * 100),
                 "out": round(yfull[h][i] / 25.4, 1), "yes": bool(yfull[h][i] >= 25), "date": (t + pd.Timedelta(days=h - 1)).strftime("%a, %b %-d")}
    cases.append({"station": s, "anchor": t.strftime("%Y-%m-%d"), "name": nice(names.get(s, s)), "state": str(st.at[s, "state"]),
                  "issued": d.strftime("%A, %B %-d, %Y"), "issued_short": d.strftime("%a, %b %-d"),
                  "nb": pts, "h": hz, "er": i == er_i})
cases.sort(key=lambda c: (not c["er"], pd.to_datetime(c["issued"])))
helped = sum(abs(c["h"][1]["nbr"] / 100 - (c["h"][1]["out"] >= 1)) < abs(c["h"][1]["own"] / 100 - (c["h"][1]["out"] >= 1)) for c in cases)
print("cases", len(cases), "neighbors closer tomorrow in", helped)
json.dump({"n_storm": int(storm.sum()), "n_scored": int((storm & allh).sum()), "cases": cases},
          open(f"{R}/cases.json", "w"), indent=1, default=float)
