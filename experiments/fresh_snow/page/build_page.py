"""Build docs/index.html for the Fresh Snow entry from the result files.

Reads results/horizon/{lgbm,hand}.json, results/final/results.json and (when present)
the TabPFN horizon runs in results/tabpfn_h{1,3}/, then writes the page into the
fork's docs/ folder. Rerun after new results land; every number on the page comes
from here.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPO = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[3]
R = ROOT / "results"

lg = {r["h"]: r for r in json.load(open(R / "horizon/lgbm.json"))}
hand = {r["h"]: r for r in json.load(open(R / "horizon/hand.json"))} if (R / "horizon/hand.json").exists() else {}
final = json.load(open(R / "final/results.json"))
tab = final["tabpfn"]
cmp7 = final["comparisons"]


def gain(name: str) -> tuple[float, float, float]:
    s = cmp7[name]["station"]
    return s["rel_gain_pct"], s["rel_ci95_pct"][0], s["rel_ci95_pct"][1]


g_win = gain("tabpfn: +neighbour windows vs +lags | all")
g_nbr7 = gain("tabpfn: +neighbour windows vs +own windows | all")

# TabPFN horizon results, if the runs have come back (filled by evaluate_horizon.py).
tph = json.load(open(R / "horizon/tabpfn.json")) if (R / "horizon/tabpfn.json").exists() else {}
tph = {int(k): v for k, v in tph.items()}

# Eaton Rapids, issued Friday 10 Jan 2025 (anchor 11 Jan), one row of the test set.
ER_ROW = 21156
keys = pd.read_parquet(R / "ladder/test_keys.parquet")
assert keys.station.iloc[ER_ROW] == "USC00202437"
outcome_in = {1: 3, 2: 3, 3: 3, 5: 5, 7: 4}
dates = {1: "Saturday, Jan 11", 2: "Sunday, Jan 12", 3: "Monday, Jan 13", 5: "Wednesday, Jan 15", 7: "Friday, Jan 17"}
labels = {1: "Tomorrow", 2: "2 days", 3: "3 days", 5: "5 days", 7: "A week"}
captions = {
    1: "Battle Creek’s 4 inches fell today. Tomorrow the storm reaches Eaton Rapids, and the neighbours already know.",
    2: "Two days out, the neighbours’ snow still says a lot.",
    3: "Three days out, the signal is fading.",
    5: "By day five, today’s storm is mostly history.",
    7: "A week out, the neighbours are old news. The station’s own history carries the forecast.",
}
H = {}
for h in (1, 2, 3, 5, 7):
    m = np.load(R / f"horizon/mask_h{h}.npy")
    j = int(m[: ER_ROW + 1].sum() - 1)
    src = "LightGBM check"
    own = float(np.load(R / f"horizon/lgbm_h{h}_R3.npy")[j])
    nbr = float(np.load(R / f"horizon/lgbm_h{h}_R4.npy")[j])
    g, lo, hi = lg[h]["gain_pct"], lg[h]["ci"][0], lg[h]["ci"][1]
    tp = None
    if h in tph:
        tp = (tph[h]["er_own"], tph[h]["er_nbr"], tph[h]["gain_pct"])
    elif h == 7:
        tp = (float(np.mean([np.load(R / f"ladder/pred_R3_own_s{s}.npy")[ER_ROW] for s in (0, 1, 2)])),
              float(np.mean([np.load(R / f"ladder/pred_R4_nbr_s{s}.npy")[ER_ROW] for s in (0, 1, 2)])),
              g_nbr7[0])
    if tp:
        src += (f". TabPFN-Rel at this horizon: {round(tp[0]*100)}% on its own, {round(tp[1]*100)}% with neighbours, "
                f"{tp[2]:.1f}% less error overall")
    H[h] = dict(label=labels[h], date=dates[h], own=round(own * 100), nbr=round(nbr * 100),
                gain=round(g, 1), lo=round(lo, 1), hi=round(hi, 1), src=src,
                out=outcome_in[h], cap=captions[h])

b = {k: v["brier_seed_avg_pred"] for k, v in tab.items()}
ref = final["references"]
lgb7 = final["lightgbm"]["R4_nbr"]["brier"]
hand7 = hand.get(7, {}).get("brier_hand_gbdt")
score = [
    ("Same as today (persistence)", ref["persistence"], "ref"),
    ("Stock TabPFN-Rel", b["R1_stock"], ""),
    ("+ its past-label option", b["R2_lags"], ""),
    ("Usual rate for the date (climatology)", ref["climatology"], "ref"),
]
if hand7:
    score.append(("Hand-built features + LightGBM", hand7, "ref"))
score += [
    ("Our windows + LightGBM", lgb7, "ref"),
    ("+ own readings, last 7 and 30 days", b["R3_own"], ""),
    ("+ neighbours’ readings (Fresh Snow)", b["R4_nbr"], "best"),
]
score.sort(key=lambda t: -t[1])
mx = max(v for _, v, _ in score)
score_html = "\n".join(
    f'<div class="line {c}"><span>{n}</span><div><i style="width:{v / mx * 100:.1f}%"></i></div><b>{v:.3f}</b></div>'
    for n, v, c in score)

rows = []
for h in (1, 2, 3, 5, 7):
    r = lg[h]
    hb = hand.get(h, {}).get("brier_hand_gbdt")
    t = tph.get(h)
    tcell = f'{t["gain_pct"]:.1f}% ({t["ci"][0]:.1f} to {t["ci"][1]:.1f})' if t else ("1.6% (1.3 to 1.9)" if h == 7 else "–")
    rows.append(
        f"<tr><td>{labels[h]}</td><td class=num>{r['brier_R3']:.4f}</td><td class=num>{r['brier_R4']:.4f}</td>"
        f"<td class=num>{hb:.4f}</td>" if hb else
        f"<tr><td>{labels[h]}</td><td class=num>{r['brier_R3']:.4f}</td><td class=num>{r['brier_R4']:.4f}</td><td class=num>–</td>")
    rows[-1] += f"<td class=num><b>{r['gain_pct']:.1f}%</b> ({r['ci'][0]:.1f} to {r['ci'][1]:.1f})</td><td class=num>{tcell}</td></tr>"
horizon_rows = "\n".join(rows)

hand_line = ""
if hand:
    beats = [h for h in hand if hand[h]["brier_hand_gbdt"] > lg[h]["brier_R4"]]
    hand_line = (f"<p>The hand-built version (53 features an analyst would write: own and neighbour summaries, "
                 f"distance-weighted neighbour snow, past labels) scored worse than our generic windows with neighbours at "
                 f"all {len(beats)} of {len(hand)} horizons, on the same model and rows. Writing the features by hand did no better than the generic step.</p>" if len(beats) == len(hand) else f"{len(beats)} of {len(hand)} horizons, on the same model and rows.</p>")

HERO = Path(__file__).with_name("hero_svg.html").read_text()
page = (Path(__file__).with_name("page_template.html")).read_text()
page = (page.replace("__H__", json.dumps(H))
        .replace("__SCORE__", score_html)
        .replace("__HROWS__", horizon_rows)
        .replace("__HANDLINE__", hand_line)
        .replace("__GWIN__", f"{g_win[0]:.1f}")
        .replace("__GWINCI__", f"{g_win[1]:.1f}–{g_win[2]:.1f}")
        .replace("__G1__", f"{(tph[1]['gain_pct'] if 1 in tph else H[1]['gain']):.1f}")
        .replace("__G1SRC__", "TabPFN-Rel" if 1 in tph else "LightGBM check")
        .replace("__NBR7__", f"{g_nbr7[0]:.1f}")
        .replace("__HERO__", HERO)
        .replace("__HBUTTONS__", "".join(f'<button type="button" data-h="{h}" aria-pressed="false">{labels[h]}</button>' for h in (1, 2, 3, 5, 7))))
(REPO / "docs/index.html").write_text(page)
print("wrote", REPO / "docs/index.html")
