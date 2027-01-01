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

labels = {1: "Tomorrow", 2: "2 days", 3: "3 days", 5: "5 days", 7: "A week"}
HP = (1, 3, 7)  # horizons with TabPFN-Rel runs; the page's picker uses these
G = {h: {"all": [tph[h]["gain_pct"], *tph[h]["ci"]], "storm": [tph[h]["storm"]["gain_pct"], *tph[h]["storm"]["ci"]]}
     for h in HP}
CAP = {1: "Tomorrow the storm next door is the best clue there is.",
       3: "Three days out the neighbors’ news has mostly faded.",
       7: "A week out the station’s own history carries the forecast."}
cj = json.load(open(R / "horizon/cases.json"))
CASES = []
for c in cj["cases"]:
    key = f'{c["station"]}|{c["anchor"]}'
    hz = {}
    for h in HP:
        own, nbr, y = tph[h]["cases"][key]
        lc = c["h"][str(h)]
        assert bool(y) == lc["yes"], (key, h)
        hz[h] = {"own": own, "nbr": nbr, "yes": bool(y), "out": lc["out"], "date": lc["date"]}
    CASES.append({k: c[k] for k in ("name", "state", "issued", "issued_short", "nb", "er")} | {"h": hz})
for c in CASES:
    for n in c["nb"]:
        n["dx"], n["dy"] = round(n["dx"], 1), round(n["dy"], 1)
n_storm = int(round(np.mean([tph[h]["storm"]["n"] for h in HP]), -1))

b = {k: v["brier_seed_avg_pred"] for k, v in tab.items()}
ref = final["references"]
lgb7 = final["lightgbm"]["R4_nbr"]["brier"]
hand7 = hand.get(7, {}).get("brier_hand_gbdt")
score = [
    ("Stock TabPFN-Rel", b["R1_stock"], ""),
    ("Usual rate for the date (baseline)", ref["climatology"], "ref"),
    ("+ its past-label option", b["R2_lags"], ""),
    ("+ own readings, last 7 and 30 days", b["R3_own"], ""),
    ("+ neighbors’ readings (Fresh Snow)", b["R4_nbr"], "best"),
]
score.sort(key=lambda t: -t[1])
mx = max(v for _, v, _ in score)
w2 = b["R2_lags"] / mx * 100
def bar(n, v, c):
    w = v / mx * 100
    gap = (f'<em class="gap" style="left:{w:.1f}%;width:{w2 - w:.1f}%"></em>' if c == "best" else "")
    tick = '<em class="tick"></em>' if n.startswith("+ its past-label") else ""
    c = c + " from" if tick else c
    return f'<div class="line {c}"><span>{n}</span><div><i style="width:{w:.1f}%">{tick}</i>{gap}</div><b>{v:.3f}</b></div>'
score_html = "\n".join(bar(*t) for t in score)
score_html += (f'\n<div class="line gapnote"><span></span><div><p style="margin-left:{w2 * 0 + (b["R4_nbr"] / mx * 100):.1f}%">'
               f'<b>{g_win[0]:.1f}% less error</b> than the past-label option</p></div><b></b></div>')

rows = []
for h in (1, 2, 3, 5, 7):
    r = lg[h]
    hb = hand.get(h, {}).get("brier_hand_gbdt")
    t = tph.get(h)
    tc = f'<b>{t["gain_pct"]:.1f}%</b> ({t["ci"][0]:.1f} to {t["ci"][1]:.1f})' if t else "not run"
    sc = f'{t["storm"]["gain_pct"]:.0f}% ({t["storm"]["ci"][0]:.0f} to {t["storm"]["ci"][1]:.0f})' if t else "–"
    rows.append(f"<tr><td>{labels[h]}</td><td class=num>{tc}</td><td class=num>{sc}</td>"
                f"<td class=num>{r['gain_pct']:.1f}% ({r['ci'][0]:.1f} to {r['ci'][1]:.1f})</td>"
                f"<td class=num>{r['brier_R3']:.4f} → {r['brier_R4']:.4f}</td>"
                + (f"<td class=num>{hb:.4f}</td></tr>" if hb else "<td class=num>–</td></tr>"))
horizon_rows = "\n".join(rows)

hand_line = ""
if hand:
    beats = [h for h in hand if hand[h]["brier_hand_gbdt"] > lg[h]["brier_R4"]]
    n = "all 5" if len(beats) == len(hand) else f"{len(beats)} of {len(hand)}"
    hand_line = (f"<p>We also built features by hand. That gave 53 columns an analyst would write. "
                 f"They covered own and neighbor summaries plus distance-weighted neighbor snow and past labels. "
                 f"They scored worse than our generic windows at {n} horizons. Same model. Same rows.</p>")

HERO = Path(__file__).with_name("hero_svg.html").read_text()
page = (Path(__file__).with_name("page_template.html")).read_text()
page = (page.replace("__CASES__", json.dumps(CASES, ensure_ascii=False, separators=(",", ":")))
        .replace("__G__", json.dumps(G)).replace("__CAP__", json.dumps(CAP, ensure_ascii=False))
        .replace("__SCORE__", score_html)
        .replace("__HROWS__", horizon_rows)
        .replace("__HANDLINE__", hand_line)
        .replace("__GWIN__", f"{g_win[0]:.1f}")
        .replace("__GSTOCK__", f"{(b['R1_stock'] - b['R4_nbr']) / b['R1_stock'] * 100:.1f}")
        .replace("__GWINCI__", f"{g_win[1]:.1f}–{g_win[2]:.1f}")
        .replace("__S1__", f"{G[1]['storm'][0]:.0f}")
        .replace("__S1CI__", f"{G[1]['storm'][1]:.0f}–{G[1]['storm'][2]:.0f}")
        .replace("__G1__", f"{G[1]['all'][0]:.1f}")
        .replace("__G7__", f"{G[7]['all'][0]:.1f}")
        .replace("__NBR7__", f"{g_nbr7[0]:.1f}")
        .replace("__NSTORMT__", str(n_storm))
        .replace("__NSTORM__", str(cj["n_storm"]))
        .replace("__HERO__", HERO)
        .replace("__HBUTTONS__", "".join(f'<button type="button" data-h="{h}" aria-pressed="false">{labels[h]}</button>' for h in HP)))
assert "__" not in page.replace("__proto__", ""), [m for m in __import__("re").findall(r"__[A-Z0-9]+__", page)]
(REPO / "docs/index.html").write_text(page)
print("wrote", REPO / "docs/index.html")
