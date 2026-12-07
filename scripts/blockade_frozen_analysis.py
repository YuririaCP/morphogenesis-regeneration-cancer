"""
blockade_frozen_analysis.py
===========================
Statistics of the frozen-slow test of the blockade threshold (Supplemental Table S8 and its text), computed from
blockade_frozen_results.jsonl (sim_blockade_frozen.py). For each release state, g is the stored conductance on the edges
incident to the block, phi the mean target of the block cells, and g_c(phi) the critical conductance of the reduced chain
(blockade_theory.py, computed here at each release state, no interpolation). The static criterion g > g_c(phi) is compared
with the outcome of the fast layer with memory and conductance frozen at their release values ("frozen") and with
the full dynamics ("full").

Usage: python3 blockade_frozen_analysis.py      (about 2 minutes on 4 cores)
Output: blockade_frozen_analysis.json
"""
import os, sys, json, collections
import numpy as np
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from blockade_theory import g_crit

R = [json.loads(l) for l in open(os.path.join(HERE, "blockade_frozen_results.jsonl"))]
G_DOM = lambda gmax: 14.91 if gmax > 100 else gmax        # unbounded runs: stored conductance of the host domain


def job(r):
    ph = float(np.mean(r["phi_blk"]))
    return dict(seed=r["seed"], gmax=r["gmax"], D=r["D"], phi=ph, g=r["G_bnd"], full=r["full"], frozen=r["frozen"],
                ratio=r["G_bnd"] / g_crit(ph, 1.07, G_DOM(r["gmax"])))


if __name__ == "__main__":
    with mp.get_context("fork").Pool(4) as pool:
        S = pool.map(job, R)
    pred = lambda s: "recovered" if s["ratio"] > 1 else "persists"
    dis = [s for s in S if pred(s) != s["frozen"]]
    fr = [s for s in S if s["frozen"] == "recovered" and s["full"] == "persists"]
    rev = [s for s in S if s["full"] == "recovered" and s["frozen"] != "recovered"]
    out = dict(
        n_runs=len(S),
        static_vs_frozen_agree=len(S) - len(dis),
        disagreements=[(s["seed"], s["gmax"], round(s["ratio"], 3), s["frozen"]) for s in dis],
        frozen_recovers_full_persists=len(fr),
        frozen_recovers_full_persists_ratio_range=[round(min(s["ratio"] for s in fr), 3), round(max(s["ratio"] for s in fr), 3)],
        reverse_cases=[(s["seed"], s["gmax"], s["full"], s["frozen"]) for s in rev],
        highest_ratio_persisting=round(max(s["ratio"] for s in S if s["full"] == "persists"), 3),
        lowest_ratio_recovering=round(min(s["ratio"] for s in S if s["full"] == "recovered"), 3),
        full_not_recovered_with_ratio_at_least_1p29=[(s["seed"], s["gmax"], round(s["ratio"], 3), s["full"])
                                                      for s in S if s["ratio"] >= 1.29 and s["full"] != "recovered"],
        by_bound_near_threshold={},
    )
    for gm in sorted({s["gmax"] for s in S}):
        for D in sorted({s["D"] for s in S if s["gmax"] == gm}):
            L = [s for s in S if s["gmax"] == gm and s["D"] == D and 1.0 < s["ratio"] < 1.2]
            if L:
                out["by_bound_near_threshold"]["Gmax=%g D=%g" % (gm, D)] = dict(
                    ratio="%.3f-%.3f" % (min(s["ratio"] for s in L), max(s["ratio"] for s in L)),
                    full=dict(collections.Counter(s["full"] for s in L)))
    json.dump(out, open(os.path.join(HERE, "blockade_frozen_analysis.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))
