"""
sim_blockade_gmax.py
====================
Dependence of the blockade duration threshold D* on the stored conductance level. The bound G_max sets the
stored conductance of the depolarized domains (G reaches G_max on part of their edges), so it is varied,
G_max in {1.5, 2, 3, 4, infinity}, in six patterns that recover without blockade (seeds 1, 2, 4, 9, 13, 15).
For each pattern and G_max the reference pattern is formed under the same bound, the mean stored conductance
G0 on the edges incident to the inverted 3-cell block is recorded, and the protocol of sim_blockade.py
(depolarized block driven hyperpolarized, transmission x0.03 during D) is run for a grid of D.
Hypothesis: during the blockade the stored conductance of these edges decays as G0 exp(-D/T_G), and recovery
requires it to stay above a critical value G_c, so that D* = T_G ln(G0/G_c).

Usage: python3 sim_blockade_gmax.py      (about 30 minutes on 4 cores)
"""
import os, sys, json, time, dataclasses
import numpy as np
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import minimal_model as mm

GMAXES = [1.5, 2.0, 3.0, 4.0, 1e9]
SEEDS = [1, 2, 4, 9, 13, 15]
DS = [0, 20, 30, 40, 50, 60, 70, 80, 90, 100, 120, 140, 160, 180, 200, 250]
EPS, T_AFTER = 0.03, 300.0
OUT = os.path.join(HERE, "blockade_gmax_results.jsonl")
_BASE = mm.MinimalParams


def job(args):
    gmax, seed = args

    @dataclasses.dataclass
    class P(_BASE):
        G_max: float = gmax
    mm.MinimalParams = P
    import sim_blockade as SB
    V_ref, m_ref, G_ref, n_ref = SB.reference(seed)
    d = max([d for d in SB.domains(V_ref) if d[2] == 1 and d[1] - d[0] + 1 >= 5], key=lambda x: x[1] - x[0])
    om = SB.centred_block(d, 3)
    edges = [(i, j) for (i, j) in zip(range(59), range(1, 60)) if (i in om or j in om)]
    G0 = float(np.mean([G_ref[i, j] for (i, j) in edges]))
    out = []
    for D in DS:
        r = SB.one_run((seed, "V+ to V-", 1, float(D)))
        out.append(dict(gmax=gmax, seed=seed, D=D, G0=G0, outcome=r["outcome"]))
    return out


if __name__ == "__main__":
    jobs = [(g, s) for g in GMAXES for s in SEEDS]
    t0 = time.time()
    with mp.get_context("fork").Pool(4) as pool, open(OUT, "w") as f:
        for k, rs in enumerate(pool.imap_unordered(job, jobs)):
            for r in rs: f.write(json.dumps(r) + "\n")
            f.flush(); print(f"[{time.time()-t0:6.0f}s] {k+1}/{len(jobs)} jobs", flush=True)
    print("results written to", OUT)
