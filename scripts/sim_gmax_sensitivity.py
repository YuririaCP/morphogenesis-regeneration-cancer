"""
sim_gmax_sensitivity.py
=======================
Sensitivity of the main one-dimensional results to the conductance bound G_max (projection of G onto
[0, G_max] after each step; nominal G_max = 2). For G_max in {2, 3, infinity} the script repeats:
  F  formation: sign pattern of the pinned state (16 seeds, T = 300), compared with G_max = 2;
  I  adaptive isolation (Results, robustness across patterns): a 3-cell block inverted at the centre of the
     largest hyperpolarized domain and of the largest depolarized domain (>= 5 cells), matched initial
     conductance 0.5 on the block and its boundary, full adaptive dynamics for T = 200; outcome = block still
     inverted or not; final internal and boundary conductances;
  B  transient transmission blockade (Prediction 3): depolarized block driven hyperpolarized, in the patterns
     that recover at D = 0, for D in {0, 20, 40, 50, 60, 80, 100}; hyperpolarized block driven depolarized
     for D in {0, 50, 100}.
Every simulation, including the reference pattern, uses the same G_max.

Usage: python3 sim_gmax_sensitivity.py      (about 30 minutes on 4 cores)
"""
import os, sys, json, time, dataclasses
import numpy as np
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import minimal_model as mm

GMAXES = [2.0, 3.0, 1e9]
SEEDS = list(range(1, 17))
DS_DEP = [0.0, 20.0, 40.0, 50.0, 60.0, 80.0, 100.0]
DS_HYP = [0.0, 50.0, 100.0]
OUT = os.path.join(HERE, "gmax_sensitivity_results.jsonl")
_BASE = mm.MinimalParams


def use_gmax(gmax):
    @dataclasses.dataclass
    class P(_BASE):
        G_max: float = gmax
    mm.MinimalParams = P


def job(args):
    kind, gmax, seed, extra = args
    use_gmax(gmax)
    if kind == "F":
        p = mm.MinimalParams(N=60, seed=seed); net = mm.MinimalNetwork(p); net.run(300.0, record_every=300.0)
        return dict(kind="F", gmax=gmax, seed=seed, signs=[int(v > 0) for v in net.V],
                    frac_cap=float(np.mean(net.G[net.G > 0] >= 0.999 * min(gmax, 1e8))) if gmax < 1e8 else 0.0,
                    Gmax_reached=float(net.G.max()))
    if kind == "I":
        import sim_seeds as S
        ref = S.reference(seed); V_ref, m_ref, G_ref, n_ref, nbrs = ref; dm = S.domains(V_ref); out = {}
        for name, pol in (("V-to-V+", 0), ("V+to-V-", 1)):
            cand = [d for d in dm if d[2] == pol and d[1] - d[0] + 1 >= 5]
            if not cand: out[name] = None; continue
            d = max(cand, key=lambda x: x[1] - x[0]); om = S.centred_block(d, 3); lo, hi = om[0], om[-1]
            bnd = [(lo - 1, lo), (hi, hi + 1)]; intl = [(lo, lo + 1), (lo + 1, hi)]
            net = mm.MinimalNetwork(mm.MinimalParams(N=60, seed=seed))
            Vg, Gg = V_ref.copy(), G_ref.copy()
            for i in om: Vg[i] = -Vg[i]
            for (i, j) in bnd + intl: Gg[i, j] = Gg[j, i] = 0.5
            net.V, net.m, net.G, net.n = Vg, m_ref.copy(), Gg, n_ref.copy(); net.time = 0.0; net._next_n_update = 1e9
            for _ in range(int(200.0 / net.p.dt)): net._rk4_step()
            out[name] = dict(still_inverted=bool(np.all(np.sign(net.V[om]) != np.sign(V_ref[om]))),
                             Gint=float(np.mean([net.G[i, j] for (i, j) in intl])),
                             Gbnd=float(np.mean([net.G[i, j] for (i, j) in bnd])), host=int(d[1] - d[0] + 1))
        return dict(kind="I", gmax=gmax, seed=seed, res=out)
    if kind == "B":
        import sim_blockade as SB
        name, pol, D = extra
        r = SB.one_run((seed, name, pol, D))
        r.update(kind="B", gmax=gmax)
        return r


if __name__ == "__main__":
    jobs = []
    for g in GMAXES:
        jobs += [("F", g, s, None) for s in SEEDS] + [("I", g, s, None) for s in SEEDS]
        jobs += [("B", g, s, ("V+ to V-", 1, D)) for s in SEEDS for D in DS_DEP]
        jobs += [("B", g, s, ("V- to V+", 0, D)) for s in SEEDS for D in DS_HYP]
    t0 = time.time()
    with mp.get_context("fork").Pool(4) as pool, open(OUT, "w") as f:
        for k, r in enumerate(pool.imap_unordered(job, jobs)):
            f.write(json.dumps(r) + "\n"); f.flush()
            if (k + 1) % 50 == 0: print(f"[{time.time()-t0:6.0f}s] {k+1}/{len(jobs)}", flush=True)
    print("results written to", OUT)
