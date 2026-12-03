"""
sim_blockade_frozen.py
======================
Adiabatic test of the blockade threshold (Prediction 3). For each pattern, bound G_max and blockade duration D,
the protocol of sim_blockade.py (depolarized block driven hyperpolarized, transmission x0.03 during D) is run and
the state at release is recorded: stored conductance on the internal and boundary edges of the block, memory and
target phi(m) of the block cells. From that state the outcome is computed twice:
  full    the complete dynamics (V, m, G) for T = 300 after release;
  frozen  the fast layer V alone for T = 100 after release, with m and G frozen at their release values.
If the two coincide, the outcome is decided by whether the fast layer still has the inverted equilibrium at the
slow state reached at release.

Usage: python3 sim_blockade_frozen.py
"""
import os, sys, json, time, dataclasses
import numpy as np
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import minimal_model as mm

GMAXES = [1.5, 2.0, 3.0, 4.0, 1e9]
SEEDS = [1, 2, 4, 9, 13, 15]
DS = {1.5: [20, 30, 40, 50], 2.0: [40, 50, 60, 70], 3.0: [50, 60, 70, 80],
      4.0: [60, 70, 80, 90], 1e9: [100, 120, 140, 160]}
EPS = 0.03
OUT = os.path.join(HERE, "blockade_frozen_results.jsonl")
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
    om = SB.centred_block(d, 3); lo, hi = om[0], om[-1]
    edges = [(i, i + 1) for i in range(59) if (i in om or i + 1 in om)]
    scale = np.ones((60, 60))
    for (i, j) in edges: scale[i, j] = scale[j, i] = EPS
    out = []
    for D in DS[gmax]:
        net = mm.MinimalNetwork(mm.MinimalParams(N=60, seed=seed))
        V0 = V_ref.copy(); V0[om] = -V0[om]
        net.V, net.m, net.G, net.n = V0, m_ref.copy(), G_ref.copy(), n_ref.copy()
        net.time = 0.0; net._next_n_update = 1e9
        orig = net._derivatives

        def blocked(V, m, G, n):
            dVe, dme, _ = orig(V, m, G * scale, n)
            _, _, dGt = orig(V, m, G, n)
            return dVe, dme, dGt

        def frozen(V, m, G, n):
            dV, dm, dG = orig(V, m, G, n)
            return dV, 0 * dm, 0 * dG

        net._derivatives = blocked
        for _ in range(int(round(D / net.p.dt))): net._rk4_step()
        net._derivatives = orig
        S = (net.V.copy(), net.m.copy(), net.G.copy())
        rel = dict(G_bnd=float(np.mean([net.G[lo - 1, lo], net.G[hi, hi + 1]])),
                   G_int=float(np.mean([net.G[lo, lo + 1], net.G[lo + 1, hi]])),
                   m_blk=[float(x) for x in net.m[om]],
                   phi_blk=[float(x) for x in mm.phi_func(net.m[om], net.p.V_minus, net.p.V_plus, net.p.k_phi)],
                   phi_out=[float(x) for x in mm.phi_func(net.m[[lo - 1, hi + 1]], net.p.V_minus, net.p.V_plus, net.p.k_phi)],
                   V_out=[float(net.V[lo - 1]), float(net.V[hi + 1])],
                   G_out=[float(net.G[lo - 2, lo - 1]) if lo >= 2 else None, float(net.G[hi + 1, hi + 2]) if hi <= 57 else None])
        res = {}
        for mode, T in (("full", 300.0), ("frozen", 100.0)):
            net.V, net.m, net.G = S[0].copy(), S[1].copy(), S[2].copy()
            net._derivatives = frozen if mode == "frozen" else orig
            for _ in range(int(round(T / net.p.dt))): net._rk4_step()
            ns = int(np.sum(np.sign(net.V[om]) == np.sign(V_ref[om])))
            res[mode] = "recovered" if ns == 3 else ("persists" if ns == 0 else "mixed")
        out.append(dict(gmax=gmax, seed=seed, D=D, domain=[d[0], d[1]], **rel, **res))
    return out


if __name__ == "__main__":
    jobs = [(g, s) for g in GMAXES for s in SEEDS]
    t0 = time.time()
    with mp.get_context("fork").Pool(4) as pool, open(OUT, "w") as f:
        for k, rr in enumerate(pool.imap_unordered(job, jobs)):
            for r in rr: f.write(json.dumps(r) + "\n")
            f.flush(); print(f"[{time.time()-t0:5.0f}s] {k+1}/{len(jobs)}", flush=True)
