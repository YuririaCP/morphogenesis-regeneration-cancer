"""
morph_stats.py
==============
Statistics of spontaneous pattern formation quoted in Section IV A of the main text and in Section III (numerical
integration): interface counts, stationarity, Hessian of the fast layer, saturation of the conductance bound, and
consolidation of memory, over independent realizations (seeds 1-25) of the 1D morphogenesis protocol.

  - interface count at t = 0, 10, 120, 150, 300, 500 (an interface is a sign change of V between neighbours);
  - ||dV/dt||_inf at t = 500 and the smallest eigenvalue of the Hessian of H, diag(f'(V)) + alpha I + L_G, at t = 500;
  - fraction of edges with G = G_max at t = 300, and max |V| over t in {120, 150, 300, 500}  (16 seeds for the first);
  - seed 7: largest change of V between t = 120 and t = 300, and whether the sign pattern is the same at t = 120, 150, 300.

Usage: python3 morph_stats.py      (about 1 minute on 4 cores)
Output: morph_stats_results.json
"""
import os, sys, json
import numpy as np
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import minimal_model as mm


def interfaces(V):
    return int(np.sum(np.sign(V[1:]) != np.sign(V[:-1])))


def run(seed):
    net = mm.MinimalNetwork(mm.MinimalParams(N=60, seed=seed)); p = net.p
    snaps, t = {}, 0
    for T in (0, 10, 120, 150, 300, 500):
        for _ in range(int(round((T - t) / p.dt))): net._rk4_step()
        t = T; snaps[T] = (net.V.copy(), net.m.copy(), net.G.copy())
    V, m, G = snaps[500]
    dV = net._derivatives(net.V, net.m, net.G, net.n)[0]
    fp = p.a_bist * ((V - p.V_0) * (V - p.V_plus) + (V - p.V_minus) * (V - p.V_plus) + (V - p.V_minus) * (V - p.V_0))
    H = np.diag(fp) + p.alpha * np.eye(60) + (np.diag(G.sum(1)) - G)
    edges = np.array([snaps[300][2][i, i + 1] for i in range(59)])
    return dict(seed=seed, interfaces={T: interfaces(snaps[T][0]) for T in snaps}, dV_inf=float(np.abs(dV).max()),
                min_hessian_eig=float(np.linalg.eigvalsh(H)[0]), frac_edges_at_bound=float(np.mean(edges >= p.G_max - 1e-9)),
                max_abs_V=float(max(np.abs(snaps[T][0]).max() for T in (120, 150, 300, 500))),
                max_change_V_120_300=float(np.abs(snaps[300][0] - snaps[120][0]).max()),
                same_signs_120_150_300=bool(np.all(np.sign(snaps[120][0]) == np.sign(snaps[150][0])) and np.all(np.sign(snaps[150][0]) == np.sign(snaps[300][0]))),
                min_m_depolarized=float(m[V > 0].min()), max_m_hyperpolarized=float(m[V < 0].max()))


if __name__ == "__main__":
    with mp.get_context("fork").Pool(4) as pool:
        R = pool.map(run, list(range(1, 26)))
    n500 = [r["interfaces"][500] for r in R]
    s7 = [r for r in R if r["seed"] == 7][0]
    S = dict(
        seed7_interfaces=s7["interfaces"], seed7_max_change_V_120_300=s7["max_change_V_120_300"], seed7_same_signs=s7["same_signs_120_150_300"],
        interfaces_at_500_mean=float(np.mean(n500)), interfaces_at_500_range=[min(n500), max(n500)],
        any_change_150_to_500=any(r["interfaces"][150] != r["interfaces"][500] for r in R),
        max_dV_inf_at_500=max(r["dV_inf"] for r in R),
        min_hessian_eig_range=[min(r["min_hessian_eig"] for r in R), max(r["min_hessian_eig"] for r in R)],
        frac_edges_at_bound_16_seeds=[min(r["frac_edges_at_bound"] for r in R if r["seed"] <= 16), max(r["frac_edges_at_bound"] for r in R if r["seed"] <= 16)],
        max_abs_V_16_seeds=max(r["max_abs_V"] for r in R if r["seed"] <= 16),
        min_m_in_depolarized=min(r["min_m_depolarized"] for r in R), max_m_in_hyperpolarized=max(r["max_m_hyperpolarized"] for r in R))
    json.dump(dict(summary=S, runs=R), open(os.path.join(HERE, "morph_stats_results.json"), "w"), indent=1)
    print(json.dumps(S, indent=1))
