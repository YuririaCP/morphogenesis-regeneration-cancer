"""
blockade_theory_predict.py
==========================
Parameter-free prediction of the blockade threshold D* (Prediction 3) from the fast-layer critical conductance.
During the blockade the edges incident to the inverted block receive almost no production (one or both end cells
are hyperpolarized), so the stored conductance decays as g(D) = G0 exp(-D/T_G); the block memory relaxes toward
sigma_h(V_-) with time T_m, m(D) = m_inf + (m0 - m_inf) exp(-D/T_m), and the block target is phi(m(D)). At release the
block recovers if and only if g(D) exceeds c * g_c(phi(m(D))), the critical conductance of the reduced chain
(blockade_theory.py), with c = 1 (no fitted parameter) or c = 1.1 (slow-passage margin). D* is the root of
G0 exp(-D/T_G) = c g_c(phi(D)). Columns computed (Table S8): chain c=1, chain c=1.1, closed form c=1, and the
criterion without the memory shift (phi fixed at its reference value).

The tabulated g_c covers phi in [PHIS[0], PHIS[-1]]; a root that needs phi outside this range raises an error instead
of being clamped.
"""
import os, sys, json
import numpy as np
import multiprocessing as mp
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from blockade_theory import g_crit, g_crit_closed

Vm, Vp, k_phi, k_h = -1.5, 1.5, 4.0, 4.0
sig = lambda x: 1 / (1 + np.exp(-x))
phi = lambda m: Vm + (Vp - Vm) * sig(k_phi * (m - 0.5))
PHI_REF = 1.07                                       # mean block target in the reference patterns
m0 = 0.5 + np.log((PHI_REF - Vm) / (Vp - PHI_REF)) / k_phi
m_inf = sig(k_h * (-1.47))
PHIS = np.linspace(-1.2, 1.1, 24)


def table(G_dom):
    return [g_crit(p, PHI_REF, G_dom) for p in PHIS]


def make_gc(gc_tab):
    def gc(p):
        if p < PHIS[0] - 1e-9 or p > PHIS[-1] + 1e-9:
            raise ValueError("target %.3f outside the tabulated range" % p)
        return float(np.interp(p, PHIS, gc_tab))
    return gc


def D_star(G0, TG, gc, c=1.0, Tm=100.0):
    h = lambda D: G0 * np.exp(-D / TG) - c * gc(phi(m_inf + (m0 - m_inf) * np.exp(-D / Tm)))
    return brentq(h, 0.0, 600.0)


if __name__ == "__main__":
    doms = [1.5, 2.0, 3.0, 4.0, 14.91]
    with mp.get_context("fork").Pool(5) as pool:
        tabs = dict(zip(doms, pool.map(table, doms)))
    gcs = {d: make_gc(tabs[d]) for d in doms}
    closed = g_crit_closed
    out = dict(phis=list(PHIS), tables={str(k): v for k, v in tabs.items()})
    out["gmax"] = {str(G0): D_star(G0, 50.0, gcs[G0]) for G0 in doms}
    out["gmax_c11"] = {str(G0): D_star(G0, 50.0, gcs[G0], c=1.1) for G0 in doms}
    root = lambda G0, TG, gc, c=1.0: brentq(
        lambda D: G0 * np.exp(-D / TG) - c * gc(phi(m_inf + (m0 - m_inf) * np.exp(-D / 100.0))), 0.0, 600.0)
    out["gmax_closed"] = {str(G0): root(G0, 50.0, closed) for G0 in doms}
    out["TG"] = {str(TG): D_star(2.0, TG, gcs[2.0]) for TG in (25.0, 50.0, 100.0)}
    out["TG_c11"] = {str(TG): D_star(2.0, TG, gcs[2.0], c=1.1) for TG in (25.0, 50.0, 100.0)}
    out["TG_closed"] = {str(TG): root(2.0, TG, closed) for TG in (25.0, 50.0, 100.0)}
    out["no_memory_shift"] = {str(G0): 50.0 * np.log(G0 / np.interp(PHI_REF, PHIS, tabs[G0])) for G0 in doms}
    out["no_memory_shift_TG"] = {str(TG): TG * np.log(2.0 / np.interp(PHI_REF, PHIS, tabs[2.0])) for TG in (25.0, 50.0, 100.0)}
    json.dump(out, open(os.path.join(HERE, "blockade_theory_results.json"), "w"), indent=1)
    print(json.dumps({k: {kk: round(vv, 1) for kk, vv in out[k].items()} for k in out if k not in ("phis", "tables")}, indent=1))
