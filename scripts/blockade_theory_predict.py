"""
blockade_theory_predict.py
==========================
Parameter-free prediction of the blockade threshold D* (Prediction 3) from the fast-layer critical conductance.
During the blockade the edges incident to the inverted block receive almost no production (one or both end cells
are hyperpolarized), so the stored conductance decays as g(D) = G0 exp(-D/T_G); the block memory relaxes toward
sigma_h(V_-) with time T_m, m(D) = m_inf + (m0 - m_inf) exp(-D/T_m), and the block target is phi(m(D)). At release the
block recovers if and only if g(D) exceeds g_c(phi(m(D))), the critical conductance of the reduced chain
(blockade_theory.py). D* is the root of g(D) = g_c(phi(m(D))).
"""
import os, sys, json
import numpy as np
import multiprocessing as mp
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from blockade_theory import g_crit

Vm, Vp, k_phi, k_h = -1.5, 1.5, 4.0, 4.0
sig = lambda x: 1 / (1 + np.exp(-x))
phi = lambda m: Vm + (Vp - Vm) * sig(k_phi * (m - 0.5))
PHI_REF = 1.07                                       # mean block target in the reference patterns
m0 = 0.5 + np.log((PHI_REF - Vm) / (Vp - PHI_REF)) / k_phi
m_inf = sig(k_h * (-1.47))
PHIS = np.linspace(-0.6, 1.1, 18)


def table(G_dom):
    return [g_crit(p, PHI_REF, G_dom) for p in PHIS]


def D_star(G0, TG, gc_tab, Tm=100.0):
    gc = lambda p: np.interp(p, PHIS, gc_tab)
    h = lambda D: G0 * np.exp(-D / TG) - gc(phi(m_inf + (m0 - m_inf) * np.exp(-D / Tm)))
    return brentq(h, 0.0, 600.0)


if __name__ == "__main__":
    doms = [1.5, 2.0, 3.0, 4.0, 14.91]
    with mp.get_context("fork").Pool(5) as pool:
        tabs = dict(zip(doms, pool.map(table, doms)))
    out = dict(phis=list(PHIS), tables={str(k): v for k, v in tabs.items()})
    out["gmax"] = {str(G0): D_star(G0, 50.0, tabs[G0]) for G0 in doms}
    out["TG"] = {str(TG): D_star(2.0, TG, tabs[2.0]) for TG in (25.0, 50.0, 100.0)}
    out["no_memory_shift"] = {str(G0): 50.0 * np.log(G0 / np.interp(PHI_REF, PHIS, tabs[G0])) for G0 in doms}
    json.dump(out, open(os.path.join(HERE, "blockade_theory_results.json"), "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("gmax", "TG", "no_memory_shift")}, indent=1))
