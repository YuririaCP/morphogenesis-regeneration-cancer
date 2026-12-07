"""
blockade_theory.py
==================
Fast-layer critical conductance for the inverted three-cell block (Prediction 3).
Reduced chain: L cells | block of 3 | L cells. Outside cells have target phi_out and mutual conductance G_dom;
the four edges incident to the block carry the stored conductance g; the block cells have target phi_b.
g_c(phi_b) is the largest g at which the fast layer (m, G frozen) keeps the inverted block, found by
bisection on the outcome of the fast dynamics started from the inverted state.
"""
import numpy as np

a, Vm, V0, Vp, alpha = 1.0, -1.5, 0.0, 1.5, 0.30
f = lambda V: a * (V - Vm) * (V - V0) * (V - Vp)


def inverted_survives(g, phi_b, phi_out, G_dom, L=6, T=200.0, dt=0.02):
    N = 2 * L + 3; blk = [L, L + 1, L + 2]
    W = np.zeros((N, N))
    for i in range(N - 1):
        w = g if (i in blk or i + 1 in blk) else G_dom
        W[i, i + 1] = W[i + 1, i] = w
    phi = np.full(N, phi_out); phi[blk] = phi_b
    V = np.full(N, 1.47); V[blk] = -1.47
    deg = W.sum(1)
    rhs = lambda V: -f(V) + W @ V - deg * V - alpha * (V - phi)
    for _ in range(int(T / dt)):
        k1 = rhs(V); k2 = rhs(V + dt / 2 * k1); k3 = rhs(V + dt / 2 * k2); k4 = rhs(V + dt * k3)
        V = V + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return bool(np.all(V[blk] < 0))


def g_crit(phi_b, phi_out, G_dom, lo=0.0, hi=5.0, tol=2e-3, **kw):
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if inverted_survives(mid, phi_b, phi_out, G_dom, **kw): lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)


def beta_crit_meanfield(Vbar):
    """Saddle-node of -f(V) - beta (V - Vbar) = 0 for the symmetric cubic (V0 = 0): the inverted root
    disappears when beta*Vbar = 2/(3 sqrt(3a)) (9a/4 - beta)^{3/2}."""
    from scipy.optimize import brentq
    return brentq(lambda b: b * Vbar - 2 / (3 * np.sqrt(3 * a)) * (9 * a / 4 - b) ** 1.5, 1e-9, 9 * a / 4)


def g_crit_closed(phi_b, V_out=1.47):
    """Closed form: the three-cell block is reduced to its coherent mode, with beta = alpha + 2g/3 and
    beta*Vbar = alpha*phi_b + (2g/3)*V_out (Corollary 1 of the main text); g_c is the root of the saddle-node condition."""
    from scipy.optimize import brentq
    def h(g):
        b = alpha + 2 * g / 3
        return alpha * phi_b + (2 * g / 3) * V_out - 2 / (3 * np.sqrt(3 * a)) * max(9 * a / 4 - b, 0.0) ** 1.5
    return brentq(h, 0.0, 3.3)


if __name__ == "__main__":
    for G_dom in (2.0, 15.0):
        for phi_b in (1.07, 0.8, 0.5, 0.2, 0.0, -0.3):
            print(G_dom, phi_b, round(g_crit(phi_b, 1.07, G_dom), 3))
