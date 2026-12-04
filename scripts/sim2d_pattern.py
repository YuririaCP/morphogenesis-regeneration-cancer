"""
sim2d_pattern.py
Yuriria Cortés-Poza
===================
2D target convergence for complex (non-stripe) prescribed identity fields.

Disc identity:  cells within radius R=7 of the grid centre target V_+;
                peripheral cells target V_-.
Checkerboard:   V_+ in the top-left and bottom-right quadrants.

The figure shows, for the disc and the checkerboard: the target
phi_2D(IDENT), voltage snapshots at t=0,100,250,500 from random initial data,
and the memory field m_i at t=500.

Output: figs/fig_2d_pattern.pdf
"""

import numpy as np
import matplotlib as _mpl; _mpl.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42})  # embeddable TrueType fonts
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.integrate import solve_ivp
import os

os.makedirs('figs', exist_ok=True)

# ─── Parameters ──────────────────────────────────────────────────────────────
N = 20; NC = N * N
a = 1.0; L = 1.5; Vp = L; Vm = -L
C = 1.0; ALPHA = 1.2
gamma = 2.0; lam_G = 0.5; lam_m = 0.3; kappa = 0.1
G0 = 1.0; tau_G = 5.0; tau_m = 50.0; k_sig = 4.0
T_MORPH = 500.0

# ─── Grid ────────────────────────────────────────────────────────────────────
PAIRS = []
for r in range(N):
    for c in range(N):
        i = r*N + c
        if r+1 < N: PAIRS.append((i, (r+1)*N+c))
        if c+1 < N: PAIRS.append((i, r*N+c+1))
NPAIRS = len(PAIRS)
PI = np.array([p[0] for p in PAIRS], dtype=int)
PJ = np.array([p[1] for p in PAIRS], dtype=int)

def f_bist(V):  return a * V * (V + L) * (V - L)
def sig(V):     return 1.0 / (1.0 + np.exp(-k_sig * V))
def phi(m):     return Vm + (Vp - Vm) * m

def lap_V(V, G):
    lv = np.zeros(NC); d = V[PJ] - V[PI]
    np.add.at(lv, PI, G*d); np.add.at(lv, PJ, -G*d); return lv

def lap_m(m, G):
    lm = np.zeros(NC); d = m[PJ] - m[PI]
    np.add.at(lm, PI, G*d); np.add.at(lm, PJ, -G*d); return lm

# ─── Identity patterns ────────────────────────────────────────────────────────
def stripe_ident():
    return np.array([1.0 if c < N//2 else 0.0
                     for r in range(N) for c in range(N)])

def disc_ident(R=7):
    cx, cy = (N-1)/2, (N-1)/2
    return np.array([1.0 if (r-cx)**2 + (c-cy)**2 <= R**2 else 0.0
                     for r in range(N) for c in range(N)])

def quadrant_ident():
    """Checkerboard: top-left & bottom-right = 1, others = 0."""
    return np.array([
        1.0 if (r < N//2 and c < N//2) or (r >= N//2 and c >= N//2) else 0.0
        for r in range(N) for c in range(N)])

# Use disc for experiment, also compute stripe for comparison
IDENT_DISC    = disc_ident(R=7)
IDENT_STRIPE  = stripe_ident()
IDENT_QUAD    = quadrant_ident()

# ─── ODE factory ─────────────────────────────────────────────────────────────
def make_rhs(ident):
    phi_i = phi(ident)
    def rhs(t, y):
        V = y[:NC]; Gp = y[NC:NC+NPAIRS]; m = y[NC+NPAIRS:]
        dV = (1/C)*(-f_bist(V) + ALPHA*(phi_i - V) + lap_V(V, Gp))
        dG = (1/tau_G)*(sig(V[PI])*sig(V[PJ])*(1+gamma*m[PI]*m[PJ]) - lam_G*Gp)
        dm = (1/tau_m)*(lam_m*(sig(V) - m) + kappa*lap_m(m, Gp))
        return np.concatenate([dV, dG, dm])
    return rhs

def run_morph(ident, seed, T=T_MORPH, n_eval=300):
    rng = np.random.default_rng(seed)
    V  = rng.uniform(Vm, Vp, NC)
    G  = rng.uniform(0.0, 0.2, NPAIRS)
    m  = rng.uniform(0.0, 1.0, NC)
    y0 = np.concatenate([V, G, m])
    t_eval = np.linspace(0, T, n_eval)
    sol = solve_ivp(make_rhs(ident), (0, T), y0, method='RK45',
                    t_eval=t_eval, rtol=1e-4, atol=1e-6, max_step=0.5)
    return sol, t_eval

# ─── Run simulations ─────────────────────────────────────────────────────────
print('Disc target convergence ...')
sol_disc, t_disc   = run_morph(IDENT_DISC, seed=7)
print('Stripe target convergence ...')
sol_stripe, t_str  = run_morph(IDENT_STRIPE, seed=7)
print('Quadrant target convergence ...')
sol_quad, t_quad   = run_morph(IDENT_QUAD, seed=7)

def extract(sol, t_arr, t_target):
    idx = np.argmin(np.abs(t_arr - t_target))
    y = sol.y[:, idx]
    return y[:NC].reshape(N,N), y[NC+NPAIRS:].reshape(N,N)

SNAP_T = [0, 100, 250, 500]
CMAP_V = 'RdBu_r'; CMAP_M = 'viridis'

# ─── Figure ──────────────────────────────────────────────────────────────────
import matplotlib as mpl
mpl.rcParams.update({'font.size': 6.5, 'axes.titlesize': 6.5, 'axes.labelsize': 6.5,
                     'xtick.labelsize': 6, 'ytick.labelsize': 6, 'legend.fontsize': 6})

fig, axes = plt.subplots(2, 6, figsize=(7.0, 2.5), constrained_layout=True)
fig.set_constrained_layout_pads(w_pad=0.02, h_pad=0.03, wspace=0.03, hspace=0.04)
def _show(ax, data, cmap, vmin, vmax, title=''):
    im = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax, origin='upper', interpolation='nearest')
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, pad=2); return im
for row, (name, ident, sol, t_arr) in enumerate([('Disc', IDENT_DISC, sol_disc, t_disc),
                                                  ('Checkerboard', IDENT_QUAD, sol_quad, t_quad)]):
    imV = _show(axes[row, 0], phi(ident).reshape(N, N), CMAP_V, Vm, Vp, 'target $\\varphi_{\\rm 2D}$' if row == 0 else '')
    for col, t_snap in enumerate(SNAP_T):
        V_snap, _ = extract(sol, t_arr, t_snap)
        _show(axes[row, col+1], V_snap, CMAP_V, Vm, Vp, f'$t={t_snap}$' if row == 0 else '')
    _, m_end = extract(sol, t_arr, 500)
    imM = _show(axes[row, 5], m_end, CMAP_M, 0, 1, 'memory $m_i$, $t=500$' if row == 0 else '')
    axes[row, 0].set_ylabel(name, fontweight='bold')
cbV = fig.colorbar(imV, ax=axes[:, :5], shrink=0.9, pad=0.01, aspect=25); cbV.set_label(r'$V_i$'); cbV.ax.tick_params(labelsize=5.5)
cbM = fig.colorbar(imM, ax=axes[:, 5], shrink=0.9, pad=0.04, aspect=25); cbM.set_label(r'$m_i$'); cbM.ax.tick_params(labelsize=5.5)

# ── Coherence stats ───────────────────────────────────────────────────────────
for name, sol, t_arr, ident in [
        ('Disc',       sol_disc, t_disc, IDENT_DISC),
        ('Stripe',     sol_stripe, t_str, IDENT_STRIPE),
        ('Checkerboard', sol_quad, t_quad, IDENT_QUAD)]:
    V_fin = sol.y[:NC, -1]
    phi_fin = phi(ident)
    coh = np.sum((V_fin > 0) == (phi_fin > 0)) / NC
    print(f'  {name}: coherence = {coh:.3f}')

outpath = '../figs/fig_2d_pattern.pdf'
fig.savefig(outpath, dpi=180, bbox_inches='tight')
plt.close(fig)
print(f'Saved: {outpath}')
print('Done.')
