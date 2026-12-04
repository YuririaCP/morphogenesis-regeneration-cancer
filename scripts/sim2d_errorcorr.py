"""
sim2d_errorcorr.py
Yuriria Cortés-Poza
===================
2D Active Error Correction after structured mispatterning.

Design
------
Phase 1 : Establish the 2D morphostatic attractor (alpha=1.2, T=250).
Phase 2 : In Omega = 6x6 patch in the depolarised (left) half:
            - Zero gap-junction conductances touching Omega.
            - Invert V_i -> -V_i  (memory m_i unchanged).
Phase 3 : Evolve with modified alpha; track E_Omega(t).

Case A  alpha=1.2 > alpha_c*=0.5625 : error-correction dominates; V restored.
Case B  alpha=0.10 < alpha_c*       : no restoring force; inverted state persists.

Output: figs/fig_2d_errorcorr.pdf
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

# ─── Model parameters (same as sim2d.py) ────────────────────────────────────
N  = 20; NC = N * N
a  = 1.0; L = 1.5; Vp = L; Vm = -L
alpha_c_star = a * L**2 / 4          # 0.5625
C = 1.0
gamma = 2.0; lam_G = 0.5; lam_m = 0.3; kappa = 0.1
G0_init = 1.0; tau_G = 5.0; tau_m = 50.0; k_sig = 4.0

ALPHA_A = 1.2    # morphostatic (corrects)
ALPHA_B = 0.10   # sub-threshold (fails)
T_PRE   = 250.0
T_POST  = 250.0

# ─── Grid helpers ────────────────────────────────────────────────────────────
PAIRS = []
for r in range(N):
    for c in range(N):
        i = r * N + c
        if r + 1 < N: PAIRS.append((i, (r+1)*N + c))
        if c + 1 < N: PAIRS.append((i, r*N + c + 1))
NPAIRS = len(PAIRS)
PI = np.array([p[0] for p in PAIRS], dtype=int)
PJ = np.array([p[1] for p in PAIRS], dtype=int)

IDENT = np.array([1.0 if c < N//2 else 0.0
                  for r in range(N) for c in range(N)])

def f_bist(V):  return a * V * (V + L) * (V - L)
def sig(V):     return 1.0 / (1.0 + np.exp(-k_sig * V))
def phi(m):     return Vm + (Vp - Vm) * m

def lap_V(V, G):
    lv = np.zeros(NC); d = V[PJ] - V[PI]
    np.add.at(lv, PI,  G * d); np.add.at(lv, PJ, -G * d); return lv

def lap_m(m, G):
    lm = np.zeros(NC); d = m[PJ] - m[PI]
    np.add.at(lm, PI,  G * d); np.add.at(lm, PJ, -G * d); return lm

def make_rhs(alpha):
    phi_i = phi(IDENT)
    def rhs(t, y):
        V  = y[:NC]; Gp = y[NC:NC+NPAIRS]; m = y[NC+NPAIRS:]
        dV = (1/C) * (-f_bist(V) + alpha*(phi_i - V) + lap_V(V, Gp))
        dG = (1/tau_G) * (sig(V[PI])*sig(V[PJ])*(1 + gamma*m[PI]*m[PJ]) - lam_G*Gp)
        dm = (1/tau_m) * (lam_m*(sig(V) - m) + kappa*lap_m(m, Gp))
        return np.concatenate([dV, dG, dm])
    return rhs

def run_ivp(y0, T, alpha, n_eval=300):
    t_eval = np.linspace(0, T, n_eval)
    sol = solve_ivp(make_rhs(alpha), (0, T), y0, method='RK45',
                    t_eval=t_eval, rtol=1e-4, atol=1e-6, max_step=0.5)
    return sol, t_eval

# ─── Phase 1: establish morphostatic attractor ───────────────────────────────
print('=== Phase 1: establishing 2D attractor ===')
rng = np.random.default_rng(0)
V_ic = phi(IDENT) + rng.normal(0, 0.05, NC)
G_ic = G0_init * np.ones(NPAIRS) + rng.normal(0, 0.02, NPAIRS)
G_ic = np.clip(G_ic, 0, None)
m_ic = IDENT.copy() + rng.normal(0, 0.02, NC)
m_ic = np.clip(m_ic, 0, 1)
y_pre = np.concatenate([V_ic, G_ic, m_ic])

sol_pre, _ = run_ivp(y_pre, T_PRE, ALPHA_A, n_eval=100)
y_star = sol_pre.y[:, -1]
V_star = y_star[:NC]
print(f'  Attractor V range: [{V_star.min():.3f}, {V_star.max():.3f}]')

# ─── Omega: 6x6 patch in left (depolarised) half ─────────────────────────────
OMEGA = np.array([r*N + c for r in range(7, 13) for c in range(2, 8)])
OMEGA_SET = set(OMEGA.tolist())
OMEGA_PAIRS = np.array([k for k,(pi,pj) in enumerate(PAIRS)
                         if pi in OMEGA_SET or pj in OMEGA_SET], dtype=int)
print(f'  Omega: {len(OMEGA)} cells, {len(OMEGA_PAIRS)} touching pairs')

phi_omega = phi_vals = phi(IDENT[OMEGA])
print(f'  phi(m) in Omega: mean={phi_omega.mean():.3f}  (target V+={Vp})')
print(f'  V_star in Omega: mean={V_star[OMEGA].mean():.3f}')

# ─── Apply perturbation ───────────────────────────────────────────────────────
y_pert = y_star.copy()
y_pert[OMEGA] = -y_pert[OMEGA]                  # invert V in Omega
y_pert[OMEGA] = np.clip(y_pert[OMEGA], Vm, Vp)
y_pert[NC + OMEGA_PAIRS] = 0.0                  # zero G in Omega

E0 = np.mean(np.abs(y_pert[OMEGA] - V_star[OMEGA]))
print(f'  Initial error E_Omega = {E0:.3f}')

# ─── Phase 3: two alpha cases ─────────────────────────────────────────────────
print(f'\n=== Case A: alpha={ALPHA_A} (corrects) ===')
solA, t_post = run_ivp(y_pert.copy(), T_POST, ALPHA_A, n_eval=300)
print(f'=== Case B: alpha={ALPHA_B} (fails) ===')
solB, _      = run_ivp(y_pert.copy(), T_POST, ALPHA_B, n_eval=300)

E_A = np.array([np.mean(np.abs(solA.y[OMEGA, k] - V_star[OMEGA])) for k in range(300)])
E_B = np.array([np.mean(np.abs(solB.y[OMEGA, k] - V_star[OMEGA])) for k in range(300)])
print(f'  E_A: {E_A[0]:.3f} → {E_A[-1]:.3f}')
print(f'  E_B: {E_B[0]:.3f} → {E_B[-1]:.3f}')

# ─── Figure ──────────────────────────────────────────────────────────────────
SNAP_T   = [0, 50, 150, 250]
SNAP_IDX = [np.argmin(np.abs(t_post - s)) for s in SNAP_T]
CMAP_V   = 'RdBu_r'

omega_mask = np.zeros((N, N))
for idx in OMEGA:
    r, c = divmod(int(idx), N); omega_mask[r, c] = 1.0

import matplotlib as mpl
mpl.rcParams.update({'font.size': 6.5, 'axes.titlesize': 6.5, 'axes.labelsize': 6.5,
                     'xtick.labelsize': 6, 'ytick.labelsize': 6, 'legend.fontsize': 6})

fig = plt.figure(figsize=(5.6, 3.3), constrained_layout=True)
sub = fig.add_gridspec(3, 1, height_ratios=[1, 1, 0.95])
top = sub[0:2].subgridspec(2, 4, wspace=0.03, hspace=0.05)
axs = [[fig.add_subplot(top[r, c]) for c in range(4)] for r in range(2)]
for r, (sol, lab) in enumerate([(solA, rf'(a) $\alpha={ALPHA_A}$'), (solB, rf'(b) $\alpha={ALPHA_B}$')]):
    for c, (si, st) in enumerate(zip(SNAP_IDX, SNAP_T)):
        ax = axs[r][c]
        V = sol.y[:NC, si].reshape(N, N)
        im = ax.imshow(V, cmap=CMAP_V, vmin=Vm, vmax=Vp, origin='upper', interpolation='nearest')
        ax.contour(omega_mask, levels=[0.5], colors='gold', linewidths=0.8)
        ax.set_xticks([]); ax.set_yticks([])
        if r == 0: ax.set_title(f'$t={st}$', pad=2)
    axs[r][0].set_ylabel(lab, fontweight='bold')
cb = fig.colorbar(im, ax=[a for row in axs for a in row], shrink=0.9, pad=0.01, aspect=25); cb.set_label(r'$V_i$'); cb.ax.tick_params(labelsize=5.5)
ax_E = fig.add_subplot(sub[2])
ax_E.plot(t_post, E_A, color='#1a6faf', lw=1.6, label=rf'$\alpha={ALPHA_A}$: corrects')
ax_E.plot(t_post, E_B, color='#cc2222', lw=1.6, ls='--', label=rf'$\alpha={ALPHA_B}$: trapped')
ax_E.set_xlabel('time since perturbation')
ax_E.set_ylabel(r'$E_\Omega(t)$')
ax_E.legend(loc='center right', framealpha=0.9)
ax_E.set_xlim(0, T_POST); ax_E.set_ylim(bottom=0)
ax_E.spines['top'].set_visible(False); ax_E.spines['right'].set_visible(False)
t_half = t_post[np.argmax(E_A < 0.1)]
print(f'  E_A first below 0.1 at t = {t_half:.1f}')

outpath = '../figs/fig_2d_errorcorr.pdf'
fig.savefig(outpath, dpi=180, bbox_inches='tight')
plt.close(fig)
print(f'Saved: {outpath}')
print('Done.')
