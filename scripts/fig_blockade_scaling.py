"""
fig_blockade_scaling.py
=======================
Scaling of the blockade duration threshold (results of sim_blockade_scaling.py and sim_blockade_gmax.py).
  (A) fraction of patterns recovered after release versus D/T_G for T_G = 25, 50, 100 (tau_G varied; patterns
      that recover at D = 0).
  (B) threshold D* (midpoint between the last recovering and the first persisting D, mean over six patterns,
      range as bars) versus the stored conductance G0 on the edges of the block, varied through G_max, with the
      fit D* = a ln(G0/G_c).
  Theory (blockade_theory_predict.py): dotted lines in (A) and open markers in (B), the root of
  G0 exp(-D/T_G) = g_c(phi(D)) with g_c the critical conductance of the reduced chain.
"""
import os, json
import numpy as np
import matplotlib as _mpl; _mpl.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42})  # embeddable TrueType fonts
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
matplotlib.rcParams.update({'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6, 'ytick.labelsize': 6, 'legend.fontsize': 6})
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6), constrained_layout=True)

R = [json.loads(l) for l in open(os.path.join(HERE, 'blockade_scaling_results.jsonl'))]
R = [r for r in R if not r.get('skipped')]
for tau, c in ((2.5, '#7fb3d5'), (5.0, '#1f5fa8'), (10.0, '#0b2545')):
    rr = [r for r in R if r['tau_G'] == tau]
    base = {r['seed'] for r in rr if r['x'] == 0 and r['outcome'] == 'recovered'}
    xs = sorted({r['x'] for r in rr})
    fr = [np.mean([r['outcome'] == 'recovered' for r in rr if r['x'] == x and r['seed'] in base]) for x in xs]
    ax[0].plot(xs, fr, 'o-', ms=3, lw=1.1, color=c, label=rf'$T_G={tau/0.1:.0f}$ ({len(base)} patterns)')
TH = json.load(open(os.path.join(HERE, 'blockade_theory_results.json')))
for tau, c in ((2.5, '#7fb3d5'), (5.0, '#1f5fa8'), (10.0, '#0b2545')):
    ax[0].axvline(TH['TG'][str(tau / 0.1)] / (tau / 0.1), color=c, ls=':', lw=1.0)
ax[0].set_xlabel(r'blockade duration $D/T_G$'); ax[0].set_ylabel('fraction of patterns recovered')
ax[0].set_ylim(-0.05, 1.05); ax[0].legend(frameon=False, loc='lower left'); ax[0].set_title('(A) duration in units of $T_G$', fontsize=7)

Q = [json.loads(l) for l in open(os.path.join(HERE, 'blockade_gmax_results.jsonl'))]
G0s, Dm, Dlo, Dhi = [], [], [], []
for g in sorted({r['gmax'] for r in Q}):
    rr = [r for r in Q if r['gmax'] == g]; mids = []
    for s in sorted({r['seed'] for r in rr}):
        q = sorted([r for r in rr if r['seed'] == s], key=lambda r: r['D'])
        lo = max(r['D'] for r in q if r['outcome'] == 'recovered')
        hi = min(r['D'] for r in q if r['outcome'] != 'recovered' and r['D'] > 0)
        mids.append(0.5 * (lo + hi))
    G0s.append(np.mean([r['G0'] for r in rr])); Dm.append(np.mean(mids)); Dlo.append(min(mids)); Dhi.append(max(mids))
G0s, Dm = np.array(G0s), np.array(Dm)
a, b = np.polyfit(np.log(G0s), Dm, 1); Gc = np.exp(-b / a)
ax[1].errorbar(G0s, Dm, yerr=[Dm - np.array(Dlo), np.array(Dhi) - Dm], fmt='o', ms=3.5, color='#1f5fa8', capsize=2, lw=0.9)
gg = np.linspace(1.2, 17, 200); ax[1].plot(gg, a * np.log(gg / Gc), color='0.4', lw=1, ls='--',
                                          label=rf'$D^*={a:.1f}\,\ln(G_0/{Gc:.2f})$')
thG = sorted((float(k), v) for k, v in TH['gmax'].items())
ax[1].plot([g for g, _ in thG], [v for _, v in thG], 'o', mfc='none', mec='#c0392b', ms=5, mew=0.9, label='saddle-node criterion')
ax[1].set_xscale('log'); ax[1].set_xticks([1.5, 2, 3, 4, 6, 10, 15]); ax[1].set_xticklabels(['1.5', '2', '3', '4', '6', '10', '15']); ax[1].minorticks_off(); ax[1].set_xlabel(r'stored conductance $G_0$ on the block edges'); ax[1].set_ylabel(r'threshold $D^*$')
ax[1].legend(frameon=False, loc='upper left'); ax[1].set_title(r'(B) threshold versus stored conductance ($T_G=50$)', fontsize=7)
out = os.path.join(HERE, '..', 'figs', 'fig_blockade_scaling.pdf')
fig.savefig(out, dpi=200, bbox_inches='tight'); print('saved', out, 'fit a=%.1f Gc=%.2f' % (a, Gc))
