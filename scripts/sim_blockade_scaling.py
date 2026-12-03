"""
sim_blockade_scaling.py
=======================
Scaling of the blockade duration threshold with the effective conductance relaxation time T_G = tau_G/lambda_G
(support for Prediction 3). tau_G is varied, tau_G in {2.5, 5, 10} (T_G = 25, 50, 100), which changes the
relaxation time of the stored conductance without changing its steady state; all other parameters are nominal.
For each tau_G the protocol of sim_blockade.py is repeated for a depolarized block driven hyperpolarized, with
blockade durations D = x T_G, x in {0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4, 1.6, 2.0}; the duration
analysis uses the patterns in which the block recovers at D = 0.

Usage: python3 sim_blockade_scaling.py      (about 30 minutes on 4 cores)
"""
import os, sys, json, time, dataclasses
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import minimal_model as mm

TAUS = [2.5, 5.0, 10.0]
XS = [0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4, 1.6, 2.0]
SEEDS = list(range(1, 17))
OUT = os.path.join(HERE, "blockade_scaling_results.jsonl")
_BASE = mm.MinimalParams


def job(args):
    tau, seed, x = args

    @dataclasses.dataclass
    class P(_BASE):
        tau_G: float = tau
    mm.MinimalParams = P
    import sim_blockade as SB
    TG = tau / 0.10
    r = SB.one_run((seed, "V+ to V-", 1, x * TG))
    r.update(tau_G=tau, T_G=TG, x=x)
    return r


if __name__ == "__main__":
    jobs = [(t, s, x) for t in TAUS for s in SEEDS for x in XS]
    t0 = time.time()
    with mp.get_context("fork").Pool(4) as pool, open(OUT, "w") as f:
        for k, r in enumerate(pool.imap_unordered(job, jobs)):
            f.write(json.dumps(r) + "\n"); f.flush()
            if (k + 1) % 50 == 0: print(f"[{time.time()-t0:6.0f}s] {k+1}/{len(jobs)}", flush=True)
    print("results written to", OUT)
