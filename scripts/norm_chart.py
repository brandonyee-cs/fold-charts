"""Baseline: chart with a functional gauge in place of the arclength gauge (the L2 norm of the state is the
coordinate), for Bratu 1D. Same network, budget and schedule as the arclength chart. Usage: norm_chart.py [seed]"""
import os as _os; OUTROOT = _os.environ.get("FOLD_OUT", "out")
import sys, os, json, pickle, time; sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
import numpy as np, jax, jax.numpy as jnp
from foldcharts import core
from make_reference import trap_w
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
prob = core.Bratu1D(); ref = dict(np.load("data/ref_bratu1d.npz")); x = jnp.array(ref["x"]); w = trap_w(ref["x"])
nrm = np.sqrt((ref["U"] ** 2 * w).sum(1)); T_lo, T_hi = float(nrm.min()), float(nrm.max())    # norm range of the task curve
out = f"{OUTROOT}/bratu1d"; os.makedirs(out, exist_ok=True); t0 = time.time()
p, fns, h = core.train_chart(prob, T_hi, seed=seed, nit=6000, gauge="norm", log="adam")
p, h2 = core.lbfgs_polish(core.chart_resid_fn(prob, T_hi, fns, gauge="norm"), p, maxiter=10000, log="polish")
v, lam, c = fns; e = jnp.zeros((0,)); sg = jnp.linspace(T_lo, T_hi, 600)
U = np.array(jax.vmap(lambda s: jax.vmap(lambda xx: v(p, xx, s, e))(x))(sg)); L = np.array(jax.vmap(lambda s: lam(p, s, e))(sg))
# prior uniform in arclength: weight each row by the arclength it represents
d = np.sqrt((np.diff(U, axis=0) ** 2 * w).sum(1) + np.diff(L) ** 2); wt = np.concatenate([[d[0]], (d[1:] + d[:-1]) / 2, [d[-1]]])
np.savez(f"{out}/table_nchart_s{seed}.npz", U=U, theta=L[:, None], logprior=np.log(wt), qoi=U.max(1)[:, None], s=np.array(sg))
json.dump(dict(adam_hist=h, polish=h2, seconds=time.time() - t0), open(f"{out}/nchart_s{seed}_log.json", "w"))
print("norm chart done", time.time() - t0, "lam max", L.max())
