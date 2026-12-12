"""Ablation: Bratu 1D chart trained without the extension schedule (curriculum=0), same budget otherwise."""
import os as _os; OUTROOT = _os.environ.get("FOLD_OUT", "out")
import sys, json, os; sys.path.insert(0, '.')
import numpy as np, jax, jax.numpy as jnp
from foldcharts import core
sys.path.insert(0, 'scripts')
seed = int(sys.argv[1]); prob = core.Bratu1D()
ref = dict(np.load("data/ref_bratu1d.npz")); S = float(ref["S"]); x = jnp.array(ref["x"])
p, fns, h = core.train_chart(prob, S, seed=seed, nit=6000, curriculum=0.0, log="adam")
p, h2 = core.lbfgs_polish(core.chart_resid_fn(prob, S, fns), p, maxiter=10000, log="polish")
v, lam, c = fns; e = jnp.zeros((0,)); sg = jnp.linspace(0.05 * S, 0.95 * S, 600)
U = np.array(jax.vmap(lambda s: jax.vmap(lambda xx: v(p, xx, s, e))(x))(sg)); L = np.array(jax.vmap(lambda s: lam(p, s, e))(sg))
d = np.sqrt(((U[:, None, :] - ref["U"][None]) ** 2).mean(-1) + (L[:, None] - ref["theta"][None, :, 0]) ** 2)
out = dict(seed=seed, table_to_ref_max=float(d.min(1).max()), ref_to_table_max=float(d.min(0).max()), lam_max=float(L.max()),
           umax_end=float(U[-1].max()), final_loss=h2[-1][1])
os.makedirs(OUTROOT + "/ablation", exist_ok=True); json.dump(out, open(f"{OUTROOT}/ablation/nocurriculum_s{seed}.json", "w")); print(out)
np.savez(f"{OUTROOT}/ablation/nocurriculum_table_s{seed}.npz", U=U, theta=L[:, None])
