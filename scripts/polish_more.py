"""Continue the L-BFGS stage of the Bratu 1D chart (seed 0) to see how far the fold-region error falls with budget."""
import os as _os; OUTROOT = _os.environ.get("FOLD_OUT", "out")
import sys, pickle, json; sys.path.insert(0, '.')
import numpy as np, jax, jax.numpy as jnp
from foldcharts import core
n = int(sys.argv[1]); prob = core.Bratu1D(); ref = dict(np.load("data/ref_bratu1d.npz")); S = float(ref["S"]); x = jnp.array(ref["x"])
p = jax.tree_util.tree_map(jnp.array, pickle.load(open(OUTROOT + "/bratu1d/chart_s0.pkl", "rb")))
fns = core.make_chart(prob, S)
p, h = core.lbfgs_polish(core.chart_resid_fn(prob, S, fns), p, maxiter=n, log="polish")
v, lam, c = fns; e = jnp.zeros((0,)); sg = jnp.linspace(0.05 * S, 0.95 * S, 600)
U = np.array(jax.vmap(lambda s: jax.vmap(lambda xx: v(p, xx, s, e))(x))(sg)); L = np.array(jax.vmap(lambda s: lam(p, s, e))(sg))
np.savez(OUTROOT + "/theory/chart_longpolish_table.npz", U=U, theta=L[:, None], extra_iters=n, final_loss=h[-1][1])
print("done", h)
