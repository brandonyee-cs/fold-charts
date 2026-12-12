"""Companion to lower_bound.py: the same regression on exact Bratu solutions, with the arclength coordinate as input
and (u, lambda) as outputs. Isolates the effect of the parametrisation from the effect of physics-only training."""
import os as _os; OUTROOT = _os.environ.get("FOLD_OUT", "out")
import sys, json; sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
import numpy as np, jax, jax.numpy as jnp, optax
from scipy.optimize import brentq
from foldcharts import core, reference as R
from make_reference import arclen, trap_w

LS = R.BRATU1D_LAM_FOLD; TF = R.BRATU1D_THETA_FOLD; x = np.linspace(0, 1, 101); S = 6.0
th = np.linspace(1e-4, 14, 40000); s = arclen(R.bratu1d_u(th, x), R.bratu1d_lam(th), trap_w(x))
s_tr = np.linspace(0.02, S, 512); th_tr = np.interp(s_tr, s, th)
U = jnp.array(R.bratu1d_u(th_tr, x)); L = jnp.array(R.bratu1d_lam(th_tr)); st = jnp.array(s_tr); xj = jnp.array(x)
def u(p, xx, sv): return xx * (1 - xx) * core.mlp(p["u"], jnp.array([2 * xx - 1, 2 * sv / S - 1]))[0]
def lam(p, sv): return core.mlp(p["l"], jnp.array([2 * sv / S - 1]))[0]
def resid(p):
    pu = jax.vmap(lambda sv: jax.vmap(lambda xx: u(p, xx, sv))(xj))(st); pl = jax.vmap(lambda sv: lam(p, sv))(st)
    return jnp.concatenate([(pu - U).ravel() / np.sqrt(U.size), (pl - L) / np.sqrt(L.size)])
k1, k2 = jax.random.split(jax.random.PRNGKey(0))
p = {"u": core.mlp_init(k1, [2, 32, 32, 32, 1]), "l": core.mlp_init(k2, [1, 24, 24, 1])}
opt = optax.adam(optax.exponential_decay(2e-3, 2500, 0.6)); state = opt.init(p)
@jax.jit
def step(p, state):
    l, g = jax.value_and_grad(lambda q: jnp.sum(resid(q) ** 2))(p)
    up, state = opt.update(g, state); return optax.apply_updates(p, up), state, l
for it in range(20000): p, state, l = step(p, state)
p, h = core.lbfgs_polish(resid, p, maxiter=10000, log="supchart")
sg = jnp.linspace(0.02, S, 3000)
Ut = np.array(jax.vmap(lambda sv: jax.vmap(lambda xx: u(p, xx, sv))(xj))(sg)); Lt = np.array(jax.vmap(lambda sv: lam(p, sv))(sg))
f = OUTROOT + "/theory/lower_bound_s0.json"; d = json.load(open(f)); ts = np.array(d["t"]); out = []
for t in ts:
    tt = brentq(lambda q: R.bratu1d_lam(q) - (LS - t), TF, 14.0); E = R.bratu1d_u(tt, x)
    out.append(float(np.sqrt(((Ut - E) ** 2).mean(1) + (Lt - (LS - t)) ** 2).min()))
np.savez(OUTROOT + "/theory/supchart_table.npz", U=Ut, theta=Lt[:, None]); d["supchart_dist_upper"] = out; d["supchart_train_mse"] = float(h[-1][1]); json.dump(d, open(f, "w"), indent=1)
print("supervised chart: max dist", max(out), "train", h[-1][1])
