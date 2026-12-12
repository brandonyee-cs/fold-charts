"""Error of parameter-input surrogates near the Bratu fold (exhibit for the single-valued-surrogate proposition).
Trains a supervised surrogate u(x, lam) on exact solutions of one labelled branch and compares, as a function of
the distance to the fold, with the physics-only parameter-input PINN and with the chart."""
import os as _os; OUTROOT = _os.environ.get("FOLD_OUT", "out")
import sys, os, json; sys.path.insert(0, '.')
import numpy as np, jax, jax.numpy as jnp, optax
from scipy.optimize import brentq
from foldcharts import core, reference as R

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
LS = R.BRATU1D_LAM_FOLD; TF = R.BRATU1D_THETA_FOLD
lo, hi = 0.5, LS
x = np.linspace(0, 1, 101)

def theta_of(lam, branch):
    if lam >= LS: return TF
    return brentq(lambda t: R.bratu1d_lam(t) - lam, 1e-6, TF) if branch == 0 else brentq(lambda t: R.bratu1d_lam(t) - lam, TF, 14.0)

def exact(lams, branch):
    return np.stack([R.bratu1d_u(theta_of(l, branch), x) for l in lams])

def train_supervised(branch, nit=20000, nlam=512):
    lam_tr = np.linspace(lo, hi, nlam); U = jnp.array(exact(lam_tr, branch)); lt = jnp.array(lam_tr); xj = jnp.array(x)
    ln = lambda l: 2 * (l - lo) / (hi - lo) - 1
    def u(p, xx, l): return xx * (1 - xx) * core.mlp(p, jnp.array([2 * xx - 1, ln(l)]))[0]
    pred = lambda p: jax.vmap(lambda l: jax.vmap(lambda xx: u(p, xx, l))(xj))(lt)
    resid = lambda p: (pred(p) - U).ravel() / np.sqrt(U.size)
    p = core.mlp_init(jax.random.PRNGKey(seed + 10 * branch), [2, 32, 32, 32, 1])
    opt = optax.adam(optax.exponential_decay(2e-3, nit // 8, 0.6)); st = opt.init(p)
    @jax.jit
    def step(p, st):
        l, g = jax.value_and_grad(lambda q: jnp.sum(resid(q) ** 2))(p)
        up, st = opt.update(g, st); return optax.apply_updates(p, up), st, l
    for it in range(nit):
        p, st, l = step(p, st)
    p, h = core.lbfgs_polish(resid, p, maxiter=10000, log=f"sup{branch}")
    return p, u, float(h[-1][1])

ts = np.logspace(-5, np.log10(LS - lo), 60); lam_te = LS - ts
os.makedirs(OUTROOT + "/theory", exist_ok=True)
out = {"t": ts.tolist(), "lam_fold": LS}
for b in (0, 1):
    p, u, mse = train_supervised(b)
    P = np.array(jax.vmap(lambda l: jax.vmap(lambda xx: u(p, xx, l))(jnp.array(x)))(jnp.array(lam_te)))
    out[f"sup{b}_err"] = np.sqrt(((P - exact(lam_te, b)) ** 2).mean(1)).tolist(); out[f"sup{b}_train_mse"] = mse
    lg = np.linspace(lo, hi, 600)      # table of this branch surrogate on a uniform parameter grid
    Tb = np.array(jax.vmap(lambda l: jax.vmap(lambda xx: u(p, xx, l))(jnp.array(x)))(jnp.array(lg)))
    np.savez(f"{OUTROOT}/theory/sup{b}_table.npz", U=Tb, theta=lg[:, None])
    P0 = np.array(jax.vmap(lambda xx: u(p, xx, LS))(jnp.array(x)))
    out[f"sup{b}_err_at_fold"] = float(np.sqrt(((P0 - R.bratu1d_u(TF, x)) ** 2).mean()))
out["half_gap"] = (0.5 * np.sqrt(((exact(lam_te, 1) - exact(lam_te, 0)) ** 2).mean(1))).tolist()
# physics-only parameter-input PINN and chart tables (seed 0 products of run_1d.py), if present
def nearest_err(tab, lam_grid_branch):
    res = []
    for b in (0, 1):
        E = exact(lam_te, b); r = []
        for i, l in enumerate(lam_te):
            d = np.sqrt(((tab["U"] - E[i]) ** 2).mean(1) + (tab["theta"][:, 0] - l) ** 2); r.append(float(d.min()))
        res.append(r)
    return res
for m in ("pin", "chart"):
    f = f"{OUTROOT}/bratu1d/table_{m}_s0.npz"
    if os.path.exists(f):
        tab = dict(np.load(f))
        if m == "pin":   # compare at equal lam: interpolate the table in lam
            E0, E1 = exact(lam_te, 0), exact(lam_te, 1)
            P = np.stack([np.interp(lam_te, tab["theta"][:, 0], tab["U"][:, j]) for j in range(len(x))], 1)
            ok = lam_te <= tab["theta"][:, 0].max()
            out["pin_err_lower"] = np.where(ok, np.sqrt(((P - E0) ** 2).mean(1)), np.nan).tolist()
            out["pin_err_upper"] = np.where(ok, np.sqrt(((P - E1) ** 2).mean(1)), np.nan).tolist()
        else:
            r = nearest_err(tab, lam_te); out["chart_dist_lower"], out["chart_dist_upper"] = r
os.makedirs(OUTROOT + "/theory", exist_ok=True)
json.dump(out, open(f"{OUTROOT}/theory/lower_bound_s{seed}.json", "w"), indent=1)
# two-branch regression surrogate as an inference table (requires solver data and branch labels)
t0 = dict(np.load(f"{OUTROOT}/theory/sup0_table.npz")); t1 = dict(np.load(f"{OUTROOT}/theory/sup1_table.npz"))
U2 = np.vstack([t0["U"], t1["U"]]); th2 = np.vstack([t0["theta"], t1["theta"]])
os.makedirs(OUTROOT + "/bratu1d", exist_ok=True)
np.savez(f"{OUTROOT}/bratu1d/table_sup2_s{seed}.npz", U=U2, theta=th2, logprior=np.zeros(len(U2)), qoi=U2.max(1)[:, None])
print("done; supervised train mse", out["sup0_train_mse"], out["sup1_train_mse"])
