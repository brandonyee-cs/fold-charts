"""Baseline: pseudo-arclength continuation with one small network per step (in the manner of Shahab and Susanto),
for Bratu 1D. Each step warm-starts from the previous network and minimises the residual plus the squared
pseudo-arclength constraint with L-BFGS. Produces a table of (u, lambda) pairs uniform in arclength."""
import os as _os; OUTROOT = _os.environ.get("FOLD_OUT", "out")
import sys, os, json, time; sys.path.insert(0, '.')
import numpy as np, jax, jax.numpy as jnp
from jax.flatten_util import ravel_pytree
from foldcharts import core
jax.config.update("jax_enable_x64", True)
prob = core.Bratu1D(); ref = dict(np.load("data/ref_bratu1d.npz")); S = float(ref["S"]); x = jnp.array(ref["x"])
xq, wq = core.gauss(24, 0.0, 1.0); DS = 0.02; NSTEP = int(round(S / DS))
p0 = {"u": core.mlp_init(jax.random.PRNGKey(0), [1, 24, 24, 1]), "lam": jnp.array(0.0)}
p0["u"][-1] = (p0["u"][-1][0] * 0.0, p0["u"][-1][1])       # start at the trivial solution u = 0, lambda = 0
x0, unravel = ravel_pytree(p0)
def u(p, xx): return xx * (1 - xx) * core.mlp(p["u"], jnp.array([2 * xx - 1]))[0]
def state(p): return jax.vmap(lambda xx: u(p, xx))(xq)
def resid(xv, Uk, lk, tU, tl):
    p = unravel(xv); U = state(p)
    r = jax.vmap(lambda xx: jax.grad(jax.grad(u, 1), 1)(p, xx))(xq) + p["lam"] * jnp.exp(U)
    con = jnp.sum(wq * (U - Uk) * tU) + (p["lam"] - lk) * tl - DS
    return jnp.concatenate([jnp.sqrt(wq) * r, jnp.array([con])])
rj = jax.jit(lambda xv, *a: (resid(xv, *a), jax.jacfwd(resid)(xv, *a)))
rf = jax.jit(resid)
table_u = jax.jit(lambda xv: jax.vmap(lambda xx: u(unravel(xv), xx))(x))
def lm_step(xv, a, iters=60):
    """Levenberg-Marquardt on the residual vector (PDE residual at the quadrature points and the arclength
    constraint). There are fewer residuals than weights, so the step is computed in the dual form
    dx = -J^T (J J^T + mu I)^{-1} r."""
    mu = 1e-3; r, J = rj(xv, *a); r = np.array(r); J = np.array(J); cost = float(r @ r)
    for _ in range(iters):
        dx = -J.T @ np.linalg.solve(J @ J.T + mu * np.eye(J.shape[0]), r)
        rn = np.array(rf(xv + dx, *a)); cn = float(rn @ rn)
        if cn < cost:
            xv = xv + dx; r, J = rj(xv, *a); r = np.array(r); J = np.array(J); cost = cn; mu = max(mu / 3, 1e-10)
            if cost < 1e-22: break
        else:
            mu *= 4
    return xv, cost
xv = np.array(x0); Uk = np.zeros(24); lk = 0.0; tU = np.zeros(24); tl = 1.0
rows_U, rows_l, rows_s, resid_hist = [], [], [], []; t0 = time.time()
for k in range(NSTEP):
    a = (jnp.array(Uk), lk, jnp.array(tU), tl)
    xv, cost = lm_step(xv, a)
    Un = np.array(state(unravel(jnp.array(xv)))); ln = float(unravel(jnp.array(xv))["lam"])
    dU, dl = Un - Uk, ln - lk; n = np.sqrt((np.array(wq) * dU**2).sum() + dl**2); tU, tl = dU / n, dl / n
    Uk, lk = Un, ln
    rows_U.append(np.array(table_u(jnp.array(xv)))); rows_l.append(ln); rows_s.append((k + 1) * DS); resid_hist.append(cost)
    if k % 25 == 0: print("step", k, "lam", ln, "umax", rows_U[-1].max(), "cost", cost, "arc step", n, time.time() - t0, flush=True)
resid = resid_hist
U = np.array(rows_U); L = np.array(rows_l); s = np.array(rows_s); m = (s >= 0.05 * S) & (s <= 0.95 * S)
out = f"{OUTROOT}/bratu1d"; os.makedirs(out, exist_ok=True)
np.savez(f"{out}/table_ncont_s0.npz", U=U[m], theta=L[m][:, None], logprior=np.zeros(m.sum()), qoi=U[m].max(1)[:, None], s=s[m])
json.dump(dict(seconds=time.time() - t0, steps=NSTEP, ds=DS, max_residual=max(resid), lam_max=float(L.max())), open(f"{out}/ncont_s0_log.json", "w"))
print("neural continuation done", time.time() - t0, "lam max", L.max(), "max residual", max(resid))
