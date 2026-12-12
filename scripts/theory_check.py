"""Monte Carlo check of the estimation rates at a fold and at a regular point (exact 1D Bratu curve)."""
import os as _os; OUTROOT = _os.environ.get("FOLD_OUT", "out")
import sys, json, os; sys.path.insert(0, '.')
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.interpolate import CubicSpline
from foldcharts import reference as R
sys.path.insert(0, 'scripts'); from make_reference import arclen, trap_w

xq = np.linspace(0, 1, 2001); th = np.linspace(1e-4, 14, 60000)
s = arclen(R.bratu1d_u(th, xq), R.bratu1d_lam(th), trap_w(xq))
th_of_s = CubicSpline(s, th)
u = lambda sv, x: R.bratu1d_u(th_of_s(sv), x)
lam = lambda sv: R.bratu1d_lam(th_of_s(sv))
s_fold = float(np.interp(R.BRATU1D_THETA_FOLD, th, s)); s_reg = 2.0
sigma = 0.05; rng = np.random.default_rng(0); reps = 1000
Ks = [10, 30, 100, 300, 1000, 3000, 10000]
h = 1e-4
out = {"sigma": sigma, "reps": reps, "K": Ks, "s_fold": s_fold, "s_reg": s_reg}
for tag, s0 in [("fold", s_fold), ("regular", s_reg)]:
    us = (u(np.array([s0 + h]), xq)[0] - u(np.array([s0 - h]), xq)[0]) / (2 * h)
    I1 = (us**2 * trap_w(xq)).sum() / sigma**2
    l1 = (lam(s0 + h) - lam(s0 - h)) / (2 * h); l2 = (lam(s0 + 1e-3) - 2 * lam(s0) + lam(s0 - 1e-3)) / 1e-6
    rmse = []; grid = np.linspace(0.3, 5.7, 541)
    for K in Ks:
        err = np.empty(reps)
        for r in range(reps):
            x = rng.uniform(0, 1, K); y = u(np.array([s0]), x)[0] + sigma * rng.standard_normal(K)
            f = lambda sv: ((u(np.array([sv]), x)[0] - y) ** 2).sum()
            c = ((u(grid, x) - y) ** 2).sum(1); j = c.argmin()
            res = minimize_scalar(f, bounds=(grid[max(j - 1, 0)], grid[min(j + 1, len(grid) - 1)]), method="bounded", options=dict(xatol=1e-9))
            err[r] = lam(res.x) - lam(s0)
        rmse.append(float(np.sqrt((err**2).mean())))
        print(tag, K, rmse[-1], flush=True)
    pred = [abs(l1) / np.sqrt(K * I1) for K in Ks] if tag == "regular" else [abs(l2) * np.sqrt(3) / (2 * K * I1) for K in Ks]
    out[tag] = dict(rmse=rmse, predicted=[float(p) for p in pred], I1=float(I1), lam1=float(l1), lam2=float(l2))
    os.makedirs(OUTROOT + "/theory", exist_ok=True); json.dump(out, open(OUTROOT + "/theory/scaling.json", "w"), indent=1)
