"""Tabulate reference solution curves, resampled uniformly in arclength (scaled metric of the charts)."""
import sys; sys.path.insert(0, '.')
import numpy as np
from foldcharts import reference as R

def arclen(V, L, w):
    """Cumulative arclength of the curve (V[n,G] with quadrature weights w, L[n])."""
    d = np.sqrt((np.diff(V, axis=0) ** 2 * w).sum(1) + np.diff(L) ** 2)
    return np.concatenate([[0], np.cumsum(d)])

def trap_w(x):
    w = np.zeros_like(x); w[1:] += np.diff(x) / 2; w[:-1] += np.diff(x) / 2
    return w

def resample(s, s_new, *arrs):
    out = []
    for a in arrs:
        a = np.asarray(a, float)
        out.append(np.interp(s_new, s, a) if a.ndim == 1 else np.stack([np.interp(s_new, s, a[:, j]) for j in range(a.shape[1])], 1))
    return out

def bratu1d(S=6.0, n=1500):
    x = np.linspace(0, 1, 101); th = np.linspace(1e-4, 14, 40000)
    U = R.bratu1d_u(th, x); L = R.bratu1d_lam(th)
    s = arclen(U, L, trap_w(x)); assert s[-1] > S
    sn = np.linspace(0.05 * S, 0.95 * S, n)
    thn, = resample(s, sn, th)
    U = R.bratu1d_u(thn, x); L = R.bratu1d_lam(thn)
    ok = np.ones(len(x), bool); ok[[0, -1]] = False
    np.savez("data/ref_bratu1d.npz", x=x, U=U, theta=L[:, None], s=sn, S=S, branch=(thn > R.BRATU1D_THETA_FOLD).astype(int),
             qoi=U.max(1)[:, None], sensor_ok=ok, u_scale=1.0, theta_scale=np.array([1.0]), coord=thn)
    print("bratu1d: s range", sn[[0, -1]], "theta range", thn[[0, -1]], "lam end", L[-1], "s at fold", np.interp(R.BRATU1D_THETA_FOLD, thn, sn))

def jh(n=1000, h0_max=22.0, amp_max=3.0):
    x = np.linspace(-1, 1, 101)
    c = R.jh_curves(x, h0_max=h0_max, amp_max=amp_max, n_sym=1100, n_asym=601)
    sy = c["sym"]
    V = np.vstack([np.zeros((1, len(x))), sy["h"] / 10]); L = np.concatenate([[0], sy["R"] / 10])
    s = arclen(V, L, trap_w(x)); S = float(np.floor(s[-1] * 10) / 10)
    sn = np.linspace(0.05 * S, 0.95 * S, n)
    H, Rr, sh = resample(s, sn, np.vstack([np.zeros((1, len(x))), sy["h"]]), np.concatenate([[0], sy["R"]]),
                         np.vstack([[0, 0], sy["shear"]]))
    br_s = (sh[:, 0] < 0).astype(int)
    br_s[np.arange(n) > Rr.argmax()] = 4      # symmetric rows beyond the fold of the symmetric branch are their own branch
    a = c["asym"]; an = np.linspace(amp_max / (n // 2), amp_max, n // 2)
    Ha, Ra, sha = resample(a["coord"], an, a["h"], a["R"], a["shear"])
    Hm = Ha[:, ::-1]; shm = sha[:, ::-1]
    U = np.vstack([H, Ha, Hm]); th = np.concatenate([Rr, Ra, Ra]); q = np.vstack([sh, sha, shm])
    br = np.concatenate([br_s, np.full(len(an), 2), np.full(len(an), 3)])
    coord = np.concatenate([sn, an, -an]); chart = np.concatenate([np.zeros(n, int), np.ones(2 * len(an), int)])
    ok = np.ones(len(x), bool); ok[[0, -1]] = False
    np.savez("data/ref_jh.npz", x=x, U=U, theta=th[:, None], s=coord, S=S, amp_max=amp_max, chart=chart, branch=br, qoi=q,
             sensor_ok=ok, u_scale=10.0, theta_scale=np.array([10.0]), pitchfork_R=c["pitchfork"]["R"], fold_R=sy["R"].max())
    print("jh: S", S, "sym R max", sy["R"].max(), "pitchfork", c["pitchfork"], "rows", U.shape)

def gelfand(n_eps=19, n=400, A_max=16.0):
    x = np.linspace(0, 1, 101); w = trap_w(x)
    eps_grid = np.linspace(0.21, 0.30, n_eps); A = np.concatenate([[1e-3], np.linspace(0.02, A_max, 500)])
    curves = []; Smin = 1e9
    for eps in eps_grid:
        L = np.array([R.gelfand_lam(a, eps) for a in A])
        U = np.stack([R.gelfand_u(a, eps, l, x) for a, l in zip(A, L)])
        s = arclen(U / 5, L / 5, w); curves.append((U, L, s)); Smin = min(Smin, s[-1])
        print("gelfand eps %.3f: S %.3f lam range %.3f %.3f" % (eps, s[-1], L.min(), L.max()), flush=True)
    S = float(np.floor(Smin * 10) / 10); sn = np.linspace(0.05 * S, 0.95 * S, n)
    Us, Ts, Br, Ss = [], [], [], []
    for eps, (U, L, s) in zip(eps_grid, curves):
        Un, Ln = resample(s, sn, U, L)
        d = np.sign(np.diff(Ln)); turns = np.concatenate([[0], np.cumsum(d[1:] != d[:-1]), [0]]); turns[-1] = turns[-2]
        Us.append(Un); Ts.append(np.stack([Ln, np.full(n, eps)], 1)); Br.append(turns); Ss.append(sn)
    U = np.vstack(Us); ok = np.ones(len(x), bool); ok[[0, -1]] = False
    np.savez("data/ref_gelfand.npz", x=x, U=U, theta=np.vstack(Ts), s=np.concatenate(Ss), S=S, branch=np.concatenate(Br),
             qoi=U.max(1)[:, None], sensor_ok=ok, u_scale=5.0, theta_scale=np.array([5.0, 0.09]), eps_grid=eps_grid)
    print("gelfand: S", S, "rows", U.shape, "branch counts", np.bincount(np.concatenate(Br)))

def bratu2d(n=1500, nfd=128, g=33):
    b = R.Bratu2DFD(nfd); c = b.continuation(ds=0.02, nsteps=2000, umax_stop=3.3)
    L = np.array([l for l, _ in c]); Ugrid = np.stack([u for _, u in c])
    d = np.sqrt(b.h**2 * (np.diff(Ugrid, axis=0) ** 2).sum(1) + np.diff(L) ** 2); s = np.concatenate([[0], np.cumsum(d)])
    S = float(np.floor(s[-1] * 10) / 10); sn = np.linspace(0.05 * S, 0.95 * S, n)
    gx = np.linspace(0, 1, g); P = np.stack(np.meshgrid(gx, gx, indexing="ij"), -1).reshape(-1, 2)
    Uc = np.stack([b.interp(u, P) for u in Ugrid])           # coarse table on continuation steps
    U, Ln = resample(s, sn, Uc, L)
    k = L.argmax(); a, bq, cq = np.polyfit(s[k - 2:k + 3], L[k - 2:k + 3], 2); s_fold = -bq / (2 * a)
    ok = ((P[:, 0] > 0) & (P[:, 0] < 1) & (P[:, 1] > 0) & (P[:, 1] < 1))
    np.savez("data/ref_bratu2d.npz", x=P, U=U, theta=Ln[:, None], s=sn, S=S, branch=(sn > s_fold).astype(int), qoi=U.max(1)[:, None],
             sensor_ok=ok, u_scale=1.0, theta_scale=np.array([1.0]), fold_lam=cq - bq**2 / (4 * a), s_fold=s_fold)
    print("bratu2d: S", S, "fold lam", cq - bq**2 / (4 * a), "s_fold", s_fold, "steps", len(c), "lam end", L[-1], "umax end", Ugrid[-1].max())

def bratu2d_rescale(lam_scale=5.0, n=1500):
    """Re-tabulate the 2D reference uniformly in the scaled arclength (lambda divided by lam_scale), from the
    table produced by bratu2d(). State norms use trapezoid weights on the 33x33 table grid."""
    r = dict(np.load("data/ref_bratu2d.npz")); g = int(np.sqrt(r["U"].shape[1])); w1 = trap_w(np.linspace(0, 1, g)); w = np.outer(w1, w1).ravel()
    s = arclen(r["U"], r["theta"][:, 0] / lam_scale, w); s = s + r["U"][0].std() * 0  # starts at the first tabulated row
    s0 = np.sqrt((r["U"][0] ** 2 * w).sum() + (r["theta"][0, 0] / lam_scale) ** 2); s = s + s0   # distance of first row from the anchor
    S = float(np.floor(s[-1] * 10) / 10); sn = np.linspace(max(0.05 * S, s[0]), min(0.95 * S, s[-1]), n)
    U, L, old = resample(s, sn, r["U"], r["theta"][:, 0], r["s"])
    np.savez("data/ref_bratu2d.npz", x=r["x"], U=U, theta=L[:, None], s=sn, S=S, branch=(old > float(r["s_fold"])).astype(int), qoi=U.max(1)[:, None],
             sensor_ok=r["sensor_ok"], u_scale=1.0, theta_scale=np.array([lam_scale]), fold_lam=r["fold_lam"], s_fold=float(np.interp(float(r["s_fold"]), old, sn)), lam_scale=lam_scale)
    print("bratu2d rescaled: S", S, "s range", sn[[0, -1]], "s_fold", float(np.interp(float(r["s_fold"]), old, sn)), "lam end", L[-1])

if __name__ == "__main__":
    {"bratu1d": bratu1d, "jh": jh, "gelfand": gelfand, "bratu2d": bratu2d, "bratu2d_rescale": bratu2d_rescale}[sys.argv[1]]()
