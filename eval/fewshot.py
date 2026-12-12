"""DRAFT evaluation for few-shot parameter inference. Not frozen yet: Brandon installs it in the frozen
evaluation directory and freezes it before any number is called final.  Pure NumPy on tabulated families.

A *reference* file (classical solver) holds: U[n,G], theta[n,p] (PDE parameters), branch[n], qoi[n,q],
sensor_ok[G], u_scale, theta_scale[p].  A *table* (any surrogate that represents a family of solutions) holds
U[m,G], theta[m,p], logprior[m], qoi[m,q].  A *task* is a reference row, K sensor indices into the grid and
standard-normal noise draws.  Point-estimate methods return (U_hat[G], theta_hat[p], qoi_hat[q]) per task.
"""
import numpy as np


def make_tasks(ref, n_tasks, K, seed, row_weights=None):
    rng = np.random.default_rng(seed)
    n, G = ref["U"].shape
    p = None if row_weights is None else row_weights / row_weights.sum()
    idx = rng.choice(n, size=n_tasks, p=p)
    interior = np.where(ref["sensor_ok"])[0]
    sens = np.stack([rng.choice(interior, size=K, replace=False) for _ in range(n_tasks)])
    noise = rng.standard_normal((n_tasks, K))
    return dict(idx=idx, sens=sens, noise=noise)


def observations(ref, tasks, sigma):
    U = ref["U"][tasks["idx"]]
    return np.take_along_axis(U, tasks["sens"], 1) + sigma * tasks["noise"]


def _dist2(Ua, ta, Ub, tb, u_scale, t_scale, chunk=64):
    """Squared distance between rows of (Ua,ta) and (Ub,tb): mean-square in u plus scaled parameter distance."""
    out = np.empty((Ua.shape[0], Ub.shape[0]))
    for i in range(0, Ua.shape[0], chunk):
        du = ((Ua[i:i + chunk, None, :] - Ub[None]) ** 2).mean(-1) / u_scale**2
        dt = (((ta[i:i + chunk, None, :] - tb[None]) / t_scale) ** 2).sum(-1)
        out[i:i + chunk] = du + dt
    return out


def nearest_ref(ref, U, theta):
    d = _dist2(U, theta, ref["U"], ref["theta"], float(ref["u_scale"]), ref["theta_scale"])
    j = d.argmin(1)
    return j, np.sqrt(d[np.arange(len(j)), j])


def eval_table(ref, table, tasks, sigma, level=0.9):
    """Grid posterior over table rows. Returns dict of per-task metric arrays."""
    y = observations(ref, tasks, sigma)
    row_ref, _ = nearest_ref(ref, table["U"], table["theta"])
    row_branch = ref["branch"][row_ref]
    n = len(tasks["idx"]); P = ref["theta"].shape[1]
    out = {k: np.empty(n) for k in ["u_rel", "p_branch", "branch_map_ok", "covered", "qoi_abs"]}
    out["theta_abs_map"] = np.empty((n, P)); out["theta_abs_post"] = np.empty((n, P))
    for t in range(n):
        i = tasks["idx"][t]
        pred = table["U"][:, tasks["sens"][t]]
        logw = table["logprior"] - ((pred - y[t]) ** 2).sum(1) / (2 * sigma**2)
        w = np.exp(logw - logw.max()); w /= w.sum()
        m = w.argmax()
        tt = ref["theta"][i]
        out["theta_abs_map"][t] = np.abs(table["theta"][m] - tt)
        out["theta_abs_post"][t] = (w[:, None] * np.abs(table["theta"] - tt)).sum(0)
        out["u_rel"][t] = np.sqrt(((table["U"][m] - ref["U"][i]) ** 2).mean() / (ref["U"][i] ** 2).mean())
        out["p_branch"][t] = w[row_branch == ref["branch"][i]].sum()
        out["branch_map_ok"][t] = float(row_branch[m] == ref["branch"][i])
        out["qoi_abs"][t] = np.abs(table["qoi"][m] - ref["qoi"][i]).max()
        # highest-posterior-density set of rows at the given level; truth row = nearest table row to the truth
        d = _dist2(ref["U"][i:i + 1], ref["theta"][i:i + 1], table["U"], table["theta"],
                   float(ref["u_scale"]), ref["theta_scale"])[0]
        order = np.argsort(-w); cum = np.cumsum(w[order])
        inside = order[: np.searchsorted(cum, level) + 1]
        out["covered"][t] = float(d.argmin() in inside)
    return out


def eval_points(ref, tasks, U_hat, theta_hat, qoi_hat):
    """Metrics for point-estimate methods (one reconstruction per task)."""
    i = tasks["idx"]
    j, _ = nearest_ref(ref, U_hat, theta_hat)
    return dict(
        theta_abs_map=np.abs(theta_hat - ref["theta"][i]),
        u_rel=np.sqrt(((U_hat - ref["U"][i]) ** 2).mean(1) / (ref["U"][i] ** 2).mean(1)),
        branch_map_ok=(ref["branch"][j] == ref["branch"][i]).astype(float),
        qoi_abs=np.abs(qoi_hat - ref["qoi"][i]).max(1),
    )


def summarize(m):
    out = {}
    f = lambda a: dict(mean=float(a.mean()), median=float(np.median(a)), q90=float(np.quantile(a, 0.9)))
    for k, v in m.items():
        v = np.asarray(v, float)
        out[k] = f(v) if v.ndim == 1 else [f(v[:, c]) for c in range(v.shape[1])]
    return out


def curve_distance(ref, table):
    """Directed distances between a surrogate table and the reference curve (both directions)."""
    d = _dist2(table["U"], table["theta"], ref["U"], ref["theta"], float(ref["u_scale"]), ref["theta_scale"])
    return dict(table_to_ref=np.sqrt(d.min(1)), ref_to_table=np.sqrt(d.min(0)))
