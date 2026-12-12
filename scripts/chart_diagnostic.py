"""Reference-free diagnostic of a chart table: along consecutive rows (uniform in the chart coordinate), the ratio
of the distance moved to the coordinate step (unit speed means ratio 1) and the cosine between successive steps
(a reversal of direction gives a cosine near -1). Uses only the chart's own table."""
import os as _os; OUTROOT = _os.environ.get("FOLD_OUT", "out")
import sys, json, glob; sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
import numpy as np
from make_reference import trap_w

def fd_residual(U, lam, x, kind, alpha=0.1):
    """Largest root-mean-square equation residual over the rows of a table, by second-order finite differences on the
    stored profiles (interior points): u'' + lam e^u for Bratu 1D; for Jeffery-Hamel the departure of
    h'' + 4 a^2 h + h^2 from its mean over eta (the unknown constant c)."""
    dx = x[1] - x[0]; d2 = (U[:, 2:] - 2 * U[:, 1:-1] + U[:, :-2]) / dx**2
    if kind == "bratu":
        r = d2 + lam[:, None] * np.exp(U[:, 1:-1])
    else:
        g = d2 + 4 * alpha**2 * U[:, 1:-1] + U[:, 1:-1] ** 2; r = g - g.mean(1, keepdims=True)
    return float(np.sqrt((r**2).mean(1)).max())


def diag(U, lam, s, w, u_scale, lam_scale):
    dU = np.diff(U, axis=0) / u_scale; dl = np.diff(lam) / lam_scale; ds = np.diff(s)
    step = np.sqrt((dU**2 * w).sum(1) + dl**2); ratio = step / np.abs(ds)
    cos = ((dU[1:] * dU[:-1] * w).sum(1) + dl[1:] * dl[:-1]) / (step[1:] * step[:-1])
    return dict(speed_min=float(ratio.min()), speed_max=float(ratio.max()), cos_min=float(cos.min()))

out = {}
ref = dict(np.load("data/ref_bratu1d.npz")); w = trap_w(ref["x"]); S = float(ref["S"]); sg = np.linspace(0.05 * S, 0.95 * S, 600)
for f in sorted(glob.glob(f"{OUTROOT}/bratu1d/table_chart_s*.npz")):
    t = np.load(f); out["bratu1d chart " + f[-6:-4]] = diag(t["U"], t["theta"][:, 0], t["s"], w, 1.0, 1.0)
    out["bratu1d chart " + f[-6:-4]]["residual_max"] = fd_residual(t["U"], t["theta"][:, 0], ref["x"], "bratu")
for f in sorted(glob.glob(f"{OUTROOT}/ablation/nocurriculum_table_s*.npz")):
    t = np.load(f); out["bratu1d no schedule " + f[-6:-4]] = diag(t["U"], t["theta"][:, 0], sg, w, 1.0, 1.0)
    out["bratu1d no schedule " + f[-6:-4]]["residual_max"] = fd_residual(t["U"], t["theta"][:, 0], ref["x"], "bratu")
refj = dict(np.load("data/ref_jh.npz")); wj = trap_w(refj["x"])
for tag, pat in [("jh symmetric chart ", "jh/table_chart_s*.npz"), ("jh unconstrained ", "jh_noeven/table_chart_s*.npz")]:
    for f in sorted(glob.glob(f"{OUTROOT}/{pat}")):
        t = np.load(f); m = t["chart"] == 0
        d = diag(t["U"][m], t["theta"][m, 0], t["s"][m], wj, 10.0, 10.0)
        d["asymmetry_max"] = float(np.abs(t["U"][m] - t["U"][m][:, ::-1]).max())
        d["residual_max"] = fd_residual(t["U"][m], t["theta"][m, 0], refj["x"], "jh")
        out[tag + f[-6:-4]] = d
ref2 = dict(np.load("data/ref_bratu2d.npz")); g = int(np.sqrt(ref2["U"].shape[1])); w1 = trap_w(np.linspace(0, 1, g)); w2 = np.outer(w1, w1).ravel()
for f in sorted(glob.glob(f"{OUTROOT}/bratu2d/table_chart_s*.npz")):
    t = np.load(f); out["bratu2d chart " + f[-6:-4]] = diag(t["U"], t["theta"][:, 0], t["s"], w2, 1.0, float(ref2["lam_scale"]))
out["_fd_floor"] = dict(bratu1d=fd_residual(ref["U"], ref["theta"][:, 0], ref["x"], "bratu"),
                        jh=fd_residual(refj["U"][refj["chart"] == 0], refj["theta"][refj["chart"] == 0, 0], refj["x"], "jh"))
json.dump(out, open(f"{OUTROOT}/theory/diagnostics.json", "w"), indent=1)
for k, v in out.items(): print("%-26s" % k, {a: round(b, 3) for a, b in v.items()})
