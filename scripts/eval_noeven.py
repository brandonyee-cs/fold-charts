"""Curve distance of the unconstrained Jeffery-Hamel symmetric chart (ablation) against the symmetric reference branch."""
import os as _os; OUTROOT = _os.environ.get("FOLD_OUT", "out")
import sys, json; sys.path.insert(0, '.')
import numpy as np
seed = int(sys.argv[1]); ref = dict(np.load("data/ref_jh.npz")); t = dict(np.load(f"{OUTROOT}/jh_noeven/table_chart_s{seed}.npz"))
m = t["chart"] == 0; U = t["U"][m]; r = ref["chart"] == 0
asym = np.abs(U - U[:, ::-1]).max(1)             # departure from even symmetry along the chart
d = np.sqrt(((U[:, None, :] - ref["U"][r][None]) ** 2).mean(-1) / 100 + ((t["theta"][m][:, None, 0] - ref["theta"][r][None, :, 0]) / 10) ** 2).min(1)
out = dict(seed=seed, max_asymmetry=float(asym.max()), max_dist_to_symmetric_branch=float(d.max()), turned=bool(asym.max() > 0.5))
json.dump(out, open(f"{OUTROOT}/jh_noeven/ablation_s{seed}.json", "w")); print(out)
