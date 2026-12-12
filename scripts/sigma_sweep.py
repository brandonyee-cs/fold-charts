"""Sensitivity of grid-posterior inference to the noise level on Bratu 1D at K = 10. This is outside the fixed
protocol: same tasks and standard-normal noise draws, with the noise standard deviation varied."""
import os as _os; OUTROOT = _os.environ.get("FOLD_OUT", "out")
import sys, json; sys.path.insert(0, '.')
import numpy as np
from eval import fewshot
from foldcharts.evalrun import oracle_table_from_ref

ref = dict(np.load("data/ref_bratu1d.npz")); proto = json.load(open("configs/frozen/protocol.json")); K = 10
tasks = fewshot.make_tasks(ref, proto["n_tasks"], K, proto["task_seed"] + K)
tables = {"oracle": oracle_table_from_ref(ref)}
for m in ("chart", "pin", "sup2"):
    tables[m] = dict(np.load(f"{OUTROOT}/bratu1d/table_{m}_s0.npz"))
out = {"K": K, "sigma": [0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001]}
for m, tb in tables.items():
    out[m] = []
    for sg in out["sigma"]:
        r = fewshot.eval_table(ref, tb, tasks, sg, proto["level"])
        out[m].append(dict(theta_med=float(np.median(r["theta_abs_map"][:, 0])), branch=float(r["branch_map_ok"].mean()),
                           cover=float(r["covered"].mean())))
json.dump(out, open(f"{OUTROOT}/theory/sigma_sweep.json", "w"), indent=1)
for m in tables:
    print(m, ["%.4f" % d["theta_med"] for d in out[m]])
