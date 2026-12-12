"""Metrics of the per-task baselines under both weightings of the data misfit, for the appendix table.
Usage: weighting_table.py   (reads adapt_weighted_s0.pkl and adapt_unweighted_s0.pkl of bratu1d and jh)"""
import os as _os; OUTROOT = _os.environ.get("FOLD_OUT", "out")
import sys, json, pickle; sys.path.insert(0, '.')
import numpy as np
from eval import fewshot

proto = json.load(open("configs/frozen/protocol.json")); out = {}
for name in ("bratu1d", "jh"):
    ref = dict(np.load(f"data/ref_{name}.npz"))
    for w in ("weighted", "unweighted"):
        d = pickle.load(open(f"{OUTROOT}/{name}/adapt_{w}_s0.pkl", "rb"))
        for m in ("reptile", "scratch", "mad"):
            for K in proto["K_values"]:
                tasks = fewshot.make_tasks(ref, proto["n_tasks"], K, proto["task_seed"] + K)
                U, th, q, sec = d[f"{m}_K{K}"]
                r = fewshot.eval_points(ref, tasks, U, th, q)
                out[f"{name}_{w}_{m}_K{K}"] = dict(theta_med=float(np.median(r["theta_abs_map"][:, 0])), branch=float(r["branch_map_ok"].mean()),
                                                   qoi_med=float(np.median(r["qoi_abs"])), sec=float(sec))
json.dump(out, open(f"{OUTROOT}/theory/weighting_table.json", "w"), indent=1)
print("written", len(out))
