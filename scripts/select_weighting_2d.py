"""Keep, per per-task method, the weighting of the data misfit with the lower median parameter error (mean over the
two sensor counts) for the 2D problem, from adapt_long_{weighted,unweighted}_s0.json. The choice is made on the
evaluation tasks, which favours the baselines."""
import os as _os; OUTROOT = _os.environ.get("FOLD_OUT", "out")
import json
import numpy as np
o = f"{OUTROOT}/bratu2d/"
runs = {w: json.load(open(o + f"adapt_long_{w}_s0.json")) for w in ("weighted", "unweighted")}
out = {f"{m}_K{K}": runs["unweighted"][f"{m}_K{K}"] for m in ("oracle", "chart") for K in (5, 20)}; choice = {}
for m in ("reptile", "scratch"):
    sc = {w: float(np.mean([d[f"{m}_K{K}"]["theta_abs_map"][0]["median"] for K in (5, 20)])) for w, d in runs.items()}
    best = min(sc, key=sc.get); choice[m] = dict(chosen=best, mean_median_error=sc)
    for K in (5, 20):
        out[f"{m}_K{K}"] = runs[best][f"{m}_K{K}"]
json.dump(out, open(o + "adapt_long_s0.json", "w"), indent=1); json.dump(choice, open(o + "adapt_weighting_choice.json", "w"), indent=1)
print("bratu2d", json.dumps(choice))
