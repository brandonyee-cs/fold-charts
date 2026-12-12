"""Per-task baselines are run with two weightings of the data misfit (divided by sigma^2, and unweighted).
For each problem and each per-task method this script keeps the weighting with the lower median parameter error
averaged over the sensor counts, and writes the merged result that the evaluate stage reads. The choice is made
on the evaluation tasks themselves, which favours the baselines. Usage: select_weighting.py <bratu1d|jh>"""
import os as _os; OUTROOT = _os.environ.get("FOLD_OUT", "out")
import sys, json, pickle; sys.path.insert(0, '.')
import numpy as np
from eval import fewshot

name = sys.argv[1]; out = f"{OUTROOT}/{name}"
ref = dict(np.load(f"data/ref_{name}.npz")); proto = json.load(open("configs/frozen/protocol.json"))
runs = {"weighted": pickle.load(open(f"{out}/adapt_weighted_s0.pkl", "rb")), "unweighted": pickle.load(open(f"{out}/adapt_unweighted_s0.pkl", "rb"))}
merged = {}; choice = {}
for m in ("reptile", "scratch", "mad"):
    score = {}
    for w, d in runs.items():
        Ks = [K for K in proto["K_values"] if f"{m}_K{K}" in d]
        if len(Ks) < len(proto["K_values"]):
            continue
        med = []
        for K in Ks:
            tasks = fewshot.make_tasks(ref, proto["n_tasks"], K, proto["task_seed"] + K)
            U, th, q = d[f"{m}_K{K}"][:3]
            med.append(float(np.median(fewshot.eval_points(ref, tasks, U, th, q)["theta_abs_map"][:, 0])))
        score[w] = float(np.mean(med))
    best = min(score, key=score.get); choice[m] = dict(chosen=best, mean_median_error=score)
    for K in proto["K_values"]:
        merged[f"{m}_K{K}"] = runs[best][f"{m}_K{K}"]
pickle.dump(merged, open(f"{out}/adapt_s0.pkl", "wb"))
json.dump(choice, open(f"{out}/adapt_weighting_choice.json", "w"), indent=1)
print(name, json.dumps(choice))
