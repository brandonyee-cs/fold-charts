"""Shared evaluate stage: runs the frozen few-shot evaluation on every available method of one problem."""
import os, json, pickle, time
import numpy as np
from eval import fewshot


def oracle_table_from_ref(ref):
    """Midpoints of adjacent reference rows (within one branch block), so that no task coincides with an oracle row."""
    U, th, q = ref["U"], ref["theta"], ref["qoi"]; s = ref["s"]
    same = np.abs(np.diff(s)) < 3 * np.median(np.abs(np.diff(s)))
    if th.shape[1] > 1:
        same &= np.diff(th[:, 1]) == 0
    i = np.where(same)[0][::2]
    return dict(U=(U[i] + U[i + 1]) / 2, theta=(th[i] + th[i + 1]) / 2, qoi=(q[i] + q[i + 1]) / 2, logprior=np.zeros(len(i)))


def run_evaluate(name, seed, ref, proto, sigma, out):
    tables = {"oracle": oracle_table_from_ref(ref)}
    for m in ["chart", "pin", "sup2", "nchart", "ncont"]:
        f = f"{out}/table_{m}_s{seed}.npz"
        if os.path.exists(f):
            tables[m] = dict(np.load(f))
    adapt = pickle.load(open(f"{out}/adapt_s{seed}.pkl", "rb")) if os.path.exists(f"{out}/adapt_s{seed}.pkl") else {}
    if os.path.exists(f"{out}/adapt_strong_s{seed}.pkl"):
        adapt.update(pickle.load(open(f"{out}/adapt_strong_s{seed}.pkl", "rb")))
    summ = {}; raw = {}
    for m, tb in tables.items():
        cd = fewshot.curve_distance(ref, tb)
        summ[f"curve_{m}"] = dict(table_to_ref_max=float(cd["table_to_ref"].max()), table_to_ref_mean=float(cd["table_to_ref"].mean()),
                                  ref_to_table_max=float(cd["ref_to_table"].max()), ref_to_table_mean=float(cd["ref_to_table"].mean()))
    for K in proto["K_values"]:
        tasks = fewshot.make_tasks(ref, proto["n_tasks"], K, proto["task_seed"] + K)
        raw[f"tasks_K{K}_idx"] = tasks["idx"]
        for m, tb in tables.items():
            t0 = time.time(); r = fewshot.eval_table(ref, tb, tasks, sigma, proto["level"]); dt = (time.time() - t0) / proto["n_tasks"]
            summ[f"{m}_K{K}"] = fewshot.summarize(r); summ[f"{m}_K{K}"]["sec_per_task"] = dt
            for k, a in r.items():
                raw[f"{m}_K{K}_{k}"] = a
        for m in ["reptile", "scratch", "scratch10", "mad"]:
            if f"{m}_K{K}" in adapt:
                U, th, q, sec = adapt[f"{m}_K{K}"]
                r = fewshot.eval_points(ref, tasks, U, th, q)
                summ[f"{m}_K{K}"] = fewshot.summarize(r); summ[f"{m}_K{K}"]["sec_per_task"] = sec
                for k, a in r.items():
                    raw[f"{m}_K{K}_{k}"] = a
    json.dump(summ, open(f"{out}/summary_s{seed}.json", "w"), indent=1)
    np.savez(f"{out}/raw_s{seed}.npz", **raw)
    for k, vv in summ.items():
        if k.startswith("curve"):
            print(k, vv)
    print("%-14s %9s %9s %7s %7s %7s %9s" % ("method_K", "th_med", "th_mean", "u_rel", "branch", "cover", "sec/task"))
    for k, vv in summ.items():
        if not k.startswith("curve"):
            print("%-14s %9.4f %9.4f %7.4f %7.3f %7s %9.2e" % (k, vv["theta_abs_map"][0]["median"], vv["theta_abs_map"][0]["mean"], vv["u_rel"]["median"],
                  vv["branch_map_ok"]["mean"], ("%.3f" % vv["covered"]["mean"]) if "covered" in vv else "-", vv["sec_per_task"]))
