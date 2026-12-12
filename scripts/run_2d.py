"""Pipeline for 2D Bratu. Usage: run_2d.py <stage> [seed]; stages: chart, pin, reptile, adapt, evaluate"""
import os as _os; OUTROOT = _os.environ.get("FOLD_OUT", "out")
import sys, os, json, pickle, time; sys.path.insert(0, '.')
import numpy as np, jax, jax.numpy as jnp
from foldcharts import core, core2d as c2
from eval import fewshot

name = "bratu2d"; stage = sys.argv[1]; seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
ref = dict(np.load("data/ref_bratu2d.npz")); P = jnp.array(ref["x"]); S = float(ref["S"])
proto = json.load(open("configs/frozen/protocol.json")); sigma = proto["sigma"][name]
out = f"{OUTROOT}/{name}"; os.makedirs(out, exist_ok=True)
tonp = lambda t: jax.tree_util.tree_map(np.asarray, t)
ADAPT_K = [5, 20]            # per-task PINN baselines are run for these sensor counts only (cost)
HP = dict(adam=12000, lbfgs=8000, pin=20000, rep_steps=2000, scratch_steps=5000, restarts=2)

if stage == "chart":
    t0 = time.time()
    p, (u, lam), h = c2.train_chart(S, seed=seed, nit=HP["adam"], log="adam")
    pickle.dump(tonp(p), open(f"{out}/chart_adam_s{seed}.pkl", "wb"))
    p, h2 = core.lbfgs_polish(c2.chart_resid_fn(S), p, maxiter=HP["lbfgs"], log="polish")
    sg = jnp.linspace(0.05 * S, 0.95 * S, 600)
    U = np.array(jax.lax.map(lambda s: jax.vmap(lambda q: u(p, q, s))(P), sg)); L = c2.LAM_SCALE * np.array(jax.vmap(lambda s: lam(p, s))(sg))
    np.savez(f"{out}/table_chart_s{seed}.npz", U=U, theta=L[:, None], logprior=np.zeros(600), qoi=U.max(1)[:, None], s=np.array(sg))
    pickle.dump(tonp(p), open(f"{out}/chart_s{seed}.pkl", "wb"))
    json.dump(dict(adam_hist=h, polish=h2, seconds=time.time() - t0), open(f"{out}/chart_s{seed}_log.json", "w"))
    print("chart done", time.time() - t0)

elif stage == "pin":
    t0 = time.time()
    p, u, h = c2.train_pin(seed=seed, nit=HP["pin"], log="pin")
    lg = jnp.linspace(*c2.LAM_RANGE, 600)
    U = np.array(jax.lax.map(lambda l: jax.vmap(lambda q: u(p, q, l))(P), lg))
    np.savez(f"{out}/table_pin_s{seed}.npz", U=U, theta=np.array(lg)[:, None], logprior=np.zeros(600), qoi=U.max(1)[:, None])
    json.dump(dict(hist=h, seconds=time.time() - t0), open(f"{out}/pin_s{seed}_log.json", "w"))
    print("pin done", time.time() - t0)

elif stage == "reptile":
    theta, h = c2.reptile_train(seed=seed, log="reptile")
    pickle.dump(tonp(theta), open(f"{out}/reptile_s{seed}.pkl", "wb"))
    json.dump(dict(hist=h), open(f"{out}/reptile_s{seed}_log.json", "w"))

elif stage == "adapt":
    theta = jax.tree_util.tree_map(jnp.array, pickle.load(open(f"{out}/reptile_s{seed}.pkl", "rb")))
    u, phys, _ = c2.make_task_fns(); lo, hi = c2.LAM_RANGE

    def export(ps):
        U = np.array(jax.lax.map(lambda p: jax.vmap(lambda q: u(p, q))(P), ps))
        return U, np.array(ps["lam"])[:, None], U.max(1)[:, None]

    apath = f"{out}/adapt_s{seed}.pkl"
    res = pickle.load(open(apath, "rb")) if os.path.exists(apath) else {}
    for K in ADAPT_K:
        if f"scratch_K{K}" in res:
            continue
        tasks = fewshot.make_tasks(ref, proto["n_tasks"], K, proto["task_seed"] + K)
        ys = jnp.array(fewshot.observations(ref, tasks, sigma)); xs = jnp.array(ref["x"][tasks["sens"]]); n = len(ys)
        t0 = time.time()
        inits = jax.tree_util.tree_map(lambda a: jnp.broadcast_to(a, (n,) + a.shape), theta)
        ps, ls = c2.adapt_tasks(inits, xs, ys, HP["rep_steps"]); ps["lam"].block_until_ready(); t_rep = time.time() - t0
        res[f"reptile_K{K}"] = export(ps) + (t_rep / n,)
        t0 = time.time(); best = None
        for r in range(HP["restarts"]):
            keys = jax.random.split(jax.random.PRNGKey(1000 * seed + 10 * K + r), n)
            lam0 = lo + (hi - lo) * jax.random.uniform(jax.random.PRNGKey(7 + r + K), (n,))
            inits = jax.vmap(lambda k, l: c2.task_init(k, lam0=l))(keys, lam0)
            ps, ls = c2.adapt_tasks(inits, xs, ys, HP["scratch_steps"])
            U, th, q = export(ps); ls = np.array(ls)
            if best is None:
                best = [U, th, q, ls]
            else:
                m = ls < best[3]
                best[0][m], best[1][m], best[2][m], best[3][m] = U[m], th[m], q[m], ls[m]
        res[f"scratch_K{K}"] = (best[0], best[1], best[2], (time.time() - t0) / n)
        print("adapt K", K, "reptile s/task", t_rep / n, "scratch s/task", res[f"scratch_K{K}"][3], flush=True)
        pickle.dump(res, open(apath, "wb"))

elif stage == "adapt_long":   # per-task PINN baselines on the first 40 tasks, under the weighting ADAPT_W
    # unweighted: Reptile 10000 steps, 2 random initialisations of 30000 steps; weighted (misfit / sigma^2): 10000 and 2 x 15000
    from foldcharts.evalrun import oracle_table_from_ref
    W = os.environ.get("ADAPT_W", "unweighted"); sg = 1.0 if W == "unweighted" else sigma; NS = 30000 if W == "unweighted" else 15000
    u, phys, _ = c2.make_task_fns(); lo, hi = c2.LAM_RANGE; NT = 40; summ = {}
    theta = jax.tree_util.tree_map(jnp.array, pickle.load(open(f"{out}/reptile_s{seed}.pkl", "rb")))
    for K in ADAPT_K:
        full = fewshot.make_tasks(ref, proto["n_tasks"], K, proto["task_seed"] + K)
        tasks = {k: v[:NT] for k, v in full.items()}
        ys = jnp.array(fewshot.observations(ref, tasks, sigma)); xs = jnp.array(ref["x"][tasks["sens"]])
        t0 = time.time()
        inits = jax.tree_util.tree_map(lambda a: jnp.broadcast_to(a, (NT,) + a.shape), theta)
        ps, ls = c2.adapt_tasks(inits, xs, ys, 10000, sigma=sg)
        U = np.array(jax.lax.map(lambda p: jax.vmap(lambda q: u(p, q))(P), ps)); th = np.array(ps["lam"])[:, None]
        r = fewshot.eval_points(ref, tasks, U, th, U.max(1)[:, None])
        summ[f"reptile_K{K}"] = fewshot.summarize(r); summ[f"reptile_K{K}"]["sec_per_task"] = (time.time() - t0) / NT
        t0 = time.time(); best = None
        for rr in range(2):
            keys = jax.random.split(jax.random.PRNGKey(9000 + 10 * K + rr), NT)
            lam0 = lo + (hi - lo) * jax.random.uniform(jax.random.PRNGKey(17 + rr + K), (NT,))
            inits = jax.vmap(lambda k, l: c2.task_init(k, lam0=l))(keys, lam0)
            ps, ls = c2.adapt_tasks(inits, xs, ys, NS, sigma=sg)
            U = np.array(jax.lax.map(lambda p: jax.vmap(lambda q: u(p, q))(P), ps)); th = np.array(ps["lam"])[:, None]; ls = np.array(ls)
            if best is None:
                best = [U, th, ls]
            else:
                m = ls < best[2]
                best[0][m], best[1][m], best[2][m] = U[m], th[m], ls[m]
        r = fewshot.eval_points(ref, tasks, best[0], best[1], best[0].max(1)[:, None])
        summ[f"scratch_K{K}"] = fewshot.summarize(r); summ[f"scratch_K{K}"]["sec_per_task"] = (time.time() - t0) / NT
        for m, tb in [("oracle", oracle_table_from_ref(ref)), ("chart", dict(np.load(f"{out}/table_chart_s{seed}.npz")))]:
            summ[f"{m}_K{K}"] = fewshot.summarize(fewshot.eval_table(ref, tb, tasks, sigma, proto["level"]))
        print("adapt_long", W, "K", K, "reptile", summ[f"reptile_K{K}"]["theta_abs_map"][0]["median"], "scratch", summ[f"scratch_K{K}"]["theta_abs_map"][0]["median"],
              "oracle", summ[f"oracle_K{K}"]["theta_abs_map"][0]["median"], flush=True)
        json.dump(summ, open(f"{out}/adapt_long_{W}_s{seed}.json", "w"), indent=1)

elif stage == "evaluate":
    from foldcharts.evalrun import run_evaluate
    run_evaluate(name, seed, ref, proto, sigma, out)
