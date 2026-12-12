"""Pipeline for the 1D problems. Usage: run_1d.py <problem> <stage> [seed]
stages: chart, pin, reptile, adapt, evaluate"""
import os as _os; OUTROOT = _os.environ.get("FOLD_OUT", "out")
import sys, os, json, pickle, time; sys.path.insert(0, '.')
import numpy as np, jax, jax.numpy as jnp
from foldcharts import core
from eval import fewshot

PROB = {"bratu1d": core.Bratu1D, "gelfand": core.Gelfand, "jh": core.JefferyHamel}
HP = {  # training hyperparameters (listed in the paper appendix)
    "bratu1d": dict(adam=6000, lbfgs=10000, width=32, depth=3),
    "gelfand": dict(adam=12000, lbfgs=15000, width=48, depth=3),
    "jh": dict(adam=8000, lbfgs=10000, width=32, depth=3),
}
name, stage = sys.argv[1], sys.argv[2]; seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
prob = PROB[name](); hp = HP[name]
ref = dict(np.load(f"data/ref_{name}.npz")); x = jnp.array(ref["x"]); S = float(ref["S"])
proto = json.load(open("configs/frozen/protocol.json")); sigma = proto["sigma"][name]
out = f"{OUTROOT}/{name}"; os.makedirs(out, exist_ok=True)
tonp = lambda t: jax.tree_util.tree_map(np.asarray, t)


def table_from_chart(p, fns, s_grid, e_grid):
    v, lam, c = fns
    U = jax.vmap(lambda s, e: jax.vmap(lambda xx: v(p, xx, s, e))(x))(s_grid, e_grid) * prob.u_scale
    L = jax.vmap(lambda s, e: lam(p, s, e))(s_grid, e_grid) * prob.lam_scale
    dv = jax.vmap(lambda s, e: jnp.array([jax.grad(v, 1)(p, prob.a, s, e), -jax.grad(v, 1)(p, prob.b, s, e)]))(s_grid, e_grid) * prob.u_scale
    return np.array(U), np.array(L), np.array(dv)


if stage == "chart":
    t0 = time.time(); info = {}
    if name in ("bratu1d", "gelfand"):
        ne = 1 if name == "bratu1d" else 10
        p, fns, h = core.train_chart(prob, S, seed=seed, nit=hp["adam"], width=hp["width"], depth=hp["depth"], log="adam")
        rf = core.chart_resid_fn(prob, S, fns, ns=96 if ne == 1 else 48, ne=ne)
        p, h2 = core.lbfgs_polish(rf, p, maxiter=hp["lbfgs"], log="polish")
        if name == "bratu1d":
            sg = jnp.linspace(0.05 * S, 0.95 * S, 600); eg = jnp.zeros((600, 0))
            U, L, dv = table_from_chart(p, fns, sg, eg); theta = L[:, None]
        else:
            ee = ref["eps_grid"]; ss = np.linspace(0.05 * S, 0.95 * S, 200)   # table on the reference's own eps grid
            sg = jnp.array(np.tile(ss, len(ee))); eg = jnp.array(np.repeat(ee, len(ss)))[:, None]
            U, L, dv = table_from_chart(p, fns, sg, eg); theta = np.stack([L, np.array(eg[:, 0])], 1)
        np.savez(f"{out}/table_chart_s{seed}.npz", U=U, theta=theta, logprior=np.zeros(len(U)), qoi=U.max(1)[:, None], s=np.array(sg))
        pickle.dump(tonp(p), open(f"{out}/chart_s{seed}.pkl", "wb"))
        info = dict(adam_hist=h, polish=h2)
    else:  # Jeffery-Hamel: symmetric chart (arclength gauge, even in eta) + asymmetric chart (odd-moment gauge)
        EVEN = _os.environ.get("JH_EVEN", "1") == "1"    # JH_EVEN=0: ablation without the symmetry constraint
        if not EVEN:
            out = f"{OUTROOT}/jh_noeven"; os.makedirs(out, exist_ok=True)
        p, fns, h = core.train_chart(prob, S, seed=seed, nit=hp["adam"], even=EVEN, log="adam-sym")
        p, h2 = core.lbfgs_polish(core.chart_resid_fn(prob, S, fns), p, maxiter=hp["lbfgs"], log="polish-sym")
        A = float(ref["amp_max"]) / prob.u_scale
        apk = f"{OUTROOT}/jh/chart_asym_s{seed}.pkl"
        if os.path.exists(apk):   # asymmetric chart is independent of the symmetric one: reuse if already trained
            pa = jax.tree_util.tree_map(jnp.array, pickle.load(open(apk, "rb"))); fa = core.make_chart(prob, A, anchored=False); ha = ha2 = "reused"
        else:
            pa, fa, ha = core.train_chart(prob, A, seed=seed + 100, nit=hp["adam"], anchored=False, gauge="oddmoment",
                                          gauge_w=100.0, s_lo=-A, curriculum=0, log="adam-asym")
            pa, ha2 = core.lbfgs_polish(core.chart_resid_fn(prob, A, fa, anchored=False, gauge="oddmoment", gauge_w=100.0, s_lo=-A),
                                        pa, maxiter=hp["lbfgs"], log="polish-asym")
            pickle.dump(tonp(pa), open(apk, "wb"))
        sg = jnp.linspace(0.05 * S, 0.95 * S, 500); ag = jnp.linspace(-A, A, 500); eg = jnp.zeros((500, 0))
        U1, L1, d1 = table_from_chart(p, fns, sg, eg); U2, L2, d2 = table_from_chart(pa, fa, ag, eg)
        np.savez(f"{out}/table_chart_s{seed}.npz", U=np.vstack([U1, U2]), theta=np.concatenate([L1, L2])[:, None],
                 logprior=np.zeros(1000), qoi=np.vstack([d1, d2]), s=np.concatenate([np.array(sg), np.array(ag) * prob.u_scale]),
                 chart=np.repeat([0, 1], 500))
        pickle.dump(dict(sym=tonp(p), asym=tonp(pa)), open(f"{out}/chart_s{seed}.pkl", "wb"))
        info = dict(adam_hist=h, polish=h2, adam_asym=ha, polish_asym=ha2)
    info["seconds"] = time.time() - t0
    json.dump(info, open(f"{out}/chart_s{seed}_log.json", "w"))
    print("chart done", time.time() - t0)

elif stage == "pin":
    t0 = time.time()
    p, (v, c), h = core.train_pin(prob, seed=seed, nit=hp["adam"] + 14000, log="pin")
    lo, hi = prob.lam_range; lg = jnp.linspace(lo, hi, 600) / prob.lam_scale
    U = np.array(jax.vmap(lambda l: jax.vmap(lambda xx: v(p, xx, l))(x))(lg)) * prob.u_scale
    dv = np.array(jax.vmap(lambda l: jnp.array([jax.grad(v, 1)(p, prob.a, l), -jax.grad(v, 1)(p, prob.b, l)]))(lg)) * prob.u_scale
    qoi = dv if name == "jh" else U.max(1)[:, None]
    np.savez(f"{out}/table_pin_s{seed}.npz", U=U, theta=np.array(lg)[:, None] * prob.lam_scale, logprior=np.zeros(600), qoi=qoi)
    json.dump(dict(hist=h, seconds=time.time() - t0), open(f"{out}/pin_s{seed}_log.json", "w"))
    print("pin done", time.time() - t0, "final loss", h[-1][1])

elif stage == "reptile":
    theta, h = core.reptile_train(prob, seed=seed, log="reptile")
    pickle.dump(tonp(theta), open(f"{out}/reptile_s{seed}.pkl", "wb"))
    json.dump(dict(hist=h), open(f"{out}/reptile_s{seed}_log.json", "w"))

elif stage == "adapt":   # per-task PINN inverse problems: Reptile init and from scratch with restarts
    theta = jax.tree_util.tree_map(jnp.array, pickle.load(open(f"{out}/reptile_s{seed}.pkl", "rb")))
    v, phys, _ = core.make_task_fns(prob)
    lo, hi = prob.lam_range[0] / prob.lam_scale, prob.lam_range[1] / prob.lam_scale

    def export(ps):
        U = np.array(jax.vmap(lambda p: jax.vmap(lambda xx: v(p, xx))(x))(ps)) * prob.u_scale
        dv = np.array(jax.vmap(lambda p: jnp.array([jax.grad(v, 1)(p, prob.a), -jax.grad(v, 1)(p, prob.b)]))(ps)) * prob.u_scale
        return U, np.array(ps["lam"])[:, None] * prob.lam_scale, (dv if name == "jh" else U.max(1)[:, None])

    # ADAPT_W=unweighted leaves the data misfit undivided; ADAPT_ONLY=reptile reruns only the Reptile adaptation
    W = _os.environ.get("ADAPT_W", ""); ONLY_REP = _os.environ.get("ADAPT_ONLY", "") == "reptile"
    apath = f"{out}/adapt_{W}_s{seed}.pkl" if W else f"{out}/adapt_s{seed}.pkl"
    res = pickle.load(open(apath, "rb")) if os.path.exists(apath) else {}
    sig_s = 1.0 if W.startswith("unweighted") else sigma / prob.u_scale     # noise level in scaled units
    NSTEP = int(_os.environ.get("ADAPT_STEPS", "10000"))                     # Adam steps per initialisation
    KS = [int(k) for k in _os.environ["ADAPT_KS"].split(",")] if "ADAPT_KS" in _os.environ else proto["K_values"]
    for K in KS:
        if (f"scratch_K{K}" in res and not ONLY_REP) or (ONLY_REP and f"reptile_K{K}" in res):
            continue
        tasks = fewshot.make_tasks(ref, proto["n_tasks"], K, proto["task_seed"] + K)
        y = fewshot.observations(ref, tasks, sigma) / prob.u_scale
        xs = jnp.array(ref["x"][tasks["sens"]]); ys = jnp.array(y); mask = jnp.ones_like(ys); n = len(ys)
        t0 = time.time()
        inits = jax.tree_util.tree_map(lambda a: jnp.broadcast_to(a, (n,) + a.shape), theta)
        ps, ls, ph = core.adapt_tasks(prob, inits, xs, ys, mask, sig_s, NSTEP)
        ps["lam"].block_until_ready(); t_rep = time.time() - t0
        res[f"reptile_K{K}"] = export(ps) + (t_rep / n,)
        if ONLY_REP:
            print("adapt K", K, "reptile s/task", t_rep / n, flush=True); pickle.dump(res, open(apath, "wb")); continue
        t0 = time.time(); best = None
        for r in range(3):
            keys = jax.random.split(jax.random.PRNGKey(1000 * seed + 10 * K + r), n)
            lam0 = lo + (hi - lo) * jax.random.uniform(jax.random.PRNGKey(7 + r + K), (n,))
            inits = jax.vmap(lambda k, l: core.task_init(k, prob, lam0=l))(keys, lam0)
            ps, ls, ph = core.adapt_tasks(prob, inits, xs, ys, mask, sig_s, NSTEP)
            U, th, q = export(ps); ls = np.array(ls)
            if best is None:
                best = [U, th, q, ls]
            else:
                m = ls < best[3]
                best[0][m], best[1][m], best[2][m], best[3][m] = U[m], th[m], q[m], ls[m]
        res[f"scratch_K{K}"] = (best[0], best[1], best[2], (time.time() - t0) / n)
        print("adapt K", K, "reptile s/task", t_rep / n, "scratch s/task", res[f"scratch_K{K}"][3], flush=True)
        pickle.dump(res, open(apath, "wb"))

elif stage == "mad":   # latent-decoder baseline: train, then adapt latent and parameter per task
    t0 = time.time()
    p, lams, h = core.mad_train(prob, seed=seed, log="mad"); t_train = time.time() - t0
    u, c, phys = core.make_mad(prob)
    U = np.array(jax.vmap(lambda z: jax.vmap(lambda xx: u(p, xx, z))(x))(p["z"])) * prob.u_scale
    dv = np.array(jax.vmap(lambda z: jnp.array([jax.grad(u, 1)(p, prob.a, z), -jax.grad(u, 1)(p, prob.b, z)]))(p["z"])) * prob.u_scale
    np.savez(f"{out}/table_madtrain_s{seed}.npz", U=U, theta=np.array(lams)[:, None] * prob.lam_scale, qoi=(dv if name == "jh" else U.max(1)[:, None]))
    W = _os.environ.get("ADAPT_W", "")       # same switch as the adapt stage
    apath = f"{out}/adapt_{W}_s{seed}.pkl" if W else f"{out}/adapt_s{seed}.pkl"
    res = pickle.load(open(apath, "rb")) if os.path.exists(apath) else {}
    sig_m = 1.0 if W == "unweighted" else sigma / prob.u_scale
    for K in proto["K_values"]:
        tasks = fewshot.make_tasks(ref, proto["n_tasks"], K, proto["task_seed"] + K)
        ys = jnp.array(fewshot.observations(ref, tasks, sigma) / prob.u_scale); xs = jnp.array(ref["x"][tasks["sens"]]); n = len(ys)
        t1 = time.time(); q = core.mad_adapt(prob, p, xs, ys, sigma=sig_m); q["lam"].block_until_ready(); sec = (time.time() - t1) / n
        Uq = np.array(jax.vmap(lambda z: jax.vmap(lambda xx: u(p, xx, z))(x))(q["z"])) * prob.u_scale
        dq = np.array(jax.vmap(lambda z: jnp.array([jax.grad(u, 1)(p, prob.a, z), -jax.grad(u, 1)(p, prob.b, z)]))(q["z"])) * prob.u_scale
        res[f"mad_K{K}"] = (Uq, np.array(q["lam"])[:, None] * prob.lam_scale, (dq if name == "jh" else Uq.max(1)[:, None]), sec)
        print("mad K", K, "s/task", sec, flush=True)
    res_now = pickle.load(open(apath, "rb")) if os.path.exists(apath) else {}
    res_now.update({k: v for k, v in res.items() if k.startswith("mad_")})
    pickle.dump(res_now, open(apath, "wb"))
    json.dump(dict(hist=h, train_seconds=t_train), open(f"{out}/mad_s{seed}_log.json", "w"))

elif stage == "adapt_strong":   # per-task PINN with a larger budget: 10 random initialisations, 20000 steps each
    v, phys, _ = core.make_task_fns(prob)
    lo, hi = prob.lam_range[0] / prob.lam_scale, prob.lam_range[1] / prob.lam_scale
    spath = f"{out}/adapt_strong_s{seed}.pkl"
    res = pickle.load(open(spath, "rb")) if os.path.exists(spath) else {}
    for K in (5, 20):
        if f"scratch10_K{K}" in res:
            continue
        tasks = fewshot.make_tasks(ref, proto["n_tasks"], K, proto["task_seed"] + K)
        ys = jnp.array(fewshot.observations(ref, tasks, sigma) / prob.u_scale); xs = jnp.array(ref["x"][tasks["sens"]]); n = len(ys)
        t0 = time.time(); best = None
        for r in range(10):
            keys = jax.random.split(jax.random.PRNGKey(5000 + 1000 * seed + 10 * K + r), n)
            lam0 = lo + (hi - lo) * jax.random.uniform(jax.random.PRNGKey(77 + r + K), (n,))
            inits = jax.vmap(lambda k, l: core.task_init(k, prob, lam0=l))(keys, lam0)
            ps, ls, ph = core.adapt_tasks(prob, inits, xs, ys, jnp.ones_like(ys), 1.0, 20000)
            U = np.array(jax.vmap(lambda p: jax.vmap(lambda xx: v(p, xx))(x))(ps)) * prob.u_scale
            dv = np.array(jax.vmap(lambda p: jnp.array([jax.grad(v, 1)(p, prob.a), -jax.grad(v, 1)(p, prob.b)]))(ps)) * prob.u_scale
            th = np.array(ps["lam"])[:, None] * prob.lam_scale; q = dv if name == "jh" else U.max(1)[:, None]; ls = np.array(ls)
            if best is None:
                best = [U, th, q, ls]
            else:
                m = ls < best[3]
                best[0][m], best[1][m], best[2][m], best[3][m] = U[m], th[m], q[m], ls[m]
            print("adapt_strong K", K, "restart", r, time.time() - t0, flush=True)
        res[f"scratch10_K{K}"] = (best[0], best[1], best[2], (time.time() - t0) / n)
        pickle.dump(res, open(spath, "wb"))

elif stage == "evaluate":
    from foldcharts.evalrun import run_evaluate
    run_evaluate(name, seed, ref, proto, sigma, out)
