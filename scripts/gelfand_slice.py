"""S-curve test at a known second parameter: tasks from the eps=0.22 slice of the Gelfand reference,
chart table evaluated at eps=0.22. Uses the frozen evaluation unchanged. Usage: gelfand_slice.py [seed]"""
import os as _os; OUTROOT = _os.environ.get("FOLD_OUT", "out")
import sys, os, json, pickle; sys.path.insert(0, '.')
import numpy as np, jax, jax.numpy as jnp
from foldcharts import core
from foldcharts.evalrun import run_evaluate

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0; EPS = 0.22
ref = dict(np.load("data/ref_gelfand.npz"))
m = np.isclose(ref["theta"][:, 1], EPS); assert m.sum() > 0
sl = {k: (v[m] if getattr(v, "shape", ()) and v.shape[:1] == m.shape else v) for k, v in ref.items()}
sl["theta"] = sl["theta"][:, :1]; sl["theta_scale"] = ref["theta_scale"][:1]
proto = json.load(open("configs/frozen/protocol.json")); sigma = proto["sigma"]["gelfand"]
out = OUTROOT + "/gelfand_slice"; os.makedirs(out, exist_ok=True)
prob = core.Gelfand(); S = float(ref["S"])
p = jax.tree_util.tree_map(jnp.array, pickle.load(open(f"{OUTROOT}/gelfand/chart_s{seed}.pkl", "rb")))
v, lam, c = core.make_chart(prob, S); x = jnp.array(ref["x"]); e = jnp.array([EPS])
sg = jnp.linspace(0.05 * S, 0.95 * S, 600)
U = np.array(jax.vmap(lambda s: jax.vmap(lambda xx: v(p, xx, s, e))(x))(sg)) * prob.u_scale
L = np.array(jax.vmap(lambda s: lam(p, s, e))(sg)) * prob.lam_scale
np.savez(f"{out}/table_chart_s{seed}.npz", U=U, theta=L[:, None], logprior=np.zeros(600), qoi=U.max(1)[:, None], s=np.array(sg))
if not os.path.exists("data/ref_gelfand_slice.npz"):      # tracked input; written once
    np.savez("data/ref_gelfand_slice.npz", **sl)
run_evaluate("gelfand_slice", seed, sl, proto, sigma, out)
