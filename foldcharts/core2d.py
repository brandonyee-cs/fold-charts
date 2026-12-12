"""2D Bratu on the unit square: chart, parameter-input PINN and per-task PINN inverse (JAX)."""
import jax, jax.numpy as jnp, optax, numpy as np, time
from .core import mlp_init, mlp, gauss, lbfgs_polish

LAM_RANGE = (0.5, 6.7)   # range given to parameter-input baselines (fold value 6.808)
LAM_SCALE = 5.0          # the chart outputs lambda / LAM_SCALE; the arclength metric uses the scaled parameter
NQ = 12

def quad2d(nq=NQ):
    x, w = gauss(nq, 0.0, 1.0)
    X, Y = jnp.meshgrid(x, x, indexing="ij"); W = jnp.outer(w, w)
    return jnp.stack([X.ravel(), Y.ravel()], 1), W.ravel()

def bc(xy): return 16.0 * xy[0] * (1 - xy[0]) * xy[1] * (1 - xy[1])

def lap(f, xy):
    """Laplacian of scalar f at xy via forward-over-reverse."""
    g = jax.grad(f)
    return jax.jvp(g, (xy,), (jnp.array([1.0, 0.0]),))[1][0] + jax.jvp(g, (xy,), (jnp.array([0.0, 1.0]),))[1][1]

# ---------------- chart
def chart_init(key, width=48, depth=3):
    k1, k2 = jax.random.split(key)
    return {"u": mlp_init(k1, [3] + [width] * depth + [1]), "s": mlp_init(k2, [1, 24, 24, 2])}

def make_chart(S):
    def u(p, xy, s): return s * bc(xy) * mlp(p["u"], jnp.array([2 * xy[0] - 1, 2 * xy[1] - 1, 2 * s / S - 1]))[0]
    def lam(p, s):
        m = mlp(p["s"], jnp.array([2 * s / S - 1])); m0 = mlp(p["s"], jnp.array([-1.0]))
        return s * (0.1 + jax.nn.softplus(m0[1]) + s * m[0])
    return u, lam

def chart_terms(S):
    u, lam = make_chart(S); Q, W = quad2d()
    def per_s(p, s):
        l = LAM_SCALE * lam(p, s)
        uu = jax.vmap(lambda q: u(p, q, s))(Q)
        r = jax.vmap(lambda q: lap(lambda z: u(p, z, s), q))(Q) + l * jnp.exp(uu)
        us = jax.vmap(lambda q: jax.grad(u, 2)(p, q, s))(Q)
        g = jnp.sum(W * us**2) + jax.grad(lam, 1)(p, s) ** 2 - 1.0
        return r * jnp.sqrt(W), g
    def curv(p, s):
        uss = jax.vmap(lambda q: jax.grad(jax.grad(u, 2), 2)(p, q, s))(Q)
        return jnp.sum(W * uss**2) + jax.grad(jax.grad(lam, 1), 1)(p, s) ** 2
    per_s.curv = curv
    return per_s, (u, lam)

def train_chart(S, seed=0, nit=15000, batch=24, lr=2e-3, curriculum=0.5, width=48, depth=3, curv_w=0.0, gauge_w=1.0, log=None):
    per_s, fns = chart_terms(S)
    def loss(p, ss):
        r, g = jax.vmap(lambda s: per_s(p, s))(ss)
        c = jnp.mean(jax.vmap(lambda s: per_s.curv(p, s))(ss)) if curv_w > 0 else 0.0
        return jnp.mean(jnp.sum(r**2, 1)) + gauge_w * jnp.mean(g**2) + curv_w * c, (jnp.mean(jnp.sum(r**2, 1)), jnp.mean(g**2))
    key = jax.random.PRNGKey(seed); key, k = jax.random.split(key)
    params = chart_init(k, width, depth)
    # constant rate while the range is being extended, then exponential decay by 0.6 every eighth of the remainder
    n0 = int(curriculum * nit)
    opt = optax.adam(optax.join_schedules([optax.constant_schedule(lr), optax.exponential_decay(lr, max((nit - n0) // 8, 1), 0.6)], [n0])); st = opt.init(params)
    @jax.jit
    def step(p, st, key, Smax):
        ss = (jnp.arange(batch) + jax.random.uniform(key, (batch,))) / batch * Smax
        (l, aux), g = jax.value_and_grad(loss, has_aux=True)(p, ss)
        up, st = opt.update(g, st)
        return optax.apply_updates(p, up), st, l, aux
    t0 = time.time(); hist = []
    for it in range(nit + 1):
        key, k = jax.random.split(key)
        Sm = S * min(1.0, 0.1 + 0.9 * it / (curriculum * nit))
        params, st, l, aux = step(params, st, k, Sm)
        if it % max(nit // 20, 1) == 0:
            hist.append((it, float(l), float(aux[0]), float(aux[1]), time.time() - t0))
            if log: print(log, *hist[-1], flush=True)
    return params, fns, hist

def chart_resid_fn(S, ns=48):
    per_s, fns = chart_terms(S)
    sq, wsq = gauss(ns, 0.0, S); wsq = wsq / S
    def resid(p):
        r, g = jax.lax.map(lambda s: per_s(p, s), sq)
        return jnp.concatenate([(r * jnp.sqrt(wsq)[:, None]).ravel(), g * jnp.sqrt(wsq)])
    return resid

# ---------------- parameter-as-input PINN
def make_pin():
    lo, hi = LAM_RANGE
    def u(p, xy, l): return bc(xy) * mlp(p, jnp.array([2 * xy[0] - 1, 2 * xy[1] - 1, 2 * (l - lo) / (hi - lo) - 1]))[0]
    return u

def train_pin(seed=0, nit=20000, batch=24, lr=2e-3, width=48, depth=3, log=None):
    u = make_pin(); Q, W = quad2d(); lo, hi = LAM_RANGE
    def per_l(p, l):
        uu = jax.vmap(lambda q: u(p, q, l))(Q)
        r = jax.vmap(lambda q: lap(lambda z: u(p, z, l), q))(Q) + l * jnp.exp(uu)
        return jnp.sum(W * r**2)
    loss = lambda p, ls: jnp.mean(jax.vmap(lambda l: per_l(p, l))(ls))
    key = jax.random.PRNGKey(seed); key, k = jax.random.split(key)
    params = mlp_init(k, [3] + [width] * depth + [1])
    opt = optax.adam(optax.exponential_decay(lr, max(nit // 8, 1), 0.6)); st = opt.init(params)
    @jax.jit
    def step(p, st, key):
        ls = lo + (jnp.arange(batch) + jax.random.uniform(key, (batch,))) / batch * (hi - lo)
        l, g = jax.value_and_grad(loss)(p, ls)
        up, st = opt.update(g, st)
        return optax.apply_updates(p, up), st, l
    t0 = time.time(); hist = []
    for it in range(nit + 1):
        key, k = jax.random.split(key)
        params, st, l = step(params, st, k)
        if it % max(nit // 20, 1) == 0:
            hist.append((it, float(l), time.time() - t0))
            if log: print(log, *hist[-1], flush=True)
    return params, u, hist

# ---------------- per-task PINN inverse
def task_init(key, width=32, depth=3, lam0=None):
    return {"u": mlp_init(key, [2] + [width] * depth + [1]), "lam": jnp.array(sum(LAM_RANGE) / 2 if lam0 is None else lam0)}

def make_task_fns():
    Q, W = quad2d()
    def u(p, xy): return bc(xy) * mlp(p["u"], 2 * xy - 1)[0]
    def phys(p, lam):
        uu = jax.vmap(lambda q: u(p, q))(Q)
        r = jax.vmap(lambda q: lap(lambda z: u(p, z), q))(Q) + lam * jnp.exp(uu)
        return jnp.sum(W * r**2)
    def inv(p, xs, ys, sigma=1.0):
        pred = jax.vmap(lambda q: u(p, q))(xs)
        return jnp.mean((pred - ys) ** 2) / sigma**2 + phys(p, p["lam"])
    return u, phys, inv

def adapt_tasks(inits, xs, ys, nsteps, lr=2e-3, sigma=1.0):
    u, phys, inv = make_task_fns(); opt = optax.adam(lr)
    def run(p, x, y):
        st = opt.init(p)
        def body(carry, _):
            p, st = carry
            l, g = jax.value_and_grad(inv)(p, x, y, sigma)
            up, st = opt.update(g, st)
            return (optax.apply_updates(p, up), st), l
        (p, st), ls = jax.lax.scan(body, (p, st), None, length=nsteps)
        return p, ls[-1]
    return jax.jit(jax.vmap(run))(inits, xs, ys)

def reptile_train(seed=0, meta_iters=2000, inner=20, inner_lr=2e-3, meta_lr=0.3, meta_batch=8, log=None):
    u, phys, _ = make_task_fns(); lo, hi = LAM_RANGE
    key = jax.random.PRNGKey(seed); key, k = jax.random.split(key)
    theta = task_init(k); opt = optax.adam(inner_lr)
    def inner_run(p, lam):
        st = opt.init(p)
        def body(carry, _):
            p, st = carry
            g = jax.grad(lambda q: phys(q, lam))(p); g = {**g, "lam": jnp.zeros_like(p["lam"])}
            up, st = opt.update(g, st)
            return (optax.apply_updates(p, up), st), 0.0
        (p, _), _ = jax.lax.scan(body, (p, st), None, length=inner)
        return p, phys(p, lam)
    @jax.jit
    def meta_step(theta, key):
        lams = lo + (hi - lo) * jax.random.uniform(key, (meta_batch,))
        ps, ls = jax.vmap(lambda l: inner_run(theta, l))(lams)
        return jax.tree_util.tree_map(lambda t, q: t + meta_lr * (jnp.mean(q, 0) - t), theta, ps), jnp.mean(ls)
    hist = []; t0 = time.time()
    for it in range(meta_iters + 1):
        key, k = jax.random.split(key)
        theta, l = meta_step(theta, k)
        if it % max(meta_iters // 20, 1) == 0:
            hist.append((it, float(l), time.time() - t0))
            if log: print(log, *hist[-1], flush=True)
    return {**theta, "lam": jnp.array(sum(LAM_RANGE) / 2)}, hist
