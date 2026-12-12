"""Networks, 1D problem definitions, chart and baseline losses, trainers (JAX, float64, CPU)."""
import jax, jax.numpy as jnp, optax, numpy as np, time
jax.config.update("jax_enable_x64", True)

# ------------------------------------------------------------------ networks
def mlp_init(key, sizes):
    ps = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        key, k = jax.random.split(key)
        ps.append((jax.random.normal(k, (a, b)) * jnp.sqrt(1.0 / a), jnp.zeros(b)))
    return ps

def mlp(ps, z):
    for W, b in ps[:-1]:
        z = jnp.tanh(z @ W + b)
    W, b = ps[-1]
    return z @ W + b

def gauss(n, a, b):
    x, w = np.polynomial.legendre.leggauss(n)
    return jnp.array((x + 1) / 2 * (b - a) + a), jnp.array(w / 2 * (b - a))

# ------------------------------------------------------------------ 1D problems (scaled variables)
class Problem1D:
    """v'' + N(v, lam, c, x, e) = 0 on (a,b), v(a)=v(b)=0, optional scalar unknown c and
    scalar constraint. All quantities are in the scaled variables documented per problem."""
    a, b = 0.0, 1.0
    has_c = False       # extra scalar unknown c(s)
    n_extra = 0         # extra chart inputs (regular parameters)
    extra_range = None
    name = "base"
    def N(self, v, lam, c, x, e): raise NotImplementedError
    def constraint(self, vq, wq, lam, c): return 0.0   # scalar constraint residual
    def bc(self, x): return (x - self.a) * (self.b - x)

class Bratu1D(Problem1D):
    """u'' + lam e^u = 0. Scaled: v = u, lam_hat = lam (no scaling)."""
    name = "bratu1d"; lam_scale = 1.0; u_scale = 1.0
    lam_range = (0.2, 3.5)   # range given to parameter-input baselines (inside the fold value 3.5138)
    def N(self, v, lam, c, x, e): return lam * jnp.exp(v)

class Gelfand(Problem1D):
    """u'' + lam exp(u/(1+eps u)) = 0. Scaled: v = u/5, lam_hat = lam/5; extra input eps."""
    name = "gelfand"; lam_scale = 5.0; u_scale = 5.0
    n_extra = 1; extra_range = ((0.21, 0.30),)
    lam_range = (0.5, 8.0)
    def N(self, v, lam, c, x, e):
        u = 5.0 * v
        return lam * jnp.exp(u / (1.0 + e[0] * jnp.abs(u)))

class JefferyHamel(Problem1D):
    """h'' + 4 a^2 h + h^2 = c, int h = R on (-1,1). Scaled: v = h/10, c_hat = c/10, lam_hat = R/10."""
    name = "jh"; lam_scale = 10.0; u_scale = 10.0; c_scale = 10.0
    a, b = -1.0, 1.0; has_c = True; alpha = 0.1
    lam_range = (1.0, 10.8)
    def N(self, v, lam, c, x, e): return 4 * self.alpha**2 * v + 10.0 * v * v - c
    def constraint(self, vq, wq, lam, c): return jnp.sum(wq * vq) - lam

# ------------------------------------------------------------------ chart model
def chart_init(key, prob, width=32, depth=3, swidth=24):
    k1, k2 = jax.random.split(key)
    nin = 2 + prob.n_extra
    return {"u": mlp_init(k1, [nin] + [width] * depth + [1]),
            "s": mlp_init(k2, [1 + prob.n_extra] + [swidth] * 2 + [3])}

def _enorm(prob, e):
    if prob.n_extra == 0:
        return jnp.zeros((0,))
    lo = jnp.array([r[0] for r in prob.extra_range]); hi = jnp.array([r[1] for r in prob.extra_range])
    return 2 * (e - lo) / (hi - lo) - 1

def make_chart(prob, S, anchored=True, even=False):
    """Returns v(p,x,s,e), lam(p,s,e), c(p,s,e). Anchored charts start at (v,lam,c)=0 with lam'(0)>0.
    even=True restricts the state to functions symmetric about the midpoint of the interval."""
    xm, xh = (prob.a + prob.b) / 2, (prob.b - prob.a) / 2
    def v(p, x, s, e):
        xi = (x - xm) / xh
        xi = 2 * xi * xi - 1 if even else xi
        z = jnp.concatenate([jnp.array([xi, 2 * s / S - 1 if anchored else s / S]), _enorm(prob, e)])
        out = prob.bc(x) * mlp(p["u"], z)[0]
        return s * out if anchored else out
    def scal(p, s, e):
        z = jnp.concatenate([jnp.array([2 * s / S - 1 if anchored else s / S]), _enorm(prob, e)])
        return mlp(p["s"], z)
    def lam(p, s, e):
        m = scal(p, s, e)
        if anchored:
            m0 = scal(p, 0.0, e)
            return s * (jax.nn.softplus(m0[1]) + s * m[0])
        return m[0]
    def c(p, s, e):
        m = scal(p, s, e)
        return s * m[2] if anchored else m[2]
    return v, lam, c

def chart_loss_fn(prob, S, nq=24, anchored=True, gauge="arclength", gauge_w=1.0, even=False):
    v, lam, c = make_chart(prob, S, anchored, even)
    xq, wq = gauss(nq, prob.a, prob.b)
    def per_s(p, s, e):
        l = lam(p, s, e); cc = c(p, s, e) if prob.has_c else 0.0
        vv = jax.vmap(lambda x: v(p, x, s, e))(xq)
        vxx = jax.vmap(lambda x: jax.grad(jax.grad(v, 1), 1)(p, x, s, e))(xq)
        r = vxx + jax.vmap(lambda vi, x: prob.N(vi, l, cc, x, e))(vv, xq)
        res = jnp.sum(wq * r**2) + prob.constraint(vv, wq, l, cc) ** 2
        if gauge == "arclength":
            vs = jax.vmap(lambda x: jax.grad(v, 2)(p, x, s, e))(xq)
            g = (jnp.sum(wq * vs**2) + jax.grad(lam, 1)(p, s, e) ** 2 - 1.0) ** 2
        elif gauge == "oddmoment":   # int x v dx = s
            g = (jnp.sum(wq * xq * vv) - s) ** 2
        elif gauge == "norm":        # L2 norm of the state equals the coordinate
            g = (jnp.sqrt(jnp.sum(wq * vv**2) + 1e-12) - s) ** 2
        return res, g
    def loss(p, ss, es):
        res, g = jax.vmap(lambda s, e: per_s(p, s, e))(ss, es)
        return jnp.mean(res) + gauge_w * jnp.mean(g), (jnp.mean(res), jnp.mean(g))
    return loss, (v, lam, c)

def sample_extra(prob, key, n):
    if prob.n_extra == 0:
        return jnp.zeros((n, 0))
    lo = jnp.array([r[0] for r in prob.extra_range]); hi = jnp.array([r[1] for r in prob.extra_range])
    return lo + (hi - lo) * jax.random.uniform(key, (n, prob.n_extra))

def train_chart(prob, S, seed=0, nit=20000, batch=48, lr=2e-3, curriculum=0.5, width=32, depth=3,
                anchored=True, gauge="arclength", gauge_w=1.0, s_lo=0.0, log=None, nq=24, even=False):
    """Adam with exponential decay. curriculum>0: the sampled arclength range grows linearly from 0.1 S
    to S over the first `curriculum` fraction of iterations (anchored charts only)."""
    key = jax.random.PRNGKey(seed)
    key, k = jax.random.split(key)
    params = chart_init(k, prob, width, depth)
    loss, fns = chart_loss_fn(prob, S, nq, anchored, gauge, gauge_w, even)
    opt = optax.adam(optax.exponential_decay(lr, max(nit // 8, 1), 0.6)); st = opt.init(params)
    @jax.jit
    def step(p, st, key, Smax):
        k1, k2 = jax.random.split(key)
        ss = s_lo + (jnp.arange(batch) + jax.random.uniform(k1, (batch,))) / batch * (Smax - s_lo)
        es = sample_extra(prob, k2, batch)
        (l, aux), g = jax.value_and_grad(loss, has_aux=True)(p, ss, es)
        up, st = opt.update(g, st)
        return optax.apply_updates(p, up), st, l, aux
    t0 = time.time(); hist = []
    for it in range(nit + 1):
        key, k = jax.random.split(key)
        Sm = S * min(1.0, 0.1 + 0.9 * it / (curriculum * nit)) if (curriculum > 0 and anchored) else S
        params, st, l, aux = step(params, st, k, Sm)
        if it % max(nit // 20, 1) == 0:
            hist.append((it, float(l), float(aux[0]), float(aux[1]), time.time() - t0))
            if log: print(log, *hist[-1], flush=True)
    return params, fns, hist

# ------------------------------------------------------------------ parameter-as-input PINN (baseline)
def pin_init(key, prob, width=32, depth=3):
    k1, k2 = jax.random.split(key)
    return {"u": mlp_init(k1, [2] + [width] * depth + [1]), "s": mlp_init(k2, [1, 24, 24, 1])}

def make_pin(prob):
    xm, xh = (prob.a + prob.b) / 2, (prob.b - prob.a) / 2
    lo, hi = prob.lam_range[0] / prob.lam_scale, prob.lam_range[1] / prob.lam_scale
    ln = lambda l: 2 * (l - lo) / (hi - lo) - 1
    def v(p, x, l): return prob.bc(x) * mlp(p["u"], jnp.array([(x - xm) / xh, ln(l)]))[0]
    def c(p, l): return mlp(p["s"], jnp.array([ln(l)]))[0]
    return v, c, (lo, hi)

def train_pin(prob, seed=0, nit=20000, batch=48, lr=2e-3, width=32, depth=3, nq=24, log=None):
    assert prob.n_extra == 0
    v, c, (lo, hi) = make_pin(prob)
    xq, wq = gauss(nq, prob.a, prob.b); e0 = jnp.zeros((0,))
    def per_l(p, l):
        cc = c(p, l) if prob.has_c else 0.0
        vv = jax.vmap(lambda x: v(p, x, l))(xq)
        vxx = jax.vmap(lambda x: jax.grad(jax.grad(v, 1), 1)(p, x, l))(xq)
        r = vxx + jax.vmap(lambda vi, x: prob.N(vi, l, cc, x, e0))(vv, xq)
        return jnp.sum(wq * r**2) + prob.constraint(vv, wq, l, cc) ** 2
    def loss(p, ls): return jnp.mean(jax.vmap(lambda l: per_l(p, l))(ls))
    key = jax.random.PRNGKey(seed); key, k = jax.random.split(key)
    params = pin_init(k, prob, width, depth)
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
    return params, (v, c), hist

# ------------------------------------------------------------------ per-task PINN inverse (scratch / Reptile init)
def task_init(key, prob, width=32, depth=3, lam0=None):
    lo, hi = prob.lam_range[0] / prob.lam_scale, prob.lam_range[1] / prob.lam_scale
    return {"u": mlp_init(key, [1] + [width] * depth + [1]),
            "lam": jnp.array((lo + hi) / 2 if lam0 is None else lam0), "c": jnp.array(0.0)}

def make_task_fns(prob, nq=24):
    xm, xh = (prob.a + prob.b) / 2, (prob.b - prob.a) / 2
    xq, wq = gauss(nq, prob.a, prob.b); e0 = jnp.zeros((0,))
    def v(p, x): return prob.bc(x) * mlp(p["u"], jnp.array([(x - xm) / xh]))[0]
    def phys(p, lam):
        cc = p["c"] if prob.has_c else 0.0
        vv = jax.vmap(lambda x: v(p, x))(xq)
        vxx = jax.vmap(lambda x: jax.grad(jax.grad(v, 1), 1)(p, x))(xq)
        r = vxx + jax.vmap(lambda vi, x: prob.N(vi, lam, cc, x, e0))(vv, xq)
        return jnp.sum(wq * r**2) + prob.constraint(vv, wq, lam, cc) ** 2
    def inverse_loss(p, xs, ys, mask, sigma, w_phys):
        pred = jax.vmap(lambda x: v(p, x))(xs)
        data = jnp.sum(mask * (pred - ys) ** 2) / jnp.sum(mask)
        return data / sigma**2 + w_phys * phys(p, p["lam"])
    return v, phys, inverse_loss

def adapt_tasks(prob, inits, xs, ys, mask, sigma, nsteps, lr=2e-3, w_phys=1.0):
    """Vectorised Adam adaptation of (weights, lam, c) for a batch of tasks. inits: pytree with leading task axis."""
    v, phys, inv = make_task_fns(prob)
    opt = optax.adam(lr)
    def run(p, x, y, m):
        st = opt.init(p)
        def body(carry, _):
            p, st = carry
            l, g = jax.value_and_grad(inv)(p, x, y, m, sigma, w_phys)
            up, st = opt.update(g, st)
            return (optax.apply_updates(p, up), st), l
        (p, st), ls = jax.lax.scan(body, (p, st), None, length=nsteps)
        return p, ls[-1], phys(p, p["lam"])
    return jax.jit(jax.vmap(run))(inits, xs, ys, mask)

def reptile_train(prob, seed=0, meta_iters=2000, inner=20, inner_lr=2e-3, meta_lr=0.3, meta_batch=8, log=None):
    """Reptile over forward tasks lam ~ U(lam_range): inner Adam steps on the physics loss, outer interpolation."""
    v, phys, _ = make_task_fns(prob)
    lo, hi = prob.lam_range[0] / prob.lam_scale, prob.lam_range[1] / prob.lam_scale
    key = jax.random.PRNGKey(seed); key, k = jax.random.split(key)
    theta = task_init(k, prob)
    opt = optax.adam(inner_lr)
    def inner_run(p, lam):
        st = opt.init(p)
        def body(carry, _):
            p, st = carry
            g = jax.grad(lambda q: phys(q, lam))(p)
            g = {**g, "lam": jnp.zeros_like(p["lam"])}
            up, st = opt.update(g, st)
            return (optax.apply_updates(p, up), st), 0.0
        (p, _), _ = jax.lax.scan(body, (p, st), None, length=inner)
        return p, phys(p, lam)
    @jax.jit
    def meta_step(theta, key):
        lams = lo + (hi - lo) * jax.random.uniform(key, (meta_batch,))
        ps, ls = jax.vmap(lambda l: inner_run(theta, l))(lams)
        new = jax.tree_util.tree_map(lambda t, q: t + meta_lr * (jnp.mean(q, 0) - t), theta, ps)
        return new, jnp.mean(ls)
    hist = []; t0 = time.time()
    for it in range(meta_iters + 1):
        key, k = jax.random.split(key)
        theta, l = meta_step(theta, k)
        if it % max(meta_iters // 20, 1) == 0:
            hist.append((it, float(l), time.time() - t0))
            if log: print(log, *hist[-1], flush=True)
    theta = {**theta, "lam": jnp.array((lo + hi) / 2)}
    return theta, hist

# ------------------------------------------------------------------ Levenberg-Marquardt polish
from jax.flatten_util import ravel_pytree

def lm_polish(resid_fn, params, iters=100, mu0=1e-2, log=None):
    """Minimise ||resid_fn(params)||^2 by Levenberg-Marquardt with a dense Jacobian.
    Accept/reject steps with multiplicative damping update. Deterministic residuals only."""
    x0, unravel = ravel_pytree(params)
    f = jax.jit(lambda x: resid_fn(unravel(x)))
    n = x0.shape[0]; chunk = 64; nch = -(-n // chunk)
    eye = jnp.eye(nch * chunk, n)   # padded basis, rows beyond n are zero tangents
    @jax.jit
    def jac(x):
        cols = jax.lax.map(lambda V: jax.vmap(lambda t: jax.jvp(f, (x,), (t,))[1])(V), eye.reshape(nch, chunk, n))
        return cols.reshape(nch * chunk, -1)[:n].T
    @jax.jit
    def solve(J, r, mu):
        A = J.T @ J
        A = A + mu * jnp.diag(jnp.diag(A) + 1e-12)
        return jnp.linalg.solve(A, -(J.T @ r))
    x = x0; r = f(x); cost = float(r @ r); mu = mu0; hist = [(0, cost)]
    for it in range(1, iters + 1):
        J = jac(x)
        for _ in range(8):
            dx = solve(J, r, mu)
            rn = f(x + dx); cn = float(rn @ rn)
            if np.isfinite(cn) and cn < cost:
                x, r, cost = x + dx, rn, cn; mu = max(mu / 3, 1e-12)
                break
            mu *= 4
        else:
            break
        hist.append((it, cost))
        if log and it % 10 == 0: print(log, it, cost, mu, flush=True)
    return unravel(x), hist

def chart_resid_fn(prob, S, fns, ns=96, nq=24, anchored=True, gauge="arclength", gauge_w=1.0, s_lo=0.0, ne=1):
    """Residual vector on a fixed tensor grid (Gauss in s and x; uniform grid in the extra input)."""
    v, lam, c = fns
    xq, wq = gauss(nq, prob.a, prob.b)
    sq, wsq = gauss(ns, s_lo, S); wsq = wsq / (S - s_lo)
    if prob.n_extra:
        lo, hi = prob.extra_range[0]
        eg = jnp.linspace(lo, hi, ne)[:, None]
    else:
        eg = jnp.zeros((1, 0))
    def per_s(p, s, ws, e):
        l = lam(p, s, e); cc = c(p, s, e) if prob.has_c else 0.0
        vv = jax.vmap(lambda x: v(p, x, s, e))(xq)
        vxx = jax.vmap(lambda x: jax.grad(jax.grad(v, 1), 1)(p, x, s, e))(xq)
        r = (vxx + jax.vmap(lambda vi, x: prob.N(vi, l, cc, x, e))(vv, xq)) * jnp.sqrt(wq)
        con = jnp.atleast_1d(prob.constraint(vv, wq, l, cc))
        if gauge == "arclength":
            vs = jax.vmap(lambda x: jax.grad(v, 2)(p, x, s, e))(xq)
            g = jnp.sum(wq * vs**2) + jax.grad(lam, 1)(p, s, e) ** 2 - 1.0
        elif gauge == "norm":
            g = jnp.sqrt(jnp.sum(wq * vv**2) + 1e-12) - s
        else:
            g = jnp.sum(wq * xq * vv) - s
        return jnp.concatenate([r, con, jnp.atleast_1d(jnp.sqrt(gauge_w) * g)]) * jnp.sqrt(ws)
    def resid(p):
        out = jax.vmap(lambda e: jax.vmap(lambda s, ws: per_s(p, s, ws, e))(sq, wsq))(eg)
        return out.reshape(-1) / jnp.sqrt(eg.shape[0])
    return resid

def lbfgs_polish(resid_fn, params, maxiter=5000, log=None):
    """Minimise ||resid_fn(params)||^2 with SciPy L-BFGS-B on a fixed (deterministic) grid."""
    from scipy.optimize import minimize
    x0, unravel = ravel_pytree(params)
    vg = jax.jit(jax.value_and_grad(lambda x: jnp.sum(resid_fn(unravel(x)) ** 2)))
    def fun(x):
        v, g = vg(jnp.array(x))
        return float(v), np.array(g)
    res = minimize(fun, np.array(x0), jac=True, method="L-BFGS-B",
                   options=dict(maxiter=maxiter, maxfun=int(maxiter * 1.3), maxcor=50, ftol=0, gtol=1e-12))
    if log: print(log, "lbfgs", res.nit, res.fun, res.message, flush=True)
    return unravel(jnp.array(res.x)), [(res.nit, float(res.fun))]

# ------------------------------------------------------------------ latent-decoder baseline (parameter labels the task)
def mad_init(key, prob, ntask, zdim=4, width=32, depth=3):
    k1, k2, k3 = jax.random.split(key, 3)
    return {"u": mlp_init(k1, [1 + zdim] + [width] * depth + [1]), "c": mlp_init(k2, [zdim, 16, 1]),
            "z": 0.1 * jax.random.normal(k3, (ntask, zdim))}

def make_mad(prob, nq=24):
    """Decoder u(x; z) with one latent vector per training task, in the manner of an auto-decoder: each training task
    is a forward problem at a known parameter value. Returns u, c, phys(p, z, lam)."""
    xm, xh = (prob.a + prob.b) / 2, (prob.b - prob.a) / 2
    xq, wq = gauss(nq, prob.a, prob.b); e0 = jnp.zeros((0,))
    def u(p, x, z): return prob.bc(x) * mlp(p["u"], jnp.concatenate([jnp.array([(x - xm) / xh]), z]))[0]
    def c(p, z): return mlp(p["c"], z)[0]
    def phys(p, z, lam):
        cc = c(p, z) if prob.has_c else 0.0
        vv = jax.vmap(lambda x: u(p, x, z))(xq)
        vxx = jax.vmap(lambda x: jax.grad(jax.grad(u, 1), 1)(p, x, z))(xq)
        r = vxx + jax.vmap(lambda vi, x: prob.N(vi, lam, cc, x, e0))(vv, xq)
        return jnp.sum(wq * r**2) + prob.constraint(vv, wq, lam, cc) ** 2
    return u, c, phys

def mad_train(prob, seed=0, ntask=64, nit=20000, lr=2e-3, log=None):
    u, c, phys = make_mad(prob)
    lo, hi = prob.lam_range[0] / prob.lam_scale, prob.lam_range[1] / prob.lam_scale
    lams = jnp.linspace(lo, hi, ntask)
    p = mad_init(jax.random.PRNGKey(seed), prob, ntask)
    loss = lambda q: jnp.mean(jax.vmap(lambda z, l: phys(q, z, l))(q["z"], lams)) + 1e-4 * jnp.mean(q["z"] ** 2)
    opt = optax.adam(optax.exponential_decay(lr, max(nit // 8, 1), 0.6)); st = opt.init(p)
    @jax.jit
    def step(p, st):
        l, g = jax.value_and_grad(loss)(p)
        up, st = opt.update(g, st)
        return optax.apply_updates(p, up), st, l
    hist = []; t0 = time.time()
    for it in range(nit + 1):
        p, st, l = step(p, st)
        if it % max(nit // 20, 1) == 0:
            hist.append((it, float(l), time.time() - t0))
            if log: print(log, *hist[-1], flush=True)
    return p, lams, hist

def mad_adapt(prob, p, xs, ys, nsteps=2000, lr=1e-2, sigma=1.0):
    """Test-time adaptation of the latent vector and the parameter only (decoder frozen), on data misfit plus residual."""
    u, c, phys = make_mad(prob)
    lo, hi = prob.lam_range[0] / prob.lam_scale, prob.lam_range[1] / prob.lam_scale
    z0 = jnp.mean(p["z"], 0); opt = optax.adam(lr)
    def run(x, y):
        q = {"z": z0, "lam": jnp.array((lo + hi) / 2)}; st = opt.init(q)
        def loss(q):
            pred = jax.vmap(lambda xx: u(p, xx, q["z"]))(x)
            return jnp.mean((pred - y) ** 2) / sigma**2 + phys(p, q["z"], q["lam"])
        def body(carry, _):
            q, st = carry
            l, g = jax.value_and_grad(loss)(q)
            up, st = opt.update(g, st)
            return (optax.apply_updates(q, up), st), l
        (q, st), ls = jax.lax.scan(body, (q, st), None, length=nsteps)
        return q
    return jax.jit(jax.vmap(run))(xs, ys)
