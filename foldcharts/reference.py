"""Reference solution curves computed by classical methods (closed form, quadrature, finite differences)."""
import numpy as np
from scipy.integrate import solve_ivp, solve_bvp, quad
import scipy.sparse as sp
import scipy.sparse.linalg as spla

# ---------------- 1D Bratu: u'' + lam e^u = 0, u(0)=u(1)=0 (closed form) ----------------
def bratu1d_lam(theta):
    return theta**2 / (2 * np.cosh(theta / 4) ** 2)

def bratu1d_u(theta, x):
    theta = np.asarray(theta)[..., None]
    return -2 * np.log(np.cosh((x - 0.5) * theta / 2) / np.cosh(theta / 4))

def bratu1d_theta_from_umax(um):
    return 4 * np.arccosh(np.exp(um / 2))

BRATU1D_THETA_FOLD = 4.798714561  # root of tanh(theta/4) * theta/4 = 1
BRATU1D_LAM_FOLD = bratu1d_lam(BRATU1D_THETA_FOLD)

# ---------------- perturbed Gelfand: u'' + lam exp(u/(1+eps u)) = 0 ----------------
def gelfand_f(u, eps):
    return np.exp(u / (1 + eps * u))

def gelfand_lam(A, eps):
    """Time map: lam(A) for the positive symmetric solution with max A."""
    F = lambda u: quad(lambda v: gelfand_f(v, eps), 0, u, epsabs=1e-13, epsrel=1e-13)[0]
    FA = F(A)
    # substitution u = A - t^2 removes the endpoint singularity
    integrand = lambda t: 2 * t / np.sqrt(max(FA - F(A - t * t), 1e-300))
    I = quad(integrand, 0, np.sqrt(A), epsabs=1e-11, epsrel=1e-11, limit=200)[0]
    return 2 * I**2

def gelfand_u(A, eps, lam, x):
    """Profile by integrating from the centre x=1/2 outward."""
    r = np.abs(np.asarray(x) - 0.5)
    sol = solve_ivp(lambda t, y: [y[1], -lam * gelfand_f(y[0], eps)], [0, 0.5], [A, 0.0],
                    dense_output=True, rtol=1e-11, atol=1e-12)
    return sol.sol(r)[0]

# ---------------- 2D Bratu on the unit square, 5-point FD + pseudo-arclength ----------------
class Bratu2DFD:
    def __init__(self, n=64):
        self.n = n; h = 1.0 / n; self.h = h
        m = n - 1
        T = sp.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(m, m)) / h**2
        I = sp.identity(m)
        self.L = (sp.kron(I, T) + sp.kron(T, I)).tocsc()
        self.m = m
        g = np.arange(1, n) * h
        self.xg, self.yg = np.meshgrid(g, g, indexing="ij")

    def F(self, u, lam):
        return self.L @ u + lam * np.exp(u)

    def continuation(self, ds=0.05, nsteps=400, umax_stop=8.0):
        """Returns list of (lam, u_vec). Norm for arclength: grid L2 for u plus |lam|."""
        N = self.m**2; h = self.h
        u = np.zeros(N); lam = 0.0
        # initial tangent: L du + dlam = 0
        du = spla.spsolve(self.L, -np.ones(N)); dl = 1.0
        nrm = np.sqrt(h * h * du @ du + dl * dl); du /= nrm; dl /= nrm
        out = [(lam, u.copy())]
        for _ in range(nsteps):
            step = ds
            while True:
                up = u + step * du; lp = lam + step * dl
                ok = False
                for it in range(12):
                    E = np.exp(np.minimum(up, 50.0))
                    r = self.L @ up + lp * E
                    g = h * h * du @ (up - u) + dl * (lp - lam) - step
                    J = self.L + sp.diags(lp * E)
                    A = sp.bmat([[J, sp.csc_matrix(E[:, None])],
                                 [sp.csc_matrix(h * h * du[None, :]), sp.csc_matrix([[dl]])]]).tocsc()
                    sol = spla.spsolve(A, -np.concatenate([r, [g]]))
                    up += sol[:-1]; lp += sol[-1]
                    if np.sqrt(h * h * sol[:-1] @ sol[:-1] + sol[-1] ** 2) < 1e-10:
                        ok = True
                        break
                if ok:
                    break
                step /= 2
                if step < 1e-4:
                    raise RuntimeError("Newton failed in continuation")
            ndu = (up - u); ndl = lp - lam
            nrm = np.sqrt(h * h * ndu @ ndu + ndl * ndl)
            du, dl = ndu / nrm, ndl / nrm
            u, lam = up, lp
            out.append((lam, u.copy()))
            if u.max() > umax_stop:
                break
        return out

    def interp(self, u, pts):
        """Bilinear interpolation of the grid function at points [k,2]."""
        from scipy.interpolate import RegularGridInterpolator
        n = self.n
        full = np.zeros((n + 1, n + 1)); full[1:n, 1:n] = u.reshape(self.m, self.m)
        g = np.linspace(0, 1, n + 1)
        return RegularGridInterpolator((g, g), full, method="cubic")(pts)

# ---------------- Jeffery-Hamel: h'' + 4 a^2 h + h^2 = c, h(+-1)=0, int h = R ----------------
JH_ALPHA = 0.1

def _cum(g, X):
    return np.concatenate([[0], np.cumsum((g[1:] + g[:-1]) / 2 * np.diff(X))])

def jh_solve(h_guess, c_guess, X, R=None, amp=None, al=JH_ALPHA):
    """Solve with one of two closing conditions: flux R or odd moment amp."""
    if R is not None:
        f = lambda x, y, p: np.vstack([y[1], p[0] - 4 * al**2 * y[0] - y[0] ** 2, y[0]])
        bc = lambda ya, yb, p: np.array([ya[0], yb[0], ya[2], yb[2] - R])
        y0 = np.vstack([h_guess, np.gradient(h_guess, X), _cum(h_guess, X)])
    elif amp is not None:
        f = lambda x, y, p: np.vstack([y[1], p[0] - 4 * al**2 * y[0] - y[0] ** 2, y[0], x * y[0]])
        bc = lambda ya, yb, p: np.array([ya[0], yb[0], ya[2], ya[3], yb[3] - amp])
        y0 = np.vstack([h_guess, np.gradient(h_guess, X), _cum(h_guess, X), _cum(X * h_guess, X)])
    else:
        raise ValueError('give R or amp')
    s = solve_bvp(f, bc, X, y0, p=[c_guess], tol=1e-8, max_nodes=100000)
    if not s.success:
        raise RuntimeError("jh_solve failed: " + s.message)
    return s

def jh_sym_h0(h0, h_guess, c_guess, Xh, al=JH_ALPHA):
    """Symmetric solution on [0,1] with prescribed centre value; returns sol with y=[h,h',int_0^x h]."""
    f = lambda x, y, p: np.vstack([y[1], p[0] - 4 * al**2 * y[0] - y[0] ** 2, y[0]])
    bc = lambda ya, yb, p: np.array([ya[0] - h0, ya[1], yb[0], ya[2]])
    y0 = np.vstack([h_guess, np.gradient(h_guess, Xh), _cum(h_guess, Xh)])
    s = solve_bvp(f, bc, Xh, y0, p=[c_guess], tol=1e-8, max_nodes=100000)
    if not s.success:
        raise RuntimeError("jh_sym_h0 failed: " + s.message)
    return s

def jh_curves(xs, h0_max=20.0, amp_max=3.0, n_sym=400, n_asym=241, al=JH_ALPHA):
    """Tabulate the symmetric branch (param by centre value) and the asymmetric branch (param by odd moment).
    Returns dict with arrays h [n, len(xs)], hp_wall (h'(-1), -h'(1)), R, c for each branch."""
    Xh = np.linspace(0, 1, 401)
    out = {}
    H, R, C, SH = [], [], [], []
    g = None; c = 0.0
    for h0 in np.linspace(0, h0_max, n_sym + 1)[1:]:
        s = jh_sym_h0(h0, h0 * (1 - Xh**2) if g is None else g * h0 / g[0], c if g is not None else -2 * h0, Xh)
        y = s.sol(Xh); g = y[0]; c = s.p[0]
        ya = s.sol(np.abs(xs))
        H.append(ya[0]); R.append(2 * y[2][-1]); C.append(c); SH.append([-y[1][-1], -y[1][-1]])
    out["sym"] = dict(h=np.array(H), R=np.array(R), c=np.array(C), shear=np.array(SH), coord=np.linspace(0, h0_max, n_sym + 1)[1:])
    # locate pitchfork: wall shear zero on the symmetric branch
    sh = out["sym"]["shear"][:, 0]; i = np.where(sh[:-1] * sh[1:] < 0)[0][0]
    t = sh[i] / (sh[i] - sh[i + 1]); h0c = out["sym"]["coord"][i] * (1 - t) + out["sym"]["coord"][i + 1] * t
    X = np.linspace(-1, 1, 801)
    sc = jh_sym_h0(h0c, h0c * (1 - Xh**2), out["sym"]["c"][i], Xh)
    hs = sc.sol(np.abs(X))[0]; hps = np.sign(X) * sc.sol(np.abs(X))[1]
    out["pitchfork"] = dict(h0=h0c, R=2 * sc.sol(1.0)[2], c=sc.p[0])
    amps = np.linspace(0, amp_max, (n_asym + 1) // 2)[1:]
    H, R, C, SH = [], [], [], []
    g = hs + (amps[0] / np.trapezoid(X * hps, X)) * hps; c = sc.p[0]
    for a in amps:
        s = jh_solve(g, c, X, amp=a); y = s.sol(X); g = y[0]; c = s.p[0]
        ya = s.sol(xs)
        H.append(ya[0]); R.append(y[2][-1]); C.append(c); SH.append([y[1][0], -y[1][-1]])
    H = np.array(H); R = np.array(R); C = np.array(C); SH = np.array(SH)
    out["asym"] = dict(h=H, R=R, c=C, shear=SH, coord=amps)
    return out
