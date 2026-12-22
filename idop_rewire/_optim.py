"""SLSQP for a fixed linear inequality matrix. Adapter based on SciPy (see LICENSE)."""
import numpy as np
import scipy
from scipy.optimize import Bounds, OptimizeResult, minimize

# The private reverse-communication interface is specific to the tested SciPy build.
_slsqp = None
if scipy.__version__ == '1.16.3':
    try:
        from scipy.optimize._slsqplib import slsqp as _slsqp
    except ImportError:
        pass


def _public(model, G, h, tol, iters):
    X, y, ridge = model.X, model.y, model.ridge
    prev = residual = None

    def loss(w):
        nonlocal prev, residual
        prev = w.copy()
        residual = X @ w
        residual -= y
        return (residual @ residual + ridge*(w[1:] @ w[1:]))/2

    def gradient(w):
        if prev is None or not np.array_equal(prev, w):
            loss(w)
        g = X.T @ residual
        g[1:] += ridge*w[1:]
        return g

    cons = {'type': 'ineq', 'fun': lambda w: G @ w - h, 'jac': lambda w: G}
    return minimize(loss, np.zeros(len(model.limit)), method='SLSQP', jac=gradient,
                    constraints=[cons] if len(h) else [], bounds=Bounds(-model.limit, model.limit),
                    options={'ftol': tol, 'maxiter': iters})


def solve(model, G, h, relaxed=False):
    m, n = G.shape
    tol, iters = (1.e-9, 2000) if relaxed else (1.e-14, 1000)
    if _slsqp is None or not m or not np.all(model.limit > 0):
        return _public(model, G, h, tol, iters)

    # No equality constraints; use SciPy 1.16.3's workspace dimensions with meq=0.
    state = dict(alpha=0., f0=0., gs=0., h1=0., h2=0., h3=0., h4=0., t=0., t0=0.,
                 acc=tol, tol=10*tol, exact=0, inconsistent=0, reset=0, iter=0,
                 itermax=iters, line=0, m=m, meq=0, mode=0, n=n)
    upper = np.where(np.isfinite(model.limit), model.limit, np.nan)
    lower = -upper
    normals = np.array(G, dtype=np.float64, order='F', copy=True)
    x = np.zeros(n)
    mult = np.zeros(m + 2*n + 2)
    index = np.zeros(len(mult), np.int32)
    work = np.zeros(n*(n+1)//2 + 3*m*n + 9*m + 8*n*n + 35*n + 28)
    X, y, ridge = model.X, model.y, model.ridge
    XT = X.T
    residual = -y
    value = (residual @ residual)/2
    grad = XT @ residual
    slack = -h
    previous = x.copy()
    while True:
        _slsqp(state, value, grad, normals, slack, x, mult, lower, upper, work, index)
        mode = state['mode']
        if mode == 1:
            previous[:] = x
            np.matmul(X, x, out=residual)
            residual -= y
            value = (residual @ residual + ridge*(x[1:] @ x[1:]))/2
            np.matmul(G, x, out=slack)
            slack -= h
        elif mode == -1:
            if not np.array_equal(previous, x):
                np.matmul(X, x, out=residual)
                residual -= y
            np.matmul(XT, residual, out=grad)
            grad[1:] += ridge*x[1:]
        else:
            return OptimizeResult(x=x, fun=value, success=(mode == 0), multipliers=mult[:m].copy())
