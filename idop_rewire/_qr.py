"""Integral-space least squares, sign screening and per-target refits."""
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
from scipy.linalg import qr
from scipy.optimize import nnls

from ._fit import Target
from ._optim import solve


EPS=np.finfo(float).eps
FEAS=1.e-7  # feasibility check of the published solver

BUDGET = 1.e-11
FTOL = 1.e-14


class Retry(Exception):
    pass


def _check_condition(m):
    # Check numerical resolution of the *penalized* quadratic. Include the
    # scalar ridge in raw mode, or the penalty rows already appended in v0.4.
    A = m.X
    if m.ridge:
        A = np.concatenate((A,np.sqrt(m.ridge)*np.eye(A.shape[1])[1:]))
    if not np.isfinite(A).all() or not np.isfinite(m.y).all():
        raise Retry('nonfinite')
    s = np.linalg.svd(A,compute_uv=False)
    if len(s)<A.shape[1] or s[-1] <= np.sqrt(np.finfo(float).eps)*s[0]:
        raise Retry('unresolved_curvature')


def _check_solution(fit,m,G,h):
    if not fit.success:
        raise Retry('strict_failure')
    x = fit.x
    if not (np.isfinite(x).all() and np.isfinite(fit.fun) and
            np.isfinite(fit.multipliers).all()):
        raise Retry('nonfinite')
    if np.any(G@x-h < -1e-7) or np.any(np.abs(x)>m.limit+1e-7):
        raise Retry('infeasible')


def _branch_check(target):
    if len(target.trials)!=2:
        return
    a,b = (r[1] for r in target.trials.values())
    fa,fb = target.score(a.x)[0],target.score(b.x)[0]
    gap = fa-fb
    uncertainty = abs(fa-a.fun)+abs(fb-b.fun)+np.spacing(max(abs(fa),abs(fb)))
    if not np.isfinite(gap) or abs(gap)<=uncertainty or (gap<0)!=(a.fun<b.fun):
        raise Retry('ambiguous_sign_branch')


ERRORS = (RuntimeError, ArithmeticError, np.linalg.LinAlgError, Retry)


def integrated_hats(t, knots):
    """Integral of piecewise-linear cardinal functions at the observed EI."""
    widths = np.diff(knots)
    k = len(knots)
    j = np.arange(k-1)
    start = np.zeros((k,k))
    start[j+1,j] = start[j+1,j+1] = widths*.5
    start = start.cumsum(axis=0)
    seg = np.clip(knots.searchsorted(t,'right')-1,0,k-2)
    dx = t-knots[seg]
    right = dx*dx/(2*widths[seg])
    H = start[seg]
    i = np.arange(len(t))
    H[i,seg] += dx-right
    H[i,seg+1] += right
    return H


class Projector:
    def __init__(self, t, knots, rates):
        self.n = len(t)
        H = integrated_hats(t,knots)
        self.Q,R = qr(H,mode='economic',check_finite=False)
        # Column zero: integral of 1 (the drift). The others share this grid.
        self.bank = R @ np.column_stack((np.ones(len(knots)),rates))

    def project(self, target):
        n = self.n
        y = target.y[:n]
        v = self.Q.T @ y
        c = np.linalg.norm(y-self.Q@v)
        ix = np.r_[0, target.joint+1]
        A = self.bank[:,ix]/target.peak/target.norms
        # Keep the discarded orthogonal residual as a constant row.
        # Preserve all v0.4.0 spectral / balanced penalty rows unchanged.
        X = np.vstack((A,np.zeros((1,len(ix))),target.X[n:]))
        z = np.concatenate((v,[c],target.y[n:]))
        return SimpleNamespace(X=X,y=z,limit=target.limit,ridge=target.ridge)


class Proposal(NamedTuple):
    sign: int
    C: np.ndarray
    h: np.ndarray
    mu: np.ndarray
    x: np.ndarray
    cost: float

def propose(m,sm,G,h,cross):
    # X in this helper is a compact model. The proposals are not returned as weights.
    X=sm.X
    p=X.shape[1]
    H=X.T@X
    H.flat[p+1::p+1]+=m.ridge
    B=np.linalg.solve(np.linalg.cholesky(H),np.eye(p)).T
    x0=B@(B.T@(X.T@sm.y))
    lim=m.limit[2:]
    I=np.eye(p)[2:]
    C=np.vstack((G,I,-I))
    d=np.concatenate((h,-lim,-lim))
    A=C@B
    b=d-C@x0
    mat=np.vstack((A.T,b))
    scale=np.linalg.norm(mat,axis=0)
    if not np.all(scale > 0):
        raise Retry("degenerate_constraints")
    mat/=scale
    e=np.zeros(p+1)
    e[-1]=1.
    branches=[]
    for s in (1,-1):
        if s<0:
            mat[:,cross:len(G)]*=-1
            C=C.copy()
            C[cross:len(G)]*=-1
        u,dist=nnls(mat,e)
        if not dist>np.sqrt(EPS):
            raise ArithmeticError('singular LDP')
        mu=u/(scale*(dist*dist))
        z=mat[:-1]@u/(dist*dist)
        point=x0+B@z
        branches.append(Proposal(s,C,d,mu,point,float(z@z)))
    if not np.isfinite([v.cost for v in branches]).all():
        raise ArithmeticError('invalid LDP result')
    return sorted(branches,key=lambda v:v.cost)

def lower_bound(m,a):
    """Bound the opposite branch on its original data, including allowed constraint slack."""
    C,h,mu,x=a.C,a.h,a.mu,a.x
    X=m.X
    n,p=X.shape
    # Allow feasibility slack also on the box rows. Bound matrix product errors
    # by norm products and gamma(k). This is not interval arithmetic.
    loss,grad=m.score(x)
    slack=C@x-h
    r=grad-C.T@mu
    t=X[:,0]
    norm=np.linalg.norm
    t2=t@t
    # Minimize out unpenalized drift; remaining Schur complement >= ridge*I.
    q=r[1:]-(X[:,1:].T@t)*(r[0]/t2)
    # Normalized raw columns have norm ~1 (zero columns are excluded).
    eta=(n+p+len(h)+8)*EPS
    gamma=eta/(1-eta)
    scale=np.sqrt(p)*norm(x)+norm(m.y)
    mu1=mu.sum()
    gradient_pad=gamma*(scale+mu1+m.ridge*norm(x))
    correction=(abs(r[0])+gradient_pad)**2/t2
    correction+=(norm(q)+np.sqrt(p-1)*(1+1/np.sqrt(t2))*gradient_pad)**2/m.ridge
    margin=gamma*(scale**2+mu1*(np.sqrt(p)*norm(x)+np.max(abs(h)))+m.ridge*(x@x))
    return loss-mu@slack-FEAS*mu1-.5*correction-margin

def resolved_face(sm, a):
    # The LDP multiplier selects a face for screening; the original data
    # still determine the bound. Test only directions allowed by that face.
    on=a.mu>0
    B=a.C[on]
    p=len(a.x)
    if len(B) > p:
        return False
    _,s,V=np.linalg.svd(B,full_matrices=True)
    if len(s) and s[-1] <= np.sqrt(EPS)*s[0]:
        return False
    Z=V[len(s):].T
    if not Z.size:
        return True
    A=sm.X@Z
    singular=np.linalg.svd(A,compute_uv=False)
    if len(singular)<Z.shape[1]:
        return False
    return EPS*np.sum(sm.X*sm.X) <= BUDGET*singular[-1]**2

def original_qr(m):
    # Independent compression of the actual [X|y], not the idealized basis.
    R=np.linalg.qr(np.column_stack((m.X,m.y)),mode='r')
    return SimpleNamespace(X=R[:,:-1],y=R[:,-1],limit=m.limit,ridge=m.ridge)


def boundary(m, curves):
    return np.any(abs(curves[:, -1]) <= np.spacing(max(1., 2*m.span)))


def solve_small(m, sm, G, h):
    trial = solve(sm, G, h)
    _check_solution(trial, m, G, h)
    return trial


def both_signs(m, sm):
    def small(model, G, h, relaxed=False):
        if relaxed:
            raise Retry('relaxation')
        return solve_small(model, sm, G, h)

    weights = Target.weights(m, True, optimize=small)
    curves = m.effects(True, weights)
    if boundary(m, curves):
        raise Retry('full_grid')
    _branch_check(m)
    return (curves, False), "qr"


def one_branch(m, sm):
    G,h,ids=m.constraints(True)
    cross=ids.searchsorted(4)
    if cross==len(h):
        raise Retry('no_cross')
    a,b=propose(m,sm,G,h,cross)
    lower=lower_bound(m,b)
    if not np.isfinite(lower):
        raise Retry('no_bound')
    if a.sign<0:
        G[cross:]*=-1
    def check_value(w):
        # Direct evaluation in the original data. The bound lets even the
        # competing branch use the original solver's 1e-7 feasibility slack.
        value=m.score(w)[0]
        pad=(sum(m.X.shape)+8)*EPS*(np.sqrt(len(w))*np.linalg.norm(w)+np.linalg.norm(m.y))**2
        if not value+pad<lower:
            raise Retry('overlap')

    def candidate():
        # Comparing two rounded losses costs up to one ulp from final
        # rounding alone. Can even a one-ulp change sit inside ftol
        # with room for that uncertainty? Earlier dot products add error.
        if 2*np.spacing(m.score(a.x)[0])>=FTOL:
            raise Retry('loss_resolution')
        r=solve_small(m,sm,G,h)
        shadow=solve_small(m,original_qr(m),G,h)
        gap=np.max(abs(m.final[2:]*m.scale*(r.x[2:]-shadow.x[2:])))
        if not gap<=.5*BUDGET:
            raise Retry('shadow')
        check_value(r.x)
        m.trials[a.sign]=(ids,r)
        return m.unscale(r.x)

    def refit(condensed):
        if condensed:
            M,d=G,h
        else:
            M,d,all_ids=m.constraints(False)
            if a.sign<0:
                M[all_ids>=4]*=-1
            keep=np.isin(all_ids,np.r_[np.arange(4),4+m.plot])
            if not np.array_equal(M[keep],G) or not np.array_equal(d[keep],h):
                raise Retry('different_constraints')
        r=solve(m,M,d)
        if condensed:
            m.trials[a.sign]=(ids,r)
        if not (r.success and np.all(M@r.x-d>=-FEAS)):
            r=solve(m,M,d,True)
        _check_solution(r,m,M,d)
        check_value(r.x)
        return m.unscale(r.x)

    if resolved_face(sm, a):
        try:
            curves = m.effects(True, candidate())
            if not boundary(m, curves):
                return (curves, False), "face_qr"
        except ERRORS:
            pass
        m.trials.clear()
    try:
        curves = m.effects(True, refit(True))
        if not boundary(m, curves):
            return (curves, False), "one_sign"
    except (ArithmeticError, RuntimeError):
        if a.sign not in m.trials:
            raise
    return (m.effects(False, refit(False)), True), "one_sign"


def fit(m, bank, solver):
    """Use the original observation grid whenever a compact trial is inconclusive."""
    try:
        if solver == "raw" and not (m.direction and m.cap > 0 and m.ridge > 0
                                    and np.all(m.final[2:] > 0)):
            raise Retry("special_case")
        sm = bank.project(m)
        _check_condition(sm)
        if solver == "raw" and np.linalg.matrix_rank(m.X) < m.X.shape[1]:
            return one_branch(m, sm)
        return both_signs(m, sm)
    except ERRORS:
        m.trials.clear()
        return m.fit(), "original"
