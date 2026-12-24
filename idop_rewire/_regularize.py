"""Conditional noise and quadratic penalties for the original qdODE design."""
import numpy as np
from ._fit import Target


def variance(t, values):
    """Within-EI pure error for replicated designs; otherwise use adjacent linear contrasts."""
    start = np.r_[0, np.flatnonzero(np.diff(t)>0)+1]
    n = np.diff(np.r_[start, len(t)])
    x = t[start]
    if len(n) == len(t):
        means = values
    else:
        index = np.repeat(np.arange(len(n)), n)
        delta = values - values[start][index]
        offsets = np.add.reduceat(delta, start, axis=0)/n[:, None]
        if len(n) < 3 or np.all(n > 1):
            residual = delta - offsets[index]
            return np.einsum("ij,ij->j", residual, residual)/(len(t)-len(n))
        means = values[start] + offsets
    if len(x) < 3:
        return np.full(values.shape[1], np.nan)
    a = (x[2:]-x[1:-1])/(x[2:]-x[:-2])
    den = 1/n[1:-1] + a*a/n[:-2] + (1-a)**2/n[2:]
    d = (means[1:-1]-means[2:])-a[:,None]*(means[:-2]-means[2:])
    return np.mean(d*d/den[:,None], axis=0)


def dimension(matrix):
    """Participation ratio of drift-adjusted, unit-length source columns."""
    t = matrix[:,0]
    x = matrix[:,2:]
    z = x - np.outer(t, (t@x)/(t@t))
    norm = np.linalg.norm(z, axis=0)
    keep = norm > np.finfo(float).eps*max(z.shape)
    if not keep.any():
        return 0.
    z = z[:,keep]/norm[keep]
    gram = z.T@z
    return np.trace(gram)**2/np.sum(gram**2)


def spectral(m,v):
    t,Z = m.X[:,0], m.X[:,1:]
    q = t/(t@t)
    U,d,V = np.linalg.svd(Z-np.outer(t,q@Z),full_matrices=False)
    keep = d>np.finfo(float).eps*max(Z.shape)*d[0]
    a = U[:,keep].T@(m.y-t*(q@m.y))
    signal = max(float(a@a)-keep.sum()*v,0.)
    power = d*d
    lam = power.sum()*(v/(v+signal))
    if not lam:
        return None
    return np.sqrt(lam*(lam/(power+lam)))[:,None]*V


def balance(m,v):
    """Separate common and contrast endpoint directions, leaving drift unpenalized."""
    t,own = m.X[:,:2].T
    f = m.final[2:]
    p = len(f)
    if p<2 or np.any(f<=0):
        return None
    H = np.column_stack([own,m.X[:,2:]/f])
    H -= np.outer(t,(t@H)/(t@t))
    q,Z = H[:,0],H[:,1:]
    U,s,_ = np.linalg.svd(Z,full_matrices=False)
    rank = int((s>np.finfo(float).eps*max(Z.shape)*s[0]).sum())
    if rank<2:
        return None
    U = U[:,:rank]
    u = q-U@(U.T@q)
    info = u@u
    score = (u@m.y)**2/(info*v) if info>np.finfo(float).eps*(q@q) else 0.
    c = Z.sum(axis=1)/np.sqrt(2*p)
    strength = c@c
    if not strength:
        return None
    energy = max((c@m.y/strength)**2-v/strength,0.)
    common = v/(4*v+energy)
    contrast = v/max(2*v,energy)
    R = np.zeros((p+1,p+1))
    R[0,0] = np.sqrt((q@q)/max(1.,score))
    root = np.sqrt(2*contrast)
    R[1:,1:] = (root*np.eye(p)+(np.sqrt(2*common)-root)/p)*f
    return R


def exact_weights(m):
    w,_,rank,s = np.linalg.lstsq(m.X,m.y,rcond=None)
    if rank<len(w):
        return None
    tol = np.finfo(float).eps*max(m.X.shape)
    if np.linalg.norm(m.X@w-m.y)>tol*(s[0]*np.linalg.norm(w)+np.linalg.norm(m.y)):
        return None
    G,h,ids = m.constraints(False)
    val,own = G@w,ids<4
    if np.any(val[own]<h[own]-1e-9) or np.any(np.abs(w)>m.limit+1e-9):
        return None
    if np.all(val[~own]>=-1e-9) or np.all(val[~own]<=1e-9):
        return w


class Regularized(Target):
    def __init__(self,*args,solver,noise):
        super().__init__(*args)
        self.branch = "raw"
        self.exact = None
        self.effective_dim = dimension(self.X)
        v = noise/self.scale**2
        if not np.isfinite(v):
            return
        if v==0.:
            self.exact = exact_weights(self)
            if self.exact is not None:
                self.ridge = 0.
                self.branch = "exact"
            return
        R = balance(self,v) if solver=="balanced" else None
        if R is None:
            R = spectral(self,v)
            if R is None:
                return
            self.branch = "spectral"
        else:
            self.branch = "balanced"
        self.ridge = 0.
        self.X = np.vstack((self.X,np.pad(R,((0,0),(1,0)))))
        self.y = np.r_[self.y,np.zeros(len(R))]

    def weights(self,condensed):
        if self.exact is not None:
            return self.exact*self.scale/(self.peak*self.norms)
        return super().weights(condensed)
