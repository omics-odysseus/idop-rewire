"""Ordered terminal reduction over F2, with reconstruction in original coordinates."""
import numpy as np
from . import _glmy as gl

try:
    from . import _sweep
except ImportError:
    _sweep = None


def resolve(backend, n, degree):
    if backend not in ("auto", "python", "native"):
        raise ValueError("backend must be auto, python or native")
    if backend == "python":
        return backend
    if degree == 2 and n <= 128 and _sweep is not None:
        return "native"
    if backend == "native":
        raise RuntimeError("Native reduction requires the compiled kernel, max_dim=2 and at most 128 vertices")
    return "python"


def _terminal(labels,order,faces,alive,want,rows,method,stats):
    # A zero column of d2 supplies a cycle with one birth coordinate.
    # Store its original tag even if that class is killed at a later step.
    basis=method!='direct'
    keys=list(alive) if basis else list(range(len(faces)))
    ids=np.full(len(faces),-1,np.int32)
    ids[keys]=np.arange(len(keys),dtype=np.int32)
    starts=np.asarray([alive[i][0] if i in alive else -1. for i in keys],np.float64)
    uv,time=zip(*order)
    events,killed,work=_sweep.reduce(
        len(labels),np.asarray(uv,np.int32).tobytes(),np.asarray(time,np.float64).tobytes(),
        np.asarray(faces,np.int32).tobytes(),ids.tobytes(),starts.tobytes(),
        method=='quotient',want)
    if stats is not None:
        names=('columns','skipped','allowed_xor','missing_xor','pivots','tail_entries','missing')
        stats.append(dict(original_rows=len(faces),stored_rows=len(keys),
                          **dict(zip(names,map(int,work)))))
    def translate(z):
        return tuple(tuple(labels[v] for v in faces[i]) for i in gl._bits(z))
    for p,j,tail in events:
        chain=()
        if want:
            if basis:
                z=alive[keys[p]][1]
                for i in np.frombuffer(tail,dtype=np.int32):
                    z^=alive[keys[i]][1]
            else:
                z=1<<int(p)
                for i in np.frombuffer(tail,dtype=np.int32):
                    z^=1<<int(i)
            chain=translate(z)
        rows.append((2,float(starts[p]),time[j],chain))
    for i,(start,tag) in alive.items():
        if not killed[ids[i]]:
            rows.append((2,start,gl.inf,translate(tag) if want else ()))

def barcode(labels,edges,max_dim=2,max_paths=100_000,representatives=True,
            *,method='quotient',stats=None):
    if method not in ('direct','basis','quotient'):
        raise ValueError(method)
    n=len(labels)
    if _sweep is None:
        raise RuntimeError("Native kernel not installed")
    if (not isinstance(max_dim,gl.Integral) or max_dim!=2 or not isinstance(max_paths,gl.Integral)
            or max_paths<1 or n>128 or any(i==j for i,j in edges)):
        return gl.barcode(labels,edges,max_dim,max_paths,representatives)
    gl._limit(n,edges,max_dim,max_paths)
    rows=gl._components(labels,edges,representatives)
    _,sub=gl._core(n,edges)
    if sub:
        order=sorted(sub.items(),key=lambda e:(e[1],e[0]))
        faces,alive=[(u,) for u in range(n)],{}
        for k in (1,2):
            stream=order if k==1 else gl._extend(order,n,k)
            faces,alive=gl._reduce(k,stream,faces,alive,labels,representatives,False,rows)
        _terminal(labels,order,faces,alive,representatives,rows,method,stats)
    rows.sort(key=lambda r:r[:3])
    return rows
