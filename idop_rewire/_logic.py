"""Prime recovery rules via dual elimination and minimal hitting sets."""
from bisect import bisect_right
from collections import defaultdict
from functools import reduce
from operator import or_
from ._zdd import transpose, sort_family
from ._routes import add, insert, reduce_tag, ones as indices


def active(q,G):
    """Basis coordinates on the fundamental-circuit component of q."""
    B={}; owners=[]; deps=[]
    for u in sorted(G):
        for v in G[u].values():
            b=1<<len(owners)
            z=insert(B,v,b)
            if z is None: owners.append(u)
            elif z!=b: deps.append((u,z^b))
    rest,goal=reduce_tag(B,q)
    assert not rest
    use=goal
    while True:
        before=use
        for u,m in deps:
            if m&use: use|=m
        if use==before: break
    cols=[(owners[j],1<<j) for j in indices(use)] + [(u,m) for u,m in deps if m&use]
    return goal,cols,use.bit_count()


def powers(x):
    z=0
    while True:
        yield z
        if z==x:break
        z=(z-x)&x

def minfill(scopes):
    scopes=set(scopes)
    while scopes:
        mask=reduce(or_,scopes)
        adj={b:reduce(or_,(s for s in scopes if b&s)) for b in (1<<i for i in indices(mask))}
        def score(b):
            a=adj[b]
            return (sum((a&~adj[1<<i]).bit_count() for i in indices(a)),a.bit_count(),b)
        b=min(adj,key=score)
        nxt=adj[b]^b
        yield b,nxt
        scopes={s for s in scopes if not s&b}
        if nxt:scopes.add(nxt)

def prune(items):
    # Sorted antichain; sets of the same cardinality cannot subsume one another.
    vals=set(items)
    if 0 in vals:return (0,)
    if len(vals)<2:return tuple(vals)
    groups=defaultdict(list)
    for x in vals:groups[x.bit_count()].append(x)
    keep=[]
    for size in sorted(groups):
        batch=[]
        for x in groups[size]:
            for y in keep:
                if x&y==y:break
            else:batch.append(x)
        keep.extend(batch)
    return tuple(keep)

def conjunction(args):
    return prune(x for seq in args for x in seq)

def disjunction(args):
    acc=(0,)
    for seq in sorted(args,key=len):
        if not seq:return ()
        if seq==(0,):continue
        if acc==(0,):acc=seq
        else:acc=prune(u|v for u in acc for v in seq)
    return acc

cuts=(),(0,),conjunction,disjunction,lambda m:(m,)

def order(scopes,q):
    scopes=set(scopes)
    while scopes:
        mask=reduce(or_,scopes)
        adj={b:reduce(or_,(s for s in scopes if b&s)) for b in (1<<i for i in indices(mask))}
        def score(b):
            a=adj[b]
            return (bool(b&q),sum((a&~adj[1<<i]).bit_count() for i in indices(a)),a.bit_count(),b)
        b=min(adj,key=score)
        nxt=adj[b]^b
        yield b,nxt
        scopes={s for s in scopes if not s&b}
        if nxt:scopes.add(nxt)

def optimized(q,C,scheme=cuts):
    # Monotone circuit for availability: for every dual y with y.q=1,
    # at least one available source has a column detected by y.
    D=defaultdict(int)
    for g,m in C:D[m]|=1<<g
    factors=[]
    yes,no,all_of,any_of,clause=scheme
    for m,msk in D.items():
        hit=clause(msk)
        factors.append((m,{z:hit if z.bit_count()%2 else no for z in powers(m)}))
    factors.append((q,{z:no if z.bit_count()%2 else yes for z in powers(q)}))
    # Actual dual witnesses with a single nonzero coordinate give valid clauses
    # before elimination. Any partial clause containing one can be absorbed.
    seeds=prune(reduce(or_,(m for v,m in D.items() if v&(1<<i)),0) for i in indices(q))
    scopes=[s for s,_ in factors]
    steps=list(order(scopes,q))
    bound=max(s.bit_count() for s in scopes)
    if max(m.bit_count() for _,m in steps)>bound:
        base=list(minfill(scopes))
        if max(m.bit_count() for _,m in steps)>max(m.bit_count() for _,m in base):steps=base
    for bit,nxt in steps:
        outside=~(bit|nxt)
        group=[(s,t) for s,t in factors if not s&outside]
        factors=[(s,t) for s,t in factors if s&outside]
        def combine(z):
            seq=[t[z&s] for s,t in group]
            out=any_of(seq)
            return tuple(x for x in out if not any(x&y==y for y in seeds))
        factors.append((nxt,{z:all_of([combine(z),combine(z|bit)]) for z in powers(nxt)}))
    return all_of((seeds,any_of([t[0] for s,t in factors])))


def solve(q,G):
    goal,C,dim=active(q,G)
    H=sort_family(optimized(goal,C))
    T=transpose(H)
    return H,T,dim,len(set(u for u,m in C))


def components(edges):
    comps=[]
    for m in edges:
        separate=[]
        for c in comps:
            if c&m:m|=c
            else:separate.append(c)
        comps=separate+[m]
    return sort_family(comps)

def tree(H,T):
    universe=reduce(or_,H)
    assert universe==reduce(or_,T)
    if universe.bit_count()==1:return universe
    for op,F in [('AND',H),('OR',T)]:
        blocks=components(F)
        if len(blocks)>1:
            def proj(fam,b):
                return sort_family(prune(x&b for x in fam if x&b))
            return op,[tree(proj(H,b),proj(T,b)) for b in blocks]
    # Non-read-once core. Keep the shorter exact residual, allowing repeated labels.
    a,b,F=min([('AND','OR',H),('OR','AND',T)],key=lambda r:sum(map(int.bit_count,r[2])))
    return a,[(b,[1<<i for i in indices(m)]) for m in F]

def render(node,names):
    if isinstance(node,int):return names[node.bit_length()-1]
    op,sub=node
    def term(child):
        text=render(child,names)
        return '('+text+')' if not isinstance(child,int) and op!=child[0] else text
    return (' '+op+' ').join(term(x) for x in sub)

def quotient(R,t):
    off=bisect_right(R.times,t)
    G=defaultdict(dict)
    for when,g,v in R.cols:
        if when>t:break
        if x:=v>>off:add(G[g],x)
    return R.target>>off,G


def names(g,m,sep='+'):
    return sep.join(g.names[j] for j in indices(m))

def signature(g,H):
    return ' AND '.join(('('+names(g,h,' OR ')+')') if h.bit_count()>1 else names(g,h) for h in H)

def changes(R):
    t=R.first
    expires={}
    previous=set()
    while t<=R.hi:
        q,G=quotient(R,t)
        H,T,rank,used=solve(q,G)
        # A clause is lost when recovery first works with all its members forbidden.
        for h in H:
            if h not in expires:
                mask=sum(R.outs[u] for u in indices(h))
                expires[h]=R.earliest(mask)[0]
        after=min(expires[h] for h in H)
        assert after>t and previous!=set(H)
        if previous:
            assert {h for h in previous if expires[h]>t}==previous.intersection(H)
        yield t,after-1,H,T
        t=after
        previous=set(H)

def span(g,a,b,lo,hi):
    L=g.levels
    right = L[b+1] if b+1<len(L) else float("inf")
    limit = L[hi+1] if hi+1<len(L) else float("inf")
    return dict(start=a,end=b,layers=b-a+1,threshold=L[a],until_exclusive=right,
              layer_fraction=(b-a+1)/(hi-lo+1),weight_fraction=(right-L[a])/(limit-L[lo]) if hi+1<len(L) else None,
              left_boundary=int(a==lo),right_boundary=int(b==hi))
