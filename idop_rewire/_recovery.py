"""Restoration after joint failure with fixed background and admissible sources."""
from bisect import bisect_right
from collections import defaultdict
from functools import reduce
from itertools import chain
from operator import or_, xor
from ._routes import add, bits, ones, red, basis, cyclic, independent, insert, reduce_tag


def interval_search(solve,lo,hi):
    # With fixed removed arrows, feasible teams are nested. Equal endpoint minima
    # AND equal sets of all minimizers therefore certify the whole interval.
    ans={}
    def at(t):
        if t not in ans:ans[t]=solve(t)
        return ans[t]
    def partition(a,b):
        if at(a)==at(b):
            yield a,b,at(a)
        else:
            mid=(a+b)//2
            yield from partition(a,mid)
            yield from partition(mid+1,b)
    records=[]
    for a,b,result in partition(lo,hi):
        if records and records[-1][2]==result:
            records[-1]=(records[-1][0],b,result)
        else:records.append((a,b,result))
    return records


def smallest(q,spaces,must=()):
    """All minimum-cardinality teams via separating linear functionals."""
    if not q:return ((),)
    # A functional killing every selected column, but evaluating to one on q,
    # certifies a required hit. Branch only on sources detected by this check.
    seed=tuple(sorted(must))
    G={u:tuple(P.values()) for u,P in spaces.items() if P}
    base={}
    for u in seed:
        for v in G[u]:add(base,v)
    if not red(base,q):return (seed,)
    available=tuple(sorted(G.keys()-set(seed)))
    def branch(P,pool,team,left):
        rem=red(P,q)
        if not rem:
            yield tuple(sorted(team))
            return
        if not left:return
        # Back through the triangular system to build a dual certificate.
        y=rem&-rem
        for p in sorted(P):
            if (P[p]&y).bit_count()&1:
                y|=1<<(p-1)
        touched=[u for u in pool if any((x&y).bit_count()&1 for x in G[u])]
        off=set()
        for u in touched:
            off.add(u)
            M=P.copy()
            for x in G[u]:add(M,x)
            if left==1:
                if not red(M,q):
                    yield tuple(sorted(team+(u,)))
            else:
                yield from branch(M,tuple(g for g in pool if g not in off),team+(u,),left-1)
    # Monotonicity supplies a finite bound and rules out infeasible searches.
    full=base.copy()
    for u in available:
        for x in G[u]:add(full,x)
    if red(full,q):return ()
    for d in range(1,len(available)+1):
        result=tuple(sorted(branch(base,available,seed,d)))
        if result:return result
    raise AssertionError('a feasible team was missed')


def boundaries(g,gone,end):
    ids=[e for e in range(g.start[end+1]) if e not in gone]
    E=[g.edges[e] for e in ids]
    return [(g.ts[ids[edge]],bits(ids[a] for a in support)) for edge,support in independent(E,g.n)]


class Background:
    """Reuse incident masks and the pre-birth cycle space within an event."""
    def __init__(self,g,ev,k):
        i,j,b=ev[:3]
        self.Y=[(0,x)for x in cyclic(g,g.start[b],{i,j})]
        self.ban={i,j,k}
        self.inc=[0]*g.n
        self.outs=[0]*g.n
        self.extra=[]
        self.banned=self.free=self.built=0
        self.lower=g.start[b+1]

    def extend(self,g,N):
        for e in range(self.built,N):
            u,v=g.edges[e]
            bit=1<<e
            self.inc[u]|=bit
            self.inc[v]|=bit
            if u in self.ban or v in self.ban:self.banned|=bit
            elif e<self.lower:self.free|=bit
            else:
                self.outs[u]|=bit
                self.extra.append((g.ts[e],e,u))
        self.built=max(self.built,N)


class Recovery:
    def __init__(self,g,ev,k,gone,lo,hi,raw=None,bg=None,*,coordinates_only=False):
        i,j,b,_,path,_=ev
        self.g,self.lo,self.hi=g,lo,hi
        self.z=bits(path)
        self.lower=H=g.start[b+1]
        self.upper=N=g.start[hi+1]
        assert not gone or (min(gone)>=H and max(gone)<g.start[lo+1])
        self.stop=hi+1
        self.evals=0
        self.raw=raw if raw is not None else boundaries(g,gone,hi)
        bg=bg if bg is not None else Background(g,ev,k)
        bg.extend(g,N)
        self.Y=bg.Y
        self.banned=bg.banned
        self.free=bg.free
        # Removed edges are after birth. Neither filtered boundaries nor
        # the old target use them, so spare bits in the masks are inert.
        self.inc=inc=bg.inc
        self.outs=outs=bg.outs
        self.extra=[x for x in bg.extra if x[0]<=hi and x[1] not in gone]
        self.first,pf=self.earliest(0)
        self.anchors={}
        self.forced={}
        if self.first==self.stop:return
        if coordinates_only:
            self.coordinates()
            return
        ids=list(ones(pf))
        for u in sorted({u for e in ids for u in g.edges[e]}):
            until=self.earliest(inc[u])[0]
            if until>self.first:
                self.anchors[u]=until
                if pf&outs[u]:
                    last=self.earliest(outs[u])[0]
                    assert self.first<=last<=until
                    if last>self.first:self.forced[u]=last
        self.coordinates()

    def earliest(self,extra_mask):
        """First representative avoiding a prescribed coordinate set, or stop."""
        ban=self.banned|extra_mask
        free=self.z
        need=free&ban
        if not need:return self.lo,free
        P={}
        for t,x in chain(self.Y,self.raw):
            if t>self.hi:break
            a=x&ban
            while a:
                p=a.bit_length()
                item=P.get(p)
                if not item:
                    P[p]=(a,x)
                    if need.bit_length()==p:
                        while need and (row:=P.get(need.bit_length())):
                            need^=row[0]
                            free^=row[1]
                        if not need:
                            assert not free&ban
                            return max(self.lo,t),free
                    break
                a^=item[0]
                x^=item[1]
        return self.stop,0

    def coordinates(self):
        # Quotient by old selectable edges and the background. Later independent
        # pivots retain a birth coordinate until the corresponding filtration level.
        keep=~self.free
        P={}
        times=[]
        for t,v in chain(self.Y,self.raw):
            if t>self.hi:break
            v&=keep
            while v:
                i=v.bit_length()-1
                if i not in P:
                    if t>self.first:
                        mark=1<<len(times)
                        times.append(t)
                    else:mark=0
                    P[i]=(v^(1<<i),mark)
                    break
                v^=P[i][0]^(1<<i)
        high=len(times)
        coord=[]
        for i in range(self.upper):
            if i in P:
                v,c=P[i]
                for j in ones(v):c^=coord[j]
            elif self.free>>i&1:
                c=0
            else:
                c=1<<high
                high+=1
            coord.append(c)
        self.target=reduce(xor,(coord[i] for i in ones(self.z)),0)
        self.ids=[e for t,e,u in self.extra if coord[e]]
        self.cols=[(t,u,coord[e]) for t,e,u in self.extra if coord[e]]
        self.times=times

    def minimum(self,t):
        self.evals+=1
        if t<self.first:return ()
        off=bisect_right(self.times,t)
        q=self.target>>off
        spaces=defaultdict(dict)
        for when,u,v in self.cols:
            if when>t:break
            if x:=v>>off:add(spaces[u],x)
        result=smallest(q,spaces,[u for u,end in self.forced.items() if t<end])
        assert result and len(result)==len(set(result))
        return result

    def stages(self):
        if self.first==self.stop:return [(self.lo,self.hi,(),(),())]
        out=[]
        if self.first>self.lo:out.append((self.lo,self.first-1,(),(),()))
        for a,b,teams in interval_search(self.minimum,self.first,self.hi):
            pts=sorted({a,b+1}|{x for x in chain(self.anchors.values(),self.forced.values()) if a<x<=b})
            for t,u in zip(pts,pts[1:]):
                must=tuple(i for i,end in self.forced.items() if end>t)
                anchors=tuple(i for i,end in self.anchors.items() if end>t)
                assert all(set(must)<=set(y) for y in teams)
                out.append((t,u-1,teams,must,anchors))
        return out

def graph_without(g,ev,k,t,removed):
    i,j,b=ev[:3]
    cut={i,j,k}
    L,H=g.start[b],g.start[b+1]
    P=basis(cyclic(g,L,{i,j}))
    arcs={}
    nxt=defaultdict(list)
    eligible={}
    for a,(u,v) in enumerate(g.edges[:g.start[t+1]]):
        if a in removed:
            continue
        arcs[u,v]=a
        nxt[u].append((v,a))
        if u not in cut and v not in cut:
            if a<H:add(P,1<<a)
            else:eligible[a]=u
    missing={}
    for (u,v),a in arcs.items():
        for w,c in nxt[v]:
            x=(1<<a)^(1<<c)
            if w!=u:
                shortcut=arcs.get((u,w))
                if shortcut is None:
                    if (u,w) not in missing:
                        missing[u,w]=x
                        continue
                    x ^= missing[u,w]
                else:
                    x ^= 1<<shortcut
            add(P,x)
    z=red(P,bits(ev[4]))
    assert z
    return z,P,eligible

def dispensable(q,G,t):
    indices = ones
    def ok(s):
        return not red(basis(v for u in indices(s) for v in G.get(u,{}).values()),q)
    assert ok(t)
    return sum(1<<u for u in indices(t) if ok(t^(1<<u)))
