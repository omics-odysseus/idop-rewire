"""Packed F2 columns, independent path boundaries, and paired node events."""
from array import array
from bisect import bisect_left, insort
from collections import defaultdict
from functools import reduce
from itertools import combinations
from operator import xor


def ones(x):
    while x:
        a=x&-x
        yield a.bit_length()-1
        x-=a

def bits(xs):
    return reduce(xor,(1<<x for x in xs),0)

def add(P,x):
    while x:
        p=x.bit_length()
        b=P.get(p)
        if not b:
            P[p]=x
            break
        x^=b
    return x

def red(P,x):
    y=0
    while x:
        p=x.bit_length()
        b=P.get(p)
        if b:x^=b
        else:
            b=1<<(p-1);x-=b;y|=b
    return y

def basis(xs):
    P={}
    for x in xs:add(P,x)
    return P

def kernel(vals):
    P={}
    for x,y in vals:
        while x:
            p=x.bit_length()
            row=P.get(p)
            if not row:
                P[p]=(x,y)
                break
            x^=row[0];y^=row[1]
        else:yield y

def reduce_tag(base, v, tag=0):
    # Retain every nonpivot bit: the remainder is a linear quotient map.
    rest = 0
    while v:
        i = v.bit_length() - 1
        if i in base:
            col, trace = base[i]
            v ^= col
            tag ^= trace
        else:
            bit = 1 << i
            rest |= bit
            v ^= bit
    return rest, tag


def insert(base, v, tag=0):
    while v:
        i = v.bit_length() - 1
        if i not in base:
            base[i] = v, tag
            return None
        col, trace = base[i]
        v ^= col
        tag ^= trace
    return tag

def component(seed, dependencies):
    """Remove the target itself from its fundamental-circuit component."""
    adjacent = defaultdict(list)
    for circ in dependencies:
        for p in ones(circ):
            adjacent[p].append(circ)
    todo = list(ones(seed))
    seen = seed
    while todo:
        for circ in adjacent[todo.pop()]:
            todo.extend(ones(circ & ~seen))
            seen |= circ
    return seen


def cyclic(g, n, excluded):
    return list(kernel(((1 << i) ^ (1 << j), 1 << e)
                       for e, (i, j) in enumerate(g.edges[:n])
                       if i not in excluded and j not in excluded))


def paths(edges, n):
    """First direct or two-leg connection per ordered endpoint pair, in arrival order."""
    left=[[] for _ in range(n)]
    right=[[] for _ in range(n)]
    # For very sparse graphs with a large node universe, keep only visited pairs.
    wide = n*n > 128*len(edges)
    first = [defaultdict(int) for _ in range(n)] if wide else [array('q',[0])*n for _ in range(n)]
    shift = len(edges).bit_length()
    mask = (1<<shift)-1
    for l,(i,j) in enumerate(edges):
        tab=first[i]
        h=tab[j]
        if h:
            p=-h-1
            yield l, (p>>shift,p&mask,l)
        else:
            tab[j]=l+1
        for v,a in right[j]:
            if v==i:
                yield l,(a,l)
            else:
                h=tab[v]
                if h>0:
                    yield l,(h-1,l,a)
                elif h:
                    p=-h-1
                    yield l,(p>>shift,p&mask,l,a)
                else:
                    tab[v]=-1-((l<<shift)|a)
        for v,a in left[i]:
            if v==j:
                continue
            h=first[v][j]
            if h>0:
                yield l,(h-1,a,l)
            elif h:
                p=-h-1
                yield l,(p>>shift,p&mask,a,l)
            else:
                first[v][j]=-1-((a<<shift)|l)
        left[j].append((i,l))
        right[i].append((j,l))


def independent(edges,n):
    """Restrict cycles to nonforest arcs; quotient by each accepted boundary online."""
    parent=list(range(n))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    labels=[]
    touched=[]
    free=[]
    for l,row in paths(edges,n):
        while len(labels)<=l:
            e=len(labels)
            i,j=edges[e]
            u,v=root(i),root(j)
            if u!=v:
                parent[u]=v
                labels.append(0)
            else:
                if free:
                    p=free.pop()
                    touched[p].add(e)
                else:
                    p=len(touched)
                    touched.append({e})
                labels.append(1<<p)
        if len(touched)==len(free):
            continue
        x=0
        for e in row:
            x ^= labels[e]
        if not x:
            continue
        p=x.bit_length()-1
        block=touched[p]
        for e in block:
            labels[e]^=x
        for q in ones(x ^ (1<<p)):
            touched[q].symmetric_difference_update(block)
        block.clear()
        free.append(p)
        yield l,row


class Graph:
    def __init__(self,w):
        self.prefixes = ([0], {})
        self.names=sorted({v for e in w for v in e})
        self.n=n=len(self.names)
        self.prefixes[1][0] = [0] * n
        code={s:i for i,s in enumerate(self.names)}
        self.levels=[0]+sorted(set(w.values()))
        level={v:t for t,v in enumerate(self.levels)}
        order=sorted(w,key=lambda e:(w[e],e))
        self.edges=E=[(code[i],code[j]) for i,j in order]
        self.ts=T=[level[w[e]] for e in order]
        self.start=[bisect_left(T,t) for t in range(len(self.levels)+1)]
        del code,level,order
        self.adj=[[] for _ in self.names]
        for l,(i,j) in enumerate(E):
            self.adj[i].append((l,j))
            self.adj[j].append((l,i))
        self.rel=rels=[]
        self.rt=rt=[]
        self.tstar=[[] for _ in self.levels]
        self.inc=inc=[{} for _ in self.names]
        self.shared=pairs=defaultdict(list)
        for l,row in independent(E,n):
            r=len(rels)
            rels.append(row)
            rt.append(T[l])
            self.tstar[T[l]].append(r)
            for e in row:
                i,j=E[e]
                inc[i][r]=inc[i].get(r,())+(e,)
                inc[j][r]=inc[j].get(r,())+(e,)
            for x,y in combinations(sorted({v for a in row for v in E[a]}),2):
                pairs[x,y].append(r)
        self.cir=[{} for _ in self.names]
        for i,items in enumerate(inc):
            ix={l:1<<j for j,(l,_) in enumerate(self.adj[i])}
            keys=list(items)
            for cyc in kernel((ix[u]^ix[v],1<<a) for a,(u,v) in enumerate(items.values())):
                r=keys[cyc.bit_length()-1]
                for a in ones(cyc):
                    self.cir[i].setdefault(keys[a],[]).append(r)

    def generate(self):
        yield from paths(self.edges,self.n)

    def drops(self,i,j):
        common=self.shared[i,j]
        eq=defaultdict(int)
        for a in (i,j):
            cir=self.cir[a]
            for k,r in enumerate(common):
                for v in cir.get(r,()):
                    eq[2*v+(a==j)] |= 1<<k
        P={}
        for r in sorted(eq):
            y=add(P,eq[r])
            if y and self.rt[common[y.bit_length()-1]]<self.rt[r>>1]:
                yield self.rt[r>>1],[common[k] for k in ones(y)]

    def label(self,l):
        i,j=self.edges[l]
        return self.names[i]+'>'+self.names[j]
    def path(self,start,target,avoid,cut):
        # Weak paths using only edges strictly before the cutoff index.
        if start==target:return []
        seen={start:None};queue=[start]
        for u in queue:
            for a,v in self.adj[u]:
                if a>=cut:break
                if v in seen or v in avoid:continue
                seen[v]=u,a
                if v==target:
                    path=[]
                    while v!=start:
                        v,l=seen[v];path.append(l)
                    return path
                queue.append(v)
        return None

def witness(g,i,j,b,v):
    lo=g.start[b]
    added=[lo+a for a in ones(v)]
    odd=set()
    for e in added:
        for x in g.edges[e]:
            assert x not in (i,j)
            odd.symmetric_difference_update([x])
    support=set(added)
    while odd:
        x=min(odd);odd.remove(x)
        for y in sorted(odd):
            path=g.path(x,y,{i,j},lo)
            if path is not None:
                odd.remove(y);support.symmetric_difference_update(path)
                break
        else:raise ValueError('new coordinate cannot close')
    return sorted(support)

def scan(g):
    """Process detection in time order; preserve the old event and BFS witness order."""
    work=[]
    for i,j in sorted(g.shared):
        dates=defaultdict(list)
        for b,row in g.drops(i,j):
            dates[b].append(row)
        for b,rows in dates.items():
            work.append((b,len(work),i,j,rows))
    adj=[0]*g.n
    edges=g.edges
    begin=0
    cold=loss=0
    result=[None]*len(work)
    for b,index,i,j,rows in sorted(work):
        lo,hi=g.start[b:b+2]
        while begin<lo:
            u,v=edges[begin]
            adj[u]|=1<<v
            adj[v]|=1<<u
            begin+=1
        cold+=len(rows)
        width=hi-lo
        idx={e:1<<(width+s) for s,(e,_) in enumerate(sorted(set(g.adj[i]+g.adj[j]))) if e<hi}
        left=((1<<g.n)-1)^((1<<i)|(1<<j))
        colors={}
        tests=[]
        for row in rows:
            odd=target=0
            for r in row:
                for e in g.inc[i][r]:
                    x,y=edges[e]
                    u=y if x==i else x
                    if u==j:
                        odd ^= 1<<(g.n+(y==i))
                    else:
                        odd ^= 1<<u
                    target ^= idx[e]
            test=odd & ~((1<<g.n)-1)
            for u in ones(odd & ((1<<g.n)-1)):
                if u not in colors:
                    block=front=1<<u
                    left ^= front
                    while front and left:
                        v=front.bit_length()-1
                        new=adj[v] & left
                        left ^= new
                        block |= new
                        front=(front^(1<<v))|new
                    for v in ones(block):
                        colors[v]=1<<u
                test ^= colors[u]
            tests.append((test,target))
        good=list(kernel(tests))
        loss+=len(good)
        if not good:
            continue
        piv={}
        for r in set(g.inc[i]) | set(g.inc[j]):
            if g.rt[r]<b:
                p=0
                for a in g.rel[r]:
                    p ^= idx.get(a,0)
                add(piv,p)
        for r in g.tstar[b]:
            p=0
            for a in g.rel[r]:
                p ^= idx.get(a,0) or (1<<(a-lo) if lo<=a<hi else 0)
            add(piv,p)
        mask=[red(piv,v) for v in good]
        assert all(v.bit_length()<=width for v in mask)
        W=list(basis(mask).values())
        result[index]=[(i,j,b,v,witness(g,i,j,b,v),len(W)) for v in W]
    return cold,loss,[x for rows in result if rows for x in rows]

def _prefix(g, L):
    """Undirected adjacency of the old prefix; share it across omitted nodes and equal birth layers."""
    dates, masks = g.prefixes
    if L in masks:
        return masks[L]
    before = dates[bisect_left(dates,L)-1]
    adj = masks[before].copy()
    edges = g.edges
    for e in range(before,L):
        u,v = edges[e]
        adj[u] |= 1 << v
        adj[v] |= 1 << u
    insort(dates,L)
    masks[L] = adj
    return adj


def components(g,i,j,k,L):
    adj = _prefix(g,L)
    left = ((1 << g.n)-1) & ~((1<<i)|(1<<j)|(1<<k))
    result = [0]*g.n
    bit,count = 0,0
    while left:
        todo = group = left & -left
        left ^= todo
        while todo and left:
            a = todo & -todo
            fresh = adj[a.bit_length()-1] & left
            todo = (todo ^ a) | fresh
            left ^= fresh
            group |= fresh
        if bit:
            for u in ones(group):
                result[u] = bit
        bit = 1 << count
        count += 1
    return result,max(0,count-1)


class Trial:
    def __init__(self,g,ev):
        i,j,b,v,path,_=ev
        self.g,self.i,self.j,self.b,self.v,self.path=g,i,j,b,v,path
        self.L=L=g.start[b]
        self.R=g.start[b+1]
        self.ban={i,j}
        self.keys=sorted({s for a in path for s in g.edges[a]})
        self._components={}
        self._first=bisect_left(g.rt,b)
        self._incident=set(g.inc[i]) | set(g.inc[j])
        # Preserve the reference pivot order, including a possible shared edge.
        pre={}
        for node,offset in ((i,0),(j,len(g.adj[i]))):
            for n,(e,_) in enumerate(g.adj[node],offset):
                if e>=L:
                    break
                pre[e]=1<<n
        piv={}
        for r in self._incident:
            if r<self._first:
                x=0
                for e in g.rel[r]:
                    x^=pre.get(e,0)
                add(piv,x)
        pre={a:red(piv,h) for a,h in pre.items()}
        active={p for h in pre.values() for p in ones(h)}
        idx={p:1<<k for k,p in enumerate(active)}
        self.pre={a:sum(idx[p] for p in ones(h)) for a,h in pre.items() if h}
        self.n0=len(idx)
        self.end=self.until()
        self._stop=bisect_left(g.rt,self.end)
        self._incident={r for r in self._incident if self._first<=r<self._stop}

    def components(self,k):
        if k not in self._components:
            self._components[k]=components(self.g,self.i,self.j,k,self.L)
        return self._components[k]

    def until(self,k=None):
        g=self.g
        if k is None:
            # An event can occur only at an arriving independent boundary.
            q=self.v<<self.n0
            offset=self.n0-self.L
            pre,L=self.pre,self.L
            P={}
            for r in range(self._first,len(g.rel)):
                x=0
                for e in g.rel[r]:
                    x^=pre.get(e,0) if e<L else 1<<(offset+e)
                d=add(P,x)
                if d and d.bit_length()==q.bit_length():
                    while q and q.bit_length() in P:
                        q^=P[q.bit_length()]
                    if not q:
                        return g.rt[r]
            return len(g.levels)

        L,edges=self.L,g.edges
        ban=self.ban|{k}
        forbidden=endpoints=0
        for j in ones(self.v):
            x,y=edges[L+j]
            if x in ban or y in ban:
                forbidden |= 1 << j
            else:
                endpoints ^= (1<<x) ^ (1<<y)

        if not forbidden:
            # A single old component containing the whole even terminal set suffices.
            if not endpoints:
                return self.b
            adj=_prefix(g,L)
            todo=endpoints & -endpoints
            unseen=((1<<g.n)-1) & ~(todo|(1<<self.i)|(1<<self.j)|(1<<k))
            while todo:
                bit=todo & -todo
                fresh=adj[bit.bit_length()-1] & unseen
                unseen^=fresh
                if not endpoints & unseen:
                    return self.b
                todo=(todo^bit)|fresh

        rows=sorted(self._incident.union(r for r in g.inc[k] if self._first<=r<self._stop))
        if forbidden:
            # Dropping component coordinates is a relaxation: failure precludes release.
            if self._reduce(rows,ban,forbidden<<self.n0,self.n0,None)==self.end:
                return self.end
        lab,n=self.components(k)
        q=(forbidden<<(self.n0+n))
        for u in ones(endpoints):
            q ^= lab[u]<<self.n0
        if not q:
            return self.b
        return self._reduce(rows,ban,q,self.n0+n,lab)

    def _reduce(self,rows,ban,q,count,lab):
        g,L,shift=self.g,self.L,self.n0
        edges=g.edges
        P={}
        labels=self.pre.copy()
        # On any cycle all endpoint-incidence bits cancel. Admissible old edges have
        # equal endpoint labels. Thus a relation avoiding all three bans projects to zero.
        for r in rows:
            v=0
            for a in g.rel[r]:
                u=labels.get(a)
                if u is None:
                    if a<L:
                        continue
                    x,y=edges[a]
                    if x in ban or y in ban:
                        u=1 << (count+a-L)
                    else:
                        u=(lab[x]^lab[y])<<shift if lab else 0
                    labels[a]=u
                v ^= u
            d=add(P,v)
            if d and d.bit_length()==q.bit_length():
                while q and q.bit_length() in P:
                    q^=P[q.bit_length()]
                if not q:
                    return g.rt[r]
        return self.end

    def releases(self):
        return [(k,self.until(k)) for k in self.keys]

def joint(A,B):
    # Only collisions between pivot columns can create extra rows.
    if len(A)>len(B):
        A,B=B,A
    if len(A)==1:
        x=next(iter(A.values()))
        while x and (y:=B.get(x.bit_length())):
            x ^= y
        return 0 if x==1 else -1
    extra={}
    shared=0
    for p,x in A.items():
        if p not in B:
            continue
        shared+=1
        x ^= B[p]
        while x:
            r=x.bit_length()
            y=A.get(r) or B.get(r) or extra.get(r)
            if not y:
                extra[r]=x
                break
            x ^= y
    return shared-len(extra) if 1 in extra else -1


def sweep(tr,k,release):
    g,i,j,L=tr.g,tr.i,tr.j,tr.L
    lab,num=tr.components(k)
    lab=[v<<(tr.n0+1) for v in lab]
    shift=tr.n0+1+num
    high=shift+g.start[tr.end]-L+1
    old={a:bit<<1 for a,bit in tr.pre.items()}
    banned={i,j,k}
    U=[{} for _ in range(g.n)]
    support=[0]*g.n
    inverse=[0]*high
    lead=[0]*high
    P=[0]*high
    bits=[1<<a for a in range(g.n)]
    pivots=use_q=0
    singles={}
    opened={}
    found=[]
    updates=0
    pending=[]
    # Until release even the union of ALL sources cannot span q. Defer the
    # per-source reductions; never merge different weights after this point.
    for t in range(tr.b,tr.end):
        touched=0
        rows=[]
        if t==tr.b:
            rows.append((tr.v<<shift)|1)
        for e in range(g.start[t],g.start[t+1]):
            a,b=g.edges[e]
            if a in banned or b in banned or a in singles:
                continue
            x=(1<<(shift+e-L)) ^ lab[a] ^ lab[b]
            if t==tr.b:
                rows.append(x)
            else:
                pending.append((a,x))
        for r in g.tstar[t]:
            v=0
            for e in g.rel[r]:
                v^=1<<(shift+e-L) if e>=L else old.get(e,0)
            if v:
                rows.append(v)
        for x in rows:
            while hit:=x&pivots:
                x ^= P[hit.bit_length()]
            if not x:
                continue
            if x==1:
                singles[-1]=t
                break
            p=x.bit_length()
            pivots |= 1<<(p-1)
            P[p]=x
            touched |= inverse[p]
        if -1 in singles:
            break
        if t<release:
            continue
        changed=0
        while touched:
            bit=touched&-touched
            touched ^= bit
            a=bit.bit_length()-1
            tmp={}
            for x in U[a].values():
                while hit:=x&pivots:
                    x ^= P[hit.bit_length()]
                add(tmp,x)
            if U[a]!=tmp:
                changed |= bit
                for p in U[a]:
                    lead[p] &= ~bit
                U[a]=tmp
        for a,x in pending:
            while hit:=x&pivots:
                x ^= P[hit.bit_length()]
            if x and add(U[a],x):
                changed |= bits[a]
        pending.clear()
        if not changed:
            continue
        updates+=1
        todo=changed
        closed=False
        while todo:
            bit=todo&-todo
            todo ^= bit
            a=bit.bit_length()-1
            prior=support[a]
            after=0
            if 1 in U[a]:
                closed=True
                singles[a]=t
                for p in U[a]:
                    lead[p] &= ~bit
                U[a]={}
            else:
                for p,v in U[a].items():
                    lead[p] |= bit
                    after |= v
            delta=prior^after
            while delta:
                p=delta.bit_length()
                inverse[p] ^= bit
                delta ^= 1<<(p-1)
            use_q=(use_q|bit) if after&1 else (use_q&~bit)
            support[a]=after
        seen=0
        while changed:
            bit=changed&-changed
            changed ^= bit
            seen |= bit
            a=bit.bit_length()-1
            others=0
            for p in U[a]:
                others |= lead[p]
            others &= ~seen
            if not support[a]&1:
                others &= use_q
            while others:
                x=others.bit_length()-1
                others ^= bits[x]
                h=joint(U[a],U[x])
                if h<0:
                    continue
                pair=(a,x) if a<x else (x,a)
                if pair in opened:
                    b,prev,r1,r2=opened[pair]
                    if h==prev:
                        continue
                    found.append((pair,b,t,prev,r1,r2))
                opened[pair]=(t,h,len(U[pair[0]]),len(U[pair[1]]))
        if closed:
            for a,x in list(opened):
                if a in singles or x in singles:
                    b,h,r1,r2=opened.pop((a,x))
                    found.append(((a,x),b,t,h,r1,r2))
    for pair,(b,h,r1,r2) in opened.items():
        found.append((pair,b,singles.get(-1,tr.end),h,r1,r2))
    return singles,found,updates
