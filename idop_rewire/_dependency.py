"""Classify single-edge sensitivities and simultaneous losses of a source split."""
from bisect import bisect_right, bisect_left
from collections import Counter, defaultdict
from functools import reduce
from operator import or_, xor
from array import array
from ._routes import (Graph, add, Trial, scan, sweep, bits, ones, insert, reduce_tag,
                      component, cyclic, paths)

PAIR = ['i','j','entry','omitted','A','B','start','end','first_single','allocations',
        'release','rank_A_start','rank_B_start']
TASK = ['i','j','birth','avoid','A','B']
SINGLE = [*TASK,'edge','appears','start','end','strict','divisions','forbid',
          'delete','role','mechanism','chosen']
CONFLICT = [*TASK,'e','f','start','end','strict','m','left','right','common',
            'forbid_common','joint','gamma','chosen_e','chosen_f','eligible_e','eligible_f','phase']


def add_run(dest,t,u,y):
    if dest and dest[-1][1]+1==t and dest[-1][2:]==y:
        dest[-1][1]=u
    else:
        dest.append([t,u,*y])

def affine(columns, q, offset, available):
    """Greedy fundamental circuits after quotienting background pivots through offset."""
    piv, kernel = {}, []
    for e in available:
        dep = insert(piv, columns[e] >> offset, 1 << e)
        if dep is not None:
            kernel.append(dep)
    rest, s = reduce_tag(piv, q >> offset)
    if rest:
        raise ValueError('Supplied interval includes a layer without a solution')
    return s, kernel


def prepare(task, a, b, hi):
    g = task.g
    cols = {e:v for pool in (task.cols[a],task.cols[b]) for e,v in pool.items()
            if g.ts[e] <= hi}
    off = bisect_right(task.times, hi)
    s, K = affine(cols,task.z,off,cols)
    return cols,s,K,reduce(or_,K,s)

def lifted(core, A, cols, off, K):
    label_basis, private = {}, []
    take = core & A
    for k in K:
        label = reduce(xor,(cols[e] for e in ones(k & take)),0) >> off
        dep = insert(label_basis,label,k)
        if dep is not None:
            private.append(dep)
    return [val for _,val in label_basis.values()], private

class Relations:
    """Eliminate missing shortcuts first. Keep the two-path legs underlying every row."""
    def __init__(self,g,end):
        self.graph=g
        self.rows=[]
        self.legs=[]
        index={}
        def path(a,b):
            if (a,b) not in index:
                index[a,b]=len(index)
                self.legs.append((a,b))
            return index[a,b]
        for e,row in paths(g.edges[:g.start[end+1]],g.n):
            # Rows are reciprocal, shortcut/first-path, or difference of two paths.
            if len(row)==2:
                a,b=row
                tag=(path(a,b),)
            elif len(row)==3:
                a,b,c=row
                u,v=g.edges[a]
                w,x=g.edges[b]
                tag=(path(a,b) if v==w and g.edges[c]==(u,x) else path(b,c),)
            else:
                a,b,c,d=row
                tag=(path(a,b),path(c,d))
            self.rows.append((g.ts[e],row,tag))

def high(x):
    while x:
        i=x.bit_length()-1
        yield i
        x ^= 1<<i


class Paths:
    """The same free coordinate represents a rerouting on *all* of its legs."""
    def __init__(self,g,end):
        self.graph=g
        raw=Relations(g,end)
        self.legs=raw.legs
        self.per_edge=defaultdict(list)
        for p,(e,f) in enumerate(self.legs):
            self.per_edge[e].append(p)
            self.per_edge[f].append(p)
        self.times=[]
        self.ind=[]
        self.rows=[]
        self.rowpaths=[]
        self.owner=[[] for _ in raw.legs]
        self.index=[]
        # Two sparse views of the incidence matrix of dependent rows.
        rc = 'H' if len(raw.rows) <= 65536 else 'I'
        cc = 'H' if len(g.rt) <= 65536 else 'I'
        self.shared=[]
        self.supports=[]
        piv={}
        for r,(t,row,pp) in enumerate(raw.rows):
            v=bits(row)
            raw.rows[r]=None
            self.times.append(t)
            self.rowpaths.append(pp)
            for p in pp:
                self.owner[p].append(r)
            x=v
            tag=0
            while x and (item:=piv.get(x.bit_length())):
                x ^= item[0]
                tag ^= item[1]
            if x:
                j=len(self.rows)
                assert bits(g.rel[j])==v and t==g.rt[j]
                self.ind.append(r)
                self.index.append(j)
                self.rows.append((t,v,(j,)))
                self.shared.append(array(rc))
                self.supports.append(None)
                piv[x.bit_length()]=(x,tag^(1<<j))
            else:
                self.index.append(-1)
                cols=array(cc,high(tag))
                self.supports.append(cols)
                for j in cols:self.shared[j].append(r)
        assert len(self.rows)==bisect_right(g.rt,end)

    def mask(self,j):
        row=self.shared[j]
        if not row: return 0
        if len(row)<40:
            return sum(1<<i for i in row)
        data=bytearray(1+(row[-1]>>3))
        for i in row:data[i>>3] |= 1<<(i&7)
        return int.from_bytes(data,'little')

    def decode(self,s):
        out=set()
        for j in high(s):
            out.symmetric_difference_update(self.rowpaths[self.ind[j]])
        return out

class Task:
    """A target class in a fixed pair-deletion background."""
    def __init__(self,R,ev,k,stop,required):
        self.local={}
        self.lmap=defaultdict(int)
        self.R=R
        self.g=g=R.graph
        i,j,b,v,path,dim=ev
        assert dim==1
        self.b=b
        self.lower=g.start[b+1]
        self.upper=g.start[stop+1]
        self.ban=ban={i,j,k}
        self.end=stop
        self.mat={}
        self.times=[]
        self.tags=[]
        for e,(u,v) in enumerate(g.edges[:self.lower]):
            if u not in ban and v not in ban:self.push(1<<e,0,0)
        for row in cyclic(g,g.start[b],{i,j}):self.push(row,0,0)
        for t,val,ids in R.rows:
            if t>stop:break
            self.push(val,bits(ids) if t>b else 0,t)
        self.z=self.coords(bits(path))
        self.cols=defaultdict(dict)
        self.num=len(self.times)
        for e in range(self.lower,self.upper):
            u,v=g.edges[e]
            if u in required and u not in ban and v not in ban:self.cols[u][e]=self.coords(1<<e)
        del self.mat
        self.cached={}
        self.highmask=(1<<bisect_right(R.times,stop))-1

    def coords(self,v):
        pivots=0
        residue=0
        while v:
            p=v.bit_length()
            x=self.mat.get(p)
            if x is not None:
                v ^= x[0]
                pivots ^= 1<<x[1]
            else:
                high=1<<(p-1)
                residue ^= high
                v ^= high
        return pivots|(residue<<len(self.times))

    def push(self,v,tag,t):
        while v:
            p=v.bit_length()
            x=self.mat.get(p)
            if x is None:
                self.mat[p]=(v,len(self.times))
                self.times.append(t)
                self.tags.append(tag)
                return
            v ^= x[0]
            tag ^= self.tags[x[1]]
        if tag:
            r=self.R.ind[tag.bit_length()-1]
            self.local[r]=tag
            for j in high(tag):
                self.lmap[j] |= 1<<r

    def vector(self,p):
        if p<0:
            return 0
        if p not in self.cached:
            v=0
            R=self.R
            for r in R.owner[p]:
                j=R.index[r]
                v ^= (1<<r) if j<0 else R.mask(j)^self.lmap.get(j,0)
            self.cached[p]=v&self.highmask
        return self.cached[p]

    def space(self,cols,s,q):
        z=q
        for e in high(s):
            z ^= cols[e]
        tag=reduce(xor,(self.tags[i] for i in high(z)),0)
        return self.R.decode(tag)|{~e for e in high(s)}

    def column(self,r):
        if r in self.local:
            return self.R.decode(self.local[r])
        R=self.R
        assert R.index[r]<0
        pp=set(R.rowpaths[r])
        for j in R.supports[r]:
            pp.symmetric_difference_update(R.rowpaths[R.ind[j]])
        return pp


def bands(task,a,c,start,end,first):
    cols,s,K,support=prepare(task,a,c,end)
    A=sum(1<<e for e in high(support) if e in task.cols[a])
    points={start,end+1}
    if start<first<=end:
        points.add(first)
    if K:
        changed=task.z
        for e in high(support):
            t=task.g.ts[e]
            if start<t<=end:
                points.add(t)
            changed |= cols[e]
        left=bisect_right(task.times,start)
        right=bisect_right(task.times,end)
        for j in high((changed>>left)&((1<<(right-left))-1)):
            points.add(task.times[j+left])
    pts=sorted(points)
    for lo,stop in zip(pts,pts[1:]):
        off=bisect_right(task.times,lo)
        if K and stop<=end:
            part,allK=affine(cols,task.z,off,(e for e in high(support) if task.g.ts[e]<=lo))
        else:
            part,allK=s,K
        core=component(part,allK)
        lifts,priv=lifted(core,A,cols,off,allK)
        reps=[task.space(cols,part,task.z)]
        for x in lifts:
            direction=task.space(cols,x,0)
            reps.extend([y^direction for y in reps])
        private=[task.space(cols,x,0) for x in priv]
        yield lo,stop-1,lo<first,core,reduce(or_,allK,part),reps,private


def support(R,proof,lower):
    z=set()
    for p in proof:
        if p<0:
            z.add(~p)
        else:
            z.update(e for e in R.legs[p] if e>=lower)
    return z


def triangular(rows,base=None):
    """Leftmost free bit is earliest; each RHS bit is a distinct original label."""
    U={} if base is None else base[0].copy()
    bad=0 if base is None else base[1]
    for x,rhs in rows:
        while x:
            p=(x&-x).bit_length()-1
            y=U.get(p)
            if y is None:
                U[p]=(x,rhs)
                break
            x ^= y[0]
            rhs ^= y[1]
        if not x:
            bad |= rhs
    return U,bad


def merged(left,right):
    if len(left[0])<len(right[0]):
        left,right=right,left
    return triangular(right[0].values(),(left[0],left[1]|right[1]))


class Fibre:
    def __init__(self,task,lo,hi,reps,private):
        self.task,self.lo,self.hi=task,lo,hi
        self.reps,self.private=reps,private
        self.q=len(private)
        self.m=len(reps)
        self.mask=(1<<(bisect_right(task.R.times,hi)+self.q))-1
        self.form=defaultdict(int)
        self.right=defaultdict(int)
        for i,pf in enumerate(private):
            for p in pf:
                self.form[p] |= 1<<i
        for label,pf in enumerate(reps):
            for p in pf:
                self.right[p] |= 1<<label
        self.systems={}
        self.fixed={}
        self.single={}
        self.undo={}

    def row(self,p):
        return (((self.task.vector(p)<<self.q) & self.mask) | self.form.get(p,0),self.right.get(p,0))

    def system(self,e):
        if e not in self.systems:
            eq=self.row(~e)
            self.fixed[e]=triangular([eq])
            self.systems[e]=triangular((self.row(p) for p in self.task.R.per_edge[e]),self.fixed[e])
            self.single[e]=self.when(self.systems[e])
        return self.systems[e]

    def when(self,sys):
        U,bad=sys
        dates=[self.lo]*self.m
        for p,(x,rhs) in U.items():
            if p>=self.q and rhs:
                t=self.task.R.times[p-self.q]
                for i in high(rhs):
                    dates[i]=max(t,dates[i])
        for i in high(bad):
            dates[i]=self.hi+1
        return dates

    def repair(self,e,label):
        U,bad=self.systems[e]
        assert not ((bad>>label)&1)
        sol=0
        for p in sorted(U,reverse=True):
            x,rhs=U[p]
            if ((rhs>>label)^(sol&x).bit_count())&1:
                sol |= 1<<p
        out=self.reps[label].copy()
        for i in high(sol):
            if i<self.q:
                out ^= self.private[i]
            else:
                r=i-self.q
                if r not in self.undo:
                    self.undo[r]=self.task.column(r)
                out ^= self.undo[r]
        edges=support(self.task.R,out,self.task.lower)
        assert e not in edges and all(self.task.g.ts[f]<=self.single[e][label] for f in edges)
        return edges

    def candidates(self):
        # A conflicting pair hits each fixed witness, then its earliest single repair.
        pairs=set()
        for j,pf in enumerate(self.reps):
            for e in support(self.task.R,pf,self.task.lower):
                self.system(e)
                if self.single[e][j]<=self.hi:
                    for f in self.repair(e,j):
                        pairs.add((min(e,f),max(e,f)))
        return pairs

def labels(t,dates):
    return sum(1<<i for i,u in enumerate(dates) if u<=t)


def event(F,core,supp,strict,out,singles,counts):
    lo,hi,m=F.lo,F.hi,F.m
    g=F.task.g
    cand=F.candidates()
    counts['candidate_bands']+=len(cand)
    def role(e):
        return 'active' if core>>e&1 else ('incidental' if supp>>e&1 else 'never')
    def eligible(e):
        i,j=g.edges[e]
        return int(i in F.sources and i not in F.task.ban and j not in F.task.ban)
    for e,dates in list(F.single.items()):
        n=m-F.fixed[e][1].bit_count()
        points=sorted({lo,hi+1,*dates})
        for t,u in zip(points,points[1:]):
            d=labels(t,dates).bit_count()
            if d<m:
                typ='direct' if not n else ('hidden' if not d else 'plastic')
                via='both' if m>n>d else ('via_path' if n>d else 'via_choice')
                add_run(singles[e],t,u-1,[int(strict),m,n,d,typ,via,role(e)])
    for e,f in sorted(cand):
        X,Y=F.system(e),F.system(f)
        left,right=F.single[e],F.single[f]
        if not any(max(x,y)<=hi for x,y in zip(left,right)):
            continue
        if X[0].keys().isdisjoint(Y[0]):
            continue
        counts['joint_pivots']+=1
        together=F.when(merged(X,Y))
        if not any(max(x,y)<z for x,y,z in zip(left,right,together)):
            continue
        forbid=merged(F.fixed[e],F.fixed[f])[1]
        start=max(lo,g.ts[e],g.ts[f])
        times=sorted({start,hi+1}|{v for v in left+right+together if v>start})
        for t,u in zip(times,times[1:]):
            a,b=labels(t,left),labels(t,right)
            both=labels(t,together)
            com=a&b
            if both==com:
                continue
            allowed=com&~forbid
            assert not both&~allowed
            I,C,J=com.bit_count(),allowed.bit_count(),both.bit_count()
            phase='proof' if C==I else ('choice' if C==J else 'mixed')
            add_run(out[e,f],t,u-1,[int(strict),m,a.bit_count(),b.bit_count(),I,C,J,1-J/I,
                       role(e),role(f),eligible(e),eligible(f),phase])

def discover(g,evs):
    events={}
    groups=defaultdict(lambda:defaultdict(list))
    windows=[]
    for event in evs:
        i,j,b,_,_,dim=event
        if dim!=1 or (i,j,b) in events:
            raise ValueError("Cooperation requires a one-dimensional target per birth and node pair.")
        events[i,j,b]=event
        tr=Trial(g,event)
        release=tr.releases()
        for k,s in release:
            if b<s<tr.end:
                one,found,_=sweep(tr,k,s)
                first=min(one.values(),default=tr.end)
                first=first if first<tr.end else 0
                for (a,c),l,r,h,da,dc in sorted(found):
                    groups[i,j,b,k][a,c].append(dict(start=l,end=r-1,first_single=first))
                    windows.append([g.names[i],g.names[j],b,g.names[k],g.names[a],g.names[c],
                                    l,r-1,first,1<<h,s,da,dc])
    return events,groups,sorted(windows)


def prep(g,events,groups):
    jobs=[]
    for (i,j,b,k),p in groups.items():
        stop=max(r['end'] for seq in p.values() for r in seq)
        jobs.append((events[i,j,b],k,stop,{a for pair in p for a in pair},p))
    return jobs

def dependencies(weights):
    g = Graph(weights)
    evs = scan(g)[2]
    events, groups, windows = discover(g, evs)
    del g.adj, g.cir, g.inc, g.tstar, g.shared, g.prefixes
    jobs = prep(g, events, groups)
    splits = []
    data=[]
    single=[]
    counts=Counter()
    if jobs:
        R=Paths(g,max(job[2] for job in jobs))
    for ev,k,stop,required,p in jobs:
        i,j,b=ev[:3]
        task=Task(R,ev,k,stop,required)
        for (a,c),seq in p.items():
            key=[g.names[i],g.names[j],b,g.names[k],g.names[a],g.names[c]]
            start,end,first=seq[0]['start'],seq[-1]['end'],seq[0]['first_single'] or stop+1
            out,singles=defaultdict(list),defaultdict(list)
            counts['tasks']+=1
            partitions=[]
            prev=start-1
            for lo,hi,strict,core,supp,reps,priv in bands(task,a,c,start,end,first):
                assert prev+1==lo
                prev=hi
                counts['bands']+=1
                add_run(partitions, lo, hi, [int(strict), len(reps).bit_length()-1, len(reps)])
                F=Fibre(task,lo,hi,reps,priv)
                F.sources=(a,c)
                event(F,core,supp,strict,out,singles,counts)
                del F
            assert prev==end
            splits.extend([*key,*r] for r in partitions)
            for (e,f),runs in out.items():
                data.extend([[*key,g.label(e),g.label(f),*r] for r in runs])
            for e,runs in singles.items():
                single.extend([[*key,g.label(e),g.ts[e],*r] for r in runs])
        del task

    return g, events, windows, splits, single, data, BoundaryIndex(g,R) if data else None


class BoundaryIndex:
    """Restrict the filtered boundary basis after removing directed edges.

    Good basis rows remain available at their old dates. In the other columns
    impose zero coefficients both on removed arcs and on every two-path that
    traverses them. Earlier good rows in a dependent lift may be dropped.
    """
    def __init__(self, graph, paths):
        self.times = paths.times
        self.owner = paths.owner
        self.per_edge = paths.per_edge
        self.ind = paths.ind
        self.shared = paths.shared
        self.raw = [(t, v) for t, v, _ in paths.rows]
        self.incident = defaultdict(list)
        for j, row in enumerate(graph.rel[:len(self.raw)]):
            for a in row:
                self.incident[a].append(j)

    def restrict(self, gone, end):
        stop = bisect_right(self.times, end)
        limit = bisect_left(self.ind, stop)
        bad = {j for e in gone for j in self.incident[e] if j < limit}
        if not bad:
            return self.raw[:limit]

        # Project onto the small affected block of the old basis.
        code = defaultdict(int)
        vectors = []
        for i, j in enumerate(sorted(bad)):
            vectors.append(self.raw[j][1])
            col = 1 << i
            code[self.ind[j]] = col
            for r in self.shared[j]:
                if r >= stop: break
                code[r] |= col

        forbidden = defaultdict(int)
        legs = sorted({p for e in gone for p in self.per_edge[e]})
        for j, p in enumerate(legs, len(gone)):
            for r in self.owner[p]:
                if r >= stop:
                    break
                forbidden[r] |= 1 << j
        arcs = [sum(1 << j for j, e in enumerate(gone) if (v >> e) & 1)
                for v in vectors]
        pivots = {}
        restored = {}
        extra = []
        for r in sorted(code.keys() | forbidden.keys()):
            label = code.get(r, 0)
            f = forbidden.get(r, 0)
            for j in high(label):
                f ^= arcs[j]
            projected = insert(pivots, f, label)
            if projected and add(restored, projected):
                v = 0
                for j in high(projected):
                    v ^= vectors[j]
                extra.append((self.times[r], v))

        rows = [self.raw[j] for j in range(limit) if j not in bad]
        if extra:
            rows.extend(extra)
            rows.sort(key=lambda x: x[0])
        return rows
