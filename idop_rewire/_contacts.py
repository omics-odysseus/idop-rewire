"""Local circuit schedules for connected higher-order SSCR searches."""
from collections import Counter, defaultdict
from itertools import combinations, groupby
from io import StringIO

from ._routes import add, kernel, ones


def _bettis(n,edges,times,br,nlev):
    fail=Counter(t for t,_ in br)
    parent=list(range(n))
    def root(x):
        while x!=parent[x]:
            parent[x]=parent[parent[x]]
            x=parent[x]
        return x
    z=0
    curve=[0]*(nlev+1)
    for (u,v),t in zip(edges,times):
        a,b=root(u),root(v)
        if a!=b: parent[a]=b
        else: z+=1
        curve[t]=z
    killed=0
    for t in range(1,len(curve)):
        killed+=fail[t]
        curve[t]-=killed
    return curve

def _pair_ranges(i,j,shared,schedules,cir,last):
    """Possible time ranges for either endpoint if it is a leaf in the marked contact graph."""
    eq=[defaultdict(int),defaultdict(int)]
    for col,r in enumerate(shared):
        for a,u in enumerate((i,j)):
            for f in cir[u].get(r,()):
                eq[a][f] |= 1<<col
    updates=sorted((schedules[f],a,x) for a,D in enumerate(eq) for f,x in D.items())
    if not updates:return None
    P=[{},{}];joint={}
    lo=[last+1]*2; hi=[0,0]
    for t,items in groupby(updates,key=lambda z:z[0]):
        for _,a,x in items:
            if add(P[a],x):add(joint,x)
        for a in (0,1):
            if len(P[a])<len(joint):
                lo[a]=min(lo[a],t)
                hi[a]=last
            elif hi[a]==last and lo[a]<=t:
                hi[a]=t-1
    return updates[0][0],*lo,*hi

def prepare(n,edges,times,B):
    nlev=times[-1] if times else 0
    beta=_bettis(n,edges,times,B,nlev)
    last=max((i for i,v in enumerate(beta) if v),default=0)
    if not last: return None
    br=[(t,row) for t,row in B if t<=last]
    hits=[[] for _ in range(n)]; pairs=defaultdict(list)
    rows=[]
    for r,(t,row) in enumerate(br):
        verts=defaultdict(list)
        for e in row:
            u,v=edges[e]
            verts[u].append((e,v));verts[v].append((e,u))
        fields=[]
        for u,((a,y),(b,z)) in sorted(verts.items()):
            hits[u].append((r,a,b))
            fields.append((u,y,z))
        rows.append(fields)
        for i,j in combinations(sorted(verts),2):pairs[i,j].append(r)
    # Keep circuits in the full local graph, then restrict. Doing this in reverse loses equations.
    cir=[defaultdict(list) for _ in range(n)];sched=[]
    for v,L in enumerate(hits):
        code={e:i for i,e in enumerate(sorted({e for r,a,b in L for e in (a,b)}))}
        for word in kernel(((1<<code[a])^(1<<code[b]),1<<h) for h,(_,a,b) in enumerate(L)):
            index=len(sched)
            sched.append(br[L[word.bit_length()-1][0]][0])
            for j in ones(word):
                cir[v][L[j][0]].append(index)
    contacts=[]
    for (i,j),L in sorted(pairs.items()):
        data=_pair_ranges(i,j,L,sched,cir,last)
        if data: contacts.append((i,j,*data))
    buf=StringIO()
    def emit(*x):buf.write(' '.join(map(str,x))+'\n')
    emit(n,len(edges),nlev,last,len(rows),len(sched),len(contacts))
    for (u,v),t in zip(edges,times):emit(u,v,t)
    emit(*sched)
    for r,fields in enumerate(rows):
        emit(len(fields))
        for u,y,z in fields:
            cycles=cir[u].get(r,())
            emit(u,y,z,len(cycles),*cycles)
    for info in contacts:emit(*info)
    return buf.getvalue().encode()
