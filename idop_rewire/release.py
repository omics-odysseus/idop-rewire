"""Private-freedom changes at an incoming filtration batch."""
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, product

import pandas as pd

from .plasticity import rank, solve, network, ones
from ._recovery import Recovery, graph_without
from ._routes import red, insert, add


@dataclass
class Release:
    """Gains, sufficient boundary sets and exact withdrawal runs."""
    attribution: pd.DataFrame
    mechanisms: pd.DataFrame
    switches: pd.DataFrame


_GAIN = ('case layer weight trigger gene scope team relation hops p0 p1 h0 h1 '
         'recruited relaxed new_column boundary_faces boundary_gain old_core new_core').split()
_MECH = ('case layer trigger team gene subsets minimal_sets faces layers_tested '
         'deficit_layers initial_deficit_until catchup_edge deficit_returned').split()
_SWITCH = ('case team gene layer candidates enabled first last p h partner p_partner h_partner').split()


def getgraph(r,net):
    g,E,lab,bits=net
    return g,E[r.i,r.j,r.birth],g.names.index(r.avoid),{lab[r.e],lab[r.f]}
def sys_at(spec,t,hide=()):
    g,ev,k,gone=spec
    q,P,es=graph_without(g,ev,k,t,gone|set(hide))
    A={e:red(P,1<<e) for e in es}
    F=[(e,u,A[e]) for e,u in es.items() if A[e]]
    return q,P,F
def focal(g,system,team,u):
    q,P,F=system
    T=set(team.split('+')) if team else None
    if T:F=[f for f in F if g.names[f[1]] in T]
    _,mask,_=solve(q,F)
    c=[F[j] for j in ones(mask)]
    rest=[v for e,i,v in c if i!=u];loc={e:v for e,i,v in c if i==u}
    B={};L=[]
    for e,v in loc.items():
        z=insert(B,v,1<<e)
        if z is not None:L.append(z)
    h=len(B)+rank(rest)-rank(v for a,i,v in c)
    return (len(L),h),L,loc

def decomp(A,B,P0,batch):
    """Read the new private choices conditioned on their old quotient residual."""
    _,L,_ = A
    _,M,_ = B
    if rank(M+L)!=len(M):
        return None,None,None
    n=rank(red(P0,z) for z in M)
    fresh=rank(z&batch for z in M)
    return len(M)-len(L)-n,n-fresh,fresh

def relation(g,x,u,team):
    a,b=g.edges[x]
    if a==u:return 'outgoing'
    if b==u:return 'incoming'
    if team and set(team.split('+'))&{g.names[a],g.names[b]}:return 'partner'
    return 'external'
def distance(spec,t,arrivals,u):
    g,ev,k,gone=spec
    N=defaultdict(set)
    for j,(a,b) in enumerate(g.edges[:g.start[t]]):
        if j not in gone:N[a].add(b);N[b].add(a)
    z={u};seen=set()
    for d in range(g.n):
        if any(z.intersection(g.edges[x]) for x in arrivals):return d
        seen.update(z)
        z={w for v in z for w in N[v]}-seen
        if not z:return -1

def primitive(spec,t,x):
    # All GLMY elementary faces involving the arrival, after the same two deletions.
    g,_,_,gone=spec
    rev={ab:e for e,ab in enumerate(g.edges[:g.start[t+1]]) if e not in gone}
    nxt=defaultdict(set);prev=defaultdict(set)
    for a,b in rev:nxt[a].add(b);prev[b].add(a)
    a,b=g.edges[x]; faces={}
    def emit(seq):
        words=[]; mask=0
        for line in seq:
            words.append('>'.join(g.names[i] for i in line))
            for uv in zip(line,line[1:]):mask ^= 1<<rev[uv]
        assert (mask>>x)&1
        faces[mask]=' | '.join(words)
    for w in sorted(nxt[a]&prev[b]):
        emit([(a,w,b),(a,b)])
    paths=[(u,a,b) for u in sorted(prev[a])]+[(a,b,v) for v in sorted(nxt[b])]
    for i,j,k in paths:
        if i==k:emit([(i,j,k)])
        elif (i,k) in rev:emit([(i,j,k),(i,k)])
        else:
            for r in sorted((nxt[i]&prev[k])-{j}):
                emit([(i,j,k),(i,r,k)])
    return faces

def _withdrawal_bank(spec, boundary):
    g, ev, k, gone = spec

    @lru_cache(maxsize=12)
    def build(ban, lo, hi):
        removed = tuple(sorted(gone | ban))
        raw = boundary.restrict(removed, hi) if boundary is not None else None
        R = Recovery(g, ev, k, removed, lo, hi, raw=raw, coordinates_only=True)
        assert R.first == lo
        return R.target, R.times, list(zip(R.ids, R.cols))

    return build


def _states(bank, off, lo, hi, g, team, u, mate=None):
    """Keep original columns, revisiting a team only when its system changes."""
    target, times, cols = bank(frozenset(off), lo, hi)
    if team:
        names = set(team.split('+'))
        cols = [(a, row) for a, row in cols if g.names[row[1]] in names]
    previous = None
    for t in range(lo, hi + 1):
        keep = -(1 << bisect_right(times, t))
        F = [(e, i, x) for e, (when, i, v) in cols if when <= t and (x := v & keep)]
        system = target & keep, None, F
        if system != previous:
            ph = focal(g, system, '', u)[0]
            aux = focal(g, system, '', mate)[0] if mate is not None else (None, None)
            previous = system
        yield t, ph, aux

def _cuts(g, old, faces, team, u, goal, max_faces):
    """Inclusion-minimal sufficient subsets of the new elementary relations."""
    if len(faces) > max_faces:
        return None, None, None
    q, P, F = old
    labels = list(faces.values())
    columns = [red(P, f) for f in faces]
    minimal = []
    for size in range(len(columns)+1):
        for idx in combinations(range(len(columns)), size):
            if any(z.issubset(idx) for z in minimal):
                continue
            B = {}
            for i in idx:
                add(B, columns[i])
            W = (red(B,q), None, [(e,a,y) for e,a,v in F if (y := red(B,v))])
            if focal(g,W,team,u)[0][0] >= goal:
                minimal.append(frozenset(idx))
    parts = [' ++ '.join(labels[j] for j in sorted(y)) for y in minimal]
    return 1 << len(columns), len(parts), ' OR '.join(parts)


def _withdraw(spec, row, u, end, limit, bank):
    """Withhold successive arrivals, then test all subsets in the resulting intervals."""
    g = spec[0]
    lo = row.layer
    hidden, entries, deficit = set(), [], []
    while lo <= end and len(entries) < limit:
        batch = range(g.start[lo],g.start[lo+1])
        hidden.update(batch)
        entries.append((lo, batch))
        next_layer = end+1
        for t, ph, _ in _states(bank,hidden,lo,end,g,row.team,u):
            below = ph[0] < row.p1
            if len(entries)==1:
                deficit.append(below)
            if not below and t>lo and next_layer>end:
                next_layer = t
                if len(entries)>1:
                    break
        lo = next_layer
    first = next((j for j,v in enumerate(deficit) if not v),len(deficit))
    catch = row.layer+first
    edge = ';'.join(g.label(e) for e in range(g.start[catch],g.start[catch+1])) if catch<=end else ''
    delay = [len(deficit),sum(deficit),catch-1,edge,int(any(deficit[first:]))]
    other = set(row.team.split('+')) - {row.gene} if row.team else set()
    partner = next(iter(other)) if len(other)==1 else ''
    mate = g.names.index(partner) if partner else None
    spans = []
    for j,(start,batch) in enumerate(entries):
        stop = entries[j+1][0]-1 if j+1<len(entries) else end
        groups = entries[:j+1]
        labels = '|'.join(';'.join(g.label(e) for e in group) for _,group in groups)
        for flags in product((0,1),repeat=j+1):
            off = {e for (_,group),keep in zip(groups,flags) if not keep for e in group}
            prev = None
            for t, ph, aux in _states(bank,off,start,stop,g,row.team,u,mate):
                if (ph,aux)!=prev:
                    spans.append([row.case,row.team,row.gene,row.layer,labels,''.join(map(str,flags)),
                                  t,t,*ph,partner,*aux])
                    prev = ph,aux
                else:
                    spans[-1][7] = t
    return delay, spans


def release(edges, freedom, layer='source', *, max_faces=12, max_switches=3):
    """Explain gains of private freedom. Equal scores enter as one batch.

    External single-arrow arrivals admit elementary boundary certificates and
    a withdrawal study on the observed post-gain interval. max_faces limits
    explicit subset search, not the rank decomposition.
    """
    return _release(freedom, lambda: network(edges,layer), max_faces, max_switches)


def _release(freedom, get_index, max_faces, max_switches, boundary=None):
    changes=freedom.transitions
    gains=changes[changes.p1>changes.p0]
    cases={z.case:z for z in freedom.windows.itertuples()}
    ends={(z.case,z.team,z.gene,z.start):z.end for z in freedom.intervals.itertuples()}
    out,mech,switches=[],[],[]
    if len(gains):
        net=get_index()
        g=net[0]
    for (case,t),rows in gains.groupby(['case','layer'],sort=False):
        spec=getgraph(cases[case],net)
        bank=_withdrawal_bank(spec,boundary)
        arrivals=range(g.start[t],g.start[t+1])
        mask=sum(1<<x for x in arrivals)
        label=';'.join(g.label(x) for x in arrivals)
        old,new=sys_at(spec,t-1),sys_at(spec,t)
        faces={}
        for x in arrivals:
            faces.update(primitive(spec,t,x))
        gain=rank(red(old[1],v) for v in faces)
        for z in rows.itertuples():
            u=g.names.index(z.gene)
            a,b=focal(g,old,z.team,u),focal(g,new,z.team,u)
            pieces=decomp(a,b,old[1],mask)
            role=relation(g,arrivals[0],u,z.team) if len(arrivals)==1 else 'batch'
            out.append([case,t,g.levels[t],label,z.gene,'team' if z.team else 'required',
                        z.team,role,distance(spec,t,arrivals,u),z.p0,z.p1,z.h0,z.h1,
                        *pieces,len(faces),gain,*[';'.join(g.label(e) for e in v[2]) for v in (a,b)]])
            if role!='external':
                continue
            relevant=old
            if not z.team and any(e==arrivals[0] for e,_,_ in new[2]):
                relevant=old[0],old[1],old[2]+[(arrivals[0],g.edges[arrivals[0]][0],mask)]
            cert=_cuts(g,relevant,faces,z.team,u,z.p1,max_faces)
            end=ends[case,z.team,z.gene,t]
            delay,spans=_withdraw(spec,z,u,end,max_switches,bank) if max_switches>0 else ([None]*5,[])
            mech.append([case,t,label,z.team,z.gene,*cert,*delay])
            switches.extend(spans)
    return Release(pd.DataFrame(out,columns=_GAIN),pd.DataFrame(mech,columns=_MECH),
                   pd.DataFrame(switches,columns=_SWITCH))
