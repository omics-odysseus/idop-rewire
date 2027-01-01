"""Recover source coalitions on a fixed directed rewiring layer."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import reduce
from operator import or_
from time import perf_counter
import pandas as pd
import numpy as np

from ._routes import ones, add, red, basis, insert, reduce_tag
from ._dependency import dependencies, PAIR, TASK, SINGLE, CONFLICT
from ._logic import changes, quotient, names, signature, span, tree, render
from ._recovery import Background, Recovery, smallest, dispensable


@dataclass
class Cooperation:
    """Tabular results for one comparison. Context IDs are local to this result."""
    pairs: pd.DataFrame
    divisions: pd.DataFrame
    effects: pd.DataFrame
    conflicts: pd.DataFrame
    recovery: pd.DataFrame
    first: pd.DataFrame
    alternate: pd.DataFrame
    contexts: pd.DataFrame
    teams: pd.DataFrame
    segments: pd.DataFrame
    lifetimes: pd.DataFrame
    switches: pd.DataFrame
    controls: pd.DataFrame
    events: int
    elapsed: dict


KEYS = ['i','j','birth','avoid','e','f']
RECOVERY = 'start end minimum count teams in_all_minima required_sources required_vertices transit_required'.split()
SPAN = 'start end layers threshold until_exclusive layer_fraction weight_fraction left_boundary right_boundary'.split()
CASE = ['case', *KEYS, 'first']
EMPTY = {
    'recovery': KEYS + RECOVERY,
    'first': CASE + 'old_pairs_lost partial_only'.split() + [
        f'{side}_{field}' for side in ('base', 'e', 'f') for field in ('min','teams','source','vertex')
    ] + RECOVERY[2:] + ['new_source', 'new_vertex'],
    'alternate': CASE + 'only_source still_must_visit next_min count alternatives'.split(),
    'contexts': CASE + ('last layers w_first w_after states initial_layers initial_weight_fraction '
        'initial_min last_min same_cheapest initial_must last_must single_layer interior_single '
        'team_initial team_all team_distinct clause_initial clause_all clause_distinct '
        'shortest longest smallest_count larger_count total by_size mandatory only_shortest '
        'additional_sources clauses logic sources read_once max_overlap formula').split(),
    'teams': 'case size larger sources new_arrows'.split(),
    'segments': ['case','step'] + SPAN + ('change minimum cheapest mandatory teams clauses '
        'teams_added teams_retired clauses_added clauses_retired formula').split(),
    'lifetimes': ['case','role','members','size'] + SPAN,
    'switches': 'case layer threshold incoming new_teams older_arrows_suffice arrival_required'.split(),
    'controls': ('case larger minimal_original either_enough one_single different_members '
                 'same_member conditional_members').split(),
}


def _edges(table, layer):
    from .topology import Trace, _edges as derive
    from .pipeline import Network
    if isinstance(table, Network):
        table = derive(table)[0]
    elif isinstance(table, Trace):
        table = table.edges
    col = layer if layer in ('total', 'weight') else 'd_' + layer
    scores = np.abs(table[col].to_numpy(dtype=float))
    if not np.isfinite(scores).all():
        raise ValueError('Supply finite edge weights.')
    uv = table.loc[scores > 0, ['source','target']]
    if uv.isna().any().any() or uv.duplicated().any() or (uv.source == uv.target).any():
        raise ValueError('Use one row per ordered pair of distinct genes in a single network.')
    nodes = set(uv.source) | set(uv.target)
    labels = {str(v) for v in nodes}
    if len(labels) != len(nodes) or any(not v or set(v) & set('>+;|') for v in labels):
        raise ValueError('Use distinct gene names without the delimiters > + ; |.')
    weights = {(str(i), str(j)):float(v) for i,j,v in zip(uv.source,uv.target,scores[scores>0])}
    if len(weights) != len(uv) or any(i == j for i,j in weights):
        raise ValueError('Gene labels must remain distinct as strings.')
    return weights


def _windows(rows):
    intervals = []
    for a,b in sorted((r['start'],r['end']) for r in rows):
        if not intervals or intervals[-1][1] + 1 < a:
            intervals.append((a,b))
        else:
            intervals[-1] = intervals[-1][0], max(intervals[-1][1], b)
    return intervals


def line(key,g,start,end,teams,must,vertices):
    names=lambda ids:';'.join(g.names[i] for i in sorted(ids))
    common=set.intersection(*map(set,teams)) if teams else set()
    return dict(zip(KEYS,key),start=start,end=end,minimum=len(teams[0]) if teams else 'none',count=len(teams),
                teams='|'.join('+'.join(g.names[i]for i in t)for t in teams),in_all_minima=names(common),
                required_sources=names(must),required_vertices=names(vertices),
                transit_required=names(set(vertices)-set(must)))


def _arrows(g, R, T):
    q = R.target
    cols = defaultdict(list)
    for e,(when,u,v) in zip(R.ids,R.cols):
        if when > R.lo:
            break
        cols[u].append((e,v))
    for team in T:
        M = {}
        for u in ones(team):
            for a,v in cols[u]:
                insert(M,v,1<<a)
        rem,w = reduce_tag(M,q)
        assert not rem
        yield ';'.join(g.label(e) for e in ones(w))


def _switch(g, R, level, arrivals, case):
    prev = defaultdict(dict)
    from bisect import bisect_right
    offset = bisect_right(R.times, level)
    q = R.target >> offset
    for when, u, x in R.cols:
        if when >= level:
            break
        add(prev[u], x >> offset)
    old = sum(not red(basis(v for u in ones(t) for v in prev[u].values()),q) for t in arrivals)
    incoming = ';'.join(g.label(e) for e in range(g.start[level],g.start[level+1]))
    return dict(case=case,layer=level,threshold=g.levels[level],incoming=incoming,
                new_teams=len(arrivals),older_arrows_suffice=old,arrival_required=len(arrivals)-old)


def _controls(case, g, large, scenarios):
    counts = Counter()
    extra = 0
    for t in large:
        base,e,f = [dispensable(q, G, t) for q, G in scenarios]
        if e & f:
            counts['same_member'] += 1
            extra |= e & f
        elif e and f:
            counts['different_members'] += 1
        elif e or f:
            counts['one_single'] += 1
        elif base:
            counts['either_enough'] += 1
        else:
            counts['minimal_original'] += 1
    fields = ['minimal_original','either_enough','one_single','different_members','same_member']
    return dict(case=case,larger=len(large),**{k:counts[k] for k in fields},
                conditional_members=names(g,extra,';'))


def _initial(g, R, case, T, H, result, scenarios):
    freq = Counter(x.bit_count() for x in T)
    m = min(freq)
    short = T[:freq[m]]
    large = T[freq[m]:]
    if large:
        result['controls'].append(_controls(case,g,large,scenarios))
    for x,arrows in zip(T,_arrows(g,R,T)):
        result['teams'].append(dict(case=case,size=x.bit_count(),larger=int(x.bit_count()>m),
                                    sources=names(g,x),new_arrows=arrows))
    all_sources = reduce(or_,T)
    must = reduce(int.__and__,T)
    overlap = max((x&h).bit_count() for h in H for x in T)
    return dict(shortest=m,longest=max(freq),smallest_count=len(short),larger_count=len(large),
                total=len(T),by_size=';'.join(f'{i}:{freq[i]}' for i in sorted(freq)),
                mandatory=names(g,must,';'),only_shortest=names(g,reduce(int.__and__,short)&~must,';'),
                additional_sources=names(g,all_sources & ~reduce(or_,short),';'),
                clauses=len(H),logic=signature(g,H),sources=all_sources.bit_count(),
                read_once=int(overlap==1),max_overlap=overlap)


def _timeline(g,R,ctx,case,result,scenarios):
    lo,hi = R.lo,R.hi
    stages = []
    runs = {'team':{},'clause':{}}
    prevH=prevT=set()
    for a,b,H,T in changes(R):
        m = T[0].bit_count()
        cheap = '|'.join(names(g,x) for x in T if x.bit_count()==m)
        must = names(g,reduce(int.__and__,T),';')
        if a==lo:
            summary = _initial(g,R,case,T,H,result,scenarios)
        else:
            result['switches'].append(_switch(g,R,a,set(T)-prevT,case))
        compact = render(tree(H,T),g.names)
        for role,fam in [('team',T),('clause',H)]:
            book=runs[role]
            for x in fam:
                if x not in book:book[x]=[a,b]
                else:
                    assert a==book[x][1]+1
                    book[x][1]=b
        status='initial'
        if stages:
            prev=stages[-1]
            assert prev['end']==a-1
            status='fewer' if m<prev['minimum'] else 'new_shortest' if cheap!=prev['cheapest'] else 'larger_only'
        stages.append(dict(case=case,step=len(stages)+1,**span(g,a,b,lo,hi),
            change=status,minimum=m,cheapest=cheap,mandatory=must,teams=len(T),clauses=len(H),
            teams_added=len(set(T)-prevT),teams_retired=len(prevT-set(T)),clauses_added=len(set(H)-prevH),
            clauses_retired=len(prevH-set(H)),formula=compact))
        prevH,prevT=set(H),set(T)
    lives=[]
    for role,book in runs.items():
        for x,(a,b) in book.items():
            lives.append(dict(case=case,role=role,members=names(g,x,'+' if role=='team' else '|'),
                         size=x.bit_count(),**span(g,a,b,lo,hi)))

    info=dict(case=case,**dict(zip(KEYS,ctx)),
              first=lo,last=hi,layers=hi-lo+1,w_first=g.levels[lo],w_after=g.levels[hi+1] if hi+1<len(g.levels) else float('inf'),
              states=len(stages),initial_layers=stages[0]['layers'],
              initial_weight_fraction=stages[0]['weight_fraction'],
              initial_min=stages[0]['minimum'],last_min=stages[-1]['minimum'],
              same_cheapest=int(stages[0]['cheapest']==stages[-1]['cheapest']),
              initial_must=stages[0]['mandatory'],last_must=stages[-1]['mandatory'],
              single_layer=sum(s['layers']==1 for s in stages),
              interior_single=sum(s['layers']==1 and 0<s['step']-1<len(stages)-1 for s in stages))
    for role,book in runs.items():
        info[role+'_initial']=sum(a==lo for a,b in book.values())
        info[role+'_all']=sum(a==lo and b==hi for a,b in book.values())
        info[role+'_distinct']=len(book)

    result['contexts'].append(dict(**info,**summary,formula=stages[0]['formula']))
    result['segments'].extend(stages)
    result['lifetimes'].extend(lives)


def _run_contexts(g, events, conflicts, result, elapsed, boundary):
    groups = defaultdict(list)
    for values in conflicts:
        row = dict(zip(CONFLICT, values))
        i,j,b,k = values[:4]
        e,f = sorted((row['e'],row['f']))
        groups[i,j,b,k,e,f].append(row)
    ix = {g.label(e):e for e in range(len(g.edges))}
    ids = {g.names[i]:i for i in range(g.n)}
    cached = {}
    last = None
    bgkey = None
    for case,(ctx,rows) in enumerate(sorted(groups.items()),1):
        i,j,b,avoid,e,f = ctx
        ev, k = events[ids[i],ids[j],b], ids[avoid]
        gone = (ix[e],ix[f])
        if ctx[:4] != bgkey:
            bgkey = ctx[:4]
            bg = Background(g,ev,k)
        intervals = _windows(rows)
        for index,(lo,hi) in enumerate(intervals):
            clock = perf_counter()
            R = Recovery(g,ev,k,gone,lo,hi,raw=boundary.restrict(gone,hi),bg=bg)
            stages = R.stages()
            result['recovery'].extend(line(ctx,g,*s) for s in stages)
            elapsed['recovery'] += perf_counter()-clock
            if index:
                continue
            clock = perf_counter()
            first = result['recovery'][-len(stages)]
            failed = sorted({r['A']+'+'+r['B'] for r in rows if r['start']<=lo<=r['end'] and not r['joint']})
            rec = dict(case=case,**dict(zip(KEYS,ctx)),first=lo,old_pairs_lost='|'.join(failed),partial_only=int(not failed))
            scope = i,j,b,k,lo
            if scope != last:
                cached.clear()
                last = scope
            scenarios = []
            for tag,removed in [('base',()),('e',gone[:1]),('f',gone[1:])]:
                if removed not in cached:
                    one = Recovery(g,ev,k,removed,lo,lo,raw=boundary.restrict(removed,lo),bg=bg)
                    pairs = one.minimum(lo)
                    text = '|'.join('+'.join(g.names[i] for i in x) for x in pairs)
                    source = ';'.join(g.names[u] for u in sorted(one.forced))
                    vertex = ';'.join(g.names[u] for u in sorted(one.anchors))
                    cached[removed] = len(pairs[0]),text,source,vertex,quotient(one,lo)
                    del one
                size,text,source,vertex,space = cached[removed]
                rec[tag+'_min'] = size
                rec[tag+'_teams'] = text
                rec[tag+'_source'] = source
                rec[tag+'_vertex'] = vertex
                scenarios.append(space)
            rec.update({s:first[s] for s in RECOVERY[2:]})
            for tag,name in [('source','required_sources'),('vertex','required_vertices')]:
                rec['new_'+tag] = ';'.join(sorted(set(first[name].split(';')) - set(rec['e_'+tag].split(';')) - set(rec['f_'+tag].split(';')) - {''}))
            result['first'].append(rec)
            if failed and first['minimum']==1 and first['count']==1:
                q,G = quotient(R,lo)
                u = ids[first['teams']]
                G.pop(u,None)
                alt = smallest(q,G)
                result['alternate'].append(dict(case=case,**dict(zip(KEYS,ctx)),first=lo,
                    only_source=g.names[u],still_must_visit=int(u in R.anchors),
                    next_min=len(alt[0]) if alt else 'none',count=len(alt),
                    alternatives='|'.join('+'.join(g.names[i] for i in x) for x in alt)))
            elapsed['controls'] += perf_counter()-clock
            if failed and first['minimum'] not in ('none',0,1):
                clock = perf_counter()
                _timeline(g,R,ctx,case,result,scenarios)
                elapsed['logic'] += perf_counter()-clock


def cooperate(edges, layer='source'):
    """Trace pair allocations, joint failures, and minimal rescue rules from one network.

    Supply a Network, Trace, or table of source, target, d_source. Use layer='weight'
    for a custom weight column. Levels are one-based and right endpoints inclusive;
    threshold intervals are half open. Logic starts at the first conflict for
    contexts that need multiple sources there, and stops at the end of that window.
    """
    return _cooperate(edges, layer)[0]


def _cooperate(edges, layer):
    tic = perf_counter()
    w = _edges(edges,layer)
    g, ev, windows, splits, single, data, boundary = dependencies(w)
    elapsed = dict(dependency=perf_counter()-tic,recovery=0.,controls=0.,logic=0.)
    result = {name:[] for name in EMPTY}
    _run_contexts(g,ev,data,result,elapsed,boundary)
    del w
    pairs = pd.DataFrame(windows,columns=PAIR)
    pairs['H_residual'] = [int(x).bit_length()-1 for x in pairs.allocations]
    tables = {k:pd.DataFrame(v) if v else pd.DataFrame(columns=EMPTY[k]) for k,v in result.items()}
    out = Cooperation(pairs,pd.DataFrame(splits,columns=TASK+['start','end','strict','H_core','divisions']),
                      pd.DataFrame(single,columns=SINGLE),pd.DataFrame(data,columns=CONFLICT),
                      **tables,events=len(ev),elapsed=elapsed)
    elapsed['total'] = perf_counter()-tic
    return out, g, ev, boundary
