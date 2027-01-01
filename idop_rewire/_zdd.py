"""Minimal source teams as an ordered zero-suppressed decision diagram."""
from ._routes import ones

def sort_family(fam):
    return sorted(fam,key=lambda t:(t.bit_count(),tuple(ones(t))))



def incidence(clauses):
    raw = {}
    for i,clause in enumerate(clauses):
        for v in ones(clause):
            raw[v] = raw.get(v,0) | (1<<i)
    groups = {}
    for v,row in sorted(raw.items()):
        groups.setdefault(row,[]).append(v)
    rows = sorted(groups,key=lambda m:-m.bit_count())
    return [(v,row) for row in rows for v in groups[row]]


class Diagram:
    """Node 0 denotes no sets. Node 1 contains the empty set only."""
    def __init__(self,clauses):
        cols=incidence(clauses)
        n=len(cols)
        var=[n,n]
        lo=[0,0]
        hi=[0,0]
        unique={}
        memo={}
        differ={}
        def node(i,a,b):
            if not b:return a
            key=i,a,b
            j=unique.get(key)
            if j is None:
                j=len(var)
                unique[key]=j
                var.append(i);lo.append(a);hi.append(b)
            return j
        def minus(a,b):
            if not a or a==b:return 0
            if not b:return a
            i=var[a]
            while var[b]<i:b=lo[b]
            if not b:return a
            if a==b:return 0
            key=a,b
            j=differ.get(key)
            if j is None:
                if i<var[b]:
                    j=node(i,minus(lo[a],b),hi[a])
                else:
                    j=node(i,minus(lo[a],lo[b]),minus(hi[a],hi[b]))
                differ[key]=j
            return j
        suffix=[0]*(n+1)
        for i in range(n-1,-1,-1):
            suffix[i]=suffix[i+1]|cols[i][1]
        # Minimal transversals: skipped x must hit all outstanding clauses.
        # Taking x leaves only clauses missing x. Drop exactly the solutions
        # that can also hit everything without x (Knuth-Imai recurrence).
        def solve(i,pending):
            if not pending:return 1
            if pending & ~suffix[i]:return 0
            while not cols[i][1]&pending:i+=1
            key=i,pending
            j=memo.get(key)
            if j is None:
                j0=solve(i+1,pending)
                j1=solve(i+1,pending & ~cols[i][1])
                j=node(i,j0,minus(j1,j0))
                memo[key]=j
            return j
        self.root=solve(0,(1<<len(clauses))-1)
        self.bits=[0,0]+[1<<cols[i][0] for i in var[2:]]
        self.lo=lo
        self.hi=hi
        self.states=len(memo)
        self.built=len(var)-2
        unique.clear();differ.clear();memo.clear()
        del solve,minus

    def info(self):
        counts={0:0,1:1}
        def visit(i):
            if i not in counts:
                counts[i]=visit(self.lo[i])+visit(self.hi[i])
            return counts[i]
        count=visit(self.root)
        del visit
        return count,len(counts)-2

    def masks(self):
        stack=[(self.root,0)]
        while stack:
            i,row=stack.pop()
            while i>1:
                stack.append((self.hi[i],row|self.bits[i]))
                i=self.lo[i]
            if i:yield row

def transpose(clauses):
    return sort_family(Diagram(clauses).masks())
