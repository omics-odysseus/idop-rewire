"""Independent edge-coordinate checks of the SSCR dimension."""
import random
import unittest
from itertools import combinations
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from idop_rewire import LAYERS, analyze, joint
from idop_rewire.__main__ import counts
from idop_rewire.joint import _sscr

ENGINES = ('python', 'native') if _sscr is not None else ('python',)


def span(columns):
    rows = {}
    for x in columns:
        while x:
            k = x.bit_length() - 1
            if k not in rows:
                rows[k] = x
                break
            x ^= rows[k]
    return tuple(rows.values())


def boundaries(edges):
    # Direct regular two-step paths, paired at every missing shortcut.
    idx = {pair: 1 << j for j,pair in enumerate(edges)}
    via = {}
    for a,b in edges:
        for u,c in edges:
            if b != u:
                continue
            z = idx[a,b] ^ idx[b,c]
            if a==c or (a,c) in idx:
                yield z ^ idx.get((a,c),0)
            elif (a,c) in via:
                yield z ^ via[a,c]
            else:
                via[a,c] = z


def closed(edges, omit):
    pivots = {}
    for k,(a,b) in enumerate(edges):
        if a in omit or b in omit:
            continue
        v, z = (1<<a) ^ (1<<b), 1<<k
        while v:
            p = v.bit_length()-1
            if p not in pivots:
                pivots[p] = v,z
                break
            u,x = pivots[p]
            v ^= u
            z ^= x
        if not v:
            yield z


def direct(edges,i,j):
    b = span(boundaries(edges))
    def lifted(omit):
        return span((*b,*closed(edges,omit)))
    a,d = lifted([i]),lifted([j])
    both = lifted([i,j])
    return len(a) + len(d) - len(span(a+d)) - len(both)


def beta(edges, omit=()):
    rem = [(i,j) for i,j in edges if i not in omit and j not in omit]
    return len(list(closed(rem,()))) - len(span(boundaries(rem)))


def product(p,g,h):
    return ([(i*p+s,j*p+s) for i,j in g for s in range(p)] +
            [(v*p+a,v*p+b) for v in sorted({u for e in g for u in e}) for a,b in h])


def z(n):
    return [(i,i+1) for i in range(n-1)] + [(0,n-1)]


def scores(edges, backend):
    table = pd.DataFrame(edges, columns=['source', 'target', 'weight'])
    return joint(table, layer='weight', backend=backend)


class TestSSCR(unittest.TestCase):
    def test_literature(self):
        # Liu & Liu, arXiv:2611.41724, Example 9.4 and Theorems 10.17–18.
        examples = [
            (4, [(0,1),(1,3),(0,2),(2,3)], 1, 2, (0,0,0,0,0)),
            (8, product(2,z(4),[(0,1)]), 0, 3, (1,1,1,0,1)),
            (32, product(4,z(8),z(4)), 0, 16, (2,2,2,3,0)),
        ]
        for n,e,i,j,want in examples:
            truth = {(u,v):direct(e,u,v) for u,v in combinations(range(n),2)}
            betti = tuple(beta(e,s) for s in ((),[i],[j],[i,j]))
            self.assertEqual(betti+(truth[i,j],),want)
            for engine in ENGINES:
                runs = scores([(a,b,1) for a,b in e], engine)
                self.assertEqual(dict(zip(zip(runs.gene_i,runs.gene_j),runs.q)),
                                 {p:q for p,q in truth.items() if q})
                self.assertTrue((runs.stop==float('inf')).all())

    def test_tied_and_reordered(self):
        rng = random.Random(1713)
        for n in range(3,10):
            e = [(i,j) for i in range(n) for j in range(n) if i!=j]
            rng.shuffle(e)
            records = [(a,b,1+7*t//len(e)) for t,(a,b) in enumerate(e)]
            truth = {}
            for t in range(1,8):
                current = [(i,j) for i,j,k in records if k<=t]
                for i,j in combinations(range(n),2):
                    truth[i,j,t] = direct(current,i,j)
            for engine in ENGINES:
                rng.shuffle(records)
                table = {}
                for i,j,start,end,val in scores(records,engine).itertuples(index=False,name=None):
                    for t in range(int(start),int(min(8,end))):
                        self.assertNotIn((i,j,t),table)
                        table[i,j,t] = val
                self.assertEqual(table, {k:v for k,v in truth.items() if v})

    def test_word_boundaries(self):
        for k in (63,64,65,127,128,129,257):
            n = 2*k+5
            e = []
            for v in range(2,k+3):
                w = v+k+1
                e.extend([(0,v,1),(v,1,1),(v,w,2),(w,n-1,2),(v,n-1,3)])
            for engine in ENGINES:
                out = scores(e,engine)
                target = out[(out.gene_i==0)&(out.gene_j==1)]
                self.assertEqual(list(target.itertuples(index=False,name=None)),[(0,1,2.,3.,k)])

    def test_trace(self):
        with threadpool_limits(limits=1):
            result = analyze([counts(8),counts(58)],list('ABCD'),max_paths=120_000)
        before = result.edges.copy()
        for layer in LAYERS:
            fast = result.joint(layer)
            self.assertEqual(fast.attrs['backend'],ENGINES[-1])
            pd.testing.assert_frame_equal(fast,joint(result.edges,layer,backend='python'))
        pd.testing.assert_frame_equal(before,result.edges)

    def test_source_layer(self):
        edges = pd.read_csv(Path(__file__).parent/'results'/'edges.csv',float_precision='round_trip')
        with self.assertRaises(ValueError):
            joint(edges)
        for name,count in [('GSE181919',43),('GSE103322',31),('GSE172577',7)]:
            group = edges.loc[edges.GSE==name]
            result = joint(group)
            self.assertEqual(len(result),count)
            pd.testing.assert_frame_equal(result,joint(group,backend='python'))
            if name=='GSE181919':
                x = result[(result.gene_i=='EGLN3') & (result.gene_j=='VEGFA')]
                self.assertEqual(x.q.tolist(),[1])
                self.assertAlmostEqual(x.start.item(),0.0942019299750183)
                self.assertAlmostEqual(x.stop.item(),0.423795925765464)

    def test_filtration(self):
        e = [('S','X',1),('X','T',1),('S','Y',1),('Y','T',1),('S','A',-2),
             ('A','B',2),('B','T',2),('S','Z',3),('Z','T',3),('S','T',0)]
        for engine in ENGINES:
            self.assertEqual(scores(e,engine).values.tolist(),[['X','Y',2.,3.,1]])
            self.assertTrue(scores([],engine).empty)
            with self.assertRaises(ValueError):
                scores(e + [e[0]],engine)
            with self.assertRaises(ValueError):
                scores([('S','S',1)],engine)


if __name__ == '__main__':
    unittest.main()
