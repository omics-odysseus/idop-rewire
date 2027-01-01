"""Regular GLMY over F_2, degrees 0 to 2. Edge sublevels; isolated vertices stay.
Peeling, H0 and regular faces adapted from idop-glmy 0.1.0 and
idopNetworkAPP d950073a (Yu Wang and Jiaqi Tang; see LICENSE).
"""
from math import inf
from numbers import Integral


def _limit(n, edges, dimension, limit):
    if n > limit:
        raise ValueError("max_paths exceeded by the vertex set")
    count = n + len(edges)
    if dimension:
        incoming, outgoing = [0] * n, [0] * n
        for i, j in edges:
            outgoing[i] += 1
            incoming[j] += 1
        count += sum(a * b for a, b in zip(incoming, outgoing))
        if dimension == 2:
            count += sum(incoming[i] * outgoing[j] for i, j in edges)
    if count > limit:
        raise ValueError(f"{count} elementary paths exceed max_paths={limit}")


def _core(n, edges):
    # Use the final simple skeleton only for peeling, never as the filtered graph.
    neighbours = [set() for _ in range(n)]
    for i, j in edges:
        neighbours[i].add(j)
        neighbours[j].add(i)
    leaves = [i for i, hood in enumerate(neighbours) if len(hood) == 1]
    while leaves:
        i = leaves.pop()
        if not neighbours[i]:
            continue
        j = neighbours[i].pop()
        neighbours[j].remove(i)
        if len(neighbours[j]) == 1:
            leaves.append(j)
    keep = [i for i, hood in enumerate(neighbours) if hood]
    return keep, {(i, j): w for (i, j), w in edges.items() if neighbours[i] and neighbours[j]}


def _components(labels, edges, want):
    # No path compression: at a tie the original reduced column fixes the H0 representative.
    parent = [-1] * len(labels)
    rows = []
    for (i, j), t in sorted(edges.items(), key=lambda item: (item[1], item[0][0])):
        while i != j:
            if i < j:
                i, j = j, i
            if parent[i] == -1:
                parent[i] = j
                if t > 0:
                    pair = ((labels[j],), (labels[i],)) if want else ()
                    rows.append((0, 0., t, pair))
                break
            i = parent[i]
    for i, j in enumerate(parent):
        if j == -1:
            rows.append((0, 0., inf, ((labels[i],),) if want else ()))
    return rows


def _bits(vector: int):
    """Indices of nonzero entries in an F_2 vector packed into an integer."""
    while vector:
        bit = vector & -vector
        yield bit.bit_length() - 1
        vector ^= bit


def _extend(edges, n, degree):
    """Emit a path at insertion of its last required edge; count a,b,a,b once."""
    pred = [[] for _ in range(n)]
    succ = [[] for _ in range(n)]
    for (u, v), t in edges:
        pred[v].append(u)
        succ[u].append(v)
        if degree == 2:
            for b in succ[v]:
                yield (u, v, b), t
            for a in pred[u]:
                yield (a, u, v), t
        else:
            for a in succ[v]:
                for b in succ[a]:
                    yield (u, v, a, b), t
            for a in pred[u]:
                for b in succ[v]:
                    yield (a, u, v, b), t
            for b in pred[u]:
                for a in pred[b]:
                    if (a, b) != (u, v):
                        yield (a, b, u, v), t


def _faces(path):
    # Only an internal deletion can create a consecutive repeat.
    yield path[1:]
    yield path[:-1]
    for j in range(1, len(path)-1):
        if path[j-1] != path[j+1]:
            yield path[:j] + path[j+1:]


def _reduce(degree, stream, faces, alive, labels, want, last, rows):
    """Reduce full regular boundaries, never dropping a not-yet-allowed face.

    Z_p(s) intersect B_p(t) = A_p(s) intersect boundary(A_{p+1}(t)), s<=t.
    Index allowed faces by entry time and never-allowed faces after them.
    Each reduced pivot counts one intersection dimension as soon as its face
    belongs to A_p(s). A pivot preceding its face kills a zero-length class.
    """
    def translate(paths, bits):
        return tuple(tuple(labels[v] for v in paths[i]) for i in _bits(bits))

    index = {face: j for j, face in enumerate(faces)}
    reducers = {}
    paths, births = [], {}
    terminal_h1 = last and degree == 2
    missing = {}
    for j, (path, t) in enumerate(stream):
        if not last:
            paths.append(path)
        if terminal_h1:
            a, b, c = path
            left, right = index[a, b], index[b, c]
            if a == c:
                col = (1 << left) ^ (1 << right)
            else:
                # The index includes later edges. Only a permanently missing
                # shortcut pivots above every edge; its first path cancels it.
                shortcut = index.get((a, c))
                if shortcut is None:
                    first = missing.get((a, c))
                    if first is None:
                        missing[a, c] = left, right
                        continue
                    col = (1 << left) ^ (1 << right) ^ (1 << first[0]) ^ (1 << first[1])
                else:
                    col = (1 << left) ^ (1 << right) ^ (1 << shortcut)
        else:
            col = 0
            for f in _faces(path):
                col ^= 1 << index.setdefault(f, len(index))
        tag = (1 << j) if want and not last else 0
        while col:
            pivot = col.bit_length()-1
            previous = reducers.get(pivot)
            if previous is None:
                reducers[pivot] = col, tag
                if degree > 1 and pivot < len(faces):
                    start, _ = alive.pop(pivot)
                    if start < t:
                        chain = translate(faces, col) if want else ()
                        rows.append((degree-1, start, t, chain))
                break
            col ^= previous[0]
            tag ^= previous[1]
        else:
            if not last:
                births[j] = t, tag
    for start, tag in alive.values():
        rows.append((degree-1, start, inf, translate(faces, tag) if want else ()))
    return paths, births


def barcode(labels, edges, max_dim=2, max_paths=100_000, representatives=True):
    """Input: positive entry values keyed by directed pairs of integer indices."""
    if not isinstance(max_dim, Integral) or max_dim not in (0, 1, 2):
        raise ValueError("Use max_dim 0, 1 or 2.")
    if not isinstance(max_paths, Integral) or max_paths < 1:
        raise ValueError("max_paths must be a positive integer.")
    n = len(labels)
    _limit(n, edges, max_dim, max_paths)
    rows = _components(labels, edges, representatives)
    if max_dim:
        _, sub = _core(n, edges)
        if sub:
            ordered = sorted(sub.items(), key=lambda e: (e[1], e[0]))
            faces, alive = [(u,) for u in range(n)], {}
            for k in range(1, max_dim+2):
                stream = ordered if k == 1 else _extend(ordered, n, k)
                faces, alive = _reduce(k, stream, faces, alive, labels, representatives,
                                      k == max_dim+1, rows)
    rows.sort(key=lambda row: row[:3])
    return rows
