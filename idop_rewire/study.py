"""Expression, source attribution, path homology and cooperative recovery."""
from dataclasses import dataclass

import pandas as pd

from .cooperation import Cooperation, _cooperate
from .joint import _filtration, _pairs
from .higher import Higher, _from_graph
from .participation import Participation, _participation
from .pipeline import Network
from .plasticity import Plasticity, _index, _plasticity
from .release import Release, _release
from .topology import Trace, analyze, _edges


@dataclass
class Study:
    """A single rewiring layer followed from joint loss through source switches."""
    trace: Trace | None
    joint: pd.DataFrame
    cooperation: Cooperation
    participation: Participation
    plasticity: Plasticity
    release: Release
    higher: Higher | None = None


def follow(edges, layer='source', *, backend='auto', max_faces=12, max_switches=3,
           orders=(), teams=()):
    """Continue from a Trace, Network or directed edge table."""
    history = edges if isinstance(edges, Trace) else None
    if history is not None:
        edges = history.edges
    elif isinstance(edges, Network):
        edges = _edges(edges)[0]
    graph_data = _filtration(edges, layer, backend)
    pairs = _pairs(*graph_data, layer)
    orders, teams = tuple(orders), tuple(teams)
    high = (_from_graph(graph_data, pairs, orders, teams, backend)
            if orders or teams else None)
    coop, graph, events, boundary = _cooperate(edges, layer)
    scores = _participation(graph, coop)
    index = _index(graph, events.values())
    freedom = _plasticity(coop, lambda: index, boundary)
    changes = _release(freedom, lambda: index, max_faces, max_switches, boundary)
    return Study(history, pairs, coop, scores, freedom, changes, high)


def study(xs, names, *, layer='source', mode='quick', matching='contrast',
          solver='raw', compression='auto', max_dim=1, max_paths=100_000,
          representatives=True, backend='auto', max_faces=12, max_switches=3,
          orders=(), teams=()):
    """Fit both groups and follow one layer. Cooperation uses H1 events."""
    if max_dim not in (1, 2):
        raise ValueError("Cooperative recovery needs degree one. Use max_dim=1 or 2.")
    tr = analyze(xs, names, mode=mode, matching=matching, solver=solver,
                 compression=compression, layers=(layer,), max_dim=max_dim,
                 max_paths=max_paths, representatives=representatives, backend=backend)
    return follow(tr, layer, backend=backend, max_faces=max_faces,
                  max_switches=max_switches, orders=orders, teams=teams)
