"""
Dijkstra's shortest path, kept at its original call signature.

The implementation lives in ``chalicelib/graph.py`` (used by ``POST /optimize`` with
``"solver": "graph"``); this wrapper just adapts the old ``{node: {neighbour: weight}}`` input.
The previous version here reset its heap every iteration, jumped to a neighbour while still
iterating the current node's edges (KeyError on most graphs) and built paths with ``list(node)``,
which splits multi-character names like "Vancouver,Canada" into single characters.
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chalicelib.graph import dijkstra as _dijkstra  # noqa: E402


def dijkstra(graph, src, dest, verbose=True):
    """
    Shortest path in a directed graph given as ``{node: {neighbour: weight}}`` (weights >= 0).
    :return: (cost, path) -- (math.inf, None) when ``dest`` can't be reached.
    """
    adj = {u: list(nbrs.items()) for u, nbrs in graph.items()}
    for nbrs in graph.values():
        for v in nbrs:
            adj.setdefault(v, [])
    if any(w < 0 for nbrs in adj.values() for _, w in nbrs):
        raise ValueError("Dijkstra needs non-negative weights; use bellman_ford in chalicelib/graph.py")
    if src not in adj or dest not in adj:
        raise KeyError(f"{src!r} or {dest!r} is not in the graph")

    dist, pred, _ = _dijkstra(adj, src, [dest])
    if dest not in dist:
        cost, path = math.inf, None
    else:
        cost, path, x = dist[dest], [], dest
        while x is not None:
            path.append(x)
            x = pred[x]
        path.reverse()

    if verbose:
        print("Shortest Distance: " + str(cost))
        print("Shortest Path: " + str(path))
    return cost, path


djikstra = dijkstra  # original (misspelled) name
