"""Graph solver: checked against scipy.sparse.csgraph on random graphs, plus edge cases."""
import math
import random

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

from chalicelib.schema import PayloadError
from chalicelib.solvers import solve


def random_graph(n, m, seed, lo=1, hi=20, directed=True):
    rng = random.Random(seed)
    edges = {}
    while len(edges) < m:
        u, v = rng.randrange(n), rng.randrange(n)
        if u != v and (directed or (v, u) not in edges):
            edges[(u, v)] = rng.randint(lo, hi)
    return [[u, v, w] for (u, v), w in edges.items()]


def reference(n, edges, directed, method="D", unweighted=False):
    mat = np.zeros((n, n))
    for u, v, w in edges:
        mat[u, v] = 1 if unweighted else w
    return shortest_path(csr_matrix(mat), method=method, directed=directed, unweighted=unweighted)[0]


def payload(edges, n, directed=True, algorithm="auto", target=None):
    p = {"meta": {"solver": "graph", "algorithm": algorithm},
         "graph": {"directed": directed, "nodes": list(range(n)), "edges": edges}, "source": 0}
    if target is not None:
        p["target"] = target
    return p


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("directed", [True, False])
@pytest.mark.parametrize("algorithm", ["dijkstra", "bellman_ford", "auto"])
def test_all_distances_match_scipy(seed, directed, algorithm):
    n = 60
    edges = random_graph(n, 240, seed, directed=directed)
    r = solve(payload(edges, n, directed, algorithm))
    ref = reference(n, edges, directed)
    for node in range(n):
        got = r["paths"][str(node)]["distance"]
        assert (got is None and math.isinf(ref[node])) or got == pytest.approx(ref[node])
    # each reported path really has the reported length
    w = {(u, v): wt for u, v, wt in edges}
    if not directed:
        w.update({(v, u): wt for u, v, wt in edges})
    for node, info in r["paths"].items():
        if info["path"]:
            assert sum(w[(a, b)] for a, b in zip(info["path"], info["path"][1:])) == pytest.approx(info["distance"])


def test_negative_weights_auto_uses_bellman_ford():
    n = 40
    edges = random_graph(n, 150, 7, lo=-5, hi=20)
    # keep it acyclic so there are no negative cycles: only edges u < v
    edges = [[u, v, w] for u, v, w in edges if u < v]
    r = solve(payload(edges, n))
    assert r["algorithm"] == "bellman_ford" and r["status"] == "optimal"
    ref = reference(n, edges, True, method="BF")
    for node in range(n):
        got = r["paths"][str(node)]["distance"]
        assert (got is None and math.isinf(ref[node])) or got == pytest.approx(ref[node])


def test_negative_cycle_is_reported_with_the_cycle():
    edges = [["s", "a", 1], ["a", "b", 2], ["b", "c", -4], ["c", "a", 1], ["c", "t", 1]]
    r = solve({"meta": {"solver": "graph"}, "graph": {"edges": edges}, "source": "s", "target": "t"})
    assert r["status"] == "unbounded" and not r["success"]
    cyc = r["negative_cycle"]
    w = {(u, v): wt for u, v, wt in edges}
    assert cyc[0] == cyc[-1] and sum(w[(a, b)] for a, b in zip(cyc, cyc[1:])) < 0


def test_unweighted_auto_uses_bfs_hops():
    r = solve({"meta": {"solver": "graph"}, "graph": {"edges": [["a", "b"], ["b", "c"], ["a", "d"], ["d", "e"], ["e", "c"]]},
               "source": "a", "target": "c"})
    assert r["algorithm"] == "bfs" and r["fun"] == 2 and r["path"] == ["a", "b", "c"]


def test_unreachable_target_is_infeasible_and_all_targets_mode_reports_it():
    g = {"meta": {"solver": "graph"}, "graph": {"edges": [["a", "b", 1], ["c", "d", 1]]}, "source": "a"}
    r = solve({**g, "target": "d"})
    assert r["status"] == "infeasible" and r["fun"] is None and r["path"] is None
    r = solve(g)
    assert r["status"] == "optimal" and r["paths"]["d"]["distance"] is None and "unreachable" in r["message"]


def test_astar_on_grid_matches_dijkstra_and_explores_less():
    k = 30
    nodes = [{"id": f"{i},{j}", "x": i, "y": j} for i in range(k) for j in range(k)]
    rng = random.Random(3)
    edges = []
    for i in range(k):
        for j in range(k):
            for di, dj in ((1, 0), (0, 1)):
                if i + di < k and j + dj < k:
                    edges.append([f"{i},{j}", f"{i + di},{j + dj}", 1 + rng.random()])  # >= euclidean length 1
    base = {"graph": {"directed": False, "nodes": nodes, "edges": edges}, "source": "0,0", "target": f"{k - 1},{k - 1}"}
    a = solve({"meta": {"solver": "graph", "algorithm": "astar"}, **base})
    d = solve({"meta": {"solver": "graph", "algorithm": "dijkstra"}, **base})
    assert a["algorithm"] == "astar" and a["fun"] == pytest.approx(d["fun"])
    assert a["nodes_explored"] < d["nodes_explored"]


def test_astar_falls_back_when_heuristic_would_overestimate():
    nodes = [{"id": "a", "x": 0, "y": 0}, {"id": "b", "x": 10, "y": 0}, {"id": "c", "x": 10, "y": 10}]
    edges = [["a", "b", 1], ["b", "c", 1], ["a", "c", 5]]  # weights much shorter than coordinate distances
    r = solve({"meta": {"solver": "astar"}, "graph": {"nodes": nodes, "edges": edges}, "source": "a", "target": "c"})
    assert r["algorithm"] == "dijkstra" and r["fun"] == 2 and "heuristic_scale" in r["notes"][0]
    r = solve({"meta": {"solver": "astar"}, "graph": {"nodes": nodes, "edges": edges}, "source": "a", "target": "c",
               "options": {"heuristic_scale": 0.1}})
    assert r["algorithm"] == "astar" and r["fun"] == 2


def test_haversine_road_trip_with_city_names():
    cities = [{"id": "Vancouver,Canada", "lat": 49.2827, "lon": -123.1207},
              {"id": "Seattle,USA", "lat": 47.6062, "lon": -122.3321},
              {"id": "Portland,USA", "lat": 45.5152, "lon": -122.6784},
              {"id": "Spokane,USA", "lat": 47.6588, "lon": -117.4260}]
    roads = [["Vancouver,Canada", "Seattle,USA", 230], ["Seattle,USA", "Portland,USA", 280],
             ["Vancouver,Canada", "Spokane,USA", 650], ["Spokane,USA", "Portland,USA", 560]]
    r = solve({"meta": {"solver": "graph", "algorithm": "astar"}, "graph": {"directed": False, "nodes": cities, "edges": roads},
               "source": "Vancouver,Canada", "target": "Portland,USA"})
    assert r["algorithm"] == "astar" and r["heuristic"] == "haversine"
    assert r["path"] == ["Vancouver,Canada", "Seattle,USA", "Portland,USA"] and r["fun"] == 510


def test_adjacency_form_mixed_id_types_and_multiple_targets():
    r = solve({"meta": {"solver": "dijkstra"}, "graph": {"adjacency": {"a": {"b": 2, "c": 5}, "b": {"c": 1}, "c": {}}},
               "source": "a", "target": ["b", "c"]})
    assert r["paths"]["c"] == {"distance": 3.0, "path": ["a", "b", "c"], "edges": 2} and r["fun"] is None
    r = solve({"meta": {"solver": "graph"}, "graph": {"edges": [[1, "b", 1], ["b", 2, 1], [1, 2, 5]]}, "source": 1, "target": 2})
    assert r["fun"] == 2 and r["path"] == [1, "b", 2]


def test_problem_class():
    r = solve(payload([[0, 1, -1], [1, 2, 3]], 3, target=2))
    pc = r["problem_class"]
    assert pc["type"] == "shortest_path" and pc["negative_weights"] and pc["recommended_algorithm"] == "bellman_ford"


@pytest.mark.parametrize("change, fragment", [
    (lambda p: p.update(source="zzz"), "source 'zzz' is not a node"),
    (lambda p: p.update(target=["c", "q"]), "['q'] are not nodes"),
    (lambda p: p["graph"]["edges"].append(["a", "nope", 1]), "unknown node(s) ['nope']"),
    (lambda p: p["graph"]["edges"].append(["a", "c", "far"]), "weight must be a finite number"),
    (lambda p: p["graph"]["edges"].append(["a", "c", -1]) or p["meta"].update(algorithm="dijkstra"), "bellman_ford"),
    (lambda p: p["meta"].update(algorithm="astar"), "needs coordinates"),
    (lambda p: p["meta"].update(algorithm="floyd"), "meta.algorithm must be one of"),
    (lambda p: p.pop("graph"), "graph is required"),
])
def test_graph_validation_errors(change, fragment):
    p = {"meta": {"solver": "graph"}, "graph": {"nodes": ["a", "b", "c"], "edges": [["a", "b", 1], ["b", "c", 1]]},
         "source": "a", "target": "c"}
    change(p)
    with pytest.raises(PayloadError) as e:
        solve(p)
    assert fragment in " | ".join(e.value.errors)


def test_old_algos_wrapper():
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "algos"))
    from djikstra import djikstra
    assert djikstra({"S": {"A": 1, "B": 4}, "A": {"C": 10}, "B": {"C": 1}, "C": {}}, "S", "C", verbose=False) == (5.0, ["S", "B", "C"])
    assert djikstra({"a": {}, "b": {}}, "a", "b", verbose=False) == (math.inf, None)


def test_large_all_nodes_query_returns_distances_and_predecessors():
    n = 1500
    edges = random_graph(n, 6000, 11)
    r = solve(payload(edges, n))
    assert "paths" not in r and len(r["distances"]) == n
    ref = reference(n, edges, True)
    # rebuild one path from predecessors and check its length
    node = max((k for k in range(n) if not math.isinf(ref[k])), key=lambda k: ref[k])
    path, x = [], node
    while x is not None:
        path.append(x)
        x = r["predecessors"][str(x)]
    w = {(u, v): wt for u, v, wt in edges}
    path.reverse()
    assert path[0] == 0 and sum(w[(a, b)] for a, b in zip(path, path[1:])) == pytest.approx(ref[node])
    assert "paths" in solve({**payload(edges, n), "options": {"include_paths": True}})


# ------------------------------------------------------------------------------------------------
# minimum spanning tree, max flow / min cut, assignment
# ------------------------------------------------------------------------------------------------

from itertools import permutations  # noqa: E402

from scipy.sparse.csgraph import maximum_flow, minimum_spanning_tree  # noqa: E402


@pytest.mark.parametrize("seed", range(5))
def test_mst_total_matches_scipy_and_is_a_spanning_tree(seed):
    n = 50
    edges = random_graph(n, 200, seed, directed=False)
    r = solve({"meta": {"solver": "mst"}, "graph": {"directed": False, "nodes": list(range(n)), "edges": edges}})
    mat = np.zeros((n, n))
    for u, v, w in edges:
        mat[min(u, v), max(u, v)] = w
    assert r["fun"] == pytest.approx(minimum_spanning_tree(csr_matrix(mat)).sum())
    assert len(r["tree"]) == n - r["components"]


def test_maximum_spanning_tree_and_forest():
    r = solve({"meta": {"solver": "mst"}, "options": {"maximize": True},
               "graph": {"directed": False, "edges": [["a", "b", 1], ["b", "c", 2], ["a", "c", 3]]}})
    assert r["fun"] == 5 and r["problem_class"]["type"] == "maximum_spanning_tree"
    r = solve({"meta": {"solver": "mst"}, "graph": {"edges": [["a", "b", 1], ["c", "d", 1]], "directed": True}})
    assert r["components"] == 2 and "forest" in r["message"] and "undirected" in r["note"]


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("directed", [True, False])
def test_max_flow_matches_scipy_conserves_flow_and_equals_min_cut(seed, directed):
    n = 40
    edges = random_graph(n, 160, seed, lo=1, hi=30, directed=directed)
    r = solve({"meta": {"solver": "max_flow"}, "graph": {"directed": directed, "nodes": list(range(n)), "edges": edges},
               "source": 0, "target": n - 1})
    mat = np.zeros((n, n), dtype=np.int32)
    for u, v, w in edges:
        mat[u, v] += w
        if not directed:
            mat[v, u] += w
    assert r["fun"] == pytest.approx(maximum_flow(csr_matrix(mat), 0, n - 1).flow_value)
    assert r["min_cut"]["capacity"] == pytest.approx(r["fun"])  # max-flow = min-cut
    balance = dict.fromkeys(range(n), 0.0)
    for u, v, f in r["flows"]:
        balance[u] -= f
        balance[v] += f
    for node, b in balance.items():
        expected = r["fun"] if node == n - 1 else -r["fun"] if node == 0 else 0.0
        assert b == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("maximize", [False, True])
def test_assignment_matches_brute_force_with_forbidden_pairs(seed, maximize):
    rng = random.Random(seed)
    workers, tasks = [f"w{i}" for i in range(5)], [f"t{j}" for j in range(6)]
    edges = [[w, t, rng.randint(1, 30)] for w in workers for t in tasks if rng.random() < 0.6]
    r = solve({"meta": {"solver": "assignment"}, "options": {"maximize": maximize}, "graph": {"edges": edges}})
    cost = {(u, v): c for u, v, c in edges}
    left = sorted({u for u, _, _ in edges})
    right = sorted({v for _, v, _ in edges})
    best = None  # lexicographic: most pairs, then best total
    for perm in permutations(right + [None] * len(left), len(left)):
        pairs = [(u, v) for u, v in zip(left, perm) if v is not None and (u, v) in cost]
        if len({v for _, v in pairs}) != len(pairs):
            continue
        key = (len(pairs), sum(cost[p] for p in pairs) * (1 if maximize else -1))
        best = key if best is None or key > best else best
    assert len(r["pairs"]) == best[0]
    assert r["fun"] == pytest.approx(best[1] * (1 if maximize else -1))
    assert all((u, v) in cost for u, v, _ in r["pairs"])


def test_assignment_explicit_left_side():
    r = solve({"meta": {"solver": "assignment"}, "options": {"left": ["ann", "bob"]},
               "graph": {"nodes": ["ann", "bob", "am", "pm"], "edges": [["ann", "am", 1], ["bob", "am", 1]]}})
    assert len(r["pairs"]) == 1 and r["unassigned_right"] == ["pm"] and len(r["unassigned_left"]) == 1


@pytest.mark.parametrize("payload, fragment", [
    ({"meta": {"solver": "max_flow"}, "graph": {"edges": [["s", "t", -1]]}, "source": "s", "target": "t"}, "non-negative"),
    ({"meta": {"solver": "max_flow"}, "graph": {"edges": [["s", "t", 1]]}, "source": "s"}, "single 'target'"),
    ({"meta": {"solver": "max_flow"}, "graph": {"edges": [["s", "t", 1]]}, "source": "s", "target": "s"}, "must be different"),
    ({"meta": {"solver": "assignment"}, "graph": {"edges": [["a", "b", 1], ["b", "c", 1]]}}, "bipartite"),
    ({"meta": {"solver": "mst", "algorithm": "dijkstra"}, "graph": {"edges": [["a", "b", 1]]}}, "only applies to shortest_path"),
    ({"meta": {"solver": "graph", "problem": "tsp"}, "graph": {"edges": [["a", "b", 1]]}}, "meta.problem must be one of"),
])
def test_graph_problem_validation(payload, fragment):
    with pytest.raises(PayloadError) as e:
        solve(payload)
    assert fragment in " | ".join(e.value.errors)
