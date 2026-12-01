"""
Shortest paths for ``POST /optimize`` with ``"solver": "graph"``.

Pure Python (``heapq``), so it runs in any Lambda without extra layers and can validate in the
API Lambda. Payload::

    {
      "meta": {"problem_id": "...", "solver": "graph", "algorithm": "auto"},
      "graph": {
        "directed": true,
        "nodes": ["A", "B", "C"]                                  # or objects with coordinates:
                 # [{"id": "YVR", "lat": 49.19, "lon": -123.18}, {"id": "B", "x": 3, "y": 4}],
        "edges": [["A", "B", 4], {"from": "B", "to": "C", "weight": 2.5}, ["A", "C"]]
        # or instead of edges: "adjacency": {"A": {"B": 4, "C": 7}, "B": {"C": 2}}
      },
      "source": "A",
      "target": "C",            # optional: a node, a list of nodes, or omitted for every node
      "options": {"heuristic": "euclidean", "heuristic_scale": 1.0, "include_paths": null}
    }

Results: ``fun``/``path`` for a single target; ``paths`` ({node: {distance, path, edges}}) for several
targets or for every node of a graph with <= 1000 nodes; for bigger all-node queries ``distances`` plus
``predecessors`` (walk back to the source to rebuild a path), which keeps responses under Lambda's
6 MB limit. ``options.include_paths`` overrides either way.

Algorithms (``meta.algorithm``):
* ``auto`` (default) -- ``bfs`` if every weight is 1, ``bellman_ford`` if any weight is negative,
  otherwise ``dijkstra``. A* is only used when asked for.
* ``dijkstra`` -- non-negative weights.
* ``bellman_ford`` -- negative weights allowed; reports a reachable negative cycle.
* ``astar`` -- Dijkstra guided by straight-line distance from node coordinates (``x``/``y`` or
  ``lat``/``lon``). Only correct when no edge is shorter than the heuristic distance between its
  ends; that's checked, and if it fails we fall back to Dijkstra and say so.
* ``bfs`` -- fewest edges (weights ignored).

Edges default to weight 1. Undirected graphs add each edge both ways (so a negative undirected
edge is itself a negative cycle).
"""
import heapq
import math
import time

ALGORITHMS = ("auto", "dijkstra", "bellman_ford", "astar", "bfs")
ALGORITHM_ALIASES = {"a*": "astar", "a_star": "astar", "bellman-ford": "bellman_ford", "bellmanford": "bellman_ford",
                     "breadth_first": "bfs", "djikstra": "dijkstra"}
HEURISTICS = ("euclidean", "manhattan", "haversine")
MAX_NODES = 200_000
MAX_EDGES = 1_000_000
EARTH_RADIUS_KM = 6371.0088
INLINE_PATHS_MAX_NODES = 1000  # all-nodes mode above this returns distances + predecessors instead of paths


class GraphPayloadError(ValueError):
    def __init__(self, errors):
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _node_id(v):
    return v if isinstance(v, (str, int)) and not isinstance(v, bool) else None


# ------------------------------------------------------------------------------------------------
# validation / normalization
# ------------------------------------------------------------------------------------------------

def validate_graph_payload(payload, algorithm=None):
    """Normalize a graph payload; raise GraphPayloadError listing every problem."""
    errors = []
    meta = payload.get("meta") or {}
    algorithm = str(algorithm or meta.get("algorithm") or "auto").strip().lower()
    algorithm = ALGORITHM_ALIASES.get(algorithm, algorithm)
    if algorithm not in ALGORITHMS:
        errors.append(f"meta.algorithm must be one of {', '.join(ALGORITHMS)}")

    graph = payload.get("graph")
    if not isinstance(graph, dict):
        raise GraphPayloadError(errors + ["graph is required: {\"nodes\": [...], \"edges\": [...]} or {\"adjacency\": {...}}"])
    directed = graph.get("directed", True)
    if not isinstance(directed, bool):
        errors.append("graph.directed must be true or false")
        directed = True

    # --- nodes (optional when edges/adjacency name them) ------------------------------------
    nodes, coords = [], {}
    seen = set()

    def add_node(n):
        if n not in seen:
            seen.add(n)
            nodes.append(n)

    raw_nodes = graph.get("nodes") or []
    if not isinstance(raw_nodes, list):
        errors.append("graph.nodes must be a list")
        raw_nodes = []
    for i, n in enumerate(raw_nodes):
        if isinstance(n, dict):
            nid = _node_id(n.get("id", n.get("name")))
            if nid is None:
                errors.append(f"graph.nodes[{i}] needs an 'id' (string or integer)")
                continue
            if nid in seen:
                errors.append(f"duplicate node {nid!r}")
            add_node(nid)
            if "lat" in n or "lon" in n:
                if _is_number(n.get("lat")) and _is_number(n.get("lon")):
                    coords[nid] = ("geo", float(n["lat"]), float(n["lon"]))
                else:
                    errors.append(f"graph.nodes[{i}] lat/lon must both be numbers")
            elif "x" in n or "y" in n:
                if _is_number(n.get("x")) and _is_number(n.get("y")):
                    coords[nid] = ("xy", float(n["x"]), float(n["y"]))
                else:
                    errors.append(f"graph.nodes[{i}] x/y must both be numbers")
        else:
            nid = _node_id(n)
            if nid is None:
                errors.append(f"graph.nodes[{i}] must be a string, an integer, or an object with 'id'")
                continue
            if nid in seen:
                errors.append(f"duplicate node {nid!r}")
            add_node(nid)
    declared = set(seen)

    # --- edges --------------------------------------------------------------------------------
    edges = []

    def add_edge(u, v, w, label):
        if _node_id(u) is None or _node_id(v) is None:
            errors.append(f"{label}: endpoints must be strings or integers")
            return
        if w is None:
            w = 1.0
        if not _is_number(w):
            errors.append(f"{label}: weight must be a finite number")
            return
        if declared and (u not in declared or v not in declared):
            missing = [x for x in (u, v) if x not in declared]
            errors.append(f"{label}: unknown node(s) {missing} (not in graph.nodes)")
            return
        add_node(u)
        add_node(v)
        edges.append((u, v, float(w)))

    raw_edges, adjacency = graph.get("edges"), graph.get("adjacency")
    if raw_edges is None and adjacency is None:
        errors.append("graph needs 'edges' or 'adjacency'")
    if raw_edges is not None:
        if not isinstance(raw_edges, list):
            errors.append("graph.edges must be a list")
        else:
            for i, e in enumerate(raw_edges):
                label = f"graph.edges[{i}]"
                if isinstance(e, dict):
                    add_edge(e.get("from", e.get("source", e.get("u"))), e.get("to", e.get("target", e.get("v"))),
                             e.get("weight", e.get("cost", e.get("w"))), label)
                elif isinstance(e, list) and len(e) in (2, 3):
                    add_edge(e[0], e[1], e[2] if len(e) == 3 else None, label)
                else:
                    errors.append(f"{label} must be [from, to], [from, to, weight] or an object with from/to/weight")
    if adjacency is not None:
        if not isinstance(adjacency, dict):
            errors.append("graph.adjacency must be an object: {node: {neighbour: weight}}")
        else:
            for u, nbrs in adjacency.items():
                if isinstance(nbrs, dict):
                    for v, w in nbrs.items():
                        add_edge(u, v, w, f"graph.adjacency[{u!r}][{v!r}]")
                elif isinstance(nbrs, list):
                    for v in nbrs:
                        add_edge(u, v, None, f"graph.adjacency[{u!r}]")
                else:
                    errors.append(f"graph.adjacency[{u!r}] must map neighbours to weights")
                if _node_id(u) is not None:
                    add_node(u)

    if len(nodes) > MAX_NODES:
        errors.append(f"at most {MAX_NODES} nodes are supported")
    if len(edges) > MAX_EDGES:
        errors.append(f"at most {MAX_EDGES} edges are supported")

    # --- source / target ------------------------------------------------------------------------
    source = payload.get("source", payload.get("start"))
    if _node_id(source) is None:
        errors.append("source is required (a node id)")
    elif source not in seen:
        errors.append(f"source {source!r} is not a node in the graph")

    target = payload.get("target", payload.get("targets", payload.get("end")))
    if target is None:
        targets = None
    else:
        targets = target if isinstance(target, list) else [target]
        bad = [t for t in targets if _node_id(t) is None or t not in seen]
        if bad:
            errors.append(f"target(s) {bad} are not nodes in the graph")

    options = payload.get("options") or {}
    if not isinstance(options, dict):
        errors.append("options must be an object")
        options = {}
    heuristic = options.get("heuristic")
    if heuristic is not None and heuristic not in HEURISTICS:
        errors.append(f"options.heuristic must be one of {', '.join(HEURISTICS)}")
    if options.get("include_paths") is not None and not isinstance(options.get("include_paths"), bool):
        errors.append("options.include_paths must be true or false")
    scale = options.get("heuristic_scale", 1.0)
    if not _is_number(scale) or scale <= 0:
        errors.append("options.heuristic_scale must be a positive number")

    if algorithm == "dijkstra" and any(w < 0 for _, _, w in edges):
        errors.append("dijkstra needs non-negative weights; use algorithm 'bellman_ford' (or 'auto')")
    if algorithm == "astar":
        missing = [n for n in nodes if n not in coords]
        if missing:
            errors.append(f"astar needs coordinates (x/y or lat/lon) on every node; missing for {missing[:5]}")
        kinds = {c[0] for c in coords.values()}
        if len(kinds) > 1:
            errors.append("astar: use either x/y or lat/lon coordinates on every node, not a mix")
        if not targets or len(targets) != 1:
            errors.append("astar needs exactly one target")

    if errors:
        raise GraphPayloadError(errors)

    return {
        "kind": "graph",
        "meta": {**meta, "solver": "graph", "algorithm": algorithm},
        "directed": directed,
        "nodes": nodes,
        "coords": coords,
        "edges": edges,
        "source": source,
        "targets": targets,
        "options": options,
    }


# ------------------------------------------------------------------------------------------------
# algorithms (all return dist, pred, explored)
# ------------------------------------------------------------------------------------------------

def _adjacency(problem):
    adj = {n: [] for n in problem["nodes"]}
    for u, v, w in problem["edges"]:
        adj[u].append((v, w))
        if not problem["directed"]:
            adj[v].append((u, w))
    return adj


def dijkstra(adj, source, targets=None, heuristic=None):
    """Dijkstra (or A* when ``heuristic`` is given). Stops early once every target is settled."""
    dist, pred = {source: 0.0}, {source: None}
    remaining = set(targets) if targets else None
    h = heuristic or (lambda n: 0.0)
    heap, counter, settled = [(h(source), 0, source)], 1, set()
    while heap:
        _, _, u = heapq.heappop(heap)
        if u in settled:
            continue
        settled.add(u)
        if remaining is not None:
            remaining.discard(u)
            if not remaining:
                break
        du = dist[u]
        for v, w in adj[u]:
            nd = du + w
            if v not in dist or nd < dist[v]:
                dist[v], pred[v] = nd, u
                heapq.heappush(heap, (nd + h(v), counter, v))
                counter += 1  # tie-breaker: node ids of mixed types never get compared
    return dist, pred, len(settled)


def bellman_ford(problem, source):
    """Returns (dist, pred, explored, negative_cycle or None)."""
    arcs = list(problem["edges"])
    if not problem["directed"]:
        arcs += [(v, u, w) for u, v, w in problem["edges"]]
    dist, pred = {source: 0.0}, {source: None}
    n = len(problem["nodes"])
    for _ in range(max(n - 1, 0)):
        changed = False
        for u, v, w in arcs:
            if u in dist and dist[u] + w < dist.get(v, math.inf):
                dist[v], pred[v] = dist[u] + w, u
                changed = True
        if not changed:
            return dist, pred, len(dist), None
    for u, v, w in arcs:
        if u in dist and dist[u] + w < dist.get(v, math.inf):
            # Walk back n steps to land inside the cycle, then collect it.
            pred[v] = u
            x = v
            for _ in range(n):  # n steps back along predecessors always lands inside the cycle
                x = pred.get(x)
                if x is None:
                    return dist, pred, len(dist), [v]  # defensive: report the node, cycle unknown
            cycle, y = [x], pred[x]
            while y != x:
                cycle.append(y)
                y = pred[y]
            cycle.append(x)
            return dist, pred, len(dist), list(reversed(cycle))
    return dist, pred, len(dist), None


def bfs(adj, source, targets=None):
    from collections import deque

    dist, pred = {source: 0.0}, {source: None}
    remaining = set(targets) if targets else None
    queue = deque([source])
    while queue:
        u = queue.popleft()
        if remaining is not None:
            remaining.discard(u)
            if not remaining:
                break
        for v, _ in adj[u]:
            if v not in dist:
                dist[v], pred[v] = dist[u] + 1.0, u
                queue.append(v)
    return dist, pred, len(dist)


def _distance_fn(problem):
    kinds = {c[0] for c in problem["coords"].values()}
    name = problem["options"].get("heuristic") or ("haversine" if kinds == {"geo"} else "euclidean")
    scale = float(problem["options"].get("heuristic_scale", 1.0))
    coords = problem["coords"]

    def dist(a, b):
        _, p1, q1 = coords[a]
        _, p2, q2 = coords[b]
        if name == "haversine":
            lat1, lon1, lat2, lon2 = map(math.radians, (p1, q1, p2, q2))
            s = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
            return scale * 2 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(s)))
        if name == "manhattan":
            return scale * (abs(p1 - p2) + abs(q1 - q2))
        return scale * math.hypot(p1 - p2, q1 - q2)

    return name, dist


def _path(pred, target):
    path, x = [], target
    while x is not None:
        path.append(x)
        x = pred[x]
    return list(reversed(path))


# ------------------------------------------------------------------------------------------------
# entry point
# ------------------------------------------------------------------------------------------------

def solve(problem):
    started = time.perf_counter()
    meta, edges = problem["meta"], problem["edges"]
    algorithm = meta["algorithm"]
    weights = [w for _, _, w in edges]
    notes = []

    if algorithm == "auto":
        if all(w == 1.0 for w in weights):
            algorithm = "bfs"
        elif any(w < 0 for w in weights):
            algorithm = "bellman_ford"
        else:
            algorithm = "dijkstra"

    adj = _adjacency(problem)
    source, targets = problem["source"], problem["targets"]
    negative_cycle = None
    heuristic_name = None

    if algorithm == "astar":
        heuristic_name, d = _distance_fn(problem)
        # A* with a consistent heuristic is exact; for a metric heuristic that means no edge may be
        # shorter than the straight-line distance between its ends.
        bad = next(((u, v, w) for u, v, w in edges if w + 1e-9 * max(1.0, abs(w)) < d(u, v)), None)
        if bad is not None:
            u, v, w = bad
            notes.append(f"edge {u!r}->{v!r} has weight {w:g} but the {heuristic_name} distance is {d(u, v):g}, so A* "
                         f"could return a non-shortest path; used dijkstra instead (scale the heuristic with "
                         f"options.heuristic_scale if weights are in other units)")
            algorithm = "dijkstra"
            dist, pred, explored = dijkstra(adj, source, targets)
        else:
            goal = targets[0]
            dist, pred, explored = dijkstra(adj, source, targets, heuristic=lambda n: d(n, goal))
    elif algorithm == "dijkstra":
        dist, pred, explored = dijkstra(adj, source, targets)
    elif algorithm == "bellman_ford":
        dist, pred, explored, negative_cycle = bellman_ford(problem, source)
    else:
        dist, pred, explored = bfs(adj, source, targets)

    result = {
        "problem_id": meta.get("problem_id"),
        "solver": "graph",
        "algorithm": algorithm,
        "source": source,
        "nodes_explored": explored,
        "x": None,
        "variables": None,
    }
    if heuristic_name and algorithm == "astar":
        result["heuristic"] = heuristic_name

    if negative_cycle is not None:
        result.update(status="unbounded", success=False, fun=None,
                      message="A negative cycle is reachable from the source, so shortest paths are unbounded",
                      negative_cycle=negative_cycle)
    else:
        wanted = targets if targets is not None else list(problem["nodes"])
        include_paths = problem["options"].get("include_paths")
        if include_paths is None:  # full paths for every node of a big graph blow Lambda's 6 MB response cap
            include_paths = targets is not None or len(problem["nodes"]) <= INLINE_PATHS_MAX_NODES
        if include_paths:
            paths = {}
            for t in wanted:
                if t in dist:
                    p = _path(pred, t)
                    paths[str(t)] = {"distance": dist[t], "path": p, "edges": len(p) - 1}
                else:
                    paths[str(t)] = {"distance": None, "path": None, "edges": None}
            result["paths"] = paths
        else:
            result["distances"] = {str(t): dist.get(t) for t in wanted}
            # follow predecessors back to the source to rebuild any path
            result["predecessors"] = {str(t): pred[t] for t in wanted if t in dist}
        unreachable = [t for t in wanted if t not in dist]
        if targets is not None and len(targets) == 1:
            t = targets[0]
            result.update(fun=dist.get(t), path=_path(pred, t) if t in dist else None)
        else:
            result["fun"] = None
        if unreachable and targets is not None:
            result.update(status="infeasible", success=False,
                          message=f"No path from {source!r} to {', '.join(map(repr, unreachable))}")
        else:
            result.update(status="optimal", success=True,
                          message="Shortest path found" if targets is not None and len(targets) == 1
                          else f"Shortest paths from {source!r} computed"
                          + (f"; {len(unreachable)} node(s) unreachable" if unreachable else ""))
        if algorithm == "bfs":
            result["note"] = "bfs counts edges (weights ignored); distances are numbers of hops"

    if notes:
        result["notes"] = notes
    result["problem_class"] = {
        "type": "shortest_path",
        "description": ("Shortest path in a " + ("directed" if problem["directed"] else "undirected")
                        + " graph" + (" with negative weights" if any(w < 0 for w in weights) else "")),
        "nodes": len(problem["nodes"]),
        "edges": len(edges),
        "negative_weights": any(w < 0 for w in weights),
        "unweighted": all(w == 1.0 for w in weights),
        "recommended_solver": "graph",
        "recommended_algorithm": ("bellman_ford" if any(w < 0 for w in weights)
                                  else "bfs" if all(w == 1.0 for w in weights) else "dijkstra"),
    }
    result["runtime_ms"] = round((time.perf_counter() - started) * 1000, 2)
    return result
