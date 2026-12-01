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

PROBLEMS = ("shortest_path", "mst", "max_flow", "assignment")
PROBLEM_ALIASES = {"shortest_paths": "shortest_path", "path": "shortest_path",
                   "minimum_spanning_tree": "mst", "spanning_tree": "mst", "min_spanning_tree": "mst",
                   "maxflow": "max_flow", "maximum_flow": "max_flow", "min_cut": "max_flow", "mincut": "max_flow",
                   "flow": "max_flow", "matching": "assignment", "bipartite_matching": "assignment",
                   "linear_assignment": "assignment"}
ALGORITHMS = ("auto", "dijkstra", "bellman_ford", "astar", "bfs")
ALGORITHM_ALIASES = {"a*": "astar", "a_star": "astar", "bellman-ford": "bellman_ford", "bellmanford": "bellman_ford",
                     "breadth_first": "bfs", "djikstra": "dijkstra"}
HEURISTICS = ("euclidean", "manhattan", "haversine")
MAX_NODES = 200_000
MAX_EDGES = 1_000_000
EARTH_RADIUS_KM = 6371.0088
INLINE_PATHS_MAX_NODES = 1000
MAX_ASSIGNMENT_CELLS = 4_000_000  # dense left x right cost matrix  # all-nodes mode above this returns distances + predecessors instead of paths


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

def validate_graph_payload(payload, algorithm=None, problem=None):
    """Normalize a graph payload; raise GraphPayloadError listing every problem."""
    errors = []
    meta = payload.get("meta") or {}
    problem = str(problem or meta.get("problem") or payload.get("problem") or "shortest_path").strip().lower()
    problem = PROBLEM_ALIASES.get(problem, problem)
    if problem not in PROBLEMS:
        errors.append(f"meta.problem must be one of {', '.join(PROBLEMS)}")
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
                             e.get("weight", e.get("cost", e.get("capacity", e.get("w")))), label)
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

    # --- source / target (which ones are needed depends on the problem) -------------------------
    source = payload.get("source", payload.get("start"))
    target = payload.get("target", payload.get("targets", payload.get("end", payload.get("sink"))))
    targets, sink, left, right = None, None, None, None
    if problem in ("shortest_path", "max_flow"):
        if _node_id(source) is None:
            errors.append("source is required (a node id)")
        elif source not in seen:
            errors.append(f"source {source!r} is not a node in the graph")
    if problem == "shortest_path" and target is not None:
        targets = target if isinstance(target, list) else [target]
        bad = [t for t in targets if _node_id(t) is None or t not in seen]
        if bad:
            errors.append(f"target(s) {bad} are not nodes in the graph")
    if problem == "max_flow":
        if _node_id(target) is None:
            errors.append("max_flow needs a single 'target' (the sink)")
        elif target not in seen:
            errors.append(f"sink {target!r} is not a node in the graph")
        elif target == source:
            errors.append("source and sink must be different nodes")
        sink = target
        if any(w < 0 for _, _, w in edges):
            errors.append("max_flow capacities (edge weights) must be non-negative")
    if problem == "assignment":
        opts = payload.get("options") or {}
        declared_left = opts.get("left") if isinstance(opts, dict) else None
        if declared_left is not None:
            if not isinstance(declared_left, list) or any(n not in seen for n in declared_left):
                errors.append("options.left must be a list of nodes in the graph")
                declared_left = None
        left_set = set(declared_left) if declared_left is not None else {u for u, _, _ in edges}
        right_set = {v for _, v, _ in edges} if declared_left is None else (set(nodes) - left_set)
        both = left_set & right_set
        if both:
            errors.append(f"assignment needs a bipartite graph: {sorted(map(str, both))[:5]} appear on both sides "
                          f"(edges go from the 'left' items, e.g. workers, to the 'right' items, e.g. tasks)")
        bad = [(u, v) for u, v, _ in edges if not (u in left_set and v in right_set)]
        if bad and not both:
            errors.append(f"assignment edges must go from a left node to a right node; e.g. {bad[0]}")
        left = [n for n in nodes if n in left_set]
        right = [n for n in nodes if n in right_set]
        if len(left) * len(right) > MAX_ASSIGNMENT_CELLS:
            errors.append(f"assignment is limited to {MAX_ASSIGNMENT_CELLS:,} left x right pairs")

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

    if options.get("maximize") is not None and not isinstance(options.get("maximize"), bool):
        errors.append("options.maximize must be true or false")
    if problem != "shortest_path" and algorithm != "auto":
        errors.append(f"meta.algorithm only applies to shortest_path problems (this is {problem})")
    if problem != "shortest_path":
        pass
    elif algorithm == "dijkstra" and any(w < 0 for _, _, w in edges):
        errors.append("dijkstra needs non-negative weights; use algorithm 'bellman_ford' (or 'auto')")
    if problem == "shortest_path" and algorithm == "astar":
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
        "problem": problem,
        "sink": sink,
        "left": left,
        "right": right,
        "meta": {**meta, "solver": "graph", "algorithm": algorithm, "problem": problem},
        "directed": directed,
        "directed_given": "directed" in graph,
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
    kind = problem.get("problem", "shortest_path")
    if kind != "shortest_path":
        result = {"mst": solve_mst, "max_flow": solve_max_flow, "assignment": solve_assignment}[kind](problem)
        result["runtime_ms"] = round((time.perf_counter() - started) * 1000, 2)
        return result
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


# ------------------------------------------------------------------------------------------------
# minimum spanning tree (Kruskal)
# ------------------------------------------------------------------------------------------------

def _base_result(problem, **fields):
    return {"problem_id": problem["meta"].get("problem_id"), "solver": "graph", "problem": problem["problem"],
            "x": None, "variables": None, **fields}


def solve_mst(problem):
    maximize = bool(problem["options"].get("maximize"))
    parent = {n: n for n in problem["nodes"]}
    rank = dict.fromkeys(problem["nodes"], 0)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    tree, total = [], 0.0
    order = sorted(range(len(problem["edges"])), key=lambda i: problem["edges"][i][2], reverse=maximize)
    for i in order:
        u, v, w = problem["edges"][i]
        ru, rv = find(u), find(v)
        if ru == rv:
            continue
        if rank[ru] < rank[rv]:
            ru, rv = rv, ru
        parent[rv] = ru
        rank[ru] += rank[ru] == rank[rv]
        tree.append([u, v, w])
        total += w
    components = len({find(n) for n in problem["nodes"]})
    which = "maximum" if maximize else "minimum"
    message = f"{which.capitalize()} spanning tree found"
    if components > 1:
        message = f"Graph has {components} disconnected components; returning a {which} spanning forest"
    result = _base_result(problem, status="optimal", success=True, message=message, fun=total,
                          tree=tree, components=components)
    if problem["directed"] and problem.get("directed_given"):
        result["note"] = "spanning trees treat edges as undirected"
    result["problem_class"] = {"type": "minimum_spanning_tree" if not maximize else "maximum_spanning_tree",
                               "description": f"{which.capitalize()} spanning tree (Kruskal)",
                               "nodes": len(problem["nodes"]), "edges": len(problem["edges"]),
                               "recommended_solver": "graph"}
    return result


# ------------------------------------------------------------------------------------------------
# max flow / min cut (Dinic)
# ------------------------------------------------------------------------------------------------

def solve_max_flow(problem):
    from collections import deque

    nodes, source, sink = problem["nodes"], problem["source"], problem["sink"]
    index = {n: i for i, n in enumerate(nodes)}
    n = len(nodes)
    # arc arrays: to, capacity (residual), and the paired reverse arc is arc ^ 1
    to, cap, graph = [], [], [[] for _ in range(n)]
    original = []  # (u, v, capacity, forward arc id)

    def add_arc(u, v, c_forward, c_backward):
        graph[u].append(len(to)); to.append(v); cap.append(c_forward)
        graph[v].append(len(to)); to.append(u); cap.append(c_backward)
        return len(to) - 2

    for u, v, c in problem["edges"]:
        back = c if not problem["directed"] else 0.0  # undirected: capacity both ways on one arc pair
        original.append((u, v, c, add_arc(index[u], index[v], c, back)))

    caps = [c for _, _, c in problem["edges"]] or [1.0]
    eps = 1e-12 * max(1.0, max(caps))
    s, t = index[source], index[sink]
    flow = 0.0
    while True:
        level = [-1] * n
        level[s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            for a in graph[u]:
                if cap[a] > eps and level[to[a]] < 0:
                    level[to[a]] = level[u] + 1
                    q.append(to[a])
        if level[t] < 0:
            break
        it = [0] * n
        while True:  # blocking flow: repeatedly find an s-t path in the level graph (iterative DFS)
            path, u = [], s
            while u != t:
                while it[u] < len(graph[u]):
                    a = graph[u][it[u]]
                    if cap[a] > eps and level[to[a]] == level[u] + 1:
                        break
                    it[u] += 1
                if it[u] < len(graph[u]):
                    a = graph[u][it[u]]
                    path.append(a)
                    u = to[a]
                elif u == s:
                    break
                else:  # dead end: retreat one arc and skip it next time
                    level[u] = -1
                    a = path.pop()
                    u = to[a ^ 1]
                    it[u] += 1
            if u != t:
                break
            pushed = min(cap[a] for a in path)
            for a in path:
                cap[a] -= pushed
                cap[a ^ 1] += pushed
            flow += pushed

    # min cut: nodes reachable from the source in the final residual graph
    reach = [False] * n
    reach[s] = True
    q = deque([s])
    while q:
        u = q.popleft()
        for a in graph[u]:
            if cap[a] > eps and not reach[to[a]]:
                reach[to[a]] = True
                q.append(to[a])

    flows, cut_edges, cut_capacity = [], [], 0.0
    for u, v, c, a in original:
        f = c - cap[a]  # for undirected pairs this is the net u->v flow (negative = v->u)
        if abs(f) > eps:
            flows.append([u, v, f] if f > 0 else [v, u, -f])
        iu, iv = index[u], index[v]
        if reach[iu] and not reach[iv]:
            cut_edges.append([u, v, c]); cut_capacity += c
        elif not problem["directed"] and reach[iv] and not reach[iu]:
            cut_edges.append([v, u, c]); cut_capacity += c

    source_side = [nodes[i] for i in range(n) if reach[i]]
    result = _base_result(problem, status="optimal", success=True,
                          message=f"Maximum flow from {source!r} to {sink!r} is {flow:g}",
                          fun=flow, source=source, sink=sink, flows=flows,
                          min_cut={"capacity": cut_capacity, "edges": cut_edges,
                                   "source_side": source_side if len(source_side) <= INLINE_PATHS_MAX_NODES else None,
                                   "source_side_size": len(source_side)})
    result["problem_class"] = {"type": "max_flow", "description": "Maximum flow / minimum cut (Dinic)",
                               "nodes": n, "edges": len(problem["edges"]), "recommended_solver": "graph"}
    return result


# ------------------------------------------------------------------------------------------------
# bipartite assignment
# ------------------------------------------------------------------------------------------------

def solve_assignment(problem):
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    left, right = problem["left"], problem["right"]
    li = {n: i for i, n in enumerate(left)}
    ri = {n: i for i, n in enumerate(right)}
    maximize = bool(problem["options"].get("maximize"))
    weights = [w for _, _, w in problem["edges"]]
    # Pairs without an edge are forbidden: give them a cost no real assignment can beat, then drop them.
    big = (sum(abs(w) for w in weights) + 1.0) * (len(left) + len(right) + 1)
    matrix = np.full((len(left), len(right)), -big if maximize else big)
    allowed = np.zeros((len(left), len(right)), dtype=bool)
    for u, v, w in problem["edges"]:
        i, j = li[u], ri[v]
        better = (w > matrix[i, j]) if maximize else (w < matrix[i, j])
        if not allowed[i, j] or better:  # parallel edges: keep the best
            matrix[i, j], allowed[i, j] = w, True
    rows, cols = linear_sum_assignment(matrix, maximize=maximize)
    pairs = [[left[i], right[j], float(matrix[i, j])] for i, j in zip(rows, cols) if allowed[i, j]]
    total = sum(p[2] for p in pairs)
    matched_left = {p[0] for p in pairs}
    matched_right = {p[1] for p in pairs}
    unassigned_left = [n for n in left if n not in matched_left]
    unassigned_right = [n for n in right if n not in matched_right]
    full = min(len(left), len(right))
    message = f"Assigned {len(pairs)} of {full} possible pairs at {'maximum total weight' if maximize else 'minimum total cost'}"
    if len(pairs) < full:
        message += " (missing edges make a complete assignment impossible)"
    result = _base_result(problem, status="optimal", success=True, message=message, fun=total,
                          assignment={str(p[0]): p[1] for p in pairs}, pairs=pairs,
                          unassigned_left=unassigned_left, unassigned_right=unassigned_right)
    result["problem_class"] = {"type": "assignment",
                               "description": "Bipartite assignment: as many pairs as possible, then "
                                              + ("maximum total weight" if maximize else "minimum total cost"),
                               "left": len(left), "right": len(right), "edges": len(problem["edges"]),
                               "recommended_solver": "graph"}
    return result
