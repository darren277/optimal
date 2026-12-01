# Optimal – Optimisation‑as‑a‑Service

Optimal lets you submit plain‑English or JSON‑defined optimisation problems and returns optimal solutions using open‑source solvers (SymPy, PuLP, Pyomo, SciPy) or quantum‑annealing back‑ends (D‑Wave).

## Quick demo

```bash
# Classify & structure a problem
curl -G "$(chalice url)/llm_endpoint" \
     --data-urlencode "problem_description=Minimise cost subject to demand ≥ 100"
# → { "description": "...", "classification": "Linear programming" }

# Solve a toy unconstrained revenue function
curl -G "$(chalice url)/unconstrained_optimization" -d a=150 -d b=3
# → { "p_star":25, "R_star":3750 }
```

## About

This project uses Chalice (AWS Lambda and API Gateway deployment tool) to serve several different mathematical optimization tools (SymPy, SciPy, Pyomo, PuLP, DWave, etc).

There is also an LLM component in the works that is meant to translate word problems into symbolic notation for processing.

## Access

URL: https://iknaxd5pj9.execute-api.us-east-1.amazonaws.com/api/.

URL: https://optimal.apphosting.services.

Note that it requires an API token.

### `POST /optimize` – problem spec

Pick the engine with `meta.solver`:

| Solver        | Aliases          | Problem types                                   | Variable types                    | Optimum |
| ------------- | ---------------- | ----------------------------------------------- | --------------------------------- | ------- |
| `scipy_slsqp` | `scipy`, `slsqp` | Continuous nonlinear (NLP, QP via `quad(Q,x)`)  | continuous                        | local   |
| `scipy_trust_constr` | `trust-constr` | Continuous nonlinear; more robust on hard constrained problems | continuous | local |
| `scipy_lbfgsb` | `l-bfgs-b`      | Bound-constrained nonlinear (no constraints); thousands of variables | continuous | local |
| `pulp_cbc`    | `pulp`, `cbc`    | Linear (LP) and mixed-integer linear (MILP)     | continuous, integer, binary       | global  |
| `scip`        | `pyscipopt`      | LP, MILP, nonlinear (NLP) and mixed-integer nonlinear (MINLP), incl. non-convex | continuous, integer, binary | global  |
| `roster`      | `rostering`, `nurse_roster` | Staff rostering (OR-Tools CP-SAT; own payload, see *Rostering*) | – | exact (or best + gap at the time limit) |
| `schedule`    | `scheduling`, `appointments` | Task / appointment scheduling (CP-SAT; see *Scheduling*) | – | exact (or best + gap) |
| `graph`       | `shortest_path`, `dijkstra`, `bellman_ford`, `astar`, `bfs`, `mst`, `max_flow`, `assignment` | Shortest paths, spanning trees, max flow / min cut, bipartite assignment (graph payload, see *Graph problems*) | – | exact |

Rule of thumb: `pulp_cbc` for anything linear (fastest), `scip` when integers meet nonlinear terms or a
non-convex problem needs the *global* optimum, `scipy_slsqp` for large smooth nonlinear models where a
local optimum is fine. SCIP results add `gap`, `dual_bound` (a proven bound on the best possible
objective) and `nodes`; with `"status": "feasible"` (time/gap limit) the gap says how close it got.

```json
{
  "meta": { "problem_id": "knapsack", "solver": "pulp_cbc", "sense": "maximize" },
  "variables": [
    { "name": "take0", "type": "binary" },
    { "name": "take1", "type": "binary" },
    { "name": "take2", "type": "binary" }
  ],
  "parameters": { "value": [10, 13, 7], "weight": [5, 6, 4], "cap": 10 },
  "objective": { "expr": "dot(value, x)" },
  "constraints": [ { "type": "ineq", "expr": "cap - dot(weight, x)", "name": "capacity" } ],
  "options": { "time_limit": 10 }
}
```

* **variables** – `name` (identifier), `lower`/`upper` (number or `null` for unbounded), optional
  `type`: `continuous` (default) | `integer` | `binary`. Each variable is usable by name (`take0`)
  and all of them together as the vector `x`.
* **parameters** – numbers, lists, or 2-D lists (matrices).
* **constraints** – SciPy convention: `ineq` means `expr >= 0`, `eq` means `expr == 0`. An expression
  that evaluates to a vector (e.g. `rhs - A @ x`) adds one row per element. Optional `name`.
* **expressions** – `+ - * / ** @`, unary minus, indexing/slicing (`x[0]`, `x[1:4]`, `A[0, 1]`),
  `pi`, `e`, the functions `sum dot quad exp log log10 sqrt abs sin cos square len`, and generator
  sums over sets (see *Indexed models*). `pulp_cbc` rejects anything nonlinear with a 400 that says so.
* **initial_guess** (SciPy only, optional) – defaults to the midpoint of each variable's bounds.
* **options** – SciPy (all three): `maxiter`, `multi_start` (1–100: extra random starts inside the
  bounds; the best feasible result is kept and `multi_start` in the result lists the distinct local optima
  found), `seed`, `time_limit` (multi-start budget, default 20 s), `autodiff` (default true); SLSQP also
  `ftol`, `scale_objective`; trust-constr / L-BFGS-B `gtol`. PuLP and SCIP: `time_limit` (s, default 25 –
  API Gateway times out at 29 s), `mip_gap`, `verbose`.

**Responses.** `400` for an invalid payload (`details` lists every problem found), `200` for any solver
outcome, including `infeasible`/`unbounded`, and `500`/`502` for server or Lambda failures:

```json
{
  "problem_id": "knapsack", "solver": "pulp_cbc", "sense": "maximize",
  "status": "optimal", "success": true, "message": "Optimal solution found",
  "fun": 20.0, "x": [0.0, 1.0, 1.0], "variables": {"take0": 0.0, "take1": 1.0, "take2": 1.0},
  "constraints": [{"index": 0, "type": "ineq", "value": 0.0, "violation": 0.0, "satisfied": true, "name": "capacity"}],
  "max_violation": 0.0, "nit": null, "runtime_ms": 18.4
}
```

`status` is one of `optimal`, `feasible` (MILP stopped at a time/gap limit with an incumbent),
`infeasible`, `unbounded`, `iteration_limit`, `not_solved`, `failed`.
**LP sensitivity.** For continuous LPs solved by `pulp_cbc` or `scip`, each constraint report gets a
`shadow_price` (one per row for `forall` constraints): the change in the optimal objective if that row is
relaxed by one unit (`expr >= -1` instead of `>= 0`; for `budget - cost·x >= 0` that's the value of one
more unit of budget). `reduced_costs` (shaped like `variables`) give the objective change per unit increase
of each variable. Both are local: valid for small changes around the optimum. The test suite checks
every one against an actual re-solve.

Every result also carries **`problem_class`**, computed exactly from the schema (no LLM): the type
(`LP`, `QP`, `QCQP`, `NLP`, or `MILP`/`MIQP`/`MIQCQP`/`MINLP` with integer variables), objective and
constraint degree, which variables are integer, `convex` (exact for continuous LPs and QPs via the
objective's Hessian; `null` when it can't be decided cheaply), and `recommended_solver`. When the
requested solver is a poor fit, a one-line `hint` says which to use instead.

`GET /solvers` returns the same catalogue in machine-readable form.

### Indexed models

For anything with a natural index structure (nurses × shifts, plants × markets), declare **sets** and
index variables and parameters by them instead of flattening by hand. Flat payloads keep working.

```json
{
  "meta": {"problem_id": "nurse-roster", "solver": "pulp_cbc", "sense": "minimize"},
  "sets": {"nurses": ["ann", "bob", "cat"], "shifts": ["am", "pm", "night"]},
  "variables": [{"name": "assign", "index": ["nurses", "shifts"], "type": "binary"}],
  "parameters": {
    "cost": {"ann": 50, "bob": 42, "cat": 38},
    "night_premium": 10,
    "demand": {"index": ["shifts"], "values": [2, 1, 1]},
    "avail": {"index": ["nurses", "shifts"], "values": {"cat": {"night": 0}}, "default": 1}
  },
  "objective": {"expr": "sum(cost[n] * assign[n, s] for n in nurses for s in shifts) + night_premium * sum(assign[n, 2] for n in nurses)"},
  "constraints": [
    {"type": "ineq", "expr": "sum(assign[n, s] for n in nurses) - demand[s]", "forall": {"s": "shifts"}, "name": "coverage"},
    {"type": "ineq", "expr": "2 - sum(assign[n, :])", "forall": ["n in nurses"], "name": "max_shifts"},
    {"type": "eq", "expr": "assign[n, s]", "forall": {"n": "nurses", "s": "shifts"}, "where": "avail[n, s] < 1", "name": "unavailable"}
  ]
}
```

* **sets** – a list of unique labels (strings or integers) or a size `n` (labels `0..n-1`).
* **indexed variables** – `"index": ["nurses", "shifts"]` makes a block; use `assign[n, s]`,
  `assign[n, :]`, or `sum(assign)`. Bounds and type apply to every element. `x` is still every scalar
  variable flattened in declaration order (blocks row-major), which is what `initial_guess` follows.
* **indexed parameters** – arrays in set order, `{"index": [...], "values": ..., "default": ...}`
  where `values` is a nested list or a label-keyed object, or a bare label-keyed object when its keys
  identify a single set at each level (otherwise give `index`).
* **generator sums** – `sum(expr for n in nurses for s in shifts if avail[n, s] > 0)`. Loop variables
  are integer positions, so they index arrays directly; `if` filters may compare numbers and indices
  (`i != j`), never decision variables.
* **forall** – `{"s": "shifts"}` (or `["s in shifts"]`) adds one row per element; several keys take
  the cartesian product. Optional `where` filters rows.

Results for blocks are nested by label, and `forall` constraints report a row per label (with
`violated_rows` when something is violated):

```json
{
  "status": "optimal",
  "fun": 170.0,
  "variables": {
    "assign": {
      "ann": {
        "am": 0.0,
        "pm": 0.0,
        "night": 0.0
      },
      "bob": {
        "am": 1.0,
        "pm": 0.0,
        "night": 1.0
      },
      "cat": {
        "am": 1.0,
        "pm": 1.0,
        "night": 0.0
      }
    }
  },
  "constraints": [
    {
      "index": 0,
      "name": "coverage",
      "type": "ineq",
      "value": [
        0.0,
        0.0,
        0.0
      ],
      "satisfied": true,
      "rows": 3,
      "labels": [
        "am",
        "pm",
        "night"
      ]
    }
  ]
}
```

SciPy computes exact gradients with built-in reverse-mode autodiff (`"gradients": "autodiff"` in the
result), so models with a few hundred variables solve in seconds. If a SciPy problem turns out to be
entirely linear, the result carries a `hint` to use `pulp_cbc`, which is exact and far faster.

### Rostering (`roster`)

Staff × days × shifts with OR-Tools CP-SAT. Hard rules: availability, coverage minimums/maximums
(optionally by skill), shifts per day, min/max shifts and hours per person, rest between shifts
(`forbidden_sequences`, or derived from shift times by `min_rest_hours`), consecutive-day limits. Soft
goals, weighted: preferences, fairness (spread between the busiest and least busy person), cost, and a
small per-assignment term that keeps rosters lean.

```json
{
  "meta": {"problem_id": "ward-7", "solver": "roster"},
  "days": ["mon", "tue", "wed", "thu", "fri", "sat", "sun"],
  "shifts": [
    {"id": "am", "start": "07:00", "end": "15:00"},
    {"id": "pm", "start": "15:00", "end": "23:00"},
    {"id": "night", "start": "23:00", "end": "07:00"}
  ],
  "staff": [
    {"id": "ann", "skills": ["rn", "charge"], "max_shifts": 5, "min_shifts": 3, "prefer": ["am"]},
    {"id": "bob", "skills": ["rn"], "max_shifts": 5, "min_shifts": 3, "avoid": [{"shift": "night"}]},
    {"id": "cat", "skills": ["rn", "charge"], "max_shifts": 5, "unavailable": ["sat", "sun"]},
    {"id": "dev", "skills": ["rn"], "max_shifts": 5},
    {"id": "eve", "skills": ["rn", "charge"], "max_shifts": 4, "unavailable": [["mon", "night"]]},
    {"id": "fay", "skills": ["rn"], "max_shifts": 5, "prefer": [{"shift": "night"}]}
  ],
  "coverage": [
    {"shift": "am", "min": 2},
    {"shift": "pm", "min": 1},
    {"shift": "night", "min": 1},
    {"day": ["sat", "sun"], "shift": "am", "min": 1, "skill": "charge"}
  ],
  "rules": {"min_rest_hours": 11, "max_consecutive_days": 5}
}
```

Result (abridged): `"status": "optimal"`, `roster` by person, `by_day`, `staff_summary`, per-slot
`coverage`, and `objective_breakdown` `{"preference_penalties": 0, "fairness_spread": 1, "cost": 0.0, "assignments": 28}`:

```json
{"ann": {"mon": "am", "tue": "am", "fri": "am", "sat": "am", "sun": "am"}, "bob": {"mon": "pm", "tue": "pm", "wed": "pm", "thu": "pm", "sat": "am"}, "cat": {"tue": "am", "wed": "am", "thu": "am", "fri": "night"}}
```

Days are consecutive calendar days in the order given. Entries in `unavailable`/`prefer`/`avoid` can be
a day, a shift, `[day, shift]` or `{"day", "shift"}`; `coverage` also accepts `{"am": 2, "pm": 1}`.
If the requirements can't all be met, the result is `"infeasible"` plus `understaffed` (each short slot
and by how much), `unmet_minimums` (people who can't reach their minimum) and `closest_roster`.

### Scheduling (`schedule`)

Tasks or appointments with integer times (minutes is typical): `duration`, `release` (earliest start),
`deadline` (hard), `due` + `weight` (for `weighted_tardiness`), `requires` (resource ids; a list inside
means "any one of these"), `demand`, `optional`. Resources have `capacity` and `available` or
`unavailable` windows. `precedences` take `min_gap` / `max_gap`. Objectives: `makespan` (default),
`weighted_tardiness`, `weighted_completion`. Optional tasks are scheduled by weight when there's room.

```json
{
  "meta": {"problem_id": "clinic-tue", "solver": "schedule"},
  "objective": "weighted_tardiness",
  "resources": [
    {"id": "dr_lee", "available": [[0, 180], [240, 480]]},
    {"id": "dr_kim", "unavailable": [[60, 120]]},
    {"id": "room", "capacity": 2},
    "nurse"
  ],
  "tasks": [
    {"id": "bloods_a", "duration": 15, "requires": ["nurse"]},
    {"id": "consult_a", "duration": 30, "due": 60, "weight": 3, "requires": [["dr_lee", "dr_kim"], "room"]},
    {"id": "consult_b", "duration": 45, "due": 90, "weight": 1, "requires": [["dr_lee", "dr_kim"], "room"]},
    {"id": "consult_c", "duration": 30, "due": 60, "weight": 2, "requires": ["dr_kim", "room"]},
    {"id": "procedure", "duration": 90, "release": 60, "deadline": 300, "requires": ["dr_lee", "nurse", "room"]},
    {"id": "followup", "duration": 20, "requires": [["dr_lee", "dr_kim"]], "optional": true, "weight": 1}
  ],
  "precedences": [["bloods_a", "consult_a"], {"before": "consult_a", "after": "procedure", "min_gap": 15}]
}
```

Result: `schedule` (sorted by start, with the resources each task got and `late_by`), `by_resource`,
`unscheduled`, `makespan`, `weighted_tardiness`; here `"status": "optimal"`, makespan 165.
If hard deadlines can't all be met: `"infeasible"` plus `missed_deadlines` (task, deadline, end,
`late_by`) and `closest_schedule`.

Both stop at `options.time_limit` (default 20 s, max 25 s): a `"feasible"` status then comes with
`objective_bound` and `gap` (how far from optimal the answer could be). Small and medium instances solve
to proven optimality in seconds; heavily overloaded weighted-tardiness problems are the hardest case.

### Graph problems (`graph`)

Graph problems use their own payload instead of variables/objective:

```json
{
  "meta": {
    "problem_id": "road-trip",
    "solver": "graph",
    "algorithm": "astar"
  },
  "graph": {
    "directed": false,
    "nodes": [
      {
        "id": "Vancouver",
        "lat": 49.2827,
        "lon": -123.1207
      },
      {
        "id": "Seattle",
        "lat": 47.6062,
        "lon": -122.3321
      },
      {
        "id": "Portland",
        "lat": 45.5152,
        "lon": -122.6784
      },
      {
        "id": "Spokane",
        "lat": 47.6588,
        "lon": -117.426
      }
    ],
    "edges": [
      [
        "Vancouver",
        "Seattle",
        230
      ],
      [
        "Seattle",
        "Portland",
        280
      ],
      [
        "Vancouver",
        "Spokane",
        650
      ],
      [
        "Spokane",
        "Portland",
        560
      ]
    ]
  },
  "source": "Vancouver",
  "target": "Portland"
}
```

* **graph** – `directed` (default `true`; `false` adds every edge both ways), `edges` as `[from, to, weight]`
  or `{"from", "to", "weight"}` (weight defaults to 1) or an `adjacency` object `{node: {neighbour: weight}}`.
  `nodes` is optional unless you need coordinates (`x`/`y`, or `lat`/`lon` in degrees).
* **target** – a node, a list of nodes, or omitted for every node reachable from `source`.
* **meta.algorithm** – `auto` (default: `bfs` if unweighted, `bellman_ford` if any weight is negative,
  else `dijkstra`), `dijkstra`, `bellman_ford` (reports a reachable negative cycle as `unbounded` with
  the cycle), `astar`, or `bfs` (fewest hops). `meta.solver` may also name the algorithm directly.
* **A\*** uses straight-line distance (`euclidean`, `manhattan`, or `haversine` km for lat/lon;
  `options.heuristic` / `options.heuristic_scale`). It is only exact when no edge is shorter than that
  distance, so this is checked first; if it fails the solver uses Dijkstra and says why in `notes`.

```json
{"status": "optimal", "algorithm": "astar", "heuristic": "haversine", "fun": 510.0, "path": ["Vancouver", "Seattle", "Portland"], "nodes_explored": 3}
```

A single target returns `fun` (distance) and `path`; several targets, or every node of a graph with up
to 1000 nodes, return `paths`; larger all-node queries return `distances` plus `predecessors` to stay
under Lambda's 6 MB response limit (`options.include_paths` overrides). Unreachable targets give
`"status": "infeasible"`. Pure Python: about 2.5 s for 100k nodes / 500k edges; API Gateway's 10 MB
request limit is the practical ceiling (~400k edges). A round trip through *every* stop is a travelling
salesman problem, not a shortest path – model that with `pulp_cbc` and binary edge variables.

#### Spanning trees, max flow, assignment

The same graph payload with `meta.solver` (or `meta.problem`) set to:

* **`mst`** – minimum spanning tree (Kruskal); edges treated as undirected; a disconnected graph gives a
  spanning forest. `options.maximize` for a maximum spanning tree. No `source`/`target`.
  `{"meta": {"solver": "mst"}, "graph": {"directed": false, "edges": [["hq", "a", 4], ["hq", "b", 1], ["a", "b", 2], ["b", "c", 5], ["a", "c", 3]]}}` → `fun` 6, `tree` [["hq", "b", 1.0], ["a", "b", 2.0], ["a", "c", 3.0]]
* **`max_flow`** – maximum flow from `source` to `target` with edge weights as capacities (Dinic);
  `directed: false` gives capacity both ways. Returns `flows` and the `min_cut` (its `edges` are the
  bottleneck; their capacity equals the flow).
  `{"meta": {"solver": "max_flow"}, "graph": {"edges": [["s", "a", 10], ["s", "b", 5], ["a", "b", 15], ["a", "t", 10], ["b", "t", 10]]}, "source": "s", "target": "t"}` → `fun` 15, `min_cut.edges` [["s", "a", 10.0], ["s", "b", 5.0]]
* **`assignment`** – one-to-one pairing of left items (edge sources, e.g. workers) with right items (edge
  targets, e.g. tasks): as many pairs as possible, then minimum total cost (`options.maximize` for
  maximum total value). Missing edges are forbidden pairs. `options.left` names the left side explicitly.
  `{"meta": {"solver": "assignment"}, "graph": {"edges": [["ann", "am", 3], ["ann", "pm", 1], ["bob", "am", 2], ["bob", "pm", 4]]}}` → `fun` 3, `assignment` {"ann": "pm", "bob": "am"}

Sizes: max flow ~2.7 s for 50k nodes / 250k edges, MST under 1 s, assignment 1000×1000 in ~0.6 s.

## How to Use

### Immediate Usage

```shell
python -m venv .venv && source .venv/bin/activate
pip install chalice
export AWS_PROFILE=your‑profile
export QUEUE_NAME=optimal‑jobs‑dev
chalice deploy --stage dev
```

### Chalice

1. `. venv/Scripts/activate`.
2. `chalice deploy`.

Also: `chalice logs`.

### Layers

1. Managed layer: `optimal-dev-managed-layer: arn:aws:lambda:us-east-1:<AWS_ACCOUNT_NUMBER>:layer:optimal-dev-managed-layer:15`.
2. Sympy layer: `optimal-sympy-layer: arn:aws:lambda:us-east-1:<AWS_ACCOUNT_NUMBER>:layer:optimal-sympy-layer:1`.


1. `pip3 install --target=C:\Users\Darren\PycharmProjects\Miniprojects\optimal\sympylayer\venv -r layer2-requirements.txt`. 
2. `pip3 install --target=C:\Users\Darren\PycharmProjects\Miniprojects\optimal\scipylayer\venv -r layer3-requirements.txt`.


Add to `.chalice/config.json`:
```json
{
  "layers": [
    "arn:aws:lambda:us-east-1:160751179089:layer:pulp_layer:1",
    "arn:aws:lambda:us-east-1:160751179089:layer:pyomo_layer:1",
    "arn:aws:lambda:us-east-1:160751179089:layer:sympy_layer:1"
  ]
}
```

Remember to structure the inside of your zip files correctly:
* pyomo_layer.zip:python\lib\python3.12\site-packages
* sympy_layer.zip:python\lib\python3.12\site-packages
* pulp_layer.zip:python\lib\python3.12\site-packages

Current load times:
```shell
{'pyomo_version': '6.8.2', 'success': 'SUCCESSFULLY LOADED PYOMO', 'loading_time': 4.124641418457031e-05}
Test took 0.2777373790740967 seconds
{'pulp_version': '2.9.0', 'success': 'SUCCESSFULLY LOADED PULP', 'loading_time': 0.46628499031066895}
Test took 0.7224259376525879 seconds
{'sympy_version': '1.13.3', 'success': 'SUCCESSFULLY LOADED SYMPY', 'loading_time': 10.816535711288452}
Test took 11.0744309425354 seconds
{'scipy_version': '1.14.1', 'success': 'SUCCESSFULLY LOADED SCIPY', 'loading_time': 3.814697265625e-05}
Test took 0.46985483169555664 seconds
```

## Tests

```shell
pip install -r requirements-dev.txt
pytest                 # /optimize is solved in-process (OPTIMIZE_INVOKE_MODE=inprocess)
```

Keep local PuLP on 2.9.x to match `pulp_layer`: PuLP 3+ no longer ships the CBC binary. On Lambda
the layer's CBC binary is read-only and may have lost its exec bit (zips built on Windows), so
`pulp_cbc` copies it to `/tmp/cbc` and runs it from there.

The `optimize` Lambda needs **both** the SciPy (Klayers) and `pulp_layer` layers; a function-level
`layers` list in `.chalice/config.json` replaces the stage-level one rather than adding to it.

`roster` and `schedule` run in a separate `optimize_cpsat` Lambda (2 GB memory, for more CPU) with an
OR-Tools layer: ~156 MB unzipped / 52.5 MB zipped, so it's published through S3 (over Lambda's 50 MB
direct-upload limit). `scripts/build_layer.py` builds either solver layer from Linux wheels and publishes
it, uploading via S3 when needed (default bucket: `BUCKET_NAME` from the Chalice config):

```shell
python scripts/build_layer.py ortools --publish   # prints the layer ARN; config.json expects ortools_layer:1
chalice deploy
```

`scip` requests run in a separate `optimize_scip` Lambda, because SciPy + PuLP already use most of the
250 MB unzipped layer limit. Build and publish its layer (pyscipopt bundles SCIP itself, plus NumPy;
about 110 MB unzipped / 33 MB zipped) before deploying:

```shell
make build-scip-layer      # downloads Linux wheels for Python 3.12, works from Windows
make create-scip-layer     # note the version; update the ARN in .chalice/config.json if it isn't :1
chalice deploy
```

## POSTMAN

After importing the file `optimal.postman_collection.json`, be sure to swap every case of `___REPLACE_WITH_API_KEY___` with the API Gateway key (`API_KEY` in `.env`).

## Available Routes

| Method | Path                                                               | Purpose                            | Example                                 |
| ------ | ------------------------------------------------------------------ | ---------------------------------- | --------------------------------------- |
| GET    | `/`                                                                | Placeholder UI                     | <host>/                                 |
| GET    | `/unconstrained_optimization?a=120&b=2`                            | SymPy demo                         | returns `{p_star:30, R_star:3600}`      |
| GET    | `/test_loading_scipy`                                              | Cold‑start import test             | shows version & load time               |
| GET    | `/test_loading_pyomo`                                              | Same, but via *child* Lambda layer | —                                       |
| GET    | `/test_loading_pulp`                                               | Direct import test                 | —                                       |
| GET    | `/test_loading_sympy`                                              | Direct import test                 | —                                       |
| GET    | `/test_loading_dwave`                                              | Layer import test                  | —                                       |
| GET    | `/llm_endpoint?problem_description=Maximise profit subject to ...` | LLM classifier                     | returns `{description, classification}` |
| POST   | `/optimize`                                                        | Solve a problem (SciPy or PuLP)    | see *Problem spec* above                |
| GET    | `/solvers`                                                         | Solver catalogue                   | solvers, functions, variable types      |
