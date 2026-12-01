# TASKS

## Done

* `/optimize` dispatches on `meta.solver`: `scipy_slsqp` (NLP) and `pulp_cbc` (LP/MILP), shared safe
  expression DSL, honours `meta.sense`, normalized result with per-constraint residuals, proper HTTP codes.
* Indexed models: `sets`, indexed variable blocks, label-keyed parameters, generator sums with `if` filters,
  `forall`/`where` constraints, label-keyed results.
* SciPy uses reverse-mode autodiff for exact gradients (falls back to finite differences); linear-problem hint.
* `scip` solver (pyscipopt) for LP/MILP/NLP/MINLP with global optimality, in its own `optimize_scip` Lambda.
* `graph` solver: shortest paths with dijkstra / bellman_ford (negative cycles) / astar (checked heuristic) / bfs,
  pure Python; `algos/djikstra.py` fixed as a wrapper around it.
* Graph: minimum/maximum spanning tree (Kruskal), max flow / min cut (Dinic), bipartite assignment.
* LP sensitivity: shadow prices and reduced costs from PuLP and SCIP, verified against re-solves.
* SciPy `trust-constr` and `L-BFGS-B` alongside SLSQP; `options.multi_start` for non-convex problems.
* `roster` and `schedule` (OR-Tools CP-SAT) in their own `optimize_cpsat` Lambda: rostering with coverage/skills/
  rest/consecutive rules and understaffing diagnosis; scheduling with resources, alternatives, windows, precedences,
  optional tasks and missed-deadline diagnosis. `scripts/build_layer.py` builds/publishes solver layers (S3 > 50 MB).
* `problem_class` on every result: exact LP/QP/QCQP/NLP (+ mixed-integer) classification, convexity for LP/QP,
  recommended solver and fit hints. Supersedes the OpenAI-based `/llm_endpoint` classifier (candidate to retire,
  or replace with a `/solve` route that translates plain English into a schema server-side).

## Next solver candidates

1. Generic CP-SAT for expression-language integer models (`"solver": "cpsat"`), as an alternative to pulp_cbc.
2. Pyomo + Ipopt (container Lambda already prototyped) for large NLPs; D-Wave for QUBO.
3. TSP / vehicle routing example (MILP with subtour elimination, or OR-Tools routing).

## Create `/solve` Route

1. Accepts either the JSON schema above or a plain sentence.
2. If plain text → pipe through LLM → produce schema.
3. Push the schema + job ID onto SQS with a reply‑to SNS topic or WebSocket.

## Worker Lambda/Batch

1. Pull job, map kind → solver engine.
2. Run optimisation, capture result & stats.
3. Persist to Dynamo (userdata) and dump full artefacts (logs, CSV solution, PNG plot) to S3 under results/{id}/.

## Callback / Polling Endpoint

1. `/results/{id}` returns status: `QUEUED | RUNNING | SUCCEEDED | FAILED` plus payload.

## Tests and Docs

1. `PyTest` for solver wrappers.
2. `pydantic` models for all request/response bodies (you already started this pattern).
3. Autodoc with mkdocs‑material, publish to GitHub Pages.

## Cost/Scale Considerations

1. If QP/LP jobs become large, spawn AWS Batch (Fargate) instead of Lambda.
2. Use Step Functions for >15‑minute workflows.
