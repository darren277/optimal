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

URL: https://iknaxd5pj9.execute-api.us-east-1.amazonaws.com/api/.

URL: http://optimal.apphosting.services.

### `POST /optimize` – problem spec

Pick the engine with `meta.solver`:

| Solver        | Aliases          | Problem types                                   | Variable types                    | Optimum |
| ------------- | ---------------- | ----------------------------------------------- | --------------------------------- | ------- |
| `scipy_slsqp` | `scipy`, `slsqp` | Continuous nonlinear (NLP, QP via `quad(Q,x)`)  | continuous                        | local   |
| `pulp_cbc`    | `pulp`, `cbc`    | Linear (LP) and mixed-integer linear (MILP)     | continuous, integer, binary       | global  |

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
  `pi`, `e`, and the functions `sum dot quad exp log log10 sqrt abs sin cos square`.
  `pulp_cbc` rejects anything nonlinear in `x` with a 400 that says so.
* **initial_guess** (SciPy only, optional) – defaults to the midpoint of each variable's bounds.
* **options** – SciPy: `maxiter`, `ftol`, `scale_objective`; PuLP: `time_limit` (s, default 25 –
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
`GET /solvers` returns the same catalogue in machine-readable form.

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
