"""
Staff rostering with OR-Tools CP-SAT: ``POST /optimize`` with ``"solver": "roster"``.

    {
      "meta": {"problem_id": "ward-7", "solver": "roster"},
      "days": ["mon", "tue", "wed", "thu", "fri", "sat", "sun"],      # or a count, e.g. 14
      "shifts": [{"id": "am", "start": "07:00", "end": "15:00"},     # or {"id": "am", "hours": 8}, or just "am"
                 {"id": "pm", "start": "15:00", "end": "23:00"},
                 {"id": "night", "start": "23:00", "end": "07:00"}],
      "staff": [{"id": "ann", "skills": ["rn", "charge"], "max_shifts": 5, "min_shifts": 3, "max_hours": 40,
                 "unavailable": ["sat", {"day": "sun"}, ["mon", "night"]],
                 "prefer": ["am"], "avoid": [{"shift": "night"}], "cost_per_hour": 52}, "bob", ...],
      "coverage": [{"shift": "am", "min": 2, "max": 3},                # every day (day defaults to "*")
                   {"day": ["sat", "sun"], "shift": "*", "min": 1, "skill": "charge"}],
                   # shorthand: "coverage": {"am": 2, "pm": 2, "night": 1}
      "rules": {"max_shifts_per_day": 1, "min_rest_hours": 11, "forbidden_sequences": [["night", "am"]],
                "max_consecutive_days": 5, "max_consecutive": {"night": 3}},
      "weights": {"preferences": 10, "fairness": 5, "cost": 1, "assignments": 1},
      "options": {"time_limit": 20}
    }

Days are consecutive calendar days in the order given (rest and consecutive-day rules use that order).
Hard constraints: availability, coverage min/max, per-day/per-person limits, rest, consecutive days.
Soft goals, weighted: preferences (assigned "avoid" cells, and for staff who list "prefer", assigned
cells outside it), fairness (spread between the most and least loaded person), cost, and a small
per-assignment term that keeps rosters lean. If the hard constraints can't all hold, the solver re-runs
with coverage and personal minimums made soft and reports exactly what falls short.
"""
from chalicelib.cpsat_util import (CpPayloadError, bound_fields, check_options, is_int, is_number, label,
                                   make_solver, stats, status_of)

MAX_CELLS = 150_000  # staff x days x shifts
DEFAULT_WEIGHTS = {"preferences": 10, "fairness": 5, "cost": 1, "assignments": 1}


# ------------------------------------------------------------------------------------------------
# validation
# ------------------------------------------------------------------------------------------------

def _minutes(text):
    try:
        hh, mm = str(text).split(":")
        h, m = int(hh), int(mm)
    except (ValueError, AttributeError):
        return None
    return h * 60 + m if 0 <= h <= 24 and 0 <= m < 60 and h * 60 + m <= 1440 else None


def _labels(raw, what, errors, allow_count=True):
    if allow_count and is_int(raw) and raw > 0:
        return list(range(raw))
    if not isinstance(raw, list) or not raw:
        errors.append(f"{what} must be a non-empty list" + (" or a positive count" if allow_count else ""))
        return []
    out = []
    for item in raw:
        lab = label(item if not isinstance(item, dict) else item.get("id"))
        if lab is None:
            errors.append(f"{what}: each entry must be a string/integer id (or an object with 'id')")
            continue
        if lab in out:
            errors.append(f"{what}: duplicate id {lab!r}")
        out.append(lab)
    return out


def validate_roster_payload(payload):
    errors = []
    meta = payload.get("meta") or {}
    days = _labels(payload.get("days"), "days", errors)
    raw_shifts = payload.get("shifts")
    shift_ids = _labels(raw_shifts, "shifts", errors, allow_count=False)

    # --- shifts: hours and clock times ------------------------------------------------------------
    shifts = {}
    for item in raw_shifts if isinstance(raw_shifts, list) else []:
        sid = label(item if not isinstance(item, dict) else item.get("id"))
        if sid is None:
            continue
        info = {"hours": None, "start": None, "end": None}
        if isinstance(item, dict):
            if "start" in item or "end" in item:
                start, end = _minutes(item.get("start")), _minutes(item.get("end"))
                if start is None or end is None:
                    errors.append(f"shift {sid!r}: start/end must be \"HH:MM\"")
                else:
                    if end <= start:
                        end += 1440  # overnight
                    info.update(start=start, end=end, hours=(end - start) / 60)
            if "hours" in item:
                if not is_number(item["hours"]) or item["hours"] <= 0:
                    errors.append(f"shift {sid!r}: hours must be a positive number")
                else:
                    info["hours"] = float(item["hours"])
        shifts[sid] = info

    day_set, shift_set = set(days), set(shift_ids)

    def cells(spec, where):
        """Resolve an availability/preference entry to a set of (day, shift) cells."""
        d = s = None
        if isinstance(spec, dict):
            d, s = spec.get("day", "*"), spec.get("shift", "*")
        elif isinstance(spec, list) and len(spec) == 2:
            d, s = spec
        elif label(spec) is not None:
            in_days, in_shifts = spec in day_set, spec in shift_set
            if in_days and in_shifts:
                errors.append(f"{where}: {spec!r} is both a day and a shift; use {{\"day\": ...}} or {{\"shift\": ...}}")
                return set()
            if not (in_days or in_shifts):
                errors.append(f"{where}: {spec!r} is not a day or a shift")
                return set()
            d, s = (spec, "*") if in_days else ("*", spec)
        else:
            errors.append(f"{where}: use \"day\", \"shift\", [day, shift] or {{\"day\": ..., \"shift\": ...}}")
            return set()
        ds = days if d == "*" else (d if isinstance(d, list) else [d])
        ss = shift_ids if s == "*" else (s if isinstance(s, list) else [s])
        bad = [x for x in ds if x not in day_set] + [x for x in ss if x not in shift_set]
        if bad:
            errors.append(f"{where}: unknown day/shift {bad[:3]}")
            return set()
        return {(x, y) for x in ds for y in ss}

    # --- staff ----------------------------------------------------------------------------------
    raw_staff = payload.get("staff")
    staff_ids = _labels(raw_staff, "staff", errors, allow_count=False)
    staff = {}
    for item in raw_staff if isinstance(raw_staff, list) else []:
        sid = label(item if not isinstance(item, dict) else item.get("id"))
        if sid is None:
            continue
        info = {"skills": set(), "unavailable": set(), "prefer": set(), "avoid": set(),
                "cost_per_shift": 0.0, "cost_per_hour": 0.0}
        if isinstance(item, dict):
            skills = item.get("skills", [])
            if not isinstance(skills, list) or any(label(k) is None for k in skills):
                errors.append(f"staff {sid!r}: skills must be a list of names")
            else:
                info["skills"] = set(skills)
            for key in ("max_shifts", "min_shifts"):
                if key in item:
                    if not is_int(item[key]) or item[key] < 0:
                        errors.append(f"staff {sid!r}: {key} must be a non-negative integer")
                    else:
                        info[key] = item[key]
            for key in ("max_hours", "min_hours", "cost_per_shift", "cost_per_hour"):
                if key in item:
                    if not is_number(item[key]) or item[key] < 0:
                        errors.append(f"staff {sid!r}: {key} must be a non-negative number")
                    else:
                        info[key] = float(item[key])
            for key in ("unavailable", "prefer", "avoid"):
                entries = item.get(key, [])
                if not isinstance(entries, list):
                    entries = [entries]
                for e in entries:
                    info[key] |= cells(e, f"staff {sid!r}.{key}")
            if info.get("min_shifts", 0) > info.get("max_shifts", 10 ** 9):
                errors.append(f"staff {sid!r}: min_shifts > max_shifts")
        staff[sid] = info
    if any("max_hours" in s or "min_hours" in s or s["cost_per_hour"] > 0 for s in staff.values()):
        missing = [k for k, v in shifts.items() if v["hours"] is None]
        if missing:
            errors.append(f"hour limits/costs need hours (or start/end times) on every shift; missing for {missing}")

    # --- coverage -------------------------------------------------------------------------------
    raw_cov = payload.get("coverage", [])
    if isinstance(raw_cov, dict):  # shorthand {shift: min}
        raw_cov = [{"shift": k, "min": v} for k, v in raw_cov.items()]
    coverage = []
    if not isinstance(raw_cov, list):
        errors.append("coverage must be a list of {day, shift, min, max, skill} or an object {shift: min}")
        raw_cov = []
    all_skills = set().union(*[s["skills"] for s in staff.values()]) if staff else set()
    for i, c in enumerate(raw_cov):
        where = f"coverage[{i}]"
        if not isinstance(c, dict):
            errors.append(f"{where} must be an object")
            continue
        mn, mx = c.get("min", 0), c.get("max")
        if not is_int(mn) or mn < 0 or (mx is not None and (not is_int(mx) or mx < mn)):
            errors.append(f"{where}: min/max must be non-negative integers with min <= max")
            continue
        skill = c.get("skill")
        if skill is not None and skill not in all_skills:
            errors.append(f"{where}: no staff member has skill {skill!r}")
        targets = cells({"day": c.get("day", "*"), "shift": c.get("shift", "*")}, where)
        coverage.append({"cells": sorted(targets, key=lambda t: (days.index(t[0]), shift_ids.index(t[1]))),
                         "min": mn, "max": mx, "skill": skill, "day": c.get("day", "*"), "shift": c.get("shift", "*")})

    # --- rules ----------------------------------------------------------------------------------
    rules = payload.get("rules") or {}
    if not isinstance(rules, dict):
        errors.append("rules must be an object")
        rules = {}
    per_day = rules.get("max_shifts_per_day", 1)
    if not is_int(per_day) or per_day < 1:
        errors.append("rules.max_shifts_per_day must be a positive integer")
    forbidden = []
    for pair in rules.get("forbidden_sequences", []) or []:
        if not (isinstance(pair, list) and len(pair) == 2 and all(p in shift_set for p in pair)):
            errors.append(f"rules.forbidden_sequences entries must be [shift, next-day shift]; got {pair!r}")
        else:
            forbidden.append(tuple(pair))
    min_rest = rules.get("min_rest_hours")
    if min_rest is not None:
        if not is_number(min_rest) or min_rest < 0:
            errors.append("rules.min_rest_hours must be a non-negative number")
        elif any(v["start"] is None for v in shifts.values()):
            errors.append("rules.min_rest_hours needs start/end times on every shift")
    max_consec = rules.get("max_consecutive_days")
    if max_consec is not None and (not is_int(max_consec) or max_consec < 1):
        errors.append("rules.max_consecutive_days must be a positive integer")
    max_consec_shift = rules.get("max_consecutive") or {}
    if not isinstance(max_consec_shift, dict) or any(k not in shift_set or not is_int(v) or v < 1
                                                      for k, v in max_consec_shift.items()):
        errors.append("rules.max_consecutive must map shift ids to positive integers, e.g. {\"night\": 3}")
        max_consec_shift = {}

    weights = dict(DEFAULT_WEIGHTS)
    raw_w = payload.get("weights") or {}
    if not isinstance(raw_w, dict) or any(k not in DEFAULT_WEIGHTS or not is_int(v) or v < 0 for k, v in raw_w.items()):
        errors.append(f"weights must map {', '.join(DEFAULT_WEIGHTS)} to non-negative integers")
    else:
        weights.update(raw_w)

    options = check_options(payload.get("options") or {}, errors)
    if len(staff_ids) * len(days) * len(shift_ids) > MAX_CELLS:
        errors.append(f"staff x days x shifts must be at most {MAX_CELLS:,}")
    if not staff_ids:
        errors.append("staff is required")

    if errors:
        raise CpPayloadError(errors)
    return {"kind": "roster", "meta": {**meta, "solver": "roster"}, "days": days, "shifts": shifts,
            "shift_ids": shift_ids, "staff_ids": staff_ids, "staff": staff, "coverage": coverage,
            "rules": {"max_shifts_per_day": per_day, "forbidden": forbidden, "min_rest_hours": min_rest,
                      "max_consecutive_days": max_consec, "max_consecutive": max_consec_shift},
            "weights": weights, "options": options}


# ------------------------------------------------------------------------------------------------
# model
# ------------------------------------------------------------------------------------------------

def _rest_conflicts(problem):
    """Pairs of (shift a, shift b, day offset) that can't both be worked: offset 1 = a today, b tomorrow."""
    rules, shifts, ids = problem["rules"], problem["shifts"], problem["shift_ids"]
    pairs = {(a, b, 1) for a, b in rules["forbidden"]}
    if rules["min_rest_hours"] is not None:
        need = rules["min_rest_hours"] * 60
        for a in ids:
            for b in ids:
                sa, sb = shifts[a], shifts[b]
                if sb["start"] + 1440 - sa["end"] < need:
                    pairs.add((a, b, 1))
                if a != b and rules["max_shifts_per_day"] > 1 and sa["start"] <= sb["start"]:
                    if sb["start"] - sa["end"] < need:  # same day: b starts too soon after a (or overlaps)
                        pairs.add((a, b, 0))
    return pairs


def _build(problem, soft):
    """Build the CP-SAT model. soft=True turns coverage minimums and personal minimums into penalties."""
    from ortools.sat.python import cp_model

    m = cp_model.CpModel()
    days, ids, people = problem["days"], problem["shift_ids"], problem["staff_ids"]
    staff, shifts, rules = problem["staff"], problem["shifts"], problem["rules"]
    x = {}
    for p in people:
        for d in days:
            for s in ids:
                v = m.NewBoolVar(f"x[{p},{d},{s}]")
                if (d, s) in staff[p]["unavailable"]:
                    m.Add(v == 0)
                x[p, d, s] = v

    shortfalls = []  # (description dict, IntVar) -- only in soft mode
    for c in problem["coverage"]:
        eligible = [p for p in people if c["skill"] is None or c["skill"] in staff[p]["skills"]]
        for d, s in c["cells"]:
            total = sum(x[p, d, s] for p in eligible)
            if c["min"]:
                if soft:
                    short = m.NewIntVar(0, c["min"], f"short[{d},{s},{c['skill']}]")
                    m.Add(total + short >= c["min"])
                    shortfalls.append(({"day": d, "shift": s, "skill": c["skill"], "min": c["min"]}, short))
                else:
                    m.Add(total >= c["min"])
            if c["max"] is not None:
                m.Add(total <= c["max"])

    minutes = {s: round((shifts[s]["hours"] or 0) * 60) for s in ids}
    loads, personal_short = {}, []
    for p in people:
        info = staff[p]
        for d in days:
            m.Add(sum(x[p, d, s] for s in ids) <= rules["max_shifts_per_day"])
        load = sum(x[p, d, s] for d in days for s in ids)
        loads[p] = load
        work_min = sum(minutes[s] * x[p, d, s] for d in days for s in ids)
        if "max_shifts" in info:
            m.Add(load <= info["max_shifts"])
        if "max_hours" in info:
            m.Add(work_min <= round(info["max_hours"] * 60))
        for key, expr, scale in (("min_shifts", load, 1), ("min_hours", work_min, 60)):
            if key in info and info[key] > 0:
                target = round(info[key] * scale)
                if soft:
                    short = m.NewIntVar(0, target, f"{key}_short[{p}]")
                    m.Add(expr + short >= target)
                    personal_short.append(({"staff": p, "rule": key, "target": info[key]}, short, scale))
                else:
                    m.Add(expr >= target)

        # rest between shifts
        for a, b, offset in _rest_conflicts(problem):
            for k, d in enumerate(days):
                if offset == 0:
                    if a != b:
                        m.Add(x[p, d, a] + x[p, d, b] <= 1)
                elif k + 1 < len(days):
                    m.Add(x[p, d, a] + x[p, days[k + 1], b] <= 1)

        # consecutive days / shifts
        L = rules["max_consecutive_days"]
        if L is not None and L < len(days):
            worked = []
            for d in days:
                w = m.NewBoolVar(f"w[{p},{d}]")
                day_cells = [x[p, d, s] for s in ids]
                m.AddMaxEquality(w, day_cells)
                worked.append(w)
            for k in range(len(days) - L):
                m.Add(sum(worked[k:k + L + 1]) <= L)
        for s, n in rules["max_consecutive"].items():
            for k in range(len(days) - n):
                m.Add(sum(x[p, days[j], s] for j in range(k, k + n + 1)) <= n)

    # objective (integer coefficients; everything scaled by 100 so costs keep cents)
    w = problem["weights"]
    terms, breakdown = [], {}
    if soft:
        # In diagnosis mode the only goal is to fall short as little as possible.
        terms = [short for _, short in shortfalls] + [short for _, short, _ in personal_short]
        m.Minimize(sum(terms) if terms else 0)
        return m, x, {"shortfalls": shortfalls, "personal_short": personal_short}

    pref_cells = []
    for p in people:
        info = staff[p]
        for d in days:
            for s in ids:
                if (d, s) in info["avoid"] or (info["prefer"] and (d, s) not in info["prefer"]):
                    pref_cells.append(x[p, d, s])
    preference = sum(pref_cells) if pref_cells else 0
    breakdown["preference_penalties"] = preference
    if w["preferences"] and pref_cells:
        terms.append(100 * w["preferences"] * preference)

    spread = None
    if len(people) > 1:
        hi = m.NewIntVar(0, len(days) * len(ids), "max_load")
        lo = m.NewIntVar(0, len(days) * len(ids), "min_load")
        m.AddMaxEquality(hi, list(loads.values()))
        m.AddMinEquality(lo, list(loads.values()))
        # Redundant but crucial for proving optimality: the busiest person carries at least the average,
        # the least busy at most the average. Without these CP-SAT finds the best roster fast but can
        # spend the whole time limit failing to prove that a spread of 1 can't be beaten.
        total = sum(loads.values())
        m.Add(hi * len(people) >= total)
        m.Add(lo * len(people) <= total)
        spread = hi - lo
        breakdown["fairness_spread"] = spread
        if w["fairness"]:
            terms.append(100 * w["fairness"] * spread)

    cost_cents = []
    for p in people:
        info = staff[p]
        per_cell = {s: round(100 * (info["cost_per_shift"] + info["cost_per_hour"] * (shifts[s]["hours"] or 0)))
                    for s in ids}
        cost_cents += [per_cell[s] * x[p, d, s] for d in days for s in ids if per_cell[s]]
    cost = sum(cost_cents) if cost_cents else 0
    breakdown["cost_cents"] = cost
    if w["cost"] and cost_cents:
        terms.append(w["cost"] * cost)

    assignments = sum(x.values())
    breakdown["assignments"] = assignments
    if w["assignments"]:
        terms.append(100 * w["assignments"] * assignments)

    m.Minimize(sum(terms) if terms else 0)
    return m, x, {"breakdown": breakdown}


def _value(solver, expr):
    return expr if isinstance(expr, int) else int(solver.Value(expr))


def _roster_output(problem, solver, x):
    days, ids, people, staff = problem["days"], problem["shift_ids"], problem["staff_ids"], problem["staff"]
    on = {k for k, v in x.items() if solver.Value(v)}
    roster, by_day, summary = {}, {}, {}
    for p in people:
        mine = {}
        for d in days:
            worked = [s for s in ids if (p, d, s) in on]
            if worked:
                mine[str(d)] = worked[0] if len(worked) == 1 else worked
        roster[str(p)] = mine
        hours = sum(problem["shifts"][s]["hours"] or 0 for (q, _, s) in on if q == p)
        summary[str(p)] = {"shifts": sum(1 for (q, _, _) in on if q == p),
                           "hours": round(hours, 2) if any(v["hours"] for v in problem["shifts"].values()) else None,
                           "days_off": sum(1 for d in days if str(d) not in mine)}
    for d in days:
        by_day[str(d)] = {str(s): [q for q in people if (q, d, s) in on] for s in ids}
    coverage = []
    for c in problem["coverage"]:
        for d, s in c["cells"]:
            got = sum(1 for p in people if (p, d, s) in on and (c["skill"] is None or c["skill"] in staff[p]["skills"]))
            coverage.append({"day": d, "shift": s, "skill": c["skill"], "min": c["min"], "max": c["max"],
                             "assigned": got, "met": got >= c["min"] and (c["max"] is None or got <= c["max"])})
    return roster, by_day, summary, coverage


def solve(problem):
    from ortools.sat.python import cp_model

    model, x, extra = _build(problem, soft=False)
    solver = make_solver(problem["options"])
    code = solver.Solve(model)
    status, success, message = status_of(solver, code)
    result = {"problem_id": problem["meta"].get("problem_id"), "solver": "roster", "status": status,
              "success": success, "message": message, "x": None, "variables": None,
              "problem_class": {"type": "rostering", "description": "Staff rostering (CP-SAT)",
                                "staff": len(problem["staff_ids"]), "days": len(problem["days"]),
                                "shifts": len(problem["shift_ids"]), "recommended_solver": "roster"}}

    if code in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        roster, by_day, summary, coverage = _roster_output(problem, solver, x)
        b = extra["breakdown"]
        result.update(fun=solver.ObjectiveValue() / 100, roster=roster, by_day=by_day, staff_summary=summary,
                      coverage=coverage,
                      objective_breakdown={"preference_penalties": _value(solver, b["preference_penalties"]),
                                           "fairness_spread": _value(solver, b["fairness_spread"])
                                           if "fairness_spread" in b else 0,
                                           "cost": _value(solver, b["cost_cents"]) / 100,
                                           "assignments": _value(solver, b["assignments"])},
                      solver_stats=stats(solver), **bound_fields(solver, code, scale=100))
        return result

    result["fun"] = None
    if code == cp_model.INFEASIBLE:
        # Diagnose: relax coverage and personal minimums, minimise the total shortfall, report it.
        model2, x2, extra2 = _build(problem, soft=True)
        solver2 = make_solver(problem["options"])
        code2 = solver2.Solve(model2)
        if code2 in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            understaffed = [{**info, "assigned": info["min"] - solver2.Value(short), "short_by": solver2.Value(short)}
                            for info, short in extra2["shortfalls"] if solver2.Value(short)]
            personal = [{**info, "short_by": solver2.Value(short) / scale}
                        for info, short, scale in extra2["personal_short"] if solver2.Value(short)]
            roster, by_day, summary, coverage = _roster_output(problem, solver2, x2)
            result.update(message="Not every requirement can be met; the closest roster is attached and the "
                                  "shortfalls are listed (relax them, add staff, or change availability)",
                          understaffed=understaffed, unmet_minimums=personal,
                          closest_roster=roster, closest_by_day=by_day)
        else:
            result["message"] += ("; even with coverage and personal minimums relaxed there is no roster, so "
                                  "the conflict is in max limits, rest or consecutive-day rules")
    result["solver_stats"] = stats(solver)
    return result
