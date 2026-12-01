"""Rostering (CP-SAT): optimality against brute force on small instances, hard rules on a realistic one."""
import copy
import itertools
import random

import pytest

pytest.importorskip("ortools")

from chalicelib.schema import PayloadError  # noqa: E402
from chalicelib.solvers import solve  # noqa: E402

WARD = {
    "meta": {"problem_id": "ward-7", "solver": "roster"},
    "days": ["mon", "tue", "wed", "thu", "fri", "sat", "sun"],
    "shifts": [{"id": "am", "start": "07:00", "end": "15:00"}, {"id": "pm", "start": "15:00", "end": "23:00"},
               {"id": "night", "start": "23:00", "end": "07:00"}],
    "staff": [{"id": "ann", "skills": ["rn", "charge"], "max_shifts": 5, "min_shifts": 3, "prefer": ["am"]},
              {"id": "bob", "skills": ["rn"], "max_shifts": 5, "min_shifts": 3, "avoid": [{"shift": "night"}]},
              {"id": "cat", "skills": ["rn", "charge"], "max_shifts": 5, "unavailable": ["sat", "sun"]},
              {"id": "dev", "skills": ["rn"], "max_shifts": 5, "max_hours": 40},
              {"id": "eve", "skills": ["rn", "charge"], "max_shifts": 4, "unavailable": [["mon", "night"]]},
              {"id": "fay", "skills": ["rn"], "max_shifts": 5, "prefer": [{"shift": "night"}]}],
    "coverage": [{"shift": "am", "min": 2}, {"shift": "pm", "min": 1}, {"shift": "night", "min": 1, "max": 1},
                 {"day": ["sat", "sun"], "shift": "am", "min": 1, "skill": "charge"}],
    "rules": {"min_rest_hours": 11, "max_consecutive_days": 4, "max_consecutive": {"night": 3}},
}


def test_ward_roster_respects_every_hard_rule():
    r = solve(copy.deepcopy(WARD))
    assert r["status"] == "optimal"
    days, roster, by_day = WARD["days"], r["roster"], r["by_day"]
    staff = {s["id"]: s for s in WARD["staff"]}
    for c in r["coverage"]:
        assert c["met"]
    for p, mine in roster.items():
        worked = [(d, mine.get(d)) for d in days]
        assert len(mine) <= staff[p]["max_shifts"] and len(mine) >= staff[p].get("min_shifts", 0)
        for d, s in worked:
            for u in staff[p].get("unavailable", []) if s else []:
                assert not (u == d or u == [d, s]), (p, d, s)
        for (d1, s1), (d2, s2) in zip(worked, worked[1:]):  # 11 h rest: no pm->am, night->am, night->pm
            assert (s1, s2) not in {("pm", "am"), ("night", "am"), ("night", "pm")}, (p, d1, s1, d2, s2)
        streak = best = 0
        nights = best_n = 0
        for _, s in worked:
            streak = streak + 1 if s else 0
            nights = nights + 1 if s == "night" else 0
            best, best_n = max(best, streak), max(best_n, nights)
        assert best <= 4 and best_n <= 3
    assert r["staff_summary"]["dev"]["hours"] <= 40
    for d in ("sat", "sun"):
        assert any(p in by_day[d]["am"] for p in ("ann", "cat", "eve"))
    assert all("ann" in by_day[d]["am"] for d in roster["ann"]) or r["objective_breakdown"]["preference_penalties"] > 0


def brute_force(p):
    """Exhaustive optimum with the documented objective (x100, as the solver uses internally)."""
    days, shifts = p["days"], [s if isinstance(s, str) else s["id"] for s in p["shifts"]]
    people = [s["id"] for s in p["staff"]]
    info = {s["id"]: s for s in p["staff"]}
    w = {"preferences": 10, "fairness": 5, "cost": 1, "assignments": 1, **p.get("weights", {})}
    forbidden = {tuple(x) for x in p.get("rules", {}).get("forbidden_sequences", [])}
    cells = [(q, d, s) for q in people for d in days for s in shifts]
    best = None
    for bits in itertools.product([0, 1], repeat=len(cells)):
        on = {c for c, b in zip(cells, bits) if b}
        ok = True
        for c in p["coverage"]:
            for d in days:
                n = sum((q, d, c["shift"]) in on for q in people)
                ok &= n >= c["min"]
        for q in people:
            load = sum(1 for c in on if c[0] == q)
            ok &= load <= info[q].get("max_shifts", 99)
            for d in days:
                ok &= sum((q, d, s) in on for s in shifts) <= 1
                ok &= not any((q, d, s) in on for s in shifts if [d, s] in info[q].get("unavailable", []))
            for d1, d2 in zip(days, days[1:]):
                ok &= not any((q, d1, a) in on and (q, d2, b) in on for a, b in forbidden)
        if not ok:
            continue
        loads = [sum(1 for c in on if c[0] == q) for q in people]
        pref = sum(1 for (q, d, s) in on if s in info[q].get("avoid_shifts", [])
                   or (info[q].get("prefer_shifts") and s not in info[q]["prefer_shifts"]))
        value = 100 * w["preferences"] * pref + 100 * w["fairness"] * (max(loads) - min(loads)) \
            + 100 * w["assignments"] * len(on)
        best = value if best is None or value < best else best
    return best


@pytest.mark.parametrize("seed", range(8))
def test_small_rosters_match_brute_force(seed):
    rng = random.Random(seed)
    staff = []
    for q in ("a", "b"):
        person = {"id": q, "max_shifts": rng.choice([2, 3]),
                  "unavailable": [[d, s] for d in ("d1", "d2", "d3") for s in ("am", "nt") if rng.random() < 0.15]}
        if rng.random() < 0.5:
            person["prefer_shifts"] = [rng.choice(["am", "nt"])]
        if rng.random() < 0.3:
            person["avoid_shifts"] = ["nt"]
        staff.append(person)
    p = {"meta": {"solver": "roster"}, "days": ["d1", "d2", "d3"], "shifts": ["am", "nt"],
         "staff": [{"id": s["id"], "max_shifts": s["max_shifts"], "unavailable": s["unavailable"],
                    **({"prefer": [{"shift": x} for x in s["prefer_shifts"]]} if "prefer_shifts" in s else {}),
                    **({"avoid": [{"shift": x} for x in s["avoid_shifts"]]} if "avoid_shifts" in s else {})}
                   for s in staff],
         "coverage": [{"shift": "am", "min": 1}, {"shift": "nt", "min": rng.choice([0, 1])}],
         "rules": {"forbidden_sequences": [["nt", "am"]]}}
    expected = brute_force({**p, "staff": staff})
    r = solve(p)
    if expected is None:
        assert r["status"] == "infeasible"
    else:
        assert r["status"] == "optimal" and round(r["fun"] * 100) == expected


def test_understaffing_is_diagnosed_exactly():
    p = copy.deepcopy(WARD)
    p["coverage"][0]["min"] = 5          # 5 on every morning: 49 shifts needed, 29 available
    p["rules"] = {}
    r = solve(p)
    assert r["status"] == "infeasible" and r["understaffed"]
    assert sum(s["short_by"] for s in r["understaffed"]) == 49 - 29
    assert "closest_roster" in r


def test_personal_minimums_are_diagnosed():
    p = {"meta": {"solver": "roster"}, "days": 3, "shifts": ["am"],
         "staff": [{"id": "a", "min_shifts": 3, "unavailable": [{"day": 1}]}], "coverage": {"am": 0}}
    r = solve(p)
    assert r["status"] == "infeasible"
    assert r["unmet_minimums"] == [{"staff": "a", "rule": "min_shifts", "target": 3, "short_by": 1}]


def test_costs_hours_and_weights():
    p = {"meta": {"solver": "roster"}, "days": 2,
         "shifts": [{"id": "day", "hours": 8}],
         "staff": [{"id": "agency", "cost_per_hour": 90}, {"id": "staff", "cost_per_hour": 40, "max_hours": 8}],
         "coverage": {"day": 1}, "weights": {"fairness": 0}}
    r = solve(p)
    assert r["objective_breakdown"]["cost"] == 8 * 40 + 8 * 90  # staff works one day (8 h cap), agency the other
    assert r["staff_summary"]["staff"]["hours"] == 8


@pytest.mark.parametrize("change, fragment", [
    (lambda p: p["staff"][0].update(unavailable=["xmas"]), "not a day or a shift"),
    (lambda p: p.update(days=["am", "tue"]) or p["staff"][0].update(unavailable=["am"]), "both a day and a shift"),
    (lambda p: p.update(shifts=["am", "pm", "night"]), "need hours"),
    (lambda p: p["coverage"].append({"shift": "am", "min": 1, "skill": "surgeon"}), "skill 'surgeon'"),
    (lambda p: p["rules"].update(max_consecutive={"brunch": 2}), "rules.max_consecutive"),
    (lambda p: p["staff"][0].update(min_shifts=6, max_shifts=5), "min_shifts > max_shifts"),
    (lambda p: p.update(options={"time_limit": 60}), "at most 25"),
])
def test_roster_validation(change, fragment):
    p = copy.deepcopy(WARD)
    change(p)
    with pytest.raises(PayloadError) as e:
        solve(p)
    assert fragment in " | ".join(e.value.errors)
