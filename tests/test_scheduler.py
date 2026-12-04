"""Checks that every algorithm returns a schedule that obeys the hard constraints.

Run:  pytest -q
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest  # noqa: E402

from cinema import (  # noqa: E402
    ADULT_START, CLEAN, N_SLOTS, backtracking_csp, default_instance, evaluate,
    greedy, hill_climbing, random_instance, shows_of, simulated_annealing, z3_optimize,
)


def check_hard_constraints(inst, sched, require_all_movies=True):
    shows = shows_of(inst, sched)
    assert shows is not None, "a show runs past closing time"
    # H1 every movie shown (Greedy is allowed to break this - that is one of our findings)
    if require_all_movies:
        assert {m for _, m, _ in shows} == set(range(inst.n_movies)), "a movie is never shown"
    for s, m, t in shows:
        mv = inst.movies[m]
        # H3 closing time
        assert t + mv.slots <= N_SLOTS
        # H2 adult rule
        if mv.adult:
            assert t >= ADULT_START, f"{mv.title} starts before 18:00"
    # H4 no overlap incl. cleaning
    for sc in range(inst.n_screens):
        iv = sorted((t, t + inst.movies[m].slots + CLEAN) for s, m, t in shows if s == sc)
        for (a1, b1), (a2, _) in zip(iv, iv[1:]):
            assert a2 >= b1, f"overlap on screen {sc}"
    ev = evaluate(inst, sched)
    if require_all_movies:
        assert ev["violations"] == 0


INSTANCES = [default_instance(), random_instance(4, 6, seed=1), random_instance(10, 15, seed=2)]


@pytest.mark.parametrize("inst", INSTANCES, ids=lambda i: i.name)
def test_greedy_and_backtracking(inst):
    check_hard_constraints(inst, greedy(inst)["schedule"], require_all_movies=False)
    r = backtracking_csp(inst)
    assert r["found"]
    check_hard_constraints(inst, r["schedule"])


@pytest.mark.parametrize("inst", INSTANCES, ids=lambda i: i.name)
def test_local_search(inst):
    start = backtracking_csp(inst)["schedule"]
    base = evaluate(inst, start)["revenue"]
    hc = hill_climbing(inst, start=start, seed=0, max_iters=5000)
    sa = simulated_annealing(inst, start=start, seed=0, iters=5000)
    for r in (hc, sa):
        check_hard_constraints(inst, r["schedule"])
        assert r["eval"]["revenue"] >= base  # never worse than where it started


def test_z3_small():
    inst = random_instance(2, 3, seed=1)
    r = z3_optimize(inst, timeout_sec=10)
    check_hard_constraints(inst, r["schedule"])


def test_revenue_model_capacity():
    """Attendance can never exceed seats or demand."""
    inst = default_instance()
    ev = evaluate(inst, greedy(inst)["schedule"])
    total_demand = sum(sum(r) for r in inst.demand_band)
    assert ev["attendance"] <= total_demand
    assert 0 < ev["occupancy"] <= 1
