"""Scheduling algorithms.

  greedy               - myopic: always fill the earliest free screen with the
                         movie that adds the most revenue right now
  backtracking_csp     - CSP backtracking with MRV + forward checking to place
                         one show of every movie (hard constraints), then the
                         remaining time is filled greedily
  hill_climbing        - stochastic first-improvement local search
  simulated_annealing  - like hill climbing but may accept worse moves
  z3_optimize          - exact model (MaxSMT / integer optimisation) in z3

Every function returns a dict with at least: schedule, eval, time_sec, and an
optional history (objective vs iteration) for the local-search methods.
"""
from __future__ import annotations

import math
import random
import time

from .model import (
    ADULT_START, BAND_SLOTS, CLEAN, IDLE, N_BANDS, N_SLOTS, Instance, Schedule,
    band_of, evaluate, evaluate_shows, seq_fits, shows_of, shows_to_schedule, trim,
)


# ==========================================================================
# Greedy (optionally around fixed/reserved shows)
# ==========================================================================
def _greedy_fill(inst: Instance, fixed=None, rng: random.Random | None = None,
                 randomness: float = 0.0):
    """Chronological greedy. `fixed` = list of (screen, movie, start) that must stay.

    At each step take the screen that is free earliest and put the movie with
    the largest marginal revenue that still fits before the next fixed show.
    If no movie adds revenue the screen waits one slot (idle).
    With randomness > 0 the choice is sampled among good candidates (used to
    build random starting points).
    """
    fixed = fixed or []
    seats = [[0] * N_BANDS for _ in range(inst.n_movies)]
    shows = []
    reserved = [sorted([(t, m) for s, m, t in fixed if s == sc]) for sc in range(inst.n_screens)]
    for s, m, t in fixed:
        seats[m][band_of(t)] += inst.screens[s].seats
        shows.append((s, m, t))

    free = [0] * inst.n_screens
    nxt = [0] * inst.n_screens  # pointer into reserved list
    active = set(range(inst.n_screens))

    def gain(m, s, t):
        b = band_of(t)
        d = inst.demand_band[m][b]
        before = min(d, seats[m][b])
        after = min(d, seats[m][b] + inst.screens[s].seats)
        return (after - before) * inst.price

    while active:
        s = min(active, key=lambda x: (free[x], x))
        t = free[s]
        # next reserved show on this screen
        limit = N_SLOTS
        if nxt[s] < len(reserved[s]):
            r_t, r_m = reserved[s][nxt[s]]
            if t >= r_t:  # we have reached the reserved show: take it
                free[s] = r_t + inst.movies[r_m].slots + CLEAN
                nxt[s] += 1
                continue
            limit = r_t - CLEAN  # must finish + clean before reserved start
        cands = []
        for m in range(inst.n_movies):
            mv = inst.movies[m]
            if t + mv.slots > min(limit, N_SLOTS):
                continue
            if mv.adult and t < ADULT_START:
                continue
            g = gain(m, s, t)
            if g > 0:
                cands.append((g, m))
        if not cands:
            if t + 1 >= N_SLOTS and nxt[s] >= len(reserved[s]):
                active.discard(s)
            free[s] = t + 1
            if free[s] >= N_SLOTS:
                active.discard(s)
            continue
        cands.sort(reverse=True)
        if rng is not None and randomness > 0 and rng.random() < randomness:
            g, m = rng.choice(cands[: max(1, len(cands) // 2 + 1)])
        else:
            g, m = cands[0]
        shows.append((s, m, t))
        seats[m][band_of(t)] += inst.screens[s].seats
        free[s] = t + inst.movies[m].slots + CLEAN
        if free[s] >= N_SLOTS and nxt[s] >= len(reserved[s]):
            active.discard(s)
    return shows


def greedy(inst: Instance) -> dict:
    t0 = time.perf_counter()
    shows = _greedy_fill(inst)
    sched = trim(shows_to_schedule(inst, shows))
    return {"name": "Greedy", "schedule": sched, "eval": evaluate(inst, sched),
            "time_sec": time.perf_counter() - t0}


# ==========================================================================
# CSP backtracking with MRV + forward checking
# ==========================================================================
def backtracking_csp(inst: Instance, fill: bool = True) -> dict:
    """Variables: one 'required show' per movie (hard constraint H1).
    Domain of a variable: all (screen, start) pairs allowed for that movie
    (H2 adult rule, H3 closing time). Constraint between variables: no two
    shows may overlap on the same screen (incl. cleaning).

    MRV picks the movie with the fewest remaining values; forward checking
    removes values from other domains after each assignment. Values are tried
    in order of their stand-alone revenue (big screen + busy band first).
    """
    t0 = time.perf_counter()
    stats = {"nodes": 0, "backtracks": 0}

    def value_score(m, s, t):
        return min(inst.demand_band[m][band_of(t)], inst.screens[s].seats)

    domains = {}
    for m in range(inst.n_movies):
        vals = [(s, t) for s in range(inst.n_screens) for t in range(N_SLOTS)
                if inst.allowed_start(m, t)]
        vals.sort(key=lambda v: -value_score(m, *v))
        domains[m] = vals

    def overlaps(m1, s1, t1, m2, s2, t2):
        if s1 != s2:
            return False
        e1 = t1 + inst.movies[m1].slots + CLEAN
        e2 = t2 + inst.movies[m2].slots + CLEAN
        return t1 < e2 and t2 < e1

    assignment = {}

    def bt(domains):
        if len(assignment) == inst.n_movies:
            return True
        # MRV
        m = min((x for x in domains if x not in assignment), key=lambda x: (len(domains[x]), x))
        for (s, t) in domains[m]:
            stats["nodes"] += 1
            assignment[m] = (s, t)
            # forward checking
            new_domains = {}
            ok = True
            for o in domains:
                if o in assignment:
                    new_domains[o] = domains[o]
                    continue
                nd = [(s2, t2) for (s2, t2) in domains[o] if not overlaps(m, s, t, o, s2, t2)]
                if not nd:
                    ok = False
                    break
                new_domains[o] = nd
            if ok and bt(new_domains):
                return True
            del assignment[m]
            stats["backtracks"] += 1
        return False

    found = bt(domains)
    fixed = [(s, m, t) for m, (s, t) in assignment.items()] if found else []
    shows = _greedy_fill(inst, fixed) if fill else fixed
    sched = trim(shows_to_schedule(inst, shows))
    return {"name": "Backtracking (MRV+FC) + Greedy fill", "schedule": sched,
            "eval": evaluate(inst, sched), "time_sec": time.perf_counter() - t0,
            "nodes": stats["nodes"], "backtracks": stats["backtracks"], "found": found}


# ==========================================================================
# Local search neighbourhood
# ==========================================================================
def random_neighbor(inst: Instance, sched: Schedule, rng: random.Random):
    """Return a modified copy of the schedule, or None if the move is invalid."""
    S = inst.n_screens
    new = [list(seq) for seq in sched]
    move = rng.random()
    s = rng.randrange(S)
    seq = new[s]
    if move < 0.30:  # replace a movie
        idx = [i for i, x in enumerate(seq) if x != IDLE]
        if not idx:
            return None
        i = rng.choice(idx)
        seq[i] = rng.randrange(inst.n_movies)
    elif move < 0.45:  # insert a movie
        seq.insert(rng.randint(0, len(seq)), rng.randrange(inst.n_movies))
    elif move < 0.60:  # delete an item
        if not seq:
            return None
        seq.pop(rng.randrange(len(seq)))
    elif move < 0.72:  # insert idle (shift later shows by 15 min)
        seq.insert(rng.randint(0, len(seq)), IDLE)
    elif move < 0.84:  # swap two items on the same screen
        if len(seq) < 2:
            return None
        i, j = rng.sample(range(len(seq)), 2)
        seq[i], seq[j] = seq[j], seq[i]
    else:  # swap a show between two screens
        s2 = rng.randrange(S)
        if s2 == s:
            return None
        idx1 = [i for i, x in enumerate(seq) if x != IDLE]
        idx2 = [i for i, x in enumerate(new[s2]) if x != IDLE]
        if not idx1 or not idx2:
            return None
        i, j = rng.choice(idx1), rng.choice(idx2)
        seq[i], new[s2][j] = new[s2][j], seq[i]
        if not seq_fits(inst, new[s2]):
            return None
    if not seq_fits(inst, seq):
        return None
    return new


def _start_schedule(inst, start):
    if start is None:
        return backtracking_csp(inst)["schedule"]
    return [list(x) for x in start]


def hill_climbing(inst: Instance, start: Schedule | None = None, seed: int = 0,
                  max_iters: int = 30000, patience: int = 4000) -> dict:
    """Stochastic first-improvement hill climbing.
    Accepts a neighbour only if it is better or equal. Stops after `patience`
    attempts without a strict improvement (stuck in a local optimum)."""
    rng = random.Random(seed)
    t0 = time.perf_counter()
    cur = _start_schedule(inst, start)
    cur_obj = evaluate(inst, cur)["objective"]
    best, best_obj = cur, cur_obj
    history = [cur_obj]
    since = 0
    it = 0
    for it in range(1, max_iters + 1):
        nb = random_neighbor(inst, cur, rng)
        if nb is not None:
            obj = evaluate(inst, nb)["objective"]
            if obj >= cur_obj:
                if obj > cur_obj:
                    since = 0
                else:
                    since += 1
                cur, cur_obj = nb, obj
                if obj > best_obj:
                    best, best_obj = nb, obj
            else:
                since += 1
        else:
            since += 1
        if it % 100 == 0:
            history.append(best_obj)
        if since >= patience:
            break
    best = trim(best)
    return {"name": "Hill Climbing", "schedule": best, "eval": evaluate(inst, best),
            "time_sec": time.perf_counter() - t0, "history": history, "iters": it}


def simulated_annealing(inst: Instance, start: Schedule | None = None, seed: int = 0,
                        iters: int = 60000, T0: float = 5000.0, T_end: float = 20.0,
                        cooling: str = "geometric") -> dict:
    """Simulated annealing. A worse neighbour (delta < 0) is accepted with
    probability exp(delta / T). Temperature is in baht.

    cooling: 'geometric'  T = T0 * (T_end/T0)^(i/N)
             'linear'     T = T0 - (T0 - T_end) * i/N
             'fast'       geometric but reaches T_end after 10% of the iterations
    """
    rng = random.Random(seed)
    t0 = time.perf_counter()
    cur = _start_schedule(inst, start)
    cur_obj = evaluate(inst, cur)["objective"]
    best, best_obj = cur, cur_obj
    history, temps = [best_obj], [T0]
    accepted_worse = 0
    for i in range(1, iters + 1):
        frac = i / iters
        if cooling == "linear":
            T = T0 - (T0 - T_end) * frac
        elif cooling == "fast":
            T = max(T_end, T0 * (T_end / T0) ** min(1.0, frac * 10))
        else:
            T = T0 * (T_end / T0) ** frac
        nb = random_neighbor(inst, cur, rng)
        if nb is not None:
            obj = evaluate(inst, nb)["objective"]
            delta = obj - cur_obj
            if delta >= 0 or rng.random() < math.exp(delta / T):
                if delta < 0:
                    accepted_worse += 1
                cur, cur_obj = nb, obj
                if obj > best_obj:
                    best, best_obj = nb, obj
        if i % 100 == 0:
            history.append(best_obj)
            temps.append(T)
    best = trim(best)
    return {"name": f"Simulated Annealing ({cooling})", "schedule": best,
            "eval": evaluate(inst, best), "time_sec": time.perf_counter() - t0,
            "history": history, "temps": temps, "accepted_worse": accepted_worse}


# ==========================================================================
# z3 exact model
# ==========================================================================
def z3_optimize(inst: Instance, timeout_sec: int = 60) -> dict:
    """Exact formulation in z3.

    x[s,t,m] = 1 if movie m starts on screen s at slot t.
      * at most one show occupies any (screen, slot) - incl. cleaning slot
      * every movie shown at least once
      * adult movies only start >= 18:00, shows end by closing (by var creation)
      * att[m,b] <= demand[m,b],  att[m,b] <= seats offered to m in band b
      maximise  sum att[m,b]
    On timeout the best model found so far is returned (may be sub-optimal).
    """
    import z3

    t0 = time.perf_counter()
    opt = z3.Optimize()
    opt.set("timeout", int(timeout_sec * 1000))
    x = {}
    for s in range(inst.n_screens):
        for m in range(inst.n_movies):
            for t in range(N_SLOTS):
                if inst.allowed_start(m, t):
                    x[s, t, m] = z3.Bool(f"x_{s}_{t}_{m}")
    # occupancy: slot u on screen s is used by show (s,t,m) if t <= u < t+slots+CLEAN
    for s in range(inst.n_screens):
        for u in range(N_SLOTS):
            occ = [v for (ss, t, m), v in x.items()
                   if ss == s and t <= u < t + inst.movies[m].slots + CLEAN]
            if len(occ) > 1:
                opt.add(z3.AtMost(*occ, 1))
    for m in range(inst.n_movies):
        opt.add(z3.Or([v for (s, t, mm), v in x.items() if mm == m]))
    total = []
    for m in range(inst.n_movies):
        for b in range(N_BANDS):
            terms = [z3.If(v, inst.screens[s].seats, 0) for (s, t, mm), v in x.items()
                     if mm == m and band_of(t) == b]
            if not terms:
                continue
            a = z3.Int(f"att_{m}_{b}")
            opt.add(a >= 0, a <= inst.demand_band[m][b], a <= z3.Sum(terms))
            total.append(a)
    obj = z3.Sum(total)
    h = opt.maximize(obj)
    res = opt.check()
    status = str(res)
    shows = []
    try:
        model = opt.model()
        for (s, t, m), v in x.items():
            if z3.is_true(model.eval(v, model_completion=True)):
                shows.append((s, m, t))
    except z3.Z3Exception:
        shows = []
    sched = trim(shows_to_schedule(inst, shows)) if shows else [[] for _ in inst.screens]
    optimal = status == "sat"
    return {"name": "z3 Optimize", "schedule": sched, "eval": evaluate(inst, sched),
            "time_sec": time.perf_counter() - t0, "status": status, "optimal": optimal,
            "n_vars": len(x)}
