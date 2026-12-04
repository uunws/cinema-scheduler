"""Problem model for the cinema show-time scheduling problem.

Time is discretised into 15-minute slots. The cinema opens at 10:00 and
closes at 24:00, so a day has 56 slots. After every show the screen needs
one slot (15 min) for cleaning before the next show can start.

A *schedule* is a list (one entry per screen) of item sequences. Each item is
either a movie index (>= 0) or IDLE (-1, the screen sits empty for one slot).
Items are packed back-to-back starting at opening time, so the start time of
every show is derived from the sequence. This representation makes it
impossible for two shows to overlap on the same screen, which keeps the local
search neighbourhood simple.

Revenue model
-------------
Each movie has a daily demand (number of people who want to see it today).
That demand is spread over seven 2-hour "time bands" (10-12, 12-14, ..., 22-24)
using BAND_WEIGHT (evenings are busier). Within a band, all shows of the same
movie share that band's demand: attendance = min(demand, total seats offered).
So
  * putting a popular movie in a big screen at prime time earns more,
  * running the same movie in many screens at the same time cannibalises it,
  * a show with more seats than people earns nothing extra.
Revenue = attendance * ticket price.

Hard constraints (violations are counted and heavily penalised):
  H1  every movie must be shown at least once
  H2  18+ movies may not start before 18:00
  H3  a show must finish by closing time (enforced by construction)
  H4  one show at a time per screen + 15 min cleaning (enforced by construction)
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, asdict, field

SLOT_MIN = 15
OPEN_HOUR = 10
CLOSE_HOUR = 24
N_SLOTS = (CLOSE_HOUR - OPEN_HOUR) * 60 // SLOT_MIN  # 56
CLEAN = 1  # slots of cleaning after each show
ADULT_START = (18 - OPEN_HOUR) * 60 // SLOT_MIN  # slot index of 18:00 = 32
BAND_SLOTS = 8  # 2 hours per band
N_BANDS = N_SLOTS // BAND_SLOTS  # 7
BAND_WEIGHT = [0.5, 0.8, 0.8, 1.0, 1.6, 1.4, 0.6]
BAND_LABELS = ["10-12", "12-14", "14-16", "16-18", "18-20", "20-22", "22-24"]
IDLE = -1
PENALTY = 1_000_000  # per hard-constraint violation


def slot_to_time(slot: int) -> str:
    minutes = OPEN_HOUR * 60 + slot * SLOT_MIN
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def band_of(slot: int) -> int:
    return min(slot // BAND_SLOTS, N_BANDS - 1)


@dataclass
class Movie:
    id: int
    title: str
    duration_min: int
    demand: int  # people per day
    adult: bool = False
    color: str = "#888888"

    @property
    def slots(self) -> int:
        return math.ceil(self.duration_min / SLOT_MIN)


@dataclass
class Screen:
    id: int
    name: str
    seats: int


@dataclass
class Instance:
    movies: list[Movie]
    screens: list[Screen]
    price: int = 200
    name: str = "instance"
    demand_band: list[list[int]] = field(default_factory=list)

    def __post_init__(self):
        if not self.demand_band:
            total_w = sum(BAND_WEIGHT)
            self.demand_band = [
                [int(round(m.demand * w / total_w)) for w in BAND_WEIGHT]
                for m in self.movies
            ]

    @property
    def n_movies(self) -> int:
        return len(self.movies)

    @property
    def n_screens(self) -> int:
        return len(self.screens)

    def upper_bound(self) -> int:
        """Revenue if every person who wants a ticket gets one (ignores seats/time)."""
        return sum(sum(row) for row in self.demand_band) * self.price

    def allowed_start(self, m: int, start: int) -> bool:
        mv = self.movies[m]
        if start + mv.slots > N_SLOTS:
            return False
        if mv.adult and start < ADULT_START:
            return False
        return True

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "price": self.price,
            "movies": [asdict(m) | {"slots": m.slots} for m in self.movies],
            "screens": [asdict(s) for s in self.screens],
            "demand_band": self.demand_band,
            "constants": {
                "SLOT_MIN": SLOT_MIN, "OPEN_HOUR": OPEN_HOUR, "N_SLOTS": N_SLOTS,
                "CLEAN": CLEAN, "ADULT_START": ADULT_START, "BAND_SLOTS": BAND_SLOTS,
                "BAND_WEIGHT": BAND_WEIGHT, "PENALTY": PENALTY,
            },
        }

    def save_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)


# --------------------------------------------------------------------------
# Instances
# --------------------------------------------------------------------------
PALETTE = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4",
           "#f032e6", "#9a6324", "#469990", "#800000", "#808000", "#000075",
           "#bfef45", "#fabed4", "#dcbeff", "#ffd8b1"]

TITLES = ["ฮีโร่จักรวาล 3", "รักนี้ที่สยาม", "ผีบ้านไร่", "แมวน้อยผจญภัย",
          "เกมล่าเงินล้าน", "คืนสยองขวัญ 18+", "นักสืบเมืองกรุง", "ดนตรีแห่งชีวิต",
          "ภารกิจลับสุดขอบฟ้า", "หุ่นยนต์ไททัน", "ครัวคุณยาย", "ซิ่งทะลุนรก 18+",
          "สารคดีทะเลไทย", "เจ้าหญิงน้ำแข็ง", "ปริศนาห้องสมุด"]


def default_instance() -> Instance:
    """The main instance used in the video: 6 screens, 8 movies."""
    movies = [
        Movie(0, "ฮีโร่จักรวาล 3", 150, 2600, False, PALETTE[0]),     # blockbuster, long
        Movie(1, "รักนี้ที่สยาม", 110, 1100, False, PALETTE[1]),
        Movie(2, "ผีบ้านไร่", 100, 1500, False, PALETTE[2]),
        Movie(3, "แมวน้อยผจญภัย", 90, 1200, False, PALETTE[3]),        # family
        Movie(4, "เกมล่าเงินล้าน", 125, 900, False, PALETTE[4]),
        Movie(5, "คืนสยองขวัญ 18+", 105, 800, True, PALETTE[5]),       # adult
        Movie(6, "นักสืบเมืองกรุง", 135, 500, False, PALETTE[6]),
        Movie(7, "ดนตรีแห่งชีวิต", 120, 150, False, PALETTE[7]),       # tiny art-house
    ]
    screens = [
        Screen(0, "โรง 1 (IMAX)", 320),
        Screen(1, "โรง 2", 240),
        Screen(2, "โรง 3", 180),
        Screen(3, "โรง 4", 180),
        Screen(4, "โรง 5", 120),
        Screen(5, "โรง 6", 80),
    ]
    return Instance(movies, screens, price=200, name="default (6 screens, 8 movies)")


def random_instance(n_screens: int, n_movies: int, seed: int = 0) -> Instance:
    """Random instance generator used for the scaling experiment."""
    rng = random.Random(seed)
    movies = []
    for i in range(n_movies):
        adult = (i % 6 == 5)
        movies.append(Movie(
            i,
            TITLES[i % len(TITLES)] if i < len(TITLES) else f"หนังเรื่องที่ {i + 1}",
            rng.choice([90, 100, 110, 120, 130, 140, 150, 165]),
            int(rng.lognormvariate(6.8, 0.7)),
            adult,
            PALETTE[i % len(PALETTE)],
        ))
    seat_choices = [320, 240, 180, 180, 120, 80]
    screens = [Screen(i, f"โรง {i + 1}", seat_choices[i % len(seat_choices)])
               for i in range(n_screens)]
    return Instance(movies, screens, price=200,
                    name=f"random ({n_screens} screens, {n_movies} movies, seed {seed})")


# --------------------------------------------------------------------------
# Schedules
# --------------------------------------------------------------------------
Schedule = list  # list[list[int]]


def shows_of(inst: Instance, sched: Schedule):
    """Expand a schedule into a list of (screen, movie, start_slot).

    Returns None if any screen overflows closing time.
    """
    out = []
    for s, seq in enumerate(sched):
        t = 0
        for item in seq:
            if item == IDLE:
                t += 1
                continue
            mv = inst.movies[item]
            if t + mv.slots > N_SLOTS:
                return None
            out.append((s, item, t))
            t += mv.slots + CLEAN
    return out


def screen_end(inst: Instance, seq: list[int]) -> int:
    """Slot at which the last show on this screen ends (excluding cleaning)."""
    t, end = 0, 0
    for item in seq:
        if item == IDLE:
            t += 1
        else:
            end = t + inst.movies[item].slots
            t = end + CLEAN
    return end


def seq_fits(inst: Instance, seq: list[int]) -> bool:
    return screen_end(inst, seq) <= N_SLOTS


def evaluate_shows(inst: Instance, shows) -> dict:
    """Score a list of (screen, movie, start) shows."""
    seats = [[0] * N_BANDS for _ in range(inst.n_movies)]
    shown = [0] * inst.n_movies
    adult_viol = 0
    for s, m, t in shows:
        seats[m][band_of(t)] += inst.screens[s].seats
        shown[m] += 1
        if inst.movies[m].adult and t < ADULT_START:
            adult_viol += 1
    attendance = 0
    for m in range(inst.n_movies):
        for b in range(N_BANDS):
            attendance += min(inst.demand_band[m][b], seats[m][b])
    missing = sum(1 for c in shown if c == 0)
    revenue = attendance * inst.price
    violations = missing + adult_viol
    total_seats = sum(sum(r) for r in seats)
    return {
        "revenue": revenue,
        "attendance": attendance,
        "violations": violations,
        "missing_movies": missing,
        "adult_before_18": adult_viol,
        "n_shows": len(shows),
        "occupancy": attendance / total_seats if total_seats else 0.0,
        "objective": revenue - PENALTY * violations,
        "seats": seats,
    }


def evaluate(inst: Instance, sched: Schedule) -> dict:
    shows = shows_of(inst, sched)
    if shows is None:
        return {"revenue": 0, "attendance": 0, "violations": 999, "objective": -10**12,
                "missing_movies": 0, "adult_before_18": 0, "n_shows": 0, "occupancy": 0.0,
                "seats": None}
    return evaluate_shows(inst, shows)


def shows_to_schedule(inst: Instance, shows) -> Schedule:
    """Convert explicit (screen, movie, start) shows into the sequence representation."""
    sched = [[] for _ in range(inst.n_screens)]
    by_screen = [sorted([(t, m) for s, m, t in shows if s == sc]) for sc in range(inst.n_screens)]
    for sc, lst in enumerate(by_screen):
        t = 0
        for start, m in lst:
            if start < t:
                raise ValueError(f"overlapping shows on screen {sc} at slot {start}")
            sched[sc].extend([IDLE] * (start - t))
            sched[sc].append(m)
            t = start + inst.movies[m].slots + CLEAN
    return sched


def trim(sched: Schedule) -> Schedule:
    """Remove trailing idle slots (they do not change anything)."""
    out = []
    for seq in sched:
        seq = list(seq)
        while seq and seq[-1] == IDLE:
            seq.pop()
        out.append(seq)
    return out


def schedule_table(inst: Instance, sched: Schedule):
    """Human-readable list of shows (for printing / CSV)."""
    rows = []
    shows = shows_of(inst, sched) or []
    ev = evaluate_shows(inst, shows)
    seats = ev["seats"]
    for s, m, t in sorted(shows, key=lambda x: (x[0], x[2])):
        b = band_of(t)
        # attendance of this show = its share of the band's attendance
        band_att = min(inst.demand_band[m][b], seats[m][b])
        share = inst.screens[s].seats / seats[m][b]
        att = band_att * share
        rows.append({
            "screen": inst.screens[s].name,
            "movie": inst.movies[m].title,
            "start": slot_to_time(t),
            "end": slot_to_time(t + inst.movies[m].slots),
            "seats": inst.screens[s].seats,
            "attendance": round(att),
            "revenue": round(att * inst.price),
        })
    return rows
