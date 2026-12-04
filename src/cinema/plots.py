"""Plot helpers (Gantt chart of a schedule, Thai font setup)."""
from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch

from .model import ADULT_START, N_SLOTS, OPEN_HOUR, SLOT_MIN, Instance, Schedule, evaluate, shows_of

THAI_FONTS = ["Loma", "Garuda", "Norasi", "Sarabun", "TH Sarabun New", "Tahoma", "Leelawadee UI"]


def setup_thai_font() -> str | None:
    """Pick the first Thai-capable font available. In Colab run
    `!apt-get -qq install fonts-thai-tlwg` first (the notebook does this)."""
    names = {f.name for f in font_manager.fontManager.ttflist}
    for f in THAI_FONTS:
        if f in names:
            matplotlib.rcParams["font.family"] = f
            return f
    # fonts installed after matplotlib started: rebuild the list once
    for path in font_manager.findSystemFonts():
        try:
            font_manager.fontManager.addfont(path)
        except Exception:
            pass
    names = {f.name for f in font_manager.fontManager.ttflist}
    for f in THAI_FONTS:
        if f in names:
            matplotlib.rcParams["font.family"] = f
            return f
    return None


def _hhmm(slot):
    m = OPEN_HOUR * 60 + slot * SLOT_MIN
    return f"{m // 60:02d}:{m % 60:02d}"


def gantt(inst: Instance, sched: Schedule, title: str = "", ax=None, show_legend=True):
    shows = shows_of(inst, sched) or []
    ev = evaluate(inst, sched)
    if ax is None:
        _, ax = plt.subplots(figsize=(13, 0.55 * inst.n_screens + 1.6))
    for s, m, t in shows:
        mv = inst.movies[m]
        ax.barh(s, mv.slots, left=t, color=mv.color, edgecolor="white", height=0.8)
        if mv.slots >= 5:
            ax.text(t + mv.slots / 2, s, _hhmm(t), ha="center", va="center", fontsize=7, color="white")
    ax.axvspan(ADULT_START, ADULT_START + 12, color="gold", alpha=0.12, zorder=0)
    ax.set_yticks(range(inst.n_screens))
    ax.set_yticklabels([f"{sc.name} ({sc.seats})" for sc in inst.screens])
    ax.invert_yaxis()
    ticks = list(range(0, N_SLOTS + 1, 8))
    ax.set_xticks(ticks)
    ax.set_xticklabels([_hhmm(t) for t in ticks])
    ax.set_xlim(0, N_SLOTS)
    ax.set_title(f"{title}  |  รายได้ {ev['revenue']:,} บาท  |  {ev['n_shows']} รอบ  |  "
                 f"ที่นั่งเต็ม {ev['occupancy']*100:.0f}%  |  ผิดกฎ {ev['violations']}")
    if show_legend:
        handles = [Patch(color=mv.color, label=mv.title) for mv in inst.movies]
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.12),
                  ncol=min(8, inst.n_movies), fontsize=8, frameon=False)
    return ax
