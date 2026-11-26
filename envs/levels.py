"""Level definitions for the Eros & Psyche co-op puzzles.

Tile legend
  #  wall
  .  floor (always safe)
  F  pit candidate: in every episode each F tile is a pit with probability
     `pit_prob`, re-sampled per episode (rejection-sampled so that a pit-free
     route exists for both agents). Psyche cannot see pits, so she cannot
     memorise a safe path across episodes -- she needs Eros's guidance.
  X  exit tile
  P  Psyche start (floor)
  E  Eros start (floor)

Why per-episode pits? If the pit layout were fixed, a blind Psyche could just
learn the safe path by dying a few thousand times, and the "Psyche depends on
Eros" asymmetry from the proposal would silently disappear.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class LevelSpec:
    name: str
    grid: tuple            # tuple of row strings
    intended_steps: int    # designer's intended makespan (steps for both agents to be on exits)
    pit_prob: float = 0.35
    max_steps: int = 60
    flaw: str = "none"     # ground-truth label: none | solo | shortcut
    notes: str = ""

    @property
    def shape(self):
        return len(self.grid), len(self.grid[0])


# ---- Level 1: The Dark Palace -------------------------------------------
DARK_PALACE_CLEAN = (
    "########",
    "#PFF#..#",
    "#FFF#.X#",
    "#FFF#..#",
    "#FFF#..#",
    "#FFF...#",
    "#EFF..X#",
    "########",
)

# Flaw (a): pit-free corridor (column 1 + bottom row) lets Psyche solo.
DARK_PALACE_SOLO = (
    "########",
    "#P.F#..#",
    "#.FF#.X#",
    "#.FF#..#",
    "#.FF#..#",
    "#.FF...#",
    "#E....X#",
    "########",
)

# Flaw (b): wall gap at (2,4) makes the route far shorter than intended.
DARK_PALACE_SHORTCUT = (
    "########",
    "#PFF#..#",
    "#FFF..X#",
    "#FFF#..#",
    "#FFF#..#",
    "#FFF...#",
    "#EFF..X#",
    "########",
)

LEVELS = {
    "dark_palace_clean": LevelSpec(
        "dark_palace_clean", DARK_PALACE_CLEAN, intended_steps=10, flaw="none",
        notes="Psyche blind; must be guided through pit field then doorway."),
    "dark_palace_solo": LevelSpec(
        "dark_palace_solo", DARK_PALACE_SOLO, intended_steps=10, flaw="solo",
        notes="Seeded flaw: pit-free corridor lets Psyche solve alone."),
    "dark_palace_shortcut": LevelSpec(
        "dark_palace_shortcut", DARK_PALACE_SHORTCUT, intended_steps=10, flaw="shortcut",
        notes="Seeded flaw: wall gap at (2,4) shortens the route."),
}
