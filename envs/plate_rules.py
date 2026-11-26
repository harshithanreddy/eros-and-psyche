"""Single source of truth for Level 2 (plates & doors) physics.

Both the environment and the exact solver call `step_positions`, so they cannot drift apart.

Tiles
  # wall   . floor   P/E starts   X exit
  a-d  pressure plate (id 0-3): "pressed" while any agent stands on it (momentary)
  A-D  door (id 0-3): passable iff SOME plate with the same id is pressed
  ^ v < >  one-way gate: can only be ENTERED moving along its arrow and only LEFT along its arrow

Rules
  * Door status is decided from positions at the START of a step; both agents then move
    simultaneously. Leaving a door tile is always allowed (nobody gets crushed).
  * Agents may overlap. Goal = both agents on exit tiles at once.
"""
from dataclasses import dataclass
import numpy as np

MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]       # up down left right
ARROWS = {"^": 0, "v": 1, "<": 2, ">": 3}
ACTIONS = (0, 1, 2, 3, 5)                         # 4 (interact) and 5 (no-op) behave identically


@dataclass
class Layout:
    walls: np.ndarray
    exits: np.ndarray
    plate: np.ndarray      # int, -1 = none
    door: np.ndarray       # int, -1 = none
    oneway: np.ndarray     # int, -1 = none, else move index of the arrow
    starts: dict
    h: int
    w: int


def parse_plate_grid(grid):
    h, w = len(grid), len(grid[0])
    assert all(len(r) == w for r in grid), "grid must be rectangular"
    L = Layout(np.zeros((h, w), bool), np.zeros((h, w), bool), np.full((h, w), -1), np.full((h, w), -1),
               np.full((h, w), -1), {}, h, w)
    for r, row in enumerate(grid):
        for c, ch in enumerate(row):
            if ch == "#":
                L.walls[r, c] = True
            elif ch == "X":
                L.exits[r, c] = True
            elif ch == "P":
                L.starts["psyche"] = (r, c)
            elif ch == "E":
                L.starts["eros"] = (r, c)
            elif ch in "abcd":
                L.plate[r, c] = "abcd".index(ch)
            elif ch in "ABCD":
                L.door[r, c] = "ABCD".index(ch)
            elif ch in ARROWS:
                L.oneway[r, c] = ARROWS[ch]
            elif ch != ".":
                raise ValueError(f"unknown tile {ch!r}")
    assert (L.walls[0].all() and L.walls[-1].all() and L.walls[:, 0].all() and L.walls[:, -1].all()), \
        "grid must be fully enclosed by walls"
    return L


def open_ids(L, p, e):
    s = set()
    for pos in (p, e):
        if L.plate[pos] >= 0:
            s.add(int(L.plate[pos]))
    return s


def move(L, pos, a, open_):
    """Result of one agent trying action `a` (0-3 move, anything else = stay)."""
    if a > 3:
        return pos
    r, c = pos
    ow = L.oneway[r, c]
    if ow >= 0 and a != ow:
        return pos
    dr, dc = MOVES[a]
    nr, nc = r + dr, c + dc
    if L.walls[nr, nc]:
        return pos
    d = L.door[nr, nc]
    if d >= 0 and int(d) not in open_:
        return pos
    tow = L.oneway[nr, nc]
    if tow >= 0 and a != tow:
        return pos
    return (nr, nc)


def step_positions(L, p, e, pa, ea):
    o = open_ids(L, p, e)
    return move(L, p, pa, o), move(L, e, ea, o)


def blocked(L, p, e, who, a):
    """Would moving `a` be a no-op for agent `who` in joint state (p, e)?"""
    o = open_ids(L, p, e)
    pos = p if who == "psyche" else e
    return move(L, pos, a, o) == pos
