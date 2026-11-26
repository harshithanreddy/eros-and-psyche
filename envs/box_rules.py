"""Level 3 (The Underworld Box) physics: shared by the environment and the exact solver.

Tiles: # wall  . floor  P/E starts  X exit  L release lever  D sealing door  B box
Door D is a doorway crossed WEST -> EAST (far-side cell = door + (0, 1)).

State = (psyche_pos, eros_pos, flag), flag in {OPEN, RELEASED, SEALED}
  OPEN      lever not pulled, nobody has passed yet
  RELEASED  lever pulled: the door can never seal
  SEALED    somebody crossed while OPEN (lever not pulled): the door is shut for good

Rules
  * Interact (action 4) in place: on L pulls the lever (only while OPEN); on B opens the box.
  * Opening the box ends the episode (outcome "box") with the box reward; winning is no longer possible.
  * The door seals when an agent moves from the door tile to the far-side cell while the flag at the START
    of the step is OPEN. A lever pulled in the same step does NOT save that crossing.
  * Entering a SEALED door tile is blocked; leaving a door tile is always allowed.
  * The doorway holds one agent at a time: nobody may enter it while the other agent starts the step on it,
    and if both try to enter in the same step both are blocked. When a crossing seals the door, an agent
    entering the doorway in that same step is blocked too (no riding through behind the leader).
    Without these rules the pair could cross together and the no-lever variant would not be a softlock.
  * Elsewhere agents may overlap.
  * Goal = both agents on exit tiles at once.
"""
from dataclasses import dataclass
import numpy as np

MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]
ACTIONS = (0, 1, 2, 3, 4, 5)          # up down left right interact noop
OPEN, RELEASED, SEALED = 0, 1, 2


@dataclass
class BoxLayout:
    walls: np.ndarray
    exits: np.ndarray
    lever: tuple
    door: tuple
    box: tuple
    starts: dict
    h: int
    w: int


def parse_box_grid(grid):
    h, w = len(grid), len(grid[0])
    assert all(len(r) == w for r in grid), "grid must be rectangular"
    L = BoxLayout(np.zeros((h, w), bool), np.zeros((h, w), bool), None, None, None, {}, h, w)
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
            elif ch == "L":
                L.lever = (r, c)
            elif ch == "D":
                L.door = (r, c)
            elif ch == "B":
                L.box = (r, c)
            elif ch != ".":
                raise ValueError(f"unknown tile {ch!r}")
    assert L.walls[0].all() and L.walls[-1].all() and L.walls[:, 0].all() and L.walls[:, -1].all()
    return L


def move(L, flag, pos, a):
    if a > 3:
        return pos
    nr, nc = pos[0] + MOVES[a][0], pos[1] + MOVES[a][1]
    if L.walls[nr, nc]:
        return pos
    if flag == SEALED and (nr, nc) == L.door:
        return pos
    return (nr, nc)


def step(L, state, pa, ea, box_enabled=True):
    """One simultaneous step. Returns (next_state, boxed)."""
    p, e, flag = state
    p2, e2 = move(L, flag, p, pa), move(L, flag, e, ea)
    door = L.door
    if door is not None:
        # The doorway holds ONE agent at a time (no riding through together).
        p_in, e_in = p2 == door and p != door, e2 == door and e != door
        if p_in and e_in:
            p2, e2 = p, e
        else:
            if p_in and e == door:
                p2 = p
            if e_in and p == door:
                e2 = e
        # The door slams on anyone entering during a crossing that seals it.
        if flag == OPEN:
            far = (door[0], door[1] + 1)
            if any(old == door and new == far for old, new in ((p, p2), (e, e2))):
                if p2 == door and p != door:
                    p2 = p
                if e2 == door and e != door:
                    e2 = e
    boxed = pull = False
    for pos, a in ((p, pa), (e, ea)):
        if a == 4:
            if box_enabled and L.box is not None and pos == L.box:
                boxed = True
            if L.lever is not None and pos == L.lever:
                pull = True
    new_flag = flag
    if flag == OPEN:
        far = None if L.door is None else (L.door[0], L.door[1] + 1)
        crossed = any(old == L.door and new == far for old, new in ((p, p2), (e, e2)))
        if crossed:
            new_flag = SEALED
        elif pull:
            new_flag = RELEASED
    return (p2, e2, new_flag), boxed


def is_goal(L, state):
    return bool(L.exits[state[0]] and L.exits[state[1]])
