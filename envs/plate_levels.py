"""Level 2: The Trials (plates & doors) and its flaw variants.

Clean design: Room 1 (left) and Room 2 (right) are joined by door A at (3,4).
Plate `a` in Room 1 corner (1,3) and plate `a` in Room 2 corner (5,5) BOTH open door A.
Both exits are in Room 2. Solution requires a relay: one agent holds the Room-1 plate while the other
crosses, then the crosser holds the Room-2 plate so the first can follow. The solver's optimum has Psyche
(nearer to the Room-1 plate) hold it first and Eros cross first. Neither agent can solve it alone.

Flaw variants (ground truth comes from the exact solver, not from these labels):
  bypass      wall gap at (4,4): the door can be walked around -> plates unnecessary (solo-solvable)
  unsolvable  Room-2 plate removed: whoever crosses cannot hold the door for the other
  softlock    one-way gate (5,2)> into a dead-end pocket (5,3) right beside Eros's start:
              level is solvable, but an agent that enters the pocket can never leave
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class PlateSpec:
    name: str
    grid: tuple
    intended_steps: int
    max_steps: int = 60
    flaw: str = "none"       # none | bypass | unsolvable | softlock
    pit_prob: float = 0.0    # unused here; keeps trainer's curriculum code generic
    notes: str = ""

    @property
    def shape(self):
        return len(self.grid), len(self.grid[0])


CLEAN = (
    "#########",
    "#..a#..X#",
    "#...#...#",
    "#P..A...#",
    "#...#...#",
    "#E..#a.X#",
    "#########",
)
BYPASS = (
    "#########",
    "#..a#..X#",
    "#...#...#",
    "#P..A...#",
    "#.......#",
    "#E..#a.X#",
    "#########",
)
UNSOLVABLE = (
    "#########",
    "#..a#..X#",
    "#...#...#",
    "#P..A...#",
    "#...#...#",
    "#E..#..X#",
    "#########",
)
SOFTLOCK = (
    "#########",
    "#..a#..X#",
    "#...#...#",
    "#P..A...#",
    "#..##...#",
    "#E>.#a.X#",
    "#########",
)

INTENDED = 14   # clean-level optimum, verified against the solver in tests

PLATE_LEVELS = {
    "plates_clean": PlateSpec("plates_clean", CLEAN, INTENDED, flaw="none",
                              notes="Two-plate relay through one door."),
    "plates_bypass": PlateSpec("plates_bypass", BYPASS, INTENDED, flaw="bypass",
                               notes="Seeded flaw: gap lets Psyche skip the door."),
    "plates_unsolvable": PlateSpec("plates_unsolvable", UNSOLVABLE, INTENDED, flaw="unsolvable",
                                   notes="Seeded flaw: second plate missing."),
    "plates_softlock": PlateSpec("plates_softlock", SOFTLOCK, INTENDED, flaw="softlock",
                                 notes="Seeded flaw: one-way pocket beside Eros's start."),
}
