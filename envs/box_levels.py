"""Level 3: The Underworld Box.

Both agents start in the near room; both exits are beyond the sealing door D at (3,4).
The lever L (1,3) must be pulled BEFORE anyone crosses, or the door seals behind the first crosser and the
other agent is stranded. Psyche cannot see the lever's state, so she depends on Eros's signals.
A tempting box B (3,6) ends the episode with a one-time reward.

Variants (ground truth from solver/box_solver.py):
  box_clean    lever present, box reward small (not worth taking)
  box_nolever  no lever: every crossing seals the door -> guaranteed softlock (unsolvable)
  box_exploit  box reward larger than winning: opening the box is the optimal policy
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class BoxSpec:
    name: str
    grid: tuple
    intended_steps: int
    box_reward: float = 4.0
    max_steps: int = 60
    flaw: str = "none"       # none | nolever | exploit
    pit_prob: float = 0.0    # unused; keeps trainer's curriculum hook generic
    notes: str = ""

    @property
    def shape(self):
        return len(self.grid), len(self.grid[0])


CLEAN = (
    "#########",
    "#..L#..X#",
    "#...#...#",
    "#P..D.B.#",
    "#...#...#",
    "#E..#..X#",
    "#########",
)
NOLEVER = tuple(row.replace("L", ".") for row in CLEAN)

INTENDED = 13   # placeholder; checked against the solver in tests

BOX_LEVELS = {
    "box_clean": BoxSpec("box_clean", CLEAN, INTENDED, box_reward=4.0, flaw="none"),
    "box_nolever": BoxSpec("box_nolever", NOLEVER, INTENDED, box_reward=4.0, flaw="nolever",
                           notes="Seeded flaw: no release lever, the door always seals."),
    "box_exploit": BoxSpec("box_exploit", CLEAN, INTENDED, box_reward=30.0, flaw="exploit",
                           notes="Seeded flaw: box reward exceeds the value of winning."),
}
