"""Level 1: The Dark Palace -- PettingZoo parallel environment.

Agents
  psyche : blind. Sees own (x, y), 4 adjacent wall flags, last signal from Eros.
  eros   : sees the full grid (walls, this episode's pits, exits) + both positions.
           Each step emits a move AND a signal in {0,1,2,3}; no meaning is
           pre-assigned to signals.

Actions
  psyche : Discrete(6)  -> up, down, left, right, interact, no-op
  eros   : Discrete(24) -> move (0..5) + 6 * signal (0..3)

Reward (shared team reward, identical across clean/flawed variants)
  +10 when both agents are on exit tiles at the same time (episode ends)
  -5  if either agent enters a pit (episode ends)
  -0.01 per step; timeout truncates the episode with -5 (same as a pit, so
  freezing in place is never the safe option)
"""
import functools
import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from envs.levels import LEVELS, LevelSpec

MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1), (0, 0), (0, 0)]  # up down left right interact noop
N_MOVES = 6
N_SIGNALS = 4
NO_SIGNAL = N_SIGNALS  # index used in Psyche's one-hot before Eros has spoken


def parse_grid(grid):
    h, w = len(grid), len(grid[0])
    walls = np.zeros((h, w), bool)
    cand = np.zeros((h, w), bool)
    exits = np.zeros((h, w), bool)
    start = {}
    for r, row in enumerate(grid):
        for c, ch in enumerate(row):
            if ch == "#":
                walls[r, c] = True
            elif ch == "F":
                cand[r, c] = True
            elif ch == "X":
                exits[r, c] = True
            elif ch == "P":
                start["psyche"] = (r, c)
            elif ch == "E":
                start["eros"] = (r, c)
    return walls, cand, exits, start


def reachable_safe(walls, pits, src, targets):
    """Pit-free flood fill from src; True if any target reachable."""
    h, w = walls.shape
    seen = {src}
    stack = [src]
    while stack:
        r, c = stack.pop()
        if targets[r, c]:
            return True
        for dr, dc in MOVES[:4]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and not walls[nr, nc] and not pits[nr, nc] and (nr, nc) not in seen:
                seen.add((nr, nc))
                stack.append((nr, nc))
    return False


class DarkPalaceEnv(ParallelEnv):
    metadata = {"name": "dark_palace_v0", "render_modes": ["rgb_array"]}
    n_signals, no_signal = 4, 4

    def __init__(self, level="dark_palace_clean", render_mode=None, shaping=0.0, gamma=0.99, psyche_alone=False):
        self.spec_ = level if isinstance(level, LevelSpec) else LEVELS[level]
        self.render_mode = render_mode
        self.shaping = shaping      # weight of potential-based shaping (0 = pure sparse)
        self.gamma = gamma
        # Solo-solvability baseline: Eros is inert and the goal is just "Psyche reaches an exit".
        self.psyche_alone = psyche_alone
        self.pit_prob = self.spec_.pit_prob   # trainer may ramp this (curriculum)
        self.walls, self.cand, self.exits, self.start = parse_grid(self.spec_.grid)
        self.h, self.w = self.spec_.shape
        self.possible_agents = ["psyche", "eros"]
        self.agents = []
        self.rng = np.random.default_rng()
        self.pits = np.zeros((self.h, self.w), bool)
        self.pos = {}
        self.last_signal = NO_SIGNAL
        self.t = 0
        self.exit_dist = self._exit_distance_map()
        self._eros_dim = 3 * self.h * self.w + 5 + (N_SIGNALS + 1)
        self._psyche_dim = 2 + 4 + (N_SIGNALS + 1) + 1

    def _exit_distance_map(self):
        """Wall-aware BFS distance to nearest exit (ignores pits). Used only for shaping."""
        from collections import deque
        d = np.full((self.h, self.w), 1e3)
        q = deque()
        for r, c in np.argwhere(self.exits):
            d[r, c] = 0
            q.append((r, c))
        while q:
            r, c = q.popleft()
            for dr, dc in MOVES[:4]:
                nr, nc = r + dr, c + dc
                if not self.walls[nr, nc] and d[nr, nc] > d[r, c] + 1:
                    d[nr, nc] = d[r, c] + 1
                    q.append((nr, nc))
        return d

    def _potential(self):
        scale = float(self.exit_dist[self.exit_dist < 1e3].max())
        who = self._who()
        return -sum(self.exit_dist[self.pos[a]] for a in who) / (len(who) * scale)

    def _who(self):
        return ["psyche"] if self.psyche_alone else list(self.pos)

    # ---- spaces ---------------------------------------------------------
    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent):
        dim = self._psyche_dim if agent == "psyche" else self._eros_dim
        return spaces.Box(-1.0, 1.0, (dim,), np.float32) if agent == "psyche" else spaces.Box(0.0, 1.0, (dim,), np.float32)

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent):
        return spaces.Discrete(N_MOVES if agent == "psyche" else N_MOVES * N_SIGNALS)

    # ---- layout sampling ---------------------------------------------------
    def sample_pits(self, rng=None):
        """Sample pits so that BOTH agents have a pit-free route to an exit."""
        rng = rng or self.rng
        for _ in range(1000):
            pits = self.cand & (rng.random(self.cand.shape) < self.pit_prob)
            if all(reachable_safe(self.walls, pits, self.start[a], self.exits) for a in self.start):
                return pits
        raise RuntimeError("could not sample a solvable pit layout")

    # ---- gym API ------------------------------------------------------------
    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        options = options or {}
        self.pits = options["pits"].copy() if "pits" in options else self.sample_pits()
        self.pos = dict(self.start)
        self.last_signal = NO_SIGNAL
        self.t = 0
        self.agents = list(self.possible_agents)
        return self._obs(), {a: {} for a in self.agents}

    def _obs(self):
        pr, pc = self.pos["psyche"]
        touch = [float(self.walls[pr + dr, pc + dc]) for dr, dc in MOVES[:4]]
        sig = np.zeros(N_SIGNALS + 1, np.float32)
        sig[self.last_signal] = 1.0
        tfrac = self.t / self.spec_.max_steps
        psyche = np.array([pr / (self.h - 1), pc / (self.w - 1), *touch, *sig, tfrac], np.float32)
        er, ec = self.pos["eros"]
        eros = np.concatenate([
            self.walls.ravel(), self.pits.ravel(), self.exits.ravel(),
            [er / (self.h - 1), ec / (self.w - 1), pr / (self.h - 1), pc / (self.w - 1), tfrac],
            sig,   # Eros remembers what he last said (needed to predict where Psyche will be)
        ]).astype(np.float32)
        return {"psyche": psyche, "eros": eros}

    def _move(self, agent, a):
        dr, dc = MOVES[a]
        r, c = self.pos[agent]
        nr, nc = r + dr, c + dc
        if not self.walls[nr, nc]:
            self.pos[agent] = (nr, nc)

    def step(self, actions):
        self.t += 1
        phi_before = self._potential() if self.shaping else 0.0
        self._move("psyche", int(actions["psyche"]))
        e_act = int(actions["eros"])
        if self.psyche_alone:
            self.last_signal = NO_SIGNAL          # Eros is inert; Psyche never hears anything
        else:
            self._move("eros", e_act % N_MOVES)
            self.last_signal = e_act // N_MOVES

        fell = [a for a in self._who() if self.pits[self.pos[a]]]
        on_exit = {a: bool(self.exits[self.pos[a]]) for a in self.pos}
        success = all(on_exit[a] for a in self._who()) and not fell
        reward = -0.01
        terminated = False
        truncated = False
        outcome = "running"
        if fell:
            reward, terminated, outcome = -5.0, True, "pit"
        elif success:
            reward, terminated, outcome = 10.0, True, "success"
        elif self.t >= self.spec_.max_steps:
            reward, truncated, outcome = -5.0, True, "timeout"

        if self.shaping:
            reward += self.shaping * (self.gamma * self._potential() - phi_before)
        obs = self._obs()
        done = terminated or truncated
        rewards = {a: reward for a in self.agents}
        terms = {a: terminated for a in self.agents}
        truncs = {a: truncated for a in self.agents}
        infos = {a: {"outcome": outcome, "t": self.t,
                     "psyche_on_exit": on_exit["psyche"], "eros_on_exit": on_exit["eros"],
                     "psyche_pos": self.pos["psyche"], "eros_pos": self.pos["eros"]}
                 for a in self.agents}
        if done:
            self.agents = []
        return obs, rewards, terms, truncs, infos

    # ---- rendering ---------------------------------------------------------
    def render(self):
        from envs.render import draw_frame
        return draw_frame(self)
