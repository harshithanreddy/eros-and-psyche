"""Level 2: The Trials -- PettingZoo parallel environment (plates & doors).

Same agent interface as Level 1 (so one trainer handles both):
  psyche : Discrete(6); obs = own (x,y), 4 "blocked" flags (wall / closed door / one-way), last signal, t
  eros   : Discrete(24) = move(6) + 6*signal(4); obs = full map layers + door status + both positions
Reward: +10 both on exits, -0.01/step, -5 on timeout. Optional shaping (Psyche only) pulls her toward the
nearest exit ignoring doors; Eros gets no shaping (the plate he must stand on is AWAY from the exits).
"""
import functools
from collections import deque
import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from envs.plate_levels import PLATE_LEVELS, PlateSpec
from envs.plate_rules import parse_plate_grid, open_ids, step_positions, move

N_MOVES, N_SIGNALS = 6, 4
NO_SIGNAL = N_SIGNALS


class PlateRoomsEnv(ParallelEnv):
    metadata = {"name": "plate_rooms_v0", "render_modes": ["rgb_array"]}
    n_signals, no_signal = 4, 4

    def __init__(self, level="plates_clean", render_mode=None, shaping=0.0, gamma=0.99, psyche_alone=False):
        self.spec_ = level if isinstance(level, PlateSpec) else PLATE_LEVELS[level]
        self.render_mode = render_mode
        self.shaping, self.gamma, self.psyche_alone = shaping, gamma, psyche_alone
        self.layout = parse_plate_grid(self.spec_.grid)
        self.h, self.w = self.layout.h, self.layout.w
        self.possible_agents = ["psyche", "eros"]
        self.agents = []
        self.pit_prob = 0.0                      # trainer's curriculum hook; no pits in Level 2
        self.pos, self.last_signal, self.t = {}, NO_SIGNAL, 0
        self.exit_dist = self._exit_distance_map()
        self._psyche_dim = 2 + 4 + (N_SIGNALS + 1) + 1
        self._eros_dim = 9 * self.h * self.w + 5 + (N_SIGNALS + 1)

    # ---- helpers ---------------------------------------------------------------
    def _exit_distance_map(self):
        L = self.layout
        d = np.full((self.h, self.w), 1e3)
        q = deque()
        for r, c in np.argwhere(L.exits):
            d[r, c] = 0
            q.append((r, c))
        while q:
            r, c = q.popleft()
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if not L.walls[nr, nc] and d[nr, nc] > d[r, c] + 1:   # doors treated as passable
                    d[nr, nc] = d[r, c] + 1
                    q.append((nr, nc))
        return d

    def _psyche_potential(self):
        scale = float(self.exit_dist[self.exit_dist < 1e3].max())
        return -self.exit_dist[self.pos["psyche"]] / scale

    def open_doors(self):
        return open_ids(self.layout, self.pos["psyche"], self.pos["eros"])

    # ---- spaces ----------------------------------------------------------------
    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent):
        if agent == "psyche":
            return spaces.Box(0.0, 1.0, (self._psyche_dim,), np.float32)
        return spaces.Box(0.0, 1.0, (self._eros_dim,), np.float32)

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent):
        return spaces.Discrete(N_MOVES if agent == "psyche" else N_MOVES * N_SIGNALS)

    # ---- gym API ---------------------------------------------------------------
    def reset(self, seed=None, options=None):
        self.pos = dict(self.layout.starts)
        self.last_signal, self.t = NO_SIGNAL, 0
        self.agents = list(self.possible_agents)
        return self._obs(), {a: {} for a in self.agents}

    def random_walk_reset(self, rng, kmin=3, kmax=20):
        """Reset, then take a short uniform-random walk. Returns obs, or None if the walk already won.
        Used for exploring starts in training and for the softlock recovery test."""
        self.reset()
        for _ in range(int(rng.integers(kmin, kmax + 1))):
            self.step({a: int(rng.integers(self.action_space(a).n)) for a in self.agents})
            if not self.agents:
                return None
        self.t, self.last_signal = 0, NO_SIGNAL      # fresh time budget; nobody has spoken yet
        return self._obs()

    def _obs(self):
        L, o = self.layout, self.open_doors()
        pr, pc = self.pos["psyche"]
        er, ec = self.pos["eros"]
        touch = [float(move(L, (pr, pc), a, o) == (pr, pc)) for a in range(4)]
        sig = np.zeros(N_SIGNALS + 1, np.float32)
        sig[self.last_signal] = 1.0
        tfrac = self.t / self.spec_.max_steps
        psyche = np.array([pr / (self.h - 1), pc / (self.w - 1), *touch, *sig, tfrac], np.float32)
        door_open = np.isin(L.door, list(o)) & (L.door >= 0)
        layers = [L.walls, L.exits, L.plate >= 0, L.door >= 0, door_open,
                  L.oneway == 0, L.oneway == 1, L.oneway == 2, L.oneway == 3]
        eros = np.concatenate([np.concatenate([x.ravel() for x in layers]).astype(np.float32),
                               [er / (self.h - 1), ec / (self.w - 1), pr / (self.h - 1), pc / (self.w - 1), tfrac],
                               sig]).astype(np.float32)
        return {"psyche": psyche, "eros": eros}

    def step(self, actions):
        L = self.layout
        self.t += 1
        phi_before = self._psyche_potential() if self.shaping else 0.0
        pa = int(actions["psyche"])
        e_act = int(actions["eros"])
        p2, e2 = step_positions(L, self.pos["psyche"], self.pos["eros"], pa, e_act % N_MOVES)
        if self.psyche_alone:
            e2 = self.pos["eros"]
            self.last_signal = NO_SIGNAL
        else:
            self.last_signal = e_act // N_MOVES
        self.pos = {"psyche": p2, "eros": e2}

        on_exit = {a: bool(L.exits[self.pos[a]]) for a in self.pos}
        success = on_exit["psyche"] if self.psyche_alone else all(on_exit.values())
        reward, terminated, truncated, outcome = -0.01, False, False, "running"
        if success:
            reward, terminated, outcome = 10.0, True, "success"
        elif self.t >= self.spec_.max_steps:
            reward, truncated, outcome = -5.0, True, "timeout"
        r_psyche = reward
        if self.shaping:
            r_psyche += self.shaping * (self.gamma * self._psyche_potential() - phi_before)
        obs = self._obs()
        done = terminated or truncated
        rewards = {"psyche": r_psyche, "eros": reward}
        infos = {a: {"outcome": outcome, "t": self.t, "psyche_on_exit": on_exit["psyche"],
                     "eros_on_exit": on_exit["eros"], "psyche_pos": self.pos["psyche"],
                     "eros_pos": self.pos["eros"]} for a in self.possible_agents}
        agents = list(self.agents)
        if done:
            self.agents = []
        return (obs, {a: rewards[a] for a in agents}, {a: terminated for a in agents},
                {a: truncated for a in agents}, infos)

    def render(self):
        from envs.render import draw_plate_frame
        return draw_plate_frame(self)
