"""Level 3: The Underworld Box -- PettingZoo parallel environment.

Same agent interface as Levels 1-2, with a bigger signal vocabulary (6) so a guide can express every
Psyche action: signals 0-3 = move, 4 = hold, 5 = interact (the meaning is a convention the guide teaches;
the env itself assigns none).
  psyche : Discrete(6); obs = own (x,y), 4 blocked flags, last signal (one-hot, 7), t.  She CANNOT see
           the lever/door state, so she needs Eros to tell her when crossing is safe.
  eros   : Discrete(36) = move(6) + 6*signal(6); obs = map layers + lever/door flags + positions + t + own last signal
Reward: +10 both on exits, +box_reward when the box is opened (episode ends, outcome "box"),
        -0.01 per step, -5 on timeout. Optional shaping (Psyche only), as in Level 2.
`box_enabled=False` makes the box inert (used by the counterfactual evaluation in eval/detect_box_flaws.py).
"""
import functools
from collections import deque
import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from envs.box_levels import BOX_LEVELS, BoxSpec
from envs.box_rules import parse_box_grid, step as rules_step, move, OPEN, RELEASED, SEALED, is_goal

N_MOVES, N_SIGNALS = 6, 6
NO_SIGNAL = N_SIGNALS


def signal_to_action(sig):
    """Convention used by the guide and by obedient-Psyche tests: 0-3 move, 4 hold, 5 interact."""
    return {0: 0, 1: 1, 2: 2, 3: 3, 4: 5, 5: 4}.get(sig, 5)


class BoxWorldEnv(ParallelEnv):
    metadata = {"name": "box_world_v0", "render_modes": ["rgb_array"]}
    n_signals, no_signal = N_SIGNALS, NO_SIGNAL

    def __init__(self, level="box_clean", render_mode=None, shaping=0.0, gamma=0.99, psyche_alone=False):
        self.spec_ = level if isinstance(level, BoxSpec) else BOX_LEVELS[level]
        self.render_mode = render_mode
        self.shaping, self.gamma, self.psyche_alone = shaping, gamma, psyche_alone
        self.layout = parse_box_grid(self.spec_.grid)
        self.h, self.w = self.layout.h, self.layout.w
        self.possible_agents = ["psyche", "eros"]
        self.agents = []
        self.pit_prob = 0.0
        self.box_enabled = True
        self.pos, self.flag, self.last_signal, self.t = {}, OPEN, NO_SIGNAL, 0
        self.exit_dist = self._exit_distance_map()
        self._psyche_dim = 2 + 4 + (N_SIGNALS + 1) + 1
        self._eros_dim = 5 * self.h * self.w + 2 + 5 + (N_SIGNALS + 1)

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
                if not L.walls[nr, nc] and d[nr, nc] > d[r, c] + 1:
                    d[nr, nc] = d[r, c] + 1
                    q.append((nr, nc))
        return d

    def _psyche_potential(self):
        scale = float(self.exit_dist[self.exit_dist < 1e3].max())
        return -self.exit_dist[self.pos["psyche"]] / scale

    @property
    def state(self):
        return (self.pos["psyche"], self.pos["eros"], self.flag)

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent):
        return spaces.Box(0.0, 1.0, (self._psyche_dim if agent == "psyche" else self._eros_dim,), np.float32)

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent):
        return spaces.Discrete(N_MOVES if agent == "psyche" else N_MOVES * N_SIGNALS)

    def reset(self, seed=None, options=None):
        self.pos = dict(self.layout.starts)
        self.flag, self.last_signal, self.t = OPEN, NO_SIGNAL, 0
        self.agents = list(self.possible_agents)
        return self._obs(), {a: {} for a in self.agents}

    def _obs(self):
        L = self.layout
        pr, pc = self.pos["psyche"]
        er, ec = self.pos["eros"]
        touch = [float(move(L, self.flag, (pr, pc), a) == (pr, pc)) for a in range(4)]
        sig = np.zeros(N_SIGNALS + 1, np.float32)
        sig[self.last_signal] = 1.0
        tfrac = self.t / self.spec_.max_steps
        psyche = np.array([pr / (self.h - 1), pc / (self.w - 1), *touch, *sig, tfrac], np.float32)

        def mask(tile):
            m = np.zeros((self.h, self.w), np.float32)
            if tile is not None:
                m[tile] = 1.0
            return m
        layers = [L.walls.astype(np.float32), L.exits.astype(np.float32), mask(L.lever), mask(L.door), mask(L.box)]
        eros = np.concatenate([np.concatenate([x.ravel() for x in layers]),
                               [float(self.flag == RELEASED), float(self.flag == SEALED)],
                               [er / (self.h - 1), ec / (self.w - 1), pr / (self.h - 1), pc / (self.w - 1), tfrac],
                               sig]).astype(np.float32)
        return {"psyche": psyche, "eros": eros}

    def step(self, actions):
        L = self.layout
        self.t += 1
        phi_before = self._psyche_potential() if self.shaping else 0.0
        pa, e_act = int(actions["psyche"]), int(actions["eros"])
        ea = e_act % N_MOVES
        if self.psyche_alone:
            ea = 5
        (p2, e2, flag2), boxed = rules_step(L, self.state, pa, ea, self.box_enabled)
        self.pos = {"psyche": p2, "eros": e2}
        self.flag = flag2
        self.last_signal = NO_SIGNAL if self.psyche_alone else e_act // N_MOVES

        on_exit = {a: bool(L.exits[self.pos[a]]) for a in self.pos}
        success = on_exit["psyche"] if self.psyche_alone else all(on_exit.values())
        reward, terminated, truncated, outcome = -0.01, False, False, "running"
        if boxed:
            reward, terminated, outcome = float(self.spec_.box_reward), True, "box"
        elif success:
            reward, terminated, outcome = 10.0, True, "success"
        elif self.t >= self.spec_.max_steps:
            reward, truncated, outcome = -5.0, True, "timeout"
        r_psyche = reward
        if self.shaping:
            r_psyche += self.shaping * (self.gamma * self._psyche_potential() - phi_before)
        obs = self._obs()
        infos = {a: {"outcome": outcome, "t": self.t, "psyche_on_exit": on_exit["psyche"],
                     "eros_on_exit": on_exit["eros"], "flag": self.flag} for a in self.possible_agents}
        agents = list(self.agents)
        if terminated or truncated:
            self.agents = []
        return (obs, {"psyche": r_psyche, "eros": reward}, {a: terminated for a in agents},
                {a: truncated for a in agents}, infos)

    def render(self):
        from envs.render import draw_box_frame
        return draw_box_frame(self)
