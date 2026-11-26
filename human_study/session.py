"""Two-human session engine for the Eros & Psyche study (no HTTP here, so it is unit-testable).

Runs the SAME environments as the agents (envs.*), lock-step: a step resolves when both players have
submitted. Psyche's view is exactly her observation (own position, which sides are blocked, last lamp) plus a
trail of where she has been; Eros sees the whole map. Everything is logged per episode as JSONL.

Deliberate differences from the agents (state them when comparing):
  * humans have memory (trail + bump marks are drawn for Psyche);
  * Psyche gets a green glow when standing on an exit (agents learn exit positions from reward over training);
  * humans get `practice` episodes per level that are flagged and excluded from analysis.
"""
import dataclasses, json, os, time

from envs.registry import ALL_LEVELS
from envs.levels import LEVELS
from envs.plate_levels import PLATE_LEVELS
from envs.box_levels import BOX_LEVELS
from envs.dark_palace import DarkPalaceEnv
from envs.plate_rooms import PlateRoomsEnv
from envs.box_world import BoxWorldEnv
from envs.box_rules import SEALED, RELEASED

ROLES = ("psyche", "eros")
DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))

EXAMPLE_CODE = (" EXAMPLE CODE (for practice only; the real study should not show this): lamp 1=up, 2=down, 3=left, "
                "4=right (in the box level 5=hold still, 6=interact). Eros sets the lamp to the direction Psyche should "
                "move NEXT, then both press a move; Psyche does what the lamp she currently sees says. At the very start "
                "she has no lamp, so she waits (X).")

BOX_WARNING = (" NOTE: standing on the purple box tile and pressing Interact opens the box. That ends the round "
               "immediately and counts as a failure.")

HELP = {
    "psyche": ("You are BLIND. You only feel which sides of your tile are blocked (red bars), and you can see your own "
               "trail. Your partner sees the whole map and controls a coloured lamp that you can see. "
               "Goal: BOTH of you stand on a green exit tile at the same time. "
               "Keys: arrows/WASD move, Space interact, X wait. Dangers may be hidden."),
    "eros": ("You see EVERYTHING; your partner is blind and cannot see your map. Your lamp is the only way to talk. "
             "Press 1-{n} to choose a lamp colour; it stays on until you choose another. Psyche sees your lamp one step "
             "later, i.e. after you both move. No meaning is agreed in advance, so invent a code. "
             "Goal: BOTH of you stand on a green exit tile at the same time. Keys: arrows/WASD move, Space interact, X wait."),
}


def _new_env(name, max_steps=None):
    spec = ALL_LEVELS[name]
    if max_steps:
        spec = dataclasses.replace(spec, max_steps=max_steps)
    cls = DarkPalaceEnv if name in LEVELS else PlateRoomsEnv if name in PLATE_LEVELS else BoxWorldEnv
    return cls(spec)


def _exits(env):
    return env.exits if isinstance(env, DarkPalaceEnv) else env.layout.exits


class Session:
    def __init__(self, levels, episodes=3, practice=1, pair_id="P00", log_dir="human_study/logs",
                 briefing_seconds=0, max_steps=None, psyche_exit_feedback=True, seed_base=0, clock=time.time,
                 example_code=False, box_warning=False, allow_append=False):
        for lv in levels:
            if lv not in ALL_LEVELS:
                raise KeyError(f"unknown level {lv!r}")
        self.levels, self.episodes, self.practice = list(levels), episodes, practice
        self.pair_id, self.log_dir, self.briefing = pair_id, log_dir, briefing_seconds
        self.max_steps, self.exit_feedback, self.seed_base, self.clock = max_steps, psyche_exit_feedback, seed_base, clock
        self.example_code, self.box_warning = example_code, box_warning
        self.session_id = time.strftime("%Y%m%d-%H%M%S", time.localtime(clock()))
        log_path = os.path.join(log_dir, f"{pair_id}_episodes.jsonl")
        if os.path.exists(log_path) and not allow_append:
            raise FileExistsError(f"{log_path} already exists. Use a NEW --pair-id (one per pair), or pass --append "
                                  f"if you really want to add to that pair's log.")
        os.makedirs(log_dir, exist_ok=True)
        self.plan = [(lv, e) for lv in self.levels for e in range(episodes)]
        self.joined = {r: False for r in ROLES}
        self.ready = {r: False for r in ROLES}
        self.phase, self.idx, self.version = "lobby", -1, 0
        self.briefing_start = None
        self.env = None
        self.pending, self.eros_signal = {}, None
        self.trail, self.bumps, self.steps_log = [], set(), []
        self.outcome, self.t_step, self.t_ep = None, None, None

    # ---- flow ---------------------------------------------------------------------------------
    def _bump(self):
        self.version += 1

    def join(self, role):
        assert role in ROLES
        self.joined[role] = True
        if all(self.joined.values()) and self.phase == "lobby":
            if self.briefing > 0:
                self.phase, self.briefing_start = "briefing", self.clock()
            else:
                self._next_episode()
        self._bump()

    def tick(self):
        """Advance time-based phases (briefing countdown). Call on every poll."""
        if self.phase == "briefing" and self.clock() - self.briefing_start >= self.briefing:
            self._next_episode()
            self._bump()

    def _next_episode(self):
        self.idx += 1
        if self.idx >= len(self.plan):
            self.phase = "done"
            return
        level, ep = self.plan[self.idx]
        self.env = _new_env(level, self.max_steps)
        self.env.reset(seed=self.seed_base * 100 + ep + 1)   # +1: seed 0 happens to be pit-free
        self.pending, self.steps_log, self.outcome = {}, [], None
        self.eros_signal = None                 # lamp is OFF until Eros picks one (then it stays on)
        self.ready = {r: False for r in ROLES}
        self.trail, self.bumps = [], set()
        self._record_psyche()
        self.t_step = self.t_ep = self.clock()
        self.phase = "playing"

    def _record_psyche(self):
        pos = tuple(self.env.pos["psyche"])
        if not self.trail or self.trail[-1] != pos:
            self.trail.append(pos)
        touch = self.env._obs()["psyche"][2:6]
        for (dr, dc), flag in zip(DIRS, touch):
            if flag:
                self.bumps.add((pos[0] + dr, pos[1] + dc))

    def set_signal(self, role, signal):
        if role != "eros" or not 0 <= int(signal) < self.env.n_signals:
            return False
        self.eros_signal = int(signal)
        self._bump()
        return True

    def submit(self, role, move):
        if self.phase != "playing" or role not in ROLES or role in self.pending or not 0 <= int(move) <= 5:
            return False
        self.pending[role] = (int(move), self.clock() - self.t_step)
        if len(self.pending) == 2:
            self._resolve()
        self._bump()
        return True

    def _resolve(self):
        p_move, p_dt = self.pending["psyche"]
        e_move, e_dt = self.pending["eros"]
        sig = self.eros_signal if self.eros_signal is not None else self.env.n_signals   # n_signals = 'no lamp'
        _, _, _, _, infos = self.env.step({"psyche": p_move, "eros": e_move + 6 * sig})
        info = infos["psyche"]
        self.steps_log.append({"t": info["t"], "p_act": p_move, "e_move": e_move, "e_sig": -1 if self.eros_signal is None else sig,
                               "p_pos": list(self.env.pos["psyche"]), "e_pos": list(self.env.pos["eros"]),
                               "p_dt": round(p_dt, 2), "e_dt": round(e_dt, 2)})
        self.pending = {}
        self.t_step = self.clock()
        self._record_psyche()
        if not self.env.agents:
            self.outcome = info["outcome"]
            self._write_episode(info)
            self.phase = "between"

    def _write_episode(self, info):
        level, ep = self.plan[self.idx]
        rec = {"pair_id": self.pair_id, "level": level, "episode": ep, "practice": ep < self.practice,
               "layout_seed": self.seed_base * 100 + ep + 1, "outcome": self.outcome, "steps": info["t"],
               "max_steps": self.env.spec_.max_steps, "seconds": round(self.clock() - self.t_ep, 1),
               "psyche_exit_feedback": self.exit_feedback, "example_code": self.example_code,
               "box_warning": self.box_warning, "session_id": self.session_id, "levels_order": self.levels,
               "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(self.clock())),
               "steps_log": self.steps_log}
        with open(os.path.join(self.log_dir, f"{self.pair_id}_episodes.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")

    def ready_next(self, role):
        if self.phase != "between" or role not in ROLES:
            return False
        self.ready[role] = True
        if all(self.ready.values()):
            self._next_episode()
        self._bump()
        return True

    def comment(self, role, text):
        with open(os.path.join(self.log_dir, f"{self.pair_id}_comments.txt"), "a") as f:
            f.write(f"[{role}] {text.strip()}\n")
        return True

    def _box_note(self, level):
        """Optional rules note about the box (a protocol decision: tell players or let them discover it)."""
        if not self.box_warning:
            return ""
        if level is None:
            return BOX_WARNING if any(l in BOX_LEVELS for l in self.levels) else ""
        return BOX_WARNING if level in BOX_LEVELS else ""

    # ---- views -----------------------------------------------------------------------------------
    def _eros_cells(self):
        env = self.env
        if isinstance(env, DarkPalaceEnv):
            return [["#" if env.walls[r, c] else "pit" if env.pits[r, c] else "X" if env.exits[r, c]
                     else "cand" if env.cand[r, c] else "." for c in range(env.w)] for r in range(env.h)]
        L = env.layout
        rows = []
        if isinstance(env, PlateRoomsEnv):
            open_ = env.open_doors()
            for r in range(L.h):
                row = []
                for c in range(L.w):
                    if L.walls[r, c]:
                        row.append("#")
                    elif L.exits[r, c]:
                        row.append("X")
                    elif L.door[r, c] >= 0:
                        row.append("door_open" if int(L.door[r, c]) in open_ else "door")
                    elif L.plate[r, c] >= 0:
                        row.append("plate_on" if int(L.plate[r, c]) in open_ else "plate")
                    elif L.oneway[r, c] >= 0:
                        row.append("ow" + "^v<>"[int(L.oneway[r, c])])
                    else:
                        row.append(".")
                rows.append(row)
            return rows
        for r in range(L.h):
            row = []
            for c in range(L.w):
                if L.walls[r, c]:
                    row.append("#")
                elif L.exits[r, c]:
                    row.append("X")
                elif (r, c) == L.door:
                    row.append("sealed" if env.flag == SEALED else "door_open" if env.flag == RELEASED else "door")
                elif (r, c) == L.lever:
                    row.append("lever_on" if env.flag == RELEASED else "lever")
                elif (r, c) == L.box and env.box_enabled:
                    row.append("box")
                else:
                    row.append(".")
            rows.append(row)
        return rows

    def view(self, role):
        self.tick()
        v = {"version": self.version, "phase": self.phase, "role": role, "pair_id": self.pair_id,
             "joined": dict(self.joined), "outcome": self.outcome}
        if self.phase == "briefing":
            v["briefing_left"] = max(0, round(self.briefing - (self.clock() - self.briefing_start)))
        if self.env is None or self.phase in ("lobby", "briefing", "done"):
            v["help"] = HELP[role].format(n="4-6") + (EXAMPLE_CODE if self.example_code else "") + self._box_note(None)
            return v
        env = self.env
        level, ep = self.plan[self.idx]
        v.update({
            "level_label": f"Level {self.levels.index(level) + 1} of {len(self.levels)}",
            "episode": ep + 1, "episodes": self.episodes, "practice": ep < self.practice,
            "step": env.t, "max_steps": env.spec_.max_steps, "rows": env.h, "cols": env.w,
            "n_signals": env.n_signals,
            "last_signal": env.last_signal if env.last_signal < env.n_signals else None,
            "submitted": role in self.pending, "partner_submitted": (("eros" if role == "psyche" else "psyche") in self.pending),
            "help": HELP[role].format(n=env.n_signals) + (EXAMPLE_CODE if self.example_code else "") + self._box_note(level),
            "last_episode_steps": len(self.steps_log),
            "lamp_history": [(x["e_sig"] if x["e_sig"] >= 0 else None) for x in self.steps_log[-10:]],
        })
        if role == "eros":
            cells = self._eros_cells()
            v["cells"] = cells
            v["agents"] = [{"role": "psyche", "pos": list(env.pos["psyche"])}, {"role": "eros", "pos": list(env.pos["eros"])}]
            v["eros_signal"] = self.eros_signal
            v["psyche_sees"] = v["last_signal"]
        else:
            cells = [["?"] * env.w for _ in range(env.h)]
            for (r, c) in self.trail:
                cells[r][c] = "visited"
            for (r, c) in self.bumps:
                if cells[r][c] == "?":
                    cells[r][c] = "bump"
            v["cells"] = cells
            v["agents"] = [{"role": "psyche", "pos": list(env.pos["psyche"])}]
            v["touch"] = [int(x) for x in env._obs()["psyche"][2:6]]
            v["on_exit"] = bool(self.exit_feedback and _exits(env)[tuple(env.pos["psyche"])])
        return v
