"""Solver-derived guide for Level 2 (works for ANY plate level the solver can win).

Each step Eros (a) picks his own move to minimise optimal distance-to-goal given that blind Psyche will
obey the signal he sent last step, then (b) emits, as his new signal, the Psyche action that is optimal from
the resulting state. "Stay" is expressed by signalling a direction that is blocked at that moment (wall,
closed door), so only 4 signals are needed. Stateless: replans every step, so a disobedient Psyche is fine.
"""
from envs.plate_rules import ACTIONS, step_positions, blocked
from solver.plate_solver import goal_distance_table

INF = 10 ** 6


def plate_guide_action(env):
    L, table = env.layout, goal_distance_table(env.spec_)
    p, e = env.pos["psyche"], env.pos["eros"]
    pa = env.last_signal if env.last_signal < 4 else 5

    def d(state):
        return table.get(state, INF)

    ea = min(ACTIONS, key=lambda a: (d(step_positions(L, p, e, pa, a)), a == 5))
    p2, e2 = step_positions(L, p, e, pa, ea)
    pa2 = min(ACTIONS, key=lambda a: (min(d(step_positions(L, p2, e2, a, b)) for b in ACTIONS), a == 5))
    if pa2 == 5:   # "stay": signal any direction that is blocked right now
        pa2 = next((a for a in range(4) if blocked(L, p2, e2, "psyche", a)), 0)
    return ea + 6 * pa2
