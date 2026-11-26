"""Solver-derived guide for Level 3 (same scheme as scripts/plate_guide.py).

Eros picks his own action to minimise optimal distance-to-win given that blind Psyche obeys last step's
signal, then emits the signal for the Psyche action that is best from the resulting state. Signals:
0-3 move, 4 hold, 5 interact. The table only counts WINS, so the guide never opens the box (even in the
exploit variant, where opening it is the reward-optimal policy: the guide teaches the intended play).
"""
from envs.box_rules import ACTIONS, step
from envs.box_world import signal_to_action
from solver.box_solver import goal_distance_table

INF = 10 ** 6
ACTION_TO_SIGNAL = {0: 0, 1: 1, 2: 2, 3: 3, 5: 4, 4: 5}


def box_guide_action(env):
    L, table = env.layout, goal_distance_table(env.spec_)

    def d(s):
        return table.get(s, INF)

    def nxt(s, pa, ea):
        ns, boxed = step(L, s, pa, ea)
        return INF if boxed else d(ns), ns

    s = env.state
    pa = signal_to_action(env.last_signal)
    ea = min(ACTIONS, key=lambda a: (nxt(s, pa, a)[0], a == 4, a != 5))
    _, s2 = nxt(s, pa, ea)
    pa2 = min(ACTIONS, key=lambda a: (min(nxt(s2, a, b)[0] for b in ACTIONS), a != 5))
    return ea + 6 * ACTION_TO_SIGNAL[pa2]
