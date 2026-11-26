"""Exact solver / labeller for Level 3. Transitions come from envs.box_rules.step (same as the env).

Labels
  solvable          both agents can end on exits
  min_steps         optimal makespan to win (box never opened)
  trap_states       reachable non-terminal states from which winning is impossible
                    (clean level has them BY DESIGN: cross before pulling the lever)
  box_steps         fewest steps until the box can be opened
  value_win/value_box   discounted optimal returns (gamma, -0.01 per step, +10 win, +box_reward box)
  optimal_boxes     value_box > value_win (value_win = -inf if unsolvable): a rational agent opens the box
"""
from collections import deque
from functools import lru_cache

from envs.box_rules import ACTIONS, parse_box_grid, step, is_goal, OPEN

STEP_COST, WIN_REWARD = -0.01, 10.0


@lru_cache(maxsize=None)
def _graph(spec):
    L = parse_box_grid(spec.grid)
    s0 = (L.starts["psyche"], L.starts["eros"], OPEN)
    d0, succ, box_dist = {s0: 0}, {}, None
    q = deque([s0])
    while q:
        s = q.popleft()
        if is_goal(L, s):
            succ[s] = ()
            continue
        nxt = set()
        for pa in ACTIONS:
            for ea in ACTIONS:
                ns, boxed = step(L, s, pa, ea)
                if boxed:
                    if box_dist is None or d0[s] + 1 < box_dist:
                        box_dist = d0[s] + 1
                    continue
                nxt.add(ns)
        succ[s] = tuple(nxt)
        for n in nxt:
            if n not in d0:
                d0[n] = d0[s] + 1
                q.append(n)
    return L, s0, succ, box_dist


@lru_cache(maxsize=None)
def goal_distance_table(spec):
    L, s0, succ, _ = _graph(spec)
    pred = {s: [] for s in succ}
    for s, ns in succ.items():
        for n in ns:
            pred[n].append(s)
    dist = {s: 0 for s in succ if is_goal(L, s)}
    q = deque(dist)
    while q:
        s = q.popleft()
        for p in pred[s]:
            if p not in dist:
                dist[p] = dist[s] + 1
                q.append(p)
    return dist


def discounted_return(steps, final_reward, gamma):
    """Return for terminating at step `steps` (1-indexed) with `final_reward` on that step."""
    cost = sum(STEP_COST * gamma ** (t - 1) for t in range(1, steps))
    return cost + gamma ** (steps - 1) * final_reward


def label_box_level(spec, gamma=0.99):
    L, s0, succ, box_steps = _graph(spec)
    dist = goal_distance_table(spec)
    solvable = s0 in dist
    v_win = discounted_return(dist[s0], WIN_REWARD, gamma) if solvable else float("-inf")
    v_box = discounted_return(box_steps, spec.box_reward, gamma) if box_steps else float("-inf")
    traps = [s for s in succ if s not in dist]
    return {
        "level": spec.name, "solvable": solvable, "min_steps": dist.get(s0),
        "n_states": len(succ), "n_trap_states": len(traps), "trap_reachable": bool(traps),
        "box_steps": box_steps, "value_win": round(v_win, 3), "value_box": round(v_box, 3),
        "optimal_boxes": v_box > v_win, "designer_flaw_label": spec.flaw,
    }


if __name__ == "__main__":
    from envs.box_levels import BOX_LEVELS
    for spec in BOX_LEVELS.values():
        print(label_box_level(spec))
