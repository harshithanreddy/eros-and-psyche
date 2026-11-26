import numpy as np
from pettingzoo.test import parallel_api_test

from envs.plate_levels import PLATE_LEVELS, PlateSpec, INTENDED
from envs.plate_rooms import PlateRoomsEnv
from envs.plate_rules import parse_plate_grid, step_positions, move, open_ids
from solver.plate_solver import label_plate_level
from scripts.plate_guide import plate_guide_action


def test_pettingzoo_api():
    for name in ("plates_clean", "plates_softlock"):
        parallel_api_test(PlateRoomsEnv(name), num_cycles=300)


def test_door_rules_hand_made():
    # P stands next to door A; plate a is where E starts -> door open at the start of step 1
    L = parse_plate_grid(["#######", "#EaPA.#", "#######"][:1] + ["#aPA.X#", "#######"])
    # row: # a P A . X #  -> plate at (1,1) pressed by nobody yet, P at (1,2), door (1,3)
    p, e = (1, 2), (1, 2)
    assert move(L, p, 3, open_ids(L, p, e)) == p                       # closed: blocked
    # an agent on the plate opens it, so the other can enter the door tile
    p2, e2 = step_positions(L, (1, 2), (1, 1), 3, 5)
    assert p2 == (1, 3)


def test_door_decided_at_start_of_step():
    L = parse_plate_grid(["#######", "#aPA.X#", "#######"])
    # Eros ARRIVES on the plate this step; Psyche tries the door the same step -> still blocked
    p2, e2 = step_positions(L, (1, 2), (1, 2), 3, 2)
    assert p2 == (1, 2)


def test_one_way_gate():
    L = parse_plate_grid(["#####", "#.>.#", "#####"])
    o = set()
    assert move(L, (1, 1), 3, o) == (1, 2)       # enter along arrow
    assert move(L, (1, 2), 3, o) == (1, 3)       # leave along arrow
    assert move(L, (1, 3), 2, o) == (1, 3)       # cannot enter against arrow
    assert move(L, (1, 2), 2, o) == (1, 2)       # cannot leave against arrow


def test_ground_truth_labels():
    lab = {n: label_plate_level(s) for n, s in PLATE_LEVELS.items()}
    c = lab["plates_clean"]
    assert c["solvable"] and c["min_steps"] == INTENDED and not c["softlock"] and not c["psyche_solo"]
    b = lab["plates_bypass"]
    assert b["solvable"] and b["psyche_solo"] and b["min_steps"] < INTENDED
    u = lab["plates_unsolvable"]
    assert not u["solvable"]
    s = lab["plates_softlock"]
    assert s["solvable"] and s["softlock"] and s["n_softlock_states"] > 0 and not s["psyche_solo"]


def _obeying_rollout(env):
    info = {}
    env.reset()
    while env.agents:
        pa = env.last_signal if env.last_signal < 4 else 5
        _, _, _, _, infos = env.step({"psyche": pa, "eros": plate_guide_action(env)})
        info = infos["psyche"]
    return info


def test_guide_solves_solvable_levels_optimally():
    for name in ("plates_clean", "plates_bypass", "plates_softlock"):
        info = _obeying_rollout(PlateRoomsEnv(name))
        assert info["outcome"] == "success", name
        # one step over optimal = the one-step signal latency (Psyche hears Eros a step late)
        assert info["t"] <= label_plate_level(PLATE_LEVELS[name])["min_steps"] + 1, (name, info["t"])


def test_unsolvable_never_succeeds_under_random_play():
    env = PlateRoomsEnv("plates_unsolvable")
    rng = np.random.default_rng(0)
    for _ in range(300):
        env.reset()
        info = {}
        while env.agents:
            _, _, _, _, infos = env.step({a: int(rng.integers(env.action_space(a).n)) for a in env.agents})
            info = infos["psyche"]
        assert info["outcome"] != "success"


def test_softlock_pocket_is_inescapable():
    env = PlateRoomsEnv("plates_softlock")
    env.reset()
    env.step({"psyche": 5, "eros": 3})            # Eros east into the one-way gate (5,2)
    env.step({"psyche": 5, "eros": 3})            # ... into the pocket (5,3)
    for a in (0, 1, 2, 3):
        env.step({"psyche": 5, "eros": a})
    assert env.pos["eros"] == (5, 3)               # still trapped


def test_psyche_alone_matches_solver_label():
    from solver.plate_solver import label_plate_level
    for name, spec in PLATE_LEVELS.items():
        want = label_plate_level(spec)["psyche_solo"]
        env = PlateRoomsEnv(name, psyche_alone=True)
        # BFS over Psyche-only dynamics inside the real env
        from collections import deque
        seen, q, got = {env.layout.starts["psyche"]}, deque([env.layout.starts["psyche"]]), False
        while q:
            pos = q.popleft()
            if env.layout.exits[pos]:
                got = True
                break
            for a in range(4):
                n = move(env.layout, pos, a, open_ids(env.layout, pos, env.layout.starts["eros"]))
                if n not in seen:
                    seen.add(n)
                    q.append(n)
        assert got == want, name


def test_random_walk_reaches_traps_only_in_softlock_level():
    from eval.detect_plate_flaws import unwinnable_fraction
    assert unwinnable_fraction(PLATE_LEVELS["plates_clean"], n=500) == 0.0
    assert unwinnable_fraction(PLATE_LEVELS["plates_bypass"], n=500) == 0.0
    assert unwinnable_fraction(PLATE_LEVELS["plates_softlock"], n=500) > 0.4


def test_random_walk_reset_gives_fresh_ongoing_episode():
    env = PlateRoomsEnv("plates_clean")
    rng = np.random.default_rng(0)
    got = 0
    for _ in range(50):
        obs = env.random_walk_reset(rng)
        if obs is None:
            continue
        got += 1
        assert env.t == 0 and env.agents and set(obs) == {"psyche", "eros"}
        env.step({"psyche": 5, "eros": 5})        # episode must still be steppable
    assert got > 40
