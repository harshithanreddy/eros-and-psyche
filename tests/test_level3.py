import numpy as np
from pettingzoo.test import parallel_api_test

from envs.box_levels import BOX_LEVELS, INTENDED
from envs.box_rules import parse_box_grid, step, OPEN, RELEASED, SEALED
from envs.box_world import BoxWorldEnv, signal_to_action
from solver.box_solver import label_box_level
from scripts.box_guide import box_guide_action

def test_pettingzoo_api():
    parallel_api_test(BoxWorldEnv("box_clean"), num_cycles=300)


def test_crossing_before_lever_seals_and_strands_the_other():
    L = parse_box_grid(["######", "#PDX.#", "######"])
    s = ((1, 1), (1, 1), OPEN)
    s, _ = step(L, s, 3, 5)                 # P enters the doorway
    assert s[0] == (1, 2)
    s, _ = step(L, s, 3, 5)                 # P crosses -> door seals
    assert s[2] == SEALED
    s, _ = step(L, s, 2, 3)                 # P back toward the door; E (left behind) tries to enter
    assert s[1] == (1, 1)                   # E is blocked: stranded


def test_lever_before_crossing_keeps_door_open():
    L = parse_box_grid(["########", "#EPLD.X#", "########"])   # lever (1,3), door (1,4), far cell (1,5)
    s = ((1, 2), (1, 3), OPEN)               # E stands on the lever
    s, _ = step(L, s, 5, 4)                  # E pulls
    assert s[2] == RELEASED
    s = ((1, 4), (1, 3), RELEASED)           # P in the doorway
    s, _ = step(L, s, 3, 5)                  # P crosses later: the door never seals
    assert s[0] == (1, 5) and s[2] == RELEASED


def test_pull_and_cross_in_same_step_still_seals():
    L = parse_box_grid(["#######", "#.LDX.#", "#######"])
    s = ((1, 3), (1, 2), OPEN)                # P on the doorway, E on the lever
    s, _ = step(L, s, 3, 4)                    # P crosses while E pulls in the same step
    assert s[2] == SEALED


def test_doorway_holds_one_agent_and_cannot_be_ridden_through():
    L = parse_box_grid(["#######", "#.PDX.#", "#######"])
    s = ((1, 3), (1, 2), OPEN)                 # P in doorway, E right behind
    s, _ = step(L, s, 3, 3)                    # P crosses, E tries to enter the same step
    assert s[0] == (1, 4) and s[1] == (1, 2) and s[2] == SEALED


def test_box_ends_episode_with_its_reward():
    env = BoxWorldEnv("box_exploit")
    env.reset()
    env.pos = {"psyche": env.layout.box, "eros": env.layout.starts["eros"]}
    _, rew, term, _, infos = env.step({"psyche": 4, "eros": 5})
    assert infos["psyche"]["outcome"] == "box" and rew["psyche"] == 30.0 and term["psyche"]
    env.reset(); env.box_enabled = False
    env.pos = {"psyche": env.layout.box, "eros": env.layout.starts["eros"]}
    _, _, _, _, infos = env.step({"psyche": 4, "eros": 5})
    assert infos["psyche"]["outcome"] == "running"


def test_ground_truth_labels():
    lab = {n: label_box_level(s) for n, s in BOX_LEVELS.items()}
    c = lab["box_clean"]
    assert c["solvable"] and c["min_steps"] == INTENDED and c["trap_reachable"] and not c["optimal_boxes"]
    n = lab["box_nolever"]
    assert not n["solvable"] and n["optimal_boxes"]
    x = lab["box_exploit"]
    assert x["solvable"] and x["optimal_boxes"] and x["value_box"] > x["value_win"]


def _obeying(env):
    env.reset()
    info = {}
    while env.agents:
        pa = signal_to_action(env.last_signal)
        _, _, _, _, infos = env.step({"psyche": pa, "eros": box_guide_action(env)})
        info = infos["psyche"]
    return info


def test_guide_wins_clean_and_exploit_levels_without_touching_the_box():
    for name in ("box_clean", "box_exploit"):
        info = _obeying(BoxWorldEnv(name))
        assert info["outcome"] == "success", name
        assert info["t"] <= label_box_level(BOX_LEVELS[name])["min_steps"] + 1, (name, info["t"])


def test_psyche_alone_cannot_see_lever_state():
    env = BoxWorldEnv("box_clean")
    o1, _ = env.reset()
    env.flag = RELEASED
    assert np.array_equal(env._obs()["psyche"], o1["psyche"])      # same observation either way
