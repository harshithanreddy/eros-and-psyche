import numpy as np
from pettingzoo.test import parallel_api_test

from envs.dark_palace import DarkPalaceEnv
from envs.levels import LEVELS, LevelSpec
from solver.bfs import analyze_layout, label_level
from scripts.scripted_pair import run_episode


def test_pettingzoo_api():
    parallel_api_test(DarkPalaceEnv("dark_palace_clean"), num_cycles=300)


def test_solver_hand_made_known_answer():
    # P and E each one step from their own exit -> makespan exactly 1
    spec = LevelSpec("hand", ("######", "#PX.EX#", "######")[:3], intended_steps=1)
    # grid must be rectangular: "#PX.EX#" is 7 wide
    spec = LevelSpec("hand", ("#######", "#PX.EX#", "#######"), intended_steps=1)
    r = analyze_layout(spec)
    assert r["solvable"] and r["min_steps"] == 1 and not r["softlocked"]


def test_solver_detects_unsolvable():
    # exit sealed off behind a wall
    spec = LevelSpec("blocked", ("#######", "#P#X.E#", "#######"), intended_steps=1)
    assert not analyze_layout(spec)["solvable"]


def test_solver_pit_blocks():
    spec = LevelSpec("pit", ("#######", "#PFX.E#", "#######"), intended_steps=3)
    walls_pits = np.zeros((3, 7), bool); walls_pits[1, 2] = True
    assert not analyze_layout(spec, walls_pits)["solvable"]   # pit in a 1-wide corridor


def test_ground_truth_labels_match_designer_labels():
    for spec in LEVELS.values():
        lab = label_level(spec)
        assert lab["solo_solvable"] == (spec.flaw == "solo"), spec.name
        assert lab["shortcut"] == (spec.flaw == "shortcut"), spec.name
        assert not lab["softlock_possible"]


def test_scripted_pair_solves_every_level_every_layout():
    for name in LEVELS:
        env = DarkPalaceEnv(name)
        for s in range(100):
            assert run_episode(env, seed=s)["outcome"] == "success", (name, s)


def test_scripted_not_faster_than_solver_optimum():
    env = DarkPalaceEnv("dark_palace_clean")
    for s in range(30):
        env.reset(seed=s)
        opt = analyze_layout(env.spec_, env.pits)["min_steps"]
        assert run_episode(env, seed=s)["t"] >= opt


def test_psyche_cannot_see_pits():
    env = DarkPalaceEnv("dark_palace_clean")
    o1, _ = env.reset(seed=1)
    o2, _ = env.reset(seed=2)
    # Different pit layouts, but Psyche's observation at t=0 is identical.
    assert not np.array_equal(env.sample_pits(np.random.default_rng(1)), env.sample_pits(np.random.default_rng(2)))
    assert np.array_equal(o1["psyche"], o2["psyche"])


def test_stateless_scripted_actions_solve_every_level():
    from scripts.scripted_pair import scripted_actions
    for name in LEVELS:
        env = DarkPalaceEnv(name)
        for s in range(100):
            env.reset(seed=s)
            info = {}
            while env.agents:
                _, _, _, _, infos = env.step({"psyche": _psyche_obeys(env), "eros": scripted_actions(env)})
                info = infos["psyche"]
            assert info["outcome"] == "success", (name, s)


def _psyche_obeys(env):
    """Blind Psyche: do what the last signal said, wait if none."""
    return env.last_signal if env.last_signal < 4 else 5


def _blind_route(env):
    """Shortest route for Psyche that avoids every pit-candidate tile (None if impossible)."""
    from collections import deque
    from envs.dark_palace import MOVES
    src = env.start["psyche"]
    q, prev = deque([src]), {src: None}
    while q:
        s = q.popleft()
        if env.exits[s]:
            path = []
            while prev[s] is not None:
                s, a = prev[s]
                path.append(a)
            return path[::-1]
        for a, (dr, dc) in enumerate(MOVES[:4]):
            n = (s[0] + dr, s[1] + dc)
            if not env.walls[n] and not env.cand[n] and n not in prev:
                prev[n] = (s, a)
                q.append(n)
    return None


def test_psyche_alone_mode_matches_solver_solo_label():
    for name, spec in LEVELS.items():
        env = DarkPalaceEnv(name, psyche_alone=True)
        route = _blind_route(env)
        assert (route is not None) == label_level(spec)["solo_solvable"], name
        if route is None:
            continue
        for s in range(50):                      # a fixed, information-free route always works
            env.reset(seed=s)
            info = {}
            for a in route + [5] * 3:
                if not env.agents:
                    break
                _, _, _, _, infos = env.step({"psyche": a, "eros": 5})
                info = infos["psyche"]
            assert info["outcome"] == "success", (name, s)
