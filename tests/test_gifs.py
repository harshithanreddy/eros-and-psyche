import os
import numpy as np

from envs.registry import make_env
from envs.box_world import BoxWorldEnv
from envs.render import save_gif
from scripts import make_case_gifs as g


def test_cooperating_case_finds_a_success_and_labels_it():
    env = make_env("dark_palace_clean")
    frames = g.case_cooperating(env, g.scripted_policy, np.random.default_rng(0))
    assert frames is not None and len(frames) > 8
    assert frames[0].shape == frames[-1].shape       # every frame has the same size (GIF requirement)


def test_softlock_case_ends_with_an_agent_stuck_in_the_pocket():
    env = make_env("plates_softlock")
    frames = g.case_softlock(env, g.scripted_policy, np.random.default_rng(1))
    assert frames is not None
    assert g.POCKET in (env.pos["psyche"], env.pos["eros"])       # still trapped after the trained-pair phase


def test_solo_case_with_a_fixed_corridor_route(tmp_path):
    from tests.test_level1 import _blind_route
    env = make_env("dark_palace_solo", psyche_alone=True)
    route = _blind_route(env)
    assert route is not None

    def policy(obs, e):
        return {"psyche": route[e.t] if e.t < len(route) else 5, "eros": 5}
    frames = g.case_solo(env, policy, np.random.default_rng(2), tries=3)
    assert frames is not None
    save_gif(frames, str(tmp_path / "solo.gif"), fps=3)
    assert os.path.getsize(str(tmp_path / "solo.gif")) > 1000


def test_exploit_case_with_a_greedy_box_taker():
    env = make_env("box_exploit")
    assert isinstance(env, BoxWorldEnv)
    # walk Psyche east along row 3 through the door to the box tile (3,6), then Interact
    seq = [3] * 5 + [4]                       # (3,1)->(3,6): 5 moves east, then interact

    def policy(obs, e):
        return {"psyche": seq[e.t] if e.t < len(seq) else 5, "eros": 5}
    frames = g.case_exploit(env, policy, np.random.default_rng(3), tries=2)
    assert frames is not None and len(frames) >= 7
