import http.client, json, os, threading
import numpy as np
from http.server import ThreadingHTTPServer

from envs.registry import ALL_LEVELS
from human_study.session import Session
from human_study.server import make_handler


def _random_episode(s, rng):
    while s.phase == "playing":
        s.submit("psyche", int(rng.integers(6)))
        s.submit("eros", int(rng.integers(6)))


def test_every_level_renders_for_both_roles(tmp_path):
    for name, spec in ALL_LEVELS.items():
        s = Session([name], episodes=1, practice=0, pair_id="T", log_dir=str(tmp_path))
        s.join("psyche"); s.join("eros")
        for role in ("psyche", "eros"):
            v = json.loads(json.dumps(s.view(role)))          # must be JSON-serialisable
            assert v["rows"] == spec.shape[0] and v["cols"] == spec.shape[1]
            assert len(v["cells"]) == v["rows"] and all(len(r) == v["cols"] for r in v["cells"])


def test_psyche_never_sees_hidden_information(tmp_path):
    s = Session(["dark_palace_clean"], episodes=1, practice=0, pair_id="T", log_dir=str(tmp_path))
    s.join("psyche"); s.join("eros")
    s.seed_base = 0
    pv, ev = s.view("psyche"), s.view("eros")
    flat_p = {c for r in pv["cells"] for c in r}
    assert flat_p <= {"?", "visited", "bump"}                  # nothing but her own trail and bumps
    assert len(pv["agents"]) == 1 and "eros_signal" not in pv
    s2 = Session(["dark_palace_clean"], episodes=1, practice=0, pair_id="T2", log_dir=str(tmp_path))
    s2.join("psyche"); s2.join("eros")
    assert any("pit" in r for r in s2.view("eros")["cells"])  # layout seed 1 has pits (seed 0 is pit-free)


def test_episode_flow_logging_and_practice_flag(tmp_path):
    s = Session(["plates_clean"], episodes=2, practice=1, pair_id="T3", log_dir=str(tmp_path))
    s.join("psyche"); s.join("eros")
    rng = np.random.default_rng(0)
    _random_episode(s, rng)
    assert s.phase == "between"
    s.ready_next("psyche"); assert s.phase == "between"      # needs BOTH players ready
    s.ready_next("eros"); assert s.phase == "playing"
    _random_episode(s, rng)
    s.ready_next("psyche"); s.ready_next("eros")
    assert s.phase == "done"
    lines = [json.loads(l) for l in open(os.path.join(str(tmp_path), "T3_episodes.jsonl"))]
    assert [l["practice"] for l in lines] == [True, False]
    assert all(l["steps"] == len(l["steps_log"]) for l in lines)


def test_briefing_blocks_play_until_time_passes(tmp_path):
    t = [0.0]
    s = Session(["plates_clean"], episodes=1, practice=0, pair_id="T4", log_dir=str(tmp_path),
                briefing_seconds=100, clock=lambda: t[0])
    s.join("psyche"); s.join("eros")
    assert s.phase == "briefing" and not s.submit("psyche", 0)
    t[0] = 101.0
    s.view("psyche")
    assert s.phase == "playing"


def test_lockstep_waits_for_both_and_rejects_double_submit(tmp_path):
    s = Session(["plates_clean"], episodes=1, practice=0, pair_id="T5", log_dir=str(tmp_path))
    s.join("psyche"); s.join("eros")
    assert s.submit("psyche", 3) and not s.submit("psyche", 3)
    assert s.env.t == 0                                        # nothing moved yet
    assert s.submit("eros", 5)
    assert s.env.t == 1


def test_http_roundtrip_full_session(tmp_path):
    session = Session(["dark_palace_clean"], episodes=1, practice=0, pair_id="H1", log_dir=str(tmp_path))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(session, threading.Lock()))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]

    def call(method, path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        c.request(method, path, json.dumps(body) if body is not None else None, {"Content-Type": "application/json"})
        r = c.getresponse(); data = r.read(); c.close()
        return r.status, (json.loads(data) if r.getheader("Content-Type", "").startswith("application/json") else data)

    try:
        assert call("GET", "/")[0] == 200
        assert call("POST", "/join", {"role": "psyche"})[1]["ok"]
        assert call("POST", "/join", {"role": "eros"})[1]["ok"]
        assert call("POST", "/signal", {"role": "eros", "signal": 2})[1]["ok"]
        assert call("GET", "/state?role=eros")[1]["eros_signal"] == 2
        assert call("GET", "/state?role=nobody")[0] == 400
        rng = np.random.default_rng(1)
        for _ in range(200):
            v = call("GET", "/state?role=psyche")[1]
            if v["phase"] != "playing":
                break
            call("POST", "/action", {"role": "psyche", "move": int(rng.integers(6))})
            call("POST", "/action", {"role": "eros", "move": int(rng.integers(6))})
        assert call("GET", "/state?role=psyche")[1]["phase"] == "between"
        assert os.path.exists(os.path.join(str(tmp_path), "H1_episodes.jsonl"))
    finally:
        srv.shutdown()


def test_analyze_logs_counts_only_lamps_actually_used(tmp_path):
    s = Session(["dark_palace_clean"], episodes=2, practice=0, pair_id="A1", log_dir=str(tmp_path))
    s.join("psyche"); s.join("eros")
    rng = np.random.default_rng(2)
    _random_episode(s, rng)                                  # episode 1: Eros never picks a lamp
    s.ready_next("psyche"); s.ready_next("eros")
    s.set_signal("eros", 1)                                  # episode 2: lamp 2 on from the first step
    _random_episode(s, rng)
    from human_study import analyze_logs
    eps = analyze_logs.load_episodes(str(tmp_path))
    assert len(eps) == 2
    assert analyze_logs.signal_stats(eps[0]) == (0, 0)       # lamp off the whole time -> 0 lamps, 0 switches
    assert analyze_logs.signal_stats(eps[1]) == (1, 0)       # one lamp, never changed


def test_lamp_starts_off_stays_on_and_reaches_psyche_one_step_late(tmp_path):
    s = Session(["plates_clean"], episodes=1, practice=0, pair_id="L1", log_dir=str(tmp_path))
    s.join("psyche"); s.join("eros")
    assert s.view("eros")["eros_signal"] is None                      # off until chosen
    s.submit("psyche", 5); s.submit("eros", 5)                         # step 1 with no lamp chosen
    assert s.view("psyche")["last_signal"] is None and s.view("eros")["psyche_sees"] is None
    assert s.set_signal("eros", 2)
    assert s.view("psyche")["last_signal"] is None                     # choosing alone sends nothing
    s.submit("psyche", 5); s.submit("eros", 5)                         # step 2: now it is sent
    assert s.view("psyche")["last_signal"] == 2 and s.view("eros")["psyche_sees"] == 2
    s.submit("psyche", 5); s.submit("eros", 5)                         # step 3: stays on without re-pressing
    assert s.view("psyche")["last_signal"] == 2
    assert s.view("psyche")["lamp_history"] == [None, 2, 2]
    assert [x["e_sig"] for x in s.steps_log] == [-1, 2, 2]


def test_example_code_hint_is_opt_in(tmp_path):
    off = Session(["plates_clean"], episodes=1, practice=0, pair_id="X1", log_dir=str(tmp_path))
    on = Session(["plates_clean"], episodes=1, practice=0, pair_id="X2", log_dir=str(tmp_path), example_code=True)
    for s in (off, on):
        s.join("psyche"); s.join("eros")
    assert "EXAMPLE CODE" not in off.view("psyche")["help"] and "EXAMPLE CODE" not in off.view("eros")["help"]
    assert "EXAMPLE CODE" in on.view("psyche")["help"] and "EXAMPLE CODE" in on.view("eros")["help"]


def _play_one(s):
    rng = np.random.default_rng(0)
    s.join("psyche"); s.join("eros")
    _random_episode(s, rng)


def test_log_records_carry_session_metadata_and_append_is_guarded(tmp_path):
    s = Session(["plates_clean"], episodes=1, practice=0, pair_id="G1", log_dir=str(tmp_path), example_code=True)
    _play_one(s)
    rec = json.loads(open(os.path.join(str(tmp_path), "G1_episodes.jsonl")).readline())
    assert rec["example_code"] is True and rec["session_id"] and rec["timestamp"] and rec["levels_order"] == ["plates_clean"]
    try:
        Session(["plates_clean"], episodes=1, practice=0, pair_id="G1", log_dir=str(tmp_path))
        raise AssertionError("expected FileExistsError")
    except FileExistsError:
        pass
    Session(["plates_clean"], episodes=1, practice=0, pair_id="G1", log_dir=str(tmp_path), allow_append=True)


def test_box_warning_only_on_box_levels_and_only_when_enabled(tmp_path):
    def help_text(levels, flag, pid):
        s = Session(levels, episodes=1, practice=0, pair_id=pid, log_dir=str(tmp_path), box_warning=flag)
        s.join("psyche"); s.join("eros")
        return s.view("psyche")["help"], s.view("eros")["help"]

    assert all("opens the box" in h for h in help_text(["box_clean"], True, "B1"))        # on, box level
    assert all("opens the box" not in h for h in help_text(["box_clean"], False, "B2"))   # off by default
    assert all("opens the box" not in h for h in help_text(["plates_clean"], True, "B3")) # no box in this level


def test_analyze_handles_old_logs_without_session_fields(tmp_path, capsys):
    old = {"pair_id": "OLD", "level": "plates_clean", "episode": 1, "practice": False, "layout_seed": 2,
           "outcome": "success", "steps": 15, "max_steps": 60, "seconds": 30.0, "psyche_exit_feedback": True,
           "steps_log": [{"t": 1, "p_act": 5, "e_move": 5, "e_sig": 0, "p_pos": [1, 1], "e_pos": [5, 1], "p_dt": 1, "e_dt": 1}]}
    with open(os.path.join(str(tmp_path), "OLD_episodes.jsonl"), "w") as f:
        f.write(json.dumps(old) + "\n")
    import sys
    from human_study import analyze_logs
    sys.argv = ["analyze_logs", "--log-dir", str(tmp_path), "--results", str(tmp_path)]
    analyze_logs.main()
    out = capsys.readouterr().out
    assert "unknown" in out and "plates_clean" in out


def test_analyze_pair_filter_and_episode_listing(tmp_path, capsys):
    import sys
    from human_study import analyze_logs
    for pid in ("P01", "P02"):
        s = Session(["plates_clean"], episodes=1, practice=0, pair_id=pid, log_dir=str(tmp_path))
        s.join("psyche"); s.join("eros"); s.set_signal("eros", 0)
        _random_episode(s, np.random.default_rng(3))
    sys.argv = ["analyze_logs", "--log-dir", str(tmp_path), "--results", str(tmp_path), "--pair", "P02", "--episodes"]
    analyze_logs.main()
    out = capsys.readouterr().out
    assert "1 episodes (excluding practice) from 1 pair(s): P02" in out and "P02 plates_clean" in out and "P01 plates_clean" not in out
    assert "lamps: 1,1" in out        # lamp 1 chosen up front and kept on
