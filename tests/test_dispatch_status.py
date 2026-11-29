"""Dispatcher (task-manager decisions -> requests), the single coverage test, and the
radar status messages / status board with heartbeat timeout."""
import numpy as np
import pytest

from src.core.dispatch import DEFAULT_DEADLINE_S, Decision
from src.core.radar import RadarParams, in_coverage
from src.core.scheduler import Answer, Request, Response
from src.core.status import RadarStatus, RadarStatusBoard


def _env(duration=30, local_tracks=True, **stress):
    from src.core.env import RadarNetEnv
    from src.core.scenario import load_scenario
    sc = load_scenario("nominal")
    sc["terrain"] = {"source": "procedural"}
    sc["duration_s"] = duration
    sc["stress"].update(stress)
    env = RadarNetEnv(sc, local_tracks=local_tracks)
    env.reset(seed=0)
    return env


def _run(env, steps):
    for _ in range(steps):
        if not env.agents:
            break
        env.step({a: 1 for a in env.agents})


# ---------------------------------------------------------------- one coverage test
def test_every_coverage_check_is_the_same_function():
    from types import SimpleNamespace
    from src.core import observation, scheduler
    from src.models.baselines import policies
    p = RadarParams(position=(0.0, 0.0, 10.0), heading_deg=20.0, fov_az_deg=50.0, r_min_m=400.0,
                    r_max_m=12000.0, el_min_deg=-1.0, el_max_deg=40.0)
    env = SimpleNamespace(radar_params=[p])
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(400):
        x = np.concatenate([rng.uniform([-14000, -14000, -50], [14000, 14000, 9000]), rng.normal(0, 100, 3)])
        tr = SimpleNamespace(x=x)
        want = in_coverage(p, tr)
        seen.add(want)
        assert scheduler._coverable(p, tr) == observation._coverable(p, tr) == policies._coverable(env, 0, tr) == want
        assert in_coverage(p, x) == want                   # a bare state vector works too
    assert seen == {True, False}


def test_task_greedy_never_sends_requests_the_radar_finds_out_of_coverage():
    from src.core.scenario import load_scenario
    from src.services.simulation_service import run_episode
    for name in ("multi_target", "high_noise"):
        env, _ = run_episode(load_scenario(name), policy_name="task_greedy", seed=1, classifier=None, record=False)
        reasons = {}
        for sch in env.schedulers:
            for r, n in sch.reasons.items():
                reasons[r] = reasons.get(r, 0) + n
        assert reasons.get("out_of_coverage", 0) == 0, (name, reasons)


# ---------------------------------------------------------------- dispatcher
def test_dispatcher_builds_requests_with_snapshot_local_number_deadline_and_priority():
    env = _env()
    _run(env, 16)
    tracks = {t.id: t for t in env.tracker.tracks}
    (radar, lid), link = next(((k, l) for k, l in env.assoc.links.items()
                               if env.dispatcher.can_request(k[0], tracks[l.fused_id])))
    tr = tracks[link.fused_id]
    out = env.dispatcher.build([Decision(radar, tr.id, deadline_s=env.t + 1.5, priority=4.0)])
    [req] = out[radar]
    assert req.track_id == tr.id and req.local_track_id == lid
    assert req.deadline_s == pytest.approx(env.t + 1.5) and req.priority == 4.0
    assert req.issued_t == req.t_state == env.t and req.t_update == tr.last_update_t
    assert np.allclose(req.x, tr.x) and req.x is not tr.x and np.allclose(req.P, tr.P)


def test_dispatcher_skips_unknown_duplicate_and_ineligible_decisions():
    env = _env()
    _run(env, 16)
    tracks = list(env.tracker.tracks)
    i, tr = next((i, t) for t in tracks for i in range(env.n_radars) if env.dispatcher.can_request(i, t))
    j = next((j for j in range(env.n_radars) if not env.dispatcher.can_request(j, tr)), None)
    decisions = [Decision(i, tr.id, env.t + 2.0), Decision(i, tr.id, env.t + 3.0), Decision(i, 10_000, env.t + 2.0)]
    if j is not None:
        decisions.append(Decision(j, tr.id, env.t + 2.0))
    out = env.dispatcher.build(decisions)
    assert [r.track_id for r in out[i]] == [tr.id] and out[i][0].deadline_s == pytest.approx(env.t + 2.0)
    st = env.dispatcher.stats
    assert st["skipped_duplicate"] == 1 and st["skipped_unknown_track"] == 1
    assert st["skipped_not_eligible"] == (1 if j is not None else 0)


def test_centre_tracks_outstanding_requests_from_answers_only():
    env = _env()
    _run(env, 16)
    tr = env.tracker.tracks[0]
    req = Request.for_track(tr, env.t, deadline_s=env.t + 2.0)
    env.dispatcher.note_answers(0, [Answer(req, Response.DELAYED)])
    assert tr.id in env.dispatcher.pending_track_ids()
    env.dispatcher.note_answers(0, [Answer(req, Response.REJECTED)])
    assert tr.id not in env.dispatcher.pending_track_ids()
    env.dispatcher.note_answers(0, [Answer(req, Response.ACCEPTED)])
    env.t += 2.5                                          # deadline passed
    assert tr.id not in env.dispatcher.pending_track_ids()
    env.t -= 2.5
    env.dispatcher.note_answers(0, [Answer(req, Response.ACCEPTED)])
    tr.updated_by[0] = env.t + 0.5                        # the centre sees the radar update it
    assert tr.id not in env.dispatcher.pending_track_ids()


def test_default_deadline_is_shared():
    import inspect
    from src.core.task_env import TaskManagerEnv, TaskPolicy
    for cls in (TaskManagerEnv, TaskPolicy):
        assert inspect.signature(cls.__init__).parameters["deadline_s"].default == DEFAULT_DEADLINE_S


# ---------------------------------------------------------------- status board
def _status(i, t, online=True, energy=0.8):
    return RadarStatus(radar=i, t=t, online=online, energy_frac=energy, heat_margin=1.0, channels_free=4,
                       queue_len=0, tracking=False, track_share=0.0)


def test_status_board_age_and_heartbeat_timeout():
    b = RadarStatusBoard(2, period_s=1.0, timeout_s=3.0)
    assert not b.assumed_online(0, 0.0) and b.age(0, 0.0) == float("inf")
    b.receive(_status(0, 1.0))
    assert b.assumed_online(0, 4.0) and b.age(0, 4.0) == pytest.approx(3.0)
    assert not b.assumed_online(0, 4.5)                   # silent for longer than the timeout
    b.receive(_status(0, 4.0, online=False))
    assert not b.assumed_online(0, 4.0)                   # announced offline
    b.receive(_status(0, 2.0, energy=0.1))                # an older message never overrides a newer one
    assert b.get(0).t == 4.0
    with pytest.raises(ValueError):
        RadarStatusBoard(1, period_s=4.0, timeout_s=3.0)


def test_status_is_published_periodically_and_read_by_the_observation():
    from src.core.observation import RADAR_FEATURES, radar_summary
    env = _env()
    every = env._status_every
    assert all(env.status_board.get(i).t == 0.0 for i in range(env.n_radars))   # start-up handshake
    _run(env, every)
    assert all(env.status_board.get(i).t == env.t for i in range(env.n_radars))
    # the centre sees the radar only through its status: a change inside the radar is invisible
    # until the next status arrives
    i = 0
    before = radar_summary(env, i)
    env.radar_states[i].energy_j *= 0.2
    assert np.allclose(radar_summary(env, i), before)
    _run(env, every)
    k = RADAR_FEATURES.index("energy / E_max")
    assert radar_summary(env, i)[k] == pytest.approx(env.status_board.get(i).energy_frac)
    assert RADAR_FEATURES[-1].startswith("status age")


def test_lost_status_messages_age_the_board_until_the_radar_is_assumed_offline():
    from src.core.observation import radar_summary
    env = _env()
    _run(env, 4)
    env.sc["stress"]["comm_drop_prob"] = 1.0              # the link goes down: no status arrives
    t_last = env.status_board.get(0).t
    _run(env, int(env.status_board.timeout_s / env.dt) + 2)
    assert env.status_board.stats["lost"] > 0 and env.status_board.get(0).t == t_last
    assert env.radar_states[0].online                     # the radar itself is fine ...
    assert not env.status_board.assumed_online(0, env.t)  # ... but the centre cannot know that
    s = radar_summary(env, 0)
    assert s[0] == 0.0 and s[-1] == 1.0                   # online feature off, status age saturated


def test_failed_radar_is_detected_by_timeout_and_no_longer_requested():
    from src.models.baselines.policies import make_policy
    env = _env(fail_radar=0, fail_time_s=3.0)
    pol = make_policy("task_greedy")
    pol.reset(env)
    detected_t = None
    sent_after = 0
    while env.agents:
        reqs = pol.requests(env)
        if detected_t is not None:
            sent_after += len(reqs.get(0, []))
        env.step_requests(reqs)
        if detected_t is None and env.t > 3.0 and not env.status_board.assumed_online(0, env.t):
            detected_t = env.t
    assert detected_t is not None
    # the failure is noticed only after the heartbeat timeout (no status since the last one before 3 s)
    assert 3.0 + env.status_board.timeout_s - env.status_board.period_s <= detected_t + 1e-9
    assert detected_t <= 3.0 + env.status_board.timeout_s + env.status_board.period_s + 1e-9
    assert sent_after == 0                                # dispatcher stopped sending to it
    assert "offline" not in env.schedulers[0].reasons    # a dead radar never answers, not even "offline"


def test_task_manager_mask_follows_the_status_board():
    from src.core.task_env import TaskManagerEnv
    from src.core.scenario import load_scenario
    sc = load_scenario("nominal")
    sc["terrain"] = {"source": "procedural"}
    sc["duration_s"] = 20
    te = TaskManagerEnv(sc)
    te.reset(seed=0)
    for _ in range(6):
        te.step(te.greedy_action())
    assert te.action_mask()[:, :-1].any()
    te.sim.status_board.last[0] = None                     # nothing known about radar 0
    from src.core.observation import central_observation
    te._obs = central_observation(te.sim)
    m = te.action_mask()
    assert not m[0, :-1].any() and m[0, -1]               # only "no request" for radar 0
