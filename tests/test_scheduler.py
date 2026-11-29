"""Local radar scheduler: answers to the fusion centre's track-update requests
(accept / delay / partial / reject) and the look it chooses in each step.

Requests carry their own track snapshot; the scheduler never sees the centre's
track table.  Requests and answers travel on the lossy communication link."""
from types import SimpleNamespace

import numpy as np
import pytest

from src.core import geometry as geo
from src.core.modes import INTERLEAVE_SEARCH_BEAMS, Mode
from src.core.radar import RadarParams, RadarState
from src.core.scheduler import CHANNEL_HOLD_S, LocalScheduler, Request, Response, dwell_affordable

DT = 0.5
P = RadarParams(position=(0.0, 0.0, 10.0), heading_deg=0.0, fov_az_deg=60.0, c_max=3)
POS = {1: (6000.0, 500.0, 800.0), 2: (5000.0, -800.0, 600.0)}


def track(tid, pos=None, vel=(-50.0, 0.0, 0.0)):
    pos = pos or POS.get(tid, (5000.0 + 300 * tid, 100.0 * tid, 700.0))
    return SimpleNamespace(id=tid, x=np.array([*pos, *vel]))


def req(tid, deadline_s, priority=1.0, t=0.0, **kw):
    """Request carrying the snapshot of ``track(tid, ...)`` taken at time ``t``."""
    return Request.for_track(track(tid, **kw), t, deadline_s=deadline_s, priority=priority)


def setup(search_period=0, **state):
    sch = LocalScheduler(P, DT, search_period=search_period)
    st = RadarState.initial(P)
    for k, v in state.items():
        setattr(st, k, v)
    return sch, st


def cost(mode):
    dwell = (P.profiles[Mode.TRACK].dwell_s if mode == Mode.TRACK else
             INTERLEAVE_SEARCH_BEAMS * P.profiles[Mode.SEARCH].dwell_s + P.profiles[Mode.INTERLEAVED].dwell_s)
    return P.pt_w * dwell / P.efficiency + P.e_processing_j


# ---------------------------------------------------------------- answers
def test_first_request_is_accepted_and_served_next_step():
    sch, st = setup()
    [ans] = sch.submit(0.0, [req(1, 2.0)], st)
    assert ans.response == Response.ACCEPTED and ans.planned_t == pytest.approx(DT)
    act, blen = sch.next_action(DT, st)
    assert act.mode == Mode.TRACK and act.beam is not None and blen > 6000
    assert sch.last_served == 1


def test_second_request_is_delayed_behind_an_earlier_deadline():
    sch, st = setup()
    a1, a2 = sch.submit(0.0, [req(1, 1.0), req(2, 3.0)], st)
    assert a1.response == Response.ACCEPTED
    assert a2.response == Response.DELAYED and a2.planned_t == pytest.approx(2 * DT)
    sch.next_action(DT, st)
    assert sch.last_served == 1                       # earliest deadline first
    sch.next_action(2 * DT, st)
    assert sch.last_served == 2


def test_track_outside_coverage_is_rejected():
    sch, st = setup()
    [ans] = sch.submit(0.0, [req(1, 2.0, pos=(-6000.0, 0.0, 800.0))], st)   # behind the array face
    assert ans.response == Response.REJECTED and ans.reason == "out_of_coverage"


def test_request_without_track_state_and_offline_radar_are_rejected():
    sch, st = setup()
    assert sch.submit(0.0, [Request(9, deadline_s=2.0)], st)[0].reason == "no_track_state"
    st.online = False
    assert sch.submit(0.0, [req(1, 2.0)], st)[0].reason == "offline"


def test_queue_is_limited_by_tracking_channels():
    sch, st = setup()
    answers = sch.submit(0.0, [req(k, 10.0) for k in range(1, 5)], st)
    assert [a.response for a in answers[:3]] == [Response.ACCEPTED, Response.DELAYED, Response.DELAYED]
    assert answers[3].response == Response.REJECTED and answers[3].reason == "no_free_channel"
    assert len(sch.queue) == P.c_max and sch.channels_free(0.0) == 0


def test_request_that_cannot_meet_its_deadline_is_rejected():
    sch, st = setup()
    sch.submit(0.0, [req(1, 0.5)], st)
    [ans] = sch.submit(0.0, [req(2, 0.5)], st)       # only one dwell per step
    assert ans.response == Response.REJECTED and ans.reason == "deadline"


def test_low_energy_gives_partial_service_with_interleaved_dwell():
    e = (cost(Mode.TRACK) + cost(Mode.INTERLEAVED)) / 2          # enough for the short dwell only
    sch, st = setup(energy_j=e)
    assert not dwell_affordable(P, st, Mode.TRACK) and dwell_affordable(P, st, Mode.INTERLEAVED)
    [ans] = sch.submit(0.0, [req(1, 2.0)], st)
    assert ans.response == Response.PARTIAL
    act, _ = sch.next_action(DT, st)
    assert act.mode == Mode.INTERLEAVED


def test_no_energy_for_any_dwell_is_rejected():
    sch, st = setup(energy_j=0.5 * cost(Mode.INTERLEAVED))
    [ans] = sch.submit(0.0, [req(1, 2.0)], st)
    assert ans.response == Response.REJECTED and ans.reason == "resources"


def test_hot_radar_rejects_or_shortens():
    sch, st = setup(heat_k=P.h_max_k - 1e-3)
    [ans] = sch.submit(0.0, [req(1, 2.0)], st)
    assert ans.response == Response.REJECTED and ans.reason == "resources"


# ---------------------------------------------------------------- the request's own snapshot
def test_beam_points_at_the_snapshot_predicted_to_the_serving_time():
    """The radar points where the centre's estimate (sent with the request) says the
    target is at the dwell time -- not at any later centre estimate."""
    sch, st = setup()
    sent = track(1, vel=(-300.0, 200.0, 0.0))
    sch.submit(0.0, [Request.for_track(sent, 0.0, deadline_s=3.0)], st)
    sent.x[:3] += 5000.0                              # the centre's track moves on: the radar must not see it
    act, _ = sch.next_action(DT, st)
    x = np.array([*POS[1], -300.0, 200.0, 0.0])
    x[:3] += x[3:] * DT                               # CV prediction of the snapshot to the dwell time
    _, az, el, _ = geo.measure(x[:3], x[3:], P.pos, P.heading)
    assert act.beam == pytest.approx((az, el))


def test_snapshot_leaving_coverage_is_skipped_and_expires_by_deadline():
    sch, st = setup()
    # at 58.5 deg azimuth when sent, past the 60 deg face edge by the dwell time
    sch.submit(0.0, [req(1, 3.0, pos=(3000.0, 4900.0, 800.0), vel=(0.0, 600.0, 0.0))], st)
    assert sch.next_action(DT, st)[0].mode == Mode.SEARCH    # predicted outside: not served
    for k in range(2, 9):
        sch.next_action(k * DT, st)
    assert sch.counts["served"] == 0 and sch.counts["expired"] == 1 and sch.queue == []


def test_radar_does_not_learn_about_deleted_tracks():
    """A queued request is served even if the centre has deleted the track since: the
    radar only knows the request.  It leaves the queue by service or deadline."""
    sch, st = setup()
    sch.submit(0.0, [req(1, 3.0), req(2, 3.0)], st)  # the centre then deletes track 2
    sch.next_action(DT, st)
    sch.next_action(2 * DT, st)
    assert sch.counts["served"] == 2 and sch.counts["expired"] == 0
    sch.submit(1.0, [req(1, 1.5, t=1.0)], st)
    sch.next_action(2.0, st)                          # the radar's next step comes after the deadline
    assert sch.counts["expired"] == 1 and sch.queue == []


def test_new_request_for_same_track_replaces_the_old_one():
    sch, st = setup()
    sch.submit(0.0, [req(1, 5.0, priority=1.0)], st)
    sch.submit(0.0, [req(1, 2.0, priority=3.0)], st)
    assert len(sch.queue) == 1 and sch.queue[0].req.priority == 3.0


# ---------------------------------------------------------------- tracking channels
def test_served_tracks_hold_their_channel_for_the_hold_time():
    sch, st = setup()
    for k in (1, 2, 3):                               # serve three tracks: all c_max channels held
        sch.submit((k - 1) * DT, [req(k, 10.0, t=(k - 1) * DT)], st)
        sch.next_action(k * DT, st)
    assert sch.counts["served"] == 3 and sch.queue == [] and sch.channels_free(3 * DT) == 0
    [ans] = sch.submit(3 * DT, [req(4, 10.0, t=3 * DT)], st)
    assert ans.response == Response.REJECTED and ans.reason == "no_free_channel"
    [again] = sch.submit(3 * DT, [req(1, 10.0, t=3 * DT)], st)     # a held track can be revisited
    assert again.response != Response.REJECTED
    t_free = DT + CHANNEL_HOLD_S                       # track 2's dwell (at 2 DT) still holds; track 1 renewed
    assert sch.channels_free(t_free + 2 * DT) >= 1


def test_reserved_search_steps_keep_surveying():
    sch, st = setup(search_period=3)
    sch.submit(0.0, [req(k, 10.0) for k in (1, 2, 3)], st)
    modes = [sch.next_action(k * DT, st)[0].mode for k in range(1, 5)]
    assert modes == [Mode.TRACK, Mode.TRACK, Mode.SEARCH, Mode.TRACK]


def test_planned_time_accounts_for_search_steps():
    sch, st = setup(search_period=3)
    answers = sch.submit(0.0, [req(k, 10.0 + k) for k in (1, 2, 3)], st)
    assert [a.planned_t for a in answers] == pytest.approx([0.5, 1.0, 2.0])     # step 3 is a search step


def test_idle_search_and_rest():
    sch, st = setup()
    assert sch.next_action(DT, st)[0].mode == Mode.SEARCH
    st.energy_j = 0.05 * P.e_max_j
    assert sch.next_action(2 * DT, st)[0].mode == Mode.IDLE


# ---------------------------------------------------------------- environment
def _env(**over):
    from src.core.env import RadarNetEnv
    from src.core.scenario import load_scenario
    sc = load_scenario("nominal")
    sc["terrain"] = {"source": "procedural"}
    sc["duration_s"] = 30
    sc.update(over)
    env = RadarNetEnv(sc)
    env.reset(seed=0)
    return env


def _warm_up(env, steps=8):
    for _ in range(steps):                            # let the tracker build some tracks
        env.step({a: 1 for a in env.agents})
    return [tr for tr in env.tracker.tracks]


def _coverable_pair(env):
    from src.core.scheduler import _coverable
    return next((i, tr) for tr in env.tracker.tracks for i in range(env.n_radars)
                if _coverable(env.radar_params[i], tr))


def test_environment_task_manager_interface():
    from src.models.baselines.policies import make_policy
    env = _env()
    pol = make_policy("task_greedy")
    n_answers = 0
    while env.agents:
        env.step_requests(pol.requests(env))
        for i, answers in env.last_answers.items():
            n_answers += len(answers)
            served = env.schedulers[i].last_served
            mode = env.radar_states[i].mode
            # the centre never sets modes: a radar dwells on a track only when its scheduler served one
            assert (mode in (Mode.TRACK, Mode.INTERLEAVED)) == (served is not None) or mode == Mode.IDLE
    s = env.scheduler_summary()
    assert n_answers > 0 and s["requests_per_step"] > 0
    rates = [s[k] for k in ("request_accept_rate", "request_delay_rate", "request_partial_rate",
                            "request_reject_rate")]
    assert sum(rates) == pytest.approx(1.0) and all(0 <= r <= 1 for r in rates)
    assert env.control_stats == {"requests_lost": 0, "answers_lost": 0,       # nominal: lossless link
                                 "requests_to_silent_radar": 0}


def test_task_manager_episode_reports_request_metrics():
    from src.core.evaluation import METRIC_INFO
    from src.core.scenario import load_scenario
    from src.services.simulation_service import run_episode
    sc = load_scenario("nominal")
    sc["terrain"] = {"source": "procedural"}
    sc["duration_s"] = 30
    _, s = run_episode(sc, "task_greedy", seed=0, classifier=None, record=False)
    assert 0 <= s["request_reject_rate"] <= 1 and s["coverage_in_range"] > 0
    for k in s:
        assert k in METRIC_INFO, k


def test_lost_link_drops_requests_and_answers():
    env = _env()
    _warm_up(env)                                     # tracks form while the link works
    i, tr = _coverable_pair(env)
    env.sc["stress"]["comm_drop_prob"] = 1.0          # then the link is lost
    env.step_requests({i: [Request.for_track(tr, env.t, deadline_s=env.t + 2.0)]})
    assert env.control_stats["requests_lost"] == 1 and env.step_answers[i] == []
    assert env.schedulers[i].counts["accepted"] + env.schedulers[i].counts["delayed"] == 0


def test_control_link_has_its_own_random_stream():
    """Report losses draw the same numbers whether or not requests are sent."""
    def lost_reports(send):
        env = _env(stress={"comm_drop_prob": 0.3})
        env.reset(seed=3)
        lost = []
        for _ in range(20):
            pair = next(((i, tr) for tr in env.tracker.tracks for i in range(env.n_radars)), None) if send else None
            env.step_requests({pair[0]: [Request.for_track(pair[1], env.t, deadline_s=env.t + 2.0)]} if pair else {})
            lost.append(env.rng_comm[0].bit_generator.state["state"]["state"])
        return lost
    a, b = lost_reports(False), lost_reports(True)
    assert a == b


def test_offline_radar_and_low_energy_in_the_environment():
    env = _env()
    _warm_up(env)
    i, tr = _coverable_pair(env)
    st = env.radar_states[i]
    st.energy_j = (cost(Mode.TRACK) + cost(Mode.INTERLEAVED)) / 2 * env.radar_params[i].e_max_j / P.e_max_j
    if dwell_affordable(env.radar_params[i], st, Mode.TRACK):          # other radar parameters: scale down
        st.energy_j = 0.0
    env.step_requests({i: [Request.for_track(tr, env.t, deadline_s=env.t + 2.0)]})
    assert env.step_answers[i][0].response in (Response.PARTIAL, Response.REJECTED)
    st.online = False                                  # a failed radar neither receives nor answers
    env.step_requests({i: [Request.for_track(tr, env.t, deadline_s=env.t + 2.0)]})
    assert env.step_answers[i] == [] and env.control_stats["requests_to_silent_radar"] == 1


def test_direct_track_actions_hold_channels():
    """MARL path (no requests): a radar's own TRACK actions hold its tracking channels too."""
    env = _env()
    _warm_up(env)
    k = next(k for k, tr in enumerate(env.slots) if tr is not None)
    free0 = env.radar_states[0].channels_free
    env.step({a: (2 + k if j == 0 else 1) for j, a in enumerate(env.agents)})
    if env.radar_states[0].mode in (Mode.TRACK, Mode.INTERLEAVED):
        assert env.radar_states[0].channels_free == env.schedulers[0].channels_free(env.t) < env.radar_params[0].c_max
        assert env.radar_states[0].channels_free <= free0
