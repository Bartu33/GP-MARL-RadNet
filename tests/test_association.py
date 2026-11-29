"""Association table (radar, local track) -> system track, built only from delivered
reports tagged by the radars, and its use in track-update requests."""
from types import SimpleNamespace

import numpy as np
import pytest

from src.core import geometry as geo
from src.core.association import AssociationTable
from src.core.radar import RadarParams, RadarState
from src.core.scheduler import LocalScheduler, Request, aim_state


# ---------------------------------------------------------------- the table
def test_first_evidence_creates_a_link_and_more_evidence_strengthens_it():
    a = AssociationTable()
    a.observe(0, 7, 3, 1.0)
    a.observe(0, 7, 3, 1.5)
    assert a.fused_of(0, 7) == 3 and a.local_of(0, 3) == 7
    [row] = a.rows()
    assert row["count"] == 2 and row["first_t"] == 1.0 and row["last_t"] == 1.5


def test_a_single_contrary_report_does_not_switch_the_link():
    a = AssociationTable(switch_evidence=2)
    for t in (0.0, 0.5, 1.0):
        a.observe(0, 7, 3, t)
    a.observe(0, 7, 4, 1.5)                    # e.g. a crossing target took one report
    assert a.fused_of(0, 7) == 3
    a.observe(0, 7, 3, 2.0)                    # back on the old track: the candidate is forgotten
    a.observe(0, 7, 4, 2.5)
    assert a.fused_of(0, 7) == 3 and a.stats["switches"] == 0


def test_consecutive_contrary_evidence_switches_the_link():
    a = AssociationTable(switch_evidence=2)
    a.observe(0, 7, 3, 0.0)
    a.observe(0, 7, 4, 0.5)
    a.observe(0, 7, 4, 1.0)
    assert a.fused_of(0, 7) == 4 and a.local_of(0, 3) is None and a.stats["switches"] == 1
    assert a.rows()[0]["count"] == 2


def test_one_local_track_per_radar_and_system_track():
    a = AssociationTable()
    a.observe(0, 7, 3, 0.0)
    a.observe(0, 8, 3, 0.5)                    # the radar started a second local track on the same target
    assert a.local_of(0, 3) == 8 and a.fused_of(0, 7) is None and a.stats["conflicts"] == 1
    a.observe(1, 2, 3, 0.5)                    # another radar may link its own track to it
    assert a.local_of(1, 3) == 2 and a.local_of(0, 3) == 8


def test_stale_and_orphaned_links_are_dropped():
    a = AssociationTable(stale_s=15.0)
    a.observe(0, 7, 3, 0.0)
    a.observe(1, 2, 5, 10.0)
    a.prune(14.0, fused_ids={3, 5})
    assert len(a.links) == 2
    a.prune(15.5, fused_ids={3, 5})            # no evidence for radar 0's track for 15.5 s
    assert a.fused_of(0, 7) is None and a.fused_of(1, 2) == 5 and a.stats["dropped_stale"] == 1
    a.prune(16.0, fused_ids={3})               # system track 5 deleted
    assert a.links == {}


def test_invalid_switch_evidence():
    with pytest.raises(ValueError):
        AssociationTable(switch_evidence=0)


# ---------------------------------------------------------------- in the environment
def _env(**stress):
    from src.core.env import RadarNetEnv
    from src.core.scenario import load_scenario
    sc = load_scenario("nominal")
    sc["terrain"] = {"source": "procedural"}
    sc["duration_s"] = 20
    sc["stress"].update(stress)
    env = RadarNetEnv(sc, local_tracks=True)
    env.reset(seed=0)
    return env


def test_reports_are_tagged_with_the_radars_local_track():
    env = _env()
    tagged = 0
    for _ in range(10):
        env.step({a: 1 for a in env.agents})
        for d in env._last_reports:                    # every delivered report carries the tag
            lid = d["local_track_id"]
            if lid is not None:
                tagged += 1
                assert 1 <= lid < env.local_trackers[d["radar"]]._next_id   # a number this radar issued
    assert tagged > 0


def test_table_is_built_only_from_delivered_tagged_reports():
    env = _env()
    seen = set()
    while env.agents:
        before = {(r["radar"], r["local_id"]): r["count"] for r in env.assoc.rows()}
        env.step({a: 1 for a in env.agents})
        delivered = {(d["radar"], d["local_track_id"]) for d in env._last_reports
                     if d.get("local_track_id") is not None}
        for row in env.assoc.rows():
            key = (row["radar"], row["local_id"])
            if row["count"] > before.get(key, 0) and row["last_t"] == env.t:
                assert key in delivered                # new evidence only from a delivered report
            seen.add(key)
    assert seen
    fused = {tr.id: tr for tr in env.tracker.tracks}
    for row in env.assoc.rows():                       # the radar really fed that system track
        assert row["radar"] in fused[row["fused_id"]].updated_by
    # one-to-one per radar
    pairs = [(r["radar"], r["fused_id"]) for r in env.assoc.rows()]
    assert len(pairs) == len(set(pairs))


def test_lost_reports_give_no_evidence():
    env = _env(comm_drop_prob=1.0)
    while env.agents:
        env.step({a: 1 for a in env.agents})
    assert any(lt.tracks for lt in env.local_trackers)  # the radars do track locally
    assert env.assoc.links == {} and env.assoc.stats["observations"] == 0


def test_links_age_out_when_the_link_goes_down():
    env = _env()
    for _ in range(16):
        env.step({a: 1 for a in env.agents})
    assert env.assoc.links
    env.sc["stress"]["comm_drop_prob"] = 1.0
    for _ in range(int(env.assoc.stale_s / env.dt) + 2):
        if not env.agents:
            break
        env.step({a: 1 for a in env.agents})
    stale = [r for r in env.assoc.rows() if env.t - r["last_t"] > env.assoc.stale_s]
    assert stale == []


def test_requests_carry_the_radars_local_track_number(monkeypatch):
    env = _env()
    for _ in range(16):
        env.step({a: 1 for a in env.agents})
    from src.core.dispatch import Decision
    tracks = {t.id: t for t in env.tracker.tracks}
    radar, lid = next((r, l) for (r, l), link in env.assoc.links.items()
                      if env.dispatcher.can_request(r, tracks[link.fused_id]))
    fid = env.assoc.fused_of(radar, lid)
    sch, received = env.schedulers[radar], []
    real = sch.submit

    def spy(t, reqs, st, local=None):
        received.extend(reqs)
        return real(t, reqs, st, local)

    monkeypatch.setattr(sch, "submit", spy)
    # the dispatcher (centre) fills in the radar's own local track number from the table
    env.step_requests(env.dispatcher.build([Decision(radar, fid, deadline_s=env.t + 5.0)]))
    [req] = received
    assert req.track_id == fid and req.local_track_id == lid
    # step_requests only carries messages: it does not add a local number by itself
    received.clear()
    env.step_requests({radar: [Request.for_track(tracks[fid], env.t, deadline_s=env.t + 5.0)]})
    [plain] = received
    assert plain.local_track_id is None


# ---------------------------------------------------------------- aiming at the radar
P = RadarParams(position=(0.0, 0.0, 10.0), heading_deg=0.0, fov_az_deg=60.0)


def _snapshot(t=0.0):
    tr = SimpleNamespace(id=5, x=np.array([6000.0, 500.0, 800.0, -50.0, 0.0, 0.0]))
    return Request.for_track(tr, t, deadline_s=t + 3.0)


def test_fresher_local_track_is_used_to_aim():
    req = _snapshot(t=0.0)
    req.local_track_id = 9
    local_x = np.array([6100.0, 900.0, 820.0, -60.0, 20.0, 0.0])
    lt = SimpleNamespace(id=9, x=local_x, last_update_t=0.5)        # updated after the snapshot
    x, source = aim_state(req, 1.0, ({9: lt}, 0.5))
    assert source == "local" and x[:3] == pytest.approx(local_x[:3] + local_x[3:] * 0.5)


def test_older_or_missing_local_track_falls_back_to_the_snapshot():
    req = _snapshot(t=1.0)
    req.local_track_id = 9
    old = SimpleNamespace(id=9, x=np.zeros(6), last_update_t=0.5)   # older than the snapshot
    assert aim_state(req, 1.5, ({9: old}, 1.0))[1] == "snapshot"
    assert aim_state(req, 1.5, ({}, 1.0))[1] == "snapshot"
    assert aim_state(req, 1.5, None)[1] == "snapshot"
    req.local_track_id = None
    assert aim_state(req, 1.5, ({9: old}, 1.0))[1] == "snapshot"


def test_scheduler_serves_with_the_local_track_and_counts_it():
    sch, st = LocalScheduler(P, 0.5, search_period=0), RadarState.initial(P)
    req = _snapshot(t=0.0)
    req.local_track_id = 9
    local_x = np.array([6100.0, 900.0, 820.0, -60.0, 20.0, 0.0])
    local = ({9: SimpleNamespace(id=9, x=local_x, last_update_t=0.2)}, 0.2)
    sch.submit(0.0, [req], st, local=local)
    act, _ = sch.next_action(0.5, st, local=local)
    x = local_x[:3] + local_x[3:] * 0.3
    _, az, el, _ = geo.measure(x, local_x[3:], P.pos, P.heading)
    assert act.beam == pytest.approx((az, el))
    assert sch.counts["aimed_local"] == 1 and sch.counts["aimed_snapshot"] == 0


def test_local_track_is_fresher_than_a_stale_centre_track():
    """The centre's track was last updated at 0.5 s (e.g. the radar's later report was lost);
    the request is sent at 1.0 s, the radar's own track was updated at 0.8 s: aim locally."""
    centre = SimpleNamespace(id=5, x=np.array([6000.0, 500.0, 800.0, -50.0, 0.0, 0.0]), last_update_t=0.5)
    req = Request.for_track(centre, 1.0, deadline_s=3.0)
    req.local_track_id = 9
    assert req.t_update == 0.5
    lt = SimpleNamespace(id=9, x=np.array([6050.0, 520.0, 800.0, -50.0, 0.0, 0.0]), last_update_t=0.8)
    assert aim_state(req, 1.5, ({9: lt}, 1.0))[1] == "local"
    lt.last_update_t = 0.5                    # no newer evidence than the centre's
    assert aim_state(req, 1.5, ({9: lt}, 1.0))[1] == "snapshot"
