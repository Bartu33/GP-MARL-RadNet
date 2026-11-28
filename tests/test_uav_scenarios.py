"""UAV scenario planner: solo missions, leader-follower formations and swarms inside the UAV envelopes."""
import numpy as np
import pytest

from src.core.env import RadarNetEnv, _cached_terrain
from src.core.scenario import validate_scenario
from src.core.target_classes import TARGET_CLASSES, variant_spec
from src.services import uav_scenario_service as U
from src.services.class_dataset_service import propagate

RECIPE = {"episodes": 4, "master_seed": 31, "duration_s": [40.0, 60.0]}


@pytest.fixture(scope="module")
def plan():
    return U.plan_uav_episodes(RECIPE)


@pytest.fixture(scope="module")
def terrain():
    r = U.resolve_recipe({})
    spec = U._terrain_spec("rolling_hills", np.random.default_rng(3), r, 5)
    return _cached_terrain({"site": r["site"], "terrain": spec, "seed": 5})


def test_recipe_checks():
    with pytest.raises(ValueError):
        U.resolve_recipe({"swarm": {"behaviours": ["dogfight"]}})
    with pytest.raises(ValueError):
        U.resolve_recipe({"missions": {"multirotor": ["racetrack"]}})
    with pytest.raises(ValueError):
        U.resolve_recipe({"max_targets": 9, "max_track_slots": 8})
    with pytest.raises(ValueError):
        U.resolve_recipe({"dt": 0.3})


def test_diving_uav_is_a_uav_variant():
    assert "diving_uav" in TARGET_CLASSES["uav"]["variants"]
    spec = variant_spec("uav", "diving_uav")
    assert spec.max_climb_rate_mps > variant_spec("uav", "fixed_wing").max_climb_rate_mps   # terminal dive


def test_plan_is_uav_only_and_inside_the_envelopes(plan):
    assert plan["split_counts"]["train"] >= 1
    for e in plan["episodes"]:
        sc = e["resolved_scenario"]
        terrain = _cached_terrain(sc)
        assert set(e["target_classes"]) == {"uav"} and set(e["class_labels"]) == {0}
        assert len(sc["targets"]) <= sc["max_track_slots"]
        trajectories = []
        for t in sc["targets"]:
            assert abs(sum(s["duration_s"] for s in t["motion"]["segments"]) - sc["duration_s"]) < 1e-6
            spec = variant_spec("uav", t["variant"])
            P, V = propagate(t["position"], t["velocity"], t["motion"], sc["duration_s"])
            assert U.envelope_reason(spec, P, V, terrain, sc["dt"]) is None
            trajectories.append(P)
        assert U._separation_reason(trajectories, 4.0) is None
        assert sum(g["size"] for g in e["uav_groups"]) == len(sc["targets"]) == len(e["target_roles"])
        assert all(f >= 0.3 for f in e["planned_visible_fraction"])


@pytest.mark.parametrize("variant", U.VARIANTS)
def test_every_solo_mission_flies(variant, terrain):
    r = U.resolve_recipe({})
    rng = np.random.default_rng(1)
    for mission in U.MISSIONS[variant]:
        targets, info, meta = U.plan_group({"group_type": "solo", "variant": variant, "size": 1, "mission": mission},
                                           rng, terrain, (0.0, 0.0), r, 60.0, 0.5, 15)
        assert len(targets) == 1 and meta["mission"] == mission and info[0]["maneuvers"]


def test_leader_follower_keeps_formation(terrain):
    r = U.resolve_recipe({"formation": {"change_probability": 0.0}})
    targets, info, meta = U.plan_group({"group_type": "leader_follower", "variant": "fixed_wing", "size": 3,
                                        "mission": "orbit_loiter", "formation": "trail"},
                                       np.random.default_rng(2), terrain, (0.0, 0.0), r, 60.0, 0.5, 15)
    lead = info[0]["trajectory"]
    for k, follower in enumerate(info[1:], start=1):
        d = np.linalg.norm(follower["trajectory"] - lead, axis=1)
        # trail slot k is k * spacing behind the leader: the follower holds it within a third of the spacing
        assert np.median(np.abs(d - k * meta["spacing_m"])) < meta["spacing_m"] / 3
        assert follower["maneuvers"] == ["formation:trail"]


@pytest.mark.parametrize("variant,behaviour", [("multirotor", "flock_transit"), ("fixed_wing", "flock_loiter"),
                                               ("multirotor", "split"), ("fixed_wing", "encircle"),
                                               ("diving_uav", "converging_descent")])
def test_swarm_behaviours(variant, behaviour, terrain):
    r = U.resolve_recipe({})
    targets, info, meta = U.plan_group({"group_type": "swarm", "variant": variant, "size": 4, "behaviour": behaviour},
                                       np.random.default_rng(4), terrain, (0.0, 0.0), r, 60.0, 0.5, 20)
    assert len(targets) == 4 and meta["behaviour"] == behaviour
    if behaviour == "converging_descent":
        assert any("terminal_dive" in p for i in info for p in i["maneuvers"])
    if behaviour == "encircle":
        end = np.array([i["trajectory"][-1, :2] for i in info])
        ang = np.sort(np.arctan2(end[:, 1], end[:, 0]))
        gaps = np.diff(np.r_[ang, ang[0] + 2 * np.pi])
        assert gaps.min() > 0.4 * (2 * np.pi / 4)               # phase-spaced around the ring


def test_simulator_replays_the_planned_flight(plan):
    sc = plan["episodes"][0]["resolved_scenario"]
    env = RadarNetEnv(validate_scenario(sc), seed=1)
    env.reset(seed=1)
    for _ in range(10):
        env.step({a: 1 for a in env.agents})
    for s, t in zip(env.targets, sc["targets"]):
        P, _ = propagate(t["position"], t["velocity"], t["motion"], 10 * sc["dt"])
        assert np.allclose(s.p, P[-1], atol=0.05)
