"""UAV episodes: solo missions, leader-follower formations and leaderless swarms.

Every target of these episodes is a ``uav`` (label 0) of one of the variants in
``src/core/target_classes.py`` -- ``multirotor``, ``fixed_wing`` or
``diving_uav`` -- and flies the way real UAVs of that kind are flown:

* **Autopilot** (:class:`_Airframe`).  Fixed-wing airframes (fixed_wing,
  diving_uav) are flown with the classic cascaded loops of small-UAV
  autopilots (course-hold through a bank-limited coordinated turn with a finite
  roll rate, airspeed-hold, altitude-hold with a climb-rate / flight-path-angle
  limit; Beard & McLain, *Small Unmanned Aircraft*, 2012, ch. 6).  Multirotors
  are flown with a velocity controller (horizontal acceleration and tilt limits,
  trapezoidal braking into waypoints, separate climb / descent limits, gust-driven
  hover wander).  Both terrain-follow with a look-ahead clearance.  The autopilot
  emits 0.25 s CA pieces, so the simulator replays the planned flight exactly.
* **Missions** (what one UAV, a leader or a swarm is tasked with):

  ==================  =========================================================
  multirotor          waypoint_hover (fly to waypoints, brake, hover, go on),
                      poi_orbit (orbit a point of interest, 30-200 m),
                      grid_survey (lawnmower lines, stop-and-turn corners),
                      hover_stare (hold position, ISR stare, re-position)
  fixed_wing          waypoint_transit (patrol polygon, fly-by waypoints),
                      orbit_loiter (circular ISR orbit), racetrack (two legs +
                      180 deg turns), lawnmower_survey (boustrophedon, then orbit)
  diving_uav  waypoint_transit, orbit_loiter, loiter_descent (ingress,
                      loiter, attack run, terminal dive)
  ==================  =========================================================

  Paths are followed with vector-field guidance (Nelson et al., *Vector field
  path following for miniature air vehicles*, IEEE T-RO 2007): straight lines
  and orbits, the same primitives ArduPilot / PX4 missions are built from.
* **Groups**:

  - ``solo`` -- one UAV on its own mission;
  - ``leader_follower`` -- a leader flies the mission, followers hold slots of a
    formation (``v``, ``echelon``, ``line_abreast``, ``trail``, ``diamond``) in the
    leader's course frame with a slot-tracking law (v = v_L + K e, saturated) and
    pairwise collision avoidance; optional formation change mid-episode; a
    loitering-munition formation breaks up into individual attack runs;
  - ``swarm`` -- leaderless flocking (Reynolds 1987 separation / alignment /
    cohesion with a migration term, as in Vasarhelyi et al., *Optimized flocking
    of autonomous drones in confined environments*, Science Robotics 2018);
    behaviours ``flock_transit``, ``flock_loiter`` (milling orbit with altitude
    layers), ``split`` (the swarm splits into two sub-swarms with different
    tasks), ``encircle`` (ring around a point: hover slots for multirotors,
    phase-spaced orbits for fixed-wing), ``converging_descent`` (loitering
    munitions loiter, then attack with staggered dives).

Each group is simulated from its launch state for a pre-roll (formation settles,
swarm organises) and the episode is the window after it; a strike episode ends
when the first munition reaches its terminal height.  Every member is then
propagated with the simulator's motion model and checked against its variant
envelope (speed, |v_z|, AGL band, lateral acceleration and turn rate on the dt
grid, terrain grid) and against a minimum separation from every other UAV.
Radars are placed with ``plan_radars`` (range / FOV / search elevation / terrain
line of sight for a minimum share of the episode).  Plans use the planner schema
(recipe version 2) and are written by ``synthetic_dataset_service.generate_dataset``.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from fractions import Fraction
import math

import numpy as np

from src.core.env import _cached_terrain
from src.core.scenario import scenario_snapshot, validate_scenario
from src.core.target_classes import G, RCS_ASPECTS, TARGET_CLASSES, variant_spec
from src.services.class_dataset_service import (
    CHECK_STEP_S, GRID_MARGIN_M, RECIPE_VERSION, _balanced_pick, _cycle_counts, check_trajectory, plan_radars,
    propagate,
)
from src.services.missile_dive_service import rolling_hills
from src.services.scenario_planner import SPLITS, _digest, _json_value, _physical_numbers, terrain_group_id

CLASS = "uav"
PIECE_S = 0.25                         # autopilot update: one CA segment per piece
VARIANTS = ("multirotor", "fixed_wing", "diving_uav")
MISSIONS = {
    "multirotor": ("waypoint_hover", "poi_orbit", "grid_survey", "hover_stare"),
    "fixed_wing": ("waypoint_transit", "orbit_loiter", "racetrack", "lawnmower_survey"),
    "diving_uav": ("waypoint_transit", "orbit_loiter", "loiter_descent"),
}
GROUP_TYPES = ("solo", "leader_follower", "swarm")
FORMATIONS = ("v", "echelon", "line_abreast", "trail", "diamond")
SWARM_BEHAVIOURS = ("flock_transit", "flock_loiter", "split", "encircle", "converging_descent")
STRIKE_ONLY = {"loiter_descent": "diving_uav", "converging_descent": "diving_uav"}
TERRAIN_KINDS = ("rolling_hills", "valley")

# Autopilot constants per variant (generic small-UAV figures, inside the class envelope).
AUTOPILOT = {
    "multirotor": {"tau_v": 0.8, "tau_z": 0.6, "climb_mps": 6.0, "descent_mps": 4.0, "az_max": 2.5,
                   "turn_use": 0.7, "look_s": 6.0, "k_z": 0.6, "speed_margin": 1.0,
                   "gust_sigma_mps": 0.35, "gust_tau_s": 4.0},
    "fixed_wing": {"tau_v": 3.0, "tau_z": 1.5, "climb_mps": 4.0, "descent_mps": 4.0, "az_max": 1.2,
                   "turn_use": 0.85, "k_chi": 0.9, "roll_time_s": 1.5, "max_fpa_deg": 12.0, "look_s": 25.0,
                   "k_z": 0.12, "speed_margin": 3.0, "gust_sigma_mps": 0.6, "gust_tau_s": 6.0},
    "diving_uav": {"tau_v": 2.5, "tau_z": 1.0, "climb_mps": 4.5, "descent_mps": 52.0, "az_max": 6.0,
                           "turn_use": 0.85, "k_chi": 1.0, "roll_time_s": 1.0, "max_fpa_deg": 50.0,
                           "look_s": 25.0, "k_z": 0.12, "speed_margin": 3.0, "gust_sigma_mps": 0.6,
                           "gust_tau_s": 6.0},
}
# Formation spacing / step-down and swarm interaction radii per variant (m, m/s).
GEOMETRY = {
    "multirotor": {"spacing_m": (8.0, 25.0), "step_m": (0.0, 3.0), "k_slot": 0.6, "slot_corr_mps": 5.0,
                   "r_sep_m": 12.0, "v_sep_mps": 3.0, "r_nb_m": 70.0, "c_ali": 0.3, "c_coh": 0.05,
                   "coh_max_mps": 3.0, "layer_m": (2.0, 6.0), "min_sep_m": 4.0},
    "fixed_wing": {"spacing_m": (40.0, 120.0), "step_m": (8.0, 20.0), "k_slot": 0.15, "slot_corr_mps": 7.0,
                   "r_sep_m": 70.0, "v_sep_mps": 6.0, "r_nb_m": 450.0, "c_ali": 0.2, "c_coh": 0.01,
                   "coh_max_mps": 5.0, "layer_m": (15.0, 30.0), "min_sep_m": 15.0},
    "diving_uav": {"spacing_m": (50.0, 150.0), "step_m": (8.0, 20.0), "k_slot": 0.15,
                           "slot_corr_mps": 7.0, "r_sep_m": 70.0, "v_sep_mps": 6.0, "r_nb_m": 450.0,
                           "c_ali": 0.2, "c_coh": 0.01, "coh_max_mps": 5.0, "layer_m": (15.0, 30.0),
                           "min_sep_m": 15.0},
}
CHI_INF = math.radians(60.0)           # vector-field approach angle to a straight path
K_ORBIT = 2.0                          # vector-field orbit gain

DEFAULT_RECIPE = {
    "recipe_version": RECIPE_VERSION,
    "dataset_name": "uav_groups_v1",
    "master_seed": 20261201,
    "episodes": 20,
    "duration_s": [60.0, 120.0],       # episode window, drawn on the dt grid
    "dt": 0.5,
    "max_track_slots": 8,
    "max_targets": 8,                  # UAVs per episode over all groups
    "area_radius_m": 7000.0,
    "site": {"name": "UAV Test Range", "lat": 40.30, "lon": -111.70},
    "radar_count": [1, 3],
    "group_count": [1, 2],
    "group_types": {"solo": 1.0, "leader_follower": 1.0, "swarm": 1.0},
    "variant_weights": {"multirotor": 1.0, "fixed_wing": 1.0, "diving_uav": 0.6},
    "missions": {v: list(m) for v, m in MISSIONS.items()},
    "formation": {"size": [3, 5], "shapes": list(FORMATIONS), "change_probability": 0.4,
                  "v_half_angle_deg": [30.0, 60.0]},
    "swarm": {"size": [3, 6], "behaviours": list(SWARM_BEHAVIOURS)},
    "strike": {"terminal_agl_m": [75.0, 110.0], "dive_angle_deg": [30.0, 45.0], "dive_speed_mps": [65.0, 85.0],
               "stagger_s": [0.0, 4.0], "min_settle_s": 15.0},
    "pre_roll_s": [20.0, 50.0],        # flown before the window: formations settle, swarms organise
    "group_spread_m": 3000.0,          # mission centres within this radius of the area centre
    "min_group_separation_m": 1500.0,
    "split_ratios": {"train": 0.70, "validation": 0.15, "test": 0.15},
    "terrain": {"resolution": 256, "kinds": list(TERRAIN_KINDS),
                "hills": [10, 18], "height_m": [40.0, 300.0], "sigma_m": [800.0, 2500.0], "extent_m": 13000.0,
                "families": ["valley_linear_canyon", "valley_sinuous_pass", "mountain_chokepoint",
                             "basin_highlands", "ridge_multi_obstacle"],
                "textures": ["rocky_mountain", "green_forest_valley", "dry_canyon", "snowy_highlands",
                             "grassland_valley", "mixed_rock_vegetation"],
                "obstacle_profiles": ["clear", "sparse", "dense", "asymmetric"],
                "valley_width_m": [2800.0, 4200.0], "relief_height_m": [250.0, 600.0]},
    "radar": {
        "distance_from_centre_m": [1500.0, 5000.0],
        "min_separation_m": 2000.0,
        "mast_m": [10.0, 25.0],
        "heading_jitter_deg": 15.0,
        "defaults": {"fov_az_deg": 60.0, "search_sector_deg": 120.0, "r_max_m": 14000.0,
                     "search_bars_deg": [1.5, 5.0, 12.0, 25.0]},
    },
    "tracker": {"tentative_timeout_s": 2.0},
    "policy": "central_greedy_confirm",
    "coverage": {"min_visible_fraction": 0.3, "sample_step_s": 1.0, "max_radar_attempts": 200,
                 "max_group_attempts": 25, "max_episode_attempts": 12},
}


# ---------------------------------------------------------------------------
# recipe
# ---------------------------------------------------------------------------

def _merge(base, over):
    out = deepcopy(base)
    for key, value in (over or {}).items():
        out[key] = _merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) \
            else deepcopy(value)
    return out


def _pair(value, name, lo_min=None, integer=False):
    if not (isinstance(value, (list, tuple)) and len(value) == 2 and value[0] <= value[1]):
        raise ValueError(f"{name}: expected [lo, hi] with lo <= hi")
    if integer and not all(isinstance(x, int) for x in value):
        raise ValueError(f"{name}: expected integers")
    if lo_min is not None and value[0] < lo_min:
        raise ValueError(f"{name}: lo must be >= {lo_min}")


def resolve_recipe(recipe=None):
    r = _merge(DEFAULT_RECIPE, recipe or {})
    if r["recipe_version"] != RECIPE_VERSION:
        raise ValueError(f"recipe_version: expected {RECIPE_VERSION}")
    unknown = set(r) - set(DEFAULT_RECIPE)
    if unknown:
        raise ValueError(f"recipe: unsupported fields {sorted(unknown)}")
    if not (isinstance(r["episodes"], int) and r["episodes"] >= 1):
        raise ValueError("episodes: expected a positive integer")
    dt = float(r["dt"])
    if abs(dt / PIECE_S - round(dt / PIECE_S)) > 1e-9:
        raise ValueError(f"dt: must be a multiple of the autopilot piece {PIECE_S} s")
    _pair(r["duration_s"], "duration_s", lo_min=4 * dt)
    _pair(r["pre_roll_s"], "pre_roll_s", lo_min=0.0)
    _pair(r["radar_count"], "radar_count", lo_min=1, integer=True)
    if r["radar_count"][1] > 3:
        raise ValueError("radar_count: at most 3 radars")
    _pair(r["group_count"], "group_count", lo_min=1, integer=True)
    _pair(r["formation"]["size"], "formation.size", lo_min=2, integer=True)
    _pair(r["swarm"]["size"], "swarm.size", lo_min=3, integer=True)
    if r["group_count"][1] > r["max_targets"]:
        raise ValueError("group_count: cannot exceed max_targets")
    if r["max_targets"] > r["max_track_slots"]:
        raise ValueError("max_targets: cannot exceed max_track_slots")
    for key, allowed in (("group_types", GROUP_TYPES), ("variant_weights", VARIANTS)):
        w = r[key]
        if set(w) - set(allowed) or not any(v > 0 for v in w.values()):
            raise ValueError(f"{key}: positive weights over {list(allowed)}")
    for v, missions in r["missions"].items():
        if v not in VARIANTS or not missions or set(missions) - set(MISSIONS[v]):
            raise ValueError(f"missions.{v}: non-empty subset of {list(MISSIONS.get(v, ()))}")
    if not r["formation"]["shapes"] or set(r["formation"]["shapes"]) - set(FORMATIONS):
        raise ValueError(f"formation.shapes: non-empty subset of {list(FORMATIONS)}")
    if not r["swarm"]["behaviours"] or set(r["swarm"]["behaviours"]) - set(SWARM_BEHAVIOURS):
        raise ValueError(f"swarm.behaviours: non-empty subset of {list(SWARM_BEHAVIOURS)}")
    if not r["terrain"]["kinds"] or set(r["terrain"]["kinds"]) - set(TERRAIN_KINDS):
        raise ValueError(f"terrain.kinds: non-empty subset of {list(TERRAIN_KINDS)}")
    ratios = [Fraction(str(r["split_ratios"][s])) for s in SPLITS]
    if sum(ratios) != 1 or any(x <= 0 for x in ratios):
        raise ValueError("split_ratios: positive and summing to 1")
    return r


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _u(psi):
    return np.array([math.cos(psi), math.sin(psi)])


def _clip_norm(x, cap):
    n = float(np.linalg.norm(x))
    return x * (cap / n) if n > cap else x


def _min_turn_radius(variant, speed, bank_deg):
    """Coordinated-turn radius V^2 / (g tan phi), never tighter than the autopilot's turn-rate cap."""
    spec, ap = variant_spec(CLASS, variant), AUTOPILOT[variant]
    w_cap = ap["turn_use"] * min(spec.max_turn_rate_rad_s, 0.8 * spec.max_lateral_accel_mps2 / speed)
    return max(speed ** 2 / (G * math.tan(math.radians(bank_deg))), speed / (0.8 * w_cap))


# ---------------------------------------------------------------------------
# autopilot
# ---------------------------------------------------------------------------

class _Airframe:
    """Point-mass UAV with a variant-specific autopilot; emits CA pieces inside the envelope.

    ``step`` takes the guidance output -- desired horizontal velocity (course and
    speed for fixed-wing airframes), a commanded height above ground or a
    commanded vertical speed -- and integrates one piece exactly as the
    simulator's CA model does.
    """

    def __init__(self, variant, terrain, p, v, rng):
        self.variant, self.terrain, self.rng = variant, terrain, rng
        self.spec, self.ap = variant_spec(CLASS, variant), AUTOPILOT[variant]
        self.rotor = self.spec.can_hover
        self.p, self.v = np.asarray(p, float).copy(), np.asarray(v, float).copy()
        lo, hi = self.spec.speed_range_mps
        self.v_lo = 0.0 if self.rotor else lo + self.ap["speed_margin"]
        self.v_hi = hi - self.ap["speed_margin"]
        self.omega = 0.0                      # turn rate held by the bank angle (fixed-wing)
        self.gust = np.zeros(3)
        self.segs, self.P, self.V, self.phases = [], [self.p.copy()], [self.v.copy()], []
        self.mission = None
        self.phase = "launch"
        a_lo = max(self.spec.altitude_agl_range_m[0], 30.0)
        self.agl_floor = a_lo + (12.0 if self.rotor else 25.0)
        self.agl_ceiling = self.spec.altitude_agl_range_m[1] - (20.0 if self.rotor else 60.0)

    def ground(self, xy=None):
        xy = self.p[:2] if xy is None else xy
        return float(self.terrain.height(xy[0], xy[1]))

    def agl(self):
        return float(self.p[2]) - self.ground()

    def ground_ahead(self):
        vh = self.v[:2]
        t = np.linspace(0.0, self.ap["look_s"], 7)
        pts = self.p[:2][None, :] + t[:, None] * vh[None, :]
        return float(np.max(self.terrain.height(pts[:, 0], pts[:, 1])))

    def vz_for(self, agl_cmd=None, z_cmd=None):
        """Altitude-hold: vertical speed towards the commanded height, inside the clearance band."""
        g_here, g_ahead = self.ground(), self.ground_ahead()
        if z_cmd is None:
            z_cmd = g_ahead + agl_cmd
        z_cmd = min(max(z_cmd, g_ahead + self.agl_floor), g_here + self.agl_ceiling)
        return self.ap["k_z"] * (z_cmd - float(self.p[2]))

    def step(self, vh_des, vz_des, phase, h=PIECE_S):
        ap = self.ap
        # wind gusts / turbulence: an Ornstein-Uhlenbeck disturbance on the guidance command
        tau, sig = ap["gust_tau_s"], ap["gust_sigma_mps"]
        self.gust += -self.gust * h / tau + sig * math.sqrt(2 * h / tau) * self.rng.normal(size=3) \
            * np.array([1.0, 1.0, 0.4])
        vh_des = np.asarray(vh_des, float)
        if self.rotor:
            a = self._rotor(vh_des + self.gust[:2], vz_des + self.gust[2], h)
        else:
            a = self._wing(vh_des, vz_des + self.gust[2], float(np.linalg.norm(vh_des)) + self.gust[0], h)
        piece = {"model": "CA", "acceleration_mps2": [round(float(c), 4) for c in a], "duration_s": h}
        a = np.array(piece["acceleration_mps2"])
        self.segs.append(piece)
        self.p = self.p + self.v * h + 0.5 * a * h * h
        self.v = self.v + a * h
        if self.rotor:
            self.v = np.where(np.abs(self.v) < 1e-9, 0.0, self.v)
        self.P.append(self.p.copy())
        self.V.append(self.v.copy())
        self.phases.append(phase)
        self.phase = phase

    def _vz_limits(self, s):
        ap = self.ap
        if self.rotor:
            return -ap["descent_mps"], ap["climb_mps"]
        fpa = math.sin(math.radians(ap["max_fpa_deg"])) * s
        return -min(ap["descent_mps"], fpa), min(ap["climb_mps"], fpa)

    def _rotor(self, vh_des, vz_des, h):
        spec, ap, v = self.spec, self.ap, self.v
        lo, hi = self._vz_limits(0.0)
        vz_c = float(np.clip(vz_des, lo, hi))
        a_z = float(np.clip((vz_c - v[2]) / ap["tau_z"], -ap["az_max"], ap["az_max"]))
        if not lo <= v[2] + a_z * h <= hi:
            a_z = (float(np.clip(v[2] + a_z * h, lo, hi)) - v[2]) / h
        vz_end = v[2] + a_z * h
        vh_des = _clip_norm(vh_des, math.sqrt(max(self.v_hi ** 2 - vz_end ** 2, 0.0)))
        vh = v[:2]
        nh = float(np.linalg.norm(vh))
        a_h = (vh_des - vh) / ap["tau_v"]
        if nh > 1.0:
            uh = vh / nh
            e = np.array([-uh[1], uh[0]])
            al = float(np.clip(a_h @ uh, -0.85 * spec.max_long_accel_mps2, 0.85 * spec.max_long_accel_mps2))
            at = float(a_h @ e)
            if al < 0 and nh + al * h <= 0.0:
                al, at = -nh / h, 0.0        # brake to a standstill, never reverse through zero in a piece
            n_end = max(nh + al * h, 0.0)
            cap = ap["turn_use"] * min(spec.max_turn_rate_rad_s * min(nh, n_end), 0.85 * spec.max_lateral_accel_mps2)
            at = float(np.clip(at, -cap, cap))
            a_h = al * uh + at * e
        else:
            a_h = _clip_norm(a_h, 0.85 * spec.max_long_accel_mps2)
        return np.array([a_h[0], a_h[1], a_z])

    def _wing(self, vh_des, vz_des, speed_cmd, h):
        spec, ap, v = self.spec, self.ap, self.v
        vh = v[:2]
        nh = max(float(np.linalg.norm(vh)), 1e-6)
        s = float(np.linalg.norm(v))
        uh = vh / nh
        e = np.array([-uh[1], uh[0]])
        chi = math.atan2(vh[1], vh[0])
        chi_cmd = math.atan2(vh_des[1], vh_des[0]) if np.linalg.norm(vh_des) > 1e-9 else chi
        # course loop: turn rate through the bank angle, with a roll-rate limit
        w_cap = ap["turn_use"] * min(spec.max_turn_rate_rad_s, 0.8 * spec.max_lateral_accel_mps2 / nh)
        w_target = float(np.clip(ap["k_chi"] * _wrap(chi_cmd - chi), -w_cap, w_cap))
        dw = w_cap * h / ap["roll_time_s"]
        self.omega = float(np.clip(np.clip(w_target, self.omega - dw, self.omega + dw), -w_cap, w_cap))
        # altitude loop: vertical speed inside the climb and flight-path-angle limits
        lo, hi = self._vz_limits(s)
        vz_c = float(np.clip(vz_des, lo, hi))
        a_z = float(np.clip((vz_c - v[2]) / ap["tau_z"], -ap["az_max"], ap["az_max"]))
        # airspeed loop
        s_cmd = float(np.clip(speed_cmd, self.v_lo, self.v_hi))
        a_s = float(np.clip((s_cmd - s) / ap["tau_v"], -0.8 * spec.max_long_accel_mps2,
                            0.8 * spec.max_long_accel_mps2))
        a_hs = (a_s * s - v[2] * a_z) / nh   # horizontal along-track part giving d|v|/dt = a_s
        a = np.array([a_hs * uh[0] + self.omega * nh * e[0], a_hs * uh[1] + self.omega * nh * e[1], a_z])
        # total manoeuvre (normal) acceleration inside the load limit
        u = v / s
        a_l = float(a @ u)
        a_n = a - a_l * u
        n = float(np.linalg.norm(a_n))
        if n > 0.85 * spec.max_lateral_accel_mps2:
            a = a_l * u + a_n * (0.85 * spec.max_lateral_accel_mps2 / n)
        return a


# ---------------------------------------------------------------------------
# guidance: path primitives and missions
# ---------------------------------------------------------------------------

class _Line:
    def __init__(self, a, b, lead=0.0, name="transit"):
        self.a, self.b = np.asarray(a, float), np.asarray(b, float)
        d = self.b - self.a
        self.L = float(np.linalg.norm(d))
        self.q = d / self.L
        self.chi = math.atan2(self.q[1], self.q[0])
        self.lead, self.name = lead, name

    def start(self, p):
        pass

    def course(self, p, k):
        e_y = self.q[0] * (p[1] - self.a[1]) - self.q[1] * (p[0] - self.a[0])   # > 0: left of the path
        return self.chi - CHI_INF * (2 / math.pi) * math.atan(k * e_y)

    def done(self, p):
        return float(self.q @ (p[:2] - self.a)) >= self.L - self.lead


class _Arc:
    def __init__(self, c, R, direction, sweep=None, name="orbit"):
        self.c, self.R, self.dir, self.sweep, self.name = np.asarray(c, float), float(R), float(direction), sweep, name
        self.prev, self.swept = None, 0.0

    def start(self, p):
        self.prev = math.atan2(p[1] - self.c[1], p[0] - self.c[0])
        self.swept = 0.0

    def course(self, p, k=None):
        r = p[:2] - self.c
        d = float(np.linalg.norm(r))
        g = math.atan2(r[1], r[0])
        return g + self.dir * (math.pi / 2 + math.atan(K_ORBIT * (d - self.R) / self.R))

    def done(self, p):
        g = math.atan2(p[1] - self.c[1], p[0] - self.c[0])
        if self.prev is None:
            self.prev = g
        self.swept += self.dir * _wrap(g - self.prev)
        self.prev = g
        return self.sweep is not None and self.swept >= self.sweep


class _PathMission:
    """Fixed-wing mission: a chain of line / arc primitives followed with a vector field."""

    def __init__(self, name, items, speed, agl, radius, loop=False):
        self.name, self.items, self.speed, self.agl, self.loop = name, items, float(speed), float(agl), loop
        self.k_line = 1.0 / (1.5 * radius)
        self.i = 0
        self.started = False

    @property
    def phase(self):
        return self.items[self.i].name

    def update(self, p, v, t, h):
        if not self.started:
            self.items[0].start(p)
            self.started = True
        for _ in range(len(self.items)):
            if not self.items[self.i].done(p):
                break
            if self.i + 1 < len(self.items):
                self.i += 1
            elif self.loop:
                self.i = 0
            else:
                break
            self.items[self.i].start(p)

    def command(self, p, v, t):
        chi = self.items[self.i].course(p, self.k_line)
        return self.speed * _u(chi), self.agl, None


class _WaypointMission:
    """Multirotor mission: fly to each waypoint, brake on a trapezoidal profile, hold, go on."""

    def __init__(self, name, wps, agls, holds, cruise, a_brake, loop=False, hold_name="hover",
                 move_name="transit", flyby_m=0.0):
        self.name, self.wps, self.agls, self.holds = name, [np.asarray(w, float) for w in wps], list(agls), list(holds)
        self.cruise, self.a_brake, self.loop = float(cruise), float(a_brake), loop
        self.flyby_m = float(flyby_m)         # > 0: fly-by waypoints (no braking), as a swarm in transit does
        self.hold_name, self.move_name = hold_name, move_name
        self.i, self.hold_left = 0, None

    @property
    def phase(self):
        return self.hold_name if self.hold_left is not None else self.move_name

    @property
    def agl(self):
        return self.agls[min(self.i, len(self.agls) - 1)]

    def update(self, p, v, t, h):
        wp = self.wps[min(self.i, len(self.wps) - 1)]
        d = float(np.linalg.norm(wp - p[:2]))
        if self.flyby_m > 0.0:
            if d < self.flyby_m:
                self.i = (self.i + 1) % len(self.wps) if self.loop else min(self.i + 1, len(self.wps) - 1)
            return
        if self.hold_left is None and d < 3.0 and float(np.linalg.norm(v[:2])) < 1.2:
            self.hold_left = self.holds[min(self.i, len(self.holds) - 1)]
        if self.hold_left is not None:
            self.hold_left -= h
            if self.hold_left <= 0.0:
                if self.i + 1 < len(self.wps):
                    self.i += 1
                    self.hold_left = None
                elif self.loop:
                    self.i = 0
                    self.hold_left = None
                else:
                    self.hold_left = 1e9         # mission complete: hold the last point

    def command(self, p, v, t):
        wp = self.wps[min(self.i, len(self.wps) - 1)]
        d_vec = wp - p[:2]
        d = float(np.linalg.norm(d_vec))
        if self.flyby_m > 0.0:
            return self.cruise * d_vec / max(d, 1e-6), self.agl, None
        if self.hold_left is not None or d < 0.5:
            return _clip_norm(0.6 * d_vec, 2.0), self.agl, None          # position hold
        speed = min(self.cruise, math.sqrt(2 * self.a_brake * max(d - 0.5, 0.0)), 0.9 * d + 0.3)
        return speed * d_vec / d, self.agl, None


class _PoiOrbit:
    """Multirotor orbit of a point of interest: tangential speed plus a radial correction."""

    def __init__(self, c, R, speed, direction, agl, name="poi_orbit"):
        self.c, self.R, self.speed, self.dir, self.agl, self.name = np.asarray(c, float), R, speed, direction, agl, name
        self.phase = "approach"

    def update(self, p, v, t, h):
        d = float(np.linalg.norm(p[:2] - self.c))
        self.phase = "orbit" if abs(d - self.R) < 0.25 * self.R + 5.0 else "approach"

    def command(self, p, v, t):
        r = p[:2] - self.c
        d = max(float(np.linalg.norm(r)), 1e-6)
        rh = r / d
        tang = self.dir * np.array([-rh[1], rh[0]])
        radial = float(np.clip(0.3 * (self.R - d), -self.speed * 1.5, self.speed * 1.5))
        return _clip_norm(self.speed * tang + radial * rh, max(self.speed * 1.5, 4.0)), self.agl, None


class _StrikeMission:
    """Loitering munition: ingress and loiter orbit, then an attack run and a terminal dive.

    The dive starts when the line of sight to the aim point is ``dive_angle``
    below the horizon; the dive is flown as a pursuit with the commanded flight-path
    angle a little steeper than the line of sight.
    """

    def __init__(self, terrain, c, R, direction, speed, agl, aim, t_strike, dive_speed, dive_angle_deg,
                 name="loiter_descent"):
        self.terrain, self.name = terrain, name
        self.orbit = _Arc(c, R, direction, name="loiter")
        self.speed, self.agl, self.radius = speed, agl, R
        self.aim = np.asarray(aim, float)
        self.z_aim = float(terrain.height(*self.aim))
        self.t_strike, self.dive_speed = t_strike, dive_speed
        self.dive_tan = math.tan(math.radians(dive_angle_deg))
        self.phase = "ingress"
        self.started = False

    def update(self, p, v, t, h):
        if not self.started:
            self.orbit.start(p)
            self.started = True
        d = float(np.linalg.norm(p[:2] - self.aim))
        if self.phase in ("ingress", "loiter"):
            self.orbit.done(p)
            r = float(np.linalg.norm(p[:2] - self.orbit.c))
            self.phase = "loiter" if abs(r - self.orbit.R) < 0.3 * self.orbit.R else self.phase
            if t >= self.t_strike:
                self.phase = "attack_run"
        if self.phase == "attack_run" and (p[2] - self.z_aim) >= 0 and d <= (p[2] - self.z_aim) / self.dive_tan:
            self.phase = "terminal_dive"

    def command(self, p, v, t):
        if self.phase in ("ingress", "loiter"):
            return self.speed * _u(self.orbit.course(p)), self.agl, None
        d_vec = self.aim - p[:2]
        d = max(float(np.linalg.norm(d_vec)), 1e-6)
        if self.phase == "attack_run":
            return 0.5 * (self.speed + self.dive_speed) * d_vec / d, self.agl, None
        los = math.atan2(p[2] - self.z_aim, d)
        gamma = min(1.15 * los, math.radians(55.0))
        s = float(np.linalg.norm(v))
        return self.dive_speed * d_vec / d, None, -s * math.sin(gamma)


# ---------------------------------------------------------------------------
# mission builders
# ---------------------------------------------------------------------------

def _typical(rng, spec_range, typical):
    return float(rng.uniform(*typical)) if rng.random() < 0.85 else float(rng.uniform(*spec_range))


def _patrol_polygon(rng, c, n, r_lo, r_hi):
    ang0 = float(rng.uniform(-math.pi, math.pi))
    steps = rng.uniform(0.7, 1.3, n)
    steps = steps / steps.sum() * 2 * math.pi * float(rng.choice([-1.0, 1.0]))
    angles = ang0 + np.concatenate([[0.0], np.cumsum(steps[:-1])])
    return [np.asarray(c, float) + float(rng.uniform(r_lo, r_hi)) * _u(a) for a in angles]


def build_mission(variant, mission, rng, terrain, c, horizon_s, strike_cfg=None, t_strike=None):
    """Mission object plus launch state (xy, course, speed, agl) around mission centre ``c``."""
    spec = variant_spec(CLASS, variant)
    c = np.asarray(c, float)
    agl = _typical(rng, spec.altitude_agl_range_m, spec.altitude_agl_typical_m)
    if variant == "multirotor":
        agl = float(np.clip(agl, 40.0, 250.0))
        cruise = float(rng.uniform(5.0, 14.0))
        a_brake = 0.5 * spec.max_long_accel_mps2
        if mission == "waypoint_hover":
            wps = _patrol_polygon(rng, c, int(rng.integers(3, 6)), 120.0, 450.0)
            agls = [float(np.clip(agl + rng.uniform(-25.0, 25.0), 40.0, 250.0)) for _ in wps]
            holds = [float(rng.uniform(3.0, 15.0)) for _ in wps]
            m = _WaypointMission(mission, wps[1:] + wps[:1], agls, holds, cruise, a_brake, loop=True)
            start, course = wps[0], math.atan2(*(wps[1] - wps[0])[::-1])
        elif mission == "grid_survey":
            L, s_ = float(rng.uniform(150.0, 400.0)), float(rng.uniform(30.0, 80.0))
            psi = float(rng.uniform(-math.pi, math.pi))
            n_lines = int(math.ceil(horizon_s * min(cruise, 8.0) / (L + s_))) + 1
            fwd, side = _u(psi), _u(psi + math.pi / 2)
            origin = c - 0.5 * L * fwd - 0.5 * s_ * (n_lines - 1) * side
            wps = []
            for k in range(n_lines):
                a, b = origin + k * s_ * side, origin + k * s_ * side + L * fwd
                wps += [a, b] if k % 2 == 0 else [b, a]
            cruise = min(cruise, 10.0)
            m = _WaypointMission(mission, wps[1:], [agl] * len(wps), [float(rng.uniform(0.5, 2.0))] * len(wps),
                                 cruise, a_brake, loop=False, hold_name="line_turn", move_name="survey_line")
            start, course = wps[0], psi
        elif mission == "poi_orbit":
            R = float(rng.uniform(40.0, 200.0))
            speed = min(float(rng.uniform(3.0, 10.0)), math.sqrt(0.5 * spec.max_lateral_accel_mps2 * R))
            direction = float(rng.choice([-1.0, 1.0]))
            m = _PoiOrbit(c, R, speed, direction, agl)
            a0 = float(rng.uniform(-math.pi, math.pi))
            start = c + R * float(rng.uniform(1.0, 2.5)) * _u(a0)
            course, cruise = a0 + math.pi, speed
        elif mission == "hover_stare":
            pts = [c + float(rng.uniform(0.0, 150.0)) * _u(float(rng.uniform(-math.pi, math.pi))) for _ in range(3)]
            agls = [float(np.clip(agl + rng.uniform(-30.0, 30.0), 40.0, 250.0)) for _ in pts]
            holds = [float(rng.uniform(20.0, 45.0)) for _ in pts]
            cruise = float(rng.uniform(3.0, 8.0))
            m = _WaypointMission(mission, pts, agls, holds, cruise, a_brake, loop=True, hold_name="stare",
                                 move_name="reposition")
            start = pts[0] + float(rng.uniform(20.0, 80.0)) * _u(float(rng.uniform(-math.pi, math.pi)))
            course = math.atan2(*(pts[0] - start)[::-1])
        else:
            raise ValueError(f"multirotor: unknown mission {mission!r}")
        speed0 = 0.0 if mission == "hover_stare" else min(cruise, 3.0)
        return m, start, course, speed0, agl

    # fixed-wing airframes
    lo, hi = spec.speed_typical_mps
    cruise = float(rng.uniform(lo, hi))
    bank = float(rng.uniform(25.0, 35.0))
    r_min = _min_turn_radius(variant, cruise + 3.0, bank)
    direction = float(rng.choice([-1.0, 1.0]))
    if mission == "waypoint_transit":
        wps = _patrol_polygon(rng, c, int(rng.integers(3, 6)), max(1200.0, 3 * r_min), max(3000.0, 6 * r_min))
        items = [_Line(a, b, lead=r_min, name="transit") for a, b in zip(wps, wps[1:] + wps[:1])]
        m = _PathMission(mission, items, cruise, agl, r_min, loop=True)
        start, course = wps[0], items[0].chi
    elif mission == "orbit_loiter":
        R = r_min * float(rng.uniform(1.3, 3.0))
        m = _PathMission(mission, [_Arc(c, R, direction, name="orbit")], cruise, agl, R)
        a0 = float(rng.uniform(-math.pi, math.pi))
        if rng.random() < 0.6:                 # already on station
            start, course = c + R * _u(a0), a0 + direction * math.pi / 2
        else:                                  # inbound to the orbit
            start = c + float(rng.uniform(R + 800.0, R + 2500.0)) * _u(a0)
            course = a0 + math.pi + direction * math.radians(float(rng.uniform(5.0, 25.0)))
    elif mission == "racetrack":
        R = r_min * float(rng.uniform(1.2, 2.0))
        L = float(rng.uniform(1000.0, 2500.0))
        psi = float(rng.uniform(-math.pi, math.pi))
        f, n = _u(psi), _u(psi + direction * math.pi / 2)
        a = c - 0.5 * L * f - R * n
        b = a + L * f
        items = [_Line(a, b, name="leg_outbound"), _Arc(b + R * n, R, direction, sweep=math.pi * 0.97, name="turn"),
                 _Line(b + 2 * R * n, a + 2 * R * n, name="leg_inbound"),
                 _Arc(a + R * n, R, direction, sweep=math.pi * 0.97, name="turn")]
        m = _PathMission(mission, items, cruise, agl, R, loop=True)
        start, course = a, psi
    elif mission == "lawnmower_survey":
        R = r_min * float(rng.uniform(1.1, 1.6))
        L = float(rng.uniform(800.0, 2000.0))
        psi = float(rng.uniform(-math.pi, math.pi))
        n_lines = int(math.ceil(horizon_s * cruise / (L + math.pi * R))) + 1
        f, n = _u(psi), _u(psi + direction * math.pi / 2)
        origin = c - 0.5 * L * f - R * (n_lines - 1) * n
        items = []
        for k in range(n_lines):
            a = origin + 2 * R * k * n + (0 if k % 2 == 0 else L) * f
            b = a + (L if k % 2 == 0 else -L) * f
            items.append(_Line(a, b, name="survey_line"))
            turn_dir = direction if k % 2 == 0 else -direction
            items.append(_Arc(b + R * n, R, turn_dir, sweep=math.pi * 0.97, name="survey_turn"))
        items[-1] = _Arc(c, max(R * 2.0, r_min * 1.5), direction, name="orbit")   # survey done: loiter
        m = _PathMission(mission, items, cruise, agl, R)
        start, course = origin, psi
    elif mission == "loiter_descent":
        if variant != "diving_uav":
            raise ValueError("loiter_descent: diving_uav only")
        s = strike_cfg
        R = r_min * float(rng.uniform(1.3, 2.5))
        aim = c + float(rng.uniform(0.0, 0.5 * R)) * _u(float(rng.uniform(-math.pi, math.pi)))
        m = _StrikeMission(terrain, c, R, direction, cruise, agl, aim, t_strike,
                           float(rng.uniform(*s["dive_speed_mps"])), float(rng.uniform(*s["dive_angle_deg"])))
        a0 = float(rng.uniform(-math.pi, math.pi))
        start = c + float(rng.uniform(R + 500.0, R + 2000.0)) * _u(a0)
        course = a0 + math.pi + direction * math.radians(float(rng.uniform(5.0, 25.0)))
    else:
        raise ValueError(f"{variant}: unknown mission {mission!r}")
    return m, start, course, cruise, agl


# ---------------------------------------------------------------------------
# groups
# ---------------------------------------------------------------------------

def _slots(shape, n, spacing, half_angle, step, side):
    """Follower offsets (forward, left, up) in the leader's course frame."""
    ca, sa = math.cos(half_angle), math.sin(half_angle)
    out = []
    for i in range(1, n + 1):
        row, s_ = (i + 1) // 2, (1 if i % 2 else -1)
        if shape == "v":
            out.append((-row * spacing * ca, s_ * row * spacing * sa, -row * step))
        elif shape == "echelon":
            out.append((-i * spacing * ca, side * i * spacing * sa, -i * step))
        elif shape == "line_abreast":
            out.append((0.0, s_ * row * spacing, -row * step * 0.5))
        elif shape == "trail":
            out.append((-i * spacing, 0.0, -i * step))
        elif shape == "diamond":
            base = [(-spacing, spacing, -step), (-spacing, -spacing, -step), (-2 * spacing, 0.0, -2 * step)]
            out.append(base[i - 1] if i <= 3 else (-(i - 1) * spacing, 0.0, -i * step))
        else:
            raise ValueError(f"unknown formation {shape!r}")
    return out


def _separation(members, i, r_sep, v_sep):
    """Repulsion from neighbours closer than r_sep (horizontal, linear in the penetration)."""
    p = members[i].p
    out = np.zeros(2)
    for j, o in enumerate(members):
        if j == i:
            continue
        d_vec = p - o.p
        d = float(np.linalg.norm(d_vec))
        if d < r_sep:
            dh = d_vec[:2]
            nh = float(np.linalg.norm(dh))
            direction = dh / nh if nh > 1e-6 else _u(0.7 * i - 0.3 * j)
            out += direction * v_sep * (r_sep - d) / r_sep
    return out


class _Group:
    """Common simulation loop; subclasses produce the guidance commands of all members."""

    strike = False

    def __init__(self, variant, members, rng):
        self.variant, self.members, self.rng = variant, members, rng
        self.geo = GEOMETRY[variant]
        self.events = []

    def commands(self, t, h):  # pragma: no cover - interface
        raise NotImplementedError

    def done(self, t, terminal_agl):
        if not self.strike:
            return False
        return any(m.mission is not None and m.mission.phase == "terminal_dive" and m.agl() <= terminal_agl
                   for m in self.members)

    def run(self, horizon_s, terminal_agl=None, h=PIECE_S):
        n = int(round(horizon_s / h))
        for k in range(n):
            t = k * h
            cmds = self.commands(t, h)
            for m, (vh, vz, phase) in zip(self.members, cmds):
                m.step(vh, vz, phase, h)
            if self.done(t + h, terminal_agl):
                return t + h
        return n * h


class _SoloGroup(_Group):
    def __init__(self, variant, members, rng, mission):
        super().__init__(variant, members, rng)
        self.mission = mission
        members[0].mission = mission
        self.strike = isinstance(mission, _StrikeMission)

    def commands(self, t, h):
        m = self.members[0]
        self.mission.update(m.p, m.v, t, h)
        vh, agl, vz = self.mission.command(m.p, m.v, t)
        return [(vh, m.vz_for(agl) if vz is None else vz, self.mission.phase)]


class _FormationGroup(_Group):
    def __init__(self, variant, members, rng, mission, shape, slots_fn, change=None, release=None):
        super().__init__(variant, members, rng)
        self.mission, self.shape, self.slots_fn, self.change, self.release = mission, shape, slots_fn, change, release
        members[0].mission = mission
        self.slots = slots_fn(shape)
        self.course = members[0].v[:2] / max(float(np.linalg.norm(members[0].v[:2])), 1e-6)
        self.strike = isinstance(mission, _StrikeMission)
        self.released = False

    def commands(self, t, h):
        lead = self.members[0]
        self.mission.update(lead.p, lead.v, t, h)
        if self.change and t >= self.change["t_s"] and self.shape != self.change["to"]:
            self.shape = self.change["to"]
            self.slots = self.slots_fn(self.shape)
            self.events.append({"t_s": round(t, 2), "event": f"formation_change:{self.shape}"})
        vh_l, agl, vz_l = self.mission.command(lead.p, lead.v, t)
        out = [(vh_l, lead.vz_for(agl) if vz_l is None else vz_l, f"lead:{self.mission.phase}")]
        if self.strike and not self.released and self.mission.phase in ("attack_run", "terminal_dive"):
            self.released = True                # formation breaks up into individual attack runs
            self.events.append({"t_s": round(t, 2), "event": "formation_break:attack"})
            for k, f in enumerate(self.members[1:]):
                f.mission = self.release(k, t)
        nl = float(np.linalg.norm(lead.v[:2]))
        omega = 0.0
        if nl > 1.0:
            # the formation frame turns with the leader's course at a bounded rate: a multirotor leader
            # leaving a hover in a new direction must not swing the followers across each other
            cur, want = math.atan2(self.course[1], self.course[0]), math.atan2(lead.v[1], lead.v[0])
            rate = 0.25 if lead.rotor else 1.5 * lead.spec.max_turn_rate_rad_s
            dpsi = float(np.clip(_wrap(want - cur), -rate * h, rate * h))
            self.course = _u(cur + dpsi)
            omega = dpsi / h
        fwd, left = self.course, np.array([-self.course[1], self.course[0]])
        g = self.geo
        for k, f in enumerate(self.members[1:]):
            if self.released:
                f.mission.update(f.p, f.v, t, h)
                vh, agl_f, vz = f.mission.command(f.p, f.v, t)
                out.append((vh, f.vz_for(agl_f) if vz is None else vz, f.mission.phase))
                continue
            dx, dy, dz = self.slots[k]
            slot = lead.p[:2] + dx * fwd + dy * left
            # the slot moves with the leader plus the rotation of the formation frame (omega x offset);
            # without this feed-forward, deep slots (e.g. trail k >= 2) fall behind in turns
            v_slot = lead.v[:2] + omega * (dx * left - dy * fwd)
            vh = v_slot + _clip_norm(g["k_slot"] * (slot - f.p[:2]), g["slot_corr_mps"])
            vh = vh + _separation(self.members, k + 1, g["r_sep_m"] * 0.6, g["v_sep_mps"])
            vz = lead.v[2] + f.vz_for(z_cmd=float(lead.p[2]) + dz)
            out.append((vh, vz, f"formation:{self.shape}"))
        return out


class _SwarmGroup(_Group):
    """Leaderless flocking: migration (mission guidance) + separation + alignment + cohesion."""

    def __init__(self, variant, members, rng, behaviour, missions, assignment, layers, events=None,
                 ring=None):
        super().__init__(variant, members, rng)
        self.behaviour, self.missions, self.assign, self.layers = behaviour, missions, list(assignment), layers
        self.schedule = sorted(events or [], key=lambda e: e["t_s"])
        self.ring = ring
        self.sub = [0] * len(members)        # sub-swarm id (split)
        self.strike = behaviour == "converging_descent"
        for m, k in zip(members, self.assign):
            m.mission = missions[k]

    def _apply_events(self, t):
        while self.schedule and t >= self.schedule[0]["t_s"]:
            e = self.schedule.pop(0)
            for i, k in e["assign"].items():
                self.assign[i] = k
                self.members[i].mission = self.missions[k]
            if "sub" in e:
                self.sub = list(e["sub"])
            self.events.append({"t_s": round(t, 2), "event": e["event"]})

    def commands(self, t, h):
        self._apply_events(t)
        ms, g = self.members, self.geo
        # every mission is updated once from the mean state of the members flying it (shared switching)
        for k, mission in enumerate(self.missions):
            idx = [i for i, a in enumerate(self.assign) if a == k]
            if idx:
                mission.update(np.mean([ms[i].p for i in idx], axis=0), np.mean([ms[i].v for i in idx], axis=0), t, h)
        ring_speed = self._ring_speeds() if self.ring else None
        out = []
        for i, m in enumerate(ms):
            mission = self.missions[self.assign[i]]
            mig, agl, vz = mission.command(m.p, m.v, t)
            if ring_speed is not None and ring_speed[i] is not None:
                k_speed, k_radius = ring_speed[i]
                mission.items[0].R = self.ring["radius"] * k_radius
                mig = mission.command(m.p, m.v, t)[0] * k_speed
            vh = mig + _separation(ms, i, g["r_sep_m"], g["v_sep_mps"])
            flocking = mission.phase not in ("terminal_dive", "attack_run") and not (
                self.ring and self.ring["active"](mission))
            if flocking:
                nb = [j for j, o in enumerate(ms) if j != i and self.sub[j] == self.sub[i]
                      and float(np.linalg.norm(o.p - m.p)) < g["r_nb_m"]]
                if nb:
                    v_mean = np.mean([ms[j].v[:2] for j in nb], axis=0)
                    centroid = np.mean([ms[j].p[:2] for j in nb], axis=0)
                    vh = vh + g["c_ali"] * (v_mean - m.v[:2]) \
                        + _clip_norm(g["c_coh"] * (centroid - m.p[:2]), g["coh_max_mps"])
            if vz is None:
                vz = m.vz_for(agl + self.layers[i])
            out.append((vh, vz, f"swarm:{self.behaviour}:{mission.phase}"))
        return out

    def _ring_speeds(self):
        """Phase keeping on a common orbit (cooperative standoff): a member with a large gap ahead
        speeds up and tightens its circle, one crowding the member ahead slows down and widens it."""
        ring = self.ring
        on = [i for i, m in enumerate(self.members) if ring["active"](self.missions[self.assign[i]])]
        if len(on) < 2 or self.variant == "multirotor":
            return None
        c = ring["centre"]
        ang = {i: math.atan2(self.members[i].p[1] - c[1], self.members[i].p[0] - c[0]) for i in on}
        order = sorted(on, key=lambda i: ang[i] * ring["dir"])
        want = 2 * math.pi / len(on)
        out = [None] * len(self.members)
        for k, i in enumerate(order):
            ahead = order[(k + 1) % len(order)]
            gap = (ring["dir"] * (ang[ahead] - ang[i])) % (2 * math.pi)
            f = float(np.clip(1.0 + 0.8 * (gap - want) / want, 0.6, 1.45))      # angular-rate factor
            k_speed = float(np.clip(math.sqrt(f), 0.8, 1.2))
            out[i] = (k_speed, float(np.clip(k_speed / f, 0.85, 1.3)))
        return out


# ---------------------------------------------------------------------------
# group planning
# ---------------------------------------------------------------------------

def _launch(variant, terrain, xy, course, speed, agl, rng, dz=0.0):
    spec = variant_spec(CLASS, variant)
    lo = spec.speed_range_mps[0] + AUTOPILOT[variant]["speed_margin"] + 0.5
    speed = speed if spec.can_hover else max(speed, lo)
    z = float(terrain.height(*xy)) + agl + dz
    return _Airframe(variant, terrain, [xy[0], xy[1], z], [speed * math.cos(course), speed * math.sin(course), 0.0], rng)


def _scatter(rng, n, centre, course, r_sep, min_gap):
    """Initial swarm positions: a loose cluster around ``centre`` with at least ``min_gap`` spacing."""
    radius = r_sep * math.sqrt(n) * 1.3
    pts = []
    for _ in range(4000):
        q = np.asarray(centre, float) + radius * math.sqrt(rng.uniform()) * _u(float(rng.uniform(-math.pi, math.pi)))
        if all(np.linalg.norm(q - o) >= min_gap for o in pts):
            pts.append(q)
            if len(pts) == n:
                return pts
    raise ValueError("swarm launch: no room for the members")


def _strike_t(rng, r, pre_roll, T):
    """Attack decision time: late in the window, and late enough that the window can end at the impact."""
    return max(pre_roll + T * float(rng.uniform(0.55, 0.85)), T + r["strike"]["min_settle_s"])


def _build_group(spec_g, rng, terrain, c, r, pre_roll, T):
    """Members and controller of one group (not yet flown)."""
    variant, gtype, size = spec_g["variant"], spec_g["group_type"], spec_g["size"]
    horizon = pre_roll + T
    geo = GEOMETRY[variant]
    meta = {"group_type": gtype, "variant": variant, "size": size}
    strike_cfg = r["strike"]
    if gtype == "solo":
        mission_name = spec_g["mission"]
        t_strike = _strike_t(rng, r, pre_roll, T) if mission_name == "loiter_descent" else None
        mission, xy, course, speed, agl = build_mission(variant, mission_name, rng, terrain, c, horizon,
                                                        strike_cfg, t_strike)
        members = [_launch(variant, terrain, xy, course, speed, agl, rng)]
        meta.update(mission=mission_name, agl_cmd_m=round(agl, 1))
        return _SoloGroup(variant, members, rng, mission), meta

    if gtype == "leader_follower":
        mission_name = spec_g["mission"]
        t_strike = _strike_t(rng, r, pre_roll, T) if mission_name == "loiter_descent" else None
        mission, xy, course, speed, agl = build_mission(variant, mission_name, rng, terrain, c, horizon,
                                                        strike_cfg, t_strike)
        spacing = float(rng.uniform(*geo["spacing_m"]))
        step = float(rng.uniform(*geo["step_m"])) * float(rng.choice([-1.0, 1.0]))
        half = math.radians(float(rng.uniform(*r["formation"]["v_half_angle_deg"])))
        side = float(rng.choice([-1.0, 1.0]))
        shape = spec_g["formation"]

        def slots_fn(sh, n=size - 1):
            return _slots(sh, n, spacing, half, step, side)

        change = None
        if rng.random() < r["formation"]["change_probability"]:
            others = [s for s in r["formation"]["shapes"] if s != shape]
            if others:
                change = {"t_s": pre_roll + T * float(rng.uniform(0.2, 0.7)), "to": others[int(rng.integers(len(others)))]}
        lead = _launch(variant, terrain, xy, course, speed, agl, rng)
        fwd, left = _u(course), _u(course + math.pi / 2)
        members = [lead]
        for dx, dy, dz in slots_fn(shape):
            q = np.asarray(xy, float) + dx * fwd + dy * left
            f = _launch(variant, terrain, q, course, speed, 0.0, rng)
            f.p[2] = lead.p[2] + dz
            f.P[0] = f.p.copy()
            members.append(f)
        release = None
        if mission_name == "loiter_descent":
            stagger = r["strike"]["stagger_s"]

            def release(k, t, m=mission):
                aim = m.aim + float(rng.uniform(20.0, 120.0)) * _u(float(rng.uniform(-math.pi, math.pi)))
                return _StrikeMission(terrain, m.orbit.c, m.radius, m.orbit.dir, m.speed, m.agl, aim,
                                      t + float(rng.uniform(*stagger)), m.dive_speed,
                                      math.degrees(math.atan(m.dive_tan)) + float(rng.uniform(-5.0, 5.0)))
        meta.update(mission=mission_name, formation=shape, spacing_m=round(spacing, 1), step_m=round(step, 1),
                    formation_change=None if change is None else {"t_s": round(change["t_s"] - pre_roll, 2),
                                                                  "to": change["to"]},
                    agl_cmd_m=round(agl, 1))
        return _FormationGroup(variant, members, rng, mission, shape, slots_fn, change, release), meta

    # swarm
    behaviour = spec_g["behaviour"]
    base = {"flock_transit": "waypoint_transit" if variant != "multirotor" else "waypoint_hover",
            "flock_loiter": "orbit_loiter" if variant != "multirotor" else "poi_orbit",
            "split": "waypoint_transit" if variant != "multirotor" else "waypoint_hover",
            "encircle": "orbit_loiter" if variant != "multirotor" else "poi_orbit",
            "converging_descent": "loiter_descent"}[behaviour]
    lay = float(rng.uniform(*geo["layer_m"]))
    layers = [(i - (size - 1) / 2) * lay for i in range(size)]
    layers = [layers[i] for i in rng.permutation(size)]
    events, ring = [], None
    if behaviour in ("flock_transit", "split"):
        mission, xy, course, speed, agl = build_mission(variant, base, rng, terrain, c, horizon)
        if variant == "multirotor":                 # a swarm in transit does not stop at the waypoints
            mission.flyby_m = 40.0
        missions, assign = [mission], [0] * size
        if behaviour == "split":
            t_split = pre_roll + T * float(rng.uniform(0.25, 0.55))
            perm = rng.permutation(size)
            half_n = size // 2
            sub = [0] * size
            for i in perm[half_n:]:
                sub[int(i)] = 1
            # sub-swarm B gets its own task: another patrol / an orbit around a second point
            c2 = np.asarray(c, float) + float(rng.uniform(1200.0, 2500.0)) * _u(float(rng.uniform(-math.pi, math.pi)))
            second = "orbit_loiter" if variant != "multirotor" else "poi_orbit"
            m2, *_ = build_mission(variant, second, rng, terrain, c2, horizon)
            m2.agl = mission.agl
            missions.append(m2)
            events.append({"t_s": t_split, "event": "split", "assign": {int(i): 1 for i in perm[half_n:]},
                           "sub": sub})
            meta["split_at_s"] = round(t_split - pre_roll, 2)
    else:
        # one mission per member around a common point (milling / ring / strike)
        missions, assign = [], list(range(size))
        first, xy, course, speed, agl = build_mission(variant, base, rng, terrain, c, horizon, strike_cfg,
                                                      _strike_t(rng, r, pre_roll, T))
        if variant == "multirotor":
            for i in range(size):
                if behaviour == "encircle":
                    ang = 2 * math.pi * i / size + float(rng.uniform(-0.1, 0.1))
                    R = first.R
                    slot = np.asarray(c, float) + R * _u(ang)
                    missions.append(_WaypointMission("encircle", [slot], [agl], [1e9], first.speed + 2.0,
                                                     0.5 * variant_spec(CLASS, variant).max_long_accel_mps2,
                                                     hold_name="ring_hold", move_name="ring_join"))
                else:
                    missions.append(_PoiOrbit(c, first.R * float(rng.uniform(0.8, 1.25)), first.speed, first.dir, agl))
        elif behaviour == "converging_descent":
            stagger = r["strike"]["stagger_s"]
            for i in range(size):
                aim = first.aim + (0.0 if i == 0 else float(rng.uniform(20.0, 120.0))) \
                    * _u(float(rng.uniform(-math.pi, math.pi)))
                missions.append(_StrikeMission(
                    terrain, c, first.radius * float(rng.uniform(0.85, 1.2)), first.orbit.dir, first.speed, agl, aim,
                    first.t_strike + (0.0 if i == 0 else float(rng.uniform(*stagger))), first.dive_speed,
                    math.degrees(math.atan(first.dive_tan)) + float(rng.uniform(-4.0, 4.0))))
        else:
            R0 = first.items[0].R
            for i in range(size):
                R = R0 if behaviour == "encircle" else R0 * float(rng.uniform(0.85, 1.25))
                missions.append(_PathMission(behaviour, [_Arc(c, R, first.items[0].dir, name="orbit")],
                                             first.speed, agl, R))
        if behaviour == "encircle":
            if variant == "multirotor":
                ring = {"centre": np.asarray(c, float), "dir": 1.0,
                        "active": lambda m: m.phase == "ring_hold"}
            else:
                lo_s, hi_s = variant_spec(CLASS, variant).speed_typical_mps
                for m in missions:          # mid-band cruise leaves room for the phase-keeping speed changes
                    m.speed = float(np.clip(m.speed, lo_s + 0.4 * (hi_s - lo_s), lo_s + 0.6 * (hi_s - lo_s)))
                ring = {"centre": np.asarray(c, float), "dir": first.items[0].dir, "radius": first.items[0].R,
                        "active": lambda m: True}
            meta["ring_radius_m"] = round(float(first.R if variant == "multirotor" else first.items[0].R), 1)
    gap = geo["r_sep_m"] * 0.8
    pts = _scatter(rng, size, xy, course, geo["r_sep_m"], gap)
    members = [_launch(variant, terrain, q, course + float(rng.normal(0, 0.05)), speed, agl, rng, dz=layers[i])
               for i, q in enumerate(pts)]
    meta.update(behaviour=behaviour, mission=base, layer_m=round(lay, 1), agl_cmd_m=round(agl, 1))
    return _SwarmGroup(variant, members, rng, behaviour, missions, assign, layers, events, ring), meta


def _merge_segments(segs):
    out = []
    for s in segs:
        if out and out[-1]["acceleration_mps2"] == s["acceleration_mps2"]:
            out[-1] = {**out[-1], "duration_s": round(out[-1]["duration_s"] + s["duration_s"], 6)}
        else:
            out.append(dict(s))
    return out


def envelope_reason(spec, P, V, terrain, dt):
    """None if a propagated path (CHECK_STEP_S spacing) meets the variant envelope as the audit measures it."""
    reason = check_trajectory(spec, P, V, terrain)
    if reason is not None:
        return reason
    every = int(round(dt / CHECK_STEP_S))
    Vd = V[::every]
    acc = np.diff(Vd, axis=0) / dt
    v_mid = 0.5 * (Vd[:-1] + Vd[1:])
    s_mid = np.linalg.norm(v_mid, axis=1)
    fast = s_mid > 1.0
    if fast.any():
        u = v_mid[fast] / s_mid[fast, None]
        a = acc[fast]
        a_lat = np.linalg.norm(a - (a * u).sum(1)[:, None] * u, axis=1)
        if a_lat.max() > spec.max_lateral_accel_mps2:
            return "lateral_accel"
    nh = np.linalg.norm(Vd[:, :2], axis=1)
    sp = np.linalg.norm(Vd, axis=1)
    ok = (nh[:-1] > 1.0) & (nh[1:] > 1.0) & (nh[:-1] > 0.2 * sp[:-1]) & (nh[1:] > 0.2 * sp[1:])
    heading = np.unwrap(np.arctan2(Vd[:, 1], Vd[:, 0]))
    turn = np.abs(np.diff(heading) / dt)[ok]
    if turn.size and turn.max() > spec.max_turn_rate_rad_s:
        return "turn_rate"
    return None


def _phase_list(phases):
    out = []
    for p in phases:
        if not out or out[-1] != p:
            out.append(p)
    return out


def plan_group(spec_g, rng, terrain, c, r, T, dt, attempts):
    """Fly one group and cut its episode window; returns (targets, info, meta)."""
    rejected = Counter()
    s_cfg = r["strike"]
    for _ in range(attempts):
        pre_roll = round(float(rng.uniform(*r["pre_roll_s"])) / PIECE_S) * PIECE_S
        if spec_g.get("behaviour") == "encircle":
            pre_roll += 90.0                    # the ring needs time to spread out before the window
        try:
            group, meta = _build_group(spec_g, rng, terrain, c, r, pre_roll, T)
        except ValueError as exc:
            rejected[str(exc).split(":")[0]] += 1
            continue
        if group.strike:
            terminal = float(rng.uniform(*s_cfg["terminal_agl_m"]))
            end = group.run(pre_roll + T + 150.0, terminal_agl=terminal)
            if not group.done(end, terminal):
                rejected["strike_not_completed"] += 1
                continue
            w0 = round(end - T, 6)
            if w0 < s_cfg["min_settle_s"]:
                rejected["strike_too_early"] += 1
                continue
        else:
            group.run(pre_roll + T)
            w0 = pre_roll
        k0, n = int(round(w0 / PIECE_S)), int(round(T / PIECE_S))
        spec = variant_spec(CLASS, spec_g["variant"])
        targets, infos, reason = [], [], None
        for m in group.members:
            if len(m.segs) < k0 + n:
                reason = "short_flight"
                break
            t = {"target_class": CLASS, "variant": spec_g["variant"], "label": TARGET_CLASSES[CLASS]["label"],
                 "position": [round(float(x), 3) for x in m.P[k0]],
                 "velocity": [round(float(x), 4) for x in m.V[k0]],
                 "motion": {"segments": _merge_segments(m.segs[k0:k0 + n])},
                 "rcs_dbsm": {a: round(float(rng.uniform(*spec.rcs_dbsm[a])), 3) for a in RCS_ASPECTS}}
            P, V = propagate(t["position"], t["velocity"], t["motion"], T)
            reason = envelope_reason(spec, P, V, terrain, dt)
            if reason is not None:
                break
            targets.append(t)
            infos.append({"trajectory": P, "maneuvers": _phase_list(m.phases[k0:k0 + n])})
        if reason is None:
            reason = _separation_reason([i["trajectory"] for i in infos], GEOMETRY[spec_g["variant"]]["min_sep_m"])
        if reason is not None:
            rejected[reason] += 1
            continue
        meta.update(window_start_s=round(w0, 2), pre_roll_s=round(pre_roll, 2), attempts=sum(rejected.values()) + 1,
                    events=[{**e, "t_s": round(e["t_s"] - w0, 2)} for e in group.events if w0 <= e["t_s"] <= w0 + T])
        return targets, infos, meta
    raise ValueError(f"{spec_g['group_type']}/{spec_g['variant']}/{spec_g.get('mission') or spec_g.get('behaviour')}: "
                     f"no valid flight in {attempts} attempts ({dict(rejected)})")


def _separation_reason(trajectories, min_sep):
    for i in range(len(trajectories)):
        for j in range(i + 1, len(trajectories)):
            if float(np.min(np.linalg.norm(trajectories[i] - trajectories[j], axis=1))) < min_sep:
                return "separation"
    return None


def _min_pair_distance(trajectories):
    best = math.inf
    for i in range(len(trajectories)):
        for j in range(i + 1, len(trajectories)):
            best = min(best, float(np.min(np.linalg.norm(trajectories[i] - trajectories[j], axis=1))))
    return None if best == math.inf else round(best, 1)


# ---------------------------------------------------------------------------
# episode plan
# ---------------------------------------------------------------------------

def _terrain_spec(kind, rng, r, seed):
    t = r["terrain"]
    if kind == "rolling_hills":
        return {"source": "procedural", "resolution": t["resolution"], "hills": rolling_hills(rng, t)}
    return {"source": "procedural", "resolution": t["resolution"],
            "family": t["families"][int(rng.integers(len(t["families"])))],
            "texture_family": t["textures"][int(rng.integers(len(t["textures"])))],
            "obstacle_profile": t["obstacle_profiles"][int(rng.integers(len(t["obstacle_profiles"])))],
            "valley_width_m": round(float(rng.uniform(*t["valley_width_m"])), 1),
            "relief_height_m": round(float(rng.uniform(*t["relief_height_m"])), 1), "seed": seed}


def _compose(r, rng, master, index, counts):
    """Group list of one episode: type, variant, size and mission / formation / behaviour."""
    n_groups = _cycle_counts(master, 21, index, *r["group_count"])
    budget = r["max_targets"]
    groups = []
    for g in range(n_groups):
        left = budget - sum(x["size"] for x in groups) - (n_groups - g - 1)   # keep one slot per later group
        gtype = _balanced_pick(counts["type"], {k: float(v) for k, v in r["group_types"].items()}, rng)
        if gtype == "swarm" and left < 3 or gtype == "leader_follower" and left < 2:
            gtype = "solo"
        counts["type"][gtype] += 1
        variant = _balanced_pick(counts["variant"], {k: float(v) for k, v in r["variant_weights"].items()}, rng)
        counts["variant"][variant] += 1
        spec_g = {"group_type": gtype, "variant": variant}
        if gtype == "solo":
            spec_g["size"] = 1
        else:
            lo, hi = r["formation"]["size"] if gtype == "leader_follower" else r["swarm"]["size"]
            spec_g["size"] = int(rng.integers(lo, min(hi, left) + 1)) if lo <= left else left
        if gtype == "swarm":
            allowed = [b for b in r["swarm"]["behaviours"] if STRIKE_ONLY.get(b, variant) == variant]
            pick = {b: 1.0 for b in allowed}
            b = _balanced_pick({k: counts["behaviour"].get(k, 0) for k in pick}, pick, rng)
            counts["behaviour"][b] = counts["behaviour"].get(b, 0) + 1
            spec_g["behaviour"] = b
        else:
            allowed = [m for m in r["missions"].get(variant, MISSIONS[variant])
                       if STRIKE_ONLY.get(m, variant) == variant]
            pick = {f"{variant}/{m}": 1.0 for m in allowed}
            key = _balanced_pick({k: counts["mission"].get(k, 0) for k in pick}, pick, rng)
            counts["mission"][key] = counts["mission"].get(key, 0) + 1
            spec_g["mission"] = key.split("/", 1)[1]
        if gtype == "leader_follower":
            shapes = list(r["formation"]["shapes"])
            if spec_g["size"] - 1 > 3 and "diamond" in shapes and len(shapes) > 1:
                shapes.remove("diamond")
            spec_g["formation"] = shapes[int(rng.integers(len(shapes)))]
        groups.append(spec_g)
    return groups


def _centres(rng, n, terrain, r):
    out = []
    for _ in range(2000):
        q = r["group_spread_m"] * math.sqrt(rng.uniform()) * _u(float(rng.uniform(-math.pi, math.pi)))
        if all(np.linalg.norm(q - o) >= r["min_group_separation_m"] for o in out):
            out.append(q)
            if len(out) == n:
                return out
    raise ValueError("group centres: no room")


def plan_uav_episodes(recipe=None):
    """Deterministic plan for the recipe; JSON-ready, consumed by generate_dataset."""
    r = resolve_recipe(recipe)
    master, dt = int(r["master_seed"]), float(r["dt"])
    family = r["dataset_name"]
    ratios = [Fraction(str(r["split_ratios"][s])) for s in SPLITS]
    split_counts = [0, 0, 0]
    counts = {"type": {k: 0 for k in r["group_types"]}, "variant": {k: 0 for k in r["variant_weights"]},
              "behaviour": {}, "mission": {}}
    episodes, owners = [], {}
    cov = r["coverage"]
    for index in range(r["episodes"]):
        which = max(range(3), key=lambda j: (index + 1) * ratios[j] - split_counts[j])
        split = SPLITS[which]
        split_counts[which] += 1
        rng = np.random.default_rng(np.random.SeedSequence(master, spawn_key=(20, index)))
        episode_seed = int(rng.integers(0, 2 ** 63, dtype=np.int64))
        n_radars = _cycle_counts(master, 22, index, *r["radar_count"])
        kind = r["terrain"]["kinds"][_cycle_counts(master, 23, index, 0, len(r["terrain"]["kinds"]) - 1)]
        lo, hi = r["duration_s"]
        T = round(float(rng.uniform(lo, hi)) / dt) * dt
        composition = _compose(r, rng, master, index, counts)
        errors = []
        for attempt in range(cov["max_episode_attempts"]):
            # split in the seed keeps terrain groups split-owned by construction
            seed = int(np.random.SeedSequence(master, spawn_key=(24, which, index, attempt)).generate_state(1)[0])
            terrain_spec = _terrain_spec(kind, rng, r, seed)
            terrain = _cached_terrain({"site": r["site"], "terrain": terrain_spec, "seed": seed})
            try:
                centres = _centres(rng, len(composition), terrain, r)
                targets, infos, groups = [], [], []
                for g, (spec_g, c) in enumerate(zip(composition, centres)):
                    ts, inf, meta = plan_group(spec_g, rng, terrain, c, r, T, dt, cov["max_group_attempts"])
                    ids = list(range(len(targets), len(targets) + len(ts)))
                    roles = (["solo"] if spec_g["group_type"] == "solo" else
                             ["leader"] + ["follower"] * (len(ts) - 1) if spec_g["group_type"] == "leader_follower"
                             else ["swarm_member"] * len(ts))
                    meta.update(group_id=g, target_ids=ids, roles=roles,
                                centre=[round(float(x), 1) for x in c],
                                min_member_distance_m=_min_pair_distance([i["trajectory"] for i in inf]))
                    targets += ts
                    infos += inf
                    groups.append(meta)
                reason = _separation_reason([i["trajectory"] for i in infos],
                                            min(GEOMETRY[t["variant"]]["min_sep_m"] for t in targets))
                if reason:
                    raise ValueError(f"groups: {reason}")
                aim = np.mean([i["trajectory"][len(i["trajectory"]) // 2, :2] for i in infos], axis=0)
                centre = np.mean(centres, axis=0)
                radars, fractions = plan_radars(n_radars, rng, terrain, centre, aim, [i["trajectory"] for i in infos],
                                                r["radar"], cov, CHECK_STEP_S)
                break
            except ValueError as exc:
                errors.append(str(exc))
        else:
            summary = Counter(e.split("(")[0].strip() for e in errors).most_common(4)
            raise ValueError(f"episode_index={index} ({kind}, {composition}): planning failed after "
                             f"{len(errors)} attempts: {summary}; last: {errors[-2:]}")

        roles = [role for g in groups for role in g["roles"]]
        group_of = [g["group_id"] for g in groups for _ in g["target_ids"]]
        zones = [{"name": f"G{g['group_id']} {g.get('behaviour') or g['mission']}", "kind": "waypoint",
                  "position": g["centre"], "radius_m": 150.0 if g["variant"] == "multirotor" else 400.0,
                  "height_m": 40.0} for g in groups]
        sc = validate_scenario({
            "name": f"{family}_ep{index:04d}",
            "description": f"{len(targets)} UAV(s) in {len(groups)} group(s): " + "; ".join(
                f"{g['group_type']} {g['size']}x {g['variant']} {g.get('behaviour') or g['mission']}"
                + (f" ({g['formation']})" if g.get("formation") else "") for g in groups)
                + f"; {n_radars} radar(s)",
            "site": r["site"], "dt": dt, "duration_s": T, "area_radius_m": r["area_radius_m"],
            "seed": seed, "max_track_slots": r["max_track_slots"], "terrain": terrain_spec,
            "radar_defaults": r["radar"]["defaults"], "radars": radars, "targets": targets,
            "tracker": r["tracker"], "zones": zones,
        })
        group_id = terrain_group_id(sc["terrain"])
        route = "route-" + _digest(_physical_numbers([{k: t[k] for k in ("position", "velocity")} for t in targets]))[:20]
        for key in (group_id, route):
            if owners.setdefault(key, split) != split:
                raise ValueError(f"episode_index={index}: {key} crosses splits")
        snapshot = scenario_snapshot(sc, episode_seed=episode_seed)
        config_hash = _digest(snapshot)
        episodes.append({
            "dataset_episode_id": f"ep-{index:06d}-" + _digest([master, index, split, family, config_hash])[:12],
            "episode_index": index, "split": split, "scenario_family": family,
            "terrain_group_id": group_id, "route_group_id": route,
            "geometry_group_id": "geometry-" + _digest([group_id, route, sc["radars"]])[:20],
            "master_seed": master, "episode_seed": episode_seed, "terrain_seed": seed,
            "terrain_family": terrain_spec.get("family", "rolling_hills"), "terrain_kind": kind,
            "texture_family": terrain_spec.get("texture_family"),
            "obstacle_profile": terrain_spec.get("obstacle_profile", "open"),
            "uav_groups": groups, "target_roles": roles, "target_group_ids": group_of,
            "group_types": [g["group_type"] for g in groups],
            "planning_attempts": len(errors) + 1, "planning_rejections": [e[:160] for e in errors],
            "radar_count": n_radars, "target_count": len(targets),
            "target_classes": [t["target_class"] for t in targets], "target_variants": [t["variant"] for t in targets],
            "class_labels": [t["label"] for t in targets], "maneuvers": [i["maneuvers"] for i in infos],
            "planned_visible_fraction": [round(f, 3) for f in fractions],
            "resolved_scenario": sc, "config_snapshot": snapshot,
            "resolved_configuration_hash": config_hash, "recipe_version": RECIPE_VERSION,
            "generation_status": "planned",
        })
    return _json_value({
        "plan_schema_version": 1, "recipe_version": RECIPE_VERSION, "master_seed": master, "recipe": r,
        "split_ratios": dict(zip(SPLITS, map(float, ratios))), "split_counts": dict(zip(SPLITS, split_counts)),
        "split_allocation": "prefix-stable largest-deficit allocation",
        "label_space": {c: TARGET_CLASSES[c]["label"] for c in TARGET_CLASSES},
        "geometry_validation": "every UAV flown by its variant autopilot, propagated with the simulator motion "
                               "model and checked against the variant envelope on the dt grid and a minimum "
                               "separation; radar layout accepted only above the minimum visible fraction",
        "grouping_policy": "one terrain and route set per episode; groups disjoint across splits",
        "fixed_dimensions": "dt and max_track_slots fixed; radar count, UAV count and duration vary",
        "configuration_hash_basis": "canonical config_snapshot JSON, SHA-256",
        "episodes": episodes,
    })
