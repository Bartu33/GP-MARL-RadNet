"""RadarNetEnv -- cooperative multi-radar environment (PettingZoo ParallelEnv).

One agent per radar.  At every step each radar chooses

    0         IDLE   (rest: recover energy, cool down)
    1         SEARCH (next positions of its search raster)
    2 .. K+1  TRACK slot k (one long dwell on the predicted position of the
              k-th entry of the shared track table)

Observations are fixed-size vectors built as in [PN] Section 12 (Eq. (59)):
a block per track slot with a validity mask, the *predicted* measurement of
that track relative to this radar and its uncertainty, followed by the
radar's own normalised resource vector (Eq. (57)) and mode.  Agents never
see simulation truth; the team reward is computed from truth by the
environment (allowed during centralised training).

Team reward (same for every agent), following the project brief:
    r = - w_track * normalised track error of matched targets
        - w_miss  * fraction of targets without a confirmed track
        + w_class * (probability assigned to the true class - chance)
        - w_cost  * energy spent / max energy per step
        - w_false * number of confirmed tracks not matching any target
"""
from __future__ import annotations

import functools
import time

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from src.core import geometry as geo
from src.core.evaluation import TrackEvaluator
from src.core.modes import Mode
from src.core.radar import RadarAction, RadarState, antenna_gain, in_coverage, radar_step, resource_vector, snr_linear
from src.core.radar import los_status
from src.core.rcs import incidence_in_body
from src.core.scenario import build_radars, scenario_snapshot, validate_scenario
from src.core.association import AssociationTable
from src.core.dispatch import Dispatcher
from src.core.scheduler import LocalScheduler
from src.core.status import RadarStatusBoard, make_status
from src.core.targets import CLASS_NAMES, advance, keep_above_ground, spawn_class_target, spawn_target
from src.core.terrain import build_terrain
from src.models.classifier.classifier import accumulate
from src.models.tracking.tracker import TrackManager

SLOT_FEATURES = 12
SLOT_ASSIGNMENT = "stable"          # recorded in episode metadata; see _update_slots
OWN_FEATURES = 6 + 4 + 2           # resources + mode one-hot + (online, time fraction)
REPORT_FINAL_STATUSES = ("outage_suppressed", "bandwidth_dropped", "packet_lost",
                         "sharing_withheld", "delivered")


class RadarNetEnv(ParallelEnv):
    metadata = {"name": "radar_net_v0", "render_modes": []}

    def __init__(self, scenario: dict, classifier=None, record: bool = False, seed: int | None = None,
                 local_tracks: bool = False, record_episode: bool = False):
        scenario = validate_scenario(scenario)
        if seed is not None:
            # Check overrides before terrain loading or network access.
            validate_scenario({**scenario, "seed": seed})
        self.sc = scenario
        self.classifier = classifier
        self.record = record
        self.record_episode = record_episode
        self.episode_records = None
        self._episode_number = 0
        # local_tracks: every radar also runs its own single-radar tracker on its own
        # detections (structure A of the evaluation); off during training for speed
        self.local_tracks = local_tracks
        self.dt = float(scenario["dt"])
        self.max_steps = int(round(scenario["duration_s"] / self.dt))
        self.K = int(scenario["max_track_slots"])
        self.radar_params = build_radars(scenario)
        self.terrain = _cached_terrain(scenario)
        for p in self.radar_params:                 # position z = mast height above local ground
            x, y, mast = p.position
            p.position = (x, y, float(self.terrain.height(x, y)) + mast)
        self.n_radars = len(self.radar_params)
        self.possible_agents = [f"radar_{i}" for i in range(self.n_radars)]
        self.agents = list(self.possible_agents)
        self._seed = scenario.get("seed", 0) if seed is None else seed
        self.obs_dim = self.K * SLOT_FEATURES + OWN_FEATURES
        # optional extra actions: INTERLEAVED (search + track) on slot k
        self.interleaved = bool(scenario.get("interleaved_actions", False))
        # optional measurement-sharing decision: every radar action also says whether this
        # radar's reports are sent to the fusion centre this step (fusion participation)
        self.share = bool(scenario.get("share_actions", False))
        self.n_base_actions = 2 + self.K * (2 if self.interleaved else 1)

    def _plan_class_target(self, spec: dict, rng) -> dict:
        """Draw variant, RCS and a valid trajectory through the area for a
        class-only target (UAV / aircraft / missile), with the planner of the
        class datasets, so built-in scenarios and datasets share one target
        model.  Uses the target's own random stream: the same seed gives every
        policy the same targets."""
        from src.services.class_dataset_service import plan_target, resolve_recipe
        if not hasattr(RadarNetEnv, "_TRAJECTORY_CFG"):
            RadarNetEnv._TRAJECTORY_CFG = resolve_recipe({})["trajectory"]
        total = float(self.sc["duration_s"])
        # A fast target crosses the area in far less than a long episode (a 950 m/s
        # missile flies 57 km in 60 s, more than the terrain grid).  If no trajectory
        # of the full length fits, the planned part is shortened and the target then
        # flies straight on and leaves the area, as a real one would.
        for planned in [total] + [d for d in (40.0, 30.0, 20.0) if d < total]:
            try:
                target, _ = plan_target(spec["target_class"], rng, self.terrain, planned, float(self.sc["dt"]),
                                        (0.0, 0.0), RadarNetEnv._TRAJECTORY_CFG, variant=spec.get("variant"))
            except ValueError:
                continue
            if planned < total:
                target["motion"]["segments"].append({"model": "CV", "duration_s": total - planned})
            return target
        raise ValueError(f"no trajectory for a {spec['target_class']} target, even shortened to 20 s")

    def config_snapshot(self) -> dict:
        """Resolved inputs and actual radar parameters; never writes files."""
        return scenario_snapshot(self.sc, episode_seed=self._seed,
                                 radar_params=self.radar_params, terrain=self.terrain)

    # ------------------------------------------------------------------ spaces
    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent):
        return spaces.Box(-np.inf, np.inf, shape=(self.obs_dim,), dtype=np.float32)

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent):
        # a < n_base: sensing action a, reports shared; a >= n_base: action a - n_base, reports withheld
        return spaces.Discrete(self.n_base_actions * (2 if self.share else 1))

    def state(self) -> np.ndarray:
        """Global state for a centralised critic: all agents' observations."""
        return np.concatenate([self._obs[a] for a in self.possible_agents])

    # ------------------------------------------------------------------ reset
    def reset(self, seed=None, options=None):
        if seed is not None:
            validate_scenario({**self.sc, "seed": seed})
            self._seed = seed
        # Stable namespaces: 0 target, 1 radar, 2 communication, 3 policy.
        # Derive by index rather than spawn order so population sizes do not
        # shift unrelated streams. Recreate every stream on every reset.
        def make_rng(component, index=0):
            return np.random.default_rng(np.random.SeedSequence(
                self._seed, spawn_key=(component, index)))

        self.rng_targets = [make_rng(0, i) for i in range(len(self.sc["targets"]))]
        self.rng_radars = [make_rng(1, i) for i in range(self.n_radars)]
        self.rng_comm = [make_rng(2, i) for i in range(self.n_radars)]
        # control link (requests to / answers from the radars): own streams, so that
        # report losses draw the same numbers whether or not requests are sent
        self.rng_ctrl = [make_rng(4, i) for i in range(self.n_radars)]
        self.rng_status = [make_rng(5, i) for i in range(self.n_radars)]     # status messages (status.py)
        self.rng_policy = make_rng(3)
        self.rng = self.rng_policy              # legacy policy RNG access
        self.rng_radar = self.rng_radars          # name used by the task-manager / PPI code
        self.agents = list(self.possible_agents)
        self.t = 0.0
        self.step_count = 0
        self.radar_states = [RadarState.initial(p) for p in self.radar_params]
        self.targets, self.motions = [], []
        for i, spec in enumerate(self.sc["targets"]):
            if "target_class" in spec and "motion" not in spec:
                spec = self._plan_class_target(spec, self.rng_targets[i])
            if "target_class" in spec:
                s, m = spawn_class_target(i, spec["target_class"], spec["variant"], self.rng_targets[i],
                                          self.sc["area_radius_m"], position=spec["position"],
                                          velocity=spec["velocity"], motion=spec["motion"],
                                          rcs_dbsm=spec.get("rcs_dbsm"))
            else:
                s, m = spawn_target(i, int(spec["label"]), self.rng_targets[i], self.sc["area_radius_m"],
                                    position=spec.get("position"), velocity=spec.get("velocity"),
                                    motion=spec.get("motion"), target_type=spec.get("target_type"))
            keep_above_ground(s, self.terrain)
            if "motion" in spec:
                s.update_attitude()   # clearance may change an explicit initial vertical velocity
            self.targets.append(s)
            self.motions.append(m)
        tracker_cfg = self.sc.get("tracker", {})
        self.tracker = TrackManager(**tracker_cfg)
        self.local_trackers = ([TrackManager(**tracker_cfg) for _ in range(self.n_radars)]
                               if self.local_tracks else [])
        self.local_eval = [TrackEvaluator(len(self.targets), self.dt) for _ in self.local_trackers]
        self.slots: list = [None] * self.K
        self.frames: list[dict] = []
        self.log = {k: [] for k in ("t", "rmse", "tracked", "false_tracks", "energy", "reports",
                                    "class_acc", "reward", "fairness")}
        self.track_load = np.zeros(self.n_radars)         # cumulative seconds spent tracking per radar
        self.evaluator = TrackEvaluator(len(self.targets), self.dt)   # truth-based metrics, evaluation only
        self._last_reports = []
        # PPI scopes (display only, no random numbers): every radar's own reports before
        # communication, report counts [produced at the radar, received at the centre],
        # and which fused track each local track feeds: (radar, local id) -> (fused id, t)
        self._own_reports = [[] for _ in range(self.n_radars)]
        self._comm = [[0, 0] for _ in range(self.n_radars)]
        # fusion centre's association table (radar, local track) -> system track, built only
        # from delivered reports tagged by the radars (src/core/association.py)
        self.assoc = AssociationTable(**self.sc.get("association", {}))
        self._beam_len = [None] * self.n_radars
        self._beam_track = [None] * self.n_radars      # track a direct TRACK action dwells on
        self.control_stats = {"requests_lost": 0, "answers_lost": 0, "requests_to_silent_radar": 0}
        # local schedulers: used when the centre sends track-update requests (step_requests)
        self.schedulers = [LocalScheduler(p, self.dt, **self.sc.get("scheduler", {})) for p in self.radar_params]
        self.last_answers: dict = {}
        self.step_answers: dict = {}
        # centre's view of the radars: periodic status messages over the lossy link (status.py)
        self.status_board = RadarStatusBoard(self.n_radars, **self.sc.get("status", {}))
        self._status_every = max(1, int(round(self.status_board.period_s / self.dt)))
        for i in range(self.n_radars):                  # start-up handshake: every radar reports once
            self.status_board.receive(make_status(self, i))
        # centre: task-manager decisions -> requests (dispatch.py)
        self.dispatcher = Dispatcher(self)
        self.last_report_counts: dict = {}
        self.track_events = {"info_gain": 0.0, "confirmed_deleted": 0, "newly_confirmed": 0}
        self._update_slots()
        self._obs = {a: self._observe(i) for i, a in enumerate(self.possible_agents)}
        if self.record:
            self._record_frame([])
        self.episode_records = None
        if self.record_episode:
            self._episode_number += 1
            self.episode_records = {
                "metadata": {
                    # Clock + instance + reset counter: identity without RNG draws.
                    "episode_id": f"{time.time_ns():x}-{id(self):x}-{self._episode_number}",
                    # v3 = v2 + per-step radar resources and reward terms
                    "record_schema_version": 3,
                    "config_snapshot": self.config_snapshot(),
                    "agent_ids": list(self.possible_agents),
                    "local_tracks_enabled": self.local_tracks,
                    "completed": False,
                    "recorded_steps": 0,
                    "report_scope": "radar_generated_before_outage_and_communication",
                    "communication_order": ["outage", "bandwidth", "packet_loss", "sharing", "delivery"],
                    "time_convention": "transition step_index identifies its ending state; reports are at end_t_s",
                    "coordinates": "ENU metres; orientation R_WT maps body to world",
                    "state_order": ["px_m", "py_m", "pz_m", "vx_mps", "vy_mps", "vz_mps"],
                    "measurement_order": ["range_m", "azimuth_rad", "elevation_rad", "radial_velocity_mps"],
                    "sentinels": {"fused_radar_id": -1, "missing_truth_id": -1},
                    "target_types": [f"{s.target_class}/{s.variant}" if s.target_class else s.target_type
                                     for s in self.targets],
                    "target_classes": [s.target_class for s in self.targets],
                    "target_variants": [s.variant for s in self.targets],
                    # class_label in truth rows: 0 uav, 1 aircraft, 2 missile (target_classes_v1)
                    # or the legacy 4-class behaviour labels (legacy_behaviour_v1)
                    "label_space": ("target_classes_v1" if any(s.target_class for s in self.targets)
                                    else "legacy_behaviour_v1"),
                    # meaning of action 2+k: "stable" = a track keeps slot k while it stays in the
                    # table (_update_slots); records without it re-sorted the table every step
                    "slot_assignment": SLOT_ASSIGNMENT,
                },
                **{key: [] for key in ("states", "truth", "reports", "annotations", "tracks", "transitions",
                                       "communication", "deliveries", "radar_resources", "reward_terms")},
            }
            self._record_episode_state()
        return dict(self._obs), {a: {} for a in self.agents}

    # ------------------------------------------------------------------ step
    def step_requests(self, requests: dict):
        """Task-manager interface: ``requests`` maps radar index -> list of
        ``scheduler.Request``.  Each radar's local scheduler answers the requests
        (``self.last_answers``) and chooses its own look for this step; the centre
        never sets a radar mode.  Returns the same tuple as :meth:`step`."""
        t_next = self.t + self.dt
        # Requests carry their own track snapshot (scheduler.Request.for_track); the
        # radars never see the centre's track table.  Requests and answers travel on the
        # same lossy link as the reports (stress.comm_drop_prob): a lost request never
        # reaches the radar, a lost answer never reaches the centre.
        # step_answers: answers the centre received in this step (rewards); last_answers:
        # the last answers received from each radar, kept until new ones arrive (the
        # observation; a 1-s decision spans two 0.5-s steps, the second without requests)
        drop = self.sc["stress"].get("comm_drop_prob", 0.0)
        self.step_answers, looks = {}, {}
        for i, sch in enumerate(self.schedulers):
            st = self.radar_states[i]
            # requests come from the centre's Dispatcher (snapshot, local track number,
            # deadline); this method only carries them to the radars and back
            sent = list(requests.get(i, []))
            local = ({tr.id: tr for tr in self.local_trackers[i].tracks}, self.t) if self.local_trackers else None
            if sent and self.rng_ctrl[i].random() < drop:
                self.control_stats["requests_lost"] += len(sent)
                sent = []
            if st.online:
                answers = sch.submit(self.t, sent, st, local=local)
            else:                                        # a failed radar receives and answers nothing:
                self.control_stats["requests_to_silent_radar"] += len(sent)   # the centre sees silence
                answers = []
            if answers and self.rng_ctrl[i].random() < drop:
                self.control_stats["answers_lost"] += len(answers)
                answers = []
            self.step_answers[i] = answers
            self.dispatcher.note_answers(i, answers)
            if answers or i not in self.last_answers:
                self.last_answers[i] = answers
            looks[i] = sch.next_action(t_next, st, local=local)
        served = {i: sch.last_served for i, sch in enumerate(self.schedulers) if sch.last_served is not None}
        out = self.step({a: 1 for a in self.agents}, radar_actions=looks)
        # requested dwells: did the radar detect the track it was asked to look at?
        alive = {tr.id: tr for tr in self.tracker.tracks}
        for i, tid in served.items():
            if tid in alive:
                tr = alive[tid]
                tr.record_dwell(i, self.t, tr.updated_by.get(i) == self.t)
        return out

    def scheduler_summary(self) -> dict:
        """Request statistics of all local schedulers (empty if no request was sent)."""
        tot = {}
        for sch in self.schedulers:
            for k, v in sch.summary().items():
                if k != "reasons":
                    tot[k] = tot.get(k, 0) + v
        n = tot.get("requests", 0)
        if n == 0:
            return {}
        return {
            "requests_per_step": n / max(self.step_count, 1),
            "request_accept_rate": tot["accepted"] / n,
            "request_delay_rate": tot["delayed"] / n,
            "request_partial_rate": tot["partial"] / n,
            "request_reject_rate": tot["rejected"] / n,
            "request_expired_rate": tot["expired"] / n,
            # served requests aimed with the radar's own fresher local track (association table)
            "request_aimed_local_rate": tot["aimed_local"] / max(tot["served"], 1),
        }

    def step(self, actions: dict, radar_actions: dict | None = None):
        """``radar_actions`` (radar index -> (RadarAction, beam length)) overrides the
        decoded agent actions; it is used by :meth:`step_requests`."""
        start_t = self.t
        self.t += self.dt
        self.step_count += 1
        stress = self.sc["stress"]

        for s, m in zip(self.targets, self.motions):
            advance(s, m, self.dt, terrain=self.terrain)
        self.tracker.predict(self.dt)
        for lt in self.local_trackers:
            lt.predict(self.dt)

        fail = stress.get("fail_radar")
        if fail is not None and self.t >= stress.get("fail_time_s", 0.0):
            self.radar_states[int(fail)].online = False

        all_reports, energy, at_radar = [], 0.0, {}
        step_traces = {} if self.record_episode else None
        self.withheld = 0
        for i, (p, st) in enumerate(zip(self.radar_params, self.radar_states)):
            a = int(actions.get(self.possible_agents[i], 1))
            shared = a < self.n_base_actions
            if radar_actions is not None and i in radar_actions:
                act, self._beam_len[i] = radar_actions[i]
            else:
                act = self._decode_action(i, a % self.n_base_actions)
            reports, _ = radar_step(self.targets, act, st, p, self.dt, self.rng_radars[i], radar_index=i,
                                    terrain=self.terrain)
            direct = radar_actions is None or i not in radar_actions
            if direct and self._beam_track[i] is not None and st.mode in (Mode.TRACK, Mode.INTERLEAVED):
                self.schedulers[i].note_dwell(self._beam_track[i], self.t)   # holds a tracking channel
            traces = self._record_episode_reports(i, reports) if self.record_episode else None
            if step_traces is not None:
                step_traces.update(traces)
            if self._in_outage(i):
                _finish_reports(traces, reports, "outage_suppressed")
                reports = []                     # radar transmits but detects nothing (e.g. jamming)
            at_radar[i] = reports
            if self.local_trackers:
                # the radar's own association first: its local tracker takes the reports, and
                # every report it sends carries the number of the local track it updated
                for d, lid in zip(reports, self.local_trackers[i].process(
                        self.t, _tracker_reports(reports), self.radar_params)):
                    d["local_track_id"] = lid
            energy += st.last_energy_used_j / p.e_max_j
            if st.mode in (Mode.TRACK, Mode.INTERLEAVED):
                self.track_load[i] += p.profiles[st.mode].dwell_s
            # communication model: bandwidth cap then random packet loss
            cap = stress.get("max_reports_per_radar")
            if cap is not None and len(reports) > cap:
                ranked = sorted(reports, key=lambda d: -d["signal_quality"])
                _finish_reports(traces, ranked[cap:], "bandwidth_dropped")
                reports = ranked[:cap]
            if self.rng_comm[i].random() < stress.get("comm_drop_prob", 0.0):
                _finish_reports(traces, reports, "packet_lost")
                reports = []
            if not shared:                       # radar keeps its reports (local track only)
                self.withheld += len(reports)
                _finish_reports(traces, reports, "sharing_withheld")
                reports = []
            all_reports.extend(reports)
        self._last_reports = all_reports
        self.last_report_counts = {}                       # reports per radar that reached the centre
        for d in all_reports:
            self.last_report_counts[d["radar"]] = self.last_report_counts.get(d["radar"], 0) + 1
        self.evaluator.detections(self.targets, self.radar_params, self.radar_states, at_radar, self.terrain)

        if self.record_episode:
            _finish_reports(step_traces, all_reports, "delivered")
            for index, report in enumerate(all_reports):
                trace = step_traces[id(report)]
                self.episode_records["deliveries"].append({
                    "step_index": self.step_count, "t_s": self.t, "radar_id": trace["radar_id"],
                    "report_id": trace["report_id"], "delivery_index": index,
                })
        # truth-free track events of this step (used by the task-manager reward)
        logdet = lambda tr: float(np.linalg.slogdet(tr.ekf.P[:3, :3])[1])
        pre = {tr.id: (logdet(tr), tr.confirmed) for tr in self.tracker.tracks}
        fused_ids = self.tracker.process(self.t, _tracker_reports(all_reports), self.radar_params)
        for d, fid in zip(all_reports, fused_ids):       # centre: evidence local track -> system track
            if fid is not None and d.get("local_track_id") is not None:
                self.assoc.observe(d["radar"], d["local_track_id"], fid, self.t)
        post = {tr.id: tr for tr in self.tracker.tracks}
        self.track_events = {
            # reduction of log det of the position covariance by this step's updates (nats)
            "info_gain": sum(max(0.0, pre[k][0] - logdet(tr)) for k, tr in post.items() if k in pre),
            "confirmed_deleted": sum(1 for k, (_, c) in pre.items() if c and k not in post),
            "newly_confirmed": sum(1 for k, tr in post.items() if tr.confirmed and not pre.get(k, (0, False))[1]),
        }
        self._update_ppi(at_radar, all_reports)
        self._update_channels()
        self._publish_status()
        if self.classifier is not None and self.step_count % 4 == 0:      # every 2 s
            probs = self.classifier.classify_tracks(self.tracker.tracks)
            for tr in self.tracker.tracks:
                if tr.id in probs:
                    tr.class_probs = accumulate(tr.class_probs, probs[tr.id])
        self._update_slots()

        match = self.match_targets()
        events = self.evaluator.tracks(self.targets, self.radar_params, self.radar_states, match,
                                       {tr.id for tr in self.tracker.tracks}, self.terrain)
        for i, (lt, ev) in enumerate(zip(self.local_trackers, self.local_eval)):
            ev.tracks(self.targets, [self.radar_params[i]], [self.radar_states[i]], self.match_targets(lt),
                      {tr.id for tr in lt.tracks}, self.terrain)
        reward, metrics, reward_terms = self._team_reward(energy, match, events)
        for k, v in metrics.items():
            self.log[k].append(v)
        self.log["t"].append(self.t)
        self.log["reward"].append(reward)

        self._obs = {a: self._observe(i) for i, a in enumerate(self.possible_agents)}
        done = self.step_count >= self.max_steps
        rewards = {a: reward for a in self.agents}
        terms = {a: False for a in self.agents}
        truncs = {a: done for a in self.agents}
        infos = {a: {"metrics": metrics} for a in self.agents}
        if self.record:
            self._record_frame(all_reports)
        if self.record_episode:
            self._record_episode_state()
            names = self.possible_agents
            self.episode_records["transitions"].append({
                "step_index": self.step_count, "start_t_s": start_t, "end_t_s": self.t,
                "requested_actions": np.array([int(actions.get(a, 1)) for a in names], dtype=np.int64).copy(),
                "action_present": np.array([a in actions for a in names], dtype=bool).copy(),
                "rewards": np.array([rewards[a] for a in names], dtype=np.float64).copy(),
                "terminations": np.array([terms[a] for a in names], dtype=bool).copy(),
                "truncations": np.array([truncs[a] for a in names], dtype=bool).copy(),
            })
            self._record_episode_resources(reward_terms, reward)
            self.episode_records["metadata"].update(completed=done, recorded_steps=self.step_count)
        if done:
            self.agents = []
        return dict(self._obs), rewards, terms, truncs, infos

    def _record_episode_reports(self, radar_id, reports):
        traces = {}
        for index, report in enumerate(reports):
            report_id = f"{self.step_count}:{radar_id}:{index}"
            self.episode_records["reports"].append({
                "step_index": self.step_count, "t_s": self.t,
                "radar_id": radar_id, "report_id": report_id,
                "z": report["z"].copy(), "R": report["measurement_covariance"].copy(),
                "world_xyz": report["world_xyz"].copy(),
                **{k: report[k] for k in ("snr_db", "signal_quality", "detection_probability",
                                         "doppler_hz", "detection_valid")},
            })
            self.episode_records["annotations"].append({
                "report_id": report_id,
                "truth_id": report["truth_id"] if report["truth_id"] is not None else -1,
                "is_false_alarm": bool(report["is_false_alarm"]),
            })
            trace = {"step_index": self.step_count, "t_s": self.t,
                     "radar_id": radar_id, "report_id": report_id, "final_status": "pending"}
            self.episode_records["communication"].append(trace)
            # Sidecar lookup only: never add record IDs or labels to sensor inputs.
            traces[id(report)] = trace
        return traces

    def _record_episode_resources(self, terms, reward):
        """Radar resource state after this step's look, and the unweighted team-reward terms."""
        stamp = {"step_index": self.step_count, "t_s": self.t}
        for i, (p, st) in enumerate(zip(self.radar_params, self.radar_states)):
            self.episode_records["radar_resources"].append({
                **stamp, "radar_id": i, "mode": int(st.mode), "online": bool(st.online),
                "energy_j": float(st.energy_j), "heat_k": float(st.heat_k),
                "energy_used_j": float(st.last_energy_used_j), "dwell_s": float(st.last_dwell_s),
                "time_remaining_frac": float(st.time_remaining_frac),
                "channels_free": int(st.channels_free), "n_beams": len(st.last_beams),
                "track_load_s": float(self.track_load[i]),
            })
        self.episode_records["reward_terms"].append({**stamp, **{k: float(v) for k, v in terms.items()},
                                                     "reward": float(reward)})

    def _record_episode_state(self):
        stamp = {"step_index": self.step_count, "t_s": self.t}
        self.episode_records["states"].append(dict(stamp))
        for target in self.targets:
            self.episode_records["truth"].append({
                **stamp, "target_id": target.id, "class_label": target.label,
                "p": target.p.copy(), "v": target.v.copy(), "orientation": target.R_WT.copy(),
            })
        sources = [("fused", -1, self.tracker)] + [
            ("local", i, tracker) for i, tracker in enumerate(self.local_trackers)]
        for source, radar_id, tracker in sources:
            for track in tracker.tracks:
                status = "confirmed" if track.confirmed else "tentative"
                if track.last_update_t < self.t:
                    status += "_coasting"
                self.episode_records["tracks"].append({
                    **stamp, "source": source, "radar_id": radar_id, "track_id": track.id,
                    "x": track.x.copy(), "P": track.P.copy(), "confirmed": bool(track.confirmed),
                    "status": status, "hits": track.hits,
                    "born_t_s": track.born_t, "last_update_t_s": track.last_update_t,
                })

    # ------------------------------------------------------------------ helpers
    def _update_ppi(self, at_radar: dict, delivered: list):
        """Bookkeeping for the PPI scopes: each radar's own reports, how many
        reached the fusion centre, and which fused track every local track
        feeds (the fused track updated by the same report)."""
        self._own_reports = [list(at_radar.get(i, [])) for i in range(self.n_radars)]
        recv = [0] * self.n_radars
        for d in delivered:
            recv[d["radar"]] += 1
        self._comm = [[len(self._own_reports[i]), recv[i]] for i in range(self.n_radars)]
        self.assoc.prune(self.t, {tr.id for tr in self.tracker.tracks})

    def _publish_status(self):
        """Every status period each live radar sends its status over the lossy link."""
        if self.step_count % self._status_every:
            return
        drop = self.sc["stress"].get("comm_drop_prob", 0.0)
        for i, st in enumerate(self.radar_states):
            if not st.online:
                continue                                  # a failed radar is silent
            self.status_board.stats["sent"] += 1
            if self.rng_status[i].random() < drop:
                self.status_board.stats["lost"] += 1
                continue
            self.status_board.receive(make_status(self, i))

    def link_of(self, radar: int, local_id: int):
        """System track linked to this radar's local track in the centre's association table."""
        return self.assoc.fused_of(radar, local_id)

    def _in_outage(self, i: int) -> bool:
        """Scenario-defined detection outages: ``stress.outages`` = [[radar | "all", t0, t1], ...]."""
        for r, t0, t1 in self.sc["stress"].get("outages") or []:
            if (r == "all" or int(r) == i) and t0 <= self.t < t1:
                return True
        return False

    def _decode_action(self, i: int, a: int) -> RadarAction:
        self._beam_len[i] = None
        self._beam_track[i] = None
        if a == 0:
            return RadarAction(Mode.IDLE)
        if a == 1:
            return RadarAction(Mode.SEARCH)
        mode = Mode.TRACK
        k = a - 2
        if self.interleaved and k >= self.K:
            mode, k = Mode.INTERLEAVED, k - self.K
        tr = self.slots[k] if 0 <= k < self.K else None
        if tr is None:
            return RadarAction(Mode.SEARCH)          # empty slot -> fall back to search
        p = self.radar_params[i]
        meas = geo.measure(tr.x[:3], tr.x[3:], p.pos, p.heading)
        if not in_coverage(p, tr):
            return RadarAction(Mode.SEARCH)          # outside this radar's coverage (radar.in_coverage)
        self._beam_len[i] = float(meas[0]) * 1.15
        self._beam_track[i] = tr.id
        return RadarAction(mode, beam=(meas[1], meas[2]))

    def _update_slots(self):
        """Shared track table with stable slots.  Which tracks get a slot is
        unchanged: the K first by (confirmed first, then the most uncertain).
        A track keeps its slot as long as it stays in the table; new entries
        take the freed slots in that priority order.  So "slot k" means the
        same track for every agent *and* from one step to the next -- before,
        the table was re-sorted every step and a slot pointed to another live
        track in roughly a quarter to 40 % of the steps, so "action 2+k" kept
        changing meaning under the agent."""
        chosen = sorted(self.tracker.tracks, key=lambda t: (not t.confirmed, -t.ekf.pos_std))[: self.K]
        by_id = {t.id: t for t in chosen}
        prev = getattr(self, "slots", None) or [None] * self.K
        slots = [by_id.get(t.id) if t is not None else None for t in prev[: self.K]]
        slots += [None] * (self.K - len(slots))
        placed = {t.id for t in slots if t is not None}
        free = (k for k in range(self.K) if slots[k] is None)
        for t in chosen:
            if t.id not in placed:
                slots[next(free)] = t
        self.slots = slots

    def _update_channels(self):
        # one definition of a held tracking channel, the scheduler's: queued requests and
        # tracks this radar dwelt on recently (scheduler.CHANNEL_HOLD_S); the scheduler
        # limits its queue by the same count
        for st, sch in zip(self.radar_states, self.schedulers):
            st.channels_free = sch.channels_free(self.t)

    def _observe(self, i: int) -> np.ndarray:
        p, st = self.radar_params[i], self.radar_states[i]
        blocks = []
        for tr in self.slots:
            if tr is None:
                blocks.append(np.zeros(SLOT_FEATURES))
                continue
            r, a, e, rdot = geo.measure(tr.x[:3], tr.x[3:], p.pos, p.heading)
            in_fov = float(abs(a) <= np.deg2rad(p.fov_az_deg) and r <= p.r_max_m)
            snr_pred = 10 * np.log10(max(1e-12, float(snr_linear(r, 0.1, antenna_gain(0, 0, p), p,
                                                                 p.profiles[Mode.TRACK].n_pulses))))
            cp = tr.class_probs.max() if tr.class_probs is not None else 1.0 / len(CLASS_NAMES)
            blocks.append(np.array([
                1.0, r / p.r_max_m, np.sin(a), np.cos(a), e, rdot / 300.0,
                np.log10(1 + tr.ekf.pos_std) / 3.0, float(tr.confirmed),
                min(1.0, (self.t - tr.last_update_t) / 10.0), in_fov, snr_pred / 30.0, cp,
            ]))
        # [idle, search, track, offline]; an interleaved look sets search and track
        mode_1h = np.array([0.0, 1.0, 1.0, 0.0]) if st.mode == Mode.INTERLEAVED else np.eye(4)[int(st.mode)]
        own = np.concatenate([resource_vector(st, p, p.profiles[Mode.TRACK].total_dwell_s),
                              mode_1h, [float(st.online), self.step_count / self.max_steps]])
        return np.concatenate(blocks + [own]).astype(np.float32)

    def match_targets(self, tracker=None):
        """Greedy truth-to-track assignment (evaluation only); fused tracker by default."""
        confirmed = (tracker or self.tracker).confirmed
        pairs = []
        for ti, tgt in enumerate(self.targets):
            for k, tr in enumerate(confirmed):
                d = np.linalg.norm(tr.x[:3] - tgt.p)
                if d < 3 * tr.ekf.pos_std + 500.0:
                    pairs.append((d, ti, k))
        pairs.sort()
        used_t, used_k, out = set(), set(), {}
        for d, ti, k in pairs:
            if ti in used_t or k in used_k:
                continue
            used_t.add(ti)
            used_k.add(k)
            out[ti] = confirmed[k]
        return out

    def _team_reward(self, energy: float, match: dict, events: dict):
        w = self.sc["reward"]
        n = len(self.targets)
        errs, cls_gain, cls_hits = [], [], []
        for ti, tr in match.items():
            tgt = self.targets[ti]
            errs.append(np.linalg.norm(tr.x[:3] - tgt.p))
            # the classifier predicts UAV / aircraft / missile; legacy behaviour labels (A-D)
            # are another label space and are not scored
            if tr.class_probs is not None and tgt.target_class is not None:
                cls_gain.append(tr.class_probs[tgt.label] - 1.0 / len(CLASS_NAMES))
                cls_hits.append(float(np.argmax(tr.class_probs) == tgt.label))
        err_term = np.mean([min(3.0, e / w["err_scale_m"]) for e in errs]) if errs else 3.0
        miss = (n - len(match)) / max(n, 1)
        false_tracks = len(self.tracker.confirmed) - len(match)
        fair = jain_fairness(self.track_load)
        r = (-w["w_track"] * err_term - w["w_miss"] * miss
             - w.get("w_fair", 0.0) * (1.0 - fair)
             + w["w_class"] * (np.mean(cls_gain) if cls_gain else 0.0)
             - w["w_cost"] * energy / max(self.n_radars, 1) * 10
             - w["w_false"] * false_tracks
             # continuity (main objective): targets that lost their track after being
             # tracked, and fused tracks deleted by the tracker this step
             - w.get("w_interrupt", 0.0) * events["interrupted"] / max(n, 1)
             - w.get("w_loss", 0.0) * events["track_losses"]
             # communication cost: reports sent to the fusion centre per radar
             - w.get("w_comm", 0.0) * len(self._last_reports) / max(self.n_radars, 1))
        # unweighted terms; reward = sum(sign * weight * term), see REWARD_TERMS
        terms = {
            "err_term": float(err_term), "miss": float(miss), "unfairness": float(1.0 - fair),
            "class_gain": float(np.mean(cls_gain)) if cls_gain else 0.0,
            "energy_cost": float(energy / max(self.n_radars, 1) * 10), "false_tracks": float(false_tracks),
            "interrupted": float(events["interrupted"] / max(n, 1)), "track_losses": float(events["track_losses"]),
            "comm_reports": float(len(self._last_reports) / max(self.n_radars, 1)),
        }
        metrics = {
            "rmse": float(np.sqrt(np.mean(np.square(errs)))) if errs else np.nan,
            "tracked": len(match) / max(n, 1),
            "false_tracks": false_tracks,
            "energy": energy,
            "reports": len(self._last_reports),
            "class_acc": float(np.mean(cls_hits)) if cls_hits else np.nan,
            "fairness": fair,
        }
        return float(r), metrics, terms

    # ------------------------------------------------------------------ recording for the UI
    @staticmethod
    def _link(p, tgt):
        r = float(np.linalg.norm(tgt.p - p.pos))
        sig = float(tgt.rcs.mean_rcs(incidence_in_body(p.pos, tgt.p, tgt.R_WT)))
        chi = float(snr_linear(r, sig, antenna_gain(0, 0, p), p, p.profiles[Mode.TRACK].n_pulses))
        return [round(r), round(sig, 4), round(10 * np.log10(max(chi, 1e-30)), 1)]

    def _record_frame(self, reports):
        r1 = lambda a: [round(float(x), 1) for x in a]
        radars = []
        for i, (p, st) in enumerate(zip(self.radar_params, self.radar_states)):
            blen = self._beam_len[i] if st.mode in (Mode.TRACK, Mode.INTERLEAVED) else None
            radars.append({
                "len": round(blen) if blen else None,
                "mode": int(st.mode), "online": bool(st.online),
                "beams": [[round(float(a), 4), round(float(e), 4)] for a, e in st.last_beams],
                "energy": round(st.energy_j / p.e_max_j, 3),
                "heat": round(1 - np.clip((st.heat_k - p.h_ambient_k) / (p.h_max_k - p.h_ambient_k), 0, 1), 3),
                # per target: 0 out of coverage, 1 line of sight, 2 hidden by terrain
                "los": [los_status(s, p, self.terrain) if st.online else 0 for s in self.targets],
                # per target: [range m, mean RCS at this aspect m², SNR dB of a boresight track dwell]
                "link": [self._link(p, s) for s in self.targets],
            })
        tracks = []
        for tr in self.tracker.tracks:
            cp = tr.class_probs
            tracks.append({
                "id": tr.id, "p": r1(tr.x[:3]), "v": r1(tr.x[3:]),
                "sig": round(tr.ekf.pos_std, 1), "conf": bool(tr.confirmed),
                "cls": int(np.argmax(cp)) if cp is not None else -1,
                "pc": round(float(np.max(cp)), 3) if cp is not None else 0.0,
                # class probabilities (classifier order, D.classes), for the PPI pop-up
                "probs": [round(float(x), 3) for x in cp] if cp is not None else None,
                # radars whose reports updated this fused track in the last 3 s
                "by": sorted(r for r, tt in tr.updated_by.items() if self.t - tt <= 3.0),
            })
        self.frames.append({
            "t": round(self.t, 2),
            "radars": radars,
            "targets": [{"id": s.id, "label": s.label, "p": r1(s.p), "v": r1(s.v)} for s in self.targets],
            "tracks": tracks,
            "dets": [r1(d["world_xyz"]) + [int(d["is_false_alarm"]), d["radar"]] for d in reports],
            # confirmed local (single-radar) tracks per radar, for per-radar displays
            "ltracks": [[{"id": tr.id, "p": r1(tr.x[:3]), "v": r1(tr.x[3:]), "sig": round(tr.ekf.pos_std, 1),
                          "fid": self.link_of(i, tr.id)} for tr in lt.confirmed]
                        for i, lt in enumerate(self.local_trackers)],
            # PPI scopes: every radar's own reports (also those not delivered) and the
            # report count per radar [produced at the radar, received by the fusion centre]
            "own": [[r1(d["world_xyz"]) + [int(d["is_false_alarm"])] for d in reps] for reps in self._own_reports],
            "comm": [list(c) for c in self._comm],
        })


# reward term -> (weight key, sign): reward = sum(sign * w[key] * term); class_gain is a bonus
REWARD_TERMS = {
    "err_term": ("w_track", -1.0), "miss": ("w_miss", -1.0), "unfairness": ("w_fair", -1.0),
    "class_gain": ("w_class", 1.0), "energy_cost": ("w_cost", -1.0), "false_tracks": ("w_false", -1.0),
    "interrupted": ("w_interrupt", -1.0), "track_losses": ("w_loss", -1.0), "comm_reports": ("w_comm", -1.0),
}


def _finish_reports(traces, reports, status):
    """Only surviving reports reach the next filter; finish each exactly once."""
    if traces is not None:
        for report in reports:
            trace = traces[id(report)]
            if trace["final_status"] != "pending":
                raise ValueError(f"report {trace['report_id']} already has a final status")
            trace["final_status"] = status


def _tracker_reports(reports):
    """Estimator inputs exclude simulation-only labels; scoring keeps originals."""
    return [{k: v for k, v in report.items() if k not in ("truth_id", "is_false_alarm")}
            for report in reports]


_TERRAIN_CACHE: dict = {}


def _cached_terrain(sc: dict):
    """Build (or reuse) the terrain of a scenario; training creates many envs."""
    spec = sc.get("terrain", {"source": "flat"})
    key = (sc["site"]["lat"], sc["site"]["lon"], str(spec), sc.get("seed", 0))
    if key not in _TERRAIN_CACHE:
        _TERRAIN_CACHE[key] = build_terrain(sc["site"], spec, seed=sc.get("seed", 0))
    return _TERRAIN_CACHE[key]


def jain_fairness(x) -> float:
    """Jain's fairness index (sum x)^2 / (n sum x^2) of the per-radar tracking
    load: 1 = perfectly balanced, 1/n = one radar does all the tracking."""
    x = np.asarray(x, float)
    if x.sum() <= 0:
        return 1.0
    return float(x.sum() ** 2 / (len(x) * np.sum(x ** 2)))
