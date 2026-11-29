"""Local radar scheduler: answers the fusion centre's track-update requests.

The fusion centre (later: the RL task manager) does not set radar modes.  It
sends *requests* ("update track j, with this priority, before this time") and
each radar's own scheduler decides, with deterministic rules, how to answer
and what to do in each step:

* ACCEPTED -- served in the next step with a full track dwell;
* DELAYED  -- queued and served in a later step, still before the deadline;
* PARTIAL  -- served, but with the shorter INTERLEAVED dwell (search sweep +
  short track dwell) because the radar cannot afford a full track dwell now
  (energy or heat), so the update is less accurate;
* REJECTED -- not served, with a reason: radar offline, no track state in the
  request, track outside this radar's coverage, no free tracking channel,
  deadline cannot be met, or not enough energy / heat margin even for the
  short dwell.

A request carries the track as the centre knew it when sending it (state,
covariance, time).  The radar never reads the centre's track table: it predicts
that snapshot forward (constant velocity) to check coverage and to point the
beam, and it learns nothing about later track updates or deletions -- a queued
request leaves the queue only when it is served or its deadline passes.

The centre also names the radar's own local track for that system track
(``local_track_id``, from its association table, src/core/association.py).  If
the radar's local track has a newer measurement than the centre's track had
when the snapshot was taken, the radar aims with its own, fresher estimate;
otherwise with the snapshot.

Tracking channels (``RadarParams.c_max``): a channel is held by every queued
request and by every track this radar dwelt on in the last ``CHANNEL_HOLD_S``
seconds (also dwells chosen directly by a MARL agent, see ``note_dwell``).
The same count limits the queue and is reported as ``channels_free``.

Scheduling rule: one dwell per step, earliest deadline first (ties: higher
priority first, then older request).  Every ``search_period``-th step is
reserved for search so that a busy radar keeps surveying for new targets
(the same reservation as the ``central_greedy`` baseline).  A request whose
deadline passes in the queue, or whose track is deleted by the tracker,
expires.  The queue length is limited by the radar's tracking channels
(``RadarParams.c_max``).  This follows the priority / time-budget scheduling
of multifunction radars (MathWorks, "Adaptive tracking of maneuvering targets
with managed radar") at the abstraction level of this simulator.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from . import geometry as geo
from .modes import INTERLEAVE_SEARCH_BEAMS, Mode
from .radar import RadarAction, RadarParams, RadarState

CHANNEL_HOLD_S = 3.0                  # a track dwelt on this recently still holds a channel


class Response(str, Enum):
    ACCEPTED = "accepted"
    DELAYED = "delayed"
    PARTIAL = "partial"
    REJECTED = "rejected"


@dataclass
class Request:
    """A track-update request from the fusion centre to one radar, with the track
    as the centre knew it when sending (``x`` [p, v] ENU, ``P``, at ``t_state``)."""
    track_id: int
    deadline_s: float                 # latest simulation time at which the update is useful
    priority: float = 1.0             # larger = more important
    issued_t: float = 0.0
    x: np.ndarray | None = None       # track state snapshot (6,)
    P: np.ndarray | None = None       # its covariance (6, 6)
    t_state: float | None = None      # time of the snapshot (default: issued_t)
    local_track_id: int | None = None  # the radar's own track for it (centre's association table)
    t_update: float | None = None     # last measurement update of the centre's track (snapshot age)

    @classmethod
    def for_track(cls, tr, t: float, deadline_s: float, priority: float = 1.0) -> "Request":
        """Request for track ``tr`` sent at time ``t``, carrying a copy of its current estimate."""
        P = getattr(tr, "P", None)
        return cls(tr.id, deadline_s=deadline_s, priority=priority, issued_t=t,
                   x=np.array(tr.x, float).copy(), P=None if P is None else np.array(P, float).copy(),
                   t_state=t, t_update=getattr(tr, "last_update_t", None))

    def predicted(self, t: float) -> np.ndarray:
        """Constant-velocity prediction of the snapshot to time ``t``."""
        t0 = self.issued_t if self.t_state is None else self.t_state
        x = np.asarray(self.x, float)
        return np.concatenate([x[:3] + x[3:] * (t - t0), x[3:]])


def _cv(x, dt: float) -> np.ndarray:
    x = np.asarray(x, float)
    return np.concatenate([x[:3] + x[3:] * dt, x[3:]])


def aim_state(req: Request, t: float, local=None) -> tuple[np.ndarray, str]:
    """State to aim at for ``req`` at time ``t`` and its source ("local" / "snapshot").

    ``local`` = (radar's local tracks by id, time of their states) or None.  The
    local track named by the request is used when its last measurement is newer
    than the last measurement behind the centre's snapshot (``t_update``; the
    snapshot time if unknown): the radar then holds evidence the centre lacks,
    e.g. a report lost on the link or one that arrived after the request."""
    t0 = req.t_update if req.t_update is not None else (req.issued_t if req.t_state is None else req.t_state)
    if local is not None and req.local_track_id is not None:
        tracks, t_local = local
        lt = tracks.get(req.local_track_id)
        if lt is not None and lt.last_update_t > t0 + 1e-9:
            return _cv(lt.x, t - t_local), "local"
    return req.predicted(t), "snapshot"


@dataclass
class Answer:
    request: Request
    response: Response
    reason: str = ""
    planned_t: float | None = None    # when the scheduler expects to serve it


@dataclass
class _Queued:
    req: Request
    partial: bool


def _coverable(p: RadarParams, tr) -> bool:
    """``tr``: a track (anything with a state ``x`` [p, v]) or such a state vector."""
    x = tr if isinstance(tr, np.ndarray) else tr.x
    r, a, e, _ = geo.measure(x[:3], x[3:], p.pos, p.heading)
    return (abs(a) <= np.deg2rad(p.fov_az_deg) and p.r_min_m <= r <= p.r_max_m
            and np.deg2rad(p.el_min_deg) <= e <= np.deg2rad(p.el_max_deg))


def dwell_affordable(p: RadarParams, s: RadarState, mode: Mode) -> bool:
    """Same feasibility test as ``radar_step`` (energy and heat after the dwell)."""
    if mode == Mode.TRACK:
        dwell = p.profiles[Mode.TRACK].dwell_s
    else:
        dwell = (INTERLEAVE_SEARCH_BEAMS * p.profiles[Mode.SEARCH].dwell_s
                 + p.profiles[Mode.INTERLEAVED].dwell_s)
    cost = p.pt_w * dwell / p.efficiency + p.e_processing_j
    return cost <= s.energy_j and s.heat_k + p.thermal_a * p.pt_w * dwell <= p.h_max_k


@dataclass
class LocalScheduler:
    params: RadarParams
    dt: float
    search_period: int = 3            # every n-th step is a search step (0 = no reservation)
    low_energy_frac: float = 0.15     # below this the radar rests when it has nothing to serve
    queue: list = field(default_factory=list)
    step_index: int = 0
    counts: dict = field(default_factory=lambda: {r.value: 0 for r in Response}
                         | {"expired": 0, "served": 0, "aimed_local": 0, "aimed_snapshot": 0})
    reasons: dict = field(default_factory=dict)
    last_served: int | None = None    # track id served in the last step (None: search / idle)
    dwelt: dict = field(default_factory=dict)   # track id -> time of this radar's last dwell on it

    # -------------------------------------------------------------- requests
    def _is_search_step(self, k: int) -> bool:
        return self.search_period > 0 and k % self.search_period == 0

    def _order(self, items):
        return sorted(items, key=lambda q: (q.req.deadline_s, -q.req.priority, q.req.issued_t))

    def _planned_times(self, t: float, items) -> dict:
        """Simulate the queue: time at which each queued request would be served."""
        out, k, now = {}, self.step_index + 1, t
        for q in self._order(items):
            now += self.dt
            while self._is_search_step(k):
                k += 1
                now += self.dt
            out[id(q)] = now
            k += 1
        return out

    # -------------------------------------------------------------- channels
    def note_dwell(self, track_id: int, t: float) -> None:
        """Record a dwell on ``track_id`` (a served request or a direct TRACK action)."""
        self.dwelt[track_id] = t

    def _held(self, t: float, exclude=None) -> set:
        recent = {k for k, ts in self.dwelt.items() if t - ts < CHANNEL_HOLD_S - 1e-9}
        return ({q.req.track_id for q in self.queue} | recent) - {exclude}

    def channels_free(self, t: float) -> int:
        return max(0, self.params.c_max - len(self._held(t)))

    def submit(self, t: float, requests, state: RadarState, local=None) -> list[Answer]:
        """``local``: (this radar's local tracks by id, their state time) or None."""
        answers = []
        for req in requests:
            ans = self._submit_one(t, req, state, local)
            self.counts[ans.response.value] += 1
            if ans.response == Response.REJECTED:
                self.reasons[ans.reason] = self.reasons.get(ans.reason, 0) + 1
            answers.append(ans)
        return answers

    def _reject(self, req, reason):
        return Answer(req, Response.REJECTED, reason)

    def _submit_one(self, t, req: Request, state: RadarState, local=None) -> Answer:
        p = self.params
        if not state.online:
            return self._reject(req, "offline")
        if req.x is None:
            return self._reject(req, "no_track_state")
        if not _coverable(p, aim_state(req, t, local)[0]):
            return self._reject(req, "out_of_coverage")
        partial = not dwell_affordable(p, state, Mode.TRACK)
        if partial and not dwell_affordable(p, state, Mode.INTERLEAVED):
            return self._reject(req, "resources")
        # a new request for a track already queued replaces the old one (and keeps its channel)
        others = [q for q in self.queue if q.req.track_id != req.track_id]
        if len(self._held(t, exclude=req.track_id)) >= p.c_max:
            return self._reject(req, "no_free_channel")
        new = _Queued(req, partial)
        plan = self._planned_times(t, others + [new])
        if plan[id(new)] > req.deadline_s + 1e-9:
            return self._reject(req, "deadline")
        self.queue = others + [new]
        if partial:
            resp = Response.PARTIAL
        elif plan[id(new)] <= t + self.dt + 1e-9:
            resp = Response.ACCEPTED
        else:
            resp = Response.DELAYED
        return Answer(req, resp, planned_t=plan[id(new)])

    # -------------------------------------------------------------- one step
    def next_action(self, t: float, state: RadarState, local=None) -> tuple[RadarAction, float | None]:
        """Action for the step that ends at time ``t``.  Returns (action, beam range
        limit in m or None).  Uses only what the radar has: the queued requests' track
        snapshots and (``local``) its own local tracks, see :func:`aim_state`."""
        p = self.params
        self.step_index += 1
        self.last_served = None
        keep = []
        for q in self.queue:                                  # expire requests past their deadline
            if q.req.deadline_s < t - 1e-9:
                self.counts["expired"] += 1
            else:
                keep.append(q)
        self.queue = keep
        if not state.online:
            return RadarAction(Mode.SEARCH), None
        if self.queue and not self._is_search_step(self.step_index):
            for q in self._order(self.queue):
                tr, source = aim_state(q.req, t, local)       # where the target should be now
                if not _coverable(p, tr):                     # the target left the coverage meanwhile
                    continue
                mode = Mode.TRACK
                if q.partial or not dwell_affordable(p, state, Mode.TRACK):
                    mode = Mode.INTERLEAVED
                    if not dwell_affordable(p, state, Mode.INTERLEAVED):
                        break                                 # cannot transmit now; try next step
                self.queue.remove(q)
                self.counts["served"] += 1
                self.counts[f"aimed_{source}"] += 1
                self.last_served = q.req.track_id
                self.note_dwell(q.req.track_id, t)
                r, a, e, _ = geo.measure(tr[:3], tr[3:], p.pos, p.heading)
                return RadarAction(mode, beam=(a, e)), float(r) * 1.15
        if state.energy_j / p.e_max_j < self.low_energy_frac:
            return RadarAction(Mode.IDLE), None
        return RadarAction(Mode.SEARCH), None

    def summary(self) -> dict:
        n = sum(self.counts[r.value] for r in Response)
        return {"requests": n, **self.counts, "reasons": dict(self.reasons)}
