"""Dispatcher of the fusion centre: turns task-manager decisions into requests.

Both task managers -- the rule-based ``task_greedy`` and the learned one
(``TaskManagerEnv`` / ``TaskPolicy``) -- decide *what* to ask: (radar, system
track, deadline, priority).  The dispatcher turns those decisions into the
messages sent to the radars, with one set of rules and only centre knowledge:

* eligibility (:meth:`Dispatcher.can_request`): the radar is assumed online on
  the status board (src/core/status.py) and the track lies in its coverage
  (``radar.in_coverage``, the same test the radar's scheduler applies);
* the request carries the centre's track snapshot (``Request.for_track``) and
  the radar's own local track number from the association table;
* one request per (radar, track) per decision; the first decision wins.

It also keeps the centre's own record of outstanding requests (answers it
received that accepted / delayed / partially accepted a request), instead of
looking into the radars' queues: a request counts as outstanding until its
deadline passes or the centre sees that radar update the track.
"""
from __future__ import annotations

import weakref
from dataclasses import dataclass

from .radar import in_coverage
from .scheduler import Request, Response

DEFAULT_DEADLINE_S = 2.0      # deadline of a revisit request of the learned task manager


@dataclass(frozen=True)
class Decision:
    radar: int
    track_id: int
    deadline_s: float          # absolute simulation time
    priority: float = 1.0


class Dispatcher:
    def __init__(self, env):
        # weak: the environment owns its dispatcher; no reference cycle, so a finished
        # episode's environment is freed at once (one episode in memory during generation)
        self._env = weakref.ref(env)
        self.outstanding: dict[tuple[int, int], tuple[float, float]] = {}   # (radar, track) -> (issued, deadline)
        self.stats = {"built": 0, "skipped_unknown_track": 0, "skipped_not_eligible": 0, "skipped_duplicate": 0}

    @property
    def env(self):
        return self._env()

    # ---------------------------------------------------------------- eligibility
    def can_request(self, i: int, tr) -> bool:
        env = self.env
        return env.status_board.assumed_online(i, env.t) and in_coverage(env.radar_params[i], tr)

    # ---------------------------------------------------------------- building
    def build(self, decisions) -> dict[int, list[Request]]:
        """Requests per radar for ``decisions`` (in their order)."""
        env = self.env
        tracks = {tr.id: tr for tr in env.tracker.tracks}
        out: dict[int, list[Request]] = {}
        seen = set()
        for d in decisions:
            tr = tracks.get(d.track_id)
            if tr is None:
                self.stats["skipped_unknown_track"] += 1
                continue
            if (d.radar, d.track_id) in seen:
                self.stats["skipped_duplicate"] += 1
                continue
            if not self.can_request(d.radar, tr):
                self.stats["skipped_not_eligible"] += 1
                continue
            seen.add((d.radar, d.track_id))
            req = Request.for_track(tr, env.t, deadline_s=d.deadline_s, priority=d.priority)
            req.local_track_id = env.assoc.local_of(d.radar, tr.id)
            out.setdefault(d.radar, []).append(req)
            self.stats["built"] += 1
        return out

    # ---------------------------------------------------------------- outstanding requests
    def note_answers(self, i: int, answers) -> None:
        """Answers radar ``i``'s scheduler gave that reached the centre."""
        for a in answers:
            key = (i, a.request.track_id)
            if a.response == Response.REJECTED:
                self.outstanding.pop(key, None)
            else:
                self.outstanding[key] = (a.request.issued_t, a.request.deadline_s)

    def pending_track_ids(self) -> set:
        """Tracks the centre believes a radar is still going to serve."""
        env = self.env
        tracks = {tr.id: tr for tr in env.tracker.tracks}
        keep = {}
        for (i, tid), (issued, deadline) in self.outstanding.items():
            tr = tracks.get(tid)
            if tr is None or env.t > deadline + 1e-9 or tr.updated_by.get(i, -1e9) > issued + 1e-9:
                continue
            keep[(i, tid)] = (issued, deadline)
        self.outstanding = keep
        return {tid for _, tid in keep}
