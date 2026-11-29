"""Periodic radar status messages and the fusion centre's status board.

The centre does not read a radar's internal state.  Every ``period_s`` each
radar that is alive sends a short status message (online, energy, heat margin,
free tracking channels, scheduler queue length, mode, share of time spent on
track dwells) over the same lossy link as its reports (``stress.comm_drop_prob``,
own random stream).  The centre keeps the last message received from every
radar and its age:

* a failed radar sends nothing -- the centre notices it only when no status has
  arrived for ``timeout_s`` (heartbeat timeout) and then treats the radar as
  *assumed offline* (no more requests, masked in the observation);
* a status lost on the link just makes the board older; the next one refreshes it;
* the board's age is part of the task-manager observation ("status age").

At reset every radar reports once (start-up handshake, not lossy).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .modes import Mode


@dataclass(frozen=True)
class RadarStatus:
    radar: int
    t: float                    # time the radar produced it
    online: bool
    energy_frac: float          # energy / E_max
    heat_margin: float          # 1 = ambient, 0 = thermal limit
    channels_free: int
    queue_len: int
    tracking: bool              # track or interleaved dwell in its last look
    track_share: float          # cumulative share of steps spent on track dwells


def make_status(env, i: int) -> RadarStatus:
    """Radar side: the status message radar ``i`` would send now, from its own state."""
    p, st, sch = env.radar_params[i], env.radar_states[i], env.schedulers[i]
    h_margin = 1 - np.clip((st.heat_k - p.h_ambient_k) / (p.h_max_k - p.h_ambient_k), 0, 1)
    share = env.track_load[i] / max(env.step_count * p.profiles[Mode.TRACK].dwell_s, 1e-9)
    return RadarStatus(radar=i, t=float(env.t), online=bool(st.online), energy_frac=float(st.energy_j / p.e_max_j),
                       heat_margin=float(h_margin), channels_free=int(st.channels_free), queue_len=len(sch.queue),
                       tracking=st.mode in (Mode.TRACK, Mode.INTERLEAVED), track_share=float(min(1.0, share)))


class RadarStatusBoard:
    """The centre's view of the radars: last status received from each, and its age."""

    def __init__(self, n_radars: int, period_s: float = 1.0, timeout_s: float = 3.0):
        if not 0 < period_s <= timeout_s:
            raise ValueError("status: 0 < period_s <= timeout_s")
        self.period_s, self.timeout_s = float(period_s), float(timeout_s)
        self.last: list[RadarStatus | None] = [None] * n_radars
        self.stats = {"sent": 0, "lost": 0, "received": 0}

    def receive(self, status: RadarStatus) -> None:
        old = self.last[status.radar]
        if old is None or status.t >= old.t:
            self.last[status.radar] = status
        self.stats["received"] += 1

    def get(self, i: int) -> RadarStatus | None:
        return self.last[i]

    def age(self, i: int, t: float) -> float:
        s = self.last[i]
        return float("inf") if s is None else float(t - s.t)

    def assumed_online(self, i: int, t: float) -> bool:
        """Online in its last status and heard from within the heartbeat timeout."""
        s = self.last[i]
        return s is not None and s.online and self.age(i, t) <= self.timeout_s + 1e-9
