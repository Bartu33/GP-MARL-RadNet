"""Association table of the fusion centre: which local track of a radar feeds which
system (fused) track.

Every radar runs its own local tracker *before* sending; each report it sends is
tagged with the number of the local track it updated (``local_track_id``, the
radar's own association).  The fusion centre associates the same report to a
system track.  A delivered report thus carries one piece of evidence for the
pair (radar, local track L#) -> system track T#.  Nothing else is used: a report
lost on the link gives no evidence, and the centre never sees a local tracker.

Rules (one table per centre):

* a new pair is entered on its first evidence;
* evidence for the linked T# raises the entry's count and refreshes it;
* contrary evidence (the local track's reports now feed another T#) switches the
  link only after ``switch_evidence`` consecutive reports for the same new T#;
  a single report associated elsewhere (a crossing target, a false alarm) does
  not;
* one-to-one per radar: a system track is linked to at most one local track of
  a radar; when a second local track of that radar takes it over, the older
  link is dropped (``conflicts``);
* stale links are dropped: no evidence for ``stale_s`` seconds (the only way
  the centre notices a radar's dropped local track), or the system track no
  longer exists.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Link:
    fused_id: int
    count: int            # supporting reports
    first_t: float
    last_t: float         # time of the last supporting report
    candidate: int | None = None      # other T# seen for this local track
    candidate_count: int = 0          # consecutive reports for the candidate


class AssociationTable:
    def __init__(self, switch_evidence: int = 2, stale_s: float = 15.0):
        if switch_evidence < 1:
            raise ValueError("switch_evidence must be at least 1")
        self.switch_evidence = switch_evidence
        self.stale_s = stale_s
        self.links: dict[tuple[int, int], Link] = {}
        self.stats = {"observations": 0, "switches": 0, "conflicts": 0, "dropped_stale": 0}

    # ---------------------------------------------------------------- evidence
    def observe(self, radar: int, local_id: int, fused_id: int, t: float) -> None:
        """One delivered report of ``radar``'s local track ``local_id`` was associated
        to system track ``fused_id`` at time ``t``."""
        self.stats["observations"] += 1
        key = (radar, local_id)
        link = self.links.get(key)
        if link is None:
            self._set(key, Link(fused_id, 1, t, t))
            return
        if link.fused_id == fused_id:
            link.count += 1
            link.last_t = t
            link.candidate, link.candidate_count = None, 0
            return
        if link.candidate == fused_id:
            link.candidate_count += 1
        else:
            link.candidate, link.candidate_count = fused_id, 1
        if link.candidate_count >= self.switch_evidence:
            self.stats["switches"] += 1
            self._set(key, Link(fused_id, link.candidate_count, t, t))

    def _set(self, key, link: Link) -> None:
        radar = key[0]
        for other, l in list(self.links.items()):        # one local track per radar and system track
            if other != key and other[0] == radar and l.fused_id == link.fused_id:
                del self.links[other]
                self.stats["conflicts"] += 1
        self.links[key] = link

    def prune(self, t: float, fused_ids) -> None:
        """Drop links to deleted system tracks and links without evidence for ``stale_s``
        (a radar's dropped local track is only noticed this way: no message announces it)."""
        fused_ids = set(fused_ids)
        keep = {}
        for (radar, lid), link in self.links.items():
            if link.fused_id not in fused_ids:
                continue
            if t - link.last_t > self.stale_s:
                self.stats["dropped_stale"] += 1
                continue
            keep[(radar, lid)] = link
        self.links = keep

    # ---------------------------------------------------------------- lookups
    def fused_of(self, radar: int, local_id: int) -> int | None:
        link = self.links.get((radar, local_id))
        return link.fused_id if link else None

    def local_of(self, radar: int, fused_id: int) -> int | None:
        """The local track number of ``radar`` linked to system track ``fused_id``."""
        for (r, lid), link in self.links.items():
            if r == radar and link.fused_id == fused_id:
                return lid
        return None

    def rows(self) -> list[dict]:
        """The table, for display / records."""
        return [{"radar": r, "local_id": lid, "fused_id": l.fused_id, "count": l.count,
                 "first_t": l.first_t, "last_t": l.last_t} for (r, lid), l in sorted(self.links.items())]
