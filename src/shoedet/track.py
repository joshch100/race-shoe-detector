"""Follow shoes from frame to frame so a video gives one brand per shoe, not per frame.

A deliberately simple tracker: each track predicts its next box from its last
two (constant velocity), and new boxes are matched greedily to the nearest
prediction. A match must be closer than `max_dist` box sizes. Unmatched boxes
start new tracks; tracks unseen for more than `max_gap` frames are closed.

Works when shoes are spread out, as at a finish line. In a dense pack two
runners' shoes can swap tracks; measure that in the error analysis before
swapping in a stronger tracker (ByteTrack and similar).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .boxes import Box


@dataclass
class Track:
    id: int
    times: list[float] = field(default_factory=list)
    boxes: list[Box] = field(default_factory=list)
    missed: int = 0

    def predict(self, t: float) -> Box:
        last = self.boxes[-1]
        if len(self.boxes) < 2 or t <= self.times[-1]:
            return last
        prev, dt = self.boxes[-2], self.times[-1] - self.times[-2]
        if dt <= 0:
            return last
        k = (t - self.times[-1]) / dt
        vx = ((last.x1 + last.x2) - (prev.x1 + prev.x2)) / 2 * k
        vy = ((last.y1 + last.y2) - (prev.y1 + prev.y2)) / 2 * k
        return Box(last.x1 + vx, last.y1 + vy, last.x2 + vx, last.y2 + vy, last.label, last.score)


def _dist(a: Box, b: Box) -> float:
    """Centre distance in units of the larger box's longer side."""
    ax, ay = (a.x1 + a.x2) / 2, (a.y1 + a.y2) / 2
    bx, by = (b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2
    size = max(a.width, a.height, b.width, b.height, 1e-6)
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5 / size


class Tracker:
    def __init__(self, max_dist: float = 0.75, max_gap: int = 2):
        self.max_dist, self.max_gap = max_dist, max_gap
        self.tracks: list[Track] = []
        self._active: list[Track] = []

    def update(self, t: float, boxes: list[Box]) -> list[int]:
        """Add one frame's boxes; return the track id given to each box, in order."""
        preds = [(tr, tr.predict(t)) for tr in self._active]
        pairs = sorted(
            (_dist(p, b), ti, bi) for ti, (_, p) in enumerate(preds) for bi, b in enumerate(boxes)
        )
        ids: list[int | None] = [None] * len(boxes)
        used_tracks: set[int] = set()
        for d, ti, bi in pairs:
            if d > self.max_dist:
                break
            if ti in used_tracks or ids[bi] is not None:
                continue
            tr = preds[ti][0]
            tr.times.append(t)
            tr.boxes.append(boxes[bi])
            tr.missed = 0
            used_tracks.add(ti)
            ids[bi] = tr.id
        for ti, (tr, _) in enumerate(preds):
            if ti not in used_tracks:
                tr.missed += 1
        for bi, b in enumerate(boxes):
            if ids[bi] is None:
                tr = Track(len(self.tracks), [t], [b])
                self.tracks.append(tr)
                self._active.append(tr)
                ids[bi] = tr.id
        self._active = [tr for tr in self._active if tr.missed <= self.max_gap]
        return [i for i in ids if i is not None]
