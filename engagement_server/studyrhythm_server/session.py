"""Focus time: which stretches of a session count as focused, and what they add up to.

A session is a row of engagement scores (0-1), one a window (the program's live session: 0.2 s). A window is focused when
its score is at or above the threshold; focus time grows only during focused windows. Tracker answers for any moment of
the session (the tracking screen plays it) and for its whole or the part gone so far (the analytics screen and the report).

With windows that short a score near the threshold crosses it many times in a few seconds. The time is counted as it
is (total, focus, away, share), but a stretch is not made of every crossing: a glance away shorter than BLIP between two
focused stretches does not end the focus, and a focused moment shorter than BLIP is not a stretch of focus (calm()).
The newest stretch is counted once it is BLIP long, so that what the screen has said is not taken back.
"""

import numpy as np


def clock(seconds):
    """754 -> '12:34'"""
    seconds = int(seconds)
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


BLIP = 2.0                              # s: a stretch shorter than this neither ends a run of focus nor is one


def calm(parts, least=BLIP):
    """Stretches [(start, end, focused)] with the short ones taken into their neighbours (the module's words)."""
    def joined(stretches):
        out = []
        for a, b, focused in stretches:
            if out and out[-1][2] == focused:
                out[-1] = (out[-1][0], b, focused)
            else:
                out.append((a, b, focused))
        return out

    last = len(parts) - 1
    bridged = joined((a, b, focused or (0 < i < last and b - a < least)) for i, (a, b, focused) in enumerate(parts))
    return joined((a, b, focused and b - a >= least) for a, b, focused in bridged)


def span(seconds):
    """2700 -> '45분', 675 -> '11분 15초', 40 -> '40초'"""
    seconds = int(round(seconds))
    minutes, rest = divmod(seconds, 60)
    if not minutes:
        return f"{rest}초"
    return f"{minutes}분 {rest}초" if rest else f"{minutes}분"


class Tracker:
    def __init__(self, scores, window=30.0, threshold=0.70):
        self.scores = np.asarray(scores, float)
        self.window, self.threshold = float(window), float(threshold)
        self.focused = self.scores >= self.threshold
        self.seconds = len(self.scores) * self.window

    def index(self, t):
        return int(min(max(t, 0) // self.window, len(self.scores) - 1))

    def score(self, t):
        return float(self.scores[self.index(t)])

    def is_focused(self, t):
        return bool(self.focused[self.index(t)])

    def focus_time(self, t):
        """Seconds of focus in the first t seconds."""
        t = min(max(t, 0.0), self.seconds)
        k = int(t // self.window)
        whole = float(self.focused[:k].sum()) * self.window
        return whole + (t - k * self.window if k < len(self.focused) and self.focused[k] else 0.0)

    def segments(self, upto=None):
        """[(start, end, focused)] in seconds: the stretches of the first `upto` seconds (all of it by default)."""
        upto = self.seconds if upto is None else min(max(upto, 0.0), self.seconds)
        count = min(len(self.focused), int(np.ceil(upto / self.window - 1e-9)))
        if count <= 0:
            return []
        focused = self.focused[:count]
        turns = np.flatnonzero(focused[1:] != focused[:-1]) + 1
        return [(float(a * self.window), float(min(b * self.window, upto)), bool(focused[a]))
                for a, b in zip(np.concatenate(([0], turns)), np.concatenate((turns, [count])))]

    def stats(self, upto=None):
        """The figures of the analytics screen and the report, for the first `upto` seconds."""
        raw = self.segments(upto)
        total = raw[-1][1] if raw else 0.0
        focus = float(sum(b - a for a, b, focused in raw if focused))
        parts = calm(raw)
        runs = [b - a for a, b, focused in parts if focused]
        breaks = [a for i, (a, b, focused) in enumerate(parts)                                 # focus -> away
                  if not focused and i > 0 and (i < len(parts) - 1 or b - a >= BLIP)]
        return dict(total=total, focus=focus, away=total - focus, share=focus / total if total else 0.0,
                    longest=max(runs) if runs else 0.0, mean=float(sum(runs)) / len(runs) if runs else 0.0, runs=runs,
                    breaks=breaks, segments=parts)
