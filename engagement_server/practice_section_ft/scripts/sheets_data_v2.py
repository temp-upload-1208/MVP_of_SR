"""(sheets_data.py for the second version of the problem SAM, 2026-12-07.) A training sample is, as before, the window
around a point in a problem (or a text several problems share) and that region's part of the window - or, NEGATIVE of
the time, a point on what is not a problem (screens.py: a screen, a document on a screen, a phone, the desk) and NO
region: the model is taught to answer it with nothing - an empty mask, and its own mark (the IoU it expects) 0 - which
server_ocr/cutter.py takes as "no problem there" (nothing under the gaze, or a mark under SURE).

A document on a screen is asked about only where the window also holds something of the screen besides the page (its
frame, a bar, the desk): a lit page alone cannot be told from a sheet of paper, and the model would learn to refuse paper.

    python sheets_data_v2.py none <set folder>[,<set folder>...] <out folder> <how many> <seed>
    python sheets_data_v2.py some <set folder> <out folder> <how many> <seed>      (problems, as sheets_data.py points)

write fixed test samples as train_v2.py reads them (images/, masks/ - all 0 for "none" -, index.json; for "none" the
index's area is what the point is on).
"""

import json
import os
import sys

import cv2
import numpy as np

WINDOW = 1024
SMALLER = 4
SEEN = 0.35                             # of a region at least this share is in the picture, or it is not asked for
LEAST = 2500                            # ... and this many pixels
AREAS = {"ko": "국어", "en": "영어", "math": "수학", "sci": "과학탐구", "soc": "사회탐구"}
SCREEN, DOC, PHONE, DESK = 1, 2, 3, 4
THINGS = {SCREEN: "screen", DOC: "document on a screen", PHONE: "phone", DESK: "desk"}
SHARE = {DOC: 0.35, SCREEN: 0.25, PHONE: 0.25, DESK: 0.15}      # how often each is asked about (of those in the picture)
ENOUGH = 4000                           # pixels of a thing in the picture, at least, for it to be asked about
PAGE_ONLY = 0.92                        # a document point whose window is more page than this is not asked


def window_of(height, width, x, y):
    left = int(min(max(round(x - WINDOW / 2), 0), max(width - WINDOW, 0))) // SMALLER * SMALLER      # (as cutter.under())
    top = int(min(max(round(y - WINDOW / 2), 0), max(height - WINDOW, 0))) // SMALLER * SMALLER
    return left, top


class Set:
    def __init__(self, folder):
        self.folder = folder
        self.index = json.load(open(os.path.join(folder, "index.json"), encoding="utf-8"))
        self.fair = [e for e in self.index if any(r["seen"] >= SEEN and r["pixels"] >= LEAST for r in e["regions"])]
        self.drawn = os.path.isdir(os.path.join(folder, "things"))        # (screens.py's; the first sets: the desk only)
        self.none = [e for e in self.index if any(v >= ENOUGH for v in e.get("things", {}).values())] if self.drawn else self.index

    def picture(self, e):
        return cv2.imread(os.path.join(self.folder, "images", f'{e["n"]:05d}.jpg'))[..., ::-1]

    def labels(self, e):
        return cv2.imread(os.path.join(self.folder, "masks", f'{e["n"]:05d}.png'), cv2.IMREAD_GRAYSCALE)

    def things(self, e):
        if self.drawn:
            return cv2.imread(os.path.join(self.folder, "things", f'{e["n"]:05d}.png'), cv2.IMREAD_GRAYSCALE)
        return np.where(self.labels(e) == 0, DESK, 0).astype(np.uint8)


LOWRES = os.environ.get("SR_LOWRES", "") == "1"     # (ft_v2b: also fewer pixels and a coarser video, to problems and the rest alike)


def changed(window, rng):
    """The window a little changed (weak: what one camera gives from one moment to the next) - as sheets_data.py. With
    LOWRES, half of the windows are also made from fewer pixels (0.35-0.7 of them) and a coarser JPEG, as a screen recording
    of the program or a far, soft camera gives them - so that soft and coarse tell nothing of what is there."""
    if LOWRES and rng.random() < 0.5:
        k = rng.uniform(0.35, 0.7)
        side = window.shape[1], window.shape[0]
        small = cv2.resize(window, (max(int(side[0] * k), 8), max(int(side[1] * k), 8)), interpolation=cv2.INTER_AREA)
        if rng.random() < 0.6:
            ok, packed = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(30, 75))])
            small = cv2.imdecode(packed, cv2.IMREAD_UNCHANGED) if ok else small
        window = cv2.resize(small, side, interpolation=cv2.INTER_CUBIC)
    out = window.astype(np.float32)
    out = (out - 127.5) * rng.uniform(0.9, 1.1) + 127.5 * rng.uniform(0.92, 1.08)
    out *= rng.uniform(0.97, 1.03, size=3).astype(np.float32)
    if rng.random() < 0.3:
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.3, 0.9))
    out += rng.normal(0, rng.uniform(0, 3), out.shape).astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


class Mix:
    """positives, negatives: [(folder, weight)]; negative: the share of samples that are not a problem."""

    def __init__(self, positives, negatives, negative):
        self.positives = [(Set(f), w) for f, w in positives]
        self.negatives = [(Set(f), w) for f, w in negatives]
        self.negative = negative

    @staticmethod
    def pick(rng, sets):
        weights = np.array([w for _, w in sets], float)
        return sets[int(rng.choice(len(sets), p=weights / weights.sum()))][0]

    def cut(self, rng, weak):
        if self.negatives and rng.random() < self.negative:
            for _ in range(20):
                got = self.empty(rng, weak)
                if got is not None:
                    return got
        return self.region(rng, weak)

    def region(self, rng, weak):
        """One problem sample, as sheets_data.Scenes.cut()."""
        s = self.pick(rng, self.positives)
        e = s.fair[int(rng.integers(len(s.fair)))]
        fair = [r for r in e["regions"] if r["seen"] >= SEEN and r["pixels"] >= LEAST]
        region = fair[int(rng.integers(len(fair)))]
        picture, labels = s.picture(e), s.labels(e)
        whole = labels == region["id"]
        inner = cv2.erode(whole.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
        ys, xs = np.nonzero(inner if inner.any() and rng.random() < 0.85 else whole)
        k = int(rng.integers(len(ys)))
        x, y = float(xs[k]), float(ys[k])
        left, top = window_of(*labels.shape, x, y)
        window = picture[top:top + WINDOW, left:left + WINDOW].copy()
        mask = whole[top:top + WINDOW, left:left + WINDOW]
        if weak:
            window = changed(window, rng)
        return dict(picture=window, point=(x - left, y - top), mask=np.ascontiguousarray(mask), n=e["n"], id=region["id"],
                    kind=region["kind"], subject=e.get("subject", "-"), style=e.get("style", "-"), turned=e.get("turned", 0.0),
                    thing=0)

    def empty(self, rng, weak):
        """One sample of what is not a problem, or None (nothing fit to ask about in the picture drawn)."""
        s = self.pick(rng, self.negatives)
        e = s.none[int(rng.integers(len(s.none)))]
        things = s.things(e)
        there = {k: int((things == k).sum()) for k in SHARE}
        there = {k: v for k, v in there.items() if v >= ENOUGH}
        if not there:
            return None
        kinds = list(there)
        weights = np.array([SHARE[k] for k in kinds], float)
        kind = kinds[int(rng.choice(len(kinds), p=weights / weights.sum()))]
        mine = things == kind
        inner = cv2.erode(mine.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        ys, xs = np.nonzero(inner if inner.any() else mine)
        height, width = things.shape
        for _ in range(6):
            k = int(rng.integers(len(ys)))
            x, y = float(xs[k]), float(ys[k])
            left, top = window_of(height, width, x, y)
            if kind != DOC or (things[top:top + WINDOW, left:left + WINDOW] == DOC).mean() <= PAGE_ONLY:
                break
        else:
            return None
        window = s.picture(e)[top:top + WINDOW, left:left + WINDOW].copy()
        if weak:
            window = changed(window, rng)
        return dict(picture=window, point=(x - left, y - top), mask=np.zeros(window.shape[:2], bool), n=e["n"], id=0, kind="none",
                    subject=THINGS[kind], style="-", turned=0.0, thing=kind)


def write(mix, out, count, seed, negative):
    for part in ("images", "masks"):
        os.makedirs(os.path.join(out, part), exist_ok=True)
    index = []
    for n in range(count):
        rng = np.random.default_rng([seed, n])
        s = None
        while s is None:
            s = mix.empty(rng, False) if negative else mix.region(rng, False)
        cv2.imwrite(os.path.join(out, "images", f"{n:05d}.jpg"), s["picture"][..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(os.path.join(out, "masks", f"{n:05d}.png"), s["mask"].astype(np.uint8) * 255)
        index.append(dict(n=n, point=[round(s["point"][0], 1), round(s["point"][1], 1)], type=s["kind"],
                          area=s["subject"] if negative else AREAS.get(s["subject"], s["subject"]), turned=s["turned"], scene=s["n"]))
    json.dump(index, open(os.path.join(out, "index.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print(out, len(index), "samples")


if __name__ == "__main__":
    how, sources, out, count, seed = sys.argv[1], sys.argv[2].split(","), sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    if how == "none":
        write(Mix([], [(f, 1.0) for f in sources], 1.0), out, count, seed, True)
    else:
        write(Mix([(f, 1.0) for f in sources], [], 0.0), out, count, seed, False)
