"""The drawn sheets (synth_sheet.py make) as the fine-tuning takes them: a window, a gaze point, the region's mask.

The model is asked as server_ocr/cutter.py asks it: the 1024 x 1024 window of the scene picture around the gaze (moved in
at the picture's edge), one point, one mask. So a training sample is

    a picture of the set, one of its regions (a problem, or a text several problems share), a point in that region
    -> the window around the point, the point in it, the region's part of the window

with a weak change of the window each time (the user, 2026-12-06: "약한 augmentation을 적용해서 기존처럼 fine tuning
진행해주고"): a little lighter or darker, flatter or harder, a slight colour, a little grain, now and then a little
softer. The sheet's place, its angle and the camera's look are in the pictures already and are not changed.

    python sheets_data.py points <set folder> <out folder> <how many> <seed>

writes fixed test samples as train_sheets.py reads them - pictures and masks apart, as the sets (the user: "데이터와
마스크를 분리해서 데이터정리해줘"): images/00000.jpg the window, masks/00000.png the region (255) in it, index.json: n,
point, type (problem / passage), area (the subject), turned (degrees), doc - no change of the window there.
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


class Scenes:
    def __init__(self, folder):
        self.folder = folder
        self.index = [e for e in json.load(open(os.path.join(folder, "index.json"), encoding="utf-8"))
                      if any(r["seen"] >= SEEN and r["pixels"] >= LEAST for r in e["regions"])]

    def __len__(self):
        return len(self.index)

    def cut(self, rng, weak):
        """One sample: dict(picture - the window, RGB uint8 -, point (x, y) in it, mask - bool, the window's size -,
        and what it is: n, id, kind, subject, turned)."""
        e = self.index[int(rng.integers(len(self.index)))]
        fair = [r for r in e["regions"] if r["seen"] >= SEEN and r["pixels"] >= LEAST]
        region = fair[int(rng.integers(len(fair)))]
        picture = cv2.imread(os.path.join(self.folder, "images", f'{e["n"]:05d}.jpg'))[..., ::-1]
        labels = cv2.imread(os.path.join(self.folder, "masks", f'{e["n"]:05d}.png'), cv2.IMREAD_GRAYSCALE)
        whole = labels == region["id"]
        inner = cv2.erode(whole.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0     # (as a rule not right at its edge)
        ys, xs = np.nonzero(inner if inner.any() and rng.random() < 0.85 else whole)
        pick = int(rng.integers(len(ys)))
        x, y = float(xs[pick]), float(ys[pick])
        height, width = labels.shape
        left = int(min(max(round(x - WINDOW / 2), 0), max(width - WINDOW, 0))) // SMALLER * SMALLER      # (as cutter.under())
        top = int(min(max(round(y - WINDOW / 2), 0), max(height - WINDOW, 0))) // SMALLER * SMALLER
        window = picture[top:top + WINDOW, left:left + WINDOW].copy()
        mask = whole[top:top + WINDOW, left:left + WINDOW]
        if weak:
            window = changed(window, rng)
        return dict(picture=window, point=(x - left, y - top), mask=np.ascontiguousarray(mask), n=e["n"], id=region["id"],
                    kind=region["kind"], subject=e["subject"], style=e["style"], turned=e["turned"])


def changed(window, rng):
    """The window a little changed (weak: what one camera gives from one moment to the next)."""
    out = window.astype(np.float32)
    out = (out - 127.5) * rng.uniform(0.9, 1.1) + 127.5 * rng.uniform(0.92, 1.08)          # harder or flatter, lighter or darker
    out *= rng.uniform(0.97, 1.03, size=3).astype(np.float32)                              # a slight colour
    if rng.random() < 0.3:
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.3, 0.9))
    out += rng.normal(0, rng.uniform(0, 3), out.shape).astype(np.float32)                  # grain
    return np.clip(out, 0, 255).astype(np.uint8)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "points":
    source, out, count, seed = sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    for part in ("images", "masks"):
        os.makedirs(os.path.join(out, part), exist_ok=True)
    scenes, index = Scenes(source), []
    for n in range(count):
        s = scenes.cut(np.random.default_rng([seed, n]), weak=False)
        cv2.imwrite(os.path.join(out, "images", f"{n:05d}.jpg"), s["picture"][..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(os.path.join(out, "masks", f"{n:05d}.png"), s["mask"].astype(np.uint8) * 255)
        index.append(dict(n=n, point=[round(s["point"][0], 1), round(s["point"][1], 1)], type=s["kind"], area=AREAS[s["subject"]],
                          turned=s["turned"], doc=f'{s["subject"]}_{s["style"]}', scene=s["n"], id=s["id"]))
    json.dump(index, open(os.path.join(out, "index.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print(out, len(index), "samples")
