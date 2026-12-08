"""From the PC program (engagement_demo_pc) to the app: the eye model's coefficients, and the numbers the app's own code has to
give for the same inputs (its unit test compares them).

    ..\\engagement_demo_pc\\.venv\\Scripts\\python.exe tools\\export_model.py

Reads the PC program's modules as they are (nothing of engagement_demo_pc is changed) and writes
    StudyRhythm/app/src/main/java/com/studyrhythm/app/core/ModelData.kt     the ridge regression of engine.Models.eye
    StudyRhythm/app/src/test/resources/fixtures/*                           windows, a picture with text, a row of scores
Run it again whenever the PC program's models change (data/features.csv, module 2).
"""

import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PC = os.path.join(os.path.dirname(ROOT), "engagement_demo_pc")
sys.path.insert(0, PC)

import numpy as np                                          # noqa: E402
from PIL import Image, ImageDraw, ImageFont                 # noqa: E402

import engine                                               # noqa: E402
import rules                                                # noqa: E402
import session                                              # noqa: E402
import signals                                              # noqa: E402

CODE = os.path.join(ROOT, "StudyRhythm", "app", "src", "main", "java", "com", "studyrhythm", "app", "core")
FIXTURES = os.path.join(ROOT, "StudyRhythm", "app", "src", "test", "resources", "fixtures")
os.makedirs(CODE, exist_ok=True)
os.makedirs(FIXTURES, exist_ok=True)


def number(value):
    return "nan" if value != value else repr(float(value))


# the model -------------------------------------------------------------------------------------------------------------------
models = engine.Models(start=False)
models.work()
assert models.error is None, models.error
reg = models.eye.reg
held = dict(zip(reg.__code__.co_freevars, (cell.cell_contents for cell in reg.__closure__)))
mx, b, my = np.asarray(held["mx"], float), np.asarray(held["b"], float), float(held["my"])
probe = np.random.default_rng(0).normal(size=(5, len(engine.EYE)))
assert np.allclose(reg(probe), (probe - mx) @ b + my)

with open(os.path.join(CODE, "ModelData.kt"), "w", encoding="utf-8", newline="\n") as out:
    out.write("// Written by tools/export_model.py from the PC program's engine.Models.eye - do not edit by hand.\n")
    out.write("package com.studyrhythm.app.core\n\n")
    out.write("/** The eye model (module 2's ridge regression on the six eye features, each normalised within the wearer):\n")
    out.write(" *  E = (z - MEAN) . WEIGHT + LEVEL, kept within 1..5. LEARNT says from what it has learnt. */\n")
    out.write("object ModelData {\n")
    out.write(f"    const val LEARNT = \"{models.learnt}\"\n")
    out.write(f"    const val WIN = {engine.WIN!r}\n")
    out.write(f"    const val THRESHOLD = {engine.THRESHOLD!r}\n")
    out.write("    val COLUMNS = arrayOf(" + ", ".join(f'"{name}"' for name in engine.EYE) + ")\n")
    out.write("    val MEAN = doubleArrayOf(" + ", ".join(repr(float(v)) for v in mx) + ")\n")
    out.write("    val WEIGHT = doubleArrayOf(" + ", ".join(repr(float(v)) for v in b) + ")\n")
    out.write(f"    const val LEVEL = {my!r}\n")
    out.write("}\n")

# windows of a made-up wearer: what the features and the score have to be -----------------------------------------------------
rng = np.random.default_rng(11)
rec = signals.Recording(signals.practice_levels(rng, 10), rng)
rows = []
with open(os.path.join(FIXTURES, "windows.txt"), "w", encoding="ascii", newline="\n") as out:
    count = len(rec.levels)
    out.write(f"windows {count}\n")
    for k in range(count):
        a, z = k * engine.WIN, (k + 1) * engine.WIN
        with np.errstate(all="ignore"):
            row = {name: float(value) if np.isfinite(value) else np.nan for name, value in engine.eye_features(rec, k).items()}
        rows.append(row)
        out.write(f"window {k}\n")
        for name, table in (("gaze", rec.gaze), ("fixations", rec.fixations), ("saccades", rec.saccades), ("blinks", rec.blinks)):
            mine = table[(table[:, 0] >= a) & (table[:, 0] < z)]
            out.write(f"{name} {len(mine)}\n")
            for line in mine:
                out.write(" ".join(number(v) for v in line) + "\n")
        out.write("features " + " ".join(number(row[name]) for name in engine.EYE) + "\n")
        score = engine.estimate(models.eye, engine.frame_of(rows))[2][-1] if len(rows) >= 4 else float("nan")
        out.write(f"score {number(score)}\n")

# a picture with text: where the rule says the gaze is on it -----------------------------------------------------------------
width, height = 800, 600
page = Image.new("L", (width, height), 96)
pen = ImageDraw.Draw(page)
pen.rectangle((60, 40, 700, 560), fill=236)
fonts = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", "malgun.ttf")
top = 70
for size, words in ((11, "1. 이차방정식 x² - 5x + 6 = 0 의 두 근의 합과 곱을 각각 구하시오."),
                    (11, "2. 두 수 12와 18의 최대공약수와 최소공배수를 각각 구하시오."),
                    (18, "3. 한 변의 길이가 6 cm인 정삼각형의 넓이를 구하시오."),
                    (18, "4. 일차함수 y = 2x + 3 의 그래프"),
                    (30, "5. 주사위 두 개를 동시에")):
    pen.text((90, top), words, font=ImageFont.truetype(fonts, size), fill=28)
    top += int(size * 2.2)
pen.line((90, 420, 660, 420), fill=40, width=2)             # a ruled line: not text
picture = np.asarray(page, np.uint8)
with open(os.path.join(FIXTURES, "picture.bin"), "wb") as out:
    out.write(struct.pack("!ii", width, height) + picture.tobytes())
spots = (("small print", (240, 76)), ("small print 2", (300, 100)), ("middle print", (260, 130)), ("large print", (230, 222)),
         ("bare paper", (400, 500)), ("the desk", (750, 300)), ("the ruled line", (380, 420)), ("beside the print", (560, 150)),
         ("the paper's edge", (62, 300)), ("out of the picture", (900, 300)))
spread = np.random.default_rng(5)
with open(os.path.join(FIXTURES, "rules.txt"), "w", encoding="ascii", newline="\n") as out:
    out.write(f"cases {len(spots)}\n")
    for name, (x, y) in spots:
        gaze = np.array([x, y], float) + spread.normal(0, 6, size=(24, 2))
        on, _ = rules.judge(picture, gaze, 0.022 * width)
        out.write(f"case {len(gaze)} {number(on)} {name.replace(' ', '_')}\n")
        middle = np.median(gaze, axis=0)                    # the map of the patch around the gaze: how much of it is text, and where
        if 0 <= middle[0] < width and 0 <= middle[1] < height:
            left = int(min(max(middle[0] - rules.PATCH / 2, 0), max(width - rules.PATCH, 0)))
            upper = int(min(max(middle[1] - rules.PATCH / 2, 0), max(height - rules.PATCH, 0)))
            there = rules.found(rules.shade(picture[upper:upper + rules.PATCH, left:left + rules.PATCH]))
            ys, xs = np.nonzero(there)
            out.write(f"map {len(xs)} {int(xs.sum())} {int(ys.sum())}\n")
        else:
            out.write("map 0 0 0\n")
        for gx, gy in gaze:
            out.write(f"{number(gx)} {number(gy)}\n")
        print(f"{name:>20}: {on:.3f}")

# a row of scores: the figures of the session -----------------------------------------------------------------------------------
walk = np.clip(0.72 + np.cumsum(np.random.default_rng(3).normal(0, 0.035, 900)) * 0.6, 0, 1)
walk[200:215] = np.nan                                      # the glasses off the head for three seconds
tracker = session.Tracker(walk, 0.2, engine.THRESHOLD)
with open(os.path.join(FIXTURES, "scores.txt"), "w", encoding="ascii", newline="\n") as out:
    out.write(f"scores {len(walk)}\n" + "\n".join(number(v) for v in walk) + "\n")
    for upto in (None, 73.3):
        s = tracker.stats(upto)
        out.write(f"stats {number(-1.0 if upto is None else upto)} {number(s['total'])} {number(s['focus'])} {number(s['longest'])} "
                  f"{number(s['mean'])} {len(s['runs'])} {len(s['breaks'])} {len(s['segments'])}\n")
        out.write("breaks " + " ".join(number(v) for v in s["breaks"]) + "\n")
        print("stats", upto, {k: (round(v, 2) if isinstance(v, float) else len(v)) for k, v in s.items()})
print("model:", models.learnt, "columns", engine.EYE)
print("mean", mx, "weight", b, "level", my)
