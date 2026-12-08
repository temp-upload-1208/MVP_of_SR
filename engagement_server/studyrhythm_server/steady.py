"""A problem's picture from the calmest moment the wearer was at it: several looks laid over one another, enlarged.

2026-12-05, the user: "지금은 흔들림이 너무 심한 상태로 저장이 돼 있거든, 그래서 이걸 보정하기 위해서 들고있던 프레임들에 대해 ...
약 5프레임에 대해 윈도우를 걸치면서 글씨나 혹은 어떤 region의 위치변화가 가장 적을 때의 중간 프레임을 잡고 이에 대해서 확대가
필요하다면 확대, 보정 업스케일링 등을 통해서 깔끔하게 문제를 인식할 수 있었으면 좋겠어 ... 백그라운드로 돌려서 서버에서 적당히
시간을 잡아도 되거든. 그래서 LLM이 정확하게 인식할 수 있고, 사람도 나중에 다시 돌아봤을때 ... 복기할 수 있도록".

What reading.py does with this (Reading.hold(), Reading.steady()):

  the window     while the gaze is in the region of the problem the wearer is at, the last STILL looks are held - the
                 picture, and how fast the problem's place moved in it since the look before (moved(): the two pictures'
                 parts laid over one another, px a second). A window's unrest is its fastest step.
  the moment     a window calmer than any made of that problem so far is worked on, beside the looks: its middle picture
                 is the one the problem is cut from (the head was still before and after it: no smear).
  laid over      the other pictures of the window are brought onto the middle one - where each lies (where()), and how it
                 is turned and sized against it (fitted(): the shifts of the region's parts) - and all are drawn straight
                 into the problem's flat view, `up` times larger, and averaged (fused()). Every picture is drawn once,
                 from its own pixels: the grain and the blocks of the video's compression differ from picture to picture
                 and average out, the print does not. A picture that does not come to lie on the middle one (AGREE) is
                 left out; with none left the middle picture alone is enlarged.

Nothing is made up: no learnt enlarger is asked (one would draw letters that were not there - and it would be a model to
download). Print that is too small in the glasses' picture gets cleaner, not readable.

    moved(a, b, box)                    (dx, dy, sure) of the part `box`, quickly (every look)
    where(a, b, box)                    ... to a part of a pixel
    fused(grays, at, source, frame, box, up)      the view's part `frame`, `up` times larger: (gray picture, pictures used)
"""

import time

import numpy as np
from scipy import ndimage

STILL = 5                               # looks a window holds
SOFT = 0.15                             # cycles a pixel: finer than this is left out where two pictures are laid over
                                        # one another (grain, the compression's blocks)
SURE = 0.12                             # how sure a shift has to be (1: the same picture, moved; unlike pictures: 0.03)
AGREE = 0.35                            # how alike a picture laid over the middle one has to be, in its print (-1..1)
PARTS = 3                               # the region is asked in up to this many parts across and down, for its turn and size
PART = 96                               # px a part is wide and high at least
BENT = 0.04                             # how far from a plain shift the fit may be (a turn of 2 degrees, 4 % in size)
STRIP = 200_000                         # points drawn at a time (the looks go on between two strips)
PRINT = 30.0                            # px a line of print is high in the picture made, where that can be had
LARGEST = 2000                          # px its longer side, at most
UP = 3                                  # times larger, at most


def crop(gray, box, by=(0, 0)):
    """The part `box` (left, top, right, bottom) of a gray picture, taken (dx, dy) whole pixels further on; what would lie
    outside the picture repeats its edge."""
    left, top, right, bottom = (int(v) for v in box)
    ys = np.clip(np.arange(top + int(by[1]), bottom + int(by[1])), 0, gray.shape[0] - 1)
    xs = np.clip(np.arange(left + int(by[0]), right + int(by[0])), 0, gray.shape[1] - 1)
    return gray[np.ix_(ys, xs)].astype(np.float32)


def shift(a, b):
    """Where what is in the gray part `a` lies in `b` (the same shape): (dx, dy, sure) - what is at (x, y) of a is at
    (x + dx, y + dy) of b. By the phases of the two (their light and contrast do not matter), without the finest detail
    (SOFT), to a part of a pixel. sure: 1 for the same picture moved, near 0 for pictures that have nothing in common."""
    high, wide = a.shape
    if high < 8 or wide < 8:
        return 0.0, 0.0, 0.0
    window = np.hanning(high)[:, None] * np.hanning(wide)[None, :]
    cross = np.fft.rfft2((a - a.mean()) * window) * np.conj(np.fft.rfft2((b - b.mean()) * window))
    cross /= np.maximum(np.abs(cross), 1e-9)
    soft = np.exp(-(np.fft.fftfreq(high)[:, None] ** 2 + np.fft.rfftfreq(wide)[None, :] ** 2) / (2 * SOFT ** 2))
    found = np.fft.irfft2(cross * soft, s=(high, wide))
    y, x = np.unravel_index(int(np.argmax(found)), found.shape)
    top = float(found[y, x])
    most = float(np.fft.irfft2(soft, s=(high, wide))[0, 0])

    def part(before, here, after):                          # the top between three values (a bell's: by their logarithms)
        if min(before, here, after) > 1e-9:
            before, here, after = np.log(before), np.log(here), np.log(after)
        bend = before - 2 * here + after
        return float(np.clip(0.5 * (before - after) / bend, -0.5, 0.5)) if bend < -1e-12 else 0.0

    dy = y + part(found[(y - 1) % high, x], top, found[(y + 1) % high, x])
    dx = x + part(found[y, (x - 1) % wide], top, found[y, (x + 1) % wide])
    dy, dx = (dy - high if dy > high / 2 else dy), (dx - wide if dx > wide / 2 else dx)
    return -dx, -dy, top / max(most, 1e-9)


def moved(a, b, box, small=2):
    """How far the part `box` of gray picture `a` has moved in `b`: (dx, dy, sure) in pixels - quickly, from every
    `small`-th pixel (two looks a fifth of a second apart: is the head still?)."""
    dx, dy, sure = shift(crop(a, box)[::small, ::small], crop(b, box)[::small, ::small])
    return small * dx, small * dy, sure


def where(a, b, box):
    """... to a part of a pixel: first roughly, then with b's part taken where that says it lies."""
    dx, dy, sure = moved(a, b, box)
    if sure < SURE:
        return dx, dy, sure
    by = (int(round(dx)), int(round(dy)))
    dx, dy, sure = shift(crop(a, box), crop(b, box, by))
    return by[0] + dx, by[1] + dy, sure


def fitted(a, b, box, start):
    """How picture b lies against a over the part `box`, beyond the shift `start` (dx, dy): the 2 x 3 map from a's
    pixels (x, y, 1) to b's - a turn of the head, a little nearer or farther - fitted to the shifts of the box's parts
    (PARTS across and down, where it is large enough). The shift alone where that cannot be told, or comes out bent
    (BENT)."""
    left, top, right, bottom = (int(v) for v in box)
    plain = np.array([[1.0, 0.0, start[0]], [0.0, 1.0, start[1]]])
    across, down = min(PARTS, (right - left) // PART), min(PARTS, (bottom - top) // PART)
    if across * down < 4:
        return plain
    by = (int(round(start[0])), int(round(start[1])))
    xs, ys = np.linspace(left, right, across + 1).astype(int), np.linspace(top, bottom, down + 1).astype(int)
    here, there, weight = [], [], []
    for j in range(down):
        for i in range(across):
            part = (xs[i], ys[j], xs[i + 1], ys[j + 1])
            one = crop(a, part)
            if one.std() < 2.0:                             # (bare paper: nothing to lay over)
                continue
            dx, dy, sure = shift(one, crop(b, part, by))
            if sure < SURE:
                continue
            centre = ((part[0] + part[2] - 1) / 2, (part[1] + part[3] - 1) / 2)
            here.append((centre[0], centre[1], 1.0))
            there.append((centre[0] + by[0] + dx, centre[1] + by[1] + dy))
            weight.append(sure)
    if len(here) < 4:
        return plain
    here, there, weight = np.array(here), np.array(there), np.sqrt(np.array(weight))[:, None]
    if np.linalg.matrix_rank(here - here.mean(0)) < 2:      # (the parts in one row: a turn cannot be told)
        return plain
    found = np.linalg.lstsq(here * weight, there * weight, rcond=None)[0].T
    return found if np.abs(found[:, :2] - np.eye(2)).max() <= BENT else plain


def enlarged(high, longest):
    """How many times larger a problem is drawn whose lines of print are `high` px high and whose longer side is
    `longest` px: so that the print comes to PRINT px, the picture to LARGEST at most - UP at most, 1 at least."""
    return int(max(1, min(UP, np.ceil(PRINT / max(high, 1.0)), LARGEST // max(int(longest), 1))))


def drawn(gray, points):
    """The gray picture at the points (N x 2: x, y, in its pixels): N values, between the pixels by their curve (cubic).
    Strip by strip, the other threads let in between (the looks are answered meanwhile)."""
    x0, y0 = np.floor(points.min(0)).astype(int) - 4
    x1, y1 = np.ceil(points.max(0)).astype(int) + 5
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, gray.shape[1]), min(y1, gray.shape[0])
    if x1 - x0 < 4 or y1 - y0 < 4:
        return np.full(len(points), 255.0, np.float32)
    waves = ndimage.spline_filter(gray[y0:y1, x0:x1].astype(np.float32), order=3, mode="nearest")
    out = np.empty(len(points), np.float32)
    for at in range(0, len(points), STRIP):
        some = points[at:at + STRIP]
        out[at:at + STRIP] = ndimage.map_coordinates(waves, [some[:, 1] - y0, some[:, 0] - x0], order=3, mode="nearest",
                                                     prefilter=False)
        time.sleep(0)
    return out


def alike(one, other, grain):
    """How alike two gray pictures are in their print: -1..1, of what is finer than `grain` px in them."""
    a = one - ndimage.gaussian_filter(one, grain, mode="nearest")
    b = other - ndimage.gaussian_filter(other, grain, mode="nearest")
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / max(float(np.sqrt((a * a).sum() * (b * b).sum())), 1e-9))


def fused(grays, at, source, frame, box, up):
    """The part `frame` (left, top, right, bottom, in the flat view's pixels) of the view `up` times larger, drawn from
    the gray pictures `grays` laid over the middle one (grays[at]): (the picture - gray, 0-255, (bottom - top) * up x
    (right - left) * up -, how many pictures it is made of). source: the view's points -> the middle picture's
    (flat.View.source); box: the problem's box in the middle picture, by which the others are laid over it."""
    left, top, right, bottom = frame
    wide, high = (right - left) * up, (bottom - top) * up
    u, v = np.meshgrid(left + (np.arange(wide) + 0.5) / up, top + (np.arange(high) + 0.5) / up)
    there = source(np.stack([u.ravel(), v.ravel()], axis=1)) - 0.5      # (the view was drawn from pixel middles: flat.front)
    lifted = np.concatenate([there, np.ones((len(there), 1))], axis=1)
    middle = drawn(grays[at], there).reshape(high, wide)
    total, weights, used = middle.copy(), 1.0, 1
    for n, gray in enumerate(grays):
        if n == at:
            continue
        dx, dy, sure = where(grays[at], gray, box)
        if sure < SURE:
            continue
        other = drawn(gray, lifted @ fitted(grays[at], gray, box, (dx, dy)).T).reshape(high, wide)
        like = alike(middle, other, 2.0 * up)
        if like < AGREE:
            continue
        other += middle.mean() - other.mean()               # (the camera's exposure wanders)
        total, weights, used = total + like * other, weights + like, used + 1
    out = total / weights
    out = out + 0.8 * (out - ndimage.gaussian_filter(out, 0.8 * up, mode="nearest"))       # what drawing between pixels softened
    return np.clip(np.round(out), 0, 255).astype(np.uint8), used
