"""A sheet seen askew, laid flat: the part of the glasses' picture around the gaze as it would look from straight in
front of the sheet.

It is what a phone's document scanner does (perspective correction) - without a model, and without the sheet's four
corners, which the glasses rarely see whole: the lines of text say how the sheet lies.

  along     Lines of text are parallel on the paper, and what stands side by side in a row - five choices - stands on
            one line. Seen askew, the lines run towards one point of the picture; with the camera's focal length that
            point is a direction in space, the one the lines run in. It is found by trying: for each direction the
            picture is turned so that lines in that direction would lie level, and the direction is taken at which the
            lines' ends and what stands beside them come best to the same height (along()).
  the lean  That leaves how far the sheet leans back about that direction (a sheet on a desk, looked down at: a lot).
            Laid flat at the right lean, the lines of a column begin under one another and end under one another; at
            a wrong one their begins fan out. The leans from -60 to 60 degrees are tried, and the one that brings the
            begins and ends best into line is taken (facing()) - where it does so clearly better than no lean
            (CLEAR): a page with too little on it to tell is left as it leans.
  the view  The picture is then turned as a camera would be turned to face the sheet. That is a rotation: nothing
            comes out of it that a camera could not have seen. The part of that view around the gaze is drawn
            (front()), large enough that nothing of the picture there is made smaller.

A problem's region is looked for in that view, not in the picture (reading.py): there the print is of one size and the
columns stand upright again, which is what blocks.py goes by. With few lines in the picture the sheet is only turned
level. The focal length is the Neon scene camera's nominal one (FOCAL: 890 of its 1600 pixels); the bend of its lens
is not taken out - over one problem that is a pixel or two.

    view = front(picture, quads, gaze)      picture: H x W x 3; quads: the lines of text found in it (ocr.find)
    view.image                              the sheet around the gaze from the front (H x W x 3; white where the
                                            picture has nothing)
    view.to(points)                         picture points (... x 2) as they lie in that image
    view.source(points)                     ... and points of that image as they lie in the picture
    view.kept                               the numbers of the lines `quads` that can be shown in it
    view.has(box)                           the picture has all of that part (left, top, right, bottom) of the image
    view.lean, view.yaw, view.roll          degrees the sheet was found leaning back, turned aside, and askew

Tried on the 수능 mock sheets of 02_문제지 seen from an angle (2026-12-04; made on this computer, not through the
glasses): see README.
"""

import collections

import numpy as np
from PIL import Image

View = collections.namedtuple("View", "image to source kept has lean yaw roll")

FOCAL = 890.0 / 1600                    # the scene camera's focal length, in picture widths
LINES = 120                             # lines of text nearest the gaze that are asked, at most
LONG = 4.0                              # box heights a line is long at least, to say how the picture is askew
FEW = 6                                 # with fewer lines than this the sheet is only turned level
ASIDE = np.radians(np.arange(-40.0, 40.1, 2.5))     # how far the sheet may be turned aside: the directions tried
ASKEW = np.radians(np.arange(-3.0, 3.1, 0.75))      # ... each a little more or less askew than the lines' middle one
LEANS = np.radians(np.arange(-60.0, 60.1, 2.0))
REACH = 0.18                            # of a box height: how far apart two ends may lie and still be in line
WIDE = 4.0                              # ... and so many times that for the first, coarse trying (the right turn is a sharp
                                        # peak: steps of two degrees would step over it)
FAR = 12.0                              # box heights: two lines this far apart, or farther, say most
CLEAR = 1.08                            # a lean has to bring the columns this much better into line than none does
ZOOM = 1.25                             # the view is this much larger than the picture at the gaze (it is read from the view)
AROUND = (30.0, 42.0)                   # box heights to the sides of the gaze, and above and below it, that are drawn
LARGEST = (2400, 3000)                  # pixels the view is wide and high, at most
AHEAD = 0.15                            # of the focal length: what is nearer the turned camera's side than this cannot be shown


def rays(points, size, focal):
    """Picture points (... x 2) as directions from the camera (... x 3): x to the right, y down, z ahead."""
    points = np.asarray(points, float)
    flat = (points - (size[0] / 2, size[1] / 2)) / (focal * size[0])
    return np.concatenate([flat, np.ones(points.shape[:-1] + (1,))], axis=-1)


def laid(turn, points, size, focal):
    """Picture points as they lie in the view of a camera turned by `turn` (the unit: its focal length); the last value
    of each is how far ahead of that camera the point is (not ahead: it cannot be shown)."""
    turned_ = rays(points, size, focal) @ turn.T
    ahead = turned_[..., 2:3]
    return np.concatenate([turned_[..., :2] / np.where(ahead > 1e-6, ahead, 1e-6), ahead], axis=-1)


def turned(way, lean=0.0):
    """The rotation that turns the camera to face a sheet whose lines run along `way`, leaning back by `lean`: with none,
    as near to where the camera looks as that direction allows."""
    ahead = np.array([0.0, 0.0, 1.0])
    normal = ahead - (ahead @ way) * way
    normal /= np.linalg.norm(normal)
    face = np.cos(lean) * normal + np.sin(lean) * np.cross(normal, way)
    return np.stack([way, np.cross(face, way), face])


def inline(values, sizes, weight, wide=1.0):
    """How well the values come into line: every pair of them counts, by its weight, that lies nearer than REACH (times
    `wide`) of the size of the print there (`sizes`, one for each value: a part of the page that a wrong turn makes small
    is not in line for that)."""
    reach = wide * REACH * (sizes[:, None] + sizes[None, :]) / 2
    return float((np.exp(-((values[:, None] - values[None, :]) / np.maximum(reach, 1e-9)) ** 2) * weight).sum())


def nearer(tried, share=0.1):
    """What scores are weighted by, so that of two turns as good the smaller one is taken: 1 at none, less by `share`
    at the largest of `tried`."""
    return 1 - share * (np.asarray(tried) / tried[-1]) ** 2


def along(quads, size, focal):
    """The direction in space the lines of text run in (a unit vector, to the right)."""
    left, right = (quads[:, 0] + quads[:, 3]) / 2, (quads[:, 1] + quads[:, 2]) / 2
    across = right - left
    wide, high = np.linalg.norm(across, axis=1), np.linalg.norm(quads[:, 3] - quads[:, 0], axis=1)
    long = wide >= LONG * high
    chosen = long if long.sum() >= 3 else np.ones(len(quads), bool)
    askew = float(np.median(np.arctan2(across[chosen, 1], across[chosen, 0])))

    def way(roll, yaw):
        return np.array([np.cos(yaw) * np.cos(roll), np.cos(yaw) * np.sin(roll), np.sin(yaw)])

    if len(quads) < FEW:
        return way(askew, 0.0)
    ends = np.concatenate([left, right])                    # a line's two ends lie at one height - and so do the ends of
    place = ends @ (np.cos(askew), np.sin(askew))           # what stands beside it in its row
    weight = np.minimum(np.abs(place[:, None] - place[None, :]) / np.tile(high, 2)[:, None], FAR)

    def level(roll, yaw, wide=1.0):
        turn = turned(way(roll, yaw))
        shown = laid(turn, ends, size, focal)
        if shown[:, 2].min() < AHEAD:
            return 0.0
        tall = np.linalg.norm(laid(turn, quads[:, 3], size, focal)[:, :2] - laid(turn, quads[:, 0], size, focal)[:, :2], axis=1)
        return inline(shown[:, 1], np.tile(tall, 2), weight, wide)

    rolls = askew + ASKEW
    scores = np.array([[level(roll, yaw) for yaw in ASIDE] for roll in rolls]) * nearer(ASIDE, 0.2)
    at = np.unravel_index(int(np.argmax(scores)), scores.shape)
    fine = [(level(rolls[at[0]] + a, ASIDE[at[1]] + b), rolls[at[0]] + a, ASIDE[at[1]] + b)
            for a in np.radians((-0.375, 0.0, 0.375)) for b in np.radians(np.arange(-1.5, 1.6, 0.5))]
    _, roll, yaw = max(fine)
    return way(roll, yaw)


def facing(quads, size, focal=FOCAL):
    """(turn, lean): the rotation that turns the camera to face the sheet the lines `quads` are on, and the lean (radians)
    it found the sheet at."""
    quads = np.asarray(quads, float).reshape(-1, 4, 2)
    if len(quads) < FEW:
        return turned(along(quads, size, focal) if len(quads) else np.array([1.0, 0.0, 0.0])), 0.0
    way = along(quads, size, focal)
    left, right = (quads[:, 0] + quads[:, 3]) / 2, (quads[:, 1] + quads[:, 2]) / 2
    high = np.linalg.norm(quads[:, 3] - quads[:, 0], axis=1)
    unit = (right - left) / np.maximum(np.linalg.norm(right - left, axis=1, keepdims=True), 1e-6)
    ends = np.stack([left + 0.3 * high[:, None] * unit, right - 0.3 * high[:, None] * unit])      # where the letters begin and end
    rule = np.stack([left, left + high[:, None] * unit], axis=1)     # a stretch along each line as long as the line is high
    askew = np.arctan2(way[1], way[0])
    place = quads.mean(1) @ (-np.sin(askew), np.cos(askew))
    weight = np.minimum(np.abs(place[:, None] - place[None, :]) / high[:, None], FAR)       # lines far apart say most

    def upright(lean, wide=1.0):
        turn = turned(way, lean)
        shown, ruled = laid(turn, ends, size, focal), laid(turn, rule, size, focal)
        if min(shown[..., 2].min(), ruled[..., 2].min()) < AHEAD:      # the sheet would run behind the camera
            return 0.0
        sizes = np.linalg.norm(ruled[:, 1, :2] - ruled[:, 0, :2], axis=1)
        return inline(shown[0, :, 0], sizes, weight, wide) + inline(shown[1, :, 0], sizes, weight, wide)

    scores = np.array([upright(lean, WIDE) for lean in LEANS])
    at, none = int(np.argmax(scores * nearer(LEANS))), upright(0.0, WIDE)
    if none <= 0 or scores[at] < CLEAR * none:
        return turned(way), 0.0
    fine = LEANS[at] + np.radians(np.arange(-3.0, 3.1, 0.5))
    lean = float(fine[int(np.argmax([upright(lean) for lean in fine]))])
    return turned(way, lean), lean


def front(picture, quads, gaze, focal=FOCAL):
    """The picture around the gaze (x, y in its pixels) as seen from straight in front of the sheet: View."""
    height, width = picture.shape[:2]
    size = (width, height)
    quads = np.asarray(quads, float).reshape(-1, 4, 2)
    gaze = np.asarray(gaze, float)
    near = np.argsort(np.linalg.norm(quads.mean(1) - gaze, axis=1))[:LINES]
    turn, lean = facing(quads[near], size, focal)
    if laid(turn, gaze, size, focal)[2] < 2 * AHEAD:        # (never, for a gaze in the picture)
        turn, lean = turned(np.array([1.0, 0.0, 0.0])), 0.0
    shown = laid(turn, quads, size, focal)                  # N x 4 x 3
    ahead = shown[:, :, 2].min(1) >= AHEAD
    middle = laid(turn, gaze, size, focal)[:2]
    step = laid(turn, np.array([gaze, gaze + (1, 0), gaze + (0, 1)]), size, focal)[:, :2]
    least = float(np.linalg.svd(np.stack([step[1] - step[0], step[2] - step[0]], axis=1), compute_uv=False)[-1])
    scale = ZOOM / max(least, 1e-9)                         # a pixel of the picture at the gaze is ZOOM pixels of the view, or more
    tall = np.linalg.norm(shown[:, 3, :2] - shown[:, 0, :2], axis=1)
    order = np.argsort(np.linalg.norm(shown[:, :, :2].mean(1) - middle, axis=1) + np.where(ahead, 0.0, np.inf))[:12]
    high = float(np.median(tall[order])) * scale if ahead.any() else 30.0       # a line's box near the gaze, in the view's pixels
    half = (min(AROUND[0] * high, LARGEST[0] / 2), min(AROUND[1] * high, LARGEST[1] / 2))
    x0, y0 = middle[0] - half[0] / scale, middle[1] - half[1] / scale
    out = (max(2, int(round(2 * half[0]))), max(2, int(round(2 * half[1]))))
    f = focal * width
    camera = np.array([[f, 0.0, width / 2], [0.0, f, height / 2], [0.0, 0.0, 1.0]])
    drawn = np.array([[scale, 0.0, -scale * x0], [0.0, scale, -scale * y0], [0.0, 0.0, 1.0]])       # the view -> its pixels
    back = camera @ turn.T @ np.linalg.inv(drawn)           # a pixel of the view -> the picture's
    image = Image.fromarray(picture).convert("RGB").transform(out, Image.Transform.PERSPECTIVE, tuple((back / back[2, 2]).reshape(-1)[:8]),
                                                              Image.BICUBIC, fillcolor=(255, 255, 255))

    def to(points):
        return (laid(turn, points, size, focal)[..., :2] - (x0, y0)) * scale

    def source(points):
        points = np.asarray(points, float)
        lifted = np.concatenate([points, np.ones(points.shape[:-1] + (1,))], axis=-1) @ back.T
        return lifted[..., :2] / np.where(np.abs(lifted[..., 2:3]) > 1e-9, lifted[..., 2:3], 1e-9)

    def has(box):
        corners = np.array([[box[0], box[1], 1.0], [box[2], box[1], 1.0], [box[2], box[3], 1.0], [box[0], box[3], 1.0]]) @ back.T
        if corners[:, 2].min() <= 1e-9:
            return False
        there = corners[:, :2] / corners[:, 2:3]
        return bool((there >= 1).all() and (there[:, 0] <= width - 2).all() and (there[:, 1] <= height - 2).all())

    centres = (shown[:, :, :2].mean(1) - (x0, y0)) * scale
    kept = np.nonzero(ahead & (np.abs(centres[:, 0] - half[0]) <= 2 * half[0]) & (np.abs(centres[:, 1] - half[1]) <= 2 * half[1]))[0]
    way = turn[0]
    return View(np.asarray(image), to, source, kept, has, float(np.degrees(lean)), float(np.degrees(np.arcsin(np.clip(way[2], -1, 1)))),
                float(np.degrees(np.arctan2(way[1], way[0]))))
