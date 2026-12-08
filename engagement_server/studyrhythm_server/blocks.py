"""The problem under the gaze as a region of the glasses' picture: from where it starts to where the next one starts.

The text search (ocr.py) gives the lines of text of a picture, one box each. A problem of a sheet is more than its lines:
a figure between the question and its choices belongs to it, and so does a formula the search found as three boxes. So a
problem is taken here as a stretch of its column - from the row it starts with down to the row before the next start,
with whatever is drawn between them - and that stretch is what is cut from the picture. No model looks for it: the boxes'
places say it.

  the columns   a column's left edge is where several lines begin, a long one among them, and no line runs across in
                the stretch they take (edges()). A sheet set in two columns has two such edges; five choices side by side
                have none (the question above them runs across). A line that does run across a column's edge, outside
                that stretch, is a page's title: it belongs to no column.
  rows          the lines of the gaze's column from the top; lines side by side (five choices found as five boxes) are
                one row.
  starts        a row begins a problem when it stands out to the left of the rows after it, at the column's edge - a
                problem's number hangs in the margin ("12. ..." and its further lines, formulas and choices set in) -
                or when it comes after a stretch of blank paper (BLANK box heights or more with nothing drawn in it:
                the room left for working a problem out). A stretch with something drawn in it is a figure, no start.
  the region    the rows from the start at or above the gaze to the next start; as wide as the column is there; and on
                downward while there is something drawn right under its last row (a figure a problem ends with).

Everything is measured after the lines have been laid level (the head is never quite straight: turn()), in the size of
the print (the middle height of the lines' boxes, which is about three letters), so it holds for a sheet near or far.
That takes the print to be of one size and the columns to stand upright: a sheet seen from an angle is laid flat first
(flat.py), and the picture and lines given here are those of that view (reading.py does so).

    block = under(quads, gaze, picture)     None: no text there
    block.box                               (left, top, right, bottom) in the picture's pixels: what to cut out
    block.members                           the numbers of the lines in it, in reading order
    block.whole                             it lies wholly inside the picture
    block.rows                              how many rows of text it has

Tried on the 수능 mock sheets of 02_문제지 made small (2026-12-04; not through the glasses): see README.
"""

import collections

import numpy as np
from scipy import ndimage

Block = collections.namedtuple("Block", "box members whole rows")

BESIDE = 1.5                            # box heights from a column's edge its lines begin within (numbers out, the rest in)
NARROW = 8.0                            # box heights a column is wide at least (a table's cells stand in line too)
SEVERAL, LONG_LINE = 3, 5.0             # lines that begin at a column's edge, at least; one of them this many box heights long
SAME_ROW = 0.45                         # of a box height two lines' middles may differ in height, to be side by side
OUT = 0.3                               # of a box height (about a letter) a row has to stand out to the left, to be a start
EDGE = 0.25                             # of a box height it may stand in from the column's edge and still be at it
BLANK = 2.0                             # box heights of blank paper between two rows that part two problems (the rows of a
                                        # formula set large stand up to one apart)
LONG = 4.0                              # ... and this many do so where the picture itself was not given
WIDE = 20                               # rows up and down the column's edge is looked for (a start stands at it)
BELOW = 12.0                            # box heights a figure under the last row may take
PAD = 0.3                               # of a box height: the room left around the region
MARK, FEW = 12.0, 3                     # how much darker than its surroundings a pixel is that is drawn; how many make a row
                                        # (three: the rule between two columns, come into the stretch askew, is no figure)


def turn(quads):
    """The angle (radians) the lines of text lie at in the picture: the middle one of the long lines' own."""
    along = quads[:, 1] - quads[:, 0]
    wide, high = np.linalg.norm(along, axis=1), np.linalg.norm(quads[:, 3] - quads[:, 0], axis=1)
    long = wide >= 4 * high
    if long.sum() < 3:
        return 0.0
    return float(np.median(np.arctan2(along[long, 1], along[long, 0])))


def level(points, angle):
    """Points (... x 2) as they lie when the picture is turned back by `angle`: its lines of text level."""
    c, s = np.cos(angle), np.sin(angle)
    return np.stack([points[..., 0] * c + points[..., 1] * s, -points[..., 0] * s + points[..., 1] * c], axis=-1)


def marked(picture):
    """Where something is drawn in the picture: the pixels clearly darker than the paper around them (H x W, bool).
    How much darker that has to be is taken from the whole picture - most of it is bare - not from the place asked
    about: a drawing is all marks, and would set its own bar too high."""
    gray = (picture if picture.ndim == 2 else picture[:, :, :3].mean(axis=2)).astype(np.float32)
    dark = ndimage.uniform_filter(gray, 9, mode="nearest") - gray
    few = dark[::4, ::4]
    noise = 1.4826 * float(np.median(np.abs(few - np.median(few))))
    return dark > max(MARK, 6 * noise)


def drawn(marks, left, top, right, bottom):
    """For every pixel row of that part of the picture: something is drawn on it."""
    left, top = max(int(left), 0), max(int(top), 0)
    band = marks[top:max(int(bottom), top), left:max(int(right), left)]
    if band.shape[0] < 1 or band.shape[1] < 12:
        return np.zeros(band.shape[0], bool)
    return band.sum(axis=1) >= FEW


def edges(L, R, cy, H):
    """(the columns' left edges, from the left; the lines that run across one: titles) - of lines laid level."""
    found, across = [], np.zeros(len(L), bool)
    for x in np.sort(L) - 0.25 * H:
        if found and x <= found[-1] + NARROW * H:
            continue
        begin = (L >= x) & (L <= x + BESIDE * H)
        if begin.sum() < SEVERAL or not np.any(begin & (R - L >= LONG_LINE * H)):
            continue
        over = (L < x - 0.25 * H) & (R > x + 0.75 * H)
        beside = over & (cy >= cy[begin].min() - 0.5 * H) & (cy <= cy[begin].max() + 0.5 * H)
        if beside.sum() > (1 if begin.sum() >= 8 else 0):
            continue
        found.append(float(x))
        across |= over
    return found, across


def under(quads, gaze, picture=None):
    """The problem the gaze (x, y in the picture's pixels) is at, among the lines `quads` (N x 4 x 2) of the picture
    (H x W or H x W x 3; None: blank paper is told by its length alone, and nothing is added below the last row)."""
    quads = np.asarray(quads, float).reshape(-1, 4, 2)
    if len(quads) < 2:
        return None
    angle = turn(quads)
    flat = level(quads, angle)
    L, T, R, B = flat[:, :, 0].min(1), flat[:, :, 1].min(1), flat[:, :, 0].max(1), flat[:, :, 1].max(1)
    cx, cy = (L + R) / 2, (T + B) / 2
    H = float(np.median(B - T))
    lefts, title = edges(L, R, cy, H)
    of = np.searchsorted(np.array(lefts), L + 0.25 * H) if lefts else np.zeros(len(L), int)     # each line's column
    at = level(np.asarray(gaze, float), angle)
    apart = np.hypot(np.maximum(np.maximum(L - at[0], at[0] - R), 0), np.maximum(np.maximum(T - at[1], at[1] - B), 0))
    if title.all():
        return None
    seed = int(np.argmin(np.where(title, np.inf, apart)))
    if apart[seed] > 3 * H:
        return None

    # the gaze's column, row by row
    order = sorted(np.nonzero((of == of[seed]) & ~title)[0], key=lambda i: (cy[i], L[i]))
    rows = []                                               # [the lines of each row]
    for i in order:
        if rows and abs(cy[i] - np.mean([cy[k] for k in rows[-1]])) <= SAME_ROW * H:
            rows[-1].append(int(i))
        else:
            rows.append([int(i)])
    begins = L + 0.3 * (B - T)                              # where a line's letters begin: its box is drawn larger than they
    left = np.array([min(begins[k] for k in row) for row in rows])     # are, by its height - a formula set high, by more
    right = np.array([max(R[k] for k in row) for row in rows])
    top = np.array([min(T[k] for k in row) for row in rows])
    bottom = np.array([max(B[k] for k in row) for row in rows])
    middle = (top + bottom) / 2
    step = max(float(np.median(np.diff(middle))) if len(rows) >= 3 else H, 0.4 * H)
    gray = marked(picture) if picture is not None else None     # (where something is drawn, not the picture's grays)
    parted = {}

    def blank(i):
        """Between row i - 1 and row i there is a stretch of blank paper long enough to part two problems."""
        if i not in parted:
            gap = top[i] - bottom[i - 1]
            if gray is None:
                parted[i] = gap >= LONG * H
            elif gap < BLANK * H:
                parted[i] = False
            else:
                a, b = quads[rows[i - 1]].reshape(-1, 2), quads[rows[i]].reshape(-1, 2)
                wide = quads[[k for row in rows[max(i - 4, 0):i + 4] for k in row]].reshape(-1, 2)[:, 0]    # the column there
                marks = drawn(gray, wide.min() + 0.5 * H, a[:, 1].max() + 1, wide.max() - 0.5 * H, b[:, 1].min() - 1)
                parted[i] = len(marks) >= H and marks.mean() < 0.04
        return parted[i]

    starts = [0]
    for i in range(1, len(rows)):
        if blank(i):
            starts.append(i)
            continue
        after = []                                          # the next two rows, as far as no blank paper comes before them
        for k in (i + 1, i + 2):
            if k >= len(rows) or blank(k):
                break
            after.append(k)
        near = left[max(i - WIDE, 0):i + WIDE + 1]
        if after and left[i] <= min(left[k] for k in after) - OUT * H and left[i] <= near.min() + EDGE * H:
            starts.append(i)
    mine = next(k for k, row in enumerate(rows) if seed in row)
    first = max(s for s in starts if s <= mine)
    last = min([s for s in starts if s > mine] + [len(rows)])           # the row after the region's last

    # the region: its rows, as wide as the column is there
    y0, y1 = top[first:last].min(), bottom[first:last].max()
    around = (middle >= y0 - 6 * H) & (middle <= y1 + 6 * H)
    x0, x1 = min(L[k] for at in np.nonzero(around)[0] for k in rows[at]), right[around].max()
    members = [k for k in np.nonzero(~title & (cx >= x0) & (cx <= x1) & (cy >= y0) & (cy <= y1))[0]]
    members = sorted({int(k) for k in members} | {k for row in rows[first:last] for k in row},
                     key=lambda k: (round(float(cy[k] / (SAME_ROW * H))), L[k]))
    corners = quads[members].reshape(-1, 2)
    edge = level(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]), -angle)
    box = [min(corners[:, 0].min(), edge[:, 0].min()), min(corners[:, 1].min(), edge[:, 1].min()),
           max(corners[:, 0].max(), edge[:, 0].max()), max(corners[:, 1].max(), edge[:, 1].max())]
    if gray is not None:                                    # on down while something is drawn there: a figure it ends with
        limit = gray.shape[0] if last >= len(rows) else quads[rows[last]].reshape(-1, 2)[:, 1].min() - 0.2 * H
        marks = drawn(gray, box[0] + 0.5 * H, box[3] + 1, box[2] - 0.5 * H, min(limit, box[3] + BELOW * H))
        quiet, reached = 0, 0
        for n, mark in enumerate(marks):
            quiet = 0 if mark else quiet + 1
            if mark:
                reached = n + 1
            elif quiet >= max(step, 0.8 * H):
                break
        if reached >= 0.3 * H:                              # (less than that: the feet of the last row's own letters)
            box[3] += reached + 1
    pad = PAD * H
    box = [box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad]
    whole = True
    if picture is not None:
        height, width = picture.shape[:2]
        whole = box[0] >= 2 and box[1] >= 2 and box[2] <= width - 2 and box[3] <= height - 2
        box = [max(box[0], 0), max(box[1], 0), min(box[2], width), min(box[3], height)]
    return Block(tuple(int(round(v)) for v in box), members, whole, last - first)
