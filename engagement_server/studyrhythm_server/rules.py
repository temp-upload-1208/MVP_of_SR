"""Is the gaze on text? - judged by rule from the picture's light and dark, without the OCR model.

    on, quads = judge(picture, gaze, reach)     picture: the scene, H x W (gray) or H x W x 3; gaze: N x 2 points of it;
                                                reach: how far beside text a gaze point still counts as on it (pixels)
                                                on: the share of the gaze points on text; quads: the patches of text found
                                                around the gaze (N x 4 x 2), for the screen

What makes a patch of a picture text, whatever it says: strokes. Along a row through a line of print the light crosses
from paper to ink and back many times within a short run, and so it does down a column; between the lines of print it
does not at all. An edge (of the sheet, of a desk) is crossed once, a ruled or drawn line twice, a plain surface never.
So, in the PATCH around the gaze:

  - every pixel is called ink or paper by the middle between the darkest and the lightest of its neighbourhood (WINDOW) -
    where those two are CONTRAST apart; elsewhere there is nothing to cross. Which of the two is the darker is never
    asked: black on white and white on black (a dark page, a screen in its dark mode) give the same crossings.
  - a row is a stroke row where its run of CELL pixels has STROKES crossings or more, a column likewise (twice or more);
  - a place is text where ROWS of the rows of its neighbourhood are stroke rows and COLUMNS of its columns stroke columns.

That is asked at three sizes (the patch as it is, at a half and at a quarter), so that letters from about 6 to 80 pixels
high are met by a run of the right length. It takes a few milliseconds - the OCR's search of the same patch takes about
80 - so the gaze can be judged ten times a second and more.

What it cannot do: tell text from other fine, contrasty patterns (a keyboard, a fabric's weave, a grid, a bar code may
pass), and it reads nothing - which problem the text belongs to is still the OCR's to say (reading.py).
"""

import numpy as np
from scipy import ndimage

PATCH = 256                             # pixels of the picture around the gaze that are judged
WINDOW = 15                             # the neighbourhood whose darkest and lightest say what is ink
CONTRAST = 28.0                         # of 255: ink against paper, at least
CELL = 24                               # the run in which crossings are counted, and the neighbourhood that is asked
STROKES, CROSSED = 4, 2                 # crossings in a row's run that make it a stroke row; in a column's run
ROWS, COLUMNS = 0.25, 0.20              # the share of stroke rows / columns that makes a place text
SIZES = (1, 2, 4)                       # the patch is judged as it is, and made this many times smaller


def shade(picture):
    """H x W float32, 0-255."""
    picture = np.asarray(picture)
    if picture.ndim == 2:
        return picture.astype(np.float32)
    return picture[:, :, :3].astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)


def text(gray):
    """Where a gray picture looks like text: a bool map of its size."""
    low, high = ndimage.minimum_filter(gray, WINDOW, mode="nearest"), ndimage.maximum_filter(gray, WINDOW, mode="nearest")
    clear = (high - low) >= CONTRAST
    ink = gray > (high + low) / 2
    across, down = np.zeros(gray.shape, np.float32), np.zeros(gray.shape, np.float32)
    across[:, 1:] = (ink[:, 1:] != ink[:, :-1]) & clear[:, 1:] & clear[:, :-1]
    down[1:] = (ink[1:] != ink[:-1]) & clear[1:] & clear[:-1]
    rows = (ndimage.uniform_filter1d(across, CELL, axis=1, mode="constant") * CELL >= STROKES - 0.5).astype(np.float32)
    columns = (ndimage.uniform_filter1d(down, CELL, axis=0, mode="constant") * CELL >= CROSSED - 0.5).astype(np.float32)
    return ((ndimage.uniform_filter1d(rows, CELL, axis=0, mode="constant") >= ROWS)
            & (ndimage.uniform_filter1d(columns, CELL, axis=1, mode="constant") >= COLUMNS))


def found(gray):
    """text() of a patch at its three sizes, as one map of the patch's own size."""
    h, w = gray.shape
    out = np.zeros((h, w), bool)
    for size in SIZES:
        if size == 1:
            out |= text(gray)
            continue
        hh, ww = h // size * size, w // size * size
        small = gray[:hh, :ww].reshape(hh // size, size, ww // size, size).mean((1, 3))
        if min(small.shape) < CELL:
            continue
        out[:hh, :ww] |= np.repeat(np.repeat(text(small), size, axis=0), size, axis=1)
    return out


def judge(picture, gaze, reach, each=False):
    """(share of the gaze points on text or within `reach` of it - each=True: for every point, whether it is - the
    patches of text around the gaze as quads)"""
    gaze = np.asarray(gaze, float).reshape(-1, 2)
    height, width = picture.shape[:2]
    middle = np.median(gaze, axis=0)
    if not (0 <= middle[0] < width and 0 <= middle[1] < height):
        return (np.zeros(len(gaze), bool) if each else 0.0), np.zeros((0, 4, 2))
    left = int(min(max(middle[0] - PATCH / 2, 0), max(width - PATCH, 0)))
    top = int(min(max(middle[1] - PATCH / 2, 0), max(height - PATCH, 0)))
    there = found(shade(picture[top:top + PATCH, left:left + PATCH]))
    near = max(2, round(reach - CELL / 3))                  # the map already reaches a third of a cell beyond the print
    wide = ndimage.maximum_filter(there, 2 * near + 1, mode="constant")
    x = np.clip(np.round(gaze[:, 0] - left).astype(int), 0, there.shape[1] - 1)
    y = np.clip(np.round(gaze[:, 1] - top).astype(int), 0, there.shape[0] - 1)
    inside = (gaze[:, 0] >= left) & (gaze[:, 0] < left + there.shape[1]) & (gaze[:, 1] >= top) & (gaze[:, 1] < top + there.shape[0])
    hits = wide[y, x] & inside
    on = hits if each else float(hits.mean())
    quads = []
    for rows, columns in ndimage.find_objects(ndimage.label(there)[0]):
        if rows.stop - rows.start < 6 or columns.stop - columns.start < 6:
            continue
        a, b, c, d = columns.start + left, rows.start + top, columns.stop + left, rows.stop + top
        quads.append([(a, b), (c, b), (c, d), (a, d)])
    return on, np.array(quads, float).reshape(-1, 4, 2)
