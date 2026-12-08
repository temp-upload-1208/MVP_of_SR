"""The text the wearer set out to work on - the target - and where it is in each new picture of the glasses.

The glasses' picture holds more text than the wearer works on: a phone in the hand, a book beside the sheet, a screen
behind it. To the gaze-on-text check (reading.py) text was text, so a minute spent reading a phone kept the score up as if
it had been the sheet. Now only the target's text counts:

  the target   the sheet the gaze first comes to rest on (reading.py says when: some seconds on text): the lines connected
               to the ones under the gaze - of one print size and slant, no wide gap between them (sheet()) - and the box
               around them. Text of the same sheet that comes into sight later (the head goes down the page) joins it when
               the gaze rests on it (fits(): print of the same size and slant, going on from the sheet above or below
               it, or a column beside it). Other text never does, however long it is looked at - unless it is of the
               same print and lies right beside the sheet (a phone with print of that size held within SIDE lines of it).
  problems     regions of the target (blocks.py: one problem each), kept where they lie on it: the gaze in one of them is
               at that problem, wherever the sheet now is in the picture.
  following    the head moves, and the sheet with it in the picture. Its look when it was first seen (a small gray picture
               of its box and the paper around it: the template) is searched for in every new picture, made SMALL times
               smaller, by normalised cross-correlation - computed with FFTs, the part of the template outside the picture
               left out, so a sheet half out of sight is still found: near where it was (REACH), at its size then (and a
               little larger and smaller every few searches); where it is not found there, in the whole picture at sizes
               from about half to one and a half times (the wearer came nearer or went back). Found: a correlation of SURE
               or more near where it was (SURE_FAR anywhere else), over at least HALF of the template. Not found: the sheet
               is out of sight, and no text is the target's.

What it cannot do: tell one printed page from another - a white page with gray lines of print is found on the next page
as surely as on itself (the look logs of 2026-12-05: the sheet itself 0.66-0.93, another page 0.64-0.77). So what says
that the sheet is another one is not this file's: reading.py asks the server's paper model which sheet of paper the gaze
is on (server_ocr/paper.py) and reads a known problem's print again (Reading.same()), and begins a new Target where the
page was turned. A sheet turned much further than when it was first seen, or bent, is found less surely.

    target = Target()
    target.start(gray, t, quads, members)   the sheet the lines `members` of `quads` (N x 4 x 2) are on, in the picture `gray`
    target.follow(gray, t)                  where it is in a newer picture (searched every EVERY seconds at most)
    target.inside(points, reach)            for every point (M x 2): on the sheet (within `reach` pixels of its box)
    target.at(point, reach)                 the problem a point is at (its key), None: none
    target.within(points, reach)            for every point: in a problem's region (within `reach` of it)
    target.locate(gray) / fits / join / add / match     what reading.py asks when the gaze has rested on text: see there
    target.shown()                          (the sheet's box, [(key, box)]) where they are now, for the screen; None: out of sight
    target.lose(until)                      it is not where it was found (the gaze there is on a screen): not looked for till then
"""

import threading

import numpy as np
from scipy import fft, ndimage

SMALL = 5                               # the picture is searched this many times smaller
MARGIN = 0.1                            # of the sheet's size: the paper around it that is part of its template
SURE = 0.5                              # correlation at which the sheet is found, near where it was
SURE_FAR = 0.6                          # ... and anywhere else in the picture (2026-12-05: at 0.5 the sheet was "found" on
                                        # other screens and the desk, and the text there counted as the work)
HALF = 0.5                              # of the template that has to lie in the picture
REACH = 0.3                             # of the picture's width: how far from where it was the sheet is looked for first
EVERY, LOST = 0.25, 0.8                 # s between two searches; between two searches of the whole picture while it is lost
GRID = 1.04                             # sizes are tried on steps of this (so that a size made once serves again)
STEP = 2                                # the sizes tried near the last one: this many steps smaller and larger
WIDER = 4                               # ... every this many searches (and whenever the last was not sure)
SIZES = (-13, -8, -4, 0, 4, 8, 13)      # steps from the size at first: the sizes the whole picture is searched at
                                        # (0.6 to 1.65 times), and two steps either side of the best of them
LIKE = 0.35                             # print heights that differ by this much at most are of one print
SLANT = np.radians(6.0)                 # ... and slants by this much
APART_X, APART_Y = 3.0, 4.0             # print heights between two lines of one sheet, at most, across and down
SPACE = 12.0                            # ... down, where the room left under a problem for working it out lies between them
NEAR = 1.5                              # print heights beside a problem's region the gaze is still at it (the current one:
                                        # as far as the reach reading.py gives - the gaze is a degree or two off)
GROW = 12.0                             # print heights text the gaze rests on may lie above or below the sheet, to join it
SIDE = 4.0                              # ... beside it (a column of the same page)
SAME_PRINT = 0.2                        # ... and its print heights differ from the sheet's by this much at most
GUESS = 0.012                           # of the picture's width: a print's height where none was found (start(box=))
FLAT = 3.0                              # gray levels: the least spread of the picture under the template (bare desk: no match)


def sized(k, steps=0):
    """The size on the grid nearest to k, and `steps` steps from it."""
    return float(GRID ** (round(np.log(k) / np.log(GRID)) + steps))


def shrink(gray):
    """The picture (H x W) made SMALL times smaller, every pixel the mean of the ones it stands for."""
    h, w = gray.shape[0] // SMALL * SMALL, gray.shape[1] // SMALL * SMALL
    return gray[:h, :w].reshape(h // SMALL, SMALL, w // SMALL, SMALL).mean((1, 3), dtype=np.float32)


def measures(quads):
    """(boxes N x 4: left, top, right, bottom; print heights; slants in radians; lengths) of lines (N x 4 x 2)."""
    q = np.asarray(quads, float).reshape(-1, 4, 2)
    along = q[:, 1] - q[:, 0]
    return (np.concatenate([q.min(1), q.max(1)], 1), np.linalg.norm(q[:, 3] - q[:, 0], axis=1),
            np.arctan2(along[:, 1], along[:, 0]), np.linalg.norm(along, axis=1))


def apart(boxes, box):
    """(across, down): the gaps between the boxes (N x 4) and one box; 0 where they overlap that way."""
    return (np.maximum(0, np.maximum(boxes[:, 0] - box[2], box[0] - boxes[:, 2])),
            np.maximum(0, np.maximum(boxes[:, 1] - box[3], box[1] - boxes[:, 3])))


def turned(a, b):
    return np.abs(np.angle(np.exp(1j * (np.asarray(a) - b))))


def sheet(quads, seed, down=APART_Y):
    """(the lines connected to the lines `seed`: of their print, no wider gap than APART_X / `down` from one of them; that
    print's height; its slant)"""
    boxes, heights, slants, lengths = measures(quads)
    seed = [int(i) for i in seed]
    high, slant = float(np.median(heights[seed])), float(np.median(slants[seed]))
    short = lengths < 3 * heights                           # a word or a formula's piece: its slant says little
    like = (np.abs(heights / max(high, 1e-6) - 1) <= LIKE) & ((turned(slants, slant) <= SLANT) | short)
    taken = np.zeros(len(boxes), bool)
    taken[seed] = True
    todo = list(seed)
    while todo:
        across, gap = apart(boxes, boxes[todo.pop()])
        new = like & ~taken & (across <= APART_X * high) & (gap <= down * high)
        taken |= new
        todo += [int(i) for i in np.nonzero(new)[0]]
    return [int(i) for i in np.nonzero(taken)[0]], high, slant


def bounds(boxes):
    return (float(boxes[:, 0].min()), float(boxes[:, 1].min()), float(boxes[:, 2].max()), float(boxes[:, 3].max()))


def area(box):
    return max(box[2] - box[0], 0.0) * max(box[3] - box[1], 0.0)


def common(a, b):
    return area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def place(box, where):
    """A box of the first picture where it is in a later one (where: x' = k x + dx, y' = k y + dy)."""
    k, dx, dy = where
    return (k * box[0] + dx, k * box[1] + dy, k * box[2] + dx, k * box[3] + dy)


def back(box, where):
    """... and a box of a later picture where it was in the first."""
    k, dx, dy = where
    return ((box[0] - dx) / k, (box[1] - dy) / k, (box[2] - dx) / k, (box[3] - dy) / k)


class Picture:
    """A picture made small, and its transforms, kept while it is searched at several sizes."""

    def __init__(self, small):
        self.small = small.astype(np.float32)
        self.mean = float(self.small.mean())                # (taken off: the sums of squares stay small enough for floats)
        self.kept = {}

    def transforms(self, shape):
        if shape not in self.kept:
            image = self.small - self.mean
            self.kept[shape] = (fft.rfft2(image, shape), fft.rfft2(image * image, shape))
        return self.kept[shape]


class Sized:
    """The template at one size, and what of its correlation with a picture does not depend on the picture's content
    (only on its size): its transforms, and how much of it overlaps the picture at every place, and its sums there."""

    def __init__(self, template, mask, picture_shape):
        h, w = picture_shape
        th, tw = template.shape
        self.shape = (fft.next_fast_len(h + th - 1, True), fft.next_fast_len(w + tw - 1, True))
        self.cut = (slice(0, h + th - 1), slice(0, w + tw - 1))
        m = mask[::-1, ::-1].astype(np.float32)
        t = ((template - float(template[mask].mean() if mask.any() else 0.0)) * mask)[::-1, ::-1].astype(np.float32)
        self.M, self.T = fft.rfft2(m, self.shape), fft.rfft2(t, self.shape)
        ones = fft.rfft2(np.ones(picture_shape, np.float32), self.shape)
        self.n = np.maximum(np.rint(self.out(ones * self.M)), 1.0)
        st, st2 = self.out(ones * self.T), self.out(ones * fft.rfft2(t * t, self.shape))
        self.st = st
        self.vt = st2 - st * st / self.n
        self.bad = (self.vt < FLAT ** 2 * self.n) | (self.n < HALF * max(float(mask.sum()), 1.0))
        self.size = (th, tw)

    def out(self, product):
        return fft.irfft2(product, self.shape)[self.cut]

    def correlate(self, picture):
        """The normalised cross-correlation of the template (its pixels where its mask is) with the picture (a Picture),
        at every place where at least HALF of it lies in the picture (elsewhere -1). Entry [y, x] puts the template's top
        left corner at (x - width + 1, y - height + 1) of the picture. Where the picture or the template is flat, -1 too."""
        F, F2 = picture.transforms(self.shape)
        sf, sf2, sft = self.out(F * self.M), self.out(F2 * self.M), self.out(F * self.T)
        vf = sf2 - sf * sf / self.n
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = (sft - sf * self.st / self.n) / np.sqrt(np.maximum(vf, 1e-6) * np.maximum(self.vt, 1e-6))
        corr[self.bad | (vf < FLAT ** 2 * self.n)] = -1.0
        return corr


class Target:
    def __init__(self):
        self.lock = threading.Lock()
        self.clear()

    def clear(self):
        with self.lock:
            self.template = self.mask = None    # the sheet's look in the first picture, made small; where it was seen
            self.origin = (0, 0)                # the template's top left corner, in the first picture's small pixels
            self.box = None                     # the sheet: (left, top, right, bottom) in the first picture's pixels
            self.high, self.slant = 0.0, 0.0   # its print's height there, and its slant
            self.regions = []                   # [(key, box)]: the problems on it, in the first picture's pixels
            self.where = None                   # (k, dx, dy): the first picture -> the latest; None: not in sight
            self.last = (1.0, 0.0, 0.0)         # where it was last found
            self.score, self.searched, self.count = 0.0, None, 0
            self.how = None                     # how it was last looked for: "near" where it was, or "far" (anywhere)
            self.off = None                     # the phone time before which it is not looked for (lose())
            self.sizes = {}                     # the template made larger or smaller: {k: (template, mask)}

    @property
    def ready(self):
        return self.template is not None

    # the sheet ----------------------------------------------------------------------------------------------------------------
    def start(self, gray, t, quads, members, box=None):
        """The target from now on: the sheet the lines `members` are on, in the picture `gray` (H x W) of phone time t.
        box: a problem's region the fine-tuned model cut there (reading.py, "ft", "det" - 2026-12-06 23:20): the sheet
        holds it as well, and with no line in it the sheet is that region (its print's height guessed: GUESS)."""
        if len(members):
            lines, high, slant = sheet(quads, members, down=SPACE)
            found = bounds(measures(quads)[0][lines])
        else:
            found, high, slant = box, GUESS * gray.shape[1], 0.0
        if box is not None:
            found = (min(found[0], box[0]), min(found[1], box[1]), max(found[2], box[2]), max(found[3], box[3]))
        small = shrink(gray)
        with self.lock:
            self.template = self.mask = None
            self.box, self.high, self.slant = tuple(float(v) for v in found), high, slant
            self.regions = []
            self.cut(small, (1.0, 0.0, 0.0))
            self.where = self.last = (1.0, 0.0, 0.0)
            self.score, self.searched = 1.0, t

    def cut(self, small, where):
        """The template of the sheet's box (and the paper around it), from a picture it is `where` in. What was seen of it
        before stays as it was; the rest is taken from this picture, as far as it shows it."""
        k, dx, dy = where
        x0, y0, x1, y1 = self.box
        mx, my = MARGIN * (x1 - x0) + self.high, MARGIN * (y1 - y0) + self.high
        left, top = int(np.floor((x0 - mx) / SMALL)), int(np.floor((y0 - my) / SMALL))
        right, bottom = int(np.ceil((x1 + mx) / SMALL)), int(np.ceil((y1 + my) / SMALL))
        if self.template is not None:                       # the sheet only grows: the old template lies in the new one
            left, top = min(left, self.origin[0]), min(top, self.origin[1])
            right = max(right, self.origin[0] + self.template.shape[1])
            bottom = max(bottom, self.origin[1] + self.template.shape[0])
        ys, xs = np.mgrid[top:bottom, left:right].astype(np.float64)
        cx, cy = k * xs + dx / SMALL, k * ys + dy / SMALL   # where those pixels are in this picture, made small
        h, w = small.shape
        mask = (cx >= 0) & (cx <= w - 1) & (cy >= 0) & (cy <= h - 1)
        template = ndimage.map_coordinates(small, [cy, cx], order=1, mode="nearest").astype(np.float32)
        if self.template is not None:
            a, b = self.origin[1] - top, self.origin[0] - left
            th, tw = self.template.shape
            old = self.mask
            template[a:a + th, b:b + tw] = np.where(old, self.template, template[a:a + th, b:b + tw])
            mask[a:a + th, b:b + tw] |= old
        self.template, self.mask, self.origin, self.sizes = template, mask, (left, top), {}

    def scaled(self, k, shape):
        """The template at k times its size (a Sized, for pictures made small of that shape; None: too small for it)."""
        key = (round(float(k), 3), shape)
        if key not in self.sizes:
            if len(self.sizes) > 40:
                self.sizes.clear()
            template = ndimage.zoom(self.template, key[0], order=1, prefilter=False)
            mask = ndimage.zoom(self.mask.astype(np.float32), key[0], order=1, prefilter=False) > 0.99
            ok = min(template.shape) >= 6 and mask.sum() >= 36 and template.shape[0] < 3 * shape[0] and template.shape[1] < 3 * shape[1]
            self.sizes[key] = Sized(template, mask, shape) if ok else None
        return self.sizes[key]

    def search(self, picture, sizes, near=None):
        """(correlation, where) of the best place of the sheet in the picture (a Picture) at those sizes - near where
        `near` puts it (within REACH), or anywhere when that is None."""
        best = (-1.0, None, None)
        th0, tw0 = self.template.shape
        ox, oy = self.origin
        for k in sizes:
            sized = self.scaled(k, picture.small.shape)
            if sized is None:
                continue
            th, tw = sized.size
            ky, kx = th / th0, tw / tw0                     # the size it has really been made (whole pixels)
            corr = sized.correlate(picture)
            if near is not None:                            # where its middle was, put at this size
                k0, dx0, dy0 = near
                mx, my = ox + tw0 / 2, oy + th0 / 2
                u = k0 * mx + dx0 / SMALL - kx * tw0 / 2 + tw - 1
                v = k0 * my + dy0 / SMALL - ky * th0 / 2 + th - 1
                r = REACH * picture.small.shape[1]
                ys, xs = np.ogrid[:corr.shape[0], :corr.shape[1]]
                corr = np.where((np.abs(xs - u) <= r) & (np.abs(ys - v) <= r), corr, -1.0)
            y, x = np.unravel_index(int(np.argmax(corr)), corr.shape)
            if corr[y, x] > best[0]:
                u, v = x - tw + 1, y - th + 1               # the template's corner in the picture, made small
                size = (kx + ky) / 2
                best = (float(corr[y, x]), (size, (u - size * ox) * SMALL, (v - size * oy) * SMALL), k)
        return best

    def find(self, small, near, last=None):
        """(correlation, where - None: not found, how: "near" or "far") of the sheet in a picture made small: near `near`
        first (where it was in the picture before; while it is out of sight, `last`: where it was last seen - a wearer
        who looks back at the sheet mostly sits as before), then anywhere (at the sizes SIZES, and between them around
        the best). Anywhere it has to be liker (SURE_FAR): the whole picture at a dozen sizes is half a million places,
        and among so many another screen full of print comes to look like the sheet by chance."""
        picture = Picture(small)
        about = near if near is not None else last
        if about is not None:
            k = about[0]
            wider = near is None or self.count % WIDER == 0 or self.score < SURE + 0.15
            steps = (-STEP, 0, STEP) if wider else (0,)
            score, where, _ = self.search(picture, [sized(k, step) for step in steps], about)
            if score >= SURE:
                return score, where, "near"
        score, where, size = self.search(picture, [sized(1.0, step) for step in SIZES])
        if size is not None:
            finer = self.search(picture, (sized(size, -STEP), sized(size, STEP)))
            if finer[0] > score:
                score, where = finer[:2]
        return score, (where if score >= SURE_FAR else None), "far"

    def follow(self, gray, t):
        """Where the sheet is in the picture `gray` of phone time t (not searched again within EVERY seconds - LOST while
        it is out of sight)."""
        if not self.ready:
            return
        with self.lock:
            if self.off is not None and 0 <= self.off - t < 600:
                return
            if self.searched is not None and 0 <= t - self.searched < (EVERY if self.where is not None else LOST):
                return
            self.searched, self.count = t, self.count + 1
            self.score, self.where, self.how = self.find(shrink(gray), self.where, self.last)
            if self.where is not None:
                self.last = self.where

    def lose(self, until):
        """The sheet is not where it was found - what the gaze is on there is told to be a screen (reading.py) - so it is
        out of sight, and not looked for again before phone time `until`."""
        with self.lock:
            self.where, self.off = None, until

    def locate(self, gray):
        """Where the sheet is in the picture `gray` (None: not in it) - asked of an older picture than the latest one, so
        nothing of the following is changed."""
        with self.lock:
            if not self.ready:
                return None
            return self.find(shrink(gray), self.where or self.last)[1]

    # what is asked of it -----------------------------------------------------------------------------------------------------
    def inside(self, points, reach):
        """For every point (M x 2, the picture's pixels): it is on the sheet's box, or within `reach` of it. None of them
        while the sheet is out of sight."""
        points = np.asarray(points, float).reshape(-1, 2)
        with self.lock:
            where, box = self.where, self.box
        if where is None or box is None:
            return np.zeros(len(points), bool)
        x0, y0, x1, y1 = place(box, where)
        return ((points[:, 0] >= x0 - reach) & (points[:, 0] <= x1 + reach)
                & (points[:, 1] >= y0 - reach) & (points[:, 1] <= y1 + reach))

    def within(self, points, reach):
        """For every point (M x 2): it is in one of the problems' regions, or within `reach` of it (a figure of a problem is
        as much the work as its text). None of them while the sheet is out of sight."""
        points = np.asarray(points, float).reshape(-1, 2)
        with self.lock:
            where, regions = self.where, list(self.regions)
        out = np.zeros(len(points), bool)
        if where is None:
            return out
        for _, box in regions:
            x0, y0, x1, y1 = place(box, where)
            out |= ((points[:, 0] >= x0 - reach) & (points[:, 0] <= x1 + reach)
                    & (points[:, 1] >= y0 - reach) & (points[:, 1] <= y1 + reach))
        return out

    def at(self, point, reach, current=None):
        """The problem (key) the point is at: the region it is in, or right beside (NEAR print heights) - the current one
        (`current`) as far as `reach` from it, so that the gaze being a degree or two off does not take the wearer from
        it. None: none - text there no problem is known at is asked about (reading.py), a new problem perhaps."""
        with self.lock:
            where, regions, high = self.where, list(self.regions), self.high
        if where is None:
            return None
        near = min(reach, NEAR * where[0] * high)
        best = None
        for key, box in regions:
            x0, y0, x1, y1 = place(box, where)
            gap = np.hypot(max(x0 - point[0], 0, point[0] - x1), max(y0 - point[1], 0, point[1] - y1))
            middle = np.hypot((x0 + x1) / 2 - point[0], (y0 + y1) / 2 - point[1])
            if gap <= (reach if key == current else near) and (best is None or (gap, middle) < best[0]):
                best = ((gap, middle), key)
        return best[1] if best else None

    def fits(self, quads, members, where):
        """Whether the region of the lines `members` (of a picture the sheet is `where` in) belongs to it: "in" it lies on
        the sheet, "join" it is the same sheet's further text (the same print, near it), None: other text."""
        if where is None or self.box is None:
            return None
        boxes, heights, slants, lengths = measures(quads)
        mine = list(members)
        box, sheet_now = bounds(boxes[mine]), place(self.box, where)
        if common(box, sheet_now) >= 0.6 * max(area(box), 1.0):
            return "in"
        middles = (boxes[:, :2] + boxes[:, 2:]) / 2
        on = ((middles[:, 0] >= sheet_now[0]) & (middles[:, 0] <= sheet_now[2])
              & (middles[:, 1] >= sheet_now[1]) & (middles[:, 1] <= sheet_now[3]))
        long = on & (lengths >= 3 * heights)
        high = float(np.median(heights[on])) if on.sum() >= 2 else where[0] * self.high     # the sheet's print, as it is now
        slant = float(np.median(slants[long])) if long.sum() >= 2 else self.slant
        if abs(float(np.median(heights[mine])) / max(high, 1e-6) - 1) > SAME_PRINT:
            return None
        long = [i for i in mine if lengths[i] >= 3 * heights[i]]
        if long and turned(float(np.median(slants[long])), slant) > SLANT:
            return None
        across, down = apart(np.array([box]), sheet_now)    # beside it (a next column), above or below it (the page goes
        return "join" if across[0] <= SIDE * high and down[0] <= GROW * high else None      # on), or both: near it

    def join(self, gray, quads, members, where):
        """The text of the lines `members` - and what is connected to it - is the sheet's too: its box grows, and the
        template with it (from this picture, the sheet `where` in it)."""
        lines, _, _ = sheet(quads, members, down=SPACE)
        grown = back(bounds(measures(quads)[0][lines]), where)
        with self.lock:
            b = self.box
            self.box = (min(b[0], grown[0]), min(b[1], grown[1]), max(b[2], grown[2]), max(b[3], grown[3]))
            self.cut(shrink(gray), where)

    def grow(self, gray, box, where):
        """A problem's region (a box of the picture `gray`, the sheet `where` in it) the fine-tuned model cut is on the
        sheet: its box grows to hold it, and the template with it (reading.py, "ft", "det" - 2026-12-06 23:20)."""
        grown = back(box, where)
        with self.lock:
            b = self.box
            self.box = (min(b[0], grown[0]), min(b[1], grown[1]), max(b[2], grown[2]), max(b[3], grown[3]))
            self.cut(shrink(gray), where)

    def holds(self, box, where):
        """Whether most of a box (of a picture the sheet is `where` in) lies on the sheet's box."""
        with self.lock:
            sheet_box = self.box
        if sheet_box is None or where is None:
            return False
        return common(box, place(sheet_box, where)) >= 0.6 * max(area(box), 1.0)

    def add(self, key, box, where):
        """A problem's region (a box of a picture the sheet is `where` in)."""
        with self.lock:
            self.regions.append((key, back(box, where)))

    def put(self, key, box, where):
        """A known problem's region lies here now (a box of a picture the sheet is `where` in): the model cut it again
        under the gaze, off where the sheet's place put it (2026-12-07: the sheet is followed only roughly - its size and
        place are off by a tenth from look to look, and its size walks: 1.0 to 0.26 in 90 s of a sheet that stayed as large
        as it was, the user's recording of 14:22 - so a region kept once came to lie small beside the problem, and the gaze
        on the problem counted as on nothing). Its region is that box from now."""
        moved = back(box, where)
        with self.lock:
            kept, done = [], False
            for name, other in self.regions:
                if name != key:
                    kept.append((name, other))
                elif not done:
                    kept.append((key, moved))
                    done = True
            self.regions = kept if done else kept + [(key, moved)]

    def match(self, box, where):
        """The problem whose region a box (of a picture the sheet is `where` in) is: most of the smaller of the two in the
        other - of several, the one that shares most, then the one whose middle is nearest the box's (regions that have
        come to lie small inside it all share everything: until 2026-12-07 the first kept won then). None: none is."""
        mine = back(box, where)
        with self.lock:
            regions = list(self.regions)
        best = None
        for key, other in regions:
            share = common(mine, other) / max(min(area(mine), area(other)), 1.0)
            far = float(np.hypot((mine[0] + mine[2] - other[0] - other[2]) / 2, (mine[1] + mine[3] - other[1] - other[3]) / 2))
            if share >= 0.5 and (best is None or (round(share, 2), -far) > best[0]):
                best = ((round(share, 2), -far), key)
        return best[1] if best else None

    def shown(self):
        """(the sheet's box, [(key, box)] of the problems) where they are now in the picture; None: out of sight."""
        with self.lock:
            if self.where is None or self.box is None:
                return None
            return place(self.box, self.where), [(key, place(box, self.where)) for key, box in self.regions]
