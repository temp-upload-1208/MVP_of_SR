"""The surface the gaze is on - a sheet of paper, or something else that carries print (2026-12-05; server only).

The user, of a recording (20261205/163858): the problem's box "굉장히 이상한 위치까지 잡히는 것" - the first problem kept
was a region from a window on the monitor down into the sheet held in front of it, and its picture showed both. Until
then a sheet was "the lines of text connected to the ones under the gaze" (target.sheet(): one print size, no wide gap) -
and print on a screen behind the sheet is connected to the sheet's by that. The user's wish: "가벼운 SAM같은걸 통과시켜서
정확히 문제에 대한 ROI 영역을 잡아도 좋을 것 같아 ... 당연히 서버에서 처리하게 해주고".

What a segmentation model can and cannot say here: a problem is no object - a number, some lines, a figure, five choices
and blank paper, parted from the next problem by nothing but more blank paper - and a model that cuts a picture into
objects gives a letter, a figure or the whole sheet for it, never "problem 12". The sheet of paper is an object, with an
edge all round. So the model is asked for that:

    the surface   the object under the gaze (SAM 2.1 tiny, asked at the gaze - and at the gaze together with the lines
                  of text nearest it, which says "the thing all of these are on"). Of the masks it gives, the largest that
                  is a light, plain, unbroken surface is taken.
    a sheet       ... whose four corners make a page that stands upright: seen from the front (the camera's focal length
                  tells how a page seen askew really is: sides()) it is between half and nine tenths as wide as high,
                  and its lines of print run across its short side. It is not asked what it is made of: a pad held
                  upright with a page on it (an iPad 0.70-0.75, a Galaxy Tab 0.63) is a sheet by this as well - the
                  user, the same day: "종이 또는 아이패드, 갤럭시 노트와 같은 전자 패드까지 같이 고려할 순 없겠지?"
                  (not tried with a pad).
    no sheet      a dark or coloured surface (a terminal, a desk mat, a hand), a surface lying on its side with the print
                  along its long side (a monitor, a window on it - and a pad laid on its side: it cannot be told from
                  those), a very long one (a phone, 0.46), or one that is not cleanly cut out (a sheet together with
                  what lies beside it, a part of a window).
    not told      a light plain surface cut by the picture's edge: its corners are not all there. It is taken for a sheet
                  (the wearer bent over a sheet sees it so; a screen is mostly seen whole).

What is done with it is reading.py's: only the lines printed on that surface belong to the sheet and to a problem's
region, print on what is no sheet is never the work, and another sheet of paper than the one worked on becomes the work
when the gaze rests on it (a page turned).

Nothing is fetched when it runs: the model is a folder of this server (models/sam2_tiny: config.json,
preprocessor_config.json, processor_config.json, model.safetensors - facebook/sam2.1-hiera-tiny from Hugging Face, Apache
2.0, put there once by hand). The `transformers` package it is loaded with is the LLM worker's (rppg_demo_server/env),
borrowed by its folder: this environment has PyTorch but not that package.

    paper = Paper(folder, gpu)          loads on a thread; paper.ready
    found = paper.under(picture, point, quads)      Surface, or None while the model is not there
    found.paper                         True: a sheet; False: no sheet; None: not told (cut by the picture's edge)
    found.holds(quads)                  for every line of text: it is printed on that surface
    found.why, found.ratio, ...         what it was told by (the worker's log has them)
    found.outline()                     its edge, for showing it (the programs' 분석용 모드 lays it over the picture)

Tried on stills of the recording above (2026-12-05) - see README.
"""

import glob
import os
import sys
import threading
import time

import numpy as np

SMALLER = 4                             # the masks are kept this many times smaller than the picture
FOCAL = 890.0 / 1600                    # the scene camera's focal length, in picture widths (flat.py's)
POINTS = 4                              # points a prompt has (the gaze, and the lines of text nearest it)
SURE = 0.45                             # how sure the model has to be of a mask, to be looked at at all
LEAST = 0.03                            # of the picture a sheet takes at least (less: a paragraph, a key, a button)
SOLID = 0.85                            # of its hull a sheet fills (a hand over its edge takes a bite out) - on the stills of
CERTAIN = 0.75                          # 2026-12-05 the sheet itself: 0.97-1.00, and the model 0.93-0.98 sure of it; a sheet
MIXED = 0.25                            # with the desk mat beside it, parts of windows on the monitor: under 0.9, or under 0.75
                                        # sure. MIXED: of a sheet that may be coloured and no print (a hand on it: 0.2)
PLAIN = 75                              # how far apart a surface's red, green and blue may lie (its middle pixel)
ODD = (28, 0.55)                        # a pixel this much more coloured than the surface's middle one, and lighter than
                                        # this much of it (so no print), is of something else
DARK = (60.0, 0.45)                    # a surface darker than this, or than this much of the picture's light parts, is none
PAGE = (0.50, 0.93)                     # a page's short side by its long one (A4 0.71, 8절 0.69, letter 0.77)
LYING = 0.90                            # ... and under this, print along its long side says it lies on its side
EDGE = 2                                # pixels of the small mask from the picture's edge: cut by it
REACH = 5                               # pixels of the small mask a line's middle may lie beside the surface
SAME = 0.92                             # masks overlapping this much are one: only the surer is judged (2026-12-06)
KEEP = 0.3                              # what a surface's overlap with the one told a moment before adds to its choice
KEPT = 1.0                              # s that one is gone by
GRAY = np.array([0.299, 0.587, 0.114], np.float32)
BORROWED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rppg_demo_server", "env", "lib",
                        "python3*", "site-packages")          # (the rPPG demo server's folder beside this one)


class Surface:
    def __init__(self, mask, quad, whole, ratio, upright, paper, why, share, light, sure, solid=0.0, odd=0.0):
        self.mask, self.quad, self.whole, self.ratio, self.upright = mask, quad, whole, ratio, upright
        self.paper, self.why, self.share, self.light, self.sure = paper, why, share, light, sure
        self.solid, self.odd = solid, odd                   # of its hull it fills; of it that is neither paper nor print
        self.near = None

    def holds(self, quads):
        """For every line of text (N x 4 x 2, the picture's pixels): its middle lies on this surface, or right beside."""
        from scipy import ndimage
        quads = np.asarray(quads, float).reshape(-1, 4, 2)
        if self.near is None:
            self.near = ndimage.binary_dilation(self.mask, iterations=REACH)
        middle = np.round(quads.mean(1) / SMALLER).astype(int)
        h, w = self.near.shape
        inside = (middle[:, 0] >= 0) & (middle[:, 0] < w) & (middle[:, 1] >= 0) & (middle[:, 1] < h)
        out = np.zeros(len(quads), bool)
        out[inside] = self.near[middle[inside, 1], middle[inside, 0]]
        return out

    def covers(self, box):
        """Of a box of the picture (left, top, right, bottom): how much lies on this surface (0-1; what of the box is
        outside the picture is not counted)."""
        h, w = self.mask.shape
        left, top = max(int(box[0] / SMALLER), 0), max(int(box[1] / SMALLER), 0)
        right, bottom = min(int(np.ceil(box[2] / SMALLER)), w), min(int(np.ceil(box[3] / SMALLER)), h)
        if right <= left or bottom <= top:
            return 0.0
        return float(self.mask[top:bottom, left:right].mean())

    def outline(self, fine=0.004):
        """Its edge as it was cut out, for showing it on the picture: a polygon in the picture's pixels (K x 2; none: K = 0)."""
        import cv2
        found, _ = cv2.findContours(self.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not found:
            return np.zeros((0, 2))
        edge = max(found, key=cv2.contourArea)
        edge = cv2.approxPolyDP(edge, fine * cv2.arcLength(edge, True), True).reshape(-1, 2)
        return edge.astype(float) * SMALLER + SMALLER / 2

    def told(self):
        number = lambda value: "-" if value is None else f"{value:.2f}"       # noqa: E731
        kind = {True: "sheet", False: "no sheet", None: "not told"}[self.paper]
        return (f"{kind} ({self.why}): share {self.share:.3f} light {self.light:.0f} solid {self.solid:.2f} odd {self.odd:.2f} "
                f"ratio {number(self.ratio)} upright {self.upright} sure {self.sure:.2f}")


def sides(quad, size, focal=FOCAL):
    """(how wide, how high) the page really is whose corners - top left, top right, bottom left, bottom right - are seen
    at `quad` (4 x 2) in a picture of `size`: its sides' lengths against one another, as from straight in front of it.
    (Zhang & He, "Whiteboard scanning and image enhancement", 2007 - with the focal length known.)"""
    f = focal * size[0]
    m = np.concatenate([(np.asarray(quad, float) - (size[0] / 2, size[1] / 2)) / f, np.ones((4, 1))], axis=1)
    m1, m2, m3, m4 = m
    k2 = np.cross(m1, m4) @ m3 / (np.cross(m2, m4) @ m3)
    k3 = np.cross(m1, m4) @ m2 / (np.cross(m3, m4) @ m2)
    return float(np.linalg.norm(k2 * m2 - m1)), float(np.linalg.norm(k3 * m3 - m1))


def corners(mask):
    """(the surface's four corners in the mask's pixels - top left, top right, bottom left, bottom right; None: it has
    not four -, how much of its hull it fills, whether the picture's edge cuts it)"""
    import cv2
    found, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not found:
        return None, 0.0, True
    outline = max(found, key=cv2.contourArea)
    hull = cv2.convexHull(outline)
    solid = float(mask.sum()) / max(float(cv2.contourArea(hull)), 1.0)
    points = hull.reshape(-1, 2)
    h, w = mask.shape
    cut = bool((points[:, 0] <= EDGE).any() or (points[:, 1] <= EDGE).any()
               or (points[:, 0] >= w - 1 - EDGE).any() or (points[:, 1] >= h - 1 - EDGE).any())
    around = cv2.arcLength(hull, True)
    quad = None
    for share in (0.012, 0.02, 0.03, 0.045, 0.06, 0.08):
        tried = cv2.approxPolyDP(hull, share * around, True).reshape(-1, 2)
        if len(tried) == 4:
            quad = tried.astype(float)
            break
        if len(tried) < 4:
            break
    if quad is not None:                                    # round the middle, from the corner nearest the picture's top left
        middle = quad.mean(0)
        quad = quad[np.argsort(np.arctan2(quad[:, 1] - middle[1], quad[:, 0] - middle[0]))]
        quad = np.roll(quad, -int(np.argmin(quad.sum(1))), axis=0)
        quad = quad[[0, 1, 3, 2]]
    return quad, solid, cut


def lines_run(quads):
    """The direction the lines of text run in (a unit vector; None: too few long lines to say)."""
    quads = np.asarray(quads, float).reshape(-1, 4, 2)
    if not len(quads):
        return None
    along = quads[:, 1] - quads[:, 0]
    wide, high = np.linalg.norm(along, axis=1), np.linalg.norm(quads[:, 3] - quads[:, 0], axis=1)
    long = wide >= 4 * high
    if long.sum() < 3:
        return None
    angle = float(np.median(np.arctan2(along[long, 1], along[long, 0])))
    return np.array([np.cos(angle), np.sin(angle)])


def fill(mask):
    """The mask with its holes filled (the print on a sheet, a hand over its middle): what is inside its outer edges.
    (scipy's binary_fill_holes did this until 2026-12-06 - the same, some ten times slower.)"""
    import cv2
    found, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros(mask.shape, np.uint8)
    if found:
        cv2.drawContours(out, found, -1, 1, thickness=cv2.FILLED)
    return out.astype(bool)


def judged(mask, picture_small, sure, size, quads=None, bright=None, filled=False):
    """A mask (of the small picture) as a Surface: what it is told to be, and by what. bright: how light the small
    picture's light parts are (its 95th percentile; worked out here when not given); filled: the mask's holes are."""
    quads = None if quads is None else np.asarray(quads, float).reshape(-1, 4, 2)
    if not filled:
        mask = fill(mask)
    share = float(mask.mean())
    pixels = picture_small[mask].astype(np.int16)
    lights, spreads = pixels @ np.array([0.299, 0.587, 0.114]), pixels.max(1) - pixels.min(1)
    light, spread = float(np.median(lights)), float(np.median(spreads))
    odd = float(np.mean((spreads > spread + ODD[0]) & (lights > ODD[1] * light)))      # coloured, and not print: other stuff
    if bright is None:
        bright = float(np.percentile((picture_small.astype(np.float32) @ GRAY)[::2, ::2], 95))
    quad, solid, cut = corners(mask)
    ratio = upright = None
    if quad is not None and not cut:
        wide, high = sides(quad * SMALLER, size)
        if min(wide, high) > 0 and np.isfinite(wide) and np.isfinite(high):
            ratio = min(wide, high) / max(wide, high)
            run = lines_run(quads[surface_holds(mask, quads)]) if quads is not None and len(quads) else None
            if run is not None:
                across = (quad[1] - quad[0]) + (quad[3] - quad[2])
                down = (quad[2] - quad[0]) + (quad[3] - quad[1])
                along_wide = abs(run @ across) / np.linalg.norm(across) >= abs(run @ down) / np.linalg.norm(down)
                upright = bool(wide <= high) if along_wide else bool(high <= wide)
    if light < max(DARK[0], DARK[1] * bright):
        paper, why = False, "dark"
    elif spread > PLAIN:
        paper, why = False, "coloured"
    elif share < LEAST:
        paper, why = False, "small"
    elif solid < SOLID or sure < CERTAIN or odd > MIXED:    # a sheet together with what lies beside it, a part of a window
        paper, why = False, "unclear"
    elif cut or ratio is None:
        paper, why = None, "cut by the edge" if cut else "no four corners"
    elif ratio < PAGE[0]:
        paper, why = False, "long"
    elif upright is False and ratio <= LYING:
        paper, why = False, "lying"
    elif ratio <= PAGE[1]:
        paper, why = True, "page"
    else:
        paper, why = None, "square"
    return Surface(mask, None if quad is None else quad * SMALLER, not cut, ratio, upright, paper, why, share, light, float(sure),
                   solid, odd)


def surface_holds(mask, quads):
    quads = np.asarray(quads, float).reshape(-1, 4, 2)
    middle = np.round(quads.mean(1) / SMALLER).astype(int)
    h, w = mask.shape
    inside = (middle[:, 0] >= 0) & (middle[:, 0] < w) & (middle[:, 1] >= 0) & (middle[:, 1] < h)
    out = np.zeros(len(quads), bool)
    out[inside] = mask[middle[inside, 1], middle[inside, 0]]
    return out


class Paper:
    def __init__(self, folder, gpu=1, log=print):
        self.folder, self.gpu, self.log = folder, gpu, log
        self.ready, self.failed = False, None
        self.lock = threading.Lock()
        self.model = self.processor = self.torch = None
        self.last = None                                    # (monotonic time, its mask): the sheet told last (under())
        threading.Thread(target=self.load, name="paper-load", daemon=True).start()

    def load(self):
        started = time.perf_counter()
        try:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
            os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
            import torch
            try:
                import transformers                         # noqa: F401
            except ImportError:                             # the LLM worker's environment has it: borrowed, behind this one's
                for extra in sorted(glob.glob(BORROWED)):
                    if extra not in sys.path:
                        sys.path.append(extra)
            from transformers import Sam2Model, Sam2Processor
            device = torch.device(f"cuda:{self.gpu}" if torch.cuda.is_available() else "cpu")
            processor = Sam2Processor.from_pretrained(self.folder, local_files_only=True)
            model = Sam2Model.from_pretrained(self.folder, local_files_only=True).to(device).eval()
            self.torch, self.processor, self.model, self.device = torch, processor, model, device
            self.masks(np.full((1200, 1600, 3), 255, np.uint8), [[(800.0, 600.0)] * POINTS])       # once through it
            self.ready = True
            self.log(f"paper model ready on {device} in {time.perf_counter() - started:.1f} s")
        except Exception as error:                          # noqa: BLE001 - the judging goes on without it, as before
            self.failed = repr(error)
            self.log(f"NO PAPER MODEL: {error!r}")

    def masks(self, picture, prompts):
        """For every prompt (POINTS points each, the picture's pixels): three masks of the small picture (bool) and how
        sure the model is of each - (P x 3 x h x w, P x 3) - and how much each of the P x 3 masks overlaps each other
        one (P*3 x P*3: what they share of what they take together)."""
        torch = self.torch
        height, width = picture.shape[:2]
        with self.lock, torch.inference_mode():
            inputs = self.processor(images=picture, input_points=[[[list(map(float, point)) for point in prompt] for prompt in prompts]],
                                    input_labels=[[[1] * len(prompt) for prompt in prompts]], return_tensors="pt").to(self.device)
            out = self.model(**inputs, multimask_output=True)
            small = torch.nn.functional.interpolate(out.pred_masks[0].float(), size=(height // SMALLER, width // SMALLER),
                                                    mode="bilinear", align_corners=False) > 0
            flat = small.reshape(small.shape[0] * small.shape[1], -1).float()
            shared = flat @ flat.T
            taken = shared.diagonal()
            overlap = shared / (taken[:, None] + taken[None, :] - shared).clamp(min=1.0)
            return small.cpu().numpy(), out.iou_scores[0].float().cpu().numpy(), overlap.cpu().numpy()

    def under(self, picture, point, quads=None, every=False):
        """The surface the point (x, y: the gaze) is on in the picture (H x W x 3), as told with the lines of text found in
        it (N x 4 x 2; None: its print's direction is not asked). None: the model is not there (yet)."""
        if not self.ready:
            return None
        from scipy import ndimage
        height, width = picture.shape[:2]
        point = (float(min(max(point[0], 0), width - 1)), float(min(max(point[1], 0), height - 1)))
        prompts = [[point] * POINTS]
        if quads is not None and len(quads):                # ... and with the lines nearest the gaze: what they all are on
            middles = np.asarray(quads, float).reshape(-1, 4, 2).mean(1)
            nearest = middles[np.argsort(np.linalg.norm(middles - point, axis=1))[:POINTS - 1]]
            close = [tuple(map(float, middle)) for middle in nearest if np.linalg.norm(middle - point) <= 0.12 * width]
            if close:
                prompts.append(([point] + close + [point] * POINTS)[:POINTS])
        small = picture[SMALLER // 2::SMALLER, SMALLER // 2::SMALLER][:height // SMALLER, :width // SMALLER]
        at = (min(int(point[1] / SMALLER), small.shape[0] - 1), min(int(point[0] / SMALLER), small.shape[1] - 1))
        beside = [(float(x * SMALLER), float(y * SMALLER)) for y, x in bare(small, at)]
        prompts += [[place] * POINTS for place in beside]   # asked on print, the model gives the paragraph: so it is asked on
        if len(beside) >= 2:                                # the bare paper beside it as well, at each place and at all of them
            prompts.append((beside * POINTS)[:POINTS])
        masks, sures, overlap = self.masks(picture, prompts)
        masks, sures = masks.reshape(-1, *masks.shape[2:]), sures.reshape(-1)
        bright = float(np.percentile((small.astype(np.float32) @ GRAY)[::2, ::2], 95))
        found, judged_ = [], []
        for n in np.argsort(-sures, kind="stable"):         # the surest first; a mask that is one of those already judged
            sure = float(sures[n])                          # is not judged again (the prompts are near one another: of their
            if sure < SURE:                                 # 18 masks, a few are different - 2026-12-06, the time a look took
                break                                       # went mostly into judging the same mask over and over)
            if any(overlap[n, k] > SAME for k in judged_):
                continue
            judged_.append(n)
            parts, count = ndimage.label(fill(masks[n]))
            if not count:
                continue
            mine = parts[at]
            if not mine:                                    # the gaze on a letter: the paper around it, where it is right beside
                y0, x0 = max(at[0] - 3, 0), max(at[1] - 3, 0)
                near = parts[y0:at[0] + 4, x0:at[1] + 4]
                mine = int(np.bincount(near[near > 0]).argmax()) if (near > 0).any() else 0
            if mine:
                found.append(judged(parts == mine, small, sure, (width, height), quads, bright, filled=True))
        if every:
            return found
        if not found:
            return Surface(np.zeros(small.shape[:2], bool), None, True, None, None, False, "nothing", 0.0, 0.0, 0.0)
        fine = [surface for surface in found if surface.paper is not False]     # a sheet, or what may be one: the cleanest cut
        if fine:                                            # (the sheet alone fills its hull; with the mat beside it, it does not)
            last = self.last if self.last is not None and time.monotonic() - self.last[0] < KEPT else None
            if last is not None and last[1].shape != small.shape[:2]:
                last = None

            def chosen(surface):                            # ... and of two alike, the one told a moment before: the sheet
                kept = 0.0                                  # does not change from look to look (2026-12-06, the user: "너무
                if last is not None:                        # 튀는 것 같아서")
                    both = float(np.count_nonzero(surface.mask & last[1]))
                    kept = both / max(float(np.count_nonzero(surface.mask | last[1])), 1.0)
                return 2 * min(surface.solid, 1.0) + surface.sure + KEEP * kept

            best = max(fine, key=chosen)
            self.last = (time.monotonic(), best.mask)
            return best
        for whys in (("lying", "long"), ("unclear",)):      # a screen, before what could not be told, before a letter or a key
            told = [surface for surface in found if surface.why in whys]
            if told:
                return max(told, key=lambda surface: surface.share)
        return max(found, key=lambda surface: surface.share)


def bare(small, at, most=POINTS):
    """Places of bare paper beside the gaze (rows and columns of the small picture; at: the gaze there): as light as the
    lightest of what is around, nothing drawn on them - one to each side of the gaze at most."""
    from scipy import ndimage
    gray = small.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    h, w = gray.shape
    span, ring = max(int(0.09 * w), 12), 0.05 * w
    y0, x0 = max(at[0] - span, 0), max(at[1] - span, 0)
    part = gray[y0:min(at[0] + span + 1, h), x0:min(at[1] + span + 1, w)]
    smooth = ndimage.uniform_filter(part, 5, mode="nearest")
    rough = ndimage.uniform_filter(np.abs(part - smooth), 5, mode="nearest")
    plain = (smooth >= np.percentile(smooth, 80) - 6) & (rough <= max(float(np.percentile(rough, 30)), 1.0))
    ys, xs = np.nonzero(plain)
    if not len(ys):
        return []
    dy, dx = ys + y0 - at[0], xs + x0 - at[1]
    far = np.hypot(dy, dx)
    out = []
    for side in ((dy < 0) & (dx < 0), (dy < 0) & (dx >= 0), (dy >= 0) & (dx < 0), (dy >= 0) & (dx >= 0)):
        of = np.nonzero(side & (far >= 0.4 * ring))[0]
        if len(of):
            k = of[np.argmin(np.abs(far[of] - ring))]
            out.append((int(ys[k] + y0), int(xs[k] + x0)))
    return out[:most]
