"""Text in a picture, on this computer: where the lines of text are (find) and what they say (read).

The two models are PaddleOCR's PP-OCRv5 mobile ones (Apache-2.0) - the text detector and the Korean recogniser (Korean,
Latin letters, digits, signs: 11,945 characters) - in the ONNX form the RapidOCR project publishes, run by onnxruntime on
the CPU. They are files of this program (models/ocr, inside the exe); nothing is fetched or sent when it runs.

    ocr = Ocr()
    quads, scores = ocr.find(picture)       picture: H x W x 3 uint8 RGB.  quads: N x 4 x 2, the corners of each line of text
                                            (top left, top right, bottom right, bottom left) in the picture's pixels
    ocr.read(picture, quads)                [(text, confidence 0-1)] of those lines

What is done around the models is PaddleOCR's own recipe (DB post-processing for the detector, CTC decoding for the
recogniser), written here with numpy, scipy and Pillow so that the program needs no OpenCV.

The same file runs on the user's server (server_ocr/worker.py there, with the models on its GPU): remote.Ocr is that, in
this class's place.
"""

import math

import numpy as np
from PIL import Image
from scipy import ndimage

from files import resource

MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
THRESH, BOX_THRESH, UNCLIP = 0.3, 0.5, 1.6          # PaddleOCR's values for the detector's map
HEIGHT, WIDEST, BATCH = 48, 40.0, 8                 # the recogniser's line height, the longest line (widths per height)
EIGHT = np.ones((3, 3), bool)
PROVIDERS = ["CPUExecutionProvider"]                # what runs the models; the worker on the server puts its GPU first


def session(name, threads):
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = threads, 1
    options.log_severity_level = 3
    return ort.InferenceSession(resource("models", "ocr", name), sess_options=options, providers=PROVIDERS)


def rectangle(xs, ys):
    """The rectangle around a blob of pixels, turned the way the blob lies (a line of text seen a little askew):
    centre, the unit vector along it, half length, half height."""
    centre = np.array([xs.mean(), ys.mean()])
    along = np.array([1.0, 0.0])
    if len(xs) >= 12:
        values, vectors = np.linalg.eigh(np.cov(np.stack([xs - centre[0], ys - centre[1]])))
        if values[1] > 2.25 * max(values[0], 1e-6):         # clearly longer than high: its own direction
            along = vectors[:, 1] * (1 if vectors[0, 1] >= 0 else -1)
            if abs(along[1]) > 0.7:                         # steeper than 45 degrees: not a line read left to right
                along = np.array([1.0, 0.0])
    across = np.array([-along[1], along[0]])
    u, v = (xs - centre[0]) * along[0] + (ys - centre[1]) * along[1], (xs - centre[0]) * across[0] + (ys - centre[1]) * across[1]
    centre = centre + along * (u.max() + u.min()) / 2 + across * (v.max() + v.min()) / 2
    return centre, along, (u.max() - u.min() + 1) / 2, (v.max() - v.min() + 1) / 2


class Ocr:
    def __init__(self, threads=2):
        self.detector, self.recogniser = session("det.onnx", threads), session("rec_korean.onnx", threads)
        characters = self.recogniser.get_modelmeta().custom_metadata_map["character"].splitlines()
        self.characters = [""] + characters + [" "]         # 0 is CTC's blank

    # where --------------------------------------------------------------------------------------------------------------------
    def find(self, picture, scale=1.0):
        """(quads N x 4 x 2, scores N) of the lines of text in `picture`. scale: the picture is looked at this much larger
        or smaller (small print is found better enlarged; a large picture is quicker made smaller)."""
        h, w = picture.shape[:2]
        H, W = max(32, round(h * scale / 32) * 32), max(32, round(w * scale / 32) * 32)
        image = picture if (H, W) == (h, w) else np.asarray(Image.fromarray(picture).resize((W, H), Image.BILINEAR))
        x = ((image[:, :, ::-1].astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None]     # BGR, as trained
        chance = self.detector.run(None, {"x": np.ascontiguousarray(x)})[0][0, 0]
        marks, count = ndimage.label(ndimage.binary_dilation(chance > THRESH, np.ones((2, 2), bool)), EIGHT)
        quads, scores = [], []
        for index, where in enumerate(ndimage.find_objects(marks), 1):
            blob = marks[where] == index
            if blob.sum() < 9:
                continue
            score = float(chance[where][blob].mean())
            if score < BOX_THRESH:
                continue
            ys, xs = np.nonzero(blob)
            centre, along, a, b = rectangle(xs + where[1].start, ys + where[0].start)
            if min(a, b) < 1.5:
                continue
            grow = (4 * a * b) * UNCLIP / (4 * (a + b))     # DB's "unclip": the map marks a shrunk line
            a, b = a + grow, b + grow
            across = np.array([-along[1], along[0]])
            corners = np.array([centre - along * a - across * b, centre + along * a - across * b,
                                centre + along * a + across * b, centre - along * a + across * b])
            quads.append(corners * (w / W, h / H))
            scores.append(score)
        if not quads:
            return np.zeros((0, 4, 2)), np.zeros(0)
        return np.array(quads), np.array(scores)

    # what ---------------------------------------------------------------------------------------------------------------------
    def read(self, picture, quads):
        """[(text, confidence)] of the lines `quads` of `picture`."""
        image = picture if isinstance(picture, Image.Image) else Image.fromarray(picture)
        strips = []
        for quad in quads:
            (tl, tr, br, bl) = quad
            wide, high = max(math.dist(tl, tr), 1.0), max(math.dist(tl, bl), 1.0)
            width = int(min(max(round(HEIGHT * wide / high), 8), HEIGHT * WIDEST))
            strip = image.transform((width, HEIGHT), Image.QUAD, (*tl, *bl, *br, *tr), Image.BICUBIC)
            strips.append(np.asarray(strip)[:, :, ::-1].astype(np.float32) / 127.5 - 1.0)
        out = [None] * len(strips)
        order = sorted(range(len(strips)), key=lambda i: strips[i].shape[1])
        for at in range(0, len(order), BATCH):
            chosen = order[at:at + BATCH]
            width = max(max(strips[i].shape[1] for i in chosen), 320)
            batch = np.zeros((len(chosen), 3, HEIGHT, width), np.float32)
            for row, i in enumerate(chosen):
                batch[row, :, :, :strips[i].shape[1]] = strips[i].transpose(2, 0, 1)
            chances = self.recogniser.run(None, {"x": batch})[0]
            for row, i in enumerate(chosen):
                best, sure = chances[row].argmax(1), chances[row].max(1)
                keep = (best != 0) & np.concatenate([[True], best[1:] != best[:-1]])
                text = "".join(self.characters[k] for k in best[keep])
                out[i] = (text, float(sure[keep].mean()) if keep.any() else 0.0)
        return out
