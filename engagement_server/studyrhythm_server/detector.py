"""A problem's region at the gaze as a detector finds it (2026-12-06 night; server only).

The user, that night, of SAM: "이런 레이블이 필요할 경우 오히려 SAM같은 세그멘테이션이 아니라 디텍션 모델이 더 맞는건가?", then
"Yolo중에 가장 최신의 가장 가벼운, 로컬 모델로 쓸 수 있는 모델도 하나 받아서 지금 방식처럼 fine tuning하는 방식으로도 한번
학습 시켜주고 적용해줘볼래?" and "외부 배포시 규약이라거나 라이센스가 필요하다거나, 네트워크 사용해서 API가 필요하다거나 하는
그런 모델은 쓰지 말아줘". Ultralytics' YOLO (YOLO26 the newest) is AGPL-3.0, its weights as well; so the model is D-FINE
nano instead - a detector of the same kind (NMS-free, 4 M parameters), Apache-2.0, its code in `transformers`
(ustc-community/dfine-nano-coco, revision 066438d, put in a folder by hand), fine-tuned on this server on the drawn sheets
the problem SAM was taught on (studyrhythm_det/scripts/train_dfine.py = tools/det_train). A detector says what a thing is
- a problem, a passage - and where its box is, or nothing: where SAM always cuts something out at the point it is given.

Under the programs' "D-FINE" it finds the problem at the gaze in the rule's place, as "ft-SAM"'s model does (the sheet is
told by the paper model first, as under "SAM"): of the boxes it finds in the whole picture (made 640 x 640, as it was
taught), the surest one the gaze is in. **Taught on drawn sheets only: not tried on the glasses' picture.**

    detector = Detector(folder, gpu)    loads on a thread (after the paper model, where one is given); detector.ready
    found = detector.under(picture, point)      cutter.Region (its mask the box), or None (detector.why says why)
    boxes = detector.find(picture)      [(left, top, right, bottom, sure, kind)] of the picture's pixels
"""

import glob
import os
import sys
import threading
import time

import numpy as np

from cutter import Region

SIZE = 640                              # the picture as the model takes it (its processor: made smaller, sides not kept)
SMALLER = 4                             # a region's mask is this many times smaller than the picture (as cutter.py's)
SURE = 0.4                              # how sure the model has to be of a box to be gone by
LEAST = 0.004                           # of the picture a problem takes at least
MOST = 0.85                             # ... and at most
EDGE = 1                                # pixels of the mask from the picture's edge: cut by it
KINDS = ("problem", "passage")
BORROWED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rppg_demo_server", "env", "lib",
                        "python3*", "site-packages")          # (the rPPG demo server's folder beside this one)


LOADING = threading.Lock()              # one detector is loaded at a time: two at once - v1 as the worker starts, v2
                                        # asked for by the first look - fail both ("Cannot copy out of meta tensor":
                                        # from_pretrained on two threads; seen 2026-12-07 with models/dfine_problem_v2)


class Detector:
    def __init__(self, folder, gpu=1, log=print, after=None):
        self.folder, self.gpu, self.log = folder, gpu, log
        self.after = after                                  # the paper model: loaded first
        self.ready, self.failed, self.why = False, None, ""
        self.lock = threading.Lock()
        self.model = self.torch = self.device = None
        threading.Thread(target=self.load, name="detector-load", daemon=True).start()

    def load(self):
        waited = time.monotonic() + 180
        while self.after is not None and not (self.after.ready or self.after.failed) and time.monotonic() < waited:
            time.sleep(0.2)
        started = time.perf_counter()
        try:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
            os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
            import torch
            try:
                import transformers                         # noqa: F401
            except ImportError:                             # the LLM worker's environment has it (as paper.py)
                for extra in sorted(glob.glob(BORROWED)):
                    if extra not in sys.path:
                        sys.path.append(extra)
            from transformers import DFineForObjectDetection
            device = torch.device(f"cuda:{self.gpu}" if torch.cuda.is_available() else "cpu")
            with LOADING:
                model = DFineForObjectDetection.from_pretrained(self.folder, local_files_only=True).to(device).eval()
            self.torch, self.model, self.device = torch, model, device
            self.find(np.full((1200, 1600, 3), 255, np.uint8))     # once through it
            self.ready = True
            self.log(f"problem detector ready on {device} in {time.perf_counter() - started:.1f} s")
        except Exception as error:                          # noqa: BLE001 - the rule tells the problems then, as before
            self.failed = repr(error)
            self.log(f"NO PROBLEM DETECTOR: {error!r}")

    def find(self, picture):
        """The boxes in the picture (H x W x 3, RGB) the model is SURE of: [(left, top, right, bottom, sure, kind)], the
        surest first."""
        torch = self.torch
        height, width = picture.shape[:2]
        with self.lock, torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(picture)).to(self.device).permute(2, 0, 1)[None].float() / 255
            x = torch.nn.functional.interpolate(x, size=(SIZE, SIZE), mode="bilinear", align_corners=False, antialias=True)
            out = self.model(pixel_values=x)
            sure, kind = out.logits[0].float().sigmoid().max(-1)
            cx, cy, w, h = out.pred_boxes[0].float().unbind(-1)
            boxes = torch.stack([(cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height], -1)
            keep = sure >= SURE
            boxes, sure, kind = boxes[keep].cpu().numpy(), sure[keep].cpu().numpy(), kind[keep].cpu().numpy()
        order = np.argsort(-sure)
        return [(float(boxes[n, 0]), float(boxes[n, 1]), float(boxes[n, 2]), float(boxes[n, 3]), float(sure[n]), KINDS[int(kind[n])])
                for n in order]

    def under(self, picture, point):
        """The problem (or passage) the point (x, y: the gaze) is in: the surest box it lies in, as a cutter.Region whose
        mask is that box (of the whole picture, SMALLER). None: the model is not there (yet), or no box holds the gaze."""
        if not self.ready:
            self.why = "not loaded"
            return None
        height, width = picture.shape[:2]
        x, y = float(point[0]), float(point[1])
        for left, top, right, bottom, sure, kind in self.find(picture):
            if not (left <= x <= right and top <= y <= bottom):
                continue
            share = (right - left) * (bottom - top) / float(width * height)
            if not LEAST <= share <= MOST:
                self.why = f"{kind} sure {sure:.2f} share {share:.3f}"
                return None
            h, w = height // SMALLER, width // SMALLER
            mask = np.zeros((h, w), bool)
            a, b = int(max(left // SMALLER, 0)), int(max(top // SMALLER, 0))
            c, d = int(min(np.ceil(right / SMALLER), w)), int(min(np.ceil(bottom / SMALLER), h))
            mask[b:d, a:c] = True
            whole = bool(a > EDGE and b > EDGE and c < w - 1 - EDGE and d < h - 1 - EDGE)
            self.why = ""
            return Region(mask, sure, share, whole)
        self.why = "no box at the gaze"
        return None
