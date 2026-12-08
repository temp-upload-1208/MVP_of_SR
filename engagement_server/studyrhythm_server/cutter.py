"""A problem's region, cut at the gaze by the model that was fine-tuned for it (2026-12-06; server only).

The user, that day: "현재 SAM은 기본 SAM인가? 아니면 ft-sam인가? 가능하면 이 둘다 선택 가능하게 해줄래?" Until then there was
one model, the one as it came (paper.py: SAM 2.1 tiny, asked for the sheet of paper under the gaze - a problem is no
object, so it could not be asked for a problem), and a problem's region was told by rule from the lines of text
(blocks.py: from the row it starts with to the next start). The other model is the same one fine-tuned on this server
(~/Workspace/studyrhythm_sam, another session's work of 2026-12-06) to answer a gaze point with "the region of the one
problem the gaze is in" - its lines, its figure, its choices and the blank paper left for working it out, the column's
whole width. Under the programs' "ft-SAM" that model cuts the problem, in the rule's place; the sheet is told by the
paper model as under "SAM".

It is asked as it was taught (studyrhythm_sam/scripts/train.py, synth.py):

    the window    1024 x 1024 pixels of the scene picture around the gaze, not made smaller (moved in where the gaze is
                  near the picture's edge), its colours taken as the model's own programs take them (MEAN, STD)
    the prompt    one point - the gaze - and one mask asked for (multimask_output=False)
    the answer    the mask a quarter as fine (256 x 256), and the model's own mark for it (its guess of the overlap
                  with the truth: 0.93 on the average where it was right, 0.81 where it failed)

What it was taught on are sheets drawn by a script, seen by a drawn camera - no real exam's text. Since 2026-12-06
evening (the user: "해당 래퍼런스와 이전에 보여줬던 수능 형태들을 기반으로 가상 데이터들을 생성해줘 ... 약한 augmentation을
적용해서 기존처럼 fine tuning 진행해주고, 기존의 SAM finetuning 모델에 덮어씌워주고") the sheets are those of
tools/sam_synth/synth_sheet.py: the 수능 form (two columns, a text several problems share - a region of its own) and the
form of openly licensed exam papers (Q-Net, 공공누리 제1유형 + AI유형: studyrhythm_sam/data/reference, looked at, not
copied), Korean, English, mathematics and the two 탐구, seen from near (the user: "너무 과하게 떨어져 보이는 뷰는 쓰지
말아줘"), 4,000 pictures, a weak change of each window as it is taken (studyrhythm_sam/runs/ft_sheets: mean overlap
0.974 on 1,000 windows of 500 pictures it had not seen; the model before it, runs/ft_fake, 0.614 on the same; through
this file 0.971 on 60 of them, 10 ms an answer). **It has not been tried on the real glasses' picture**, nor on real
sheets. So its answer is taken only where it looks like a problem (SURE, LEAST, MOST), and reading.py goes back to the
rule where it is not, or holds no line of text.

Nothing is fetched when it runs: the model is a folder of this server (models/sam2_ft_problem: config.json,
model.safetensors - copied from studyrhythm_sam/runs/ft_sheets/model; the one before it is still there in
runs/ft_fake/model), loaded with the LLM worker's `transformers` as paper.py's is.

    cutter = Cutter(folder, gpu)        loads on a thread (after the paper model, where one is given); cutter.ready
    found = cutter.under(picture, point)        Region, or None: not there (yet), or no answer to go by (cutter.why)
    found.points()                      the picture's pixels in it (N x 2), for laying it into another view
    found.whole                         neither the picture's edge nor the window's cuts it
    found.sure, found.share             the model's mark; how much of the window it takes
"""

import glob
import os
import sys
import threading
import time

import numpy as np

WINDOW = 1024                           # the model's input: a window of the picture around the gaze
SMALLER = 4                             # its mask is this many times smaller
MEAN = (0.485 * 255, 0.456 * 255, 0.406 * 255)
STD = (0.229 * 255, 0.224 * 255, 0.225 * 255)
SURE = 0.6                              # the model's own mark under which its answer is not gone by
LEAST = 0.004                           # of the window a problem takes at least (less: a word, a stroke)
MOST = 0.85                             # ... and at most (more: the sheet, the desk)
EDGE = 1                                # pixels of the mask from an edge: cut by it
BORROWED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rppg_demo_server", "env", "lib",
                        "python3*", "site-packages")          # (the rPPG demo server's folder beside this one)


class Region:
    def __init__(self, mask, sure, share, whole):
        self.mask, self.sure, self.share, self.whole = mask, sure, share, whole     # (the mask: of the whole picture, SMALLER)

    def points(self, most=6000):
        """The picture's pixels the region holds (N x 2: x, y - the middles of the mask's; `most` of them at most)."""
        ys, xs = np.nonzero(self.mask)
        if len(ys) > most:
            pick = np.linspace(0, len(ys) - 1, most).astype(int)
            ys, xs = ys[pick], xs[pick]
        return np.stack([(xs + 0.5) * SMALLER, (ys + 0.5) * SMALLER], axis=1)

    def told(self):
        return f"sure {self.sure:.2f} share {self.share:.3f} whole {self.whole}"


class Cutter:
    def __init__(self, folder, gpu=1, log=print, after=None):
        self.folder, self.gpu, self.log = folder, gpu, log
        self.after = after                                  # the paper model: loaded first (one at a time through the imports)
        self.ready, self.failed, self.why = False, None, ""
        self.lock = threading.Lock()
        self.model = self.torch = self.device = None
        threading.Thread(target=self.load, name="cutter-load", daemon=True).start()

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
            from transformers import Sam2Model
            device = torch.device(f"cuda:{self.gpu}" if torch.cuda.is_available() else "cpu")
            model = Sam2Model.from_pretrained(self.folder, local_files_only=True).to(device).eval()
            self.torch, self.model, self.device = torch, model, device
            self.mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
            self.std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
            self.ask(np.full((WINDOW, WINDOW, 3), 255, np.uint8), (WINDOW / 2, WINDOW / 2))        # once through it
            self.ready = True
            self.log(f"problem model ready on {device} in {time.perf_counter() - started:.1f} s")
        except Exception as error:                          # noqa: BLE001 - the rule tells the problems then, as before
            self.failed = repr(error)
            self.log(f"NO PROBLEM MODEL: {error!r}")

    def ask(self, window, point):
        """The window (WINDOW x WINDOW x 3, RGB) and the gaze in it: (the mask, WINDOW / SMALLER a side, bool; the mark)."""
        torch = self.torch
        with self.lock, torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(window)).to(self.device).permute(2, 0, 1)[None].float()
            x = (x - self.mean) / self.std
            points = torch.tensor([[[[float(point[0]), float(point[1])]]]], dtype=torch.float32, device=self.device)
            labels = torch.ones(1, 1, 1, dtype=torch.long, device=self.device)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                out = self.model(pixel_values=x, input_points=points, input_labels=labels, multimask_output=False)
            logits = out.pred_masks.float()[0, 0, 0]
            if logits.shape[-1] != WINDOW // SMALLER:
                logits = torch.nn.functional.interpolate(logits[None, None], size=(WINDOW // SMALLER, WINDOW // SMALLER),
                                                         mode="bilinear", align_corners=False)[0, 0]
            return (logits > 0).cpu().numpy(), float(out.iou_scores.float().reshape(-1)[0])

    def under(self, picture, point):
        """The region of the problem the point (x, y: the gaze) is in, in the picture (H x W x 3, RGB). None: the model
        is not there (yet), or its answer is nothing to go by - `why` says which."""
        if not self.ready:
            self.why = "not loaded"
            return None
        from scipy import ndimage
        height, width = picture.shape[:2]
        x, y = float(min(max(point[0], 0), width - 1)), float(min(max(point[1], 0), height - 1))
        left = int(min(max(round(x - WINDOW / 2), 0), max(width - WINDOW, 0))) // SMALLER * SMALLER
        top = int(min(max(round(y - WINDOW / 2), 0), max(height - WINDOW, 0))) // SMALLER * SMALLER
        window = picture[top:top + WINDOW, left:left + WINDOW]
        had = window.shape[:2]
        if had != (WINDOW, WINDOW):                         # (a picture smaller than the window: its edge goes on)
            window = np.pad(window, ((0, WINDOW - had[0]), (0, WINDOW - had[1]), (0, 0)), mode="edge")
        mask, sure = self.ask(window, (x - left, y - top))
        mask = mask[:had[0] // SMALLER, :had[1] // SMALLER]
        parts, count = ndimage.label(ndimage.binary_fill_holes(mask))
        at = (min(int((y - top) / SMALLER), mask.shape[0] - 1), min(int((x - left) / SMALLER), mask.shape[1] - 1))
        mine = int(parts[at]) if count else 0
        if count and not mine:                              # (the gaze right beside it)
            near = parts[max(at[0] - 3, 0):at[0] + 4, max(at[1] - 3, 0):at[1] + 4]
            mine = int(np.bincount(near[near > 0]).argmax()) if (near > 0).any() else 0
        if not mine:
            self.why = f"nothing under the gaze (sure {sure:.2f})"
            return None
        part = parts == mine
        share = float(part.sum()) * SMALLER * SMALLER / (WINDOW * WINDOW)
        if sure < SURE or not LEAST <= share <= MOST:
            self.why = f"sure {sure:.2f} share {share:.3f}"
            return None
        rows, columns = np.nonzero(part.any(1))[0], np.nonzero(part.any(0))[0]
        h, w = part.shape                                   # cut by the window where the picture goes on, or by the picture
        whole = bool(rows[0] > EDGE and columns[0] > EDGE and rows[-1] < h - 1 - EDGE and columns[-1] < w - 1 - EDGE)
        full = np.zeros((height // SMALLER, width // SMALLER), bool)
        room = full[top // SMALLER:top // SMALLER + h, left // SMALLER:left // SMALLER + w]
        room[:] = part[:room.shape[0], :room.shape[1]]
        self.why = ""
        return Region(full, sure, share, whole)
