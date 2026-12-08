"""(practice_section_ft/scripts/train_dfine_v2.py - copied, not changed there - for the NEW second version of the D-FINE
problem detector, 2026-12-07 noon. The user: "D-fine v2도 학습해서 올려주고".)

The first second version (runs/dfine_v2: from the COCO weights, on the flat drawn sheets and the drawn screens, phones
and desks, 30 epochs) was thrown away: on real paper it found next to nothing. This one goes the way ft-SAM's new v2
went (runs/ft_v2c): it starts FROM THE FIRST VERSION's weights (studyrhythm_server/models/dfine_problem) and is taught
mostly on the sheets drawn after the user's test recording (scripts/synth_v2.py -> data/sheets_v2_train: held, bent
paper, the desk with keyboard, mouse, pen and phone behind it - none of those a box), with a part of the first
version's flat sheets beside them (not to forget those) and a small part of the drawn screens / phones / desks with no
box on them. A few pictures are smeared so far that nothing can be read, and taught as holding no problem. Gently:
half the first version's rates, 12 epochs. Drawn pictures only - nothing of the recordings.

    the labels    every region of the drawn sheet (problem 0, passage 1) with LEAST pixels in the picture: its box there
    the pictures  640 x 640, as the model's processor makes them (made smaller, the sides not kept; 0-1, not normalised)
    the changes   as the first version's (weak, on the GPU: a little nearer or moved, lighter or darker, more or less
                  contrast, grain, now and then a short smear along a line); new: SMEARED of the pictures get a long
                  smear (a head turning: unreadable) and lose their boxes
    the check     "new": data/sheets_v2_val (400 held sheets); "old": what v1_dfine_check asked (the 500 flat scenes and
                  the 600 drawn screens). For every problem or passage half or more in sight a point in it is "looked
                  at" and the surest box (>= 0.4) with that point in it is taken - how well it covers the true box (hit:
                  0.7 or more); boxes found where nothing is (extra, per picture); and at points on what is not a
                  problem (screen, document on a screen, phone, desk; on the held sheets: anywhere off the sheet and
                  outside every true box, "behind the sheet"): is a box there the detector would go by (detector.py:
                  sure >= 0.4, 0.004..0.85 of the picture)?

    GPU=0 EPOCHS=12 python train_dfine_v2c.py        (EPOCHS=0: only the check of MODEL)
"""

import json
import math
import os
import random
import shutil
import time
from multiprocessing import Pool

import numpy as np
from PIL import Image

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

TOPDIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))    # practice_section_ft (2026-12-08: one folder)
DATA = V2 = f"{TOPDIR}/data"                                            # (the first version's sheets are here too now)
FIRST = os.environ.get("MODEL", f"{TOPDIR}/runs/dfine_sheets/model")    # the first version (= the server's dfine_problem)
OUT = os.environ.get("OUT", f"{TOPDIR}/runs/dfine_v2c")
TRAIN = ((f"{V2}/sheets_v2_train", int(os.environ.get("N_NEW", "6000"))),
         (f"{DATA}/sheets_train", int(os.environ.get("N_OLD", "1500"))),
         (f"{V2}/screens_train", int(os.environ.get("N_SCREENS", "800"))))
VAL = {"new": ((f"{V2}/sheets_v2_val", 0),), "old": ((f"{DATA}/sheets_val_scenes", 0), (f"{V2}/screens_val", 0))}
NONE = {1: "screen", 2: "document on a screen", 3: "phone", 4: "desk", 5: "behind the sheet"}
SIZE = 640
KINDS = {"problem": 0, "passage": 1}
LEAST = 1500                            # pixels of a region in the picture, at least, for it to be labelled
GPU = int(os.environ.get("GPU", "0"))
EPOCHS = int(os.environ.get("EPOCHS", "12"))
BATCH = int(os.environ.get("BATCH", "16"))
LR, LR_BACKBONE, DECAY = float(os.environ.get("LR", "1e-4")), float(os.environ.get("LR_BACKBONE", "1e-5")), 1e-4
WARM = 200
CLIP = 0.1
SCALE = (0.8, 1.0)
SMEARED = float(os.environ.get("SMEARED", "0.06"))      # share of pictures smeared unreadable (13-55 pixels of 640: the
#                                                         first version answered on such views of the real recording) and
#                                                         taught as "nothing"
CHECK_EVERY = int(os.environ.get("CHECK_EVERY", "3"))   # epochs between checks (and kept models)
MEMORY = float(os.environ.get("MEMORY_GB", "8"))        # this process may take no more of the GPU (the user's LLM is on it)
WORKERS = 8


def prepare(args):
    folder, entry = args
    name = f"{entry['n']:05d}"
    image = Image.open(f"{folder}/images/{name}.jpg").convert("RGB")
    w, h = image.size
    small = np.asarray(image.resize((SIZE, SIZE), Image.BILINEAR))
    mask = np.asarray(Image.open(f"{folder}/masks/{name}.png"))
    boxes, kinds, points, seen, corners = [], [], [], [], []
    for region in entry["regions"]:
        ys, xs = np.nonzero(mask == region["id"])
        if len(xs) < LEAST:
            continue
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        boxes.append([(x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h])
        corners.append((x0, y0, x1, y1))
        kinds.append(KINDS[region["kind"]])
        k = int(np.argmin((xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2))      # the pixel of it nearest its middle
        points.append([(xs[k] + 0.5) / w, (ys[k] + 0.5) / h])
        seen.append(region["seen"])
    none = []                                               # points on what is not a problem: (x, y, what)
    rng = np.random.default_rng(entry["n"])
    if os.path.exists(f"{folder}/things/{name}.png"):
        things = np.asarray(Image.open(f"{folder}/things/{name}.png"))
        for k in (1, 2, 3, 4):
            ys, xs = np.nonzero(things == k)
            if len(xs) >= 4000:
                for j in rng.choice(len(xs), 2, replace=False):
                    none.append([(xs[j] + 0.5) / w, (ys[j] + 0.5) / h, k])
    elif "sheets_v2" in folder:                             # the held sheets: off the sheet (label 0), outside every true box
        free = mask == 0
        for x0, y0, x1, y1 in corners:
            free[y0:y1, x0:x1] = False
        ys, xs = np.nonzero(free)
        if len(xs) >= 4000:
            for j in rng.choice(len(xs), 2, replace=False):
                none.append([(xs[j] + 0.5) / w, (ys[j] + 0.5) / h, 5])
    return (small, np.array(boxes, np.float32).reshape(-1, 4), np.array(kinds, np.int64), np.array(points, np.float32).reshape(-1, 2),
            np.array(seen, np.float32), np.array(none, np.float32).reshape(-1, 3))


def load(folders):
    items = []
    for folder, limit in folders:
        index = json.load(open(f"{folder}/index.json"))
        if limit:
            index = index[:limit]
        if not index:
            continue
        with Pool(WORKERS) as pool:
            items += pool.map(prepare, [(folder, entry) for entry in index], chunksize=8)
    return np.stack([item[0] for item in items]), [item[1:] for item in items]


def xyxy(boxes):
    cx, cy, w, h = boxes.unbind(-1)
    return __import__("torch").stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)


def smear(torch, F, image, n, angle):
    """A long smear along a line of n pixels at that angle (3 x SIZE x SIZE)."""
    kernel = torch.zeros(n, n, device=image.device, dtype=image.dtype)
    c = n // 2
    for i in range(n):
        kernel[int(round(c + (i - c) * math.sin(angle))), int(round(c + (i - c) * math.cos(angle)))] = 1.0
    kernel = (kernel / kernel.sum())[None, None].repeat(3, 1, 1, 1)
    return F.conv2d(F.pad(image[None], (c, c, c, c), mode="replicate"), kernel, groups=3)[0]


def augment(torch, F, x, targets):
    """x: B x 3 x SIZE x SIZE (0-1, on the GPU); targets: [(boxes cx cy w h, kinds)]. Weak changes, the boxes with them."""
    out, told = [], []
    for b in range(x.shape[0]):
        boxes, kinds = targets[b]
        s, a = random.uniform(*SCALE), random.uniform(0.92, 1.08)
        cw, ch = min(1.0, s * math.sqrt(a)), min(1.0, s / math.sqrt(a))
        cx0, cy0 = random.uniform(0, 1 - cw), random.uniform(0, 1 - ch)
        theta = torch.tensor([[cw, 0, 2 * cx0 + cw - 1], [0, ch, 2 * cy0 + ch - 1]], device=x.device, dtype=x.dtype)
        grid = F.affine_grid(theta[None], (1, 3, SIZE, SIZE), align_corners=False)
        image = F.grid_sample(x[b:b + 1], grid, mode="bilinear", padding_mode="border", align_corners=False)[0]
        if len(boxes):
            corners = xyxy(boxes)
            corners[:, [0, 2]] = (corners[:, [0, 2]] - cx0) / cw
            corners[:, [1, 3]] = (corners[:, [1, 3]] - cy0) / ch
            whole = (corners[:, 2] - corners[:, 0]) * (corners[:, 3] - corners[:, 1])
            corners = corners.clamp(0, 1)
            left = (corners[:, 2] - corners[:, 0]) * (corners[:, 3] - corners[:, 1])
            keep = (left >= 0.25 * whole) & (corners[:, 2] - corners[:, 0] > 0.01) & (corners[:, 3] - corners[:, 1] > 0.01)
            corners, kinds = corners[keep], kinds[keep]
            boxes = torch.stack([(corners[:, 0] + corners[:, 2]) / 2, (corners[:, 1] + corners[:, 3]) / 2,
                                 corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1]], -1)
        mean = image.mean()
        image = (image - mean) * random.uniform(0.75, 1.25) + mean * random.uniform(0.75, 1.2)
        if random.random() < SMEARED:                       # a head turning: nothing to read, no problem to find
            image = smear(torch, F, image, random.choice((13, 17, 21, 27, 35, 45, 55)), random.uniform(0, math.pi))
            boxes, kinds = boxes[:0], kinds[:0]
        elif random.random() < 0.25:                        # a smear along a line: the head moving a little (the first
            n = random.choice((3, 5))                       # version's went to 7 - at 1600 across 17 pixels: not readable)
            kernel = torch.zeros(3, 1, n, n, device=x.device, dtype=x.dtype)
            if random.random() < 0.5:
                kernel[:, 0, n // 2, :] = 1.0 / n
            else:
                kernel[:, 0, :, n // 2] = 1.0 / n
            image = F.conv2d(image[None], kernel, padding=n // 2, groups=3)[0]
        image = image + torch.randn_like(image) * random.uniform(0.0, 0.025)
        out.append(image.clamp(0, 1))
        told.append({"class_labels": kinds, "boxes": boxes})
    return torch.stack(out), told


def check(torch, model, images, targets, device):
    model.eval()
    hits = count = extra = 0
    ious, wrong = [], {}
    with torch.no_grad():
        for i in range(0, len(images), 32):
            x = torch.from_numpy(images[i:i + 32]).to(device).permute(0, 3, 1, 2).float() / 255
            out = model(pixel_values=x)
            scores, _ = out.logits.sigmoid().max(-1)
            boxes = xyxy(out.pred_boxes.float())
            for b in range(x.shape[0]):
                truth, kinds, points, seen, none = targets[i + b]
                keep = scores[b] >= 0.3
                found, sure = boxes[b][keep].cpu().numpy(), scores[b][keep].cpu().numpy()
                real = xyxy(torch.from_numpy(truth)).numpy() if len(truth) else np.zeros((0, 4), np.float32)
                for g in range(len(real)):
                    if seen[g] < 0.5:
                        continue
                    count += 1
                    px, py = points[g]
                    inside = (found[:, 0] <= px) & (px <= found[:, 2]) & (found[:, 1] <= py) & (py <= found[:, 3]) & (sure >= 0.4)
                    if not inside.any():
                        ious.append(0.0)
                        continue
                    k = np.nonzero(inside)[0][np.argmax(sure[inside])]
                    iou = overlap(found[k], real[g])
                    ious.append(iou)
                    hits += iou >= 0.7
                share = (found[:, 2] - found[:, 0]) * (found[:, 3] - found[:, 1])
                for px, py, what in none:                   # (as detector.under(): a box it would go by holds the point)
                    inside = (found[:, 0] <= px) & (px <= found[:, 2]) & (found[:, 1] <= py) & (py <= found[:, 3]) & (sure >= 0.4)
                    inside &= (share >= 0.004) & (share <= 0.85)
                    wrong.setdefault(NONE[int(what)], []).append(bool(inside.any()))
                for k in np.nonzero(sure >= 0.5)[0]:
                    if not len(real) or max(overlap(found[k], r) for r in real) < 0.5:
                        extra += 1
    model.train()
    every = [v for vs in wrong.values() for v in vs]
    return dict(hit=round(hits / max(count, 1), 4), mean_iou=round(float(np.mean(ious)) if ious else 0.0, 4),
                extra_per_picture=round(extra / len(images), 3), asked=count,
                none_taken=round(float(np.mean(every)) if every else 0.0, 4), none_asked=len(every),
                none_by={k: round(float(np.mean(v)), 4) for k, v in sorted(wrong.items())})


def overlap(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    both = w * h
    return float(both / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both, 1e-9))


def main():
    import torch
    import torch.nn.functional as F
    from transformers import DFineForObjectDetection
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    device = torch.device(f"cuda:{GPU}")
    torch.cuda.set_per_process_memory_fraction(min(1.0, MEMORY * 2 ** 30 / torch.cuda.get_device_properties(device).total_memory), device)
    started = time.perf_counter()
    val = {name: load(folders) for name, folders in VAL.items()}

    def checks(model):
        return {name: check(torch, model, images, targets, device) for name, (images, targets) in val.items()}

    if EPOCHS == 0:                                         # only the check, of the model given
        model = DFineForObjectDetection.from_pretrained(FIRST, local_files_only=True).to(device)
        print(json.dumps(dict(model=FIRST, check=checks(model))), flush=True)
        return
    os.makedirs(OUT, exist_ok=True)
    log = open(f"{OUT}/log.txt", "a")

    def say(*words):
        line = time.strftime("%H:%M:%S ") + " ".join(str(w) for w in words)
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    train_images, train_targets = load(TRAIN)
    say(f"pictures: {len(train_images)} to learn from {[(os.path.basename(f), n) for f, n in TRAIN]}, "
        f"{ {k: len(v[0]) for k, v in val.items()} } to check; boxes {sum(len(t[0]) for t in train_targets)}; "
        f"ready in {time.perf_counter() - started:.0f} s; from {FIRST}; epochs {EPOCHS}, batch {BATCH}, rates {LR} / {LR_BACKBONE}, "
        f"smeared {SMEARED}")
    model = DFineForObjectDetection.from_pretrained(FIRST, local_files_only=True).to(device)
    model.train()
    backbone = [p for n, p in model.named_parameters() if "backbone" in n and p.requires_grad]
    rest = [p for n, p in model.named_parameters() if "backbone" not in n and p.requires_grad]
    optimiser = torch.optim.AdamW([{"params": rest, "lr": LR}, {"params": backbone, "lr": LR_BACKBONE}], weight_decay=DECAY)
    per_epoch = len(train_images) // BATCH
    steps = EPOCHS * per_epoch

    def rate(step):
        if step < WARM:
            return (step + 1) / WARM
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (step - WARM) / max(steps - WARM, 1)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, rate)
    before = checks(model)
    say("before (the first version):", before)
    history, step, timed = [], 0, time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        order = np.random.permutation(len(train_images))
        losses = []
        for i in range(per_epoch):
            pick = order[i * BATCH:(i + 1) * BATCH]
            x = torch.from_numpy(train_images[pick]).to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255
            targets = [(torch.from_numpy(train_targets[k][0]).to(device), torch.from_numpy(train_targets[k][1]).to(device)) for k in pick]
            x, labels = augment(torch, F, x, targets)
            loss = model(pixel_values=x, labels=labels).loss
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            optimiser.step()
            scheduler.step()
            losses.append(float(loss.detach()))
            step += 1
        say(f"epoch {epoch}/{EPOCHS}: loss {np.mean(losses):.3f}, {(time.perf_counter() - timed) / step:.3f} s/step, GPU memory at most "
            f"{torch.cuda.max_memory_allocated(device) / 2 ** 30:.2f} GB held, {torch.cuda.max_memory_reserved(device) / 2 ** 30:.2f} GB kept")
        if epoch % CHECK_EVERY == 0 or epoch == EPOCHS:
            got = checks(model)
            history.append((epoch, got))
            say(f"check after epoch {epoch}:", got)
            folder = f"{OUT}/epochs/e{epoch:02d}"
            model.save_pretrained(folder)
            shutil.copy(f"{FIRST}/preprocessor_config.json", f"{folder}/preprocessor_config.json")
    shutil.rmtree(f"{OUT}/model", ignore_errors=True)
    shutil.copytree(f"{OUT}/epochs/e{EPOCHS:02d}", f"{OUT}/model")          # the last one (the earlier ones stay beside it)
    json.dump(dict(first=FIRST, before=before, checks=history, epochs=EPOCHS, batch=BATCH, size=SIZE, rates=[LR, LR_BACKBONE],
                   smeared=SMEARED, pictures=[(f, n) for f, n in TRAIN],
                   gpu_memory_gb=round(torch.cuda.max_memory_reserved(device) / 2 ** 30, 2),
                   minutes=round((time.perf_counter() - started) / 60, 1)), open(f"{OUT}/metrics.json", "w"), indent=1)
    say("done: the last epoch is in", f"{OUT}/model")


if __name__ == "__main__":
    main()
