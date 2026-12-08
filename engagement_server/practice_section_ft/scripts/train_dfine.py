"""Fine-tune D-FINE nano (Apache-2.0: ustc-community/dfine-nano-coco, revision 066438d, put in a folder by hand) on the
drawn exam sheets of data/ (sheets_train, sheets_val_scenes) - the same pictures the problem SAM was fine-tuned on - to
find the boxes of problems and passages. On server3, GPU 1; nothing is fetched while it runs.

2026-12-06 night, the user: "Yolo중에 가장 최신의 가장 가벼운, 로컬 모델로 쓸 수 있는 모델도 하나 받아서 지금 방식처럼 fine
tuning하는 방식으로도 한번 학습 시켜주고 적용해줘볼래?" and then "외부 배포시 규약이라거나 라이센스가 필요하다거나,
네트워크 사용해서 API가 필요하다거나 하는 그런 모델은 쓰지 말아줘" - Ultralytics' YOLO is AGPL-3.0 (weights as well), so a
detector of the same kind under Apache-2.0 was taken instead: D-FINE (NMS-free, 4 M parameters in its nano size).

    the labels    every region of the drawn sheet (problem 0, passage 1) with LEAST pixels in the picture: its box there
    the pictures  640 x 640, as the model's processor makes them (made smaller, the sides not kept; 0-1, not normalised)
    the changes   weak, on the GPU: a little nearer or moved (SCALE), lighter or darker, more or less contrast, grain, now
                  and then a smear along a line (a head moving) - never mirrored (print is not)
    the check     the 500 drawn scenes it is not taught on: for every problem or passage half or more in sight, a point in
                  it is "looked at", and the surest box with that point in it is taken - how well it covers the true box
                  (hit: 0.7 or more). And boxes found where nothing is (extra, per picture).

    python train_dfine.py            (EPOCHS, GPU from the environment)
"""

import json
import math
import os
import random
import shutil
import sys
import time
from multiprocessing import Pool

import numpy as np
from PIL import Image

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # practice_section_ft (2026-12-08: one folder - was studyrhythm_det, the data in studyrhythm_sam)
DATA = f"{HERE}/data"
BASE = f"{HERE}/base/dfine_nano_coco"
OUT = os.environ.get("OUT", f"{HERE}/runs/dfine_sheets")
SIZE = 640
KINDS = {"problem": 0, "passage": 1}
LEAST = 1500                            # pixels of a region in the picture, at least, for it to be labelled
GPU = int(os.environ.get("GPU", "1"))
EPOCHS = int(os.environ.get("EPOCHS", "30"))
BATCH = 16
LR, LR_BACKBONE, DECAY = 2e-4, 2e-5, 1e-4
WARM = 300
CLIP = 0.1
SCALE = (0.8, 1.0)
CHECK_EVERY = 5                         # epochs between checks


def prepare(args):
    folder, entry = args
    name = f"{entry['n']:05d}"
    image = Image.open(f"{DATA}/{folder}/images/{name}.jpg").convert("RGB")
    w, h = image.size
    small = np.asarray(image.resize((SIZE, SIZE), Image.BILINEAR))
    mask = np.asarray(Image.open(f"{DATA}/{folder}/masks/{name}.png"))
    boxes, kinds, points, seen = [], [], [], []
    for region in entry["regions"]:
        ys, xs = np.nonzero(mask == region["id"])
        if len(xs) < LEAST:
            continue
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        boxes.append([(x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h])
        kinds.append(KINDS[region["kind"]])
        k = int(np.argmin((xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2))      # the pixel of it nearest its middle
        points.append([(xs[k] + 0.5) / w, (ys[k] + 0.5) / h])
        seen.append(region["seen"])
    return (small, np.array(boxes, np.float32).reshape(-1, 4), np.array(kinds, np.int64), np.array(points, np.float32).reshape(-1, 2),
            np.array(seen, np.float32))


def load(folder):
    index = json.load(open(f"{DATA}/{folder}/index.json"))
    with Pool(16) as pool:
        items = pool.map(prepare, [(folder, entry) for entry in index], chunksize=8)
    return np.stack([item[0] for item in items]), [item[1:] for item in items]


def xyxy(boxes):
    cx, cy, w, h = boxes.unbind(-1)
    return __import__("torch").stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)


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
        if random.random() < 0.3:                           # a smear along a line: the head moving
            n = random.choice((3, 5, 7))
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
    ious = []
    with torch.no_grad():
        for i in range(0, len(images), 32):
            x = torch.from_numpy(images[i:i + 32]).to(device).permute(0, 3, 1, 2).float() / 255
            out = model(pixel_values=x)
            scores, _ = out.logits.sigmoid().max(-1)
            boxes = xyxy(out.pred_boxes.float())
            for b in range(x.shape[0]):
                truth, kinds, points, seen = targets[i + b]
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
                for k in np.nonzero(sure >= 0.5)[0]:
                    if not len(real) or max(overlap(found[k], r) for r in real) < 0.5:
                        extra += 1
    model.train()
    return dict(hit=round(hits / max(count, 1), 4), mean_iou=round(float(np.mean(ious)) if ious else 0.0, 4),
                extra_per_picture=round(extra / len(images), 3), asked=count)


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
    torch.manual_seed(0)
    os.makedirs(OUT, exist_ok=True)
    log = open(f"{OUT}/log.txt", "a")

    def say(*words):
        line = time.strftime("%H:%M:%S ") + " ".join(str(w) for w in words)
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    started = time.perf_counter()
    train_images, train_targets = load("sheets_train")
    val_images, val_targets = load("sheets_val_scenes")
    say(f"pictures: {len(train_images)} to learn from, {len(val_images)} to check; boxes "
        f"{sum(len(t[0]) for t in train_targets)} / {sum(len(t[0]) for t in val_targets)}; ready in {time.perf_counter() - started:.0f} s")
    device = torch.device(f"cuda:{GPU}")
    model = DFineForObjectDetection.from_pretrained(BASE, num_labels=2, id2label={0: "problem", 1: "passage"},
                                                    label2id={"problem": 0, "passage": 1}, ignore_mismatched_sizes=True,
                                                    local_files_only=True).to(device)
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
    say("before:", check(torch, model, val_images, val_targets, device))
    best, step, timed = None, 0, time.perf_counter()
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
            losses.append(float(loss))
            step += 1
        say(f"epoch {epoch}/{EPOCHS}: loss {np.mean(losses):.3f}, {(time.perf_counter() - timed) / step:.3f} s/step")
        if epoch % CHECK_EVERY == 0 or epoch == EPOCHS:
            got = check(torch, model, val_images, val_targets, device)
            say(f"check after epoch {epoch}:", got)
            if best is None or got["mean_iou"] > best[1]["mean_iou"]:
                best = (epoch, got)
                model.save_pretrained(f"{OUT}/model")
                shutil.copy(f"{BASE}/preprocessor_config.json", f"{OUT}/model/preprocessor_config.json")
    json.dump(dict(best_epoch=best[0], best=best[1], epochs=EPOCHS, batch=BATCH, size=SIZE, base="ustc-community/dfine-nano-coco@066438d",
                   minutes=round((time.perf_counter() - started) / 60, 1)), open(f"{OUT}/metrics.json", "w"), indent=1)
    say("done: best", best)


if __name__ == "__main__":
    main()
