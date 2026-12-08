"""(train_sheets.py of studyrhythm_sam - copied, not changed there - for the SECOND version, 2026-12-07: its samples from
sheets_data_v2.Mix, problems and now what is not a problem (screens.py); started from the first version; and the test
also as server_ocr/cutter.py decides - would its answer be gone by (sure >= 0.6, a part under the gaze, 0.004..0.85 of
the window) - on problems (it should) and on screens, phones, the desk (it should not).)

Fine-tune SAM 2.1 tiny to answer a gaze point with the region of the problem under it.

    <python with torch + transformers> scripts/train.py --name ft_full --gpu 1

Training pictures are drawn as they are needed (scripts/synth.py, from the pages of --train_set); the test pictures are the
fixed ones of --val (made once with `synth.py make` from another exam). The model is given the window and the gaze point
and asked for one mask (multimask_output=False); the loss is SAM's own: 20 x focal + dice on the mask, and the squared error
of the quality (IoU) it predicts for it.

    --enc_lr 0      the picture encoder is left as it is (only the prompt encoder and the mask decoder learn)
    --iters 0       no training: only the test (with --zero_shot: the model as it came, the best-scored of its three masks
                    and the best of the three)

Written to runs/<name>/: log.txt, metrics.json, model/ (config.json + model.safetensors, loaded like the original:
Sam2Model.from_pretrained(folder)), examples.png.
"""
import argparse
import json
import math
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import sheets_data_v2 as sheets_data  # noqa: E402

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255
GROUPS = {'국어': '국어', '수학': '수학', '영어': '영어', '한국사': '한국사'}
SOCIAL = ('생활과_윤리', '윤리와_사상', '한국지리', '세계지리', '동아시아사', '세계사', '경제', '정치와_법', '사회·문화')


def group(e):
    """The exam's area of a test picture (older index files have no 'area': told from the paper's name)."""
    if 'area' in e:
        return e['area']
    doc = e['doc']
    if doc in GROUPS:
        return GROUPS[doc]
    return '사회탐구' if any(doc.endswith(s) for s in SOCIAL) else '과학탐구'


def turn(e):
    t = abs(e['turned'])
    return 'turned under 20 deg' if t < 20 else ('20 to 60 deg' if t < 60 else 'over 60 deg')


class Drawn(torch.utils.data.Dataset):
    def __init__(self, sets, n, seed, style):
        self.sets, self.n, self.seed, self.style, self.pages = sets, n, seed, style, None

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if self.pages is None:
            cv2.setNumThreads(1)
            self.pages = sheets_data.Mix(*self.sets)
        s = self.pages.cut(np.random.default_rng([self.seed, i]), weak=self.style != 'none')
        small = cv2.resize(s['mask'].astype(np.float32), (256, 256), interpolation=cv2.INTER_AREA)
        return (torch.from_numpy(s['picture'].copy()).permute(2, 0, 1), torch.tensor(s['point'], dtype=torch.float32),
                torch.from_numpy(small), torch.from_numpy(s['mask']))


class Fixed(torch.utils.data.Dataset):
    def __init__(self, folder, limit=0):
        self.folder = folder
        self.index = json.load(open(os.path.join(folder, 'index.json')))
        if limit:
            self.index = self.index[:limit]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        e = self.index[i]
        picture = cv2.imread(os.path.join(self.folder, 'images', f'{e["n"]:05d}.jpg'))[..., ::-1].copy()
        mask = cv2.imread(os.path.join(self.folder, 'masks', f'{e["n"]:05d}.png'), cv2.IMREAD_GRAYSCALE) > 127
        return torch.from_numpy(picture).permute(2, 0, 1), torch.tensor(e['point'], dtype=torch.float32), torch.from_numpy(mask), i


def ask(model, pictures, points, device, three=False):
    x = ((pictures.to(device, non_blocking=True).float() - MEAN.to(device)) / STD.to(device))
    pts = points.to(device).view(-1, 1, 1, 2)
    labels = torch.ones(len(pts), 1, 1, dtype=torch.long, device=device)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        out = model(pixel_values=x, input_points=pts, input_labels=labels, multimask_output=three)
    return out.pred_masks.float()[:, 0], out.iou_scores.float()[:, 0]            # (B, M, 256, 256), (B, M)


def loss_of(logits, said, target):
    """SAM's loss for one mask each: logits (B, 256, 256), said (B,) the predicted IoU, target (B, 256, 256) in 0..1."""
    p = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
    pt = p * target + (1 - p) * (1 - target)
    focal = ((0.25 * target + 0.75 * (1 - target)) * (1 - pt) ** 2 * ce).mean((1, 2))
    dice = 1 - (2 * (p * target).sum((1, 2)) + 1) / (p.sum((1, 2)) + target.sum((1, 2)) + 1)
    with torch.no_grad():
        hard, t = logits > 0, target > 0.5
        iou = (hard & t).sum((1, 2)).float() / (hard | t).sum((1, 2)).float().clamp(min=1)
    quality = (said - iou) ** 2
    return (20 * focal + dice + quality).mean(), focal.mean().item(), dice.mean().item(), iou.mean().item()


def taken(logits, said, points):
    """As server_ocr/cutter.py decides whether the model's answer is gone by: logits (B, 256, 256), said (B,), points
    (B, 2) in the window -> bool (B,)."""
    from scipy import ndimage
    out = []
    for m, s, (x, y) in zip((logits > 0).cpu().numpy(), said.cpu().numpy(), points.numpy()):
        parts, count = ndimage.label(ndimage.binary_fill_holes(m))
        at = (min(int(y / 4), m.shape[0] - 1), min(int(x / 4), m.shape[1] - 1))
        mine = int(parts[at]) if count else 0
        if count and not mine:
            near = parts[max(at[0] - 3, 0):at[0] + 4, max(at[1] - 3, 0):at[1] + 4]
            mine = int(np.bincount(near[near > 0]).argmax()) if (near > 0).any() else 0
        share = float((parts == mine).sum()) * 16 / (1024 * 1024) if mine else 0.0
        out.append(bool(mine and s >= 0.6 and 0.004 <= share <= 0.85))
    return np.array(out)


TAKEN = []                              # (what the last test() found the cutter would take)


@torch.no_grad()
def test(model, loader, device, zero_shot=False):
    """IoU of every test picture at the picture's own size: (iou [N], the model's own score [N], best of three [N] or None)."""
    model.eval()
    TAKEN.clear()
    ious, scores, bests = [], [], []
    for pictures, points, masks, _ in loader:
        logits, said = ask(model, pictures, points, device, three=zero_shot)
        big = F.interpolate(logits, size=(1024, 1024), mode='bilinear', align_corners=False) > 0
        t = masks.to(device)[:, None]
        iou = (big & t).sum((2, 3)).float() / (big | t).sum((2, 3)).float().clamp(min=1)          # (B, M)
        pick = said.argmax(1, keepdim=True)
        if not zero_shot:
            TAKEN.append(taken(logits[:, 0], said[:, 0], points))
        ious.append(iou.gather(1, pick)[:, 0].cpu())
        scores.append(said.gather(1, pick)[:, 0].cpu())
        if zero_shot:
            bests.append(iou.max(1).values.cpu())
    return torch.cat(ious).numpy(), torch.cat(scores).numpy(), (torch.cat(bests).numpy() if zero_shot else None)


def summary(iou, index):
    out = dict(n=int(len(iou)), mean=float(iou.mean()), median=float(np.median(iou)), over90=float((iou >= 0.9).mean()),
               over75=float((iou >= 0.75).mean()), under50=float((iou < 0.5).mean()))
    keys = [(lambda e: e['type'], 'type'), (group, 'subject')] + ([(turn, 'turn')] if index and 'turned' in index[0] else [])
    for key, name in keys:
        parts = {}
        for v, e in zip(iou, index):
            parts.setdefault(key(e), []).append(v)
        out[name] = {k: dict(n=len(v), mean=float(np.mean(v)), over90=float((np.array(v) >= 0.9).mean())) for k, v in sorted(parts.items())}
    return out


def line(tag, s):
    return f'{tag}: mean IoU {s["mean"]:.4f}, median {s["median"]:.4f}, IoU>=0.9 {s["over90"] * 100:.1f} %, >=0.75 {s["over75"] * 100:.1f} %, <0.5 {s["under50"] * 100:.1f} % (n = {s["n"]})'


@torch.no_grad()
def examples(model, data, device, path, which):
    model.eval()
    rows = []
    for i in which:
        picture, point, mask, _ = data[i]
        logits, said = ask(model, picture[None], point[None], device)
        got = (F.interpolate(logits, size=(1024, 1024), mode='bilinear', align_corners=False) > 0)[0, 0].cpu().numpy()
        im = picture.permute(1, 2, 0).numpy()[..., ::-1].copy()
        over = im.copy()
        over[got] = (0.5 * over[got] + 0.5 * np.array([60, 200, 60])).astype(np.uint8)
        for m, colour in ((mask.numpy(), (0, 0, 230)), (got, (40, 150, 40))):
            contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(over, contours, -1, colour, 4)
        p = (int(point[0]), int(point[1]))
        cv2.circle(over, p, 14, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(over, p, 9, (0, 0, 230), -1, cv2.LINE_AA)
        t = mask.numpy()
        iou = (got & t).sum() / max((got | t).sum(), 1)
        cv2.putText(over, f'IoU {iou:.2f}', (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 7, cv2.LINE_AA)
        cv2.putText(over, f'IoU {iou:.2f}', (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3, cv2.LINE_AA)
        rows.append(cv2.resize(over, (512, 512), interpolation=cv2.INTER_AREA))
    n = 4
    cv2.imwrite(path, np.vstack([np.hstack(rows[a:a + n]) for a in range(0, len(rows), n)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--gpu', type=int, required=True)
    ap.add_argument('--model', default=os.path.join(ROOT, 'base', 'sam2_tiny'))
    ap.add_argument('--positives', default='data/sheets_train:0.7,data/screens_train:0.3')
    ap.add_argument('--negatives', default='data/screens_train:0.9,data/sheets_train:0.1')
    ap.add_argument('--negative', type=float, default=0.35, help='the share of samples that are not a problem')
    ap.add_argument('--none_val', default='data/none_val', help='fixed points on screens, phones, the desk')
    ap.add_argument('--mixed_val', default='data/mixed_val', help='fixed points in problems of sheets with screens behind')
    ap.add_argument('--style', default='v2', help="how the training pictures are drawn (synth.py): v1 mild, v2 strong rotation and colour")
    ap.add_argument('--val', default='data/val_mock2027_09')
    ap.add_argument('--probe', default='data/probe_suneung2027', help='fixed pictures of the training exam (how much better on seen pages)')
    ap.add_argument('--iters', type=int, default=6000)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--enc_lr', type=float, default=2e-5)
    ap.add_argument('--warmup', type=int, default=300)
    ap.add_argument('--workers', type=int, default=20)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--val_every', type=int, default=500)
    ap.add_argument('--val_quick', type=int, default=300, help='test pictures looked at during training (all of them at the end)')
    ap.add_argument('--zero_shot', action='store_true')
    a = ap.parse_args()

    from transformers import Sam2Model
    device = torch.device(f'cuda:{a.gpu}')
    torch.manual_seed(a.seed)
    run = os.path.join(ROOT, 'runs', a.name)
    os.makedirs(run, exist_ok=True)
    log = open(os.path.join(run, 'log.txt'), 'a')

    def say(*words):
        text = time.strftime('%H:%M:%S ') + ' '.join(str(w) for w in words)
        print(text, flush=True)
        log.write(text + '\n')
        log.flush()

    say('run', a.name, vars(a))
    model = Sam2Model.from_pretrained(a.model, local_files_only=True).to(device)
    val = Fixed(os.path.join(ROOT, a.val))
    probe = Fixed(os.path.join(ROOT, a.probe))
    load = lambda d: torch.utils.data.DataLoader(d, batch_size=16, num_workers=6)
    quick = torch.utils.data.Subset(val, range(min(a.val_quick, len(val))))
    record = dict(args=vars(a), history=[])

    if a.zero_shot:
        iou, _, best = test(model, load(val), device, zero_shot=True)
        record['zero_shot'] = dict(top=summary(iou, val.index), best_of_three=summary(best, val.index))
        say(line('as it came, the mask it scores highest', record['zero_shot']['top']))
        say(line('as it came, the best of its three masks', record['zero_shot']['best_of_three']))

    if a.iters:
        for p in model.parameters():
            p.requires_grad = False
        groups = [dict(params=list(model.mask_decoder.parameters()) + list(model.prompt_encoder.parameters()) + list(model.shared_image_embedding.parameters()), lr=a.lr)]
        if a.enc_lr > 0:
            groups.append(dict(params=list(model.vision_encoder.parameters()), lr=a.enc_lr))
        for g in groups:
            g['base'] = g['lr']
            for p in g['params']:
                p.requires_grad = True
        opt = torch.optim.AdamW(groups, weight_decay=0.01)
        say('learning:', sum(p.numel() for g in groups for p in g['params']) / 1e6, 'M parameters of', sum(p.numel() for p in model.parameters()) / 1e6, 'M')
        sets = lambda text: [(os.path.join(ROOT, f), float(w)) for f, w in (part.rsplit(':', 1) for part in text.split(','))]  # noqa: E731
        data = torch.utils.data.DataLoader(Drawn((sets(a.positives), sets(a.negatives), a.negative), a.iters * a.batch, a.seed, a.style), batch_size=a.batch, num_workers=a.workers,
                                           drop_last=True, prefetch_factor=4, persistent_workers=True)
        t0, seen = time.time(), dict(loss=0.0, focal=0.0, dice=0.0, iou=0.0, n=0)
        for it, (pictures, points, small, _) in enumerate(data, 1):
            model.train()
            k = min(it / a.warmup, 1.0) * 0.5 * (1 + math.cos(math.pi * min(it / a.iters, 1.0)))
            for g in opt.param_groups:
                g['lr'] = g['base'] * k
            logits, said = ask(model, pictures, points, device)
            loss, focal, dice, iou = loss_of(logits[:, 0], said[:, 0], small.to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for g in groups for p in g['params']], 1.0)
            opt.step()
            for key, v in (('loss', loss.item()), ('focal', focal), ('dice', dice), ('iou', iou)):
                seen[key] += v
            seen['n'] += 1
            if it % 50 == 0 or it == a.iters:
                n = seen['n']
                say(f'it {it}/{a.iters} loss {seen["loss"] / n:.4f} focal {seen["focal"] / n:.5f} dice {seen["dice"] / n:.4f} train IoU {seen["iou"] / n:.4f} '
                    f'lr {opt.param_groups[0]["lr"]:.2e} {(time.time() - t0) / it:.3f} s/it')
                record['history'].append(dict(it=it, loss=seen['loss'] / n, train_iou=seen['iou'] / n))
                seen = dict(loss=0.0, focal=0.0, dice=0.0, iou=0.0, n=0)
            if it % a.val_every == 0 and it < a.iters:
                iou, _, _ = test(model, load(quick), device)
                say(f'  test (first {len(quick)}) at it {it}: mean IoU {iou.mean():.4f}, IoU>=0.9 {(iou >= 0.9).mean() * 100:.1f} %')
                record['history'].append(dict(it=it, val_quick_iou=float(iou.mean()), val_quick_over90=float((iou >= 0.9).mean())))
                json.dump(record, open(os.path.join(run, 'metrics.json'), 'w'), ensure_ascii=False, indent=1)
        say(f'trained {a.iters} iterations in {(time.time() - t0) / 60:.1f} min')
        model.save_pretrained(os.path.join(run, 'model'))

    if a.iters or not a.zero_shot:
        iou, score, _ = test(model, load(val), device)
        took = np.concatenate(TAKEN)
        record['val'] = summary(iou, val.index)
        record['val_iou'] = [float(v) for v in iou]
        record['val_score'] = [float(v) for v in score]
        say(line('test (another exam)', record['val']))
        for name in ('type', 'subject', 'turn'):
            if name in record['val']:
                say('  by ' + name + ': ' + ', '.join(f'{k} {v["mean"]:.3f} (n {v["n"]})' for k, v in record['val'][name].items()))
        say(f'  the cutter takes its answer at {took.mean() * 100:.1f} % of these problems')
        record['val_taken'] = float(took.mean())
        iou2, _, _ = test(model, load(probe), device)
        record['probe'] = summary(iou2, probe.index)
        say(line('pages of the training exam, new views', record['probe']))
        mixed = Fixed(os.path.join(ROOT, a.mixed_val))
        iou3, _, _ = test(model, load(mixed), device)
        took3 = np.concatenate(TAKEN)
        record['mixed'] = dict(summary(iou3, mixed.index), taken=float(took3.mean()))
        say(line('problems of sheets with screens behind', record['mixed']) + f', taken {took3.mean() * 100:.1f} %')
        none = Fixed(os.path.join(ROOT, a.none_val))
        test(model, load(none), device)
        took4 = np.concatenate(TAKEN)
        parts = {}
        for v, e in zip(took4, none.index):
            parts.setdefault(e['area'], []).append(v)
        record['none'] = dict(n=int(len(took4)), refused=float(1 - took4.mean()),
                              by={k: dict(n=len(v), refused=float(1 - np.mean(v))) for k, v in sorted(parts.items())})
        say(f'NOT a problem (screens, phones, the desk): the cutter refuses {record["none"]["refused"] * 100:.1f} % (n = {len(took4)}); '
            + ', '.join(f'{k} {v["refused"] * 100:.1f} % (n {v["n"]})' for k, v in record['none']['by'].items()))
        order = np.argsort(iou)
        picks = list(order[:4]) + list(order[len(order) // 4 - 2:len(order) // 4 + 2]) + list(np.random.default_rng(0).choice(len(iou), 8, replace=False))
        examples(model, val, device, os.path.join(run, 'examples.png'), [int(i) for i in picks])
    json.dump(record, open(os.path.join(run, 'metrics.json'), 'w'), ensure_ascii=False, indent=1)
    say('DONE', a.name)


if __name__ == '__main__':
    main()
