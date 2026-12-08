"""What is NOT a problem, drawn as the glasses see it (2026-12-07): monitors, phones and the desk - for the second version
of the problem models (ft-SAM v2, D-FINE v2). Runs on server3 in practice_section_ft/scripts beside a copy of synth_sheet.py.

The first version took a document window on a monitor and a phone for problems (the user's recordings, 2026-12-06/07), and
the user: "모델 재학습을 하되 버전을 올려서 저장하고 적용해줘 / 테스트할때 디텍션도 같이 확인해줘". It had only been shown
sheets: every point it was asked about was in a problem. So, beside the drawn sheets of the first version (used as they
are), two more kinds of picture:

    "screens"   no sheet: one or two monitors (a document viewer showing a drawn sheet - made-up text, drawn as
                synth_sheet.py draws it -, a dark editor, a web page, a video, a taskbar; lit from within: washed out,
                tinted, a glare, now and then the faint pattern of its pixels), a phone or none (apps, a chat, a document,
                a picture, a clock), and the desk with a mat, a keyboard, a mouse, a cup, cables - none of it a problem
    "mixed"     a drawn sheet as before (its problems the regions) in front of the same things

    images/<n>.jpg      the picture (1600 x 1200), the camera's look as synth_sheet.py gives it
    masks/<n>.png       as synth_sheet.py: 0 nothing, 255 the sheet, 1.. a region (in "screens": all 0)
    things/<n>.png      what is there where no sheet is: 1 a screen, 2 a document on a screen, 3 a phone, 4 the desk
    index.json          n, kind, the regions (as synth_sheet.py), how many pixels of each thing

No hands (as the sheets: "가상 데이터에서 손은 없어도 돼"); no real text, no real screen, no picture of anyone's.

    python screens.py [how many = 8] [folder = preview]                  pictures to look at
    python screens.py make <folder> <how many> <seed> <share mixed> [processes]
"""

import io
import json
import math
import os
import random
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage

import synth_sheet as S

SCENE = S.SCENE
PLAIN_DESK = S.desk                     # (synth_sheet.desk itself: S.desk is backdrop() while a mixed picture is drawn)
SCREEN, DOC, PHONE, DESK = 1, 2, 3, 4
NAMES = {SCREEN: "screen", DOC: "document on a screen", PHONE: "phone", DESK: "desk"}
WALLS = ((22, 40, 70), (40, 60, 90), (200, 215, 230), (60, 30, 70), (20, 20, 24), (90, 120, 150), (230, 200, 210), (30, 80, 70),
         (120, 90, 140), (14, 60, 110))
CODE = ((86, 156, 214), (206, 145, 120), (78, 201, 176), (220, 220, 170), (197, 134, 192), (212, 212, 212), (106, 153, 85))
LOUD = ((231, 76, 60), (52, 152, 219), (241, 196, 15), (155, 89, 182), (26, 188, 156), (230, 126, 34), (46, 204, 113), (52, 73, 94),
        (236, 100, 160), (250, 250, 250))
TOKENS = ("def", "return", "self", "import", "for", "in", "if", "else", "None", "True", "while", "class", "value", "count", "frame",
          "picture", "items", "np.array", "len(x)", "0.5", "print", "=", "+=", "(", ")", "[i]", "lambda", "with", "open", "path")
try:
    MONO = S.found("DejaVuSansMono.ttf", "LiberationMono-Regular.ttf", "consola.ttf")
except FileNotFoundError:
    MONO = S.SANS


def gradient(wide, high, a, b, way):
    ys, xs = np.mgrid[0:high, 0:wide].astype(np.float32)
    k = (way * xs / max(wide - 1, 1) + (1 - way) * ys / max(high - 1, 1))[..., None]
    return Image.fromarray((np.array(a, np.float32) * (1 - k) + np.array(b, np.float32) * k).astype(np.uint8))


def blobs(rng, size, wide, high):
    small = Image.new("RGB", size, rng.choice(WALLS))
    d = ImageDraw.Draw(small)
    for _ in range(rng.randint(3, 9)):
        x, y, r = rng.randint(-10, size[0]), rng.randint(-10, size[1]), rng.randint(3, max(size) // 3)
        d.ellipse((x - r, y - r, x + r, y + r), fill=tuple(rng.randint(20, 240) for _ in range(3)))
    return small.filter(ImageFilter.GaussianBlur(2)).resize((max(wide, 1), max(high, 1)), Image.BICUBIC)


def page(rng, wide):
    """A drawn sheet (synth_sheet.sheet: made-up text) as a screen shows it, `wide` pixels wide (RGB)."""
    flat, _ = S.sheet(rng, rng.choice(("ko", "en", "math", "sci", "soc")), "suneung" if rng.random() < 0.6 else "licence")
    wide = max(int(wide), 40)
    face = flat.resize((wide, max(round(wide * S.H / S.W), 1)), Image.LANCZOS).convert("RGB")
    if rng.random() < 0.3:                                  # a reader's page colour
        colour = np.array(rng.choice(((1, 0.97, 0.9), (0.95, 0.95, 0.95), (1, 0.94, 0.95))), np.float32)
        face = Image.fromarray((np.asarray(face, np.float32) * colour).astype(np.uint8))
    return face


# ------------------------------------------------------------------------------------------------- what a monitor shows
def document(rng, canvas, doc, box):
    """A document viewer: a grey ground, a toolbar now and then, one or two pages (drawn sheets), zoomed and scrolled."""
    x0, y0, x1, y1 = box
    draw = ImageDraw.Draw(canvas)
    grey = rng.choice(((82, 86, 89), (50, 50, 52), (230, 230, 230), (204, 204, 208), (64, 64, 64), (240, 240, 240)))
    draw.rectangle(box, fill=grey)
    tool = int((y1 - y0) * rng.uniform(0.03, 0.06)) if rng.random() < 0.7 else 0
    if tool:
        draw.rectangle((x0, y0, x1, y0 + tool), fill=tuple(min(255, c + 18) for c in grey))
        for k in range(rng.randint(3, 10)):
            cx = x0 + 10 + k * tool * 1.3
            draw.rectangle((cx, y0 + tool * 0.25, cx + tool * 0.55, y0 + tool * 0.75), fill=(150, 150, 150))
    top0 = y0 + tool
    bw, bh = x1 - x0, y1 - top0
    if bw < 60 or bh < 60:
        return
    two = rng.random() < 0.25
    wide = bw * (rng.uniform(0.38, 0.48) if two else rng.uniform(0.45, 1.5))
    pages = [page(rng, wide) for _ in range(2 if two else 1)]
    gap = int(bw * 0.02)
    total = sum(p.width for p in pages) + gap * (len(pages) - 1)
    left = x0 + (bw - total) // 2 if total <= bw else x0 - rng.randint(0, total - bw)
    high = pages[0].height
    top = top0 - rng.randint(0, high - bh) + rng.randint(0, max(int(bh * 0.04), 1)) if high > bh else top0 + rng.randint(0, max((bh - high) // 2, 1))
    for p in pages:
        a, b, c, d = max(left, x0), max(top, top0), min(left + p.width, x1), min(top + p.height, y1)
        if c > a and d > b:
            canvas.paste(p.crop((a - left, b - top, c - left, d - top)), (a, b))
            doc[b:d, a:c] = True
        left += p.width + gap


def editor(rng, canvas, doc, box):
    """A code editor: a dark (now and then light) ground, a file list, lines of coloured words."""
    x0, y0, x1, y1 = box
    draw = ImageDraw.Draw(canvas)
    ground = rng.choice(((30, 30, 30), (40, 42, 54), (39, 40, 34), (250, 250, 250), (24, 26, 33)))
    light = ground[0] > 128
    draw.rectangle(box, fill=ground)
    side = int((x1 - x0) * rng.uniform(0, 0.22))
    size = rng.randint(13, 20)
    face = S.font(MONO, size)
    if side:
        draw.rectangle((x0, y0, x0 + side, y1), fill=tuple(max(0, c - 14) for c in ground))
        for y in range(y0 + 8, y1 - size, int(size * 1.5)):
            draw.text((x0 + 14, y), rng.choice(TOKENS).strip("()[]=+") + rng.choice((".py", ".json", ".kt", "")), font=face, fill=(150, 150, 150))
    y = y0 + 6
    while y < y1 - size * 1.4:
        x = x0 + side + 10
        draw.text((x, y), str(rng.randint(1, 400)), font=face, fill=(110, 110, 110))
        x += size * 3 + rng.choice((0, 0, 1, 2, 3)) * size * 2
        for _ in range(rng.randint(0, 8)):
            word = rng.choice(TOKENS)
            colour = rng.choice(CODE)
            if light:
                colour = tuple(c // 2 for c in colour)
            if x + face.getlength(word) > x1 - 8:
                break
            draw.text((x, y), word, font=face, fill=colour)
            x += face.getlength(word + " ")
        y += int(size * rng.uniform(1.3, 1.6))


def web(rng, canvas, doc, box):
    """A web page: a coloured head, headings, paragraphs of made-up text, pictures, a side column."""
    x0, y0, x1, y1 = box
    draw = ImageDraw.Draw(canvas)
    ground = rng.choice(((255, 255, 255), (248, 249, 250), (240, 242, 245), (32, 33, 36)))
    ink = (34, 34, 34) if ground[0] > 128 else (225, 225, 225)
    draw.rectangle(box, fill=ground)
    head = int((y1 - y0) * rng.uniform(0.04, 0.1))
    draw.rectangle((x0, y0, x1, y0 + head), fill=rng.choice(LOUD))
    size = rng.randint(13, 22)
    face, heavy = S.font(S.SANS, size), S.font(S.HEAVY, int(size * 1.5))
    c0, c1 = x0 + int((x1 - x0) * rng.uniform(0.04, 0.2)), x1 - int((x1 - x0) * rng.uniform(0.04, 0.35))
    if c1 - c0 < 80:
        return
    y = y0 + head + 20
    while y < y1 - size * 2:
        r = rng.random()
        if r < 0.15:
            draw.text((c0, y), S.words(rng, False, 3, 6)[:40], font=heavy, fill=ink)
            y += int(size * 2.4)
        elif r < 0.32:
            h = rng.randint(80, 260)
            canvas.paste(blobs(rng, (32, 18), min(c1 - c0, int(h * 1.8)), min(h, max(y1 - y, 1))), (c0, y))
            y += h + size
        else:
            for line in S.wrap(" ".join(S.words(rng, False, 6, 14) for _ in range(rng.randint(1, 3))), face, c1 - c0)[:6]:
                if y > y1 - size * 2:
                    break
                draw.text((c0, y), line, font=face, fill=ink)
                y += int(size * 1.55)
            y += size
    if x1 - c1 > 160:
        for k in range(rng.randint(1, 4)):
            top = y0 + head + 20 + k * 180
            if top + 150 < y1:
                draw.rectangle((c1 + 20, top, x1 - 20, top + 150), fill=rng.choice(LOUD))


def video(rng, canvas, doc, box):
    x0, y0, x1, y1 = box
    canvas.paste(blobs(rng, (64, 36), x1 - x0, y1 - y0), (x0, y0))
    draw = ImageDraw.Draw(canvas)
    if rng.random() < 0.7:
        bar = max(int((y1 - y0) * 0.06), 6)
        draw.rectangle((x0, y1 - bar, x1, y1), fill=(16, 16, 16))
        draw.rectangle((x0 + 10, y1 - bar * 0.6, x0 + 10 + int((x1 - x0 - 20) * rng.random()), y1 - bar * 0.45), fill=(230, 40, 40))


def desktop(rng, wide, high):
    """What a monitor shows (RGB, wide x high) and where a document's page is on it (bool, high x wide)."""
    canvas = gradient(wide, high, rng.choice(WALLS), rng.choice(WALLS), rng.random())
    doc = np.zeros((high, wide), bool)
    bar = int(high * rng.uniform(0.028, 0.045)) if rng.random() < 0.85 else 0
    room = high - bar
    count = rng.choices((1, 2, 3), (0.45, 0.4, 0.15))[0]
    for i in range(count):
        last = i == count - 1                               # (the window on top is most often a document)
        kind = rng.choices((document, editor, web, video), (0.6, 0.14, 0.18, 0.08) if last else (0.35, 0.3, 0.25, 0.1))[0]
        if count == 1 or rng.random() < 0.25:
            box = (0, 0, wide, room)
        else:
            w, h = int(wide * rng.uniform(0.35, 0.8)), int(room * rng.uniform(0.5, 1.0))
            x, y = rng.randint(0, wide - w), rng.randint(0, room - h)
            box = (x, y, x + w, y + h)
        doc[box[1]:box[3], box[0]:box[2]] = False
        title = max(int(high * rng.uniform(0.02, 0.035)), 8)
        draw = ImageDraw.Draw(canvas)
        frame = rng.choice(((243, 243, 243), (32, 32, 32), (222, 225, 230), (60, 63, 65)))
        draw.rectangle(box, fill=frame)
        for k in range(3):
            at = box[2] - title * (1.2 + 1.4 * k)
            draw.rectangle((at, box[1] + title * 0.35, at + title * 0.5, box[1] + title * 0.65), fill=(140, 140, 140))
        kind(rng, canvas, doc, (box[0], box[1] + title, box[2], box[3]))
    if bar:
        draw = ImageDraw.Draw(canvas)
        shade = rng.choice(((32, 32, 36), (230, 232, 236), (20, 24, 40)))
        draw.rectangle((0, high - bar, wide, high), fill=shade)
        n = rng.randint(5, 14)
        start = wide // 2 - n * bar // 2 if rng.random() < 0.5 else bar
        for k in range(n):
            x = start + k * bar * 1.15
            draw.rectangle((x + bar * 0.2, high - bar * 0.8, x + bar * 0.8, high - bar * 0.2), fill=rng.choice(LOUD))
        doc[high - bar:, :] = False
    return canvas, doc


def lit(rng, rgb):
    """A screen's picture as a camera takes it: lit from within - washed out, tinted, brighter in a patch, now and then
    the faint pattern of its pixels. (float32)"""
    a = rgb.astype(np.float32)
    h, w = a.shape[:2]
    a = 255 - (255 - a) * rng.uniform(0.55, 1.0)
    tint = np.array(rng.choice(((1.0, 1.0, 1.0), (1.0, 0.9, 0.95), (0.92, 0.97, 1.05), (1.04, 0.96, 0.92), (1.0, 0.94, 1.0))), np.float32)
    a *= tint * rng.uniform(0.9, 1.3)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy, r = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(0.3, 1.0) * max(w, h)
    a += np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * r * r))[..., None] * rng.uniform(0, 70)
    if rng.random() < 0.4:
        angle, period = rng.uniform(0, math.pi), rng.uniform(3, 9)
        a += np.sin((xs * math.cos(angle) + ys * math.sin(angle)) * 2 * math.pi / period)[..., None] * rng.uniform(2, 7)
    return np.clip(a, 0, 255)


def quad(cx, cy, wide, high, lean, tilt):
    """The corners of a rectangle wide x high at (cx, cy), its right edge nearer by `lean` (-1..1), turned `tilt` degrees."""
    t = math.radians(tilt)
    out = []
    for x, y in ((-wide / 2, -high * (1 - lean) / 2), (wide / 2, -high * (1 + lean) / 2), (wide / 2, high * (1 + lean) / 2),
                 (-wide / 2, high * (1 - lean) / 2)):
        out.append((cx + x * math.cos(t) - y * math.sin(t), cy + x * math.sin(t) + y * math.cos(t)))
    return out


def monitor(rng, image, things, cx, cy, wide, lean=None):
    """A monitor on its stand, drawn into `image` (PIL RGB, SCENE) and `things`."""
    ratio, size = rng.choice(((16 / 9, (1920, 1080)), (16 / 9, (2560, 1440)), (16 / 10, (1920, 1200)), (21 / 9, (2560, 1080))))
    high = wide / ratio
    lean = rng.uniform(-0.18, 0.18) if lean is None else lean
    tilt = rng.uniform(-5, 5)
    corners = quad(cx, cy, wide, high, lean, tilt)
    draw = ImageDraw.Draw(image)
    shell = rng.choice(((14, 14, 16), (30, 30, 34), (45, 45, 50), (200, 200, 205)))
    neck = wide * rng.uniform(0.04, 0.08)
    foot = (corners[2][1] + corners[3][1]) / 2
    draw.polygon(((cx - neck, foot), (cx + neck, foot), (cx + neck * 1.3, foot + high * 0.35), (cx - neck * 1.3, foot + high * 0.35)),
                 fill=tuple(min(255, c + 25) for c in shell))
    rim = rng.uniform(0.012, 0.035)
    draw.polygon([(cx + (x - cx) * (1 + rim), cy + (y - cy) * (1 + rim * ratio)) for x, y in corners], fill=shell)
    canvas, doc = desktop(rng, *size)
    k = min(1.0, 1.15 * wide / size[0])                     # (made smaller first, or the transform loses the print)
    if k < 1.0:
        size = (max(int(size[0] * k), 2), max(int(size[1] * k), 2))
        canvas = canvas.resize(size, Image.LANCZOS)
        doc = np.asarray(Image.fromarray(doc.astype(np.uint8) * 255).resize(size, Image.NEAREST)) > 127
    source = [(0, 0), (size[0], 0), (size[0], size[1]), (0, size[1])]
    numbers = S.mapping(source, corners)
    shown = np.asarray(canvas.transform(SCENE, Image.PERSPECTIVE, numbers, Image.BICUBIC))
    inside = np.asarray(Image.new("L", size, 255).transform(SCENE, Image.PERSPECTIVE, numbers, Image.NEAREST)) > 127
    paper = np.asarray(Image.fromarray(doc.astype(np.uint8) * 255).transform(SCENE, Image.PERSPECTIVE, numbers, Image.NEAREST)) > 127
    picture = np.asarray(image, np.float32).copy()
    picture[inside] = lit(rng, shown)[inside]
    image.paste(Image.fromarray(np.clip(picture, 0, 255).astype(np.uint8)))
    things[inside] = SCREEN
    things[inside & paper] = DOC
    return corners


# ---------------------------------------------------------------------------------------------------------------- a phone
def phone_face(rng, wide, high):
    """What a phone shows, drawn at 540 x 1170 and made the size of its screen."""
    w, h = 540, 1170
    kind = rng.choices(("apps", "chat", "doc", "picture", "clock"), (0.3, 0.2, 0.2, 0.15, 0.15))[0]
    if kind == "doc":
        face = Image.new("RGB", (w, h), (245, 245, 245))
        p = page(rng, w * rng.uniform(1.0, 2.2))
        x, y = rng.randint(0, max(p.width - w, 0)), rng.randint(0, max(p.height - h, 0))
        face.paste(p.crop((x, y, x + w, y + h)), (0, int(h * 0.06)))
    elif kind == "picture":
        face = blobs(rng, (18, 39), w, h)
    else:
        face = gradient(w, h, rng.choice(WALLS), rng.choice(WALLS), rng.random())
    draw = ImageDraw.Draw(face)
    if kind == "apps":
        side = w // 5
        for row in range(rng.randint(3, 6)):
            for col in range(4):
                x, y = int(w * 0.07) + col * int(side * 1.25), int(h * 0.1) + row * int(side * 1.5)
                draw.rounded_rectangle((x, y, x + side, y + side), radius=side // 4, fill=rng.choice(LOUD))
                draw.rectangle((x + side * 0.15, y + side * 1.1, x + side * 0.85, y + side * 1.2), fill=(235, 235, 235))
        draw.rounded_rectangle((20, h - side * 1.5, w - 20, h - 30), radius=side // 3, fill=(255, 255, 255))
    elif kind == "chat":
        draw.rectangle((0, 0, w, h), fill=rng.choice(((178, 199, 217), (255, 255, 255), (24, 24, 28), (235, 238, 242))))
        face_ = S.font(S.SANS, 24)
        y = int(h * 0.08)
        while y < h - 140:
            mine = rng.random() < 0.5
            lines = S.wrap(S.words(rng, False, 3, 10), face_, w * 0.6)[:3]
            bw = max(face_.getlength(line) for line in lines) + 30
            bh = len(lines) * 32 + 20
            x = w - 20 - bw if mine else 20 + (70 if rng.random() < 0.6 else 0)
            draw.rounded_rectangle((x, y, x + bw, y + bh), radius=16, fill=rng.choice(((255, 235, 51), (90, 160, 250), (120, 220, 130))) if mine else (255, 255, 255))
            for k, line in enumerate(lines):
                draw.text((x + 15, y + 10 + k * 32), line, font=face_, fill=(20, 20, 20))
            y += bh + 18
    elif kind == "clock":
        draw.text((w / 2, h * 0.25), f"{rng.randint(1, 12)}:{rng.randint(0, 59):02d}", font=S.font(S.HEAVY, 120), fill=(250, 250, 250), anchor="mm")
        draw.text((w / 2, h * 0.34), f"{rng.randint(1, 12)}월 {rng.randint(1, 28)}일", font=S.font(S.SANS, 30), fill=(240, 240, 240), anchor="mm")
    draw.text((30, 14), f"{rng.randint(1, 12)}:{rng.randint(0, 59):02d}", font=S.font(S.SANS, 24), fill=(250, 250, 250) if kind != "doc" else (20, 20, 20))
    face = Image.fromarray(lit(rng, np.asarray(face)).astype(np.uint8))
    return face.resize((max(wide, 2), max(high, 2)), Image.LANCZOS)


def phone(rng, image, things, cx, cy, high, angle):
    """A phone face up, `high` pixels high, turned `angle` degrees, its middle at (cx, cy)."""
    high = int(high)
    wide = int(high / rng.uniform(2.0, 2.2))
    body = Image.new("RGBA", (wide, high), (0, 0, 0, 0))
    d = ImageDraw.Draw(body)
    shell = rng.choice(((18, 18, 20), (40, 40, 44), (200, 200, 205), (30, 40, 70), (230, 220, 210)))
    d.rounded_rectangle((0, 0, wide - 1, high - 1), radius=int(wide * 0.14), fill=shell + (255,))
    rim = max(int(wide * 0.035), 2)
    sw, sh = wide - 2 * rim, high - 2 * rim
    hole = Image.new("L", (sw, sh), 0)
    ImageDraw.Draw(hole).rounded_rectangle((0, 0, sw - 1, sh - 1), radius=int(wide * 0.11), fill=255)
    body.paste(phone_face(rng, sw, sh), (rim, rim), hole)
    body = body.rotate(angle, resample=Image.BICUBIC, expand=True)
    x, y = int(cx - body.width / 2), int(cy - body.height / 2)
    image.paste(body, (x, y), body)
    alpha = np.asarray(body)[..., 3] > 127
    a, b = max(x, 0), max(y, 0)
    c, e = min(x + body.width, SCENE[0]), min(y + body.height, SCENE[1])
    if c > a and e > b:
        part = alpha[b - y:e - y, a - x:c - x]
        things[b:e, a:c][part] = PHONE


# ----------------------------------------------------------------------------------------------------------- the desk
def desk_things(rng, image):
    """On the desk, sharper than synth_sheet.desk's: a mat, a keyboard, a mouse, a cup, cables."""
    draw = ImageDraw.Draw(image)
    wide, high = SCENE
    if rng.random() < 0.5:
        x, y = rng.randint(-400, wide - 600), rng.randint(int(high * 0.3), high - 200)
        draw.rounded_rectangle((x, y, x + rng.randint(700, 1500), y + rng.randint(400, 900)), radius=rng.randint(10, 120),
                               fill=rng.choice(((240, 160, 50), (60, 60, 66), (40, 70, 120), (200, 200, 196), (120, 160, 120))))
    if rng.random() < 0.8:
        step = rng.randint(36, 95)
        x, y = rng.randint(-step * 6, wide - step * 8), rng.randint(int(high * 0.15), high - step * 3)
        cols, rows = rng.randint(12, 17), rng.randint(4, 6)
        lean = rng.uniform(-0.25, 0.25) * step
        draw.rectangle((x - step * 0.3, y - step * 0.3, x + cols * step + rows * lean + step * 0.3, y + rows * step + step * 0.3),
                       fill=rng.choice(((24, 24, 30), (230, 230, 235), (60, 60, 70))))
        keys = rng.choice((((236, 236, 240), (130, 120, 200)), ((40, 40, 46), (80, 80, 90)), ((250, 250, 250), (230, 120, 150))))
        for r in range(rows):
            for c in range(cols):
                kx, ky = x + c * step + r * lean, y + r * step
                draw.rounded_rectangle((kx + 4, ky + 4, kx + step - 4, ky + step - 4), radius=max(step // 8, 1),
                                       fill=keys[0] if rng.random() < 0.8 else keys[1])
    for _ in range(rng.randint(0, 2)):
        x, y, r = rng.randint(0, wide), rng.randint(int(high * 0.3), high), rng.randint(40, 90)
        if rng.random() < 0.5:                              # a mouse
            draw.ellipse((x - r * 0.6, y - r, x + r * 0.6, y + r), fill=rng.choice(((20, 20, 22), (230, 230, 232))))
        else:                                               # a cup from above
            draw.ellipse((x - r, y - r, x + r, y + r), fill=(235, 235, 230))
            draw.ellipse((x - r * 0.8, y - r * 0.8, x + r * 0.8, y + r * 0.8), fill=rng.choice(((90, 60, 40), (200, 200, 195))))
    for _ in range(rng.randint(0, 5)):                      # cables
        points = [(rng.randint(-100, wide + 100), rng.randint(-100, high + 100)) for _ in range(4)]
        path = []
        for t in np.linspace(0, 1, 40):
            a = [(1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t ** 3]
            path.append((sum(a[i] * points[i][0] for i in range(4)), sum(a[i] * points[i][1] for i in range(4))))
        draw.line(path, fill=rng.choice(((20, 20, 20), (235, 235, 235), (60, 60, 60))), width=rng.randint(4, 12))


def background(rng, mode=None):
    """The desk, monitors, a phone - no sheet: (picture float32 SCENE, things uint8). mode: monitor, phone or desk (what
    the eye is on)."""
    wide, high = SCENE
    mode = mode or rng.choices(("monitor", "phone", "desk"), (0.6, 0.3, 0.1))[0]
    image = Image.fromarray(np.clip(PLAIN_DESK(rng), 0, 255).astype(np.uint8))
    things = np.full((high, wide), DESK, np.uint8)
    desk_things(rng, image)
    image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 2.0)))
    if mode == "monitor":                                   # (not so near that no edge of it is in sight: then a lit page
        size = rng.uniform(0.55, 1.3) * wide                #  and a sheet of paper cannot be told apart)
        cx, cy = rng.uniform(0.3, 0.7) * wide, rng.uniform(0.2, 0.55) * high
    elif mode == "phone":
        size = rng.uniform(0.4, 0.9) * wide
        cx, cy = rng.uniform(0.2, 0.8) * wide, rng.uniform(0.05, 0.35) * high
    else:
        size = rng.uniform(0.5, 1.1) * wide
        cx, cy = rng.uniform(0.2, 0.8) * wide, rng.uniform(-0.25, 0.1) * high
    lean = rng.uniform(-0.18, 0.18)
    if rng.random() < 0.5:                                  # a second one beside it, turned towards the eye
        other = size * rng.uniform(0.7, 1.1)
        side = rng.choice((-1, 1))
        monitor(rng, image, things, cx + side * (size + other) / 2 * rng.uniform(1.0, 1.08), cy + rng.uniform(-0.05, 0.05) * high,
                other, lean=-side * rng.uniform(0.05, 0.25))
    monitor(rng, image, things, cx, cy, size, lean)
    if mode == "phone" or rng.random() < (0.5 if mode == "desk" else 0.25):
        big = mode == "phone"
        phone(rng, image, things, rng.uniform(0.25, 0.75) * wide, rng.uniform(0.35, 0.8) * high,
              rng.uniform(420, 1000) if big else rng.uniform(220, 520), rng.uniform(-35, 35) if big else rng.uniform(-90, 90))
    return np.asarray(image, np.float32), things


def camera(rng, picture):
    """The camera's look, as synth_sheet.scene() gives it: its colour, flat, soft, the head moving a little, few pixels,
    grain, the video's compression."""
    wide, high = SCENE
    picture = picture * np.array([rng.uniform(0.9, 1.0) for _ in range(3)], np.float32)
    picture = 255 * (1 - rng.uniform(0.66, 0.95) * (1 - picture / 255.0))
    soft = rng.uniform(0.5, 2.3)
    picture = ndimage.gaussian_filter(picture, (soft, soft, 0))
    if rng.random() < 0.35:
        picture = ndimage.uniform_filter1d(picture, rng.randint(3, 9), axis=rng.choice((0, 1)))
    fine = rng.uniform(0.5, 0.95)
    small = Image.fromarray(np.clip(picture, 0, 255).astype(np.uint8)).resize((int(wide * fine), int(high * fine)), Image.BILINEAR)
    picture = np.asarray(small.resize(SCENE, Image.BILINEAR), np.float32)
    picture += np.random.default_rng(rng.randint(0, 1 << 30)).normal(0, rng.uniform(1.5, 3.8), picture.shape)
    packed = io.BytesIO()
    Image.fromarray(np.clip(picture, 0, 255).astype(np.uint8)).save(packed, "JPEG", quality=rng.randint(35, 78))
    return Image.open(io.BytesIO(packed.getvalue())).convert("RGB")


KEPT = {}


def backdrop(rng):
    """synth_sheet.desk() for a mixed picture: the things behind the sheet (what they are kept aside)."""
    picture, things = background(rng, rng.choices(("monitor", "phone", "desk"), (0.6, 0.25, 0.15))[0])
    KEPT["things"] = things
    return picture


def scene(rng, mixed):
    """(picture RGB, labels as synth_sheet.py, things, what)"""
    if mixed:
        S.desk, desk = backdrop, S.desk
        try:
            picture, labels, what = S.scene(rng)
        finally:
            S.desk = desk
        things = np.where(labels == 0, KEPT.pop("things"), 0).astype(np.uint8)
        what = dict(kind="mixed", **what)
    else:
        picture, things = background(rng)
        picture = camera(rng, picture)
        labels = np.zeros(things.shape, np.uint8)
        what = dict(kind="screens", regions=[])
    what["things"] = {str(k): int((things == k).sum()) for k in NAMES}
    return picture, labels, things, what


def one(job):
    folder, n, seed, share = job
    rng = random.Random(seed * 1000003 + n)
    picture, labels, things, what = scene(rng, rng.random() < share)
    picture.save(os.path.join(folder, "images", f"{n:05d}.jpg"), quality=95)
    Image.fromarray(labels).save(os.path.join(folder, "masks", f"{n:05d}.png"))
    Image.fromarray(things).save(os.path.join(folder, "things", f"{n:05d}.png"))
    return dict(n=n, **what)


TINT = {SCREEN: (52, 152, 219), DOC: (231, 76, 60), PHONE: (241, 196, 15), DESK: (120, 120, 120)}


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "make":
        import multiprocessing
        folder, count, seed, share = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
        for part in ("images", "masks", "things"):
            os.makedirs(os.path.join(folder, part), exist_ok=True)
        with multiprocessing.Pool(int(sys.argv[6]) if len(sys.argv) > 6 else 8) as pool:
            index = sorted(pool.imap_unordered(one, [(folder, n, seed, share) for n in range(count)], chunksize=4), key=lambda e: e["n"])
        json.dump(index, open(os.path.join(folder, "index.json"), "w", encoding="utf-8"), ensure_ascii=False)
        print(folder, len(index), "pictures:", sum(e["kind"] == "mixed" for e in index), "with a sheet")
        sys.exit(0)
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    folder = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "preview")
    os.makedirs(folder, exist_ok=True)
    rows = []
    for n in range(count):
        rng = random.Random(20261207 + n)
        picture, labels, things, what = scene(rng, n % 3 == 2)
        marked = np.asarray(picture, np.float32).copy()
        for k, tint in TINT.items():
            marked[things == k] = 0.55 * marked[things == k] + 0.45 * np.array(tint, np.float32)
        marked[(labels > 0) & (labels < 255)] = 0.6 * marked[(labels > 0) & (labels < 255)] + 0.4 * np.array((40, 200, 90), np.float32)
        row = Image.new("RGB", (1610, 600), (248, 244, 238))
        row.paste(picture.resize((800, 600), Image.LANCZOS), (0, 0))
        row.paste(Image.fromarray(marked.astype(np.uint8)).resize((800, 600), Image.LANCZOS), (810, 0))
        rows.append(row)
        print(n, what["kind"], what["things"])
    whole = Image.new("RGB", (1610, 610 * len(rows)), (248, 244, 238))
    for n, row in enumerate(rows):
        whole.paste(row, (0, 610 * n))
    whole.save(os.path.join(folder, "preview.jpg"), quality=85)
    print(folder)
