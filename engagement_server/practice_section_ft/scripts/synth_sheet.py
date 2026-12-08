"""Drawn exam sheets as the glasses see them, with one mask for every problem on the sheet (2026-12-06).

The user, of the model fine-tuned to cut a problem's region (server_ocr/cutter.py) taking the sheet for the problem:
"finetuning에 쓰인 데이터들이 굉장히 잘못 된 것 같아 ... 사진과 같은 형태 정도의 augmentation이 필요하고 ... 종이 한장에 대한
데이터가 있고, 거기에는 몇가지 문항들이 있는거고, 그 안에서 문제 구역에 대한 세그멘테이션이 이뤄지는거지", then "가상
데이터에서 손은 없어도 돼. 그리고 법적 문제가 되지 않는 ... 문제들을 아주 일부 수집해서, 참고 해서 문제 구역 구성을 한번
잡아줘", then "해당 래퍼런스와 이전에 보여줬던 수능 형태들을 기반으로 가상 데이터들을 생성해줘. 수능형태도 고려해줘. 아마 내
로컬의 recording에서 어느정도 데이터를 알 수 있을꺼야".

So a sample is one picture of the glasses' scene camera (1600 x 1200) with one sheet in it - lying on a desk or held up,
seen from an angle, partly out of the picture, soft, flat, with the camera's colour and grain - and its labels: the
region of every problem on the sheet (a number for each), the sheet itself, and what each region is.

Two kinds of sheet are drawn, and their text is made up (the word lists below; no real exam's text is used):

    "licence"   what 25 pages of openly licensed exam papers look like (Q-Net, 공공누리 제1유형 + AI유형; kept on server3
                in studyrhythm_sam/data/reference with their SOURCES.md - looked at, not copied): one column, the
                subject's name in a frame, a heavier question, 4 or 5 choices, framed texts and statements, tables
    "suneung"   the 수능 form (the layout only, as the user's photographs and recordings show it): two columns with a
                line between, the area's name at the head and the page number in its corner; a text several problems
                share ("[4~7] 다음 글을 읽고 ..."); <보기> frames; figures; five choices; blank paper left under a
                mathematics problem

    a problem   = its number and question + what it shows (nothing / a framed text / framed statements / conditions /
                  a talk / <보기> / a table / a figure or two / a formula on its own line) + its choices
    its region  = from the line with the number to the last choice (and the paper left for working it out), as wide
                  as the column
    a text several problems share is a region of its own (kind "passage"): a gaze in it is not in any one problem
    no region:    the head, the subject's name, the foot, the blank between problems and at the foot of a column

How large and how sharp: the user's recordings of 2026-12-05/06 (looked at, nothing of them used) show an A4 sheet on
the desk 0.4-0.6 of the picture wide, in its lower half, often cut by its lower edge, the far edge narrower, print some
8-14 pixels high and hardly readable. The first set was drawn so (480-1150 pixels wide), and the user, the same
evening: "지금 너무 과한 여백들은 데이터를 정리해줄래? 문제에 집중하다보면 조금더 뷰가 가까울꺼야, 레퍼런스처럼. 지금 너무 과하게
떨어져 보이는 뷰는 쓰지 말아줘". So the sheet is now seen from nearer - ACROSS pixels wide where it is looked at, the
place looked at near the picture's middle - and a view in which the sheet takes less than FILLS of the picture is not
used (another is drawn in its place). So near, a sheet cannot lean far away: the nearest views come out almost flat,
as the reference pages are.

    python synth_sheet.py [how many = 6] [folder = preview]            pictures to look at (sample_<n>.png, preview.png)
    python synth_sheet.py make <folder> <how many> <seed> [processes]  a set, pictures and masks apart (the user: "데이터와
                                                                       마스크를 분리해서 데이터정리해줘"):
                                                                       <folder>/images/00000.jpg  the picture
                                                                       <folder>/masks/00000.png   0 nothing, 255 the sheet,
                                                                                                  1.. a region
                                                                       <folder>/index.json        what each picture and
                                                                                                  region is
"""

import io
import json
import math
import os
import random
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy import ndimage

W, H = 1240, 1754                       # the sheet laid flat (A4 at 150 dpi)
PAPER_MM = (210.0, 297.0)
SCENE = (1600, 1200)                    # the glasses' scene picture
FOCAL = 890.0                           # its focal length in pixels (as the earlier pictures were drawn)
ACROSS = (950.0, 1900.0)                # how wide the sheet comes out where it is looked at, pixels (near: the user's wish)
FILLS = 0.5                             # the sheet takes at least this share of the picture, or the view is not used
SHEET = 255                             # in the labels: the sheet where no region is
TINTS = ((231, 76, 60), (52, 152, 219), (241, 196, 15), (155, 89, 182), (26, 188, 156), (230, 126, 34), (236, 100, 160),
         (120, 144, 156), (139, 195, 74))
MARKS = "①②③④⑤"
JAMO = "ㄱㄴㄷㄹ"
NAMES = {"ko": "국어", "en": "영어", "math": "수학", "sci": "과학탐구", "soc": "사회탐구"}

KO = ("사회 변화 과정 관점 자료 분석 결과 특징 방법 이해 설명 내용 구조 의미 관계 기준 조건 현상 원리 사례 활용 판단 근거 주장 표현 "
      "효과 역할 차이 공통점 해결 계획 목적 대상 범위 영향 요인 가능성 한계 전망 지역 환경 기술 문화 언어 제도 시장 가격 수요 공급 "
      "실험 관찰 측정 변인 가설 검증 비교 분류 순서 단계 흐름 중심 주변 전체 부분 문장 낱말 소리 뜻 쓰임 높임 시간 물질 입자 속력").split()
KO_ENDS = ("이 달라진다.", "을 보여 준다.", "으로 나타난다.", "에 영향을 준다.", "과 관계가 있다.", "을 따른다.", "이 줄어든다.")
KO_ASKS = ("에 관한 설명으로 옳은 것은?", "에 관한 설명으로 옳지 않은 것은?", "에 해당하는 것은?", "의 예로 알맞지 않은 것은?",
           "에 관한 설명으로 옳은 것을 모두 고른 것은?", "을 바르게 나열한 것은?", "과 가장 가까운 것은?")
READ_ASKS = ("윗글의 내용과 일치하지 않는 것은?", "윗글에 대한 이해로 가장 적절한 것은?", "윗글을 바탕으로 추론한 내용으로 적절하지 않은 것은?",
             "㉠에 대한 설명으로 가장 적절한 것은?", "윗글의 서술 방식으로 가장 적절한 것은?", "문맥상 ⓐ와 바꿔 쓰기에 가장 적절한 것은?")
SEEN_ASKS = ("<보기>를 바탕으로 윗글을 이해한 내용으로 적절하지 않은 것은? [3점]", "<보기>의 사례를 윗글에 따라 판단한 것으로 가장 적절한 것은?")
EN = ("people often think that small changes in daily habits can lead to large results over time when they are repeated with care and "
      "attention because the mind tends to follow patterns it has seen before while new ideas need room and patience to grow in a "
      "group where members share goals trust each other and listen before they speak about plans for the coming season").split()
EN_ASKS = ("다음 글의 목적으로 가장 적절한 것은?", "다음 글의 주제로 가장 적절한 것은?", "다음 빈칸에 들어갈 말로 가장 적절한 것은?",
           "다음 글의 제목으로 가장 적절한 것은?", "다음 글의 내용과 일치하지 않는 것은?", "다음 글에서 전체 흐름과 관계 없는 문장은?",
           "밑줄 친 부분이 다음 글에서 의미하는 바로 가장 적절한 것은? [3점]")
SHOW_ASKS = ("그림은 {}의 {}을 나타낸 것이다.", "표는 {}에 따른 {}을 정리한 것이다.", "다음은 {}의 {}에 대한 자료이다.", "그림 (가)와 (나)는 {}의 {}을 나타낸 것이다.")
PICK_ASKS = ("이에 대한 설명으로 옳은 것만을 <보기>에서 있는 대로 고른 것은?", "이에 대한 옳은 설명만을 <보기>에서 있는 대로 고른 것은? [3점]",
             "이 자료에 대한 분석으로 옳은 것만을 <보기>에서 고른 것은?")


def found(*names):
    folders = (os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "Fonts"), "/usr/share/fonts/opentype/noto",
               "/usr/share/fonts/truetype/liberation2", "/usr/share/fonts/truetype/liberation", "/usr/share/fonts/truetype/dejavu")
    for name in names:
        for folder in folders:
            if os.path.exists(os.path.join(folder, name)):
                return os.path.join(folder, name)
    raise FileNotFoundError(names)


SERIF, SANS = found("batang.ttc", "NotoSerifCJK-Regular.ttc"), found("malgun.ttf", "NotoSansCJK-Regular.ttc")
HEAVY = found("malgunbd.ttf", "NotoSansCJK-Bold.ttc")
LATIN, LATIN_HEAVY = found("times.ttf", "LiberationSerif-Regular.ttf", "DejaVuSerif.ttf"), found("timesbd.ttf", "LiberationSerif-Bold.ttf", "DejaVuSerif-Bold.ttf")
KEPT = {}


def font(path, size):
    if (path, size) not in KEPT:                            # (in Noto's collections the Korean face is the second)
        KEPT[path, size] = ImageFont.truetype(path, size, index=1 if os.path.basename(path).startswith("Noto") and path.endswith(".ttc") else 0)
    return KEPT[path, size]


class Faces:
    """The faces of one sheet and how far apart its lines are."""

    def __init__(self, rng, latin, size):
        ko = SERIF if rng.random() < 0.75 else SANS
        self.size, self.gap = size, round(size * rng.uniform(1.34, 1.5))
        self.ko = font(ko, size)
        self.body = font(LATIN, size) if latin else self.ko         # what the texts are set in
        self.ask = font(rng.choice((HEAVY, ko, ko)), size)          # the question: heavier on some papers
        self.small = font(SANS, max(13, size - 6))
        self.head = font(HEAVY, size * 2)


def words(rng, latin, least, most):
    """A made-up sentence."""
    if latin:
        return " ".join(rng.choice(EN) for _ in range(rng.randint(least, most))).capitalize() + "."
    took = [rng.choice(KO) for _ in range(max(2, rng.randint(least, most) // 2))]
    joins = ("의", "과", "에 따른", "을 통한", "에서의", "와 관련된")
    return " ".join(word + rng.choice(joins) for word in took[:-1]) + " " + took[-1] + rng.choice(KO_ENDS)


def number(rng):
    """Something a calculation ends in."""
    a, b = rng.randint(1, 9), rng.randint(2, 9)
    return rng.choice((str(rng.randint(2, 96)), f"{a}/{b}", f"√{b}", f"{a}/√{b}", f"{rng.randint(1, 40) * 5}", f"{a}.{rng.randint(1, 9)}"))


def formula(rng):
    a, b, c, k = (rng.randint(2, 9) for _ in range(4))
    return rng.choice((f"f(x) = {a}x^2 - {b}x + {c}", f"Q = {a * 100} - {b}P,  P = {c} + Q/{k}", f"a(n+1) = {a}a(n) + {b},  a(1) = {c}",
                       f"U(X, Y) = X^{a} Y^{b},  {c}X + {k}Y = {a * b * 10}", f"v = {a}t - {b}t^2/{c}", f"K = [A]^{a}[B] / [C]^{b} = {c}.{k} x 10^-{a}",
                       f"log_{a} (x + {b}) = {c}", f"sin x + {a}cos x = {b}/{c}"))


def wrap(text, face, width):
    lines, line = [], ""
    for word in text.split(" "):
        trial = f"{line} {word}".strip()
        if face.getlength(trial) <= width or not line:
            line = trial
        else:
            lines.append(line)
            line = word
    return lines + [line] if line else lines


def put(draw, at, text, face, f, fill=15):
    """A line of text with its upper edge at `at`; a circled number at its head is drawn in the Korean face."""
    x, base = at[0], at[1] + round(f.size * 0.86)
    if text[:1] in MARKS:
        draw.text((x, base), text[0], font=f.ko, fill=fill, anchor="ls")
        x += f.ko.getlength(text[0]) + f.size * 0.26
        text = text[1:].lstrip()
    draw.text((x, base), text, font=face, fill=fill, anchor="ls")


# -------------------------------------------------------------------------------------------- the pieces of a problem
class Piece:
    """A piece of a problem, made before it is placed: how high it is, and how it is drawn at (left, right, top)."""

    def __init__(self, high, paint):
        self.high, self.paint = high, paint


def rows(lines, f, face=None, indent=0, hang=0):
    """Lines of text one under the other (the first at indent, the others at hang)."""
    face = face or f.body

    def paint(draw, x0, x1, y):
        for n, line in enumerate(lines):
            put(draw, (x0 + (indent if n == 0 else hang), y + n * f.gap), line, face, f)
    return Piece(len(lines) * f.gap, paint)


def question(count, text, f, wide):
    """The number and the question (in the question's face)."""
    lines = wrap(f"{count}. {text}" if count else text, f.ask, wide - 8)
    return rows(lines, f, f.ask, 0, round(f.size * 1.3) if count else 0)


def frame(lines, f, face=None, title=None):
    """A framed text; with a title, the title breaks the frame's upper line (< 보 기 >)."""
    face = face or f.body
    top = round(f.size * 0.6) if title else 0
    high = top + round(f.size * 1.1) + len(lines) * f.gap

    def paint(draw, x0, x1, y):
        draw.rectangle((x0 + 18, y + top, x1 - 8, y + high), outline=25, width=2)
        if title:
            wide = f.ko.getlength(title)
            draw.rectangle(((x0 + x1 - wide) / 2 - 10, y, (x0 + x1 + wide) / 2 + 10, y + f.size + 4), fill=255)
            put(draw, ((x0 + x1 - wide) / 2, y - 2), title, f.ko, f)
        for n, line in enumerate(lines):
            put(draw, (x0 + 34, y + top + round(f.size * 0.5) + n * f.gap), line, face, f, fill=18)
    return Piece(high + round(f.size * 0.5), paint)


def said(rng, f, wide, heads, latin=False, least=5, most=11):
    """Lines for a frame: each begins with one of heads (ㄱ. ㄴ. / ○ / 학생:) and may run on under itself."""
    face, lines = (f.body if latin else f.ko), []
    for head in heads:
        took = wrap(f"{head} " + words(rng, latin, least, most), face, wide - 70)[:2]
        lines += [took[0]] + ["    " + more for more in took[1:]]
    return lines


def table(rng, f, wide, latin=False):
    high_row = round(f.size * 1.55)
    count_rows, count_columns = rng.randint(2, 5), rng.randint(3, 5)
    cells = [[rng.choice(EN if latin else KO) if (r == 0 or c == 0) else number(rng) for c in range(count_columns)] for r in range(count_rows)]
    inset = rng.choice((30, 60, 110)) if wide > 700 else 24

    def paint(draw, x0, x1, y):
        left, right = x0 + inset, x1 - inset
        step = (right - left) / count_columns
        draw.rectangle((left, y, right, y + count_rows * high_row), outline=30, width=2)
        for r in range(count_rows):
            if r:
                draw.line((left, y + r * high_row, right, y + r * high_row), fill=40, width=1)
            for c in range(count_columns):
                if c and r == 0:
                    draw.line((left + c * step, y, left + c * step, y + count_rows * high_row), fill=40, width=1)
                text = cells[r][c]
                draw.text((left + c * step + step / 2, y + r * high_row + high_row / 2), text, font=f.small, fill=25, anchor="mm")
    return Piece(count_rows * high_row + 14, paint)


def figure(rng, f, wide):
    """A figure, or two side by side as (가) and (나): axes with a curve, bars, dots and crosses, a beam, a round body."""
    two = wide > 700 and rng.random() < 0.5
    high = rng.randint(140, 230)
    kinds = [rng.choice(("curve", "bars", "dots", "beam", "round")) for _ in range(2 if two else 1)]
    seeds = [rng.random() for _ in kinds]

    def one(draw, kind, seed, left, right, y):
        dice = random.Random(seed)
        cx, cy = (left + right) / 2, y + high / 2
        if kind == "curve":
            draw.line((left + 20, y + high - 26, right - 20, y + high - 26), fill=30, width=2)
            draw.line((left + 44, y + 8, left + 44, y + high - 8), fill=30, width=2)
            a, b, span = dice.uniform(0.3, 1.2), dice.uniform(-0.5, 0.5), max(right - left - 90, 60)
            draw.line([(left + 50 + u, y + high - 30 - (high - 60) * abs(math.sin(a * 3.1 * u / span + b)) * (0.4 + 0.6 * u / span))
                       for u in range(0, int(span), 6)], fill=20, width=3)
        elif kind == "bars":
            draw.rectangle((left + 10, y + 4, right - 10, y + high - 4), outline=60, width=1)
            count = dice.randint(4, 7)
            step = (right - left - 60) / count
            for n in range(count):
                tall = dice.randint(20, high - 50)
                draw.rectangle((left + 36 + n * step, y + high - 24 - tall, left + 36 + n * step + step * 0.55, y + high - 24), fill=dice.choice((70, 130, 190)), outline=30)
            draw.line((left + 26, y + high - 24, right - 26, y + high - 24), fill=30, width=2)
        elif kind == "dots":
            for r in range(5):
                for c in range(6):
                    px, py = cx - 100 + c * 40, cy - 70 + r * 35
                    if dice.random() < 0.5:
                        draw.line((px - 6, py - 6, px + 6, py + 6), fill=40, width=2)
                        draw.line((px - 6, py + 6, px + 6, py - 6), fill=40, width=2)
                    else:
                        draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill=40)
            draw.rectangle((cx - 60, cy - 40, cx + 20, cy + 30), outline=20, width=2)
        elif kind == "beam":
            draw.line((left + 40, cy, right - 40, cy), fill=20, width=5)
            for at in (left + 80, right - 110):
                draw.polygon(((at, cy + 3), (at - 16, cy + 34), (at + 16, cy + 34)), outline=20)
            draw.rectangle((left + 40, cy + 34, cx - 20, cy + 70), fill=170, outline=40)
        else:
            radius = high / 2 - 10
            draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), outline=30, width=2)
            draw.ellipse((cx - radius, cy - radius * 0.3, cx + radius, cy + radius * 0.3), outline=110, width=1)
            draw.line((cx, cy, cx + radius * 0.7, cy - radius * 0.7), fill=40, width=2)
            draw.polygon(((cx - radius, cy + radius), (cx + radius * 1.4, cy + radius), (cx + radius * 0.4, cy - radius * 0.2)), outline=60)

    def paint(draw, x0, x1, y):
        if two:
            middle = (x0 + x1) / 2
            for n, (kind, seed) in enumerate(zip(kinds, seeds)):
                left, right = (x0 + 60, middle - 20) if n == 0 else (middle + 20, x1 - 60)
                one(draw, kind, seed, left, right, y)
                draw.text(((left + right) / 2, y + high + 12), "(가)" if n == 0 else "(나)", font=f.small, fill=25, anchor="mm")
        else:
            inset = max(20, (x1 - x0 - 460) / 2)
            one(draw, kinds[0], seeds[0], x0 + inset, x1 - inset, y)
    return Piece(high + (30 if two else 12), paint)


def lone(text, f, boxed):
    """A formula on a line of its own, in the middle; framed or not."""
    high = round(f.size * 2)

    def paint(draw, x0, x1, y):
        if boxed:
            draw.rectangle((x0 + 18, y, x1 - 8, y + high), outline=25, width=2)
        put(draw, ((x0 + x1 - f.ko.getlength(text)) / 2, y + round(f.size * 0.45)), text, f.ko, f)
    return Piece(high + round(f.size * 0.6), paint)


def choices(rng, f, wide, count, way, picks=None, latin=False):
    """The choices: "line" (all on one line), "grid" (two or three columns) or "under" (one under the other)."""
    face = f.body if latin else f.ko
    if way == "under":
        lines = []
        for n in range(count):
            took = wrap(f"{MARKS[n]} " + words(rng, latin, 6, 13), face, wide - 44)[:2]
            lines += [took[0]] + ["     " + more for more in took[1:]]
        return rows(lines, f, face, 12, 12)
    source = EN if latin else KO
    texts = picks if picks is not None else [rng.choice(source) + (" " + rng.choice(source) if rng.random() < 0.5 else "") for _ in range(count)]
    columns = count if way == "line" else (3 if count == 5 and wide > 700 else 2)
    step = (wide - 20) / columns

    def paint(draw, x0, x1, y):
        for n, text in enumerate(texts):
            put(draw, (x0 + 12 + (n % columns) * step, y + (n // columns) * f.gap), f"{MARKS[n]} {text}".rstrip(), face, f)
    return Piece(((count + columns - 1) // columns) * f.gap + 2, paint)


def combos(rng, count, among):
    """Choices that name statements: ㄱ / ㄱ, ㄷ / ㄴ, ㄷ, ㄹ."""
    seen = []
    while len(seen) < count:
        took = ", ".join(sorted(rng.sample(JAMO[:among], rng.randint(1, min(3, among)))))
        if took not in seen:
            seen.append(took)
    return sorted(seen, key=lambda text: (len(text), text))


def passage(rng, f, wide, latin, least, most):
    """Running text in paragraphs, as wide as the column."""
    face, lines = (f.body if latin else f.ko), []
    for _ in range(rng.randint(least, most)):
        text = " ".join(words(rng, latin, 8, 15) for _ in range(rng.randint(3, 7)))
        took = wrap("   " + text, face, wide - 16)
        lines += took
    return rows(lines, f, face, 8, 8)


def licence(rng, subject, count, f, wide, options):
    """One problem as the licence papers set it: its pieces, top to bottom."""
    chance, shown, picks, way, latin = rng.random(), [], None, None, subject == "en"
    topic = rng.choice(KO)
    if subject == "en":
        ask = rng.choice(EN_ASKS)
    elif subject == "math":
        ask = rng.choice((f"{formula(rng)} 일 때, {rng.choice('abkxn')}의 값은?", f"다음 조건을 만족하는 {topic}의 값을 구하면? (단, {formula(rng)} 이다.)",
                          f"{words(rng, False, 5, 9)} {formula(rng)} 일 때, 옳은 것은?"))
    else:
        ask = (words(rng, False, 6, 12) + " " if rng.random() < 0.35 else "") + f"다음 {topic}{rng.choice(KO_ASKS)}"
    pieces = [question(count, ask, f, wide)]
    statements = rng.randint(3, 4)
    if subject == "ko":
        if chance < 0.28:
            shown, picks = [frame(said(rng, f, wide, [f"{JAMO[n]}." for n in range(statements)]), f)], combos(rng, options, statements)
        elif chance < 0.42:
            shown = [frame(said(rng, f, wide, ["○"] * rng.randint(2, 4)), f)]
        elif chance < 0.54:
            shown = [frame(said(rng, f, wide, ["학생:", "교사:", "학생:"][:rng.randint(2, 3)]), f)]
        elif chance < 0.64:
            shown = [table(rng, f, wide)]
        elif chance < 0.74:
            shown = [frame(wrap(words(rng, False, 30, 70), f.ko, wide - 70), f)]
    elif subject == "en":
        if chance < 0.7:
            text = " ".join(words(rng, True, 9, 16) for _ in range(rng.randint(2, 6)))
            shown, way = [frame(wrap(text, f.body, wide - 70), f)], rng.choice(("grid", "grid", "under"))
        else:
            way = "under"
    elif subject == "math":
        if chance < 0.25:
            shown = [lone(formula(rng), f, rng.random() < 0.6)]
        elif chance < 0.5:
            shown = [figure(rng, f, wide)]
        elif chance < 0.62:
            shown = [table(rng, f, wide)]
        picks, way = [number(rng) for _ in range(options)], "line"
    elif subject == "sci":
        if chance < 0.4:
            shown = [figure(rng, f, wide)]
        elif chance < 0.55:
            shown = [frame(said(rng, f, wide, ["○"] * rng.randint(2, 3)), f)]
        elif chance < 0.7:
            shown = [table(rng, f, wide)]
        if chance < 0.8 and rng.random() < 0.75:
            shown.append(frame(said(rng, f, wide, [f"{JAMO[n]}." for n in range(3)]), f, title="< 보  기 >"))
            picks, way = combos(rng, options, 3), "line"
        elif rng.random() < 0.4:
            picks, way = [number(rng) for _ in range(options)], "line"
    else:
        if chance < 0.35:
            shown = [frame(wrap(words(rng, False, 26, 60), f.ko, wide - 70), f)]
        elif chance < 0.6:
            shown, picks = [frame(said(rng, f, wide, [f"{JAMO[n]}." for n in range(statements)]), f)], combos(rng, options, statements)
        elif chance < 0.72:
            shown = [table(rng, f, wide)]
        elif chance < 0.82:
            shown = [frame(said(rng, f, wide, ["○"] * rng.randint(2, 4)), f)]
    if way is None:
        way = "line" if picks and wide > 700 else rng.choice(("grid", "under", "under") if picks is None else ("grid", "line"))
    return pieces + shown + [choices(rng, f, wide, options, way, picks, latin)]


def suneung(rng, subject, count, f, wide):
    """What comes next on a 수능 sheet: [(kind, pieces, blank paper under it), ...] - one problem, or a text and the
    problems that share it."""
    chance = rng.random()
    if subject == "ko":
        if chance < 0.7:                                    # a text and the problems that go with it
            many = rng.randint(2, 4)
            head = question(0, f"[{count}~{count + many - 1}] 다음 글을 읽고 물음에 답하시오.", f, wide)
            units = [("passage", [head, passage(rng, f, wide, False, 2, 5)], 0)]
            for n in range(many):
                seen = rng.random() < 0.3
                pieces = [question(count + n, rng.choice(SEEN_ASKS if seen else READ_ASKS), f, wide)]
                if seen:
                    pieces.append(frame(wrap(" ".join(words(rng, False, 8, 14) for _ in range(rng.randint(2, 4))), f.ko, wide - 70), f, title="< 보  기 >"))
                units.append(("problem", pieces + [choices(rng, f, wide, 5, "under")], 0))
            return units
        pieces = [question(count, f"<보기>의 {rng.choice(KO)}{rng.choice(KO_ASKS)}", f, wide),
                  frame(said(rng, f, wide, ["○"] * rng.randint(2, 4)), f, title="< 보  기 >"), choices(rng, f, wide, 5, "under")]
        return [("problem", pieces, 0)]
    if subject == "en":
        if chance < 0.12:                                   # one long text, two problems
            head = question(0, f"[{count}~{count + 1}] 다음 글을 읽고, 물음에 답하시오.", f, wide)
            units = [("passage", [head, passage(rng, f, wide, True, 2, 4)], 0)]
            for n in range(2):
                units.append(("problem", [question(count + n, rng.choice(EN_ASKS[1:5]), f, wide), choices(rng, f, wide, 5, "under", latin=rng.random() < 0.7)], 0))
            return units
        pieces = [question(count, rng.choice(EN_ASKS), f, wide)]
        if chance < 0.28:
            pieces.append(frame(wrap(words(rng, True, 12, 22), f.body, wide - 70), f))
        elif chance < 0.38:
            pieces.append(figure(rng, f, wide))
        pieces.append(passage(rng, f, wide, True, 1, 2))
        way = rng.choice(("under", "under", "grid", "marks"))
        pieces.append(choices(rng, f, wide, 5, "line", picks=[""] * 5) if way == "marks" else choices(rng, f, wide, 5, way, latin=rng.random() < 0.6))
        return [("problem", pieces, 0)]
    if subject == "math":
        score = rng.choice((" [2점]", " [3점]", " [3점]", " [4점]"))
        ask = rng.choice((f"{formula(rng)} 일 때, {rng.choice('abkxn')}의 값은?", f"함수 {formula(rng)} 에 대하여 {words(rng, False, 4, 8)[:-1]} 값은?",
                          f"{words(rng, False, 6, 12)} {formula(rng)} 일 때, 최솟값은?")) + score
        pieces = [question(count, ask, f, wide)]
        if chance < 0.3:
            pieces.append(figure(rng, f, wide))
        elif chance < 0.45:
            pieces.append(lone(formula(rng), f, rng.random() < 0.5))
        if rng.random() < 0.8:
            pieces.append(choices(rng, f, wide, 5, "line", picks=[number(rng) for _ in range(5)]))
        return [("problem", pieces, rng.randint(90, 330))]              # (paper left for working it out)
    topic, other = rng.choice(KO), rng.choice(KO)
    pieces = [question(count, rng.choice(SHOW_ASKS).format(topic, other), f, wide)]
    pieces.append(table(rng, f, wide) if chance < 0.3 else (frame(said(rng, f, wide, ["○"] * rng.randint(2, 3)), f) if chance < 0.45 else figure(rng, f, wide)))
    pieces.append(question(0, rng.choice(PICK_ASKS), f, wide))
    pieces.append(frame(said(rng, f, wide, [f"{JAMO[n]}." for n in range(3)]), f, title="< 보  기 >"))
    pieces.append(choices(rng, f, wide, 5, "line", picks=combos(rng, 5, 3)))
    return [("problem", pieces, 0)]


# ------------------------------------------------------------------------------------------------------------ the sheet, flat
def sheet(rng, subject, style):
    """A sheet laid flat: (the picture - gray, W x H -, [(left, top, right, bottom, kind) of each region])."""
    latin = subject == "en"
    f = Faces(rng, latin, rng.randint(17, 24) if style == "suneung" else rng.randint(19, 24))
    picture = Image.new("L", (W, H), 255)
    draw = ImageDraw.Draw(picture)
    name = NAMES[subject]
    if style == "suneung":                                      # the area's name, the page number in a corner, two columns
        page, side = rng.randint(1, 20), rng.random() < 0.5
        title = font(HEAVY, rng.randint(40, 54))
        text = name + " 영역" + rng.choice({"math": ("", "", "(기하)", "(미적분)", "(확률과 통계)"), "sci": ("(물리학Ⅰ)", "(화학Ⅰ)", "(생명과학Ⅰ)", "(지구과학Ⅰ)"),
                                          "soc": ("(생활과 윤리)", "(한국지리)", "(사회·문화)", "(경제)")}.get(subject, ("",)))
        draw.text((W / 2, 96), text, font=title, fill=20, anchor="mm")
        corner = font(LATIN_HEAVY, 52)
        at = 96 if side else W - 96
        draw.text((at, 92), str(page), font=corner, fill=20, anchor="mm")
        if rng.random() < 0.4:
            draw.rectangle((at - 40, 56, at + 40, 128), outline=20, width=3)
        if rng.random() < 0.35:
            other = W - 150 if side else 150
            draw.rectangle((other - 62, 66, other + 62, 122), outline=20, width=2)
            draw.text((other, 94), rng.choice(("홀수형", "짝수형")), font=font(HEAVY, 28), fill=20, anchor="mm")
        rule = rng.randint(150, 168)
        draw.line((64, rule, W - 64, rule), fill=20, width=rng.randint(2, 4))
        draw.line((W / 2, rule + 14, W / 2, H - 118), fill=80, width=2)
        draw.rectangle((W / 2 - 46, H - 100, W / 2 + 46, H - 62), outline=30, width=2)
        draw.text((W / 2, H - 81), f"{page}   {rng.choice((8, 16, 20, 24))}", font=f.small, fill=30, anchor="mm")
        spans, top, bottom = ((66, 598), (642, 1174)), rule + 26, H - 124
    else:                                                       # one column; the subject's name in a frame at its head
        spans, top, bottom = ((120, 1120),), 130, H - 150
        if rng.random() < 0.6:
            title = font(HEAVY, 26)
            wide = title.getlength(name)
            draw.rectangle((W / 2 - wide / 2 - 60, 112, W / 2 + wide / 2 + 60, 164), outline=20, width=3)
            draw.text((W / 2, 138), name, font=title, fill=15, anchor="mm")
            top = 200
        foot = f"{rng.randint(2027, 2031)}년도 제{rng.randint(3, 40)}회 연습 문제지 {rng.choice('AB')}형 ( {rng.randint(8, 30)} - {rng.randint(1, 8)} )"
        draw.text((W / 2, H - 88), foot, font=f.small, fill=70, anchor="mm")
    regions, count, waiting = [], rng.randint(1, 40), []
    options = rng.choice((4, 5)) if subject in ("ko", "soc") else 5
    for x0, x1 in spans:
        y = top
        for _ in range(14):
            if not waiting:
                if style == "suneung":
                    waiting = suneung(rng, subject, count, f, x1 - x0)
                else:
                    waiting = [("problem", licence(rng, subject, count, f, x1 - x0, options), rng.choice((0, 60, 130)) if subject == "math" else 0)]
                count += sum(1 for kind, _, _ in waiting if kind == "problem")
            kind, pieces, room = waiting[0]
            between = round(f.size * 0.3)
            high = sum(piece.high for piece in pieces) + between * (len(pieces) - 1)
            if y + high > bottom:
                if y == top:
                    waiting.pop(0)                              # (taller than a column: left out)
                    continue
                break                                           # (it goes to the next column; what is left here stays blank)
            waiting.pop(0)
            at = y
            for piece in pieces:
                piece.paint(draw, x0, x1, at)
                at += piece.high + between
            room = min(room, max(bottom - at, 0))
            regions.append((x0 - 12, y - 8, x1 + 12, at + room, kind))
            y = at + room + (round(f.size * rng.uniform(1.2, 3.2)) if not room else round(f.size * 0.8))
    return picture, regions


# -------------------------------------------------------------------------------------------------- as the glasses see it
def mapping(source, target):
    """The eight numbers PIL's PERSPECTIVE asks for: where a point of the picture made (target) comes from (source)."""
    table_ = []
    for (x, y), (u, v) in zip(target, source):
        table_ += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
    return np.linalg.solve(np.array(table_, float), np.array(source, float).reshape(8))


def pose(rng):
    """Where the sheet's corners come out in the picture: (corners, how far it is turned - degrees -, how far it leans
    away, how wide it is where it is looked at - pixels)."""
    held = rng.random() < 0.4                                   # held up, or lying on the desk
    lean = math.radians(rng.uniform(0, 18) if held else rng.uniform(18, 40))
    turn, tilt = math.radians(rng.uniform(-14, 14)), math.radians(rng.uniform(-6, 6))
    across = rng.uniform(*ACROSS)
    far = FOCAL * PAPER_MM[0] / across                          # eye to the place looked at, mm
    look = (rng.uniform(-0.3, 0.3) * PAPER_MM[0], rng.uniform(-0.38, 0.3) * PAPER_MM[1])
    at = (rng.uniform(0.35, 0.65) * SCENE[0], rng.uniform(0.35, 0.72) * SCENE[1])
    while True:
        corners, depths = [], []
        for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            x, y = sx * PAPER_MM[0] / 2 - look[0], sy * PAPER_MM[1] / 2 - look[1]
            x, y = x * math.cos(turn) - y * math.sin(turn), x * math.sin(turn) + y * math.cos(turn)
            y, z = y * math.cos(lean), -y * math.sin(lean)      # (the top goes away from the eye)
            px, py, pz = (at[0] - SCENE[0] / 2) / FOCAL * far + x, (at[1] - SCENE[1] / 2) / FOCAL * far + y, far + z
            depths.append(pz)
            u, v = SCENE[0] / 2 + FOCAL * px / max(pz, 1.0) - at[0], SCENE[1] / 2 + FOCAL * py / max(pz, 1.0) - at[1]
            corners.append((at[0] + u * math.cos(tilt) - v * math.sin(tilt), at[1] + u * math.sin(tilt) + v * math.cos(tilt)))
        if min(depths) > 0.55 * far:
            return corners, math.degrees(turn + tilt), math.degrees(lean), across
        lean *= 0.8                                             # (its near edge would pass the eye: less steep)


def desk(rng):
    """What is behind the sheet: a desk with things on it, out of focus."""
    wide, high = SCENE
    ys, xs = np.mgrid[0:high, 0:wide].astype(np.float32)
    base = np.array(rng.choice(((96, 104, 100), (60, 56, 64), (84, 66, 52), (120, 122, 126), (70, 80, 96), (150, 140, 120), (40, 42, 46),
                                (190, 170, 110))), np.float32)
    back = np.empty((high, wide, 3), np.float32)
    back[:] = base * (0.75 + 0.35 * (xs / wide)[..., None]) * (0.85 + 0.2 * (ys / high)[..., None])
    behind = Image.fromarray(np.clip(back, 0, 255).astype(np.uint8))
    things = ImageDraw.Draw(behind)
    for _ in range(rng.randint(2, 6)):
        x, y = rng.randint(-200, wide - 200), rng.randint(-100, high - 100)
        shade = rng.choice(((28, 30, 36), (70, 74, 82), (226, 224, 218), (180, 60, 50), (60, 90, 150), (240, 236, 228), (20, 20, 24)))
        things.rectangle((x, y, x + rng.randint(200, 800), y + rng.randint(100, 460)), fill=shade)
    if rng.random() < 0.4:                                      # a keyboard: rows of keys on a dark slab
        x, y, step = rng.randint(0, wide - 900), rng.randint(0, high - 400), rng.randint(44, 60)
        things.rectangle((x - 20, y - 20, x + 15 * step + 20, y + 5 * step + 20), fill=(24, 24, 30))
        for r in range(5):
            for c in range(15):
                key = rng.choice(((236, 236, 240), (236, 236, 240), (130, 120, 200), (60, 60, 70)))
                things.rectangle((x + c * step + 4 + r * 8, y + r * step + 4, x + c * step + step - 4 + r * 8, y + r * step + step - 4), fill=key)
    if rng.random() < 0.3:                                      # another sheet beside it
        x, y = rng.randint(-300, wide - 300), rng.randint(0, high - 300)
        things.polygon(((x, y), (x + 620, y + rng.randint(-60, 60)), (x + 660, y + 800), (x - 30, y + 820)), fill=(232, 232, 228))
        for n in range(18):
            things.line((x + 40, y + 60 + n * 36, x + rng.randint(300, 560), y + 60 + n * 36), fill=(120, 120, 120), width=3)
    return np.asarray(behind.filter(ImageFilter.GaussianBlur(rng.uniform(3, 11))), np.float32)


def scene(rng, subject=None, style=None):
    """One sample: (the picture - RGB, SCENE -, its labels - 0 nothing, SHEET the sheet, 1.. a region -, what it is:
    subject, style, turned, lean, across, regions [{id, kind, seen (the share of it in the picture), pixels}])."""
    wide, high = SCENE
    subject = subject or rng.choice(("ko", "en", "math", "sci", "soc"))
    style = style or ("suneung" if rng.random() < 0.6 else "licence")
    flat, boxes = sheet(rng, subject, style)
    numbered = Image.new("L", (W, H), 0)
    marks = ImageDraw.Draw(numbered)
    for n, box in enumerate(boxes, 1):
        marks.rectangle(box[:4], fill=n)
    source = [(0, 0), (W, 0), (W, H), (0, H)]
    for _ in range(80):                                         # (a view too far off, the sheet small in the picture: another)
        corners, turned, lean, across = pose(rng)
        numbers = mapping(source, corners)
        paper = Image.new("L", (W, H), 255).transform(SCENE, Image.PERSPECTIVE, numbers, Image.BILINEAR)
        fills = float(np.asarray(paper, np.float32).mean()) / 255.0
        if fills >= FILLS:
            break
    shrink = max(1.0, min(4.0, 0.8 * W / across))               # (soften first what is made much smaller, or the print breaks up)
    page = flat.filter(ImageFilter.GaussianBlur(0.45 * shrink)).transform(SCENE, Image.PERSPECTIVE, numbers, Image.BICUBIC)
    regions = np.asarray(numbered.transform(SCENE, Image.PERSPECTIVE, numbers, Image.NEAREST)).copy()
    around = mapping(source, [(x + wide, y + high) for x, y in corners])          # (the same on a canvas three times as large:
    whole = np.bincount(np.asarray(numbered.transform((3 * wide, 3 * high), Image.PERSPECTIVE, around, Image.NEAREST)).ravel(), minlength=256)
    inside = np.bincount(regions.ravel(), minlength=256)                           # how much of each region is in the picture)
    on = np.asarray(paper, np.float32)[..., None] / 255.0

    ys, xs = np.mgrid[0:high, 0:wide].astype(np.float32)
    tint = np.array(rng.choice(((214, 226, 214), (240, 214, 220), (232, 228, 214), (206, 208, 212), (226, 226, 232), (244, 242, 236),
                                (236, 236, 226))), np.float32) * rng.uniform(0.9, 1.04)
    low, top = rng.uniform(0.6, 0.9), rng.uniform(0.92, 1.0)
    way = rng.uniform(0, 1)
    light = (low + (top - low) * (way * xs / wide + (1 - way) * ys / high))[..., None]
    sheet_rgb = np.asarray(page, np.float32)[..., None] / 255.0 * tint * light
    shadow = np.asarray(paper.filter(ImageFilter.GaussianBlur(18)), np.float32)[..., None] / 255.0
    picture = desk(rng) * (1 - 0.35 * shadow) * (1 - on) + sheet_rgb * on

    # the camera: its colour, flat, soft, the head moving a little, few pixels, grain, the video's compression
    picture = picture * np.array([rng.uniform(0.9, 1.0) for _ in range(3)], np.float32)
    picture = 255 * (1 - rng.uniform(0.66, 0.95) * (1 - picture / 255.0))          # (flat: the dark is lifted)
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
    picture = Image.open(io.BytesIO(packed.getvalue())).convert("RGB")

    labels = np.where(regions > 0, regions, np.where(np.asarray(paper) > 127, SHEET, 0)).astype(np.uint8)
    told = [dict(id=n, kind=box[4], seen=round(float(inside[n]) / max(float(whole[n]), 1.0), 3), pixels=int(inside[n]))
            for n, box in enumerate(boxes, 1) if inside[n]]
    return picture, labels, dict(subject=subject, style=style, turned=round(turned, 1), lean=round(lean, 1), across=round(across),
                                 fills=round(fills, 2), regions=told)


# ------------------------------------------------------------------------------------------------------------- for looking
def edge(mask, thick):
    return ndimage.binary_dilation(mask ^ ndimage.binary_erosion(mask), iterations=thick)


def shown(picture, labels, what, note, rng):
    """A sample for looking at: the picture with a gaze | the same with its labels drawn in (the gazed region in green)."""
    plain = picture.copy()
    marked = np.asarray(picture, np.float32).copy()
    for region in what["regions"]:
        mask = labels == region["id"]
        tint = np.array(TINTS[(region["id"] - 1) % len(TINTS)], np.float32)
        marked[mask] = (0.62 if region["kind"] == "problem" else 0.8) * marked[mask] + (0.38 if region["kind"] == "problem" else 0.2) * tint
        marked[edge(mask, 2)] = tint
    marked[edge(labels > 0, 1)] = 255
    fair = [region for region in what["regions"] if region["seen"] >= 0.5 and region["pixels"] > 6000]
    gaze = None
    if fair:
        target = rng.choice(fair)
        inner = ndimage.binary_erosion(labels == target["id"], iterations=10)
        ys, xs = np.nonzero(inner if inner.any() else labels == target["id"])
        pick = rng.randrange(len(ys))
        gaze = (int(xs[pick]), int(ys[pick]))
        marked[edge(labels == target["id"], 4)] = (40, 200, 90)
    marked = Image.fromarray(marked.astype(np.uint8))
    for image in (plain, marked):
        if gaze:
            pen = ImageDraw.Draw(image)
            pen.ellipse((gaze[0] - 30, gaze[1] - 30, gaze[0] + 30, gaze[1] + 30), outline=(255, 255, 255), width=11)
            pen.ellipse((gaze[0] - 30, gaze[1] - 30, gaze[0] + 30, gaze[1] + 30), outline=(214, 52, 40), width=7)
    out = Image.new("RGB", (1620, 660), (248, 244, 238))
    out.paste(plain.resize((800, 600), Image.LANCZOS), (5, 5))
    out.paste(marked.resize((800, 600), Image.LANCZOS), (815, 5))
    ImageDraw.Draw(out).text((10, 618), note, font=font(SANS, 22), fill=(60, 50, 40))
    return out


def one(job):
    folder, n, seed = job
    rng = random.Random(seed * 1000003 + n)
    picture, labels, what = scene(rng)
    picture.save(os.path.join(folder, "images", f"{n:05d}.jpg"), quality=95)
    Image.fromarray(labels).save(os.path.join(folder, "masks", f"{n:05d}.png"))
    return dict(n=n, **what)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "make":
        import multiprocessing
        folder, count, seed = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
        for part in ("images", "masks"):
            os.makedirs(os.path.join(folder, part), exist_ok=True)
        with multiprocessing.Pool(int(sys.argv[5]) if len(sys.argv) > 5 else 8) as pool:
            index = sorted(pool.imap_unordered(one, [(folder, n, seed) for n in range(count)], chunksize=4), key=lambda e: e["n"])
        json.dump(index, open(os.path.join(folder, "index.json"), "w", encoding="utf-8"), ensure_ascii=False)
        print(folder, len(index), "pictures,", sum(len(e["regions"]) for e in index), "regions")
        sys.exit(0)
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    folder = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "preview")
    os.makedirs(folder, exist_ok=True)
    plan = (("ko", "suneung"), ("en", "suneung"), ("math", "suneung"), ("sci", "suneung"), ("ko", "licence"), ("soc", "licence"),
            ("en", "licence"), ("soc", "suneung"))
    sheets = []
    for n in range(count):
        rng = random.Random(20261206 + n)
        subject, style = plan[n % len(plan)]
        picture, labels, what = scene(rng, subject, style)
        kinds = [region["kind"] for region in what["regions"]]
        note = (f"{n + 1}. {NAMES[subject]} · {'수능형' if style == 'suneung' else '자격시험형'}  ·  문제 {kinds.count('problem')}개"
                + (f" + 지문 {kinds.count('passage')}개 (옅게)" if "passage" in kinds else "") + "  ·  시선이 있는 구역 = 초록 테두리  ·  종이 = 흰 테두리")
        image = shown(picture, labels, what, note, rng)
        image.save(os.path.join(folder, f"sample_{n + 1}.png"))
        sheets.append(image)
        print(n + 1, subject, style, "turned", what["turned"], "lean", what["lean"], "across", what["across"], "fills", what["fills"],
              "regions", len(kinds))
    whole = Image.new("RGB", (1620, 660 * len(sheets)), (248, 244, 238))
    for n, image in enumerate(sheets):
        whole.paste(image, (0, 660 * n))
    whole.save(os.path.join(folder, "preview.png"))
    print(folder)
