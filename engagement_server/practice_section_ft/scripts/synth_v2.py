"""Exam sheets HELD UP close to the glasses' scene camera, drawn for the second training of the problem-region SAM2
(2026-12-07).

The user: "지금 샘플 테스트에 있는 상태를 기반으로 문제지 합성 데이터를 다시 생성해서 더 많이 학습할 수 있도록 해줄래? 특히 종이의
질감이나 폰트 느낌, 도형 포함 여부, 영어 지문, 그리고 프레임의 적정 흔들림까지 고려해서 데이터 샘플들을 만들어서 재학습해줘 ...
프레임의 흔들림은 크게 섞지는 말아줘".

The reference is the user's own test recording (looked at, nothing of it used): a white A4 수능-style sheet held up close
(국어 영역 with a framed text, 영어 영역 with English passages, a bar chart with a legend, numbered choices), 0.5-0.9 of the
picture wide, turned and bent a little, often cut by the picture's edges, seen through a wide lens; behind it a light
yellow desk mat with cartoon shapes, a keyboard along the top, a black mouse at the right, a pen. Print crisp and dark.

Builds on tools/sam_synth/synth_sheet.py (imported, not changed): its fonts, the pieces of a problem, the licence
layout, the region rule and the output format. New here:

    page     many 영어 영역 pages: a Korean question + a made-up English passage (word lists and sentence patterns - no
             real text) with underlined phrases, a blank, ①-⑤ inside the text, notices, (A)(B)(C) order, summaries,
             a passage several problems share ([41~42], kind "passage"); bar charts / line graphs with legend and axis
             labels, tables, geometry and coordinate figures - or none; 수능-like faces (Korean serif, Times-like Latin,
             bold questions)
    paper    grain and fibres, uneven brightness, the back page showing through mirrored, a tint, sometimes a crease;
             sometimes one or two sheets under it showing at the edges
    held     a smooth bow / flop / twist / corner curl of the sheet, turned up to 12 degrees, leaning, through a wide
             lens (barrel); picture and masks come from the very same inverse map
    camera   white paper a little overexposed, vignetting, sensor noise, JPEG blocks, defocus 0-1.2 px; a short motion
             streak (2-8 px) on about 15 % of the pictures only
    behind   a light yellow / wood desk with cartoon blobs, a keyboard band at the top, a dark mouse, a pen, a phone -
             drawn shapes only; no hands

The region rule is synth_sheet's: a problem runs from its number line to its last choice (and the paper left for
working it out), as wide as the column; a text several problems share is its own region (kind "passage"); the head,
the title, the page number and the blank are no region. Labels: 0 nothing, 255 the sheet (and sheets under it), 1.. a
region.

    python synth_v2.py preview <folder> [n = 8]                     pictures, the same with the masks drawn in, contact.jpg
    python synth_v2.py make <folder> <how many> <seed> [processes]  <folder>/images/00000.jpg, masks/00000.png, index.json
"""

import io
import json
import math
import os
import random
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
for _folder in (HERE, os.path.normpath(os.path.join(HERE, "..", "sam_synth"))):
    if os.path.exists(os.path.join(_folder, "synth_sheet.py")) and _folder not in sys.path:
        sys.path.insert(0, _folder)
import synth_sheet as base                                                     # noqa: E402
from synth_sheet import (ACROSS, FILLS, FOCAL, H, JAMO, KO, MARKS, NAMES, PAPER_MM, SCENE, SHEET, TINTS, W,  # noqa: E402
                         Piece, font, wrap)

SW, SH = SCENE
CX, CY = SW / 2.0, SH / 2.0
R0 = math.hypot(CX, CY)                 # the lens' radius unit: half the diagonal
PW, PH = PAPER_MM
STEP = 4                                # the inverse map is worked out every STEP pixels and filled in between
SHAKE = 0.15                            # share of pictures with a short motion streak (the user: not much shake)
SUBJECTS = (("en", 0.42), ("ko", 0.24), ("math", 0.12), ("sci", 0.12), ("soc", 0.10))


# ------------------------------------------------------------------------------------------------------------ faces
def maybe(*names):
    try:
        return base.found(*names)
    except FileNotFoundError:
        return None


KO_SERIFS = [p for p in (maybe("H2MJRE.TTF"), maybe("HANBatang.ttf"), maybe("batang.ttc"), maybe("NotoSerifCJK-Regular.ttc")) if p] or [base.SERIF]
KO_SERIF_BOLD = maybe("HANBatangB.ttf", "NotoSerifCJK-Bold.ttc") or base.HEAVY
LATIN_ITALIC = maybe("timesi.ttf", "LiberationSerif-Italic.ttf", "DejaVuSerif-Italic.ttf") or base.LATIN


class Faces:
    """The faces of one 수능-like sheet (it also serves synth_sheet's pieces: size, gap, ko, body, ask, small, head)."""

    def __init__(self, rng, size, latin):
        self.size, self.gap = size, round(size * rng.uniform(1.38, 1.56))
        serif = rng.choice(KO_SERIFS) if rng.random() < 0.92 else base.SANS
        self.ko = font(serif, size)
        self.kob = font(KO_SERIF_BOLD if rng.random() < 0.8 else base.HEAVY, size)
        self.en, self.enb, self.eni = font(base.LATIN, size), font(base.LATIN_HEAVY, size), font(LATIN_ITALIC, size)
        self.ask = self.kob if rng.random() < 0.7 else self.ko                   # questions: bold on most sheets
        self.body = self.en if latin else self.ko
        self.small = font(serif, max(13, size - 4))
        self.tiny = font(base.LATIN, max(12, size - 5))
        self.tinyb = font(base.LATIN_HEAVY, max(12, size - 4))
        self.head = font(KO_SERIF_BOLD, size * 2)
        self.keys = {"en": self.en, "enb": self.enb, "eni": self.eni, "ko": self.ko, "kob": self.kob}


# -------------------------------------------------------------------------------------------------- text in lines
def flow(tokens, f, width, first=0, rest=0, justify=True):
    """Tokens [text, face key, underlined] set in lines of `width`; "\\n" starts a new paragraph; a "blank" token's text is
    its length in pixels; a key ending in "+" is glued to the token before (a Korean particle after an English phrase).
    Returns [(words [[x, text, key, under, wide]], last of its paragraph)]."""
    lines, line, x = [], [], first
    space = f.en.getlength(" ")
    for text, key, under in tokens:
        if text == "\n":
            lines.append((line, True))
            line, x = [], first
            continue
        glued, key = key.endswith("+"), key.rstrip("+")
        wide = float(text) if key == "blank" else f.keys[key].getlength(text)
        if line and not glued and x + space + wide > width:
            lines.append((line, False))
            line, x = [], rest
        if line and not glued:
            x += space
        line.append([x, text, key, under, wide])
        x += wide
    if line:
        lines.append((line, True))
    if justify:                                             # (as printed: both edges straight, the last line not)
        for items, last in lines:
            spare = width - (items[-1][0] + items[-1][4]) if items else 0
            if not last and len(items) > 2 and 0 < spare < width * 0.22:
                for k, item in enumerate(items):
                    item[0] += spare * k / (len(items) - 1)
    return lines


def paint_lines(draw, lines, f, x0, y, ink=12):
    thick = max(1, round(f.size / 17))
    for n, (items, _) in enumerate(lines):
        base_y = y + n * f.gap + round(f.size * 0.86)
        under_y = base_y + max(2, round(f.size * 0.15))
        before = None
        for x, text, key, under, wide in items:
            at = x0 + x
            if key == "blank":
                draw.line((at, under_y, at + wide, under_y), fill=ink, width=thick)
            else:
                draw.text((at, base_y), text, font=f.keys[key], fill=ink, anchor="ls")
            if under:
                draw.line((before if before is not None else at, under_y, at + wide, under_y), fill=ink, width=thick)
            before = at + wide if under else None


def rich(tokens, f, wide, first=0, rest=0, justify=True, left=6):
    lines = flow(tokens, f, wide - left - 10, first, rest, justify)
    return Piece(len(lines) * f.gap + 2, lambda draw, x0, x1, y: paint_lines(draw, lines, f, x0 + left, y))


def said_tokens(text, key="en"):
    return [[word, key, False] for word in text.split(" ") if word]


NEGATIVE = ("않은", "않는", "틀린", "없는", "다른", "적절하지")


def ask(count, text, f, wide, phrase=None):
    """The number (bold) and the question; its negative words underlined, as printed; {P} = an English phrase."""
    key = "kob" if f.ask is f.kob else "ko"
    tokens = [[f"{count}.", "kob", False]] if count else []
    for word in text.split(" "):
        if word.startswith("{P}") and phrase:
            tokens += said_tokens(phrase, "en") + ([[word[3:], key + "+", False]] if word[3:] else [])
            continue
        tokens.append([word, key, word.startswith(NEGATIVE[:5])])
    hang = f.kob.getlength(f"{count}. ") if count else 0
    return rich(tokens, f, wide, 0, hang, False, left=0)


# -------------------------------------------------------------------------------------------------- made-up English
EN_SUBJ = ("many people", "most learners", "researchers", "young children", "local councils", "good coaches", "small businesses",
           "our neighbors", "local farmers", "modern cities", "scientists", "museum visitors", "athletes", "travelers",
           "online shoppers", "musicians", "volunteers", "new employees", "older adults", "teenagers", "designers", "team leaders",
           "careful readers", "people in groups", "early humans", "successful writers", "most students", "parents", "engineers")
EN_VERB = ("tend to overlook", "often value", "rarely notice", "carefully plan", "slowly change", "openly share", "quickly forget",
           "deeply respect", "gradually build", "seldom question", "actively seek", "naturally prefer", "come to accept",
           "learn to manage", "try to avoid", "fail to recognize", "depend heavily on", "pay attention to", "make room for",
           "look closely at", "find comfort in", "struggle to explain", "underestimate", "carefully protect")
EN_OBJ = ("the small details of daily life", "a sense of shared purpose", "information that supports their beliefs",
          "the quiet benefits of routine", "new ways of solving old problems", "the cost of waiting too long",
          "stories passed down by older generations", "the value of free time", "simple rules for complex tasks",
          "the voice of the community", "clear goals and honest feedback", "the patterns hidden in ordinary data",
          "the limits of their own memory", "the needs of the people around them", "a balance between work and rest",
          "the role of chance in success", "the meaning behind a familiar habit", "the effects of a crowded schedule",
          "the way a room shapes their mood", "the slow growth of trust", "evidence that challenges their views",
          "the gap between plans and actions", "a fresh look at familiar places", "the risks of moving too fast")
EN_TAIL = ("when they feel safe", "because real change takes time", "even when it seems difficult", "in the long run",
           "without being asked", "as the season comes to an end", "before making a final decision", "when nobody is watching",
           "after a long day of work", "while others hesitate", "in times of uncertainty", "at an early age",
           "for reasons they cannot explain", "once the excitement fades", "more than they realize")
EN_LINK = ("However,", "In addition,", "For example,", "As a result,", "In other words,", "On the other hand,", "Therefore,",
           "Instead,", "Surprisingly,", "Of course,", "In fact,", "Similarly,", "For this reason,", "At the same time,", "Still,")
EN_ADJ = ("surprising", "unusual", "difficult", "obvious", "natural", "easy", "rare", "important", "useful", "strange")
EN_NOUN = ("habit", "memory", "trust", "attention", "curiosity", "routine", "change", "community", "creativity", "silence",
           "balance", "choice", "motivation", "cooperation", "failure", "patience", "imagination", "language", "music", "nature")
EN_FIRST = ("Mia", "Daniel", "Olivia", "Ethan", "Grace", "Lucas", "Hannah", "Noah", "Chloe", "Ryan", "Emma", "Leo", "Nora", "Owen")
EN_LAST = ("Carter", "Hughes", "Bennett", "Morgan", "Foster", "Reed", "Walsh", "Porter", "Ellis", "Barlow", "Dalton", "Whitmore")
EN_PLACE = ("Green Valley", "Riverside", "Maple Hill", "Sunny Bay", "Oak Park", "Lakeview", "Pine Ridge", "Harbor Town", "Silver Lake")
EN_EVENT = ("Art Camp", "Science Fair", "Book Festival", "Photo Contest", "Cooking Class", "Clean-up Day", "Music Night",
            "Coding Workshop", "Plant Sale", "Fun Run", "Robot Challenge", "Film Club")
EN_FEEL = ("nervous", "relieved", "excited", "disappointed", "calm", "worried", "proud", "bored", "curious", "grateful",
           "jealous", "confident", "frustrated", "hopeful", "ashamed", "satisfied", "indifferent", "regretful")
EN_MONTH = ("January", "March", "April", "May", "June", "July", "August", "September", "October", "November")
KO_PURPOSE = ("을 안내하려고", "에 참여를 요청하려고", "의 변경을 알리려고", "에 대해 감사하려고", "을 제안하려고", "의 개선을 건의하려고",
              "을 홍보하려고", "에 대해 사과하려고")


def en_sentence(rng):
    s, v, o, t = rng.choice(EN_SUBJ), rng.choice(EN_VERB), rng.choice(EN_OBJ), rng.choice(EN_TAIL)
    k = rng.random()
    if k < 0.25:
        text = f"{s} {v} {o} {t}"
    elif k < 0.42:
        text = f"{rng.choice(EN_LINK)} {s} {v} {o}"
    elif k < 0.5:
        text = f"this is why {s} {v} {o}"
    elif k < 0.6:
        text = f"it is not {rng.choice(EN_ADJ)} that {s} {v} {o}"
    elif k < 0.7:
        text = f"when {s} {rng.choice(EN_VERB)} {rng.choice(EN_OBJ)}, they also {v} {o}"
    elif k < 0.78:
        text = f"the more {s} {v} {o}, the less they worry about {rng.choice(EN_OBJ)}"
    elif k < 0.87:
        text = f"{rng.choice(EN_NOUN)} plays a {rng.choice(('key', 'quiet', 'central', 'surprising'))} role in how {s} {v} {o}"
    elif k < 0.94:
        text = f"consider how {s} {v} {o}: the result is often {rng.choice(EN_ADJ)}"
    else:
        text = f"“{rng.choice(EN_NOUN).capitalize()} is not a {rng.choice(EN_ADJ)} gift,” says one of the {s.split(' ')[-1]}"
    return text[0].upper() + text[1:] + "."


def en_phrase(rng):
    return rng.choice((f"{rng.choice(EN_VERB)} {rng.choice(EN_OBJ)}", f"the {rng.choice(EN_ADJ)} {rng.choice(EN_NOUN)} of {rng.choice(EN_OBJ)}",
                       f"{rng.choice(EN_OBJ)} {rng.choice(EN_TAIL)}", f"a {rng.choice(EN_ADJ)} way to keep {rng.choice(EN_OBJ)}"))


def en_title(rng):
    a, b = rng.choice(EN_NOUN).capitalize(), rng.choice(EN_NOUN).capitalize()
    return rng.choice((f"Why {a} Matters More Than We Think", f"The Hidden Power of {a}", f"{a}: A Key to Better {b}", f"Can {a} Be Learned?",
                       f"From {a} to {b}", f"When {a} Meets {b}", f"The Quiet Cost of Ignoring {a}", f"Making Room for {a} in a Busy World"))


def en_topic(rng):
    return f"{rng.choice(('the importance of', 'effects of', 'reasons for', 'ways to improve', 'difficulties in', 'benefits of', 'misunderstandings about'))} {rng.choice(EN_OBJ)}"


def ko_line(rng):
    return base.words(rng, False, 4, 9)


def tokens_of(rng, f, sentences, how=None, paragraphs=1):
    """Sentences -> tokens; how: "underline" (one phrase), "blank", "marks" (①-⑤ before underlined words), "sentences" (①-⑤
    at sentence heads), "insert" (( ① ) between sentences), "letters" ((a)-(e) before underlined words)."""
    groups = [said_tokens(s) for s in sentences]
    if how == "sentences":
        start = max(1, len(groups) - 5)
        for k in range(5):
            groups[start + k].insert(0, [MARKS[k], "ko", False])
    elif how == "insert":
        for k, at in enumerate(sorted(rng.sample(range(1, len(groups)), 5))):
            groups[at][:0] = [["(", "en", False], [MARKS[k], "ko", False], [")", "en", False]]
    if paragraphs > 1:
        for at in sorted(rng.sample(range(2, len(groups) - 1), paragraphs - 1)):
            groups[at].insert(0, ["\n", "en", False])
    tokens = [t for g in groups for t in g]
    plain = [t[1] == "en" and t[0] != "\n" for t in tokens]
    words = [k for k, t in enumerate(tokens) if plain[k] and len(t[0]) > 2]
    if how in ("underline", "blank") and len(words) > 30:
        start = words[rng.randint(len(words) // 4, len(words) * 3 // 4)]
        run = [start]
        while len(run) < rng.randint(3, 7) and run[-1] + 1 < len(tokens) and plain[run[-1] + 1]:
            run.append(run[-1] + 1)
        if how == "underline":
            for k in run:
                tokens[k][2] = True
            return tokens, " ".join(tokens[k][0].strip(",.:“”") for k in run[:4])
        tokens[run[0]:run[-1] + 1] = [[str(round(f.size * rng.uniform(5.5, 11))), "blank", False]]
    elif how in ("marks", "letters") and len(words) > 25:
        spread = len(words) / 5
        picked = [words[int(spread * k + rng.uniform(0.1, 0.8) * spread)] for k in range(5)]
        for k, at in reversed(list(enumerate(picked))):
            tokens[at][2] = True
            if rng.random() < 0.4 and at + 1 < len(tokens) and plain[at + 1]:
                tokens[at + 1][2] = True
            tokens.insert(at, [MARKS[k], "ko", False] if how == "marks" else [f"({'abcde'[k]})", "en", False])
    return tokens, None


def en_body(rng, f, wide, tokens):
    return rich(tokens, f, wide, round(f.size * rng.uniform(0.8, 1.4)), 0, True, left=6)


def rows_of(texts, f, wide, key="en", marks=True):
    """Choices one under another, a long one running on under itself."""
    tokens = []
    for n, text in enumerate(texts):
        if n:
            tokens.append(["\n", "en", False])
        tokens += ([[MARKS[n], "ko", False]] if marks else []) + [[w, "ko" if w in ("→", "……") else key, False] for w in text.split(" ")]
    return rich(tokens, f, wide, 0, round(f.ko.getlength("① ")), False, left=14)


def boxed(tokens, f, wide, title=None, table=None, center=False):
    """A framed text (a notice, the given text, a summary); a title in bold at its head and a small table at its foot."""
    inset = 20
    inner = wide - 2 * inset - 30
    lines = flow(tokens, f, inner, 0, 0, not center)
    if center:
        for items, _ in lines:
            shift = (inner - (items[-1][0] + items[-1][4])) / 2 if items else 0
            for item in items:
                item[0] += shift
    head = f.gap + 10 if title else 0
    row = round(f.size * 1.5)
    foot = len(table) * row + 14 if table else 0
    high = 16 + head + len(lines) * f.gap + foot + 6

    def paint(draw, x0, x1, y):
        left, right = x0 + inset, x1 - 8
        draw.rectangle((left, y, right, y + high), outline=25, width=2)
        at = y + 10
        if title:
            draw.text(((left + right) / 2, at + round(f.size * 0.86)), title, font=f.enb, fill=12, anchor="ms")
            at += head
        paint_lines(draw, lines, f, left + 14, at)
        if table:
            top = at + len(lines) * f.gap + 6
            columns = len(table[0])
            step = (right - left - 40) / columns
            draw.rectangle((left + 20, top, right - 20, top + len(table) * row), outline=40, width=1)
            for r, cells in enumerate(table):
                if r:
                    draw.line((left + 20, top + r * row, right - 20, top + r * row), fill=60, width=1)
                for c, cell in enumerate(cells):
                    if c and r == 0:
                        draw.line((left + 20 + c * step, top, left + 20 + c * step, top + len(table) * row), fill=60, width=1)
                    draw.text((left + 20 + (c + 0.5) * step, top + (r + 0.5) * row), cell, font=f.tinyb if r == 0 else f.tiny, fill=20, anchor="mm")
    return Piece(high + round(f.size * 0.6), paint)


def arrow(f):
    return Piece(f.gap, lambda draw, x0, x1, y: draw.text(((x0 + x1) / 2, y + round(f.size * 0.9)), "↓", font=f.ko, fill=20, anchor="ms"))


def ab_choices(rng, f, wide):
    pairs = [(rng.choice(EN_ADJ + EN_NOUN), rng.choice(EN_ADJ + EN_NOUN)) for _ in range(5)]

    def paint(draw, x0, x1, y):
        a, b = x0 + 60, x0 + (x1 - x0) * 0.55
        draw.text((a + 30, y + round(f.size * 0.86)), "(A)", font=f.enb, fill=12, anchor="ms")
        draw.text((b + 30, y + round(f.size * 0.86)), "(B)", font=f.enb, fill=12, anchor="ms")
        for n, (one, two) in enumerate(pairs):
            line = y + (n + 1) * f.gap + round(f.size * 0.86)
            draw.text((x0 + 14, line), MARKS[n], font=f.ko, fill=12, anchor="ls")
            draw.text((a, line), one, font=f.en, fill=12, anchor="ls")
            draw.text(((a + b) / 2 + 20, line), "……", font=f.ko, fill=40, anchor="ms")
            draw.text((b, line), two, font=f.en, fill=12, anchor="ls")
    return Piece(6 * f.gap + 4, paint)


# ------------------------------------------------------------------------------------------------------ figures
def dashed(draw, p, q, fill=40, width=1, dash=7, gap=5):
    length = math.hypot(q[0] - p[0], q[1] - p[1])
    if length < 1:
        return
    ux, uy = (q[0] - p[0]) / length, (q[1] - p[1]) / length
    at = 0.0
    while at < length:
        end = min(at + dash, length)
        draw.line((p[0] + ux * at, p[1] + uy * at, p[0] + ux * end, p[1] + uy * end), fill=fill, width=width)
        at = end + gap


def hatch(draw, box, fill=40, step=6):
    left, top, right, bottom = box
    c = left - (bottom - top)
    while c < right:
        x0, y0, x1, y1 = c, bottom, c + (bottom - top), top
        if x0 < left:
            y0, x0 = bottom - (left - x0), left
        if x1 > right:
            y1, x1 = top + (x1 - right), right
        draw.line((x0, y0, x1, y1), fill=fill, width=1)
        c += step


def chart(rng, f, wide, latin, kind=None):
    """A bar chart or a line graph with its title, legend, axis labels and ticks."""
    kind = kind or rng.choice(("bars", "bars", "lines"))
    high = rng.randint(250, 340)
    count = rng.randint(3, 5)
    if latin:
        groups = rng.choice(([f"Group {c}" for c in "ABCDE"], [str(y) for y in range(2016, 2027, 2)], ["Teens", "20s", "30s", "40s", "50s+"],
                             ["North", "South", "East", "West", "Central"], [f"Week {k}" for k in range(1, 6)]))[:count]
        series = rng.sample(["Reading", "Sports", "Music", "Games", "Travel", "Cooking", "Online", "Offline", "Men", "Women", "City", "Rural"],
                            rng.randint(2, 3) if kind == "lines" else rng.randint(1, 3))
        title = (f"{rng.choice(('Share of', 'Average Number of', 'Percentage of', 'Number of'))} {rng.choice(('Students', 'Visitors', 'Households', 'Workers', 'Teenagers'))} "
                 f"{rng.choice(('Choosing', 'Using', 'Joining', 'Preferring'))} {rng.choice(('Online Classes', 'Public Transport', 'Local Libraries', 'Outdoor Activities', 'Each Hobby'))}"
                 + (f" ({rng.randint(2019, 2026)})" if rng.random() < 0.6 else ""))
        unit = rng.choice(("(%)", "(%)", "(hours)", "(people)", "(USD)"))
        label, title_face = f.tiny, f.tinyb
    else:
        groups = rng.choice((list("ABCDE"), ["(가)", "(나)", "(다)", "(라)", "(마)"], [f"{y}년" for y in range(2015, 2026, 2)], [f"{k}월" for k in (1, 3, 5, 7, 9)]))[:count]
        series = rng.sample(list(KO), rng.randint(2, 3) if kind == "lines" else rng.randint(1, 3))
        title = f"{rng.choice(KO)}별 {rng.choice(KO)} 변화" if rng.random() < 0.4 else None
        unit = rng.choice(("(%)", "(만 명)", "(kg)", "(℃)", "(억 원)"))
        label = title_face = f.small
    step = rng.choice((10, 20, 25))
    values = [[rng.uniform(4, 96) for _ in series] for _ in groups]
    top_value = max(step * 2, int(math.ceil(max(max(v) for v in values) / step)) * step)
    fills = rng.sample([255, 205, 150, 90, 35, -1], len(series))          # (-1: hatched)
    legend_top, boxed_, grid, numbers = rng.random() < 0.5, rng.random() < 0.45, rng.random() < 0.5, rng.random() < 0.45
    marks = rng.sample(("circle", "square", "triangle", "diamond"), len(series))
    broken = [s % 2 == 1 and rng.random() < 0.5 for s in range(len(series))]
    note = f"Note: {rng.choice(EN_SUBJ).capitalize()} were asked once." if latin and rng.random() < 0.3 else None

    def legend(draw, x, y, across):
        for n, name in enumerate(series):
            if kind == "bars":
                box = (x, y - 6, x + 14, y + 8)
                draw.rectangle(box, fill=fills[n] if fills[n] >= 0 else 255, outline=30)
                if fills[n] < 0:
                    hatch(draw, box, step=4)
            else:
                draw.line((x - 4, y + 1, x + 18, y + 1), fill=30, width=2)
                dot(draw, marks[n], x + 7, y + 1, 4)
            draw.text((x + 22, y + 1), name, font=label, fill=20, anchor="lm")
            if across:
                x += 34 + label.getlength(name)
            else:
                y += 20

    def dot(draw, mark, x, y, r):
        if mark == "circle":
            draw.ellipse((x - r, y - r, x + r, y + r), fill=20)
        elif mark == "square":
            draw.rectangle((x - r, y - r, x + r, y + r), fill=255, outline=20, width=2)
        elif mark == "triangle":
            draw.polygon(((x, y - r - 1), (x - r - 1, y + r), (x + r + 1, y + r)), fill=20)
        else:
            draw.polygon(((x, y - r - 1), (x + r + 1, y), (x, y + r + 1), (x - r - 1, y)), fill=255, outline=20)

    def paint(draw, x0, x1, y):
        inset = max(14, (x1 - x0 - 540) / 2)
        left, right = x0 + inset, x1 - inset
        at = y + 4
        if boxed_:
            draw.rectangle((left - 8, y - 4, right + 8, y + high + 2), outline=70, width=1)
        if title:
            draw.text(((left + right) / 2, at + 10), title, font=title_face, fill=15, anchor="mm")
            at += 26
        if legend_top:
            width = sum(34 + label.getlength(s) for s in series)
            legend(draw, (left + right - width) / 2, at + 10, True)
            at += 24
        plot_left, plot_right, plot_top, plot_bottom = left + 50, right - 10, at + 22, y + high - 34
        draw.text((plot_left - 6, plot_top - 12), unit, font=label, fill=25, anchor="rm")
        for value in range(0, top_value + 1, step):
            ty = plot_bottom - (plot_bottom - plot_top) * value / top_value
            draw.line((plot_left - 5, ty, plot_left, ty), fill=30, width=1)
            draw.text((plot_left - 8, ty), str(value), font=label, fill=25, anchor="rm")
            if grid and value:
                dashed(draw, (plot_left, ty), (plot_right, ty), fill=170, dash=3, gap=4)
        width = (plot_right - plot_left) / len(groups)
        tops = []
        for g, name in enumerate(groups):
            middle = plot_left + width * (g + 0.5)
            draw.text((middle, plot_bottom + 7), name, font=label, fill=20, anchor="mt")
            if kind == "bars":
                bar = width * 0.72 / len(series)
                for s in range(len(series)):
                    bx = plot_left + width * g + width * 0.14 + s * bar
                    by = plot_bottom - (plot_bottom - plot_top) * values[g][s] / top_value
                    box = (bx, by, bx + bar * 0.9, plot_bottom)
                    draw.rectangle(box, fill=fills[s] if fills[s] >= 0 else 255, outline=25, width=1)
                    if fills[s] < 0:
                        hatch(draw, box)
                    if numbers:
                        draw.text((bx + bar * 0.45, by - 3), str(round(values[g][s])), font=label, fill=30, anchor="ms")
            tops.append([(middle, plot_bottom - (plot_bottom - plot_top) * values[g][s] / top_value) for s in range(len(series))])
        if kind == "lines":
            for s in range(len(series)):
                points = [t[s] for t in tops]
                if broken[s]:
                    for p, q in zip(points, points[1:]):
                        dashed(draw, p, q, fill=30, width=2, dash=8, gap=5)
                else:
                    draw.line(points, fill=30, width=2)
                for g, (x, yy) in enumerate(points):
                    dot(draw, marks[s], x, yy, 5)
                    if numbers and s == 0:
                        draw.text((x, yy - 9), str(round(values[g][s])), font=label, fill=30, anchor="ms")
        draw.line((plot_left, plot_top - 4, plot_left, plot_bottom), fill=25, width=2)
        draw.line((plot_left, plot_bottom, plot_right, plot_bottom), fill=25, width=2)
        if not legend_top:
            longest = max(label.getlength(s) for s in series)
            lx, ly = plot_right - longest - 40, plot_top + 6
            draw.rectangle((lx - 10, ly - 12, plot_right - 2, ly + 20 * len(series) - 6), fill=255, outline=60)
            legend(draw, lx, ly, False)
        if note:
            draw.text((left, y + high + 10), note, font=f.eni, fill=40, anchor="ls")
    return Piece(high + (round(f.size * 1.2) if note else 8), paint)


def geometry(rng, f, wide):
    """A figure for 수학: a triangle with a foot of a perpendicular, a circle with chords, a parallelogram, a coordinate
    plane with a curve and a line; points named."""
    kind = rng.choice(("triangle", "circle", "quad", "plane"))
    high = rng.randint(190, 280)
    seed = rng.random()

    def name(draw, p, centre, text):
        dx, dy = p[0] - centre[0], p[1] - centre[1]
        length = max(math.hypot(dx, dy), 1.0)
        draw.text((p[0] + 17 * dx / length, p[1] + 17 * dy / length), text, font=f.en, fill=15, anchor="mm")

    def paint(draw, x0, x1, y):
        d = random.Random(seed)
        cx, cy = (x0 + x1) / 2 + d.uniform(-50, 50), y + high / 2
        span = min(high * 0.85, (x1 - x0) * 0.4)
        if kind == "triangle":
            a = (cx + d.uniform(-0.3, 0.3) * span, cy - span / 2)
            b, c = (cx - span * d.uniform(0.6, 0.9), cy + span / 2), (cx + span * d.uniform(0.6, 0.9), cy + span / 2)
            draw.polygon((a, b, c), outline=20, width=2)
            foot = (a[0], c[1])
            dashed(draw, a, foot, fill=30)
            draw.line((foot[0], foot[1] - 10, foot[0] + 10, foot[1] - 10, foot[0] + 10, foot[1]), fill=30, width=1)
            middle = ((a[0] + b[0] + c[0]) / 3, (a[1] + b[1] + c[1]) / 3)
            for p, text in ((a, "A"), (b, "B"), (c, "C")):
                name(draw, p, middle, text)
            draw.text((foot[0], foot[1] + 15), "H", font=f.en, fill=15, anchor="mm")
            draw.text(((b[0] + foot[0]) / 2, b[1] + 16), base.number(d), font=f.small, fill=20, anchor="mm")
            draw.arc((b[0] - 22, b[1] - 22, b[0] + 22, b[1] + 22), 300, 360, fill=30, width=1)
        elif kind == "circle":
            r = span / 2
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=20, width=2)
            angles = sorted(d.uniform(0, 2 * math.pi) for _ in range(3))
            points = [(cx + r * math.cos(t), cy + r * math.sin(t)) for t in angles]
            draw.polygon(points, outline=25, width=2)
            dashed(draw, (cx, cy), points[0], fill=40)
            draw.ellipse((cx - 3, cy - 3, cx + 3, cy + 3), fill=20)
            draw.text((cx + 10, cy + 12), "O", font=f.en, fill=15, anchor="mm")
            for p, text in zip(points, ("P", "Q", "R")):
                name(draw, p, (cx, cy), text)
        elif kind == "quad":
            lean = d.uniform(0.15, 0.4) * span
            a, b = (cx - span * 0.6 + lean, cy - span * 0.4), (cx + span * 0.6 + lean, cy - span * 0.4)
            c, e = (cx + span * 0.6 - lean, cy + span * 0.4), (cx - span * 0.6 - lean, cy + span * 0.4)
            draw.polygon((a, b, c, e), outline=20, width=2)
            dashed(draw, a, c, fill=40)
            dashed(draw, b, e, fill=40)
            for p, text in ((a, "A"), (b, "B"), (c, "C"), (e, "D")):
                name(draw, p, (cx, cy), text)
            draw.text((cx + 14, cy + 2), "M", font=f.en, fill=15, anchor="mm")
        else:
            ox, oy = cx - span * 0.35, cy + span * 0.3
            draw.line((cx - span * 0.7, oy, cx + span * 0.8, oy), fill=25, width=2)
            draw.line((ox, cy - span * 0.55, ox, cy + span * 0.5), fill=25, width=2)
            draw.polygon(((cx + span * 0.8, oy), (cx + span * 0.8 - 9, oy - 5), (cx + span * 0.8 - 9, oy + 5)), fill=25)
            draw.polygon(((ox, cy - span * 0.55), (ox - 5, cy - span * 0.55 + 9), (ox + 5, cy - span * 0.55 + 9)), fill=25)
            draw.text((cx + span * 0.8, oy + 14), "x", font=f.eni, fill=15, anchor="mm")
            draw.text((ox - 14, cy - span * 0.55), "y", font=f.eni, fill=15, anchor="mm")
            draw.text((ox - 12, oy + 12), "O", font=f.en, fill=15, anchor="mm")
            h, k, a = d.uniform(0.1, 0.5) * span, d.uniform(-0.2, 0.3) * span, d.uniform(0.006, 0.02)
            curve = [(ox + u, oy - (k + a * (u - h) ** 2 - span * 0.2)) for u in np.linspace(-span * 0.3, span * 1.0, 40)]
            curve = [(u, v) for u, v in curve if cy - span * 0.6 < v < cy + span * 0.55]
            if len(curve) > 2:
                draw.line(curve, fill=20, width=2)
                draw.text((curve[-1][0] + 8, curve[-1][1]), "y = f(x)", font=f.eni, fill=15, anchor="lm")
            draw.line((ox - span * 0.2, oy + span * 0.15, ox + span * 1.0, oy - span * 0.6), fill=30, width=2)
            for t, text in ((0.3, "P"), (0.75, "Q")):
                p = (ox - span * 0.2 + t * span * 1.2, oy + span * 0.15 - t * span * 0.75)
                draw.ellipse((p[0] - 3, p[1] - 3, p[0] + 3, p[1] + 3), fill=20)
                draw.text((p[0] - 12, p[1] - 12), text, font=f.en, fill=15, anchor="mm")
    return Piece(high + 12, paint)


def en_table(rng, f, wide):
    columns = rng.randint(2, 4)
    head = rng.sample(["Item", "Price", "Time", "Level", "Place", "Date", "Fee", "Prize", "Group"], columns)
    cells = [head] + [[rng.choice((f"${rng.randint(2, 60)}", f"{rng.randint(1, 12)}:00", rng.choice(EN_NOUN), rng.choice(EN_MONTH)[:3] + f" {rng.randint(1, 28)}"))
                       for _ in range(columns)] for _ in range(rng.randint(2, 4))]
    return cells


# ------------------------------------------------------------------------------------------------- 영어 영역 problems
EN_KINDS = (("blank", 14), ("title", 6), ("topic", 6), ("gist", 4), ("purpose", 4), ("claim", 3), ("meaning", 4), ("mood", 3), ("chart", 11),
            ("notice", 8), ("bio", 5), ("grammar", 6), ("vocab", 5), ("unrelated", 6), ("order", 7), ("insert", 6), ("summary", 5))


def pick(rng, weighted):
    total = sum(w for _, w in weighted)
    at = rng.uniform(0, total)
    for item, w in weighted:
        at -= w
        if at <= 0:
            return item
    return weighted[-1][0]


def three(rng):
    return " [3점]" if rng.random() < 0.3 else ""


def bio(rng):
    name = f"{rng.choice(EN_FIRST)} {rng.choice(EN_LAST)}"
    he, his = rng.choice((("he", "his"), ("she", "her")))
    year = rng.randint(1840, 1990)
    lines = [f"{name} was born in {year} in a small town near {rng.choice(EN_PLACE)}.",
             f"As a child, {he} spent most of {his} free time {rng.choice(('drawing animals', 'reading old maps', 'repairing radios', 'writing short poems', 'watching the stars'))}.",
             f"{he.capitalize()} studied {rng.choice(('biology', 'music', 'architecture', 'chemistry', 'history', 'design'))} and later worked as a {rng.choice(('teacher', 'journalist', 'engineer', 'photographer', 'nurse'))}.",
             f"In {year + rng.randint(20, 40)}, {he} {rng.choice(('opened a school for local children', 'published a book about daily life', 'won a national award', 'traveled across three continents'))}.",
             en_sentence(rng),
             f"{he.capitalize()} continued to {rng.choice(('teach', 'write', 'paint', 'study'))} until {his} death in {year + rng.randint(55, 80)}."]
    return name, lines


def story(rng, name):
    she, her = rng.choice((("he", "his"), ("she", "her")))
    lines = [f"{name} stood at the door, holding {rng.choice(('a small box', 'the letter', 'a paper bag', 'the old camera'))}.",
             f"{she.capitalize()} had practiced for weeks, but {her} hands were still shaking.",
             en_sentence(rng), en_sentence(rng),
             f"When the results finally appeared, {she} took a deep breath and smiled.",
             f"All the worries of the morning seemed to disappear at once."]
    return lines


def en_problem(rng, count, f, wide):
    kind = pick(rng, EN_KINDS)
    sentences = [en_sentence(rng) for _ in range(rng.randint(6, 8))]               # (some 9-15 lines in a column, as printed)
    paragraphs = 2 if rng.random() < 0.15 else 1
    body, choices_ = None, None
    if kind == "blank":
        pieces = [ask(count, "다음 빈칸에 들어갈 말로 가장 적절한 것을 고르시오." + three(rng), f, wide)]
        tokens, _ = tokens_of(rng, f, sentences, "blank", paragraphs)
        body, choices_ = en_body(rng, f, wide, tokens), rows_of([en_phrase(rng) for _ in range(5)], f, wide)
    elif kind in ("title", "topic", "gist", "claim"):
        text = {"title": "다음 글의 제목으로 가장 적절한 것은?", "topic": "다음 글의 주제로 가장 적절한 것은?", "gist": "다음 글의 요지로 가장 적절한 것은?",
                "claim": "다음 글에서 필자가 주장하는 바로 가장 적절한 것은?"}[kind]
        pieces = [ask(count, text + three(rng), f, wide)]
        tokens, _ = tokens_of(rng, f, sentences, None, paragraphs)
        if kind in ("title", "topic"):
            texts = [en_title(rng) if kind == "title" else en_topic(rng) for _ in range(5)]
            choices_ = rows_of(texts, f, wide)
        else:
            choices_ = rows_of([ko_line(rng) for _ in range(5)], f, wide, "ko")
        body = en_body(rng, f, wide, tokens)
    elif kind == "purpose":
        pieces = [ask(count, "다음 글의 목적으로 가장 적절한 것은?", f, wide)]
        who = f"{rng.choice(EN_FIRST)} {rng.choice(EN_LAST)}"
        tokens = said_tokens(f"Dear {rng.choice(('Members', 'Parents', 'Residents', 'Mr. ' + rng.choice(EN_LAST)))},") + [["\n", "en", False]]
        tokens += tokens_of(rng, f, sentences[:7], None)[0] + [["\n", "en", False]] + said_tokens("Sincerely,") + [["\n", "en", False]] + said_tokens(who)
        body = rich(tokens, f, wide, 0, 0, True, left=6)
        choices_ = rows_of([rng.choice(KO) + rng.choice(KO_PURPOSE) for _ in range(5)], f, wide, "ko")
    elif kind == "meaning":
        tokens, phrase = tokens_of(rng, f, sentences, "underline", paragraphs)
        pieces = [ask(count, "밑줄 친 {P}가 다음 글에서 의미하는 바로 가장 적절한 것은? [3점]", f, wide, phrase or "a quiet room")]
        body, choices_ = en_body(rng, f, wide, tokens), rows_of([en_phrase(rng) for _ in range(5)], f, wide)
    elif kind == "mood":
        name = rng.choice(EN_FIRST)
        pieces = [ask(count, f"다음 글에 드러난 {name}의 심경 변화로 가장 적절한 것은?", f, wide)]
        tokens, _ = tokens_of(rng, f, story(rng, name), None)
        body = en_body(rng, f, wide, tokens)
        choices_ = rows_of([f"{a} → {b}" for a, b in (rng.sample(EN_FEEL, 2) for _ in range(5))], f, wide)
    elif kind == "chart":
        pieces = [ask(count, "다음 도표의 내용과 일치하지 않는 것은?", f, wide), chart(rng, f, wide, True)]
        lines = [f"The above graph shows the {rng.choice(('percentage', 'share', 'number'))} of {rng.choice(EN_SUBJ)} who {rng.choice(('chose', 'used', 'preferred', 'joined'))} "
                 f"each {rng.choice(('activity', 'service', 'option', 'program'))} by {rng.choice(('age group', 'region', 'year'))}."]
        for _ in range(5):
            lines.append(rng.choice((f"In {rng.choice(('Group A', 'the 20s', '2020', 'the North', 'Week 3'))}, the percentage of {rng.choice(EN_NOUN)} was higher than that of {rng.choice(EN_NOUN)}.",
                                     f"The gap between the two groups was the largest in {rng.choice(('2018', 'Group C', 'the 40s', 'the East'))}.",
                                     f"The share of {rng.choice(EN_NOUN)} more than doubled from {rng.randint(2010, 2015)} to {rng.randint(2018, 2025)}.",
                                     f"Less than {rng.randint(10, 40)} percent of {rng.choice(EN_SUBJ)} chose {rng.choice(EN_NOUN)} in every group.",
                                     f"{rng.choice(EN_NOUN).capitalize()} ranked {rng.choice(('first', 'second', 'third', 'lowest'))} among all the options in each year.")))
        body = en_body(rng, f, wide, tokens_of(rng, f, lines, "sentences")[0])
    elif kind == "notice":
        event = f"{rng.choice(EN_PLACE)} {rng.choice(EN_EVENT)}"
        pieces = [ask(count, "{P}에 관한 다음 안내문의 내용과 일치하지 않는 것은?", f, wide, event)]
        month = rng.choice(EN_MONTH)
        tokens = said_tokens(en_sentence(rng)) + [["\n", "en", False]]
        for head, rest in (("When:", f"{month} {rng.randint(1, 20)} – {rng.randint(21, 28)}, {rng.randint(2025, 2027)}"), ("Where:", f"{rng.choice(EN_PLACE)} Community Center, Room {rng.randint(101, 320)}"),
                           ("Who:", f"Students aged {rng.randint(10, 13)} to {rng.randint(14, 18)}"), ("Fee:", f"${rng.randint(5, 40)} per person")):
            if rng.random() < 0.85:
                tokens += [[head, "enb", False]] + said_tokens(rest) + [["\n", "en", False]]
        if rng.random() < 0.7:
            tokens += [[rng.choice(("Activities", "Details", "Notes")), "enb", False], ["\n", "en", False]]
            for _ in range(rng.randint(2, 3)):
                clause = f"{rng.choice(EN_SUBJ)} {rng.choice(EN_VERB)} {rng.choice(EN_OBJ)}."
                tokens += [["•", "en", False]] + said_tokens(clause[0].upper() + clause[1:]) + [["\n", "en", False]]
        tokens += [["Registration", "enb", False], ["\n", "en", False], ["•", "en", False]] + said_tokens(f"Sign up online by {month} {rng.randint(1, 15)}.")
        pieces.append(boxed(tokens, f, wide, title=event, table=en_table(rng, f, wide) if rng.random() < 0.4 else None))
        choices_ = rows_of([ko_line(rng) for _ in range(5)], f, wide, "ko")
    elif kind == "bio":
        name, lines = bio(rng)
        pieces = [ask(count, "{P}에 관한 다음 글의 내용과 일치하지 않는 것은?", f, wide, name)]
        body = en_body(rng, f, wide, tokens_of(rng, f, lines, None)[0])
        choices_ = rows_of([ko_line(rng) for _ in range(5)], f, wide, "ko")
    elif kind in ("grammar", "vocab"):
        text = "다음 글의 밑줄 친 부분 중, 어법상 틀린 것은? [3점]" if kind == "grammar" else "다음 글의 밑줄 친 부분 중, 문맥상 낱말의 쓰임이 적절하지 않은 것은?"
        pieces = [ask(count, text, f, wide)]
        body = en_body(rng, f, wide, tokens_of(rng, f, sentences, "marks", paragraphs)[0])
    elif kind == "unrelated":
        pieces = [ask(count, "다음 글에서 전체 흐름과 관계 없는 문장은?", f, wide)]
        body = en_body(rng, f, wide, tokens_of(rng, f, sentences, "sentences")[0])
    elif kind == "order":
        pieces = [ask(count, "주어진 글 다음에 이어질 글의 순서로 가장 적절한 것을 고르시오." + three(rng), f, wide),
                  boxed(said_tokens(" ".join(en_sentence(rng) for _ in range(rng.randint(2, 3)))), f, wide)]
        tokens = []
        for n, letter in enumerate("ABC"):
            if n:
                tokens.append(["\n", "en", False])
            tokens += [[f"({letter})", "enb", False]] + said_tokens(" ".join(en_sentence(rng) for _ in range(rng.randint(2, 3))))
        body = rich(tokens, f, wide, 0, 0, True, left=6)
        orders = rng.sample(["(A) - (C) - (B)", "(B) - (A) - (C)", "(B) - (C) - (A)", "(C) - (A) - (B)", "(C) - (B) - (A)", "(A) - (B) - (C)"], 5)
        choices_ = base.choices(rng, f, wide, 5, rng.choice(("grid", "under")), picks=orders, latin=True)
    elif kind == "insert":
        pieces = [ask(count, "글의 흐름으로 보아, 주어진 문장이 들어가기에 가장 적절한 곳을 고르시오." + three(rng), f, wide),
                  boxed(said_tokens(en_sentence(rng)), f, wide)]
        body = en_body(rng, f, wide, tokens_of(rng, f, sentences, "insert")[0])
    else:                                                                   # summary
        pieces = [ask(count, "다음 글의 내용을 한 문장으로 요약하고자 한다. 빈칸 (A), (B)에 들어갈 말로 가장 적절한 것은?", f, wide)]
        body = en_body(rng, f, wide, tokens_of(rng, f, sentences, None, paragraphs)[0])
        words = said_tokens(en_sentence(rng)[:-1])
        cut = rng.randint(2, max(3, len(words) - 3))
        summary = (words[:cut] + [["(A)", "enb", False], [str(round(f.size * 5)), "blank", False]] + words[cut:]
                   + said_tokens("as a result of") + [["(B)", "enb", False], [str(round(f.size * 5)), "blank", False], [".", "en+", False]])
        pieces += [body, arrow(f), boxed(summary, f, wide), ab_choices(rng, f, wide)]
        return [("problem", pieces, 0)]
    if body is not None:
        pieces.append(body)
    if choices_ is not None:
        pieces.append(choices_)
    return [("problem", pieces, 0)]


def en_shared(rng, count, f, wide):
    """[41~42] / [43~45]: a long text several problems share (its own region) and the problems."""
    many = 2 if rng.random() < 0.65 else 3
    units = [("passage", [ask(0, f"[{count}~{count + many - 1}] 다음 글을 읽고, 물음에 답하시오.", f, wide)], 0)]
    if many == 2:
        tokens, _ = tokens_of(rng, f, [en_sentence(rng) for _ in range(rng.randint(7, 10))], "letters", rng.choice((1, 2, 2)))
        units[0][1].append(en_body(rng, f, wide, tokens))
        units.append(("problem", [ask(count, "윗글의 제목으로 가장 적절한 것은?", f, wide), rows_of([en_title(rng) for _ in range(5)], f, wide)], 0))
        units.append(("problem", [ask(count + 1, "밑줄 친 (a)~(e) 중에서 문맥상 낱말의 쓰임이 적절하지 않은 것은? [3점]", f, wide),
                                  base.choices(rng, f, wide, 5, "line", picks=[f"({c})" for c in "abcde"], latin=True)], 0))
        return units
    tokens = []
    for n, letter in enumerate("ABCD"):
        if n:
            tokens.append(["\n", "en", False])
        part, _ = tokens_of(rng, f, [en_sentence(rng) for _ in range(rng.randint(2, 3))], None)
        tokens += [[f"({letter})", "enb", False]] + part
    units[0][1].append(rich(tokens, f, wide, round(f.size * 1.1), 0, True, left=6))
    orders = rng.sample(["(B) - (D) - (C)", "(C) - (B) - (D)", "(C) - (D) - (B)", "(D) - (B) - (C)", "(D) - (C) - (B)"], 5)
    units.append(("problem", [ask(count, "주어진 글 (A)에 이어질 내용을 순서에 맞게 배열한 것으로 가장 적절한 것은?", f, wide),
                              base.choices(rng, f, wide, 5, "grid", picks=orders, latin=True)], 0))
    units.append(("problem", [ask(count + 1, "밑줄 친 (a)~(e) 중에서 가리키는 대상이 나머지 넷과 다른 것은?", f, wide),
                              base.choices(rng, f, wide, 5, "line", picks=[f"({c})" for c in "abcde"], latin=True)], 0))
    units.append(("problem", [ask(count + 2, "윗글에 관한 내용으로 적절하지 않은 것은?", f, wide), rows_of([ko_line(rng) for _ in range(5)], f, wide, "ko")], 0))
    return units


# ---------------------------------------------------------------------------------------- 국어 / 수학 / 탐구 problems
def unit(rng, subject, count, f, wide):
    """What comes next on the sheet: [(kind, pieces, paper left under it)]."""
    if subject == "en":
        return en_shared(rng, count, f, wide) if rng.random() < 0.14 else en_problem(rng, count, f, wide)
    chance = rng.random()
    if subject == "math" and chance < 0.5:
        text = (f"그림과 같이 {rng.choice(('삼각형 ABC', '원', '사각형 ABCD', '두 점 P, Q', '곡선 y = f(x)'))}에 대하여 {base.words(rng, False, 4, 8)[:-1]} 때, "
                f"{rng.choice(('선분 AB의 길이는?', '넓이는?', '∠ABC의 크기는?', 'k의 값은?', 'a + b의 값은?'))}" + rng.choice((" [3점]", " [4점]", "")))
        pieces = [ask(count, text, f, wide), geometry(rng, f, wide)]
        if rng.random() < 0.85:
            pieces.append(base.choices(rng, f, wide, 5, "line", picks=[base.number(rng) for _ in range(5)]))
        return [("problem", pieces, rng.randint(60, 300))]
    if subject in ("sci", "soc") and chance < 0.5:
        topic, other = rng.choice(KO), rng.choice(KO)
        shown = chart(rng, f, wide, False) if rng.random() < 0.7 else base.table(rng, f, wide)
        pieces = [ask(count, rng.choice(base.SHOW_ASKS).format(topic, other), f, wide), shown, ask(0, rng.choice(base.PICK_ASKS), f, wide),
                  base.frame(base.said(rng, f, wide, [f"{JAMO[n]}." for n in range(3)]), f, title="< 보  기 >"),
                  base.choices(rng, f, wide, 5, "line", picks=base.combos(rng, 5, 3))]
        return [("problem", pieces, 0)]
    if subject == "ko" and chance < 0.25:                                    # a framed text inside the problem
        pieces = [ask(count, f"<보기>를 참고하여 윗글을 이해한 내용으로 적절하지 않은 것은?{three(rng)}", f, wide),
                  base.frame(wrap(" ".join(base.words(rng, False, 8, 14) for _ in range(rng.randint(4, 8))), f.ko, wide - 70), f,
                             title="< 보  기 >" if rng.random() < 0.5 else None),
                  base.choices(rng, f, wide, 5, "under")]
        return [("problem", pieces, 0)]
    return base.suneung(rng, subject, count, f, wide)


# --------------------------------------------------------------------------------------------------- the sheet, flat
def page(rng, subject):
    """A 수능-like page laid flat: (the picture - gray, W x H -, [(left, top, right, bottom, kind) of each region])."""
    # print size as measured on the recording's sheets (line pitch against sheet width): 국어 dense, 영어 larger
    f = Faces(rng, rng.randint(*{"ko": (15, 19), "en": (18, 22), "math": (17, 21)}.get(subject, (16, 20))), subject == "en")
    picture = Image.new("L", (W, H), 255)
    draw = ImageDraw.Draw(picture)
    number = rng.randint(2, 12)
    left_side = number % 2 == 0
    title = font(rng.choice((KO_SERIF_BOLD, KO_SERIF_BOLD, base.HEAVY)), rng.randint(42, 54))
    more = {"math": ("", "", "(미적분)", "(기하)", "(확률과 통계)"), "sci": ("(물리학Ⅰ)", "(화학Ⅰ)", "(생명과학Ⅰ)", "(지구과학Ⅰ)"),
            "soc": ("(생활과 윤리)", "(한국지리)", "(사회·문화)", "(경제)"), "ko": ("", "", "", "(화법과 작문)", "(언어와 매체)")}.get(subject, ("",))
    at = rng.randint(92, 110)
    if rng.random() < 0.55:                                                  # a small line over the title (made up)
        draw.text((W / 2, at - 48), f"{rng.randint(2027, 2031)}학년도 {rng.randint(3, 11)}월 {rng.choice(('연합', '연습', '모의'))} 평가 문제지",
                  font=f.small, fill=40, anchor="mm")
    draw.text((W / 2, at), NAMES[subject] + " 영역" + rng.choice(more), font=title, fill=15, anchor="mm")
    corner = 96 if left_side else W - 96
    draw.text((corner, at), str(number), font=font(base.LATIN_HEAVY, rng.randint(48, 62)), fill=15, anchor="mm")
    if rng.random() < 0.25:
        other = W - 170 if left_side else 170
        draw.rectangle((other - 70, at - 22, other + 70, at + 22), outline=20, width=2)
        draw.text((other, at), f"제 {rng.randint(1, 4)} 교시", font=f.ko, fill=20, anchor="mm")
    rule = at + rng.randint(46, 60)
    draw.line((58, rule, W - 58, rule), fill=15, width=rng.randint(2, 4))
    if rng.random() < 0.4:
        draw.line((58, rule + 6, W - 58, rule + 6), fill=40, width=1)
    draw.line((W / 2, rule + 14, W / 2, H - 118), fill=70, width=2)
    draw.rectangle((W / 2 - 46, H - 100, W / 2 + 46, H - 62), outline=30, width=2)
    draw.text((W / 2, H - 81), f"{number}   {rng.choice((8, 12, 16, 20))}", font=f.small, fill=30, anchor="mm")
    if rng.random() < 0.4:
        draw.text((W - 70, H - 40), f"{rng.choice(KO)} {rng.choice(KO)} {rng.randint(10, 99)}", font=f.small, fill=90, anchor="rm")
    spans, top, bottom = ((62, 600), (640, 1178)), rule + 26, H - 124
    regions, count, waiting, fresh, first = [], rng.randint(18, 40) if subject == "en" else rng.randint(1, 40), [], False, 0
    between = round(f.size * 0.3)

    def height(pieces):
        return sum(piece.high for piece in pieces) + between * (len(pieces) - 1)

    for x0, x1 in spans:                    # (synth_sheet.sheet()'s placing; one change: a new unit too tall for a large
        y = top                             #  leftover of the column is drawn again, its number kept, up to 4 times)
        for _ in range(14):
            if not waiting:
                first, fresh = count, True
                waiting = unit(rng, subject, count, f, x1 - x0)
                count += sum(1 for kind, _, _ in waiting if kind == "problem")
            kind, pieces, room = waiting[0]
            high = height(pieces)
            if y + high > bottom and y > top and fresh and bottom - y > 0.3 * (bottom - top):
                for _ in range(4):
                    other = unit(rng, subject, first, f, x1 - x0)
                    if y + height(other[0][1]) <= bottom:
                        waiting, count = other, first + sum(1 for k, _, _ in other if k == "problem")
                        kind, pieces, room = waiting[0]
                        high = height(pieces)
                        break
            if y + high > bottom:
                if y == top:
                    waiting.pop(0)
                    continue
                break
            waiting.pop(0)
            fresh = False
            at = y
            for piece in pieces:
                piece.paint(draw, x0, x1, at)
                at += piece.high + between
            room = min(room, max(bottom - at, 0))
            regions.append((x0 - 12, y - 8, x1 + 12, at + room, kind))
            y = at + room + (round(f.size * rng.uniform(1.2, 3.2)) if not room else round(f.size * 0.8))
    return picture, regions


def paper(rng, nrng, flat, back):
    """The printed page as paper: toner level, the back showing through mirrored, uneven brightness, fibres, grain, a crease."""
    out = 255.0 - (255.0 - np.asarray(flat, np.float32)) * rng.uniform(0.86, 1.0)
    if back is not None:
        reverse = np.asarray(back.transpose(Image.FLIP_LEFT_RIGHT).filter(ImageFilter.GaussianBlur(rng.uniform(2.0, 3.5))), np.float32)
        reverse = np.roll(reverse, (rng.randint(-30, 30), rng.randint(-20, 20)), (0, 1))
        out -= (255.0 - reverse) * rng.uniform(0.015, 0.045)
    low = np.asarray(Image.fromarray(nrng.normal(0, 1, (5, 4)).astype(np.float32)).resize((W, H), Image.BICUBIC))
    out *= 1.0 + low * rng.uniform(0.006, 0.02)
    fibres = Image.new("L", (W, H), 0)
    pen = ImageDraw.Draw(fibres)
    for _ in range(rng.randint(300, 800)):
        x, y, angle, length, turn = rng.uniform(0, W), rng.uniform(0, H), rng.uniform(0, math.pi), rng.uniform(5, 24), rng.uniform(-0.5, 0.5)
        pen.line([(x + t * math.cos(angle + turn * t / length), y + t * math.sin(angle + turn * t / length)) for t in np.linspace(0, length, 5)],
                 fill=rng.randint(80, 255), width=1)
    out -= np.asarray(fibres.filter(ImageFilter.GaussianBlur(0.6)), np.float32) / 255.0 * rng.uniform(2.5, 7.0) * (out / 255.0)
    out += ndimage.gaussian_filter(nrng.standard_normal((H, W), dtype=np.float32), 0.75) * rng.uniform(2.5, 6.0)
    if rng.random() < 0.25:                                                 # a crease: one side a little in shade, a light edge
        angle = rng.uniform(0, math.pi)
        px, py, width = rng.uniform(0.2, 0.8) * W, rng.uniform(0.2, 0.8) * H, rng.uniform(8, 24)
        apart = (np.arange(W, dtype=np.float32)[None, :] - px) * math.sin(angle) - (np.arange(H, dtype=np.float32)[:, None] - py) * math.cos(angle)
        out += np.where(apart > 0, -rng.uniform(4, 11) * np.exp(-np.clip(apart, 0, None) / width),
                        rng.uniform(2, 6) * np.exp(np.clip(apart, None, 0) / (0.4 * width)))
    return np.clip(out, 0, 255)


# ----------------------------------------------------------------------------------------------- held, bent, lens
def bend(rng):
    """How the held sheet is bent (millimetres toward (-) / away from (+) the eye)."""
    def some(chance, low, high):
        return rng.uniform(low, high) if rng.random() < chance else 0.0
    return dict(bow=some(0.85, -18, 18), flop=some(0.55, -18, 26), flop_from=rng.uniform(-0.2, 0.5), droop=some(0.35, -12, 12),
                droop_from=rng.uniform(0.0, 0.6), twist=some(0.5, -8, 8), curl_l=some(0.45, -14, 10), curl_r=some(0.45, -14, 10),
                curl_s=rng.uniform(35, 70), wave=some(0.4, -2.5, 2.5), wave_f=rng.uniform(1.0, 3.0), wave_p=rng.uniform(0, 6.3))


def bent(b, X, Y):
    """The sheet's depth at (X, Y) mm from its middle (outside the sheet it carries on bounded)."""
    x, y = np.clip(X / (PW / 2), -1.15, 1.15), np.clip(Y / (PH / 2), -1.15, 1.15)
    z = b["bow"] * x * x + b["twist"] * x * y + b["wave"] * np.sin(math.pi * b["wave_f"] * y + b["wave_p"])
    z = z + b["flop"] * (np.clip(-y - b["flop_from"], 0, None) / (1 - b["flop_from"])) ** 2
    z = z + b["droop"] * (np.clip(y - b["droop_from"], 0, None) / (1 - b["droop_from"])) ** 2
    for side, c in ((-1, b["curl_l"]), (1, b["curl_r"])):
        if c:
            z = z + c * np.exp(-(((x - side) * PW / 2) ** 2 + ((y - 1) * PH / 2) ** 2) / (2 * b["curl_s"] ** 2))
    return z


class View:
    """Where the sheet is (turned, leaning, bent) and the lens: the map from the picture to the sheet and back."""

    def __init__(self, rng):
        self.b = bend(rng)
        self.turn, self.lean, self.yaw = rng.uniform(-12, 12), rng.uniform(4, 28), rng.uniform(-12, 12)
        self.across = ACROSS[0] + (ACROSS[1] - ACROSS[0]) * rng.random() ** 1.8   # (mostly the farther of the near views, as recorded)
        self.far = FOCAL * PW / self.across
        self.look = (rng.uniform(-0.3, 0.3) * PW, rng.uniform(-0.38, 0.3) * PH)
        self.at = (rng.uniform(0.36, 0.64) * SW, rng.uniform(0.36, 0.68) * SH)
        self.k1, self.k2 = rng.uniform(0.05, 0.15), rng.uniform(0.0, 0.04)
        self.place()

    def place(self):
        t, l, w = (math.radians(a) for a in (self.turn, self.lean, self.yaw))
        rz = np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])
        rx = np.array([[1, 0, 0], [0, math.cos(l), math.sin(l)], [0, -math.sin(l), math.cos(l)]])       # (the top goes away)
        ry = np.array([[math.cos(w), 0, math.sin(w)], [0, 1, 0], [-math.sin(w), 0, math.cos(w)]])
        self.R = rz @ rx @ ry
        self.T = np.array([(self.at[0] - CX) / FOCAL * self.far, (self.at[1] - CY) / FOCAL * self.far, self.far])
        self.z0 = float(bent(self.b, np.float64(self.look[0]), np.float64(self.look[1])))

    def safe(self):
        """True if all of the sheet stays well in front of the eye (else it leans, turns and bends less)."""
        for _ in range(12):
            X, Y = np.meshgrid(np.linspace(-PW / 2, PW / 2, 9), np.linspace(-PH / 2, PH / 2, 9))
            if self.camera(X, Y)[2].min() > 0.5 * self.far:
                return True
            self.lean, self.yaw = self.lean * 0.8, self.yaw * 0.8
            self.b = {k: (v * 0.8 if k in ("bow", "flop", "droop", "twist", "curl_l", "curl_r") else v) for k, v in self.b.items()}
            self.place()
        return False

    def camera(self, X, Y):
        local = (X - self.look[0], Y - self.look[1], bent(self.b, X, Y) - self.z0)
        return [self.R[i, 0] * local[0] + self.R[i, 1] * local[1] + self.R[i, 2] * local[2] + self.T[i] for i in range(3)]

    def forward(self, X, Y):
        """Sheet (mm) -> picture pixels, through the lens."""
        P = self.camera(X, Y)
        dx, dy = FOCAL * P[0] / P[2], FOCAL * P[1] / P[2]
        ru = np.hypot(dx, dy) / R0
        rd = ru.copy()
        for _ in range(8):                                                  # (undistorted radius -> distorted: Newton)
            rd -= (rd * (1 + self.k1 * rd ** 2 + self.k2 * rd ** 4) - ru) / (1 + 3 * self.k1 * rd ** 2 + 5 * self.k2 * rd ** 4)
        scale = np.where(ru > 1e-9, rd / np.maximum(ru, 1e-9), 1.0)
        return CX + dx * scale, CY + dy * scale

    def inverse(self, qx, qy):
        """Picture pixels -> (sheet u, v in its pixels; X, Y mm; undistorted pixels px, py; ray ok)."""
        dx, dy = qx - CX, qy - CY
        r2 = (dx * dx + dy * dy) / (R0 * R0)
        s = 1 + self.k1 * r2 + self.k2 * r2 * r2
        px, py = CX + dx * s, CY + dy * s
        ray = ((px - CX) / FOCAL, (py - CY) / FOCAL, np.ones_like(px))
        a = [self.R[0, i] * ray[0] + self.R[1, i] * ray[1] + self.R[2, i] * ray[2] for i in range(3)]       # R^T ray
        b = self.R.T @ self.T
        ok = a[2] > 0.05
        az = np.where(ok, a[2], 1.0)
        z = np.zeros_like(px)
        for _ in range(10):                                                 # (the plane first, then the bent sheet)
            t = (z + b[2]) / az
            X, Y = t * a[0] - b[0] + self.look[0], t * a[1] - b[1] + self.look[1]
            z = bent(self.b, X, Y) - self.z0
        u, v = (X / PW + 0.5) * W, (Y / PH + 0.5) * H
        return u, v, X, Y, px, py, ok


def grid(step):
    return np.meshgrid(np.arange(0, SW + step, step, dtype=np.float64), np.arange(0, SH + step, step, dtype=np.float64))


def filled(coarse):
    """Values every STEP pixels -> every pixel (bilinear)."""
    rows, columns = coarse.shape[0] - 1, coarse.shape[1] - 1
    w = (np.arange(STEP, dtype=np.float32) / STEP)
    wy, wx = w[None, :, None, None], w[None, None, None, :]
    c = coarse.astype(np.float32)
    a, b, d, e = c[:-1, :-1][:, None, :, None], c[:-1, 1:][:, None, :, None], c[1:, :-1][:, None, :, None], c[1:, 1:][:, None, :, None]
    out = a * (1 - wy) * (1 - wx) + b * (1 - wy) * wx + d * wy * (1 - wx) + e * wy * wx
    return out.reshape(rows * STEP, columns * STEP)[:SH, :SW]


# ------------------------------------------------------------------------------------------------- what is behind
def behind(rng, view):
    """The desk as in the recording: a light desk, a yellow mat with cartoon shapes, a keyboard along the top, a dark
    mouse at the right, a pen, sometimes a phone or a monitor - drawn shapes, turned a little, through the same lens as
    the sheet, a little out of focus. (SH, SW, 3)."""
    pad = 300
    wide, high = SW + 2 * pad, SH + 2 * pad
    ox, oy = pad, pad                                                       # (where the picture's corner is, unturned)
    mouse_at = None
    picture = Image.new("RGB", (wide, high), rng.choice(((226, 220, 204), (214, 212, 206), (208, 188, 152), (232, 228, 216), (198, 198, 194))))
    draw = ImageDraw.Draw(picture)
    outline = rng.choice(((74, 48, 36), (64, 52, 62), (92, 62, 42)))
    if rng.random() < 0.85:
        mat = rng.choice(((246, 222, 150), (240, 212, 128), (248, 232, 172), (238, 206, 140), (228, 200, 154)))
        box = (ox + rng.randint(-400, 150), oy + rng.randint(-250, 380), ox + SW + rng.randint(-150, 400), high + 100)
        draw.rounded_rectangle(box, radius=70, fill=mat, outline=tuple(max(c - 40, 0) for c in mat), width=5)
        for _ in range(rng.randint(1, 3)):                                  # a yellow body, an orange cheek, a purple face
            cx, cy, s = rng.uniform(box[0], box[2]), rng.uniform(box[1] + 150, oy + SH + 200), rng.uniform(170, 420)
            draw.ellipse((cx - s, cy - 0.9 * s, cx + s, cy + 0.9 * s), fill=rng.choice(((248, 194, 70), (250, 206, 92))), outline=outline, width=9)
            r = s * rng.uniform(0.28, 0.5)
            ax, ay = cx + rng.uniform(-0.5, 0.5) * s, cy + rng.uniform(-0.5, 0.2) * s
            draw.ellipse((ax - r, ay - r, ax + r, ay + r), fill=rng.choice(((242, 138, 50), (238, 120, 60))))
            if rng.random() < 0.8:
                bx, by, bw, bh = cx + rng.uniform(-0.4, 0.4) * s, cy + rng.uniform(0.0, 0.6) * s, s * rng.uniform(0.5, 0.8), s * rng.uniform(0.38, 0.6)
                draw.ellipse((bx - bw, by - bh, bx + bw, by + bh), fill=rng.choice(((104, 76, 100), (120, 90, 120))), outline=outline, width=8)
                eye = max(bw * 0.07, 5)
                for side in (-0.35, 0.35):
                    draw.ellipse((bx + side * bw - eye, by - 0.15 * bh - eye, bx + side * bw + eye, by - 0.15 * bh + eye), fill=(22, 16, 22))
                draw.arc((bx - 0.15 * bw, by, bx + 0.15 * bw, by + 0.25 * bh), 20, 160, fill=(22, 16, 22), width=4)
        for _ in range(rng.randint(0, 3)):                                  # small creatures with ears
            x, y, s = ox + rng.uniform(-100, SW + 100), oy + rng.uniform(0, SH), rng.uniform(40, 90)
            fur = rng.choice(((150, 118, 140), (172, 150, 162), (122, 100, 132)))
            for side in (-1, 1):
                draw.ellipse((x + side * s * 0.5 - s * 0.3, y - s * 1.5, x + side * s * 0.5 + s * 0.3, y - s * 0.4), fill=fur, outline=outline, width=4)
            draw.ellipse((x - s, y - s * 0.8, x + s, y + s * 0.8), fill=fur, outline=outline, width=5)
            for side in (-0.35, 0.35):
                draw.ellipse((x + side * s - 4, y - 6, x + side * s + 4, y + 2), fill=(22, 16, 22))
    if rng.random() < 0.14:                                                 # a monitor's foot and lit screen far off
        top = oy + rng.randint(-200, 120)
        draw.rectangle((0, 0, wide, top), fill=(40, 42, 48))
        draw.rectangle((ox + rng.randint(-200, 400), 0, ox + rng.randint(900, 1800), top - 30), fill=rng.choice(((214, 222, 230), (190, 205, 220), (230, 230, 226))))
    if rng.random() < 0.7:                                                  # a dark mouse at the right: its cable first (under the keyboard)
        mouse_at = (ox + SW * rng.uniform(0.8, 1.0), oy + rng.uniform(250, 800), rng.uniform(95, 140), rng.uniform(150, 200))
        cx, cy, w, h = mouse_at
        draw.line([(cx + 30 * math.sin(t / 50.0), cy - h - t) for t in range(0, 1100, 30)], fill=(20, 20, 24), width=6)
    if rng.random() < 0.75:                                                 # a keyboard along the top
        bottom = oy + rng.randint(40, 330)
        left, right = ox + rng.randint(-350, 350), ox + SW + rng.randint(-350, 350)
        key, gap = rng.uniform(64, 98), rng.uniform(6, 12)
        count_rows = int(bottom / (key + gap)) + 1
        draw.rounded_rectangle((left, bottom - count_rows * (key + gap) - 40, right, bottom), radius=36, fill=rng.choice(((26, 26, 32), (36, 38, 48))))
        light = rng.choice(((80, 220, 236), (255, 150, 60), (255, 80, 80), (130, 150, 255), None))
        if light:
            draw.line((left + 30, bottom - 5, right - 30, bottom - 5), fill=light, width=5)
        colours = ((234, 234, 228),) * 6 + ((44, 44, 54),) * 3 + ((112, 114, 184),) * 2
        letters = "QWERTYUIOPASDFGHJKLZXCVBNM"
        face = font(base.SANS, int(key * 0.24))
        for r in range(count_rows):
            y1 = bottom - 18 - r * (key + gap)
            x = left + 24 + (r % 3) * key * 0.28
            while x < right - 30:
                size = key * rng.choice((1, 1, 1, 1, 1, 1.25, 1.5, 2.0, 2.25))
                colour = rng.choice(colours)
                x2 = min(x + size, right - 24)
                if x2 - x < key * 0.5:
                    break
                draw.rounded_rectangle((x, y1 - key, x2, y1), radius=key * 0.14, fill=tuple(int(c * 0.78) for c in colour))
                draw.rounded_rectangle((x + key * 0.07, y1 - key + key * 0.05, x2 - key * 0.07, y1 - key * 0.2), radius=key * 0.12, fill=colour)
                if rng.random() < 0.55:
                    draw.text((x + key * 0.2, y1 - key * 0.8), rng.choice(letters), font=face, fill=(40, 40, 46) if sum(colour) > 400 else (226, 226, 230))
                if light and rng.random() < 0.3:
                    draw.ellipse((x - gap / 2 - 3, y1 + gap / 2 - 3, x - gap / 2 + 3, y1 + gap / 2 + 3), fill=light)
                x = x2 + gap
    if mouse_at:
        cx, cy, w, h = mouse_at
        draw.ellipse((cx - w, cy - h, cx + w, cy + h), fill=(22, 22, 26))
        draw.ellipse((cx - 0.75 * w, cy - 0.92 * h, cx + 0.15 * w, cy - 0.05 * h), fill=(46, 46, 52))
        draw.line((cx, cy - 0.95 * h, cx, cy - 0.45 * h), fill=(10, 10, 12), width=4)
    for _ in range(rng.choice((0, 1, 1, 1, 2))):                             # a pen (pink, as recorded, or another colour)
        x, y = ox + rng.uniform(20, 420) if rng.random() < 0.7 else ox + rng.uniform(1100, 1500), oy + rng.uniform(150, 850)
        angle, length, thick = math.radians(rng.uniform(55, 125)), rng.uniform(380, 640), rng.uniform(20, 32)
        colour = rng.choice(((236, 180, 170), (240, 198, 190), (92, 140, 210), (246, 246, 240), (40, 40, 44)))
        ux, uy, nx, ny = math.cos(angle), math.sin(angle), -math.sin(angle), math.cos(angle)
        corners = [(x + nx * thick / 2, y + ny * thick / 2), (x + ux * length + nx * thick / 2, y + uy * length + ny * thick / 2),
                   (x + ux * length - nx * thick / 2, y + uy * length - ny * thick / 2), (x - nx * thick / 2, y - ny * thick / 2)]
        draw.polygon(corners, fill=colour, outline=tuple(int(c * 0.75) for c in colour))
        draw.ellipse((x - thick / 2, y - thick / 2, x + thick / 2, y + thick / 2), fill=colour)
        draw.line((x + nx * thick * 0.2, y + ny * thick * 0.2, x + ux * length * 0.9 + nx * thick * 0.2, y + uy * length * 0.9 + ny * thick * 0.2),
                  fill=tuple(min(255, int(c * 1.08) + 10) for c in colour), width=max(2, int(thick * 0.18)))
        tip = (x + ux * (length + 34), y + uy * (length + 34))
        draw.polygon(((x + ux * length + nx * thick / 2, y + uy * length + ny * thick / 2), tip,
                      (x + ux * length - nx * thick / 2, y + uy * length - ny * thick / 2)), fill=tuple(int(c * 0.7) for c in colour))
    if rng.random() < 0.25:                                                 # a phone lying face up
        x, y, angle = ox + rng.uniform(-120, 260), oy + rng.uniform(200, 900), math.radians(rng.uniform(-30, 30))
        corners = [(x + a * math.cos(angle) - b * math.sin(angle), y + a * math.sin(angle) + b * math.cos(angle)) for a, b in ((-90, -180), (90, -180), (90, 180), (-90, 180))]
        inner = [(x + 0.9 * (cx_ - x), y + 0.93 * (cy_ - y)) for cx_, cy_ in corners]
        draw.polygon(corners, fill=(30, 30, 34))
        draw.polygon(inner, fill=rng.choice(((16, 16, 20), (40, 60, 120), (24, 24, 30))))
    # into the picture through the lens, turned a little: one mesh of 32-pixel cells (picture -> desk drawing)
    angle = math.radians(rng.uniform(-10, 10))
    xs, ys = np.arange(0, SW + 32, 32, dtype=np.float64), np.arange(0, SH + 32, 32, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys)
    dx, dy = gx - CX, gy - CY
    r2 = (dx * dx + dy * dy) / (R0 * R0)
    s = 1 + view.k1 * r2 + view.k2 * r2 * r2
    sx = math.cos(angle) * dx * s - math.sin(angle) * dy * s + wide / 2
    sy = math.sin(angle) * dx * s + math.cos(angle) * dy * s + high / 2
    mesh = [((int(xs[j]), int(ys[i]), int(xs[j + 1]), int(ys[i + 1])),
             (sx[i, j], sy[i, j], sx[i + 1, j], sy[i + 1, j], sx[i + 1, j + 1], sy[i + 1, j + 1], sx[i, j + 1], sy[i, j + 1]))
            for i in range(len(ys) - 1) for j in range(len(xs) - 1)]
    picture = picture.transform(SCENE, Image.MESH, mesh, Image.BILINEAR).filter(ImageFilter.GaussianBlur(rng.uniform(0.8, 2.6)))
    out = np.asarray(picture, np.float32)
    ys, xs = np.linspace(0, 1, out.shape[0], dtype=np.float32)[:, None], np.linspace(0, 1, out.shape[1], dtype=np.float32)[None, :]
    a = rng.uniform(0, 2 * math.pi)
    return out * (0.92 + 0.14 * (math.cos(a) * (xs - 0.5) + math.sin(a) * (ys - 0.5)))[..., None]


# ----------------------------------------------------------------------------------------------------- the camera
def streak(length, angle):
    """A short straight motion streak (the head moving a little during the exposure)."""
    size = int(math.ceil(length)) // 2 * 2 + 3
    kernel = np.zeros((size, size), np.float32)
    middle = size // 2
    for t in np.linspace(-length / 2, length / 2, int(length * 6) + 1):
        x, y = middle + t * math.cos(angle), middle + t * math.sin(angle)
        x0, y0 = int(math.floor(x)), int(math.floor(y))
        fx, fy = x - x0, y - y0
        kernel[y0, x0] += (1 - fx) * (1 - fy)
        kernel[y0, x0 + 1] += fx * (1 - fy)
        kernel[y0 + 1, x0] += (1 - fx) * fy
        kernel[y0 + 1, x0 + 1] += fx * fy
    return kernel / kernel.sum()


def camera(rng, nrng, picture, shake):
    """Vignetting, defocus, a motion streak (only if shake), overexposed white, fewer real pixels, noise, the video's JPEG."""
    r2 = ((np.arange(SW, dtype=np.float32)[None, :] - CX) ** 2 + (np.arange(SH, dtype=np.float32)[:, None] - CY) ** 2) / (R0 * R0)
    picture = picture * (1 - rng.uniform(0.08, 0.3) * r2)[..., None]
    soft = rng.uniform(0.0, 1.2)
    if soft > 0.2:
        picture = ndimage.gaussian_filter(picture, (soft, soft, 0))
    if shake:
        kernel = streak(shake, rng.uniform(0, math.pi))
        picture = np.stack([ndimage.convolve(picture[..., c], kernel, mode="nearest") for c in range(3)], -1)
    # paper on the recording: gray 205-217 at the middle of the picture; here 195-250, a little overexposed at times
    picture = picture * np.array([rng.uniform(0.95, 1.02) for _ in range(3)], np.float32) * rng.uniform(0.96, 1.12)
    knee = rng.uniform(205, 232)                                            # (white paper runs into the top, softly)
    picture = np.where(picture > knee, knee + (255 - knee) * np.tanh((picture - knee) / (255 - knee)), picture)
    picture = 255 - rng.uniform(0.86, 1.0) * (255 - picture)                # (the darkest lifted a little)
    fine = rng.uniform(0.72, 1.0)
    if fine < 0.97:
        small = Image.fromarray(np.clip(picture, 0, 255).astype(np.uint8)).resize((int(SW * fine), int(SH * fine)), Image.BILINEAR)
        picture = np.asarray(small.resize(SCENE, Image.BILINEAR), np.float32)
    shot = rng.uniform(0.08, 0.2)
    grain = nrng.standard_normal(picture.shape[:2], dtype=np.float32)[..., None] * (rng.uniform(0.8, 2.0) + shot * np.sqrt(np.maximum(picture, 0)))
    picture = picture + grain + nrng.standard_normal(picture.shape, dtype=np.float32) * rng.uniform(0.5, 1.5)
    packed = io.BytesIO()
    Image.fromarray(np.clip(picture, 0, 255).astype(np.uint8)).save(packed, "JPEG", quality=rng.randint(40, 85))
    return Image.open(io.BytesIO(packed.getvalue())).convert("RGB"), soft


# --------------------------------------------------------------------------------------------------------- a sample
def scene(rng, subject=None, style=None, shake=None):
    """One sample: (the picture - RGB, SCENE -, its labels - 0 nothing, SHEET the sheet, 1.. a region -, what it is)."""
    subject = subject or pick(rng, SUBJECTS)
    style = style or ("licence" if rng.random() < 0.1 else "suneung")
    flat, boxes = page(rng, subject) if style == "suneung" else base.sheet(rng, subject, "licence")
    back = page(random.Random(rng.random()), pick(rng, SUBJECTS))[0] if rng.random() < 0.75 else None
    nrng = np.random.default_rng(rng.randint(0, 2 ** 31 - 1))
    numbered = Image.new("L", (W, H), 0)
    marks = ImageDraw.Draw(numbered)
    for n, box in enumerate(boxes, 1):
        marks.rectangle(box[:4], fill=n)
    gray = paper(rng, nrng, flat, back)

    qx, qy = grid(16)
    for _ in range(60):                                                     # (a view where the sheet takes too little: another)
        view = View(rng)
        if not view.safe():
            continue
        u, v, *_ = view.inverse(qx, qy)
        if ((u >= 0) & (u < W) & (v >= 0) & (v < H)).mean() >= FILLS:
            break
    qx, qy = grid(STEP)
    u, v, X, Y, px, py, ok = view.inverse(qx, qy)
    u, v = np.where(ok, u, -1e4), np.where(ok, v, -1e4)
    # light on the bent sheet: its normal against a light above and behind the eye
    e = 0.5
    gx, gy = (bent(view.b, X + e, Y) - bent(view.b, X - e, Y)) / (2 * e), (bent(view.b, X, Y + e) - bent(view.b, X, Y - e)) / (2 * e)
    normal = [-gx, -gy, -np.ones_like(gx)]
    normal = [view.R[i, 0] * normal[0] + view.R[i, 1] * normal[1] + view.R[i, 2] * normal[2] for i in range(3)]
    size = np.sqrt(normal[0] ** 2 + normal[1] ** 2 + normal[2] ** 2)
    lamp = np.array([rng.uniform(-0.5, 0.5), rng.uniform(-0.8, -0.2), -1.0])
    lamp /= np.linalg.norm(lamp)
    facing = np.clip((normal[0] * lamp[0] + normal[1] * lamp[1] + normal[2] * lamp[2]) / size, 0, 1)
    shade = 1 - rng.uniform(0.5, 1.0) * (1 - facing / max(float(facing[ok].max()) if ok.any() else 1.0, 1e-3))
    u, v, shade = filled(u), filled(v), filled(shade)

    scale = W / view.across                                                 # (sheet pixels per picture pixel, about)
    if scale > 1.05:
        gray = ndimage.gaussian_filter(gray, 0.42 * scale)
    sheet = ndimage.map_coordinates(gray, [v, u], order=1, mode="nearest").astype(np.float32)
    region = ndimage.map_coordinates(np.asarray(numbered), [v, u], order=0, mode="constant", cval=0)
    inside = np.minimum(np.minimum(u, W - u), np.minimum(v, H - v))
    top = np.clip(inside / max(scale, 0.5) + 0.5, 0, 1)                     # (soft edge, one picture pixel)

    under, stack = np.zeros_like(top), 0
    if rng.random() < 0.5:                                                  # sheets under it, showing at its edges
        for _ in range(rng.choice((1, 1, 2))):
            stack += 1
            du, dv, turn = rng.uniform(-14, 14), rng.uniform(4, 26) * stack, math.radians(rng.uniform(-0.8, 0.8))
            uu = (u - W / 2) * math.cos(turn) - (v - H / 2) * math.sin(turn) + W / 2 - du
            vv = (u - W / 2) * math.sin(turn) + (v - H / 2) * math.cos(turn) + H / 2 - dv
            under = np.maximum(under, np.clip(np.minimum(np.minimum(uu, W - uu), np.minimum(vv, H - vv)) / max(scale, 0.5) + 0.5, 0, 1))
    under = under * (1 - top)
    edge = np.exp(-np.clip(-inside, 0, None) / 5.0)                         # (in shade just beside the upper sheet)

    white = np.array([rng.uniform(226, 248)] * 3, np.float32) * np.array(rng.choice(((1, 1, 1), (1, 0.99, 0.965), (0.97, 0.99, 1.0), (1, 0.985, 0.97), (0.975, 0.98, 0.99))), np.float32)
    lit = rng.uniform(0.88, 1.0)                                            # (overall level, and a gradient across)
    way = rng.uniform(0, 2 * math.pi)
    gradient = (lit + rng.uniform(0.04, 0.12) * (math.cos(way) * (np.arange(SW, dtype=np.float32)[None, :] / SW - 0.5)
                                              + math.sin(way) * (np.arange(SH, dtype=np.float32)[:, None] / SH - 0.5)))[..., None]
    page_rgb = (sheet / 255.0)[..., None] * white * shade[..., None]
    under_rgb = white * rng.uniform(0.9, 0.97) * (1 - 0.18 * edge)[..., None]

    back_rgb = behind(rng, view)
    cover = np.maximum(top, under)
    small = cover[::8, ::8]
    shadow = ndimage.gaussian_filter(ndimage.shift(small, (rng.uniform(2, 9), rng.uniform(-6, 6)), order=1, mode="constant"), rng.uniform(3, 8))
    shadow = np.asarray(Image.fromarray(shadow.astype(np.float32)).resize(SCENE, Image.BILINEAR))
    back_rgb = back_rgb * (1 - rng.uniform(0.05, 0.3) * shadow)[..., None]
    picture = back_rgb * (1 - under)[..., None] + under_rgb * under[..., None]
    picture = (picture * (1 - top)[..., None] + page_rgb * top[..., None]) * gradient

    shake = rng.uniform(2, 8) if (rng.random() < SHAKE if shake is None else shake) else 0.0
    picture, soft = camera(rng, nrng, picture, shake)

    labels = np.where(top > 0.5, np.where(region > 0, region, SHEET), np.where(under > 0.5, SHEET, 0)).astype(np.uint8)
    fills = float((top > 0.5).mean())
    # how much of each region is in the picture: the area of its 8-pixel cells through the same map (lens included),
    # in the picture against all of it (as synth_sheet's three-times canvas)
    corner_u, corner_v = np.meshgrid(np.arange(0, W + 1, 8, dtype=np.float64), np.arange(0, H + 1, 8, dtype=np.float64))
    ex, ey = view.forward((corner_u / W - 0.5) * PW, (corner_v / H - 0.5) * PH)
    area = 0.5 * np.abs((ex[1:, 1:] - ex[:-1, :-1]) * (ey[1:, :-1] - ey[:-1, 1:]) - (ey[1:, 1:] - ey[:-1, :-1]) * (ex[1:, :-1] - ex[:-1, 1:]))
    centre_u, centre_v = corner_u[:-1, :-1] + 4, np.minimum(corner_v[:-1, :-1] + 4, H - 1)
    fx, fy = view.forward((centre_u / W - 0.5) * PW, (centre_v / H - 0.5) * PH)
    seen_in = (fx >= 0) & (fx < SW) & (fy >= 0) & (fy < SH)
    cells = np.asarray(numbered)[centre_v.astype(int), centre_u.astype(int)]
    whole = np.bincount(cells.ravel(), weights=area.ravel(), minlength=256)
    shown = np.bincount(cells.ravel(), weights=(area * seen_in).ravel(), minlength=256)
    pixels = np.bincount(labels.ravel(), minlength=256)
    told = [dict(id=n, kind=box[4], seen=round(min(float(shown[n]) / max(float(whole[n]), 1.0), 1.0), 3), pixels=int(pixels[n]))
            for n, box in enumerate(boxes, 1) if pixels[n]]
    depth = np.abs(bent(view.b, (corner_u[::4, ::4] / W - 0.5) * PW, (corner_v[::4, ::4] / H - 0.5) * PH) - view.z0)
    return picture, labels, dict(subject=subject, style=style, turned=round(view.turn, 1), lean=round(view.lean, 1), yaw=round(view.yaw, 1),
                                 across=round(view.across), fills=round(fills, 2), lens=round(view.k1, 3), stack=stack, soft=round(soft, 2),
                                 shake=round(shake, 1), bend=round(float(depth.max()), 1), back=back is not None, regions=told)


# ------------------------------------------------------------------------------------------------------- for looking
def overlay(picture, labels, what):
    marked = np.asarray(picture, np.float32).copy()
    for region in what["regions"]:
        mask = labels == region["id"]
        tint = np.array(TINTS[(region["id"] - 1) % len(TINTS)], np.float32)
        share = 0.4 if region["kind"] == "problem" else 0.22
        marked[mask] = (1 - share) * marked[mask] + share * tint
        marked[base.edge(mask, 2)] = tint
    marked[base.edge(labels > 0, 1)] = 255
    return Image.fromarray(marked.astype(np.uint8))


def note_of(n, what):
    kinds = [r["kind"] for r in what["regions"]]
    return (f"{n}. {NAMES[what['subject']]} {'수능형' if what['style'] == 'suneung' else '자격시험형'} · 문제 {kinds.count('problem')}"
            + (f" + 지문 {kinds.count('passage')}" if "passage" in kinds else "") + f" · 기울기 {what['turned']}° · 휨 {what['bend']}mm"
            + (f" · 흔들림 {what['shake']}px" if what["shake"] else "") + f" · 흐림 {what['soft']}")


def preview(folder, count):
    os.makedirs(folder, exist_ok=True)
    plan = (("en", "suneung", None), ("ko", "suneung", None), ("en", "suneung", None), ("math", "suneung", None), ("en", "suneung", True),
            ("sci", "suneung", None), ("en", "suneung", None), ("soc", "licence", None))
    tiles, took = [], []
    for n in range(count):
        subject, style, shake = plan[n % len(plan)]
        start = time.time()
        picture, labels, what = scene(random.Random(20261207 + n), subject, style, shake)
        took.append(time.time() - start)
        marked = overlay(picture, labels, what)
        picture.save(os.path.join(folder, f"sample_{n + 1}.jpg"), quality=95)
        marked.save(os.path.join(folder, f"sample_{n + 1}_mask.jpg"), quality=92)
        tiles.append((picture, marked, note_of(n + 1, what)))
        print(n + 1, {k: v for k, v in what.items() if k != "regions"}, "regions", len(what["regions"]), f"{took[-1]:.2f} s")
    tile, columns = (480, 360), 2
    rows = (len(tiles) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * (2 * tile[0] + 30), rows * (tile[1] + 34)), (248, 244, 238))
    draw = ImageDraw.Draw(sheet)
    caption = font(base.SANS, 17)
    for k, (picture, marked, note) in enumerate(tiles):
        x, y = (k % columns) * (2 * tile[0] + 30), (k // columns) * (tile[1] + 34)
        sheet.paste(picture.resize(tile, Image.LANCZOS), (x, y))
        sheet.paste(marked.resize(tile, Image.LANCZOS), (x + tile[0] + 4, y))
        draw.text((x + 4, y + tile[1] + 6), note, font=caption, fill=(60, 50, 40))
    sheet.save(os.path.join(folder, "contact.jpg"), quality=90)
    print(os.path.join(folder, "contact.jpg"), f"{sum(took) / len(took):.2f} s a sample")


def one(job):
    folder, n, seed = job
    rng = random.Random(seed * 1000003 + n)
    picture, labels, what = scene(rng)
    picture.save(os.path.join(folder, "images", f"{n:05d}.jpg"), quality=95)
    Image.fromarray(labels).save(os.path.join(folder, "masks", f"{n:05d}.png"))
    return dict(n=n, **what)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "make":
        import multiprocessing
        folder, count, seed = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
        for part in ("images", "masks"):
            os.makedirs(os.path.join(folder, part), exist_ok=True)
        start = time.time()
        with multiprocessing.Pool(int(sys.argv[5]) if len(sys.argv) > 5 else 8) as pool:
            index = sorted(pool.imap_unordered(one, [(folder, n, seed) for n in range(count)], chunksize=2), key=lambda e: e["n"])
        json.dump(index, open(os.path.join(folder, "index.json"), "w", encoding="utf-8"), ensure_ascii=False)
        print(folder, len(index), "pictures,", sum(len(e["regions"]) for e in index), "regions,", f"{time.time() - start:.1f} s")
    elif len(sys.argv) > 2 and sys.argv[1] == "preview":
        preview(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 8)
    else:
        print(__doc__)
