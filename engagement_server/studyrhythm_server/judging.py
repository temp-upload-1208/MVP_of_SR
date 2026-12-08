"""The judging itself, on the server (2026-12-05, the user: "문제 위치 계산이나 이런 부분은 서버에서 처리해도 될 것
같아", "폰이나 로컬에서는 계산을 최소한으로 해주고 UI/UX만 있게 해도 될 것 같아").

Until then the server only found the lines of text in a picture and read them (worker.py: find, read), and each program
did the rest itself - the PC in Python (reading.py, target.py, flat.py, blocks.py, rules.py), the phone in a port of
those to Kotlin, a little behind the PC's rules and too heavy for it (its memory ran out following the sheet). Now the
program sends the picture of a look with the gaze samples around it, and everything that is worked out of a picture is
worked out here, by the PC program's own modules, the same for both:

    the lines of text in it (the OCR, as before)      the sheet worked on, and where it is in this picture (target.py)
    whether the gaze is on that sheet's text          the problem the gaze is at, a new problem's region (flat.py,
    the problem's text, read                          blocks.py), and its picture cut out where the focus fell at it

What stays in the program is what has to be there at once or is light: the video and the gaze on it, the eye model and
the score five times a second, how settled the gaze is on the text (a curve along the looks' answers), the results.

One Judge serves one program - the worker is started by it and ends with its connection - so what it knows of the
session (the sheet, its problems, the picture held of the problem the wearer is at) lives and ends with the connection.

    judge = Judge(engine, logs)          engine: ocr.Ocr on this server's GPU
    meta, data = judge.looked(meta, picture)

    request   t           the picture's phone time
              gaze        [[phone time, x, y, worn]] the gaze samples around it (reading.NEAR)
              solving     문제풀이: the problems' pictures are held and captured (reading.Reading.solving). Under learnt
                          "ft", "det" the problems themselves are recognised either way (2026-12-08)
              quick       the gaze is judged by rule (rules.py) instead of against the lines found ("룰 판단")
              surface     the sheet is told by the paper model as well ("서버 SAM": paper.py, reading.py "Which sheet");
                          left out - a program from before 2026-12-05 - or false: by the lines of text alone, as before.
                          Not asked under learnt "det" whatever this says (2026-12-08): the detector alone
              learnt      a problem's region is cut at the gaze by the fine-tuned model ("ft-SAM": cutter.py, reading.py
                          learnt()) in the place of the rule on the lines of text; said together with surface. Left out
                          or false, or that model not there: the rule, as before (2026-12-06). "det": the same by the
                          fine-tuned detector instead ("D-FINE": detector.py, 2026-12-06 night) - and no line of text
                          is looked for or read under it (2026-12-08): the reply's raw is null, its quads empty
              models      which version of that model: "v2" - the programs' "ft-SAM v2", "D-FINE v2" (2026-12-07) -;
                          left out or "v1": the first (problem())
              show        with surface: what the model cut out under the gaze is told with every look (the reply's
                          "surface"), for the programs' 분석용 모드 to lay over the picture (the user, 2026-12-05:
                          "세그멘테이션 결과 오버랩해서 보여주는 방식 ... 분석용 모드일 땐 켜지도록")
              turn        deg/s: how fast the head turned when the picture was taken, from the glasses' gyro (2026-12-06
                          night: reading.Reading.hold ranks and gates by it); left out or null: no gyro - as before.
              fresh       the program begins again (연동, 초기화): everything known so far is let go first
              kept        how many problems the program has named "캡처 n" so far (a new worker goes on from there)
              scores      [[phone time, score or null, bar, origin]] the session's scores since the last look
                          (reading.Reading.scored: where the focus falls, the problem held then is captured)
    reply     t, on, raw, key     the look: reading.Mark without its level (the program keeps that curve itself)
              current, sheet, captures, kept      reading.Reading's of the same names
              quads       the lines of text found [N x 4 x 2]
              target      [sheet box, [[key, box]]] where the sheet is in this picture, and the problem the gaze is in
                          (that one only, since 2026-12-05 - the user, of boxes drawn in odd places: only what is looked
                          at is shown; the look log still counts them all); null: the sheet is not in it
              surface     {"outline": [[x, y]], "paper": true (a sheet) | false (none) | null (not told), "why"} what the
                          gaze is on in this picture, as the paper model cut it out; left out: not asked, or not there
              events      what happened since the last reply, in order:
                            {"kind": "entered", "since", "key"}                    the wearer came to that problem
                            {"kind": "problem", "key", "text", "sure", "seen"}     a problem not known before - and again,
                                                                                   with its text read anew, when the sight
                                                                                   its picture is was read better
                                                                                   (reading.Reading.decide(), 2026-12-06)
                            {"kind": "relabel", "since", "key"}                    the looks from `since` on were at it
                            {"kind": "image", "key", "w", "h", "share", "calm",    its picture: this reply's data part, w x h
                             "looks", "sense"}                                     gray bytes (one picture a reply; up to
                                                                                   reading.THUMB px). Since 2026-12-06 of
                                                                                   every recognised problem, chosen among
                                                                                   all the looks at it when the next one
                                                                                   is recognised or the focus falls
                                                                                   (reading.py: "The picture of a
                                                                                   problem") - a sight that can be read;
                                                                                   told again when a better one is found.
                                                                                   The program shows it under 몰입도가
                                                                                   떨어진 문제 only where the focus fell.
                            {"kind": "unread", "key"}                              the choice was made, and no sight of
                                                                                   that problem could be read: no picture
                          and, for looking into what was taken for what (캡처 상황, 2026-12-05 - the user: "캡처 상황
                          카드를 하나 만들어줄래? 분석용으로 쓸 수 있도록"), each with its picture the same way:
                            {"kind": "sheet", "w", "h"}                            the sheet as it was taken (and again
                                                                                   when more text joined it)
                            {"kind": "seen", "key", "w", "h"}                      a new problem as it was recognised
                                                                                   (whether or not the focus falls there)
              trouble     the last thing that went wrong in a look's side work (a region not found, ...); null: nothing
                          (not "error": a reply with that is the worker's way to say the request failed)

Every look is also written to logs/looks_<started>_<pid>.csv - numbers only, no picture: when it was, whether the gaze
was on the work and on any text, the problem, where the sheet was found and how surely, how light and how sharp the
picture was (luma, luma_gaze, sharp - see light()), how fast the head turned (turn: deg/s, the glasses' gyro as the
program read it; empty: not sent), and what the gaze was told to be on where that was asked (surface:
"page", "lying", "long", "dark", ... - paper.py). It is there to answer "why did
the score not fall while I looked at something else" afterwards (2026-12-05: nobody could say, nothing was kept).
Logs older than DAYS days are removed when a worker starts.
"""

import glob
import io
import os
import sys
import threading
import time

import numpy as np
from PIL import Image

import reading
import target

MARKS = 900                             # looks kept here (the program keeps them all): a region found late relabels a few
DAYS = 7                                # look logs older than this are removed when a worker starts
AROUND = 60                             # px: the patch around the gaze whose lightness is written to the look log
GRAY = np.array([0.299, 0.587, 0.114], np.float32)


def light(picture, gaze):
    """(how light the picture is, how light around the gaze, how sharp it is) - 0..255, 0..255 or None, and the mean step
    from a pixel to its neighbours: numbers for the look log. The print is not found in a picture smeared by the head's
    moving, and the glasses' picture smears the more the darker the scene (2026-12-05, the user: "밝기에 민감한 것 같네" -
    nothing had been kept to tell by). `sharp` only compares pictures of one scene: a blank wall is low however sharp."""
    green = picture[::2, ::2, 1].astype(np.int16)           # (the sharpness from one channel, every second pixel: 2 ms)
    sharp = float(np.abs(np.diff(green, axis=1)).mean() + np.abs(np.diff(green, axis=0)).mean())
    gray = picture[::4, ::4].astype(np.float32) @ GRAY
    near = None
    worn = [(x, y) for _, x, y, on in gaze if on]
    if worn:
        x, y = (int(round(v)) for v in worn[-1])
        patch = picture[max(y - AROUND, 0):max(y + AROUND, 0), max(x - AROUND, 0):max(x + AROUND, 0)]
        near = float((patch.reshape(-1, 3).astype(np.float32) @ GRAY).mean()) if patch.size else None
    return float(gray.mean()), near, sharp


class Feed:
    """What reading.Reading asks of the glasses' link: the gaze samples around the picture just sent."""

    def __init__(self):
        self.lock = threading.Lock()
        self.recent = []                                    # [(phone time, x, y, worn)]
        self.turned = None                                  # (phone time, deg/s): how fast the head turned at the look being
                                                            # judged, as the program read the glasses' gyro; None: not told

    def turn(self, t):
        """deg/s: how fast the head turned at the look of phone time t (neon.Link.turn's, sent with it); None: not told."""
        told = self.turned
        return told[1] if told is not None and abs(told[0] - t) < 1e-3 else None


class Guarded:
    """The OCR, one call at a time: the looks and the threads that find a problem's region share it."""
    whole = True                                            # (reading.Reading.find: the whole picture at its full size)

    def __init__(self, engine):
        self.engine, self.lock = engine, threading.Lock()

    def find(self, picture, scale=1.0):
        with self.lock:
            return self.engine.find(picture, scale)

    def read(self, picture, quads):
        with self.lock:
            return self.engine.read(picture, quads)


class Judge(reading.Reading):
    def __init__(self, engine, logs=None):
        self.feed, self.pen = Feed(), threading.Lock()
        self.events, self.told = [], set()                  # what the program has not been told yet; the problems it knows
        self.log = None
        self.model = None                                   # paper.Paper (the worker gives it): asked while the program says so
        self.learnt = None                                  # cutter.Cutter (the same): the fine-tuned model, for "ft-SAM"
        self.detector = None                                # detector.Detector (the same): the fine-tuned D-FINE, for "D-FINE"
        self.held = None                                    # which of the two finds the problem at the gaze now (None: the rule)
        self.loader = None                                  # (kind, version) -> a problem model's other version (worker.second)
        self.others = {}                                    # those asked for so far: {(kind, version): the model or None}
        self.film = None                                    # film.Film: the phone's video, where it sends that (2026-12-07)
        super().__init__(threads=0, start=False, method="server")
        self.ocr = Guarded(engine)
        self.link = self.feed
        if logs:
            try:
                os.makedirs(logs, exist_ok=True)
                for old in glob.glob(os.path.join(logs, "looks_*.csv")):
                    if time.time() - os.path.getmtime(old) > DAYS * 86400:
                        os.remove(old)
                self.log = open(os.path.join(logs, f"looks_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}.csv"), "w", encoding="utf-8")
                self.log.write("clock,t,on,raw,key,current,sheet_k,sheet_dx,sheet_dy,sheet_corr,sheet_how,regions,lines,ms,luma,luma_gaze,sharp,surface,turn\n")
            except OSError:
                self.log = None

    def clear(self):
        super().clear()
        with self.pen:
            self.events, self.told = [], set()

    def pixels(self, frame, kind):
        """The picture as reading.py asks for it (there it comes from a video frame; here it is the JPEG, decoded)."""
        return np.asarray(Image.fromarray(frame).convert("L")) if kind == "gray" else frame

    # what the program is told -------------------------------------------------------------------------------------------------
    def tell(self, kind, data=None, **what):
        with self.pen:
            self.events.append((dict(kind=kind, **what), data))

    def come(self, key, t, now=False):
        came = super().come(key, t, now)
        if came:
            with self.lock:
                since = self.entered[-1][0]
            self.tell("entered", since=since, key=key)
        return came

    def relabel(self, since, key):
        super().relabel(since, key)
        self.tell("relabel", since=since, key=key)

    def keep(self, found, t, link, goal):
        key = super().keep(found, t, link, goal)
        if key is not None:
            with self.lock:
                problem = self.problems.get(key)
            with self.pen:
                new = problem is not None and key not in self.told
                self.told.add(key)
            if new:
                self.tell("problem", key=key, text=problem.text, sure=round(float(problem.sure), 3), seen=problem.seen)
                try:                                        # (for 캡처 상황: what was recognised as this problem)
                    if self.solving and getattr(self, "views", True):
                        image = reading.thumb(found.cut, reading.SMALL)
                        self.tell("seen", image.tobytes(), key=key, w=image.width, h=image.height)
                except Exception as error:                  # noqa: BLE001 - the problem is known without its picture
                    self.error = repr(error)
        return key

    def reread(self, key):
        """The problem's text read anew from the sight its picture is: told again, under its key."""
        with self.lock:
            problem = self.problems.get(key)
        if problem is not None:
            self.tell("problem", key=key, text=problem.text, sure=round(float(problem.sure), 3), seen=problem.seen)

    def made(self, key, sight, stretch, up):
        """A sight made of a stretch of looks, to the worker's log: numbers only."""
        print(time.strftime("%H:%M:%S"), f"sight: {key}, {stretch.unrest:.0f} px/s, {sight.used} looks, x{up},",
              f"{sight.image.width}x{sight.image.height}, read {sight.share:.0%} sure {sight.sure:.2f},",
              "clear" if sight.clear else "wordless" if sight.wordless else "not clear", file=sys.stderr, flush=True)

    def took(self, key, sight):
        """The problem's picture - a sight of it that can be read: told, as plain gray bytes (nothing to decode, here or
        on a phone), with what it was chosen by."""
        with self.lock:
            problem = self.problems.get(key)
        if problem is None or problem.image is None:
            return
        image = problem.image.convert("L")
        self.tell("image", image.tobytes(), key=key, w=image.width, h=image.height, seen=problem.seen, share=round(float(sight.share), 2),
                  calm=None if sight.calm is None else round(float(sight.calm), 4), looks=int(sight.used), sense=sight.sense)
        print(time.strftime("%H:%M:%S"), f"picture: {key}, {image.width}x{image.height}, read {sight.share:.0%},",
              "one look" if sight.calm is None else f"unrest {sight.calm:.3f} w/s", f"sense {sight.sense}",
              file=sys.stderr, flush=True)

    def unread(self, key):
        """No sight of the problem could be read: told - it has no picture."""
        self.tell("unread", key=key)
        print(time.strftime("%H:%M:%S"), f"no picture: {key} (no sight of it could be read)", file=sys.stderr, flush=True)

    def final(self, meta):
        """The program opens its results (2026-12-06, the user: "분석 결과 탭을 눌렀을 때, 아주 살짝의 로딩이 있어도 되니, 더
        정확하고 확실한 상태가 모두 로딩 되면 보여주도록 해줘"): what is held of the problem the wearer is still at is chosen
        from as well, the choosing that is under way is waited for (`wait` seconds at most), and what there is to tell is
        told - one picture a reply, so the program asks again while the reply says "more" or "busy".
            request   again     not the first asking of this opening (nothing new is chosen from)
                      wait      s the choosing is waited for
                      sense     {key: [[a sight's time, true | false]]} what the program's language model said of the
                                sights it was shown (reading.Reading.sensed; their pictures: sight())
                      ask       [key] the problems whose sights' texts the program will ask its language model about
            reply     events    as a look's
                      more, busy        pictures are left to tell; the choosing is still under way
                      asks      [[key, a sight's time, its text]] of the problems named in `ask`, where not asked yet"""
        for key, told in (meta.get("sense") or {}).items():
            self.sensed(key, {round(float(at), 3): bool(said) for at, said in told})
        if not meta.get("again"):
            self.finish(self.current, keep=True)
            with self.lock:
                unjudged = [key for key, problem in self.problems.items() if problem.clear is None]
            for key in unjudged:                            # (never chosen among looks: said as it stands, once that is done)
                self.later(lambda age, key=key: self.decide(key, judged=True))
        until = time.monotonic() + min(max(float(meta.get("wait") or 0.0), 0.0), 30.0)
        while self.works.unfinished_tasks and time.monotonic() < until:
            time.sleep(0.05)
        events, data = self.said()
        asks = []
        with self.lock:                                     # (since 2026-12-07 the model is shown each sight's picture -
            for key in meta.get("ask") or ():               # sight() -, so a sight of which nothing was read is asked too)
                asks += [[key, round(sight.t, 3), sight.words[:400]] for sight in self.sights.get(key) or ()
                         if sight.sense is None]
        with self.pen:
            more = bool(self.events)
        return dict(events=events, more=more, busy=bool(self.works.unfinished_tasks), asks=asks, current=self.current,
                    captures=self.captures, kept=self.kept), data

    def sight(self, meta):
        """A sight of a problem as it is kept here (meta: key, at - its phone time, to the ms) as a gray JPEG, for the
        program to show its language model (2026-12-07, the user: "문제를 OCR을 읽는게 아니고, 사진을 읽어서 판단할 수
        있도록 해줘" - until then the model was given what was read from it). ({"w", "h"} | {"gone": true}, the JPEG)."""
        key, at = meta.get("key"), round(float(meta.get("at") or 0.0), 3)
        with self.lock:
            found = next((sight for sight in self.sights.get(key) or () if round(sight.t, 3) == at), None)
        if found is None:
            return {"gone": True}, b""
        image = found.image.convert("L")
        data = io.BytesIO()
        image.save(data, "JPEG", quality=92)
        return {"w": image.width, "h": image.height}, data.getvalue()

    def surfaced(self, surface):
        """What the gaze was told to rest on (paper.py), to the worker's log: numbers only."""
        print(time.strftime("%H:%M:%S"), "surface:", surface.told(), file=sys.stderr, flush=True)

    def cut(self, picture, point):
        """The problem's region at the gaze as the fine-tuned model cuts it (cutter.py; reading.roi() asks while the
        program says "learnt"), and what it said to the worker's log: numbers only. None: the rule tells the region."""
        model = self.held
        if model is None:
            return None
        started = time.perf_counter()
        region = model.under(picture, point)
        print(time.strftime("%H:%M:%S"), "problem region:", region.told() if region is not None else f"none ({model.why}): by rule",
              f"{(time.perf_counter() - started) * 1000:.0f} ms", file=sys.stderr, flush=True)
        return region

    def outlined(self, t, picture, face, shown, gazed):
        """What 분석용 모드 lays over the picture: the problem the gaze is in, and nothing else (2026-12-06, the user: "SAM이
        문제라고 추정되지 않는 부분은 굳이 영역을 보여주지 않아줄래?", "종이가 아니면 영역 표시 안 함이 아니라 문제가 아닐 경우
        영역 표시 안 함이야. 현재는 그걸 종이 속 문제로 국한하고 있는 것이고" - until then the surface under the gaze,
        whatever it was: a window on the monitor in green, the monitor in red). Only on a sheet of paper the model has told
        look after look (reading.Reading.papered()); under "ft-SAM" the region the fine-tuned model cuts at the gaze, under
        "D-FINE" the box the detector finds there, where it lies on that sheet; under "SAM" the box of the known problem
        the gaze is in. The picture's pixels (K x 2), or
        None: no problem there. face None: the paper model not asked at this look (under "ft-SAM", "D-FINE" it is asked
        only while the gaze is at no recognised problem) or not there - the model's region at the gaze while the gaze is
        in a problem it has recognised (gazed)."""
        aimed = self.aimed
        if aimed is None or aimed[0] != t:
            return None
        if face is not None and (face.paper is False or not self.papered(t)):
            return None
        held = self.held
        if held is not None:                                # "ft-SAM", "D-FINE"
            if face is None and gazed is None:
                return None
            region = held.under(picture, aimed[1])
            if region is None:
                return None
            if face is not None:
                if region.mask.shape != face.mask.shape:
                    return None
                inside = np.count_nonzero(region.mask & face.mask)
                if inside < reading.ON_SURFACE * max(np.count_nonzero(region.mask), 1):
                    return None
            import cv2
            found, _ = cv2.findContours(region.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not found:
                return None
            edge = max(found, key=cv2.contourArea)
            edge = cv2.approxPolyDP(edge, 0.004 * cv2.arcLength(edge, True), True).reshape(-1, 2)
            return edge.astype(float) * 4 + 2               # (cutter.SMALLER)
        box = dict(shown[1]).get(gazed) if shown is not None and gazed is not None else None
        if box is None:
            return None
        left, top, right, bottom = (float(v) for v in box)
        return np.array([[left, top], [right, top], [right, bottom], [left, bottom]])

    def turn(self, old, gray, t, quads, members):
        print(time.strftime("%H:%M:%S"), "another sheet: a new target", file=sys.stderr, flush=True)
        return super().turn(old, gray, t, quads, members)

    def sheeted(self, picture, goal, where):
        """What was taken for the sheet, cut from the picture it was taken (or grew) in: told for 캡처 상황."""
        try:
            if not self.solving or not getattr(self, "views", True):       # (problems not solved, or the program shows
                return                                      # no 캡처 상황: look())
            with goal.lock:
                box = goal.box
            if box is None:
                return
            height, width = picture.shape[:2]
            left, top, right, bottom = (int(round(v)) for v in target.place(box, where))
            left, top, right, bottom = max(left, 0), max(top, 0), min(right, width), min(bottom, height)
            if right - left < 8 or bottom - top < 8:
                return
            image = reading.thumb(picture[top:bottom, left:right], reading.SMALL)
            self.tell("sheet", image.tobytes(), w=image.width, h=image.height)
        except Exception as error:                          # noqa: BLE001 - only the picture for looking into it
            self.error = repr(error)

    def said(self):
        """(the events not told yet - of those with a picture, the first only; that picture's bytes)"""
        with self.pen:
            out, data, left = [], b"", []
            for event, extra in self.events:
                if extra is not None and data:
                    left.append((event, extra))             # another picture: with the next reply
                    continue
                out.append(event)
                data = extra if extra is not None else data
            self.events = left
        return out, data

    def problem(self, kind, version):
        """The problem model of that kind ("ft", "det") in that version: v1 the one the worker loaded at its start; another
        (v2, 2026-12-07 - the user: "v1, v2 모두 사용해볼 수 있게 목록에만 올려주고, default는 ft sam-v1으로 해줘") is
        loaded the first time a look asks for it (worker.second), and until it is ready the rule tells the region, as at
        the start. None: not on this server."""
        if version == "v1":
            return self.detector if kind == "det" else self.learnt
        if (kind, version) not in self.others:
            self.others[(kind, version)] = self.loader(kind, version) if self.loader is not None else None
        return self.others[(kind, version)]

    # a look -------------------------------------------------------------------------------------------------------------------
    def looked(self, meta, picture, data=b""):
        """A look: the picture (a JPEG's, the PC program's) - or, where the meta says "video" (the phone app since
        2026-12-07 evening), the frames since the last look in `data`, decoded here and the sharpest judged (film.py).
        Then the reply says "waiting" while no frame came out (a key frame is waited for), and its t is the frame's."""
        started = time.perf_counter()
        if meta.get("fresh"):
            self.restart()
        if bool(meta.get("solving", True)) != self.solving:
            self.solve(bool(meta.get("solving", True)))
        way = meta.get("learnt")                                        # the problems' regions by a fine-tuned model: true or
        kind = "det" if way == "det" else "ft" if way else None         # "ft" - "ft-SAM" -, "det" - "D-FINE"; in the version
        held = self.problem(kind, str(meta.get("models") or "v1")) if kind else None       # the look names (v1 left out)
        self.held = held if held is not None and held.ready else None
        self.cutter = self.cut if self.held is not None else None
        self.textless = kind == "det"                                   # ("det": no line of text is looked for or read -
                                                                        # reading.py, 2026-12-08; the reply's raw is null)
        self.paper = self.model if meta.get("surface") and kind != "det" else None     # (reading.py asks it only while it
        # is there) - under "ft-SAM" as well, ALWAYS since 2026-12-07 (the user: "Sam후보 확인을 켜주고, 끄는 옵션은 없애줘 그냥 항상
        # 켜져있는거야"): there it is the gate on candidates - asked only while the gaze is at no recognised problem, a
        # candidate taken only on what it has told a sheet look after look (reading.py look(), papered()). On the user's 14
        # recordings: problems on screens, phones, the desk 20 -> 4, on paper 13 -> 12, a look +5% (2026-12-07). (From
        # 2026-12-06 night until then it was not asked there - "그냥 sam ft를 쓰면 sam은 없어도 되는거 아냐?" - and a switch,
        # off, tried it.) Not under "D-FINE" (2026-12-08): there the detector alone says where a problem is, and the
        # paper model is not asked whatever the program says of "surface" - the sheet is wherever its box is (reading.py
        # rest(): sheet=True), the region asked wherever the gaze rests outside a recognised problem.
        self.show = bool(meta.get("show")) and (self.paper is not None or self.held is not None)
        self.views = meta.get("views") is not False                     # the pictures for 캡처 상황 ("sheet", "seen"): not to
        # a program that says it shows none (the PC program, 2026-12-07 - the user: "실시간으로 실행하면서 불필요한 데이터는
        # 바로 지울 수 있도록 ... 필요한 것만 남겨서": it threw them away as they came); the phone app says nothing: told
        self.kept = max(self.kept, int(meta.get("kept") or 0))
        for at, score, bar, origin in meta.get("scores") or ():
            self.scored(float(at), float("nan") if score is None else float(score), float(bar), origin)
        video = meta.get("video")
        if video is not None:
            if self.film is None:
                import film
                self.film = film.Film()
            worn = [(float(at), float(x), float(y)) for at, x, y, on in meta.get("gaze") or () if on]
            chosen = self.film.take(video, data, worn)
            if chosen is None:
                events, told = self.said()
                out = dict(waiting=True, t=None, on=None, raw=None, key=None, current=self.current, sheet=bool(self.sheet),
                           captures=self.captures, kept=self.kept, quads=[], target=None, events=events, trouble=self.error)
                self.error = None
                return out, told
            t, turn, picture = chosen
        else:
            t = float(meta["t"])
            turn = meta.get("turn")                                     # the gyro at this look (since 2026-12-06 night)
        with self.feed.lock:
            self.feed.recent = [(float(at), float(x), float(y), bool(worn)) for at, x, y, worn in meta.get("gaze") or ()]
            self.feed.turned = None if turn is None else (t, float(turn))
        self.look(self.feed, t, picture, quick=bool(meta.get("quick")))
        with self.lock:
            mark, seen = self.marks[-1], self.seen
            del self.marks[:-MARKS]
        events, data = self.said()
        shown, gazed = seen.target, self.gazed
        out = dict(t=mark.t, on=mark.on, raw=None if self.textless else mark.raw, key=mark.key, current=self.current, sheet=bool(self.sheet),
                   captures=self.captures, kept=self.kept, quads=np.round(np.asarray(seen.quads, float), 1).tolist(),
                   target=None if shown is None else [[round(float(v), 1) for v in shown[0]],
                                                      [[key, [round(float(v), 1) for v in box]] for key, box in shown[1]
                                                       if key == gazed]],
                   events=events, trouble=self.error)
        self.error = None
        faced = self.faced                                  # what the gaze was on at this look, where that was asked
        face = faced[1] if faced is not None and faced[0] == t else None
        if self.show and (face is not None or self.held is not None):
            try:
                edge = self.outlined(t, picture, face, shown, gazed)
                if edge is not None and len(edge) >= 3:
                    out["surface"] = dict(outline=[[int(round(x)), int(round(y))] for x, y in edge], paper=True, why="problem")
            except Exception as error:                      # noqa: BLE001 - only what is shown
                out["trouble"] = repr(error)
        if self.log is not None:
            goal = self.target
            where = goal.where or (None, None, None)
            number = lambda value, digits=3: "" if value is None else f"{value:.{digits}f}"       # noqa: E731
            try:
                lit = light(picture, self.feed.recent)
            except Exception:
                lit = (None, None, None)
            try:
                self.log.write(",".join([time.strftime("%H:%M:%S"), f"{t:.3f}", number(mark.on), number(mark.raw), str(mark.key or ""),
                                         str(self.current or ""), number(where[0]), number(where[1], 1), number(where[2], 1),
                                         number(goal.score if goal.ready else None), str(goal.how or "") if goal.ready else "",
                                         str(len(shown[1])) if shown else "", str(len(seen.quads)),
                                         f"{(time.perf_counter() - started) * 1000:.0f}",
                                         number(lit[0], 1), number(lit[1], 1), number(lit[2], 2),
                                         str(face.why) if face is not None else "", number(turn, 1)]) + "\n")
                self.log.flush()
            except (OSError, ValueError):
                pass
        return out, data
