"""What the wearer is looking at on the page: the text in the glasses' picture, against the gaze.

Whether the gaze is on text is judged in one of three ways (Reading.method, chosen in the program's bar; 2026-12-05, the
user: "OCR 기반인지, SAM 기반인지 rule base 기반인지 .. 이거를 선택할 수 있게 하면 좋을 것 같아. 모두 비교할 수 있게"):

  "server" (the default) Every FAST seconds the whole scene picture is searched for lines of text on the user's server
           (remote.py: ocr.py's find() on its GPU, over SSH, the picture at its full size), and the gaze samples of that
           moment are judged against them: on a line, or within TOLERANCE of one (the gaze of such glasses is right to a
           degree or two, so a gaze just beside the black of the letters counts: about 2.3 degrees of the Neon's picture),
           or not. While the server is not there (yet), this computer's OCR stands in, three times a second (PERIOD): the
           whole picture made smaller (WHOLE) and the part around the gaze (PART) at its full size. (This computer's OCR
           was a choice of its own, "ocr", until 2026-12-04: the user wants the server's only.)
           On the target's sheet the rule below is asked as well, and either finding print counts (2026-12-04, as the
           user found English passages scored low): the search misses print that is faint to the camera much sooner
           than the rule does, and English print sooner than Korean of the same size - a thin serif face, its small
           letters half as high as Hangul. Measured on rendered pages made like the glasses' picture (lower contrast,
           blur, compression): at letters of 7-8 pixels the search found every Korean line and no English one; with
           the rule as well, the gaze on such a page with no line found counted 88-100 % on the text, on the desk
           beside it 0 %. Off the sheet only the search counts (the rule takes a keyboard for print).
  "sam"    As "server", and the sheet is told by the server's paper model as well (SAM: server_ocr/paper.py) - what
           the gaze is on is cut out first, and only print on a sheet of paper is the work: see "Which sheet" below.
           The program says so with every look ("surface"); the judge has the model only then (Reading.paper).
  "ft"     As "sam", and a problem's region is cut at the gaze by the model fine-tuned for that (2026-12-06, the user:
           "현재 SAM은 기본 SAM인가? 아니면 ft-sam인가? 가능하면 이 둘다 선택 가능하게"; server_ocr/cutter.py) in the place
           of the rule on the lines of text (blocks.py) - where that model gives nothing to go by, the rule still does
           (roi(), learnt()). The program says so with every look ("learnt"; Reading.cutter). Taught on drawn sheets
           only: not tried on the glasses' picture.
  "det"    As "ft", the problem at the gaze found by a detector fine-tuned for it instead (server_ocr/detector.py: D-FINE
           nano, Apache-2.0 - 2026-12-06 night; Ultralytics' YOLO, which the user asked for, is AGPL). Taught on drawn
           sheets only: not tried on the glasses' picture.
           Since 2026-12-08 no line of text is looked for or read under it at all (Reading.textless: the judge says so
           with each look): the sheet is the detector's box, a problem is named "캡처 n", print under the gaze is not
           told (Mark.raw stays 0; the reply says null). Only the pictures of problems, while they are solved (sight()),
           are still read.
  Under "ft" and "det" (solved or not: 2026-12-08), the work the score is made of is the problems the model found and
  no other print: Mark.on is the share of the gaze in a recognised problem's region (target.within(), on the sheet; 0 on
  a screen, and before the first problem is recognised) - 2026-12-06 night, the user: "sam ft, 디텍션 등을 통해
  문제구역 후보를 선정하고, 그 구역에서 1.2초가 지나면 문제로 인식 후, 그 roi상에 초점이 머무르면 몰입도 상승으로
  가야해". (Until then the sheet's text counted as well, outside its problems: a title, a page's header.) And the
  model, not the text, says where a problem is (the user, then: "Ocr은 roi에 대한 보조 수단정도인거야 이제"): the gaze
  resting on a sheet of paper - text under it or not - asks it for the region there (rest(): papered()), and where it
  gives none there is none (roi(strict): the rule on the lines of text no longer stands in). The text found still lays
  the region flat, is read (the problem's name, its picture's check, the report) and keeps where the sheet is. Then no
  paper model either (the user: "그냥 sam ft를 쓰면 sam은 없어도 되는거 아냐? Fine tuning해서 문제 구역 인식하는
  상황이 됐는데 굳이 sam으로 종이인지 화면인지 판단할 필요는 없을것 같아"): the judge does not ask it under "ft", "det"
  (server_ocr/judging.py), so nothing is told a screen - the region is asked where the gaze rests on print or on the
  sheet worked on, and the fine-tuned model alone says whether there is a problem.
  And since 2026-12-06 23:20 the text decides nothing of it (the user, told that the region was still asked only where
  OCR found print under the gaze, two lines of it at least, and kept only with a line in it: "지금 그렇게 돼있다는거
  아녔어?", then "바꿔주고"): wherever the gaze rests PROBE seconds outside a recognised problem the model is asked there
  (rest(sheet=True)); its region is the candidate whatever was found in it (roi(strict) asks the model first; where the
  lines of text cannot lay it flat it is cut out as the picture shows it: bare()); the sheet begins, grows and is begun
  anew from the model's regions (target.Target.start(box=), grow(); region()). The text only lays the region flat where
  it can, names the problem and is read.
  "rule"   Ten times a second (QUICK) the light and dark around the gaze is judged by rule (rules.py): strokes or none,
           black on white or white on black. A few milliseconds, no model. What the text says is not asked here (the
           problems' regions are still found by the server's OCR).

Not all text in sight counts, though: only the target's (target.py) - the sheet the gaze first came to rest on (REST
seconds on text), and the same sheet's further text as the gaze comes to it. A phone in the hand, a book beside, a screen
behind are text as well, and looking at them is looking away from the work: the gaze there counts as off the text. Until
there is a target, any text counts. (Each look keeps both: Mark.on, the target's text, which is what the score is made of,
and Mark.raw, any text.) Under "ft", "det" the problems are recognised whether or not they are being solved
(Reading.solving, the program's 문제풀이 box - the phone's 문제 분석 보기, off by default): the score is made of the gaze in
their regions either way (2026-12-08). Only while they are being solved are their pictures held and chosen (hold(),
choose()) and anything captured; under the other ways nothing is kept of the sheet's problems unless they are (below).
course() says how the reading went either way.

What live.py makes part of the engagement score is how settled the gaze is on the text (settled()): a level 0-1 that
rises along a logarithmic curve while the gaze is on text - quickly at first: 40 % after two seconds, 60 % after four, all
of it after RISE - and comes down the same curve backwards while it is off: slowly at first (a glance aside of a few
seconds costs little), then fast. So engagement is taken up soon after the eyes have come to rest on the text, and not
given up for a moment's look elsewhere. It starts at half (BEGIN), and is put back there as the session starts (anew()),
so that a session's first score is 0.5 (2026-12-04, as the user asked for it; before, it started at nothing).

A problem is a region of the target (roi(): only the sheet under the gaze - the lines connected to the gaze's, of its
print - laid flat as it would look from straight in front of it (flat.py), and in that view the stretch of its column
from the row the problem starts with to the next start, a figure between its lines included (blocks.py); under "ft" the
region is cut at the gaze by the fine-tuned model instead (learnt())). 2026-12-06, the user: "문제 구역은 SAM-ft
기반이면 SAM-ft를 기반으로 그 영역에 눈이 2초 이상 머물면 문제로 인식하는거야. 그리고 OCR 기반도 같은 방식이고." So:
  1. the gaze rests PROBE seconds on the sheet's text where no problem is known: the region under it is found (region())
     - a region the gaze has come to, no problem yet (Maybe).
  2. the gaze stays in that region - DWELL seconds from the moment it came into it (arrived(), dwell()), a look aside of
     LEAVE seconds allowed: it is a problem (confirm()). It left before: nothing was one.
  3. the problem is read as far as it can be (keep()) and named - by its number where that was read at its start
     ("12번"), else by the order it was found in ("캡처 3"). Whether its print could be read does not decide that it
     is a problem; that is asked of its picture (below).
The target keeps where the region lies on the sheet, so the gaze in it again - wherever the sheet now is in the picture -
is at that problem (`key` of a Mark: it changes once the gaze has stayed SWITCH seconds, the same as DWELL, in another
problem's region). (DWELL 2 s until that night; then 1.2 s, the user: "문제인식을 2초가 아니고 1.2초로 해줘"; then
1.5 s: "1.5초로 해줘".)

The picture of a problem (2026-12-06, the user: "캡처는 문제로 인식된 상황에 대해서 다음 문제가 인식 되거나, 혹은 몰입도가
떨어지기 전까지에 대해서 모든 프레임을 들고 있다가. 가장 선명한 상태를 골라야 해. 이 때 프레임 내에서 OCR이 명확한지, LLM이
읽을 수 있는지, 프레임 사이의 움직임이 가장 적은지에 대한 판단을 기준으로 캡처를 백에서 진행을 하는거고, 몰입도가 떨어지면
그 캡처된 화면을 보여주는 거야. 그게 아닐 경우는 그냥 캡처 상황에서만 보여주는 거고. 핵심은 캡처된 이미지가 사람이 봤을
때, 그 문제를 다시 읽을 수 있을 정도여야 해. 얼굴이 흔들리고 프레임이 흔들려서 발생하는 사람이 읽지 못할 수준의 글을
캡처해두는건 아무의미 없다"):
  the looks      from the moment a problem is recognised every look that has it in the picture is weighed, in stretches
                 of steady.STILL looks (hold()): how fast the problem's place moves from look to look (steady.moved()),
                 how large and sharp it is in the middle one, how much of it is in sight. The POOL best stretches are
                 held with their pictures; all looks are weighed, but the pictures of minutes are not kept (a look is
                 6 MB: a minute of them 2 GB).
  the choice     when the next problem is recognised, or the focus falls (scored(): the session's score at or over the
                 bar for BLIP seconds, then under it for BLIP seconds), and when the program opens its results
                 (server_ocr/judging.py: final()) - beside the looks (choose()): of the TRIED best stretches a picture is
                 made each (sight(): the looks laid over the middle one and drawn enlarged - steady.py: nothing is made
                 up) and read by the recogniser. The sights are weighed (order()): can it be read at all; what the
                 language model said; how much of its words was read and how surely; how calm the stretch.
  read by whom   the recogniser (weighed(): READABLE of the characters of its lines of words, surely), and the
                 language model: with the results the program shows it the best sights' pictures (since 2026-12-07;
                 until then what was read from them), and it says whether it can make the problem out (sensed()) -
                 which chooses between two sights, and lets one pass that the recogniser was not sure of.
  no picture     a problem whose best sight cannot be read (fit()) has no picture, and the programs say so: one nobody
                 can read is worth nothing.
Every recognised problem gets its picture this way. The programs show it under 몰입도가 떨어진 문제 where the focus fell
at the problem, and else only in 캡처 상황 (the phone app's card for looking into what was taken for what).
The score comes down some seconds after the eyes have left the work (the model reads half a minute); while the wearer
looks at a phone or out of the window the problem they are at stays the one they left, so the fall is laid at its door.
drops() says, for the results, how long the focus was low at each problem: a stretch of low focus counts for the problem
the wearer was at, and only until the next problem is recognised (2026-12-04, as the user asked for it: before, a whole
stretch went to the problem it began at, however many problems came after). Coming back to a problem after another one,
its counting goes on from there.
The gaze in a known problem's region counts as on the work, text or not (look()): a figure is part of its problem, and
looking at it is working on it.

Which sheet (2026-12-05; only under "sam" - where a paper model is there: Reading.paper, the server's judge). The
user's recording of that day (20261205/163858): the first problem kept reached from a window on the monitor down into
the sheet held in front of it - "굉장히 이상한 위치까지 잡히는 것" - and pages 3 and 4 of the sheets were "other text" for
a minute and a half, because the target was the first sheet for good. Now, when the gaze has rested on text (region()):
  the surface    the model says what the gaze is on. A sheet of paper (or what may be one): only the lines printed on it
                 are the sheet's and a problem's - never print beside or behind it.
  no sheet       a screen, a phone, a dark or coloured thing: its print is never the work, and no problem is kept of it.
                 This is asked at every look whose gaze would count (look()), not only when the gaze has rested: the
                 gaze on a phone held over the sheet, or on a screen the sheet's place was "found" on, counts as off
                 the work at once (the user, the same day: "아직도 핸드폰이나 화면을 보는데도 몰입도가 올라가는 케이스가
                 있어"). So under "sam" a problem sheet shown on a monitor is never the work: that is what "server" is for.
  another sheet  a sheet of paper the sheet worked on is not found on (ON_SHEET), or found on with other print where a
                 problem of it was read (same(): the page turned where it lay) - that sheet is the work from then on
                 (turn(): a new target). Its problems are known again by their text (keep(): SAME), not by their place.
  the same one   text of the sheet of paper the target lies on joins it, whatever its print.
  arriving       the gaze come into a known problem's region by the sheet's place alone is asked the same way, at once,
                 and every RECHECK seconds while it stays there (a page turned with the gaze where it was).
  look by look   (2026-12-06, the user: "SAM을 통과한 상태에서 그 적용되어야 하는데, 지금 그냥 모니터를 보고 있는 경우에서도
                 문제 인식을 잡으려고 하는 경향이 있는 것 같아") what the model says is remembered for MEMORY seconds, and
                 a new problem or sheet is taken only where it has said "a sheet" nearly every time of late and "a screen"
                 hardly ever (papered(): of a monitor it says "a page" of a window, then "lying", then "dark" - of a sheet
                 the same thing). A region reaching off the sheet it cut out (ON_SURFACE) is no problem of it. Where it says
                 nothing clear (VAGUE: a hand on the sheet, sheets in a heap) no new problem is taken - until then everything
                 was done there as before the model. Where it has said "a screen" more often than not of late, the gaze is
                 off the work (screened()).

    reading = Reading()
    reading.attach(link) / reading.detach()
    reading.active          problems have been read (or a sheet of them was seen, in print too small to keep): the text is
                            part of the score from then on
    reading.share(a, b)     (the share of the phone-time stretch a..b the gaze was on text, how many looks that rests on)
    reading.settled(t)      how settled the gaze was on the text at phone time t, 0-1 (None: no look near that time)
    reading.seen            the latest look, for the screen: Seen(t, quads, on, key)
    reading.problems        {key: Problem} in the order they were captured
    reading.stays(a, b, focused)    what each problem took of the stretch: see there
    reading.scored(t, score, bar, origin)          the session's every score (live.py): where the focus falls, see above
    reading.drops(a, tracker, segments, ended)     the problems the focus fell at: see there (and `dropped`)

Its limits, as measured on rendered sheets (2026-12-03): lines are found down to letters 8 pixels high; they are read
right (95 % of the characters and more) from about 12 pixels. The Neon's scene camera gives a 10-point print at 35 cm
about 8 pixels - enough to tell that the gaze is on text, not enough to read it well; a sheet held nearer for the first
look, or larger print, is what reading the problems needs. On the real glasses (2026-12-03, an exam sheet shown on a
monitor) the print came to 6-7 pixels: lines are found, nothing of them can be read.
"""

import collections
import difflib
import queue
import re
import threading
import time

import numpy as np
from PIL import Image
from scipy import ndimage

import blocks
import flat
import rules
import session
import steady
import target

PERIOD = 0.33                           # s between looks (this computer's OCR, standing in for the server's)
QUICK = 0.1                             # s between looks when the rule judges ("rule")
FAST = 0.15                             # s between looks when the server searches the picture ("server")
METHODS = ("server", "sam", "ft", "ft2", "det", "det2", "rule")  # (this computer's OCR is no choice any more: only the stand-in while the server is not there)
PAPERED = ("sam", "ft", "ft2", "det", "det2")       # the ways the server's paper model tells the sheet ("surface")
SECOND = ("ft2", "det2")                # "ft", "det" by the problem models' second versions (2026-12-07, the user: "v1, v2 모두
                                        # 사용해볼 수 있게 목록에만 올려주고, default는 ft sam-v1으로 해줘" - server_ocr/worker.py
                                        # second(): taught on drawn screens and phones as well; refuses much real paper too)
PART = (512, 384)                       # pixels of the picture around the gaze that are searched at full size
WHOLE = 0.5                             # the whole picture is searched this much smaller on this computer
TOLERANCE = 0.022                       # of the picture's width: how far beside a line the gaze still counts as on it
RISE = 12.0                             # s of the gaze on text that take the settled level from nothing to all of it (and back)
SHARP = 9.0                             # how far the curve bends: with 9, half the level is there after a quarter of RISE
BEGIN = 0.5                             # the settled level a session starts at (2026-12-04, the user: "시작을 0.5에서")
NEAR = 0.12                             # s: the gaze samples this near a picture's time are judged against it
REST = 1.5                              # s the gaze rests on text while there is no sheet yet - or on text off the sheet -
                                        # before it is asked what text that is (the sheet begins with it: not with a glance)
PROBE = 0.3                             # s ... on the sheet's text where no problem is known, before the region under it is
                                        # asked for (roi(): by the rule on the lines of text, or by the fine-tuned model)
                                        # (0.6 until 2026-12-07 morning - for the demo, the user: "데모를 위해서, 문제 구역,
                                        # 인식을 더 빠르게 해야될 것 같고")
DWELL = 0.8                             # s the gaze stays in such a region before that is a problem (2026-12-06, the user:
                                        # "그 영역에 눈이 2초 이상 머물면 문제로 인식하는거야"; that night, 2 -> 1.2:
                                        # "문제 인식을 좀 더 빠르게 해야할것 같아. 문제인식을 2초가 아니고 1.2초로 해줘",
                                        # then 1.5: "1.5초로 해줘"; 2026-12-07 morning 0.8 for the demo - see PROBE)
AGAIN_ON_SHEET = 0.5                    # s before another try where a try found no region, under "ft" / "det" (AGAIN below):
                                        # there the gaze anywhere on the sheet asks, the margins too - the model is quick
                                        # (1.0 until 2026-12-07 morning)
NOT_YET = 0.4                           # s before another try where the paper model has not told a sheet look after look yet
                                        # (papered()) - 1.0 until 2026-12-07 morning
LEAVE = 1.5                             # s the gaze may be out of it meanwhile (a blink, a look at the margin): one of the
                                        # phone's looks, which come every second (0.5 until 2026-12-11)
FOREIGN = 6.0                           # s before text that was found not to be the target's is asked about again
SWITCH = DWELL                          # s the gaze stays in a known problem's region before the wearer is at that problem
                                        # (the same rule; 1 s until 2026-12-06)
THUMB = 1280                            # pixels: the longest side of a problem's picture as it is kept (gray; 640 until
                                        # 2026-12-06: the steady sight is drawn larger than one look's, to be read by)
SMALL = 640                             # ... of the pictures that only show what was taken for what (캡처 상황)
GAP = 1.5                               # s between two looks, at most, for them to be of one stretch (hold(), arrived(), a
                                        # rest - rest()), and how long a look counts for at most (settle(), stays(), course()):
                                        # the phone's looks come every second (its Reader.EVERY), the program's every PERIOD
                                        # (0.6 until 2026-12-11, and three PERIODs for a look's length)
CALM = 0.06                             # of the picture's width a second: how fast a problem's place may move in a stretch
                                        # for print in it not to be smeared much (96 px a second) - what the looks' log says
STILLED = 0.02                          # ... a stretch as calm as this is still: where a problem has no words to ask the
                                        # recogniser about (a figure, formulas), a still sight of it is one to read by
POOL = 4                                # stretches of looks held of the problem the wearer is at: the best so far (hold())
APART = 1.0                             # s two of them lie apart, at least
TRIED = 3                               # of them a picture is made of when the choice falls (choose())
SIGHTS = 2                              # finished sights kept of a problem: the best, and the next (for the reader's word)
TURNED = 12.0                           # deg/s of the head's turning (the glasses' gyro) at which a stretch ranks half (hold())
SURE = 0.6                              # a line counts as read when the model was this sure of it
LINES = 28                              # lines of a region that are read, at most (the first ones)
ENOUGH, MOSTLY = 10, 0.5                # a region is kept when this many characters of it were read surely, and this much of
                                        # its lines of words (a formula's pieces are never read surely, and need not be)
SAME = 0.6                              # of a region's text found in a kept problem's (or the other way): that problem again
NUMBERED = 0.65                         # how surely a region's first line has to be read for its number to be believed
ALIKE = 0.6                             # of a read line's characters found in a kept line: the same line
AGAIN = 4.0                             # s before another try where a try found no region
BEYOND = 3.0                            # print heights a region may reach under the sheet's last line (a figure there); no
                                        # more: below it are the monitor's edge, the desk
ON_SHEET = 0.5                          # of the target's box that lies on the sheet of paper under the gaze, when it is that sheet
KNOWN = 0.35                            # of a known problem's print read again where it should lie: less, and the page was turned
CHECKED = 8                             # lines of it that are read again for that
VAGUE = ("unclear", "nothing")          # what the paper model says of a surface it could not cut out cleanly (paper.py)
SCREENS = ("long", "lying", "dark", "coloured")     # ... and of a screen, a phone, a dark or coloured thing
MEMORY = 3.0                            # s of what the paper model said, look by look, that tell what is looked at (sheeted())
LATELY = 1.2                            # s: the last of them - a sheet nearly every one (SHEETS of them), and never a screen
SHEETS = 0.7
SCREENISH = 0.15                        # of all MEMORY s of them a screen at most
ON_SURFACE = 0.8                        # of a new problem's box on the sheet cut out under the gaze, at least
READABLE = 0.5                          # a sight of a problem can be read: this much of the characters of its lines of words, surely
RECHECK = 5.0                           # s between two askings whether the problem the gaze is in is still that problem
NUMBER = re.compile(r"^(?:문제)?[\[(<]?(\d{1,3})(?:[.)\]>]|번)")

# a look: phone time, share of the gaze on the target's text (None: glasses off), problem, how settled the gaze is on the
# text by then, share of the gaze on any text
Mark = collections.namedtuple("Mark", "t on key level raw", defaults=(None,))
# ... for the screen: also the lines found, and where the target is ((sheet box, [(key, box)]); None: none in sight)
Seen = collections.namedtuple("Seen", "t quads on key target", defaults=(None,))
# a problem: its key, what was read of it ("" none), its lines read surely, its picture (a gray one; None: none - yet, or
# let go), how sure the reading was, the phone time it was recognised, and what the choice of its picture came to (None:
# not made yet; True: the picture is a sight a person can read it by; False: no sight of it so far could be read)
Problem = collections.namedtuple("Problem", "key text lines image sure seen clear", defaults=(None,))
# a problem's region (roi()): the problem laid flat (H x W x 3), its lines there (N x 4 x 2), their numbers among the lines
# asked, its box in the picture (left, top, right, bottom), it lies wholly in the picture, and how the cut lies in the
# picture: (the flat view's points -> the picture's, the cut's box in the view) - for drawing it again, larger (steady.py)
Roi = collections.namedtuple("Roi", "cut lines members box whole frame", defaults=(None,))
# the problem the wearer is at (see the top): its key, the phone time they came to it, (no picture any more: None), the
# gaze then, the problem's box then (None: not known)
Record = collections.namedtuple("Record", "key t picture middle box")
# a look held of the problem the wearer is at (hold()): the phone time, the problem, the picture (H x W x 3; None once
# it is one of a stretch's side pictures) and its gray, the problem's box in it, a point in the problem (the gaze, where
# that is in it), how fast the box's print moved since the look before (px a second; None: the first), how much of the
# box lies in the picture (0-1), how fast the head turned then (deg/s, the glasses' gyro; None: not known)
Shot = collections.namedtuple("Shot", "t key picture gray box middle speed seen turn", defaults=(None,))
# a stretch of steady.STILL such looks: its middle look's phone time, the problem, the looks, which of them is the middle
# one, its unrest (the fastest step, px a second), and how it ranks among the stretches of that problem before any
# picture is made (large, sharp, calm, whole)
Stretch = collections.namedtuple("Stretch", "t key shots at unrest rank")
# a sight of a problem, finished (weighed()): the phone time it is of, the picture as it would be kept (gray, THUMB),
# the recogniser reads its print (READABLE), how much of the characters of its lines of words it read surely and how
# surely, how calm the stretch was that it is made of (its unrest in picture widths a second; None: one look, not
# known), how large and sharp it is, its text and its lines read surely, it has hardly any words (a figure, formulas),
# the problem lies wholly in it, what the language model said of its text (None: not asked; True: it can make the
# problem out; False: not), and how many pictures it is made of
# (no sight with the smear taken out by a model any more: tried 2026-12-06 night, taken out again that night - README)
Sight = collections.namedtuple("Sight", "t image clear share sure calm good words lines wordless whole sense used")


def fit(sight):
    """Whether a problem can be read again by a person from this sight of it (2026-12-06, the user: "핵심은 캡처된 이미지가
    사람이 봤을 때, 그 문제를 다시 읽을 수 있을 정도여야 해 ... 사람이 읽지 못할 수준의 글을 캡처해두는건 아무의미 없다"): the
    recogniser reads its print, or the language model made the problem out of its picture; where there are hardly any
    words to go by (a figure, formulas), a sight made of a still stretch."""
    if sight.clear or sight.sense is True:
        return True
    return bool(sight.wordless and sight.calm is not None and sight.calm <= STILLED)


def order(sight):
    """What one sight is weighed against another by, the better the larger: it can be read at all; the language model
    made its text out; the recogniser reads it; the problem is whole in it; it is made of a stretch of looks; how much
    was read and how surely; how calm that stretch was; how large and sharp it is."""
    return (fit(sight), sight.sense is True, bool(sight.clear), bool(sight.whole), sight.calm is not None,
            round(20 * sight.share * sight.sure), -(sight.calm or 0.0), sight.good)


class Maybe:
    """A region the gaze has come to: a problem once the gaze has stayed in it DWELL seconds (Reading.dwell()). found:
    its Roi in the picture of phone time t, the sheet (goal) `where` in that picture; key: the problem it is, where it
    is a known one's; box: where it lies on the sheet; since, last: the gaze is in it since, was last in it at."""

    def __init__(self, found, t, goal, where, key=None):
        self.found, self.t, self.goal, self.where, self.key = found, t, goal, where, key
        self.box = target.back(found.box, where)
        self.since = self.last = t
        self.busy = False


def curve(place):
    """The settled level 0-1 for `place` seconds along the curve (0..RISE): logarithmic, steep at its start."""
    return float(np.log1p(SHARP * min(max(place, 0.0), RISE) / RISE) / np.log1p(SHARP))


def uncurve(level):
    """The place along the curve (s) where it gives `level`: curve(uncurve(level)) == level."""
    return float(RISE * np.expm1(min(max(level, 0.0), 1.0) * np.log1p(SHARP)) / SHARP)


def plain(text):
    """A line as it is compared: without spaces, the letters OCR mixes up made one."""
    return re.sub(r"\s+", "", text).replace("×", "x").replace("X", "x").replace("－", "-").replace("—", "-")


def alike(read, kept):
    """How much of `read` (a line as just read, perhaps only a part of it) is found, in order, in the line `kept`: 0-1."""
    if not read:
        return 0.0
    blocks = difflib.SequenceMatcher(None, read, kept, autojunk=False).get_matching_blocks()
    return sum(block.size for block in blocks if block.size > 1) / len(read)


def beside(points, quads):
    """The distance of every point (M x 2) to the nearest of the rectangles `quads` (N x 4 x 2), in pixels."""
    if not len(quads):
        return np.full(len(points), np.inf)
    return distances(points, quads).min(1)


def distances(points, quads):
    """The distances of every point (M x 2) to every one of the rectangles `quads` (N x 4 x 2): M x N pixels."""
    centre = quads.mean(1)
    along, down = quads[:, 1] - quads[:, 0], quads[:, 3] - quads[:, 0]
    a, b = np.linalg.norm(along, axis=1) / 2, np.linalg.norm(down, axis=1) / 2
    along, down = along / np.maximum(2 * a, 1e-6)[:, None], down / np.maximum(2 * b, 1e-6)[:, None]
    off = points[:, None, :] - centre[None]
    u = np.maximum(np.abs((off * along[None]).sum(2)) - a[None], 0)
    v = np.maximum(np.abs((off * down[None]).sum(2)) - b[None], 0)
    return np.hypot(u, v)


def kind_of(surface):
    """What a surface the paper model told stands for (Reading.papered()): "sheet" - a sheet of paper, or what may be one
    (cut by the picture's edge) -, "screen" (SCREENS), or "vague" (not cleanly cut out, nothing, a letter or a key)."""
    if surface.paper is not False:
        return "sheet"
    return "screen" if surface.why in SCREENS else "vague"


def learnt(cutter, picture, gaze, view, level, region=None):
    """The problem's region as the fine-tuned model cuts it at the gaze (server_ocr/cutter.py: `cutter(picture, gaze)`),
    as a block of the sheet's flat view: where the picture's pixels it holds come to lie there (all but the outermost
    hundredth each way - a region is a stretch of a column, upright in that view), and the lines of text in that. None:
    the model gave nothing to go by, or what it gave holds no line - the rule is asked then (roi()), or under "ft",
    "det" the region as the picture shows it (bare()). region: what the model said already (roi(strict))."""
    try:
        if region is None:
            region = cutter(picture, (float(gaze[0]), float(gaze[1])))
        if region is None:
            return None
        points = np.asarray(view.to(region.points()), float).reshape(-1, 2)
        points = points[np.isfinite(points).all(1)]
        if len(points) < 20:
            return None
        high, wide = view.image.shape[:2]
        left, right = np.percentile(points[:, 0], (1, 99))
        top, bottom = np.percentile(points[:, 1], (1, 99))
        left, top = max(int(np.floor(left)), 0), max(int(np.floor(top)), 0)
        right, bottom = min(int(np.ceil(right)), wide), min(int(np.ceil(bottom)), high)
        if right - left < 8 or bottom - top < 8:
            return None
        middles = level.mean(1)
        inside = [m for m in range(len(level)) if left <= middles[m, 0] <= right and top <= middles[m, 1] <= bottom]
        if not inside:
            return None
        tall = float(np.median(np.linalg.norm(level[inside][:, 3] - level[inside][:, 0], axis=1)))
        down = sorted(inside, key=lambda m: middles[m, 1])  # row by row from the top (lines side by side - five choices
        rows = [[down[0]]]                                  # found as five boxes - are one row), each row from the left
        for m in down[1:]:
            if middles[m, 1] - middles[rows[-1][-1], 1] <= blocks.SAME_ROW * tall:
                rows[-1].append(m)
            else:
                rows.append([m])
        members = [m for row in rows for m in sorted(row, key=lambda m: middles[m, 0])]
        return blocks.Block((left, top, right, bottom), members, bool(region.whole), len(rows))
    except Exception:                                       # noqa: BLE001 - the rule, as before there was such a model
        return None


def roi(picture, quads, middle, cutter=None, strict=False):
    """The problem the gaze (x, y) is at in the picture (H x W x 3), among the lines of text `quads` found in it: Roi, or
    None. Only the sheet under the gaze is asked - the lines connected to the ones nearest the gaze, of their print, across
    the room left for working (target.SPACE, target.sheet()), and what lies among them: another window, a book beside it, a
    phone, the desk are not. That sheet is laid flat (flat.py: as seen
    from straight in front of it), the problem's region is found there (blocks.py: from its start to the next one, a
    figure between included; with a `cutter` - "ft" - as the fine-tuned model cuts it at the gaze: learnt()), and cut
    from that view: the problem upright, and nothing else. strict: only the model's region - where it gives none, there
    is none (the lines of text only lay it flat and are read: 2026-12-06 night, the user: "Ocr은 roi에 대한 보조
    수단정도인거야 이제"); else the rule stands in for it. Under strict the model is asked first, print under the gaze
    or none (since 2026-12-06 23:20, the user: "바꿔주고"): its region is the problem's whether the lines found lay it
    flat (flattened()) or not - then it is cut out as the picture shows it (bare())."""
    quads = np.asarray(quads, float).reshape(-1, 4, 2)
    gaze = np.asarray(middle, float)
    if not (strict and cutter is not None):
        return flattened(picture, quads, gaze, cutter, strict)
    try:
        asked = cutter(picture, (float(gaze[0]), float(gaze[1])))
    except Exception:                                       # noqa: BLE001 - as the model giving nothing
        asked = None
    if asked is None:
        return None
    try:
        found = flattened(picture, quads, gaze, cutter, strict, asked)
    except Exception:                                       # noqa: BLE001 - then as the picture shows it
        found = None
    return found if found is not None else bare(picture, quads, asked)


def bare(picture, quads, region):
    """The model's region as the picture shows it, where the lines of text found do not lay it flat (too few of them
    there, or none in it - a figure, print too small or smeared for the OCR): its box cut out of the picture as it is,
    and the lines found in it in reading order (perhaps none: the problem is named "캡처 n" then). None: too small."""
    points = np.asarray(region.points(), float).reshape(-1, 2)
    points = points[np.isfinite(points).all(1)]
    if len(points) < 20:
        return None
    height, width = picture.shape[:2]
    left, right = np.percentile(points[:, 0], (1, 99))
    top, bottom = np.percentile(points[:, 1], (1, 99))
    left, top = max(int(np.floor(left)), 0), max(int(np.floor(top)), 0)
    right, bottom = min(int(np.ceil(right)), width), min(int(np.ceil(bottom)), height)
    if right - left < 16 or bottom - top < 16:
        return None
    middles = quads.mean(1) if len(quads) else np.zeros((0, 2))
    members = [int(m) for m in np.nonzero((middles[:, 0] >= left) & (middles[:, 0] <= right)
                                          & (middles[:, 1] >= top) & (middles[:, 1] <= bottom))[0]]
    members = [members[i] for i in ordered(quads[members])] if members else []
    lines = quads[members] - (left, top) if members else np.zeros((0, 4, 2))
    return Roi(np.ascontiguousarray(picture[top:bottom, left:right]), lines, members, (left, top, right, bottom),
               bool(getattr(region, "whole", True)))


def flattened(picture, quads, gaze, cutter=None, strict=False, asked=None):
    """roi() by the lines of text found: the sheet under the gaze laid flat, the problem's region found there (asked:
    what the model said at the gaze already)."""
    if len(quads) < 2:
        return None
    apart = distances(gaze[None], quads)[0]
    boxes, heights = target.measures(quads)[:2]
    near = [int(i) for i in np.argsort(apart)[:5]]
    high = float(np.median(heights[near]))                  # the print there (a formula's box, or two lines found as one,
    seed = [i for i in near if abs(heights[i] / high - 1) <= target.LIKE and apart[i] <= 3 * high] or near[:1]     # is not it)
    lines, _, _ = target.sheet(quads, seed, down=target.SPACE)
    x0, y0, x1, y1 = target.bounds(boxes[lines])            # and what else lies among those lines: formulas, numbers
    middles = (boxes[:, :2] + boxes[:, 2:]) / 2
    lines = sorted(set(lines) | {int(i) for i in np.nonzero((middles[:, 0] >= x0) & (middles[:, 0] <= x1)
                                                            & (middles[:, 1] >= y0) & (middles[:, 1] <= y1))[0]})
    if len(lines) < 2:
        return None
    mine = quads[lines]
    view = flat.front(picture, mine, gaze)
    kept = [int(k) for k in view.kept]
    if len(kept) < 2:
        return None
    level = view.to(mine[kept])
    block = learnt(cutter, picture, gaze, view, level, asked) if cutter is not None else None
    if block is None and not (strict and cutter is not None):
        block = blocks.under(level, view.to(gaze), view.image)
    if block is None:
        return None
    high = float(np.median(np.linalg.norm(level[:, 3] - level[:, 0], axis=1)))      # no further than the sheet's text goes
    left, top, right, bottom = block.box                    # (a figure drawn on down: as far as BEYOND under its last line)
    left, top = max(left, int(np.floor(level[..., 0].min() - high))), max(top, int(np.floor(level[..., 1].min() - high)))
    right = min(right, int(np.ceil(level[..., 0].max() + high)))
    bottom = min(bottom, int(np.ceil(level[..., 1].max() + BEYOND * high)))
    if right - left < 4 or bottom - top < 4:
        return None
    cut = view.image[top:bottom, left:right]
    if not cut.size:
        return None
    corners = view.source(np.array([[left, top], [right, top], [right, bottom], [left, bottom]], float))
    height, width = picture.shape[:2]
    box = (int(max(np.floor(corners[:, 0].min()), 0)), int(max(np.floor(corners[:, 1].min()), 0)),
           int(min(np.ceil(corners[:, 0].max()), width)), int(min(np.ceil(corners[:, 1].max()), height)))
    members = [lines[kept[m]] for m in block.members]
    return Roi(cut, level[block.members] - (left, top), members, box, block.whole and view.has((left, top, right, bottom)),
               (view.source, (left, top, right, bottom)))


def ordered(quads):
    """The lines' numbers in reading order: column by column (a page set in two columns), each from the top."""
    if not len(quads):
        return []
    left, right = quads[:, :, 0].min(1), quads[:, :, 0].max(1)
    starts = np.sort(left)
    gaps = np.diff(starts)
    wide = right.max() - left.min()
    column = np.zeros(len(quads), int)
    if len(gaps) and gaps.max() > 0.3 * wide:               # two bunches of left edges, far apart
        edge = starts[gaps.argmax()] + gaps.max() / 2
        column = (left > edge).astype(int)
    tops = quads[:, :, 1].mean(1)
    return sorted(range(len(quads)), key=lambda i: (column[i], tops[i], left[i]))


def cover(lines, kept):
    """How much of the text `lines` (plain lines) is found in the lines `kept`, by its characters: 0-1."""
    whole = sum(len(line) for line in lines)
    if not whole or not kept:
        return 0.0
    return sum(len(line) * max(alike(line, other) for other in kept) for line in lines) / whole


def thumb(picture, most=THUMB):
    """A problem's picture as it is kept: gray, its longest side `most` pixels at most."""
    image = picture if isinstance(picture, Image.Image) else Image.fromarray(np.ascontiguousarray(picture))
    image = image.convert("L")
    if max(image.size) > most:
        image.thumbnail((most, most), Image.LANCZOS)
    return image


def legible(picture):
    """A problem's picture made easier to read (2026-12-05, the user: "캡쳐에서는 문제가 확실하게 보여야 해. 어떤 문제를
    못풀었는지"): gray; the paper's uneven light taken out - every place against the lightest of what is around it - so
    that the paper is white and the print dark; a little sharper. Nothing is added that the glasses did not see: print
    smeared in their picture stays smeared."""
    gray = np.asarray(Image.fromarray(np.ascontiguousarray(picture)).convert("L"), np.float32)
    span = max(15, min(gray.shape) // 10) | 1
    paper = ndimage.uniform_filter(ndimage.maximum_filter(gray, size=span, mode="nearest"), size=span, mode="nearest")
    flat = np.clip(gray / np.maximum(paper, 1.0), 0.0, 1.0)
    crisp = np.clip(flat + 0.7 * (flat - ndimage.gaussian_filter(flat, 1.2, mode="nearest")), 0.0, 1.0)
    dark = float(np.percentile(crisp, 1.0))
    out = np.clip((crisp - dark) / max(0.96 - dark, 0.05), 0.0, 1.0)
    return Image.fromarray(np.round(255 * out).astype(np.uint8))


def labels(problems):
    """What the problems the focus fell at are called on the results page and in what is saved of them: 문제 1, 문제 2, ...
    in the order they were come to (`seen`), with the sheet's own number where it was read ("문제 2 · 12번")."""
    ordered = sorted(problems, key=lambda problem: problem.seen)
    return {problem.key: f"문제 {n}" + (f" · {named(problem.key)}" if problem.key[:1].isdigit() else "")
            for n, problem in enumerate(ordered, 1)}


def named(key):
    """A problem as it is called on the screen: '12번' when its number was read, else as it was kept ('캡처 3')."""
    return f"{key.split('·')[0]}번" if key[:1].isdigit() else key


def short(key):
    """... and in a narrow place: '12', '#3'."""
    return key.split("·")[0] if key[:1].isdigit() else "#" + key.split()[-1]


class Reading:
    def __init__(self, threads=4, start=True, method="server"):
        self.threads, self.ocr, self.error = threads, None, None
        self.method = method if method in METHODS else "server"     # how the gaze is judged to be on text (see the top)
        self.remote = None                                  # remote.Ocr: the server's OCR, while "server" is chosen
        self.solving = False                                # 문제풀이: the page's problems are read, and the one under the gaze named
        self.textless = False                               # "det" (2026-12-08): no line of text is looked for or read - the
                                                            # detector's boxes alone are the work (the judge says so each look)
        self.link, self.closed = None, False
        self.lock = threading.Lock()
        self.busy = False                                   # a page is being read
        self.finding = False                                # the lines under the gaze are being read beside the looks ("rule")
        self.scalers = {}                                   # see pixels()
        self.paper = None                                   # what tells a sheet of paper from a screen (the server: paper.py)
        self.show = False                                   # the surface under the gaze is asked at every look, to be shown
        self.cutter = None                                  # "ft": what cuts a problem's region at the gaze (the server: cutter.py)
        self.grip = threading.Lock()                        # the looks held (shots, pool): hold() and finish()
        self.works, self.worker, self.age = queue.Queue(), None, 0     # the choosing of pictures, beside the looks (work())
        self.clear()
        if start:
            threading.Thread(target=self.work, name="reading", daemon=True).start()

    def clear(self):
        self.marks, self.problems = [], {}
        self.seen = None
        self.target = target.Target()                       # the sheet worked on: its text is what counts (target.py)
        self.checked = 0.0                                  # the phone time region() was last asked at (inquire())
        self.age += 1                                       # (what is still being chosen is of what is gone: work())
        self.maybe = None                                   # Maybe: a region the gaze has come to, not a problem yet (dwell())
        self.trail = collections.deque(maxlen=48)           # the last looks: (phone time, gaze x, y, where the sheet was - None:
                                                            # out of sight, False: there was none yet -, the sheet)
        self.chosen = {}                                    # {key: the phone time of the sight its picture is} (decide())
        self.shots = collections.deque(maxlen=steady.STILL)  # the last looks at the problem the wearer is at (hold())
        self.pool = []                                      # [Stretch]: the best stretches of them so far
        self.anchor = None                                  # (key, x, y): where in that problem's box the gaze last was (0-1)
        self.sights = {}                                    # {key: [Sight]}: the finished sights of each, the best first
        self.tried = set()                                  # (key, phone time) of the stretches a picture was made of
        self.faced = None                                   # (phone time, the surface the gaze was on at that look; None: not asked)
        self.verdicts = collections.deque(maxlen=64)        # (phone time, "sheet" | "screen" | "vague"): the surfaces told (papered())
        self.aimed = None                                   # (phone time, the gaze x, y in that look's picture): the last look's
        self.gazed = None                                   # the problem whose region the gaze is in at this look (None: none)
        self.current, self.claim, self.captures, self.kept = None, None, 0, 0  # claim: (a problem the gaze is in, since when)
        self.entered = []                                   # [(phone time, key)]: when the wearer came to each problem
        self.resting = self.rested = None                   # since when the gaze rests on text no problem is known at; last so
        self.kind = None                                    # ... on the target's text (True) or other text (False)
        self.wait = 0.0                                     # phone time before which no text is asked about again
        self.place, self.stepped = uncurve(BEGIN), None     # seconds along the settling curve (0..RISE); the last look's time
        self.fresh = None                                   # the phone time the level was put back to BEGIN at (anew())
        self.small = False                                  # (the print was too small to read the problems: not asked any more)
        self.sheet = False                                  # there is a target: a sheet is being worked on
        self.dropped = {}                                   # drops() as it was last asked
        self.record = None                                  # Record: the problem the wearer is at, as it was seen then
        self.falls = []                                     # [(phone time, key)]: the focus went under the bar at that problem
        self.counted = None                                 # the session the scores are of (its start); see scored()
        self.above = self.below = None                      # since when the score is at or over the bar; under it
        self.armed, self.falling = False, None              # the focus was there (a fall can come); the record as it went under
        self.low, self.lowkey = False, None                 # the focus has fallen and not come back yet; the problem last laid it at

    def attach(self, link):
        with self.lock:
            self.clear()
            self.link = link

    def detach(self):
        self.link = None                                    # what was read stays, for the results

    def restart(self):
        """초기화 (the main screen): everything read so far is let go - the target, its problems, what was held, the looks
        - and it all begins again from the next look. The link stays."""
        with self.lock:
            link = self.link
        self.clear()
        self.link = link

    def close(self):
        self.closed = True

    @property
    def engine(self):
        """What searches and reads the picture: the server's OCR (under "rule" too: the problems' regions); this computer's
        only while the server is not there (yet)."""
        remote = self.remote
        return remote if remote is not None and remote.ready else self.ocr

    def solve(self, on):
        """문제풀이 on or off. Off, no picture is kept of the problems and nothing is captured. Under "ft", "det" their
        regions are still recognised and the gaze in them is what the score is made of (2026-12-08); under the other ways,
        whether the gaze is on the target's text is all that is asked then."""
        self.solving = bool(on)
        if not self.solving:
            self.finish(self.current)
            self.current = self.claim = self.maybe = None

    @property
    def active(self):
        return bool(self.problems) or self.sheet

    # what the session and the screens ask --------------------------------------------------------------------------------------
    def share(self, a, b):
        """(share of the phone-time stretch a <= t < b the gaze was on text, the looks it rests on)"""
        with self.lock:
            on = [mark.on for mark in self.marks if a <= mark.t < b and mark.on is not None]
        return (float(np.mean(on)) if on else 0.0), len(on)

    def settled(self, t):
        """How settled the gaze was on the text at phone time t (0-1): the level of the last look before it. None when
        there was no look in the four seconds before (a whole page being read takes up to three), or the glasses were off
        the head then."""
        with self.lock:
            fresh = self.fresh
            for mark in reversed(self.marks):
                if mark.t <= t:
                    if t - mark.t > 4.0 or mark.on is None:
                        return None
                    return BEGIN if fresh is not None and mark.t < fresh <= t else mark.level
        return None

    def anew(self, t):
        """The session starts at phone time t (live.py): the settled level is put back to BEGIN, so that its first score
        is that - from there it rises and falls with the gaze as ever. The looks noted so far stay as they were."""
        with self.lock:
            self.place, self.stepped, self.fresh = uncurve(BEGIN), t, t

    def settle(self, t, on):
        """A look's step along the curve: forward for the time the gaze was on text since the last look, back for the time
        it was not (glasses off the head: not). Up, that is the logarithmic rise; down, the same curve the other way."""
        with self.lock:
            passed = min(max(t - self.stepped, 0.0), GAP) if self.stepped is not None else 0.0
            self.stepped = max(t, self.stepped) if self.stepped is not None else t
            self.place = min(RISE, max(0.0, self.place + (2.0 * (on or 0.0) - 1.0) * passed))
            return curve(self.place)

    def stays(self, a, b, focused=None):
        """What each problem took of the phone-time stretch a..b: [{"key", "problem", "at" s the wearer was at it (until the
        gaze was found on another), "on" s of that with the gaze on text, "focused" s of that the session counted as
        focused (focused(t) says so; None: not asked), "visits" times come to it, "first" s after a}] in the page's order.
        Time before the first problem was recognised belongs to none."""
        with self.lock:
            marks = [mark for mark in self.marks if a <= mark.t < b]
            known = dict(self.problems)
        out = {key: dict(key=key, problem=problem, at=0.0, on=0.0, focused=0.0, visits=0, first=None) for key, problem in known.items()}
        runs = []                                           # [key, seconds] of each stretch at one problem
        for mark, after in zip(marks, marks[1:] + [None]):
            step = min((after.t if after is not None else b) - mark.t, GAP)
            row = out.get(mark.key)
            if row is None:
                continue
            row["at"] += step
            row["on"] += step * (mark.on or 0.0)
            if focused is not None and focused(mark.t):
                row["focused"] += step
            if row["first"] is None:
                row["first"] = mark.t - a
            if runs and runs[-1][0] == mark.key:
                runs[-1][1] += step
            else:
                runs.append([mark.key, step])
        for key, seconds in runs:
            if seconds >= 3.0:
                out[key]["visits"] += 1
        return [row for row in out.values() if row["at"] > 0]

    def visits(self, a, b, least=3.0):
        """The phone-time stretch a..b in the order it went: [{"key", "start", "end" s after a, "on" the share of it the gaze
        was on text}] - every stretch of `least` seconds or more the wearer was at one problem (until the gaze was found on
        another). Stretches at the same problem that follow one another are one."""
        with self.lock:
            marks = [mark for mark in self.marks if a <= mark.t < b]
            known = set(self.problems)
        runs = []                                           # [key, start, end, s on text, s]
        for mark, after in zip(marks, marks[1:] + [None]):
            if mark.key not in known:
                continue
            step = min((after.t if after is not None else b) - mark.t, GAP)
            if runs and runs[-1][0] == mark.key:
                run = runs[-1]
                run[2], run[3], run[4] = mark.t + step, run[3] + step * (mark.on or 0.0), run[4] + step
            else:
                runs.append([mark.key, mark.t, mark.t + step, step * (mark.on or 0.0), step])
        out = []
        for key, start, end, on, seconds in runs:
            if seconds < least:
                continue
            if out and out[-1]["key"] == key:
                last = out[-1]
                last["on"] = (last["on"] * last["seconds"] + on) / (last["seconds"] + seconds)
                last["end"], last["seconds"] = end - a, last["seconds"] + seconds
            else:
                out.append(dict(key=key, start=start - a, end=end - a, on=on / seconds, seconds=seconds))
        return out

    def course(self, a, b, gap=2.0, left=3.0):
        """How the reading of the phone-time stretch a..b went, whatever the text was: {"looked": s with the glasses on,
        "on": s of that with the gaze on text, "longest": the longest stretch read on end (a look aside shorter than `gap`
        does not end it), "leaves": [(s after a, s long)] every time the gaze was off the text for `left` seconds or more,
        "runs": [(start, end, on text)] the whole of it in order, s after a}"""
        with self.lock:
            marks = [mark for mark in self.marks if a <= mark.t < b and mark.on is not None]
        runs = []                                           # [on text, start, end]
        for mark, after in zip(marks, marks[1:] + [None]):
            step = min((after.t if after is not None else b) - mark.t, GAP)
            on = mark.on >= 0.5
            if runs and runs[-1][0] == on and mark.t - runs[-1][2] <= GAP + 1e-6:
                runs[-1][2] = mark.t + step
            else:
                runs.append([on, mark.t, mark.t + step])
        joined = []                                         # a short look aside belongs to the reading around it
        for at, (on, start, end) in enumerate(runs):
            if not on and end - start < gap and joined and joined[-1][0] and at + 1 < len(runs) and runs[at + 1][0]:
                on = True
            if joined and joined[-1][0] == on and start - joined[-1][2] <= GAP + 1e-6:
                joined[-1][2] = end
            else:
                joined.append([on, start, end])
        return dict(looked=sum(end - start for _, start, end in runs), on=sum(end - start for on, start, end in runs if on),
                    longest=max((end - start for on, start, end in joined if on), default=0.0),
                    leaves=[(start - a, end - start) for on, start, end in joined if not on and end - start >= left],
                    runs=[(start - a, end - a, on) for on, start, end in joined])

    def captured(self):
        """The problems as they were captured, in the order they were read: [Problem] (its picture, text, time)."""
        with self.lock:
            return list(self.problems.values())

    def drops(self, a, tracker, segments, ended=False, least=2.0, piece=1.0):
        """Where the session's focus was low, and at which problem: {key: [(start, end) s after a]}. Every stretch of
        `least` seconds or more that the session counted as not focused (`segments`: [(start, end, focused)] s after a, as
        the results show them; the session's first stretch is its start, no fall) is laid at the problems the wearer was at
        during it: each from the moment it was recognised (come to) to the moment the next one was - a problem come back
        to counts again from then on. Pieces shorter than `piece` seconds are left out; time before the first problem
        belongs to none. Kept as `dropped`. ended: the session is over - the pictures of problems the focus did not fall
        at are let go. (`tracker` is not asked any more.)"""
        with self.lock:
            entered = sorted(self.entered, key=lambda item: item[0])
        out = {}
        for i, (start, end, focused) in enumerate(segments):
            if focused or i == 0 or end - start < least:
                continue
            for k, (since, key) in enumerate(entered):
                until = entered[k + 1][0] if k + 1 < len(entered) else float("inf")
                lo, hi = max(a + start, since), min(a + end, until)
                if hi - lo < piece:
                    continue
                spans = out.setdefault(key, [])
                if spans and abs(spans[-1][1] - (lo - a)) < 1e-6:          # the same problem again right after: one piece
                    spans[-1] = (spans[-1][0], hi - a)
                else:
                    spans.append((lo - a, hi - a))
        with self.lock:
            self.dropped = out
            if ended:
                for key, problem in list(self.problems.items()):
                    if key not in out and problem.image is not None:
                        self.problems[key] = problem._replace(image=None)
        return out

    # the looking ---------------------------------------------------------------------------------------------------------------
    def pixels(self, frame, kind):
        """The frame as an array - "gray": height x width, "rgb24": height x width x 3 - through a converter that is kept
        (one for each kind): a frame converted by itself makes its own every time, which takes longer than the converting."""
        scaler = self.scalers.get(kind)
        if scaler is None:
            from av.video.reformatter import VideoReformatter
            scaler = self.scalers[kind] = VideoReformatter()
        return scaler.reformat(frame, format=kind).to_ndarray()

    def work(self):
        last = None
        while not self.closed:
            started = time.monotonic()
            link, quick = self.link, self.method == "rule"
            if link is not None:
                try:
                    if self.ocr is None:
                        import ocr
                        self.ocr = ocr.Ocr(self.threads)
                    link.watch()                            # the picture is wanted whether or not a screen shows it
                    held = link.frame
                    if held is not None and held is not last and held[0] is not None:
                        last = held
                        self.look(link, held[0], held[1], quick=quick)
                except Exception as error:                  # noqa: BLE001 - the next look may do better
                    self.error = repr(error)
            period = QUICK if quick else FAST if self.engine is not self.ocr else PERIOD
            time.sleep(max(0.02, period - (time.monotonic() - started)))

    def look(self, link, t, frame, identify=False, quick=None):
        quick = self.method == "rule" if quick is None else quick
        goal = self.target
        with link.lock:
            recent = list(link.recent)[-240:]
        gaze = np.array([(x, y) for at, x, y, worn in recent if worn and abs(at - t) <= NEAR], float).reshape(-1, 2)
        if not len(gaze):                                   # the glasses are off the head, or the gaze has not come yet
            return self.note(link, Mark(t, None, self.current, self.settle(t, None)), np.zeros((0, 4, 2)), goal.shown())
        middle = np.median(gaze, axis=0)
        gray, picture = self.pixels(frame, "gray"), None
        if quick:                                           # by rule, from the light and dark around the gaze
            reach = TOLERANCE * gray.shape[1]
            hits, quads = rules.judge(gray, gaze, reach, each=True)
        elif self.textless:                                 # "det": no lines are looked for (2026-12-08) - the detector's
            picture = self.pixels(frame, "rgb24")           # boxes alone are the work, and print under the gaze is not told
            reach = TOLERANCE * picture.shape[1]
            quads, hits = np.zeros((0, 4, 2)), np.zeros(len(gaze), bool)
        else:                                               # against the lines of text found in the whole picture
            picture = self.pixels(frame, "rgb24")
            reach = TOLERANCE * picture.shape[1]
            quads = self.find(picture, middle)
            hits = beside(gaze, quads) <= reach
        raw = float(np.mean(hits))
        goal.follow(gray, t)                                # where the target is in this picture
        key = self.gazed = None
        if goal.ready:                                      # only the target's text counts - and its problems' regions, text
            near = hits if quick else hits | rules.judge(gray, gaze, reach, each=True)[0]     # or not (a figure); print
            on = float(np.mean((near | goal.within(gaze, reach)) & goal.inside(gaze, reach)))     # too faint for the search
        else:                                               # no sheet yet: any print counts
            on = raw
        regional = self.cutter is not None                  # "ft-SAM", "D-FINE": the problems are the model's regions, the
        surface = None                                      # text only helps (see the top) - solving or not, since 2026-12-08
                                                            # (solving keeps their pictures: hold()); the paper model is the
                                                            # gate on candidates there under "ft" (server_ocr/judging.py)
        asked = self.paper is not None and (on > 0 or raw > 0 or self.show or regional)
        if asked and regional and goal.ready and goal.at(middle, reach, self.current) is not None:
            asked = False                                   # (under "ft", "det": only while the gaze is at no recognised
                                                            # problem, where a candidate may be taken)
        if asked:                                           # under "sam": what the gaze is on,
                                                            # at every look on any print (or that is shown: 분석용 모드;
                                                            # under "ft", "det" at every look, print or not) - since
            surface = self.surface(picture if picture is not None else self.pixels(frame, "rgb24"), middle, None if quick else quads)
            self.heard(t, surface)                          # 2026-12-06 on other print as well: what it said of a screen
        off = surface is not None and surface.paper is False and surface.why not in VAGUE     # is remembered (papered())
        if self.paper is not None and self.screened(t):    # ... and where it has said "a screen" more often than not of
            off = True                                      # late, the look it said "a page" between is no sheet either
        if off:                                             # a screen, a phone, a dark thing: its print is never the work,
            on = 0.0                                        # wherever the sheet is said to be
        self.faced, self.aimed = (t, surface), (t, (float(middle[0]), float(middle[1])))
        with self.lock:
            self.trail.append((t, float(middle[0]), float(middle[1]), goal.where if goal.ready else False, goal))
        if goal.ready and (self.solving or regional) and not off:      # (under "ft", "det" the problems are told solving
            key = self.gazed = goal.at(middle, reach, self.current)     # or not - the score is made of them; solving
            shown = goal.shown()                            # only keeps their pictures: hold() - 2026-12-08)
            if self.come(key, t):                           # at another problem now (the gaze DWELL seconds in its region)
                self.remember(link, key, t, None, middle, dict(shown[1]).get(key) if shown else None)
                self.checked = 0.0
            if key is not None and self.paper is not None and not regional and t - self.checked >= RECHECK:
                self.inquire(link, t, frame, gray, picture, middle, t, surface, key)       # under "sam": is it that problem
                                                            # still, or was the page turned where it lay (region())
            self.dwell(link, t, middle, reach)              # a region the gaze has come to: a problem after DWELL seconds
            if self.solving:
                self.hold(link, t, picture if picture is not None else self.pixels(frame, "rgb24"), gray, middle, key, shown)
            else:
                with self.grip:
                    self.shots.clear()
        else:
            self.maybe = None
            with self.grip:
                self.shots.clear()
        if off:
            self.resting = None
        else:
            if not regional:
                sheet = None
            elif self.paper is not None:                    # (a sheet told by the paper model, look after look)
                sheet = self.papered(t)
            else:                                           # wherever the gaze rests: the model is asked there, print under
                sheet = True                                # it or none, on the sheet or not (2026-12-06 23:20, the user:
                                                            # "바꿔주고" - until then print under the gaze, or the gaze on
                                                            # the sheet worked on, had to be found first)
            self.rest(link, t, frame, gray, picture, middle, raw, on, key, surface, sheet)
        if regional:                                        # the work is the problems the model found, and nothing else
            on = 0.0 if off or not goal.ready else float(np.mean(goal.within(gaze, reach) & goal.inside(gaze, reach)))
        self.note(link, Mark(t, on, self.current, self.settle(t, on), raw), quads, goal.shown())

    def come(self, key, t, now=False):
        """The gaze is in the region of problem `key` (None: of none) at phone time t: the wearer is at it once that has
        lasted SWITCH seconds (now: at once - it has, dwell()). True: the wearer has come to it (another problem than
        before) - and with that the looks held of the problem before are what its picture is chosen from (finish())."""
        if key is None or key == self.current:
            self.claim = None
            return False
        if not now and (self.claim is None or self.claim[0] != key):
            self.claim = (key, t)
            return False
        if now or t - self.claim[1] >= SWITCH:
            since = t if now else self.claim[1]
            before, self.current, self.claim = self.current, key, None
            with self.lock:
                self.entered.append((since, key))
            self.finish(before)
            return True
        return False

    def remember(self, link, key, t, picture, middle, box):
        """The wearer has come to problem `key`: noted - the phone time, the gaze, the problem's box then (None: not
        known) - for where the focus falls (scored()). (Until 2026-12-06 the picture of that moment was held here, and
        the problem captured from it; now its picture is chosen among all the looks at it: hold().)"""
        with self.lock:
            if self.link is link:
                self.record = Record(key, t, picture, (float(middle[0]), float(middle[1])), box)

    # a region becomes a problem ------------------------------------------------------------------------------------------------
    def arrived(self, maybe, reach):
        """Since when the gaze has been in the region `maybe` (found only now, PROBE seconds and a search after it came
        there): back along the last looks, as long as it lay in the region without a break. (Before there was a sheet -
        the first region - the sheet is taken to have lain where it lies in the region's picture: the gaze was resting.)"""
        with self.lock:
            trail = list(self.trail)
        since = maybe.t
        for at, x, y, where, goal in reversed(trail):
            if at >= since:
                continue
            if goal is not maybe.goal or where is None or since - at > GAP:
                break
            x0, y0, x1, y1 = target.place(maybe.box, maybe.where if where is False else where)
            if not (x0 - reach <= x <= x1 + reach and y0 - reach <= y <= y1 + reach):
                break
            since = at
        return since

    def dwell(self, link, t, middle, reach):
        """The region the gaze has come to (self.maybe: region() found it) at this look. The gaze in it still: once it has
        stayed DWELL seconds, the region is a problem (confirm(), beside the looks). Out of it for LEAVE seconds: it is let
        go, and nothing was a problem. 2026-12-06, the user: "문제 구역은 SAM-ft 기반이면 SAM-ft를 기반으로 그 영역에 눈이
        2초 이상 머물면 문제로 인식하는거야. 그리고 OCR 기반도 같은 방식이고" (until then a rest of 1.5 s on text made a
        problem of whatever region was then found under the gaze)."""
        maybe = self.maybe
        if maybe is None:
            return
        goal = self.target
        if maybe.goal is not goal:                          # (the page was turned, 초기화)
            self.maybe = None
            return
        where = goal.where
        if where is not None:
            x0, y0, x1, y1 = target.place(maybe.box, where)
            if x0 - reach <= middle[0] <= x1 + reach and y0 - reach <= middle[1] <= y1 + reach:
                maybe.last = t
        if maybe.busy:
            return
        if t - maybe.last > LEAVE:
            self.maybe = self.resting = None
        elif maybe.last - maybe.since >= DWELL:
            maybe.busy = True
            threading.Thread(target=self.confirm, args=(maybe, link), name="reading-problem", daemon=True).start()

    def confirm(self, maybe, link):
        """The gaze has stayed DWELL seconds in the region `maybe`: it is a problem. A new one is read as far as it can be
        and named (keep() - whether its print could be read does not decide this: that is asked of its picture, later),
        and the sheet keeps where it lies; a known one's region found again (beside its box) is that problem. The wearer
        is at it from the moment the gaze came into it, and the sight it was found by is its first (first())."""
        try:
            goal, found, key = maybe.goal, maybe.found, maybe.key
            if key is None:
                key = self.keep(found, maybe.last, link, goal)
                if key is None:
                    return
                goal.add(key, found.box, maybe.where)
                if self.solving:                            # (its picture: only while problems are solved - 2026-12-08)
                    self.later(self.first, key, found, maybe.t)
            elif self.cutter is not None:                   # "ft", "det": a known problem the model cut again beside where
                goal.put(key, found.box, maybe.where)       # the sheet's place put it - its region is where the model sees it
            with self.lock:
                if self.link is not link or self.target is not goal:       # (초기화 meanwhile: restart())
                    return
            self.relabel(maybe.since, key)
            if self.come(key, maybe.since, now=True):
                left, top, right, bottom = found.box
                self.remember(link, key, maybe.since, None, ((left + right) / 2, (top + bottom) / 2), found.box)
        except Exception as error:                          # noqa: BLE001 - the gaze still there, it is asked about again
            self.error = repr(error)
        finally:
            if self.maybe is maybe:
                self.maybe = None

    # the looks held of a problem, and its picture chosen from them --------------------------------------------------------------
    def hold(self, link, t, picture, gray, middle, key, shown):
        """A look while the wearer is at a problem (self.current) that lies in the picture, at least half of it - the gaze
        in its region or not (writing under it, the head is as still as it gets): it is held with the few before it
        (steady.STILL), with how fast the problem's place has moved in the picture since the one before. Every such
        stretch of looks is weighed as it comes - how large and sharp the problem is in its middle picture, how calm
        the stretch, how much of the problem is in sight - and the POOL best of them (APART seconds apart) are kept with
        their pictures; of the others nothing is kept. So every look at the problem is weighed, from the moment it is
        recognised to the moment the next one is, or the focus falls (finish()) - and what is held at any time is a few
        dozen megabytes, not the minutes of pictures themselves. (key: the problem whose region the gaze is in.)"""
        with self.grip:
            shots, current = self.shots, self.current
            box = dict(shown[1]).get(current) if shown and current is not None else None
            height, width = gray.shape[:2]
            seen = 0.0
            if box is not None:
                whole = max(target.area(box), 1.0)
                box = (max(int(box[0]), 0), max(int(box[1]), 0), min(int(np.ceil(box[2])), width), min(int(np.ceil(box[3])), height))
                seen = min(target.area(box) / whole, 1.0)
            if box is None or box[2] - box[0] < 48 or box[3] - box[1] < 48 or seen < 0.5:
                shots.clear()
                return
            wide, high = box[2] - box[0], box[3] - box[1]
            if key == current:                              # a point in the problem, for finding its region again (sight()):
                self.anchor = (current, (float(middle[0]) - box[0]) / wide, (float(middle[1]) - box[1]) / high)     # the gaze -
            fx, fy = self.anchor[1:] if self.anchor is not None and self.anchor[0] == current else (0.5, 0.3)      # or where
            point = (box[0] + min(max(fx, 0.05), 0.95) * wide, box[1] + min(max(fy, 0.05), 0.95) * high)          # it last was
            last = shots[-1] if shots else None
            if last is not None and (last.key != current or not 0 < t - last.t <= GAP):
                shots.clear()
                last = None
            speed = None
            if last is not None:
                dx, dy, sure = steady.moved(last.gray, gray, box)
                speed = float(np.hypot(dx, dy)) / (t - last.t) if sure >= steady.SURE else float("inf")
            turn = link.turn(t) if hasattr(link, "turn") else None     # the gyro (2026-12-06 night, the user: "넣어주고")
            shots.append(Shot(t, current, picture, gray, box, point, speed, seen, turn))
            if len(shots) < steady.STILL:
                return
            stretch = list(shots)
            unrest = max(shot.speed for shot in stretch[1:])
            if not np.isfinite(unrest):
                return
            turns = [shot.turn for shot in stretch if shot.turn is not None]
            spin = max(turns) if turns else None            # the fastest the head turned in the stretch, as the gyro says
            at = len(stretch) // 2
            mid = stretch[at]
            left, top, right, bottom = mid.box
            part = mid.gray[top:bottom:2, left:right:2].astype(np.int16)
            sharp = float(np.abs(np.diff(part, axis=1)).mean() + np.abs(np.diff(part, axis=0)).mean())
            rank = sharp * float(np.sqrt(part.size)) * mid.seen ** 2 / (1.0 + (unrest / (STILLED * width)) ** 2)
            if spin is not None:                            # the picture's own steps between looks miss a turn and back
                rank /= 1.0 + (spin / TURNED) ** 2          # between them, and the smear within one look's exposure
            near = [one for one in self.pool if abs(one.t - mid.t) < APART]
            if near and rank <= max(one.rank for one in near):
                return
            held = Stretch(mid.t, current, [shot if n == at else shot._replace(picture=None) for n, shot in enumerate(stretch)],
                           at, unrest, rank)
            self.pool = [one for one in self.pool if not any(one is other for other in near)] + [held]
            if len(self.pool) > POOL:
                del self.pool[min(range(len(self.pool)), key=lambda n: self.pool[n].rank)]

    def finish(self, key, keep=False):
        """The looks held of problem `key` so far are what its picture is chosen from now, beside the looks (choose()):
        the next problem was recognised, or the focus fell - 2026-12-06, the user: "캡처는 문제로 인식된 상황에 대해서 다음
        문제가 인식 되거나, 혹은 몰입도가 떨어지기 전까지에 대해서 모든 프레임을 들고 있다가. 가장 선명한 상태를 골라야 해".
        What is held begins anew (keep: it stays - the results are opened while the wearer is still at the problem)."""
        with self.grip:
            pool = [one for one in self.pool if one.key == key]
            if not keep:
                self.pool = []
                self.shots.clear()
        if key is not None and pool:
            self.later(self.choose, key, pool, self.link)

    def later(self, job, *args):
        """`job(age, *args)` beside the looks: one at a time, in the order asked (a picture made and read takes a second
        or two). What was asked before 초기화 is not done after it (age)."""
        self.works.put((self.age, job, args))
        with self.lock:
            if self.worker is None or not self.worker.is_alive():
                self.worker = threading.Thread(target=self.labour, name="reading-pictures", daemon=True)
                self.worker.start()

    def labour(self):
        while not self.closed:
            age, job, args = self.works.get()
            try:
                if age == self.age:
                    job(age, *args)
            except Exception as error:                      # noqa: BLE001 - that picture is not made; the next may be
                self.error = repr(error)
            finally:
                self.works.task_done()

    def first(self, age, key, found, t):
        """The sight a problem was recognised by - one look's, the head perhaps still on its way: a sight of it like the
        others (weigh()), and its picture until a stretch of looks gives a better one, if it can be read at all."""
        sight = self.weighed(found, t)
        if sight is not None:
            self.weigh(age, key, [sight])

    def choose(self, age, key, pool, link):
        """The picture of problem `key` chosen among the stretches of looks held of it (`pool`): of the TRIED best a
        picture is made (sight(): the looks laid over one another, enlarged) and read, and those are weighed with the
        sights of it there are already (weigh(): can it be read; how much, how surely; how calm). 2026-12-06, the user:
        "프레임 내에서 OCR이 명확한지, LLM이 읽을 수 있는지, 프레임 사이의 움직임이 가장 적은지에 대한 판단을 기준으로 캡처를
        백에서 진행" (the language model's word comes with the results: sensed())."""
        made, done = [], 0
        ranked = sorted(pool, key=lambda one: one.rank, reverse=True)
        for stretch in ranked:
            if done >= TRIED or age != self.age:
                break
            if (key, stretch.t) in self.tried:
                continue
            self.tried.add((key, stretch.t))
            sights = self.sight(key, stretch)
            if sights:
                made += sights
                done += 1
        self.weigh(age, key, made, judged=True)

    def sight(self, key, stretch):
        """The sight of problem `key` made of a stretch of looks: the problem's region found in the middle picture as ever
        (roi() - under "sam" among what is printed on the sheet under the gaze only), the other pictures laid over that
        one and all drawn into the region's flat view, enlarged (steady.fused()); read, and weighed (weighed()). [] :
        nothing came of it (no region there, not that problem's)."""
        shots, at = stretch.shots, stretch.at
        shot = shots[at]
        quads, _ = self.engine.find(shot.picture)
        surface = self.surface(shot.picture, shot.middle, quads)
        if surface is not None and surface.paper is False:
            if surface.why not in VAGUE:                    # (no sheet at that point of that picture)
                return []
            surface = None
        if surface is not None:
            quads = quads[surface.holds(quads)]
        found = roi(shot.picture, quads, shot.middle, self.cutter)
        if found is None or found.frame is None or not len(found.lines):
            return []
        if target.common(found.box, shot.box) < 0.5 * max(min(target.area(found.box), target.area(shot.box)), 1.0):
            return []                                       # (it has to be that problem: most of it in its box)
        source, frame = found.frame
        tall = float(np.median(np.linalg.norm(found.lines[:, 3] - found.lines[:, 0], axis=1)))
        up = steady.enlarged(tall, max(found.cut.shape[:2]))
        kept = [n for n, one in enumerate(shots) if n == at or one.turn is None or one.turn <= TURNED]      # (a picture the
        gray, used = steady.fused([shots[n].gray for n in kept], kept.index(at), source, frame, found.box, up)  # gyro says
                                                                                    # was taken turning fast is not laid in)
        clean = found._replace(cut=np.repeat(gray[:, :, None], 3, axis=2), lines=(found.lines + 0.5) * up - 0.5, frame=None)
        sight = self.weighed(clean, shot.t, stretch.unrest / shot.gray.shape[1], used)
        if sight is None:
            return []
        self.made(key, sight, stretch, up)
        return [sight]

    def made(self, key, sight, stretch, up):
        """A sight of problem `key` was made of a stretch of looks (sight()): the server's judge writes it to its log."""

    def weighed(self, found, t, calm=None, used=1):
        """A sight of a problem (found: its Roi) as it is weighed against the others: Sight - its picture as it would be
        kept (legible(), thumb()), and what the recogniser reads of its lines of words (the first LINES; a formula's
        pieces are never read surely, and are not asked). None: there is nothing to it."""
        gray = np.asarray(Image.fromarray(np.ascontiguousarray(found.cut)).convert("L"), np.float32)
        if gray.shape[0] < 8 or gray.shape[1] < 8:
            return None
        sharp = float(np.abs(np.diff(gray, axis=1)).mean() + np.abs(np.diff(gray, axis=0)).mean())
        good = sharp * float(np.sqrt(gray.size)) * (1.0 if found.whole else 0.6)
        lines = found.lines[:LINES]
        try:
            texts = self.lines_read(found.cut, lines) if len(lines) else []
        except Exception as error:                          # noqa: BLE001 - then nothing of it is known to be read
            self.error, texts = repr(error), []
        wordy = [(plain(text), sure) for text, sure in texts if len(plain(text)) >= 4]
        mine = [line for line, sure in wordy if sure >= SURE]
        every, read = sum(len(line) for line, _ in wordy), sum(len(line) for line in mine)
        share = read / every if every else 0.0
        sure = float(np.mean([sure for _, sure in wordy if sure >= SURE])) if mine else 0.0
        words = "\n".join(text.strip() for text, sure in texts if sure >= SURE and text.strip())
        try:
            image = thumb(legible(found.cut))
        except Exception as error:                          # noqa: BLE001 - then as it was cut
            self.error, image = repr(error), thumb(found.cut)
        return Sight(t, image, read >= ENOUGH and share >= READABLE, share, sure, calm, good, words, mine, every < ENOUGH,
                     bool(found.whole), None, used)

    def weigh(self, age, key, made, judged=False):
        """The sights `made` of problem `key` join the ones kept of it - the SIGHTS best stay (order()) - and its picture
        is the best of them (decide())."""
        with self.lock:
            if age != self.age or key not in self.problems:
                return
            self.sights[key] = sorted(self.sights.get(key, []) + list(made), key=order, reverse=True)[:SIGHTS]
        self.decide(key, judged)

    def sensed(self, key, told):
        """What the language model said of the sights of problem `key` - told: {a sight's phone time (to the ms): it made
        the problem out of that sight's picture} - and the choice made again with that. (Since 2026-12-07 the model is
        shown each sight's picture - judging.Judge.sight - by the program that has the connection to it; until then it
        was given only what the recogniser had read from it.)"""
        with self.lock:
            sights = self.sights.get(key)
            if not sights:
                return
            self.sights[key] = sorted([sight._replace(sense=told.get(round(sight.t, 3), sight.sense)) for sight in sights],
                                      key=order, reverse=True)
        self.decide(key, judged=True)

    def decide(self, key, judged=False):
        """The picture of problem `key` is the best sight of it so far (order()) - if a person can read the problem
        again from it (fit()). If not, the problem has no picture: one nobody can read is worth nothing (the user,
        2026-12-06), and once the choice was made among the looks at it (judged) that is said (unread()). Where the
        sight's text is more than what was known of the problem, that is its text from now on (reread())."""
        with self.lock:
            known, sights = self.problems.get(key), self.sights.get(key) or []
            best = sights[0] if sights else None
            if known is None:
                return
            if best is None or not fit(best):
                if not judged or known.clear is not None:
                    return
                self.problems[key], best, reread = known._replace(clear=False), None, False
            elif self.chosen.get(key) == best.t and known.image is not None:
                return
            else:
                text, lines, sure = known.text, known.lines, known.sure
                read = sum(len(line) for line in best.lines)
                if (read >= ENOUGH and best.share >= MOSTLY and read >= 1.15 * sum(len(line) for line in known.lines) + 5
                        and not (known.lines and cover(known.lines, best.lines) < KNOWN)):
                    text, lines, sure = best.words, best.lines, best.sure
                self.problems[key] = known._replace(image=best.image, clear=True, text=text, lines=lines, sure=sure)
                self.chosen[key] = best.t
                reread = text != known.text
        if best is None:
            return self.unread(key)
        if reread:
            self.reread(key)
        self.took(key, best)

    def took(self, key, sight):
        """Problem `key` has a picture now, or a better one (decide()): the server's judge tells the program."""

    def unread(self, key):
        """No sight of problem `key` could be read (decide()): the server's judge tells the program."""

    def reread(self, key):
        """Problem `key` has another text now (decide()): the server's judge tells the program."""

    # where the focus fell ------------------------------------------------------------------------------------------------------
    def scored(self, t, score, bar, origin):
        """The session's score at phone time t (live.py, every time one is made; origin: the session's start). When it has
        been at or over the bar for BLIP seconds and then goes under it for BLIP seconds, the focus fell: at the problem
        the wearer was at as the score went under (self.record then) - the looks held of that problem until now are
        what its picture is chosen from (finish())."""
        if origin != self.counted:
            self.counted, self.above, self.below, self.armed, self.falling = origin, None, None, False, None
            self.low, self.lowkey = False, None
        if score == score and score >= bar:
            self.below, self.low = None, False
            self.above = t if self.above is None else self.above
            self.armed = self.armed or t - self.above >= session.BLIP
            return
        self.above = None
        if self.below is None:
            self.below, self.falling = t, (self.record if self.armed else None)
        record, since = None, None
        if self.armed and t - self.below >= session.BLIP:
            self.armed, self.low, record, since = False, True, self.falling, self.below
        elif self.low:                                      # still low, and the wearer has come to another problem: low there
            held = self.record                              # too, once it has lasted BLIP seconds
            if held is not None and held.key != self.lowkey and t - max(self.below, held.t) >= session.BLIP:
                record, since = held, max(self.below, held.t)
        if record is not None:
            self.lowkey = record.key
            with self.lock:
                self.falls.append((since, record.key))
            if record.key == self.current:
                self.finish(record.key)

    def rest(self, link, t, frame, gray, picture, middle, raw, on, key, surface=None, sheet=None):
        """When the gaze has rested on text that is no known problem's - PROBE seconds on text of the target where no
        problem is known yet (문제풀이), REST seconds on text off the target, or on any text while there is no target -
        what text it is is asked, on a thread of its own (region(): the region under the gaze, a problem once the gaze
        has stayed in it - dwell()). Not while such a region is waited in already. sheet: under "ft", "det" - the gaze
        is on print or on the sheet worked on (with a paper model: it has said, look after look, a sheet of paper -
        papered()): that is the rest, text under the gaze or not (the model's region is asked; the text found only helps
        - 2026-12-06 night, the user: "Ocr은 roi에 대한 보조 수단정도인거야 이제")."""
        goal = self.target
        if sheet is None:
            wanted = raw >= 0.5 and key is None and self.maybe is None and (self.solving or not goal.ready or on < 0.5)
        else:
            wanted = sheet and key is None and self.maybe is None
        if not wanted:
            if self.rested is not None and t - self.rested > GAP:
                self.resting = None
            return
        kind = on >= 0.5 if sheet is None else True         # the target's text, or other text: a rest on each is its own
        if self.resting is None or kind != self.kind or (self.rested is not None and t - self.rested > GAP):
            self.resting, self.kind = t, kind
        self.rested = t
        if t - self.resting < (PROBE if (goal.ready and kind) or sheet is not None else REST) or t < self.wait:
            return
        self.inquire(link, t, frame, gray, picture, middle, self.resting, surface)

    def inquire(self, link, t, frame, gray, picture, middle, since, surface=None, expect=None):
        """region() for this look, on a thread of its own; one at a time (while one is at it, this one is not asked).
        surface: what the gaze was told to be on at this look, if it was asked; expect: the problem the gaze is in by the
        sheet's place - asked whether it is that problem still (under "sam": the page turned), and no other problem is
        made of the asking."""
        if self.busy:
            return
        self.busy, self.checked = True, t
        rgb = picture if picture is not None else self.pixels(frame, "rgb24")
        threading.Thread(target=self.region, args=(rgb.copy(), gray.copy(), t, link, (float(middle[0]), float(middle[1])),
                                                    since, surface, expect), name="reading-region", daemon=True).start()

    def region(self, picture, gray, t, link, middle, since, surface=None, expect=None):
        """The text the gaze has rested on since `since`: the problem's region of it under the gaze (roi()), and whose it
        is - the target (it begins here when there is none), the target's further text (it joins), or other text (nothing
        is done with it, and it is not asked about again for FOREIGN seconds). On the target while problems are solved: the
        region is one the gaze has come to (self.maybe) - a problem, a new one or a known one's found again, once the gaze
        has stayed in it DWELL seconds (dwell(), confirm()); not before. Where the surface under the gaze is told (the
        server's judge), that says which sheet it is: see the top."""
        try:
            goal = self.target
            paper = self.paper
            if paper is not None and not paper.ready and not paper.failed:     # the model is still being loaded: a moment
                self.wait = t + 1.0
                return
            reach = TOLERANCE * picture.shape[1]
            quads = np.zeros((0, 4, 2)) if self.textless else self.engine.find(picture)[0]     # ("det": no lines, 2026-12-08)
            if surface is None:
                surface = self.surface(picture, middle, quads)      # what the gaze is on; None: not told here
                self.heard(t, surface)
            if surface is not None:
                self.surfaced(surface)
            if surface is not None and surface.paper is False and surface.why not in VAGUE:
                if goal.ready and surface.why in ("lying", "long") and goal.inside(np.array([middle]), reach)[0]:
                    goal.lose(t + FOREIGN)                  # print on what is no sheet of paper - a screen, a phone: never the
                self.wait, self.resting = t + FOREIGN, None        # work (and the sheet is not here: it was "found" on a screen)
                return
            if surface is not None and (surface.paper is False or not self.papered(t)):
                self.wait = t + NOT_YET                     # Not cleanly cut out, or not told "a sheet" look after look: no
                return                                      # sheet, no problem - asked again in a moment (until 2026-12-06 such
                                                            # a surface was let go, and the rest went on as without the model:
                                                            # the user, that day: "지금 그냥 모니터를 보고 있는 경우에서도 문제
                                                            # 인식을 잡으려고 하는 경향이 있는 것 같아 ... SAM을 통과한 상태에서
                                                            # 그 적용되어야 하는데")
            if surface is not None:
                quads = quads[surface.holds(quads)]         # what is printed on that sheet, and nothing beside or behind it
            regional = self.cutter is not None              # "ft", "det": the model's region or none (solving or not)
            found = roi(picture, quads, middle, self.cutter, strict=regional)
            if found is not None and surface is not None and surface.covers(found.box) < ON_SURFACE:
                found = None                                # a region reaching off that sheet (a window and the screen around
            if found is not None:                           # it, cut as one problem): not a problem of it
                x0, y0, x1, y1 = found.box
                if not (x0 - reach <= middle[0] <= x1 + reach and y0 - reach <= middle[1] <= y1 + reach):
                    found = None                            # the gaze is not on a problem's text (a title, a page number)
            if found is None:
                self.wait = t + (AGAIN_ON_SHEET if regional else AGAIN)
                return
            if not goal.ready:                              # the first text the gaze came to rest on: the target
                goal.start(gray, t, quads, found.members, found.box if regional else None)
                where, whose = (1.0, 0.0, 0.0), "in"
                self.sheet = True
                self.sheeted(picture, goal, where)
                turned = True
            elif regional:                                  # "ft", "det" (2026-12-06 23:20): the model said a problem is
                turned = False                              # here - the sheet holds it, grows to it, or (not in sight:
                where = goal.locate(gray)                   # another sheet, the page turned) begins anew with it
                if where is None:
                    goal, where, turned = self.turn(goal, gray, t, quads, found.members, found.box), (1.0, 0.0, 0.0), True
                    self.sheeted(picture, goal, where)
                elif not goal.holds(found.box, where):
                    goal.grow(gray, found.box, where)
                    self.sheeted(picture, goal, where)
                whose = "in"
            else:
                turned = False
                where = goal.locate(gray)
                whose = goal.fits(quads, found.members, where) if where is not None else None
                if surface is not None:                     # a sheet of paper: the one worked on, if that lies on it - and
                    there = where is not None and surface.covers(target.place(goal.box, where)) >= ON_SHEET    # its print
                    if there and self.same(picture, quads, goal, where, middle) is False:        # is still what is there
                        there = False
                    if not there:                           # another sheet, or the page turned: that is the work now
                        goal, where, whose, turned = self.turn(goal, gray, t, quads, found.members), (1.0, 0.0, 0.0), "in", True
                        self.sheeted(picture, goal, where)
                    elif whose != "in":                     # text of the same sheet of paper, whatever its print: it joins
                        whose = "join"
                if where is None:                           # the sheet was not found in this picture: asked again later
                    self.wait = t + AGAIN
                    return
                if whose == "join":
                    goal.join(gray, quads, found.members, where)
                    self.sheeted(picture, goal, where)
            if whose is None:                               # other text: never the target's
                self.wait, self.resting = t + FOREIGN, None
                return
            if not (self.solving or regional):              # (under "ft", "det" the problems are told either way: 2026-12-08)
                return
            key = goal.match(found.box, where)
            if expect is not None and not turned:           # asked whether a known problem is still that one: nothing
                return                                      # more is made of it (the page not turned)
            if key is not None and key == self.current:
                if regional:                                # "ft", "det": the gaze was at no problem by the sheet's place
                    goal.put(key, found.box, where)         # (else this was not asked), and the model cuts the problem the
                return                                      # wearer is at right here - its region is where the model sees it
                                                            # (2026-12-07: nothing was done, and the score stayed at
                                                            # nothing on a problem looked at: the user's recording 14:22)
            maybe = Maybe(found, t, goal, where, key)       # a region the gaze has come to - a new problem's, or a known
            maybe.since = self.arrived(maybe, reach)        # one's found again beside its box: the problem once the gaze
            with self.lock:                                 # has stayed in it DWELL seconds (dwell())
                if self.link is not link or self.target is not goal:       # (초기화 meanwhile: restart())
                    return
                self.maybe = maybe
        except Exception as error:                          # noqa: BLE001 - tried again later
            self.error = repr(error)
            self.wait = t + AGAIN
        finally:
            self.busy = False

    def sheeted(self, picture, goal, where):
        """The target began, or grew, with this picture (the sheet `where` in it). Nothing to do here: the server's judge
        tells the program what was taken for the sheet (server_ocr/judging.py, 캡처 상황)."""

    def surface(self, picture, middle, quads):
        """The surface the gaze (x, y) is on in the picture, as far as that can be told: where the program runs beside a
        GPU (the server's judge: paper.py) a sheet of paper, no sheet, or not told. None: it is not asked here - and then
        everything is as it was before it could be (2026-12-05)."""
        paper = self.paper
        if paper is None:
            return None
        try:
            return paper.under(picture, middle, quads)
        except Exception as error:                          # noqa: BLE001 - this look as before it could be told
            self.error = repr(error)
            return None

    def surfaced(self, surface):
        """A surface was told (region()): the server's judge writes it to its log."""

    def heard(self, t, surface):
        """What the paper model said at phone time t, remembered for papered() and screened()."""
        if surface is not None:
            self.verdicts.append((t, kind_of(surface)))

    def papered(self, t):
        """The paper model has said, look by look, that the gaze is on a sheet of paper: of what it said over the last
        LATELY seconds SHEETS at least (two looks at least) and never a screen, and of the last MEMORY seconds a screen
        SCREENISH at most. A screen changes its mind - a window on it is a page, then the screen is lying on its side,
        then it is dark ("LPPL PLPP PPP" while the monitor was looked at, 2026-12-06 18:40) - a sheet does not. Only then
        is a new problem or sheet taken (region()), and only then is a problem shown on the picture (the judge)."""
        told = [(at, kind) for at, kind in list(self.verdicts) if t - MEMORY <= at <= t + 1e-3]
        lately = [kind for at, kind in told if at >= t - LATELY]
        if len(lately) < 2 or "screen" in lately or lately.count("sheet") < SHEETS * len(lately):
            return False
        return sum(kind == "screen" for _, kind in told) <= SCREENISH * len(told)

    def screened(self, t):
        """The paper model has said "a screen" (SCREENS) more often than not over the last LATELY seconds."""
        lately = [kind for at, kind in list(self.verdicts) if t - LATELY <= at <= t + 1e-3]
        return len(lately) >= 2 and lately.count("screen") >= 0.5 * len(lately)

    def turn(self, old, gray, t, quads, members, box=None):
        """Another sheet of paper than the target `old` is worked on now - the page was turned, another sheet taken up
        (until 2026-12-05 the target was the first sheet for the whole session, and a second sheet was "other text": on
        the user's recording of that day the score stayed at nothing for a minute and a half of reading pages 3 and 4).
        A new target begins with the lines `members` of `quads`; the old one is let go - a sheet come back to begins
        anew as well, and its problems are known again by their text. The new target."""
        page = target.Target()
        page.start(gray, t, quads, members, box)            # (box: the model's region - "ft", "det")
        with self.lock:
            if self.target is old:                          # (else 초기화 meanwhile: region() sees that, and lets go)
                self.target = page
        return page

    def same(self, picture, quads, goal, where, middle):
        """Whether the sheet found `where` in the picture still carries the print it was known by. A printed page looks
        like the next one to what follows it (target.py: white, gray lines), so a page turned where it lay is "found"
        again, and its problems' regions with it. Asked: the problem of the sheet nearest the gaze whose text was read
        and whose region lies whole in the picture - the lines now found there are read again (CHECKED of them). False:
        other print (KNOWN) - the page was turned. True: that print. None: not told (no problem read yet, none in sight,
        the print smeared)."""
        with goal.lock:
            regions = list(goal.regions)
        with self.lock:
            known = {key: problem.lines for key, problem in self.problems.items() if problem.lines}
        height, width = picture.shape[:2]
        best = None
        for key, box in regions:
            if key not in known:
                continue
            x0, y0, x1, y1 = target.place(box, where)
            if x0 < 0 or y0 < 0 or x1 > width or y1 > height:
                continue
            far = float(np.hypot((x0 + x1) / 2 - middle[0], (y0 + y1) / 2 - middle[1]))
            if best is None or far < best[0]:
                best = (far, key, (int(x0), int(y0), int(np.ceil(x1)), int(np.ceil(y1))))
        if best is None or not len(quads):
            return None
        _, key, (x0, y0, x1, y1) = best
        middles = quads.mean(1)
        lines = quads[(middles[:, 0] >= x0) & (middles[:, 0] <= x1) & (middles[:, 1] >= y0) & (middles[:, 1] <= y1)]
        if not len(lines):
            return None
        lines = lines[np.argsort(lines[:, :, 1].mean(1))][:CHECKED] - (x0, y0)
        texts = self.lines_read(picture[y0:y1, x0:x1], lines)
        mine = [plain(text) for text, sure in texts if sure >= SURE and len(plain(text)) >= 4]
        if sum(len(line) for line in mine) < 2 * ENOUGH:
            return None
        return cover(mine, known[key]) >= KNOWN

    def relabel(self, since, key):
        """The looks from phone time `since` on were at problem `key` (found out only now: region())."""
        with self.lock:
            self.marks = [mark._replace(key=key) if mark.t >= since else mark for mark in self.marks]

    def keep(self, found, t, link, goal):
        """A problem not seen before (found: its Roi): its lines read as far as they can be, from the region laid flat. Its
        key; None: the link has gone. A region whose text was read and is a kept problem's (SAME) is that problem, not
        kept again. No picture is kept here: that is chosen among the looks at it (hold(), choose())."""
        lines = found.lines[:LINES]
        texts = self.lines_read(found.cut, lines) if len(lines) else []
        wordy = [(plain(text), sure) for text, sure in texts if len(plain(text)) >= 4]
        mine = [line for line, sure in wordy if sure >= SURE]
        read = sum(len(line) for line in mine)
        number, words, sure = None, "", 0.0
        if read >= ENOUGH and read >= MOSTLY * sum(len(line) for line, _ in wordy):
            first = NUMBER.match(plain(texts[0][0])) if texts[0][1] >= NUMBERED else None
            number = first.group(1) if first else None
            words = "\n".join(text.strip() for text, sure in texts if sure >= SURE and text.strip())
            sure = float(np.mean([sure for _, sure in wordy if sure >= SURE]))
        else:
            mine = []
        with self.lock:
            if self.link is not link or self.target is not goal:
                return None
            self.captures += 1
            for key, problem in self.problems.items():      # read, and a kept problem's text: seen again
                if mine and max(cover(mine, problem.lines), cover(problem.lines, mine)) >= SAME:
                    return key
            self.kept += 1
            key = f"캡처 {self.kept}"
            if number is not None:
                key = number if number not in self.problems else f"{number}·{sum(k.split('·')[0] == number for k in self.problems) + 1}"
            self.problems[key] = Problem(key, words, mine, None, sure, t)
            return key

    def around(self, picture, middle):
        """(the lines of text in the part of the picture around the gaze, at its full size; that part: left, top, right, bottom)"""
        height, width = picture.shape[:2]
        left = int(min(max(middle[0] - PART[0] / 2, 0), max(width - PART[0], 0)))
        top = int(min(max(middle[1] - PART[1] / 2, 0), max(height - PART[1], 0)))
        if not (0 <= middle[0] < width and 0 <= middle[1] < height):
            return np.zeros((0, 4, 2)), (left, top, left, top)
        return self.engine.find(picture[top:top + PART[1], left:left + PART[0]])[0] + (left, top), (left, top, left + PART[0], top + PART[1])

    def find(self, picture, middle):
        """The lines of text in the whole picture (see the top: made smaller here, with the part around the gaze at its
        full size - there its lines take the place of the whole's)."""
        engine = self.engine
        if getattr(engine, "whole", False):                 # the server's: the picture as it is
            return engine.find(picture)[0]
        far = engine.find(picture, WHOLE)[0]
        near, (left, top, right, bottom) = self.around(picture, middle)
        if len(far) and right > left:
            centre = far.mean(axis=1)
            far = far[~((centre[:, 0] >= left) & (centre[:, 0] < right) & (centre[:, 1] >= top) & (centre[:, 1] < bottom))]
        return np.concatenate([near, far]) if len(far) else near

    def note(self, link, mark, quads, shown=None):
        with self.lock:
            if self.link is link:
                self.marks.append(mark)
                self.seen = Seen(mark.t, quads, mark.on, mark.key, shown)

    def lines_read(self, picture, quads):
        """[(text, confidence)] of lines of the picture; small print is read from the picture made twice as large."""
        high = float(np.median(np.linalg.norm(quads[:, 3] - quads[:, 0], axis=1)))
        if high >= 22:
            return self.engine.read(picture, quads)
        image = Image.fromarray(picture) if not isinstance(picture, Image.Image) else picture
        return self.engine.read(image.resize((image.width * 2, image.height * 2), Image.BICUBIC), quads * 2)
