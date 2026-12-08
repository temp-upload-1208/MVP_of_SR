"""StudyRhythm phone app: what the PC program says of made-up sessions in AI 학습 리포트 (coach.py: report_stats,
record_stats, mostly, thirds, plan, aim, items, tidied, apart) - for the app's unit test (CoachStatsTest.kt), which wants
the same Korean sentences of the same sessions from Coach.kt - and the PC's RULES_STATS, RULES and REQUEST put into
Coach.kt letter for letter.

    <engagement_demo_pc>\\.venv\\Scripts\\python.exe -B export_coach_stats.py <engagement_demo_pc>

Reads the PC program's coach.py and session.py and writes nothing there (-B, sys.dont_write_bytecode). Writes

    app/src/test/resources/fixtures/coach_stats.txt
    app/src/main/java/com/studyrhythm/app/core/Coach.kt     only what lies between //RULES_STATS< and //RULES_STATS>,
                                                            //RULES< and //RULES>, //REQUEST< and //REQUEST>

Run it again whenever coach.py's 학습 리포트 changes (2026-12-07: it changed twice within the hour); what the rules
(Coach.reportStats ...) then say differently, the unit test tells.
"""
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[1])
import coach                                                # noqa: E402 - the PC program's, from the folder named
import session                                              # noqa: E402

HERE = Path(__file__).resolve().parent
FIXTURE = HERE.parent / "resources" / "fixtures" / "coach_stats.txt"
COACH_KT = HERE.parents[1] / "main" / "java" / "com" / "studyrhythm" / "app" / "core" / "Coach.kt"

TICK, BAR = 0.2, 0.7                                        # a score every 0.2 s; focused at 0.7 or above
# (name, seconds, the score, [(from s, to s, the score meanwhile)])
CASES = [
    ("example", 1200, 0.85, [(190, 215, 0.4), (560, 600, 0.4), (800, 905, 0.4), (980, 1010, 0.4), (1090, 1130, 0.4)]),
    ("none", 300, 0.4, []),                                                         # never focused
    ("whole", 600, 0.85, []),                                                       # never broken
    ("once", 900, 0.85, [(200, 230, 0.4)]),                                         # broken once
    ("late_none", 600, 0.85, [(240, 600, 0.4)]),                                    # nothing focused in its second half
    ("gone", 1800, 0.85, [(300, 400, 0.4), (900, 920, 0.4), (1500, 1520, 0.4)]),    # an 이탈, and no pattern else
    ("longer", 1200, 0.85, [(100, 110, 0.4), (200, 210, 0.4), (300, 310, 0.4)]),    # broken early, longer and longer
    ("similar", 1200, 0.85, [(295, 305, 0.4), (600, 610, 0.4), (905, 915, 0.4)]),
    ("many", 1800, 0.85, [(60 * k, 60 * k + 10, 0.4) for k in range(1, 30)]),      # more stretches than are told
    ("tie", 200, 0.4, [(0, 25, 0.85)]),                                             # 12.5 %: "12%", as Python rounds
    ("slide", 3600, 0.85, [(1080, 1500, 0.4), (2400, 2580, 0.4), (3060, 3180, 0.4), (3420, 3600, 0.4)]),
    ("short", 90, 0.85, [(20, 26, 0.4), (40, 44, 0.4)]),                            # spans in seconds: 를, 로, 와
]
# an answer as the model gives it: a reasoning block, a mark of markdown, a sentence gone to the next line
ANSWER = ("<think>\n기록을 읽는다.\n</think>\n요약: 20분 중 16분을 집중하여 보냈습니다. 가장 긴 집중 구간은 5분 45초로, 집중 비율은 80%입니다.\n"
          "진단: **집중은 5번 끊겼고, 주로 후반부에 끊겼습니다.** 후반부에 집중 유지 시간이 짧아지는 패턴이 관찰됩니다.\n"
          "제안: 5~10분 집중 후 짧은 휴식을 계획해 보세요.\n다음 학습에서 후반 집중 유지 시간과 중단 횟수를 비교해 보세요.\n")
# the model's items that will not do (apart): figures written apart, a word on the problems, a sentence missing, "0번"
WRITTEN = [
    [("20 분 중 16 분을 집중하여 보냈습니다.", "가장 긴 집중 구간은 5 분 45 초로, 집중 비율은 80 %입니다."),
     ("집중은 5번 끊겼고, 어려운 문제에서 주로 끊겼습니다.", "후반부에 집중 유지 시간이 짧아지는 패턴이 관찰됩니다."),
     ("5~10분 집중 후 짧은 휴식을 계획해 보세요.", "")],
    [("20분 중 16분을 집중하여 보냈습니다.", "가장 긴 집중 구간은 5분 45초로, 집중 비율은 80%입니다."),
     ("집중은 0번 끊겼습니다.", "처음부터 끝까지 집중이 고르게 유지되는 패턴이 관찰됩니다."),
     ("10번 넘게 끊기지 않도록 5~10분 집중 후 짧은 휴식을 계획해 보세요.", "다음 학습에서 중단 횟수 10회 아래를 목표로 비교해 보세요.")],
    [("0회 끊긴 20분이었습니다.", "가장 긴 집중 구간은 5분 45초로, 집중 비율은 80%입니다."),
     ("집중은 5 번 끊겼고, 주로 후반부에 끊겼습니다.", "수학 단원에서 집중 유지 시간이 짧아지는 패턴이 관찰됩니다."),
     ("1 시간 안에 2 개의 휴식을 계획해 보세요.", "다음 학습에서 후반 집중 유지 시간과 중단 횟수를 비교해 보세요.")],
]
# 제안 against the record's figures (apart with figures): a schedule of the record's, one of the model's own reckoning,
# and an insight with a figure that is not the rule's
GUARDED = [
    [("20분 중 16분을 집중하여 보냈습니다.", "가장 긴 집중 구간은 5분 45초로, 집중 비율은 80%입니다."),
     ("집중은 5번 끊겼고, 주로 후반부에 끊겼습니다.", "후반부에 집중 유지 시간이 짧아지는 패턴이 관찰됩니다."),
     ("5~10분마다 2분 쉬는 시간을 미리 정해 보세요.", "끊김이 후반부에 몰렸으니, 시작 10분쯤에 쉬는 시간을 먼저 넣어 보세요.")],
    [("20분 중 16분을 집중하여 보냈습니다.", "가장 긴 집중 구간은 5분 45초로, 집중 비율은 80%입니다."),
     ("집중은 5번 끊겼고, 주로 후반부에 끊겼습니다.", "후반부에 집중 유지 시간이 짧아지는 패턴이 관찰됩니다. 끊긴 뒤 9번은 1분 안에 돌아왔습니다."),
     ("40분 집중 후 7분 쉬는 일정을 3번 반복해 보세요.", "끊김이 후반부에 몰렸으니, 끊기기 전에 쉬는 시간을 먼저 넣어 보세요.")],
]
SPACED = ["5 분 45 초", "집중은 3 번 끊겼고, 집중 비율은 80 %입니다.", "1 시간 5 분 동안 2 개, 4 회", "5분 45초", "3시 10 분쯤"]


def scores(seconds, base, dips):
    """The session's scores, and its dips by the scores they are (from which to which)."""
    row = [base] * int(round(seconds / TICK))
    spans = [(int(round(a / TICK)), int(round(b / TICK)), value) for a, b, value in dips]
    for a, b, value in spans:
        row[a:b] = [value] * (b - a)
    return row, spans


def block(name, text):
    lines = text.split("\n")
    return [f"{name} {len(lines)}"] + lines


def told(items, lines=False):
    """Items a line each: heading, headline, detail between tabs (lines: a detail's own lines told by a backslash-n)."""
    out = []
    for item in items:
        detail = item["detail"].replace("\n", "\\n") if lines else item["detail"]
        assert "\t" not in item["headline"] + detail and "\n" not in item["headline"] + detail
        out.append("\t".join((item["heading"], item["headline"], detail)))
    return out


def known(stats, items):
    """The figures the record gives the model for 제안, as the PC program's Writer.tell takes them (self.known)."""
    made = coach.plan(stats)
    return set(re.findall(r"\d+", " ".join([made["said"], made["schedule"], items[1]["headline"]] + made["methods"])))


def fixture():
    out = ["coach_stats 3"]
    out += block("rules", coach.RULES_STATS)
    out += block("request", coach.REQUEST_STATS.format(record="<<record>>"))
    out += [f"headings {'|'.join(coach.HEADINGS_STATS)}", f"labels {'|'.join(coach.LABELS_STATS)}", f"apart {'|'.join(coach.APART)}",
            f"most {coach.MAX_TOKENS_STATS} {coach.STRETCHES}", f"cases {len(CASES)}"]
    rule = figures = None
    for name, seconds, base, dips in CASES:
        row, spans = scores(seconds, base, dips)
        stats = session.Tracker(row, TICK, BAR).stats()
        out.append(f"case {name} {len(row)} {base} {len(spans)}")
        out += [f"{a} {b} {value}" for a, b, value in spans]
        out.append(f"mostly {coach.mostly(stats) or '-'}")
        out.append("thirds " + " ".join(f"{broke}:{share:.9f}" for _, _, _, share, broke in coach.thirds(stats)))
        items = coach.report_stats(stats)
        out += ["item " + line for line in told(items)]
        out += block("record", coach.record_stats(stats))
        out.append("known " + " ".join(sorted(known(stats, items), key=int)))      # 제안's figures (Coach.known)
        out.append(f"aim {coach.aim(stats['focus'])}")
        if rule is None:
            rule, figures = items, known(stats, items)
        print(name, "|", " / ".join(item["headline"] + " " + item["detail"] for item in items))
    out += block("answer", ANSWER)
    for complete, upto in ((True, len(ANSWER)), (False, len(ANSWER)), (False, ANSWER.index("진단:") + 12), (False, ANSWER.index("제안:") + 4)):
        parsed = coach.items(ANSWER[:upto], complete=complete, names=coach.HEADINGS_STATS, labels=coach.LABELS_STATS)
        out.append(f"parsed {len(parsed)} {int(complete)} {upto}")
        out += told(parsed, lines=True)
    out.append(f"mend {len(WRITTEN)}")
    for rows in WRITTEN:                                    # (against the rule's items of the first case)
        written = [dict(heading=heading, headline=headline, detail=detail) for heading, (headline, detail) in zip(coach.HEADINGS_STATS, rows)]
        out += told(written) + told(coach.apart(coach.tidied(written), rule))
    out.append(f"guard {len(GUARDED)}")                     # ... and held to the figures of the first case's record
    for rows in GUARDED:
        written = [dict(heading=heading, headline=headline, detail=detail) for heading, (headline, detail) in zip(coach.HEADINGS_STATS, rows)]
        out += told(written) + told(coach.apart(coach.tidied(written), rule, figures))
    out.append(f"tidy {len(SPACED)}")
    out += [f"{text}\t{coach.tidy(text)}" for text in SPACED]
    return "\n".join(out) + "\n"


def splice(name, line):
    """Coach.kt with `line` - a declaration as the PC has its text - between the marks //name< and //name>. True: it
    was different."""
    with open(COACH_KT, encoding="utf-8", newline="") as file:
        source = file.read()
    a, b = source.find(f"//{name}<"), source.find(f"//{name}>")
    if a < 0 or b < a:
        raise SystemExit(f"{COACH_KT}: no //{name}< ... //{name}> to write between")
    a, b = source.index("\n", a) + 1, source.rindex("\n", 0, b) + 1
    made = source[:a] + line + "\n" + source[b:]
    if made != source:
        with open(COACH_KT, "w", encoding="utf-8", newline="") as file:
            file.write(made)
    return made != source


def raw(name, text):
    """`val name = a Kotlin raw string of text` (which takes no three quotes, and no $ before a name or a brace)."""
    assert '"""' not in text and not re.search(r"\$[A-Za-z_{]", text)
    return f'    val {name} = """{text}"""'


def asked(text):
    """`fun request(record: String) = ...`: coach.REQUEST as a Kotlin string, the record put in where it stands."""
    assert text.count("{record}") == 1
    quoted = [part.replace("\\", "\\\\").replace('"', '\\"').replace("$", "\\$").replace("\n", "\\n") for part in text.split("{record}")]
    return '    fun request(record: String) = "' + "$record".join(quoted) + '"'


if __name__ == "__main__":
    made = fixture()
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    with open(FIXTURE, "w", encoding="utf-8", newline="\n") as file:
        file.write(made)
    print(f"{FIXTURE}: {made.count(chr(10))} lines")
    for name, line in (("RULES_STATS", raw("RULES_STATS", coach.RULES_STATS)), ("RULES", raw("RULES", coach.RULES)),
                       ("REQUEST", asked(coach.REQUEST))):  # (문제 분석's rules and request too, since 2026-12-07 afternoon)
        print(f"{COACH_KT}: {name}", "written anew" if splice(name, line) else "as it was", f"({len(line)} characters)")
