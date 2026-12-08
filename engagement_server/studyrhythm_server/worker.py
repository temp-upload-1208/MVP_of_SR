"""The server half of StudyRhythm's reading: the judge of the looks (judging.py) with the problem models and, where its
model is here, the OCR (optional since 2026-12-08: under the programs' "D-FINE" no line of text is looked for, and the
worker serves without models/ocr - NoText) on this server's GPU, run by the program over SSH and spoken
to through that one connection - this process' stdin and stdout. There is no port, no service and no web interface: the
program starts it with

    ssh <server> <this folder>/run.sh

and it ends when the program closes the connection (the GPU is free again at once). It never opens a connection itself,
and nothing is fetched when it runs: the models are files of this folder (models/ocr), the same as the program's own.

Messages go both ways as frames: 8 bytes (two big-endian uint32: length of the JSON part, length of the data part), the
JSON, the data. A request's JSON has "id" and "op"; every reply carries the same "id".

    op        request                                             reply
    health    -                                                   ready, failed, provider, gpu, judge, paper, cutter
    find      scale; the picture (a JPEG) in the data part        quads [N x 4 x 2], scores [N], ms
    read      quads; the picture in the data part                 lines [[text, sure]], ms
    look      t, gaze, ...; the picture in the data part          the look judged (judging.py: since 2026-12-05 the
                                                                  sheet, its problems and the gaze on them are worked
                                                                  out here, not in the program), ms
    final     again, wait, sense, ask                             the problems' pictures as they stand when the program
                                                                  opens its results (judging.Judge.final, 2026-12-06):
                                                                  events, more, busy, asks; a picture in the data part
    look      ... video: {run, frames}; the frames since the last  as a look's - the sharpest frame judged (film.py,
              look (H.264) in the data part                       2026-12-07 evening: the phone app); "video" in health
    sight     key, at (one of final's asks)                       w, h; that sight's picture, a gray JPEG, in the data
                                                                  part - or gone: true (judging.Judge.sight, 2026-12-07:
                                                                  the program's language model is shown the picture)
An error is replied as {"error": text}. "judge" in health says that looks are answered (a worker without it is an older
one: the program then judges by rule itself); "paper" that the model which tells a sheet of paper from a screen is
there (paper.py, models/sam2_tiny) - it is asked only for the looks that say "surface" (the program's SAM ways) -,
"cutter" that the model fine-tuned to cut one problem's region is (cutter.py, models/sam2_ft_problem: for the looks
that say "learnt", 2026-12-06). (The first was the program's "서버 SAM"). Since 2026-12-07 the problem models have
second versions saved beside them (models/sam2_ft_problem_v2, models/dfine_problem_v2): a look that says "models": "v2"
(the programs' "ft-SAM v2", "D-FINE v2") is judged by those, loaded the first time one asks (second()); v1 is the default.

STUDYRHYTHM_GPU=<index> says which GPU (1: the second one, so that the first stays free for training).

Workers left behind (2026-12-05). A program whose network is cut without a goodbye - the phone taken off its hub - leaves
its workers running: the server learns of a silent connection only from TCP's own keepalive, 2 h 11 min later, and until
then the models stay on the GPU. That afternoon one such LLM worker (16 GB of GPU 1's 32) kept every new one from
loading for two hours: "OCR은 연결되는데 LLM은 연결이 안되지?". So a worker started from an address named in the file
`pinging` beside this one (programs that ask "health" every 5 s: the phone) looks every SWEEP seconds at the connections
from that address (sweep()): a StudyRhythm worker, or the phone's LLM worker, whose connection has brought nothing for
QUIET seconds is ended (SIGTERM) - its own included. Since 2026-12-07 the phone's language model is vlm.py of this
folder (run.sh llm gpu1): that counts as one of these too. Nothing else is ever touched: not another address' workers, not
another user's processes, not a process that is no worker of these two kinds.
"""

import io
import json
import os
import queue
import re
import signal
import struct
import subprocess
import sys
import threading
import time
import traceback

# The protocol owns the real stdout; anything a library prints goes to stderr (run.sh sends that to logs/worker.log).
OUT = os.fdopen(os.dup(1), "wb")
os.dup2(2, 1)
sys.stdout = sys.stderr
IN = sys.stdin.buffer

HERE = os.path.dirname(os.path.abspath(__file__))
QUIET = float(os.environ.get("STUDYRHYTHM_QUIET") or 180.0)    # s without a packet from a program that asks every 5 s:
                                        # its connection is dead (the variable: for a check of watch())
ASKING = 3                              # "health" asked this often: the program is one that keeps asking (watch())
SWEEP = 60.0                            # s between two looks at the connections (sweep())
LLM = "/rppg_demo_server/worker.py"     # the phone's LLM worker: that file with "llm", on the GPU the phone's key names
LLM_DEVICE = "cuda:1"

state = {"ready": False, "failed": {}, "provider": None, "gpu": None, "judge": False, "paper": False, "cutter": False,
         "final": True, "sight": True, "video": False}        # (this worker answers those ops - the programs ask only then;
                                                            # video: looks may carry the phone's video - PyAV is here)
engine = None
judge = None                                                # judging.Judge: this program's session, as far as it is known here
pen = threading.Lock()
jobs = queue.Queue()
heard = {"at": time.monotonic(), "asked": 0}    # when the program last said anything; how often it asked "health"


def log(*parts):
    print(time.strftime("%H:%M:%S"), *parts, file=sys.stderr, flush=True)


def send(meta, data=b""):
    head = json.dumps(meta).encode()
    with pen:
        OUT.write(struct.pack(">II", len(head), len(data)) + head + data)
        OUT.flush()


def read(n):
    parts = []
    while n:
        piece = IN.read(n)
        if not piece:
            raise EOFError
        parts.append(piece)
        n -= len(piece)
    return b"".join(parts)


PROBLEM = {"ft": "sam2_ft_problem", "det": "dfine_problem"}    # the two problem models' folders (v1: the name alone)


def second(kind, version):
    """The problem model of that kind ("ft": cutter.Cutter, "det": detector.Detector) in a version other than the first,
    from models/<its folder>_<version> - loading on a thread of its own from now on -, or None (not on this server). The
    judge asks for it the first time a look says "models" (judging.Judge.problem). v2 (2026-12-07; the user: "모델
    재학습을 하되 버전을 올려서 저장하고 적용해줘") was taught also on drawn screens, phones and the desk, that they are
    not problems: on the user's 14 recordings it took none of them any more, but also only about a third of the problems
    on paper (v1: all of those and 20 on screens). So both are offered side by side, v1 the default (the user: "v1, v2
    모두 사용해볼 수 있게 목록에만 올려주고, default는 ft sam-v1으로 해줘"); a worker holds v2 only once it is chosen."""
    if kind not in PROBLEM or not re.fullmatch(r"v[2-9]", str(version)) or judge is None:
        return None
    folder = os.path.join(HERE, "models", f"{PROBLEM[kind]}_{version}")
    if not os.path.isdir(folder):
        log("problem model not here:", os.path.basename(folder))
        return None
    try:
        log("problem model asked for:", os.path.basename(folder))
        if kind == "det":
            import detector
            return detector.Detector(folder, state["gpu"], log, after=judge.model)
        import cutter
        return cutter.Cutter(folder, state["gpu"], log, after=judge.model)
    except Exception:                                       # noqa: BLE001 - the rule tells the region then, as without it
        log("NO PROBLEM MODEL", version, traceback.format_exc())
        return None


class NoText:
    """Stands in for the OCR where its model is not here (models/ocr; optional since 2026-12-08): no line of text is
    found or read. Under "D-FINE" the judge asks for none anyway (reading.py: textless); "find" and "read" answer empty."""
    whole = True                                            # (reading.Reading.find: the whole picture, as the OCR's)

    def find(self, picture, scale=1.0):
        import numpy as np
        return np.zeros((0, 4, 2)), np.zeros(0)

    def read(self, picture, quads):
        return []


def load():
    """The models onto the GPU, and once through them - so that the first picture does not wait for the GPU's libraries."""
    global engine, judge
    started = time.perf_counter()
    try:
        import numpy as np
        device = int(os.environ.get("STUDYRHYTHM_GPU", "1"))
        state["gpu"] = device
        made = None
        if os.path.isdir(os.path.join(HERE, "models", "ocr")):     # the OCR, where its model is here (optional since
            try:                                            # 2026-12-08: under "D-FINE" no line of text is looked for)
                import onnxruntime as ort
                try:
                    ort.preload_dlls()                      # CUDA and cuDNN from the environment's own packages
                except Exception:                           # noqa: BLE001 - run.sh has put them on the library path as well
                    pass
                import ocr
                ocr.PROVIDERS = [("CUDAExecutionProvider", {"device_id": device, "cudnn_conv_algo_search": "HEURISTIC",
                                                            "arena_extend_strategy": "kSameAsRequested"}), "CPUExecutionProvider"]
                made = ocr.Ocr(threads=4)
                state["provider"] = made.detector.get_providers()[0]
                blank = np.full((1200, 1600, 3), 255, np.uint8)
                quads, _ = made.find(blank)
                made.read(blank, np.array([[(10, 10), (330, 10), (330, 58), (10, 58)]], float))
            except Exception as error:                      # noqa: BLE001 - health says so; the judge works without it
                made = None
                state["failed"]["ocr"] = f"ocr: {error}"
                log("NO OCR", traceback.format_exc())
        else:
            log("no OCR model (models/ocr): no line of text is found or read")
        engine = made if made is not None else NoText()
        try:                                                # (the worker serves without it: find and read as before)
            import judging
            judge = judging.Judge(engine, os.path.join(HERE, "logs"))
            state["judge"] = True
        except Exception:                                   # noqa: BLE001 - the program judges by rule itself then
            log("NO JUDGE", traceback.format_exc())
        folder = os.path.join(HERE, "models", "sam2_tiny")
        if judge is not None and os.path.isdir(folder):     # which sheet of paper the gaze is on (paper.py); loaded after the
            try:                                            # OCR, on a thread of its own - the judge works without it, as before
                import paper
                judge.model = paper.Paper(folder, device, log)
            except Exception:                               # noqa: BLE001
                log("NO PAPER MODEL", traceback.format_exc())
        if judge is not None:
            judge.loader = second                           # the problem models' other versions, when first asked for
            try:                                            # the phone's video, decoded here (film.py, 2026-12-07)
                import av                                   # noqa: F401
                state["video"] = True
            except ImportError:
                log("no PyAV: looks with video are not answered")
        folder = os.path.join(HERE, "models", PROBLEM["ft"])
        if judge is not None and os.path.isdir(folder):     # a problem's region at the gaze, by the model fine-tuned for it
            try:                                            # (cutter.py: the programs' "ft-SAM"); without it the rule, as before
                import cutter
                judge.learnt = cutter.Cutter(folder, device, log, after=judge.model)
            except Exception:                               # noqa: BLE001
                log("NO PROBLEM MODEL", traceback.format_exc())
        folder = os.path.join(HERE, "models", PROBLEM["det"])
        if judge is not None and os.path.isdir(folder):     # the same by the detector fine-tuned for it (detector.py: the
            try:                                            # programs' "D-FINE", 2026-12-06 night); without it the rule
                import detector
                judge.detector = detector.Detector(folder, device, log, after=judge.model)
            except Exception:                               # noqa: BLE001
                log("NO PROBLEM DETECTOR", traceback.format_exc())
        # (no model takes the smear out of a problem's picture any more: NAFNet was tried 2026-12-06 night and taken out
        # again that night - the user: "흔들림 보정본은 그냥 필요 없을것같아, 아예 로직에서 빼도 될것같아")
        state["ready"] = True
        log(f"ready on {state['provider']} (GPU {device}) in {time.perf_counter() - started:.1f} s, judge {state['judge']}")
    except Exception as error:                              # noqa: BLE001 - health says so
        state["failed"]["load"] = f"load: {error}"
        log("FAILED", traceback.format_exc())


def answer(meta, data):
    import numpy as np
    from PIL import Image
    ident, op = meta.get("id"), meta.get("op")
    started = time.perf_counter()
    extra = b""
    try:
        if engine is None:
            raise RuntimeError(next(iter(state["failed"].values()), "the models are still being loaded"))
        if op == "final":                                   # (no picture comes with it; answered beside the looks: main)
            if judge is None:
                raise RuntimeError("this worker does not judge looks")
            out, extra = judge.final(meta)
            out.update(id=ident, ms=round((time.perf_counter() - started) * 1000, 1))
            return send(out, extra)
        if op == "sight":                                   # a kept sight's picture, for the program's language model
            if judge is None:
                raise RuntimeError("this worker does not judge looks")
            out, extra = judge.sight(meta)
            out.update(id=ident, ms=round((time.perf_counter() - started) * 1000, 1))
            return send(out, extra)
        if op == "look" and meta.get("video") is not None:  # (the phone's frames, not a picture: judging.Judge.looked)
            if judge is None or not state["video"]:
                raise RuntimeError("this worker does not take video")
            out, extra = judge.looked(meta, None, data)
            out.update(id=ident, ms=round((time.perf_counter() - started) * 1000, 1))
            return send(out, extra)
        picture = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
        if op == "look":
            if judge is None:
                raise RuntimeError("this worker does not judge looks")
            out, extra = judge.looked(meta, picture)
        elif op == "find":
            quads, scores = engine.find(picture, float(meta.get("scale", 1.0)))
            out = {"quads": np.round(quads, 1).tolist(), "scores": np.round(scores, 3).tolist()}
        elif op == "read":
            lines = engine.read(picture, np.array(meta["quads"], float).reshape(-1, 4, 2))
            out = {"lines": [[text, round(float(sure), 4)] for text, sure in lines]}
        else:
            return send({"id": ident, "error": f"unknown op {op!r}"})
        out.update(id=ident, ms=round((time.perf_counter() - started) * 1000, 1))
        send(out, extra)
    except Exception as error:                              # noqa: BLE001 - told to the program
        log("ERROR", op, traceback.format_exc())
        send({"id": ident, "error": str(error)})


def lane():
    while True:
        answer(*jobs.get())


def silent(port):
    """{"address:port": seconds since anything came from it} of the connections to this server's SSH port, as `ss` tells
    them (the last packet with data, or the last acknowledgement: the later of the two). {}: it could not be asked."""
    try:
        told = subprocess.run(["ss", "-tni", "state", "established", f"( sport = :{port} )"], capture_output=True, text=True,
                              timeout=5).stdout
    except Exception:                                       # noqa: BLE001 - then nothing is known, and nothing is ended
        return {}
    out, peer = {}, None
    for line in told.splitlines():
        if line[:1] not in (" ", "\t"):                     # "0 0 <server>:8022 <program>:36926"
            parts = line.split()
            peer = parts[3] if len(parts) >= 4 and parts[0].isdigit() else None
        elif peer is not None:                              # "... lastsnd:2052624 lastrcv:2052624 lastack:2052622 ..." (ms)
            got, heard = re.search(r"lastrcv:(\d+)", line), re.search(r"lastack:(\d+)", line)
            if got and heard:
                out[peer] = min(int(got.group(1)), int(heard.group(1))) / 1000.0
            peer = None
    return out


def sweep():
    """Workers whose program is gone without a goodbye are ended: see the top. Only for an address named in `pinging`."""
    mine = os.environ.get("SSH_CONNECTION", "").split()     # client address, client port, server address, server port
    try:
        with open(os.path.join(HERE, "pinging"), encoding="utf-8") as file:
            asking = {line.split("#")[0].strip() for line in file} - {""}
    except OSError:
        return
    if len(mine) < 4 or mine[0] not in asking:
        return
    me, this = os.getpid(), os.path.abspath(__file__)
    seeing = os.path.join(HERE, "vlm.py")                  # the language model that looks at pictures (since 2026-12-07)
    while True:
        try:
            quiet = silent(mine[3])
            for name in os.listdir("/proc") if quiet else ():
                if not name.isdigit() or int(name) == me:
                    continue
                try:
                    if os.stat(f"/proc/{name}").st_uid != os.getuid():
                        continue
                    with open(f"/proc/{name}/cmdline", "rb") as file:
                        args = file.read().decode(errors="replace").split("\0")
                    with open(f"/proc/{name}/environ", "rb") as file:
                        env = dict(item.split("=", 1) for item in file.read().decode(errors="replace").split("\0") if "=" in item)
                except OSError:
                    continue
                ours = this in args or seeing in args or (any(arg.endswith(LLM) for arg in args) and "llm" in args
                                                          and env.get("RPPG_DEMO_DEVICE") == LLM_DEVICE)
                theirs = env.get("SSH_CONNECTION", "").split()
                if not ours or len(theirs) < 2 or theirs[0] != mine[0] or theirs[:2] == mine[:2]:
                    continue
                idle = quiet.get(f"{theirs[0]}:{theirs[1]}")
                if idle is not None and idle >= QUIET:
                    log(f"worker {name} of {theirs[0]}:{theirs[1]}: nothing from it for {idle:.0f} s - ended")
                    try:
                        os.kill(int(name), signal.SIGTERM)
                    except OSError as error:
                        log(f"... could not: {error}")
            idle = quiet.get(f"{mine[0]}:{mine[1]}")
            if idle is not None and idle >= QUIET:          # ... and this one's own program is gone as well
                log(f"nothing from the program for {idle:.0f} s: its connection is dead - exiting")
                os._exit(0)
        except Exception:                                   # noqa: BLE001 - the next round may do better
            log("SWEEP", traceback.format_exc())
        time.sleep(SWEEP)


def watch():
    """This worker's own program gone without a goodbye - its computer switched off, its network cable out, the phone
    off its hub - is noticed by the worker itself, whatever address the program is at (2026-12-07, the user, of what
    happens at a forced end: "응, 채워줘"). A program that asks "health" every few seconds - the PC's does, every 5 s, and
    so does the phone's - and then says nothing at all for QUIET seconds is not there any more: this worker ends, and
    its models leave the GPU. (Until then the server learnt of such a connection only from TCP's keepalive, two hours
    later; sweep() ends such workers too, but only for the addresses named in `pinging`.) One that never asked so - a
    script's single question - is waited for as before. The program, if it is there after all (a computer that slept),
    finds the connection closed and opens a new one."""
    while True:
        time.sleep(10.0)
        idle = time.monotonic() - heard["at"]
        if heard["asked"] >= ASKING and idle >= QUIET:
            log(f"nothing from the program for {idle:.0f} s (it had asked {heard['asked']} times): it is gone - exiting")
            os._exit(0)


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    log(f"worker {os.getpid()} started")
    threading.Thread(target=load, name="load", daemon=True).start()
    threading.Thread(target=lane, name="lane", daemon=True).start()
    threading.Thread(target=sweep, name="sweep", daemon=True).start()
    threading.Thread(target=watch, name="watch", daemon=True).start()
    try:
        while True:
            head, body = struct.unpack(">II", read(8))
            meta = json.loads(read(head))
            data = read(body) if body else b""
            heard["at"] = time.monotonic()
            if meta.get("op") == "health":                  # answered at once, whatever the lane is doing
                heard["asked"] += 1
                held = judge.model if judge is not None else None
                other = judge.learnt if judge is not None else None
                send({"id": meta.get("id"), **state, "paper": bool(held is not None and held.ready),
                      "cutter": bool(other is not None and other.ready)})
            elif meta.get("op") in ("final", "sight"):      # waits for the pictures being chosen: not in the looks' way
                threading.Thread(target=answer, args=(meta, data), name="final", daemon=True).start()
            else:
                jobs.put((meta, data))
    except EOFError:
        log("the program closed the connection: exiting")
    except Exception:                                       # noqa: BLE001
        log("FATAL", traceback.format_exc())
    os._exit(0)
