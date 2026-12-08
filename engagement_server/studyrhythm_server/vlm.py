"""StudyRhythm's language model that looks at pictures: Qwen3.5-9B (Qwen/Qwen3.5-9B, Apache-2.0, open weights in
models/qwen3_5_9b of this folder), run by the program over SSH and spoken to through that one connection - this process'
stdin and stdout, as the judging worker beside it (worker.py). There is no port, no service and no web interface:

    ssh <server> <this folder>/run.sh llm [gpu0|gpu1]

(run.sh starts this file for "llm"; the PC asks for GPU 0, the phone for GPU 1). It ends when the program closes the
connection, and the GPU is free again at once. Nothing is fetched or sent anywhere while it runs: the model is loaded
from this server's disk with the Hugging Face libraries told to stay offline (run.sh, local_files_only).

2026-12-07, the user: "Qwen3.5-9B 이걸로 바꿔줘. 그리고 문제를 OCR을 읽는게 아니고, 사진을 읽어서 판단할 수 있도록
해줘". Until then the programs' language model was the rPPG viewer's (rppg_demo_server/worker.py llm, Qwen3-8B, text
only): what kind a problem is, whether a sight of it can be read and the report were all told from what the OCR had
read of the problem. Now the problem's picture itself is given.

Frames both ways: 8 bytes (two big-endian uint32: length of the JSON part, length of the data part), the JSON, the data.
A request's JSON has "id" and "op"; every reply carries the same "id".

    op        request                                             reply
    health    -                                                   ready, failed, llm (the model's name), gpu, pictures
    llm       messages, max_tokens, temperature, top_p,           many frames {"text": piece}, then {"done": {...}}
              images [byte length of each]; the pictures (JPEG
              or PNG) one after another in the data part
    cancel    target: the id of an llm request                    -
A message's content is a string, or a list of {"type": "text", "text": ...} and {"type": "image", "image": n} - n the
place of a picture in `images` (from 0). An error is replied as {"error": text}. The worker's log (logs/vlm.log) gets
numbers only: how many pictures, tokens and seconds - never what was asked or said.
"""

import glob
import io
import json
import os
import queue
import struct
import sys
import threading
import time
import traceback

# The protocol owns the real stdout; anything a library prints goes to stderr (run.sh sends that to logs/vlm.log).
OUT = os.fdopen(os.dup(1), "wb")
os.dup2(2, 1)
sys.stdout = sys.stderr
IN = sys.stdin.buffer

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "models", "qwen3_5_9b")
NAME = "Qwen3.5-9B"
# The `transformers` this is loaded with is the rPPG viewer's LLM worker's (5.24.1, which knows Qwen3.5), borrowed by
# path as paper.py, cutter.py and detector.py do - nothing was installed for it.
BORROWED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rppg_demo_server", "env", "lib",
                        "python3*", "site-packages")          # (the rPPG demo server's folder beside this one)
SIDE = 1280                             # px a picture's longer side is brought down to at most
LONG = 960                              # ... and up to at least (UP times at most): a problem's picture is small (~400 px),
UP = 2.5                                # and its print a few px high - enlarged, the model reads it (checked 2026-12-07)
LEAST = 56                              # px its shorter side is brought up to at least (the model's patches are 32 px)
IMAGES_MOST = 24                        # pictures in one request at most

QUIET = float(os.environ.get("STUDYRHYTHM_QUIET") or 180.0)    # s without a word from a program that asks "health" every
                                        # few seconds: it is gone (watch(); the variable: for a check)
ASKING = 3                              # "health" asked this often: the program is one that keeps asking
heard = {"at": time.monotonic(), "asked": 0}    # when the program last said anything; how often it asked "health"

state = {"ready": False, "failed": {}, "llm": None, "gpu": None, "pictures": True}
cancelled = set()
pen = threading.Lock()
jobs = queue.Queue()
model = processor = None
DEVICE = "cuda:1" if sys.argv[1:2] == ["gpu1"] else "cuda:0"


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


def borrow():
    for extra in glob.glob(BORROWED):
        if extra not in sys.path:
            sys.path.append(extra)


def load():
    """The model onto the GPU, and once through it with a small picture - so that the first question does not wait for
    the GPU's libraries."""
    global model, processor
    started = time.perf_counter()
    try:
        borrow()
        import torch
        from PIL import Image
        from transformers import AutoModelForImageTextToText, AutoProcessor
        processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
        # bf16 where the GPU has it (server3's RTX 5090); a Volta card (server1's GV100) only emulates it - there the
        # first question took 132 s (2026-12-07) - so fp16 there
        dtype = torch.bfloat16 if torch.cuda.get_device_capability(torch.device(DEVICE))[0] >= 8 else torch.float16
        model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=dtype, local_files_only=True).to(DEVICE).eval()
        state.update(llm=NAME, gpu=torch.cuda.get_device_name(torch.device(DEVICE)))
        log(f"model on {DEVICE} in {time.perf_counter() - started:.1f} s")
        warm = Image.new("RGB", (320, 160), (250, 250, 250))
        for _ in generate([{"role": "user", "content": [{"type": "image", "image": warm}, {"type": "text", "text": "?"}]}],
                          dict(max_tokens=4, temperature=0.0), lambda: False):
            pass
        state["ready"] = True
        log(f"ready in {time.perf_counter() - started:.1f} s")
    except Exception as error:                              # noqa: BLE001 - reported by health
        state["failed"] = {"llm": f"{NAME}: {error}"}
        log("FAILED", traceback.format_exc())


def pictures(meta, data):
    """The request's pictures, from its data part: RGB, the longer side between LONG (UP times enlarged at most) and
    SIDE px, the shorter LEAST at least."""
    from PIL import Image
    sizes = [int(size) for size in meta.get("images") or []]
    if len(sizes) > IMAGES_MOST or sum(sizes) != len(data):
        raise ValueError("pictures do not match their sizes")
    out, at = [], 0
    for size in sizes:
        image = Image.open(io.BytesIO(data[at:at + size])).convert("RGB")
        at += size
        k = min(SIDE / max(image.size), max(1.0, min(UP, LONG / max(image.size))))
        k = max(k, LEAST / min(image.size))
        if abs(k - 1.0) > 1e-3:
            image = image.resize((max(LEAST, round(image.width * k)), max(LEAST, round(image.height * k))), Image.LANCZOS)
        out.append(image)
    return out


def messages(meta, images):
    """The request's messages with its pictures put in where they are named."""
    out = []
    for message in meta.get("messages") or []:
        role, content = message.get("role"), message.get("content")
        if role not in ("system", "user", "assistant"):
            raise ValueError(f"role {role!r}")
        if isinstance(content, list):
            parts = []
            for part in content:
                if part.get("type") == "image":
                    parts.append({"type": "image", "image": images[int(part["image"])]})
                else:
                    parts.append({"type": "text", "text": str(part.get("text") or "")})
            content = parts
        out.append({"role": role, "content": content if isinstance(content, list) else str(content or "")})
    if not out:
        raise ValueError("no messages")
    return out


def generate(chat, request, stopped):
    """Yields the answer's pieces, then a dict of counts. One answer at a time (the lane)."""
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

    class Gone(StoppingCriteria):
        def __call__(self, input_ids, scores, **_):
            return stopped()

    inputs = processor.apply_chat_template(chat, add_generation_prompt=True, tokenize=True, return_dict=True,
                                           return_tensors="pt", enable_thinking=False).to(DEVICE)
    streamer = TextIteratorStreamer(processor.tokenizer, skip_prompt=True, skip_special_tokens=True)
    temperature = float(request.get("temperature", 0.6))
    options = dict(max_new_tokens=int(request.get("max_tokens", 700)), streamer=streamer,
                   stopping_criteria=StoppingCriteriaList([Gone()]), do_sample=temperature > 0,
                   repetition_penalty=float(request.get("repetition_penalty", 1.0)))
    if temperature > 0:
        options.update(temperature=temperature, top_p=float(request.get("top_p", 0.8)), top_k=20)
    done = {}

    def run():
        try:
            with torch.inference_mode():
                out = model.generate(**inputs, **options)
            done["tokens"] = int(out.shape[1] - inputs["input_ids"].shape[1])
        except Exception as error:                          # noqa: BLE001 - reported to the reader
            done["error"] = str(error)
            log("GENERATE", traceback.format_exc())
            streamer.end()

    started = time.perf_counter()
    thread = threading.Thread(target=run, name="generate", daemon=True)
    thread.start()
    for piece in streamer:
        if piece:
            yield piece
    thread.join()
    done.update(seconds=round(time.perf_counter() - started, 3), prompt_tokens=int(inputs["input_ids"].shape[1]))
    yield done


def answer(meta, data):
    ident = meta.get("id")
    try:
        if meta.get("op") != "llm":
            return send({"id": ident, "error": f"unknown op {meta.get('op')!r}"})
        if not state["ready"]:
            return send({"id": ident, "error": next(iter(state["failed"].values()), "모델을 불러오는 중입니다")})
        images = pictures(meta, data)
        chat = messages(meta, images)
        for piece in generate(chat, meta, lambda: ident in cancelled):
            if isinstance(piece, str):
                send({"id": ident, "text": piece})
            elif "error" in piece:
                send({"id": ident, "error": piece["error"]})
            else:
                send({"id": ident, "done": piece})
                log(f"answered: {len(images)} pictures, {piece.get('prompt_tokens')} + {piece.get('tokens')} tokens, "
                    f"{piece.get('seconds')} s")
    except Exception as error:                              # noqa: BLE001 - told to the program
        log("ERROR", traceback.format_exc())
        send({"id": ident, "error": str(error)})
    finally:
        cancelled.discard(ident)


def lane():
    while True:
        answer(*jobs.get())


def watch():
    """This worker's own program gone without a goodbye - its computer switched off, its network cable out, the phone
    off its hub - is noticed by the worker itself, whatever address the program is at (2026-12-07, the user, of what
    happens at a forced end: "응, 채워줘"). A program that asks "health" every few seconds - the PC's does, every 5 s, and
    so does the phone's - and then says nothing at all for QUIET seconds is not there any more: this worker ends, and
    its models leave the GPU. (Until then the server learnt of such a connection only from TCP's keepalive, two hours
    later; worker.py's sweep() ends such workers too, but only for the addresses named in `pinging`.) One that never asked so - a
    script's single question - is waited for as before. The program, if it is there after all (a computer that slept),
    finds the connection closed and opens a new one."""
    while True:
        time.sleep(10.0)
        idle = time.monotonic() - heard["at"]
        if heard["asked"] >= ASKING and idle >= QUIET:
            log(f"nothing from the program for {idle:.0f} s (it had asked {heard['asked']} times): it is gone - exiting")
            os._exit(0)


if __name__ == "__main__":
    log(f"vlm worker {os.getpid()} started for {DEVICE}")
    threading.Thread(target=load, name="load", daemon=True).start()
    threading.Thread(target=lane, name="lane", daemon=True).start()
    threading.Thread(target=watch, name="watch", daemon=True).start()
    try:
        while True:
            head, body = struct.unpack(">II", read(8))
            meta = json.loads(read(head))
            data = read(body) if body else b""
            heard["at"] = time.monotonic()
            op = meta.get("op")
            if op == "health":                              # answered at once, whatever the lane is doing
                heard["asked"] += 1
                send({"id": meta.get("id"), **state})
            elif op == "cancel":
                cancelled.add(meta.get("target"))
            else:
                jobs.put((meta, data))
    except EOFError:
        log("the program closed the connection: exiting")
    except Exception:                                       # noqa: BLE001
        log("FATAL", traceback.format_exc())
    os._exit(0)
