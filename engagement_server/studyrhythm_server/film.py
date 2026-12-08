"""The glasses' scene video as the phone app forwards it (2026-12-07 evening): the H.264 frames as the Companion sent
them, decoded here, each weighed - how sharp around the gaze -, and the sharpest of a look's stretch judged. Until then
the phone ran a second decoder for the looks, weighed every frame and made a JPEG of one every 0.2 s - work that warmed
it, and a warm phone slows the Companion down (the user: "0.2초마다 사진 보내기, 선명도 재기, (큰 변경) 영상을 풀지 않고
서버로 3개 그냥 다 적용해줘"). The PC program sends its looks as JPEGs, as before.

A look that says "video" carries the frames since the last look one after another in its data part (Annex B; a key frame
with the stream's parameter sets in front):

    video   run      the phone's id of this stream (another: decoded from the next key frame on)
            frames   [[seq, phone time | null, bytes, key, deg/s | null]] in order - seq counts the frames of the run, the
                     gyro's turn at each (the phone's neon.Link.turn) where the glasses send it

A frame missed (the phone's queue let go, a look lost on the way) breaks the chain each frame builds on: decoded again
from the next key frame (KEYLESS frames at most: then as they come, as the phone's own decoder does). The choice is the
phone's Decoder.weigh() as it was: the mean step between neighbours of the luma, every second pixel of AIM x AIM around
the gaze, counting the less the faster the head turned (TURNED); a frame of a still head (STILL_TURN) goes before one
taken while it turned; a frame STALE seconds older than a later one gives way to it. (No burst: 2026-12-07 evening, the
user: "그냥 묶음 캡처 말고, 사진 한장만 보내도 될 것 같아".)
"""

import time

import numpy as np

AIM = 384                               # px: the square around the gaze a frame's sharpness is told by
STALE = 0.35                            # s: a frame this much older than a later one gives way to it
TURNED = 12.0                           # deg/s at which a frame's sharpness counts half
STILL_TURN = 6.0                        # deg/s: the head is still
NEAREST = 0.25                          # s: the gaze sample a frame is weighed around is at most this far from it
KEYLESS = 90                            # frames after a break waited for a key frame, at most
KEPT = 120                              # frames' times kept for frames the decoder gives out late


class Taken:
    """A decoded frame of the stretch: its phone time, the gyro's turn, the frame, how sharp, taken while turning."""
    __slots__ = ("t", "turn", "frame", "sharp", "turning")

    def __init__(self, t, turn, frame, sharp, turning):
        self.t, self.turn, self.frame, self.sharp, self.turning = t, turn, frame, sharp, turning


def sharpness(frame, point):
    """The mean step between neighbours (two pixels apart) of the luma, every second pixel of AIM x AIM around point."""
    plane = frame.planes[0]
    width, height = frame.width, frame.height
    luma = np.frombuffer(plane, np.uint8).reshape(-1, plane.line_size)[:height, :width]
    x, y = (width // 2, height // 2) if point is None else (int(point[0]), int(point[1]))
    left = min(max(x - AIM // 2, 0), max(width - AIM, 0))
    top = min(max(y - AIM // 2, 0), max(height - AIM, 0))
    window = luma[top:min(top + AIM, height - 2) + 2, left:min(left + AIM, width - 2) + 2].astype(np.int16)
    here = window[:-2:2, :-2:2]
    step = np.abs(here - window[:-2:2, 2::2]) + np.abs(here - window[2::2, :-2:2])
    return float(step.mean()) if step.size else 0.0


class Film:
    def __init__(self):
        self.codec, self.run = None, None
        self.last, self.broken, self.keyless = -1, True, 0
        self.times = {}                                     # seq -> (phone time, turn) of frames given to the decoder
        self.decoded = self.skipped = 0
        self.spent = 0.0                                    # s spent decoding and weighing (the look log's ms holds it)

    def open(self):
        import av
        codec = av.CodecContext.create("h264", "r")
        codec.thread_count = 2                              # (slices: a frame comes out with the packet that ends it)
        codec.thread_type = "SLICE"
        self.codec = codec

    def take(self, video, data, gaze):
        """The frames of this look decoded; the one to judge: (phone time, turn, the picture RGB h x w x 3) - None: no
        frame with a time came out (a key frame is waited for). gaze: [(phone time, x, y)] on the head, in time order."""
        import av
        started = time.perf_counter()
        run = video.get("run")
        if run != self.run or self.codec is None:
            self.run, self.last, self.broken, self.keyless, self.times = run, -1, True, 0, {}
            self.open()
        stretch, at = [], 0
        stamps = np.array([g[0] for g in gaze], float)
        for seq, when, size, key, turn in video.get("frames") or ():
            piece = data[at:at + int(size)]
            at += int(size)
            seq = int(seq)
            if seq <= self.last:                            # (sent again after a look was lost: this one was decoded)
                continue
            if seq != self.last + 1:
                self.broken, self.keyless = True, 0
            self.last = seq
            if self.broken:
                if not key and self.keyless < KEYLESS:
                    self.keyless += 1
                    self.skipped += 1
                    continue
                self.broken = False
            self.times[seq] = (None if when is None else float(when), None if turn is None else float(turn))
            if len(self.times) > KEPT:
                for old in sorted(self.times)[:len(self.times) - KEPT]:
                    del self.times[old]
            try:
                packet = av.Packet(piece)
                packet.pts = seq
                frames = self.codec.decode(packet)
            except av.error.FFmpegError:                    # a damaged frame: the next key frame mends it
                self.broken, self.keyless = True, 0
                continue
            for frame in frames:
                self.decoded += 1
                told = self.times.pop(frame.pts, None)
                if told is None or told[0] is None:
                    continue
                t, spun = told
                point = None
                if len(stamps):
                    near = int(np.argmin(np.abs(stamps - t)))
                    if abs(stamps[near] - t) <= NEAREST:
                        point = gaze[near][1:]
                sharp = sharpness(frame, point)
                if spun is not None:
                    sharp /= 1.0 + (spun / TURNED) ** 2
                stretch.append(Taken(t, spun, frame, sharp, spun is not None and spun > STILL_TURN))
        best = None
        for one in stretch:
            if (best is None or one.t - best.t > STALE or (best.turning and not one.turning)
                    or (best.turning == one.turning and one.sharp > best.sharp)):
                best = one
        picture = None if best is None else best.frame.to_ndarray(format="rgb24")
        self.spent = time.perf_counter() - started
        return None if best is None else (best.t, best.turn, picture)
