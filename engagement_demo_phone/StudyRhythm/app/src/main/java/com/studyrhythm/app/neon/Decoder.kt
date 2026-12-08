package com.studyrhythm.app.neon

import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.os.Build
import android.view.Surface
import com.studyrhythm.app.core.Edition
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.util.Base64
import kotlin.math.abs

/**
 * H.264 as it comes in RTP packets (RFC 6184: single units, STAP-A, FU-A) -> pictures on a Surface, with the phone's
 * own decoder. feed() is called with every packet of the stream, on the stream's thread; a frame is given to the
 * decoder when its last packet (the marker) has come, and what the decoder has ready is shown at once.
 *
 * Every frame also goes to a second decoder that makes pictures in memory, not on the screen (2026-12-04: the looks at
 * the scene took the picture off the screen - TextureView.getBitmap, a 1600 x 1200 copy on the thread that draws -
 * every 0.2 s, and the video on the phone stuttered; the PC program has always looked at its own decoded frames). Its
 * pictures are let go as they come, unless one was asked for: grab(take) - take(still) is called on the stream's thread
 * with the next one, the planes copied (Still). Where the phone cannot run the second decoder, grab() says false.
 *
 * Since 2026-12-06 evening (the user, of smeared captures: "0.2초마다 최근 6프레임 중 가장 선명한 프레임을 보내기",
 * "정지된 순간에만 고화질 연속 묶음으로 캡처하기 ... 대신 너무 느리지 않게끔") every picture is weighed as it comes - how
 * sharp it is around the gaze (aim): the mean step between neighbours of its luma, every second pixel of AIM x AIM - and
 * the sharpest since the last grab is the one handed out, not just the next. And burst(box, count, done) gathers the
 * next `count` pictures' part `box` of the luma (full range) for the server.
 *
 * Where the glasses send their gyro (Link.turn, 2026-12-06 night, the user: "넣어주고"), a picture of a still head
 * (STILL_TURN) goes before any taken while it turned, a turning one counts the less the faster (TURNED), a look waits a
 * moment (HOLD) for a still head's picture while the head turns, and a burst takes only pictures of a still head: the
 * step between pixels alone takes a noisy dark picture, or one of more print, for a sharp one - the gyro is not fooled so.
 */
class Decoder(surface: Surface, media: Media, private val shown: (time: Double?, width: Int, height: Int) -> Unit) {
    private val described = media.fmtp["sprop-parameter-sets"] ?: ""
    private val codec = MediaCodec.createDecoderByType("video/avc")
    private val unit = ByteArrayOutputStream(1 shl 16)
    private val info = MediaCodec.BufferInfo()
    private val times = HashMap<Long, Double?>()            // the phone time of each frame given to the decoder
    private val sets = ArrayList<ByteArray>()               // the stream's parameter sets
    private var frames = 0L
    private var key = false                                 // the frame being put together is a key frame
    private var keyed = false                               // a key frame has been given: pictures can be made
    private var waited = 0                                  // frames let go while waiting for one
    private var painted = 0L                                // when a picture went to the screen last (nanoTime)
    private var width = 1600
    private var height = 1200

    // the second decoder: pictures in memory, for looking at them
    @Volatile private var still: MediaCodec? = null
    private val stillInfo = MediaCodec.BufferInfo()
    private val stillTimes = HashMap<Long, Double?>()
    private var stillFrames = 0L
    private var stillKeyed = false
    private var stillWaited = 0
    private var held = Still()                              // the picture handed out last
    private var candidate = Still()                         // the sharpest since then (its time null: none yet)
    private var sharpest = -1.0
    private var candidateTurning = false                    // the candidate was taken while the head turned (the gyro)
    private var handed = 0L                                 // when a picture was handed out last (nanoTime)
    @Volatile private var wanted: ((Still) -> Unit)? = null
    @Volatile var aim: () -> Gaze? = { null }               // the gaze now (Link): where a picture's sharpness is told
    @Volatile var turn: (Double) -> Double? = { null }      // how fast the head turned at a phone time, deg/s (Link.turn)
    /** Where the frames go as they are, for the server to decode (Forward, 2026-12-07 evening) - null: the second
     *  decoder makes the pictures here, as before. While it is set the second decoder is let go (made again once not). */
    @Volatile var forward: Forward? = null
    private var dropped = false                             // the second decoder was let go for the forwarding
    private val prefix: ByteArray                           // the parameter sets, in front of each key frame forwarded
    @Volatile private var gathering: Burst? = null

    /** A burst being gathered (burst()). */
    private class Burst(val box: IntArray, val count: Int, val done: (List<Pair<Double, ByteArray>>, Int, Int) -> Unit,
                        val until: Long) {
        val crops = ArrayList<Pair<Double, ByteArray>>()
    }

    init {
        for (part in (media.fmtp["sprop-parameter-sets"] ?: "").split(',')) {    // the stream's parameter sets
            if (part.isEmpty()) continue
            val set = try {
                Base64.getDecoder().decode(part.trim())
            } catch (_: IllegalArgumentException) {
                continue
            }
            if (set.isEmpty()) continue
            unit.write(START)
            unit.write(set)
            sets.add(set)
        }
        prefix = unit.toByteArray()
        codec.configure(format(false), surface, null, 0)
        codec.start()
        still = if (Edition.PROBLEMS) inMemory() else null  // (no looks without the problems: no second decoder)
    }

    /** The second decoder, started; null: the phone runs none. */
    private fun inMemory(): MediaCodec? = try {
        val made = MediaCodec.createDecoderByType("video/avc")
        try {
            made.configure(format(true), null, null, 0)
            made.start()
            made
        } catch (e: Exception) {
            made.release()
            null
        }
    } catch (_: Exception) {
        null
    }

    private fun format(inMemory: Boolean): MediaFormat {
        val format = MediaFormat.createVideoFormat("video/avc", 1600, 1200)
        for (set in sets) when (set[0].toInt() and 0x1F) {
            7 -> format.setByteBuffer("csd-0", ByteBuffer.wrap(START + set))
            8 -> format.setByteBuffer("csd-1", ByteBuffer.wrap(START + set))
        }
        format.setInteger(MediaFormat.KEY_MAX_INPUT_SIZE, 1 shl 21)
        if (Build.VERSION.SDK_INT >= 30) format.setInteger(MediaFormat.KEY_LOW_LATENCY, 1)
        if (inMemory) format.setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible)
        return format
    }

    /** The stream `media` is the one this decoder was made for (the same parameter sets): it can go on with it. */
    fun same(media: Media): Boolean = (media.fmtp["sprop-parameter-sets"] ?: "") == described

    /** The stream broke off (started again, or packets were let go): what was being put together is let go, and both
     *  decoders wait for the next key frame. What is on the screen stays there till then. */
    fun again() {
        unit.reset()
        key = false
        keyed = false
        waited = 0
        stillKeyed = false
        stillWaited = 0
        forward?.broke()                                    // (the server too: from the next key frame)
        if (still == null && Edition.PROBLEMS && forward == null) {     // (let go after an error: tried once more)
            still = inMemory()
            dropped = false
        }
    }

    /** The sharpest picture since the last one handed out (with the next), to take(still) on the stream's thread;
     *  false: this phone makes no pictures in memory. */
    fun grab(take: ((Still) -> Unit)?): Boolean {
        if (still == null) return false
        wanted = take
        return true
    }

    /** The next `count` pictures' part `box` (left, top, right, bottom; even) of the luma, full range: done(crops, width,
     *  height) on the stream's thread once they are there (or two seconds have gone by). False: no pictures in memory. */
    fun burst(box: IntArray, count: Int, done: (List<Pair<Double, ByteArray>>, Int, Int) -> Unit): Boolean {
        if (still == null || box.size < 4 || box[2] - box[0] < 8 || box[3] - box[1] < 8) return false
        gathering = Burst(box.copyOf(), count, done, System.nanoTime() + 2_000_000_000L)
        return true
    }

    private fun begin(kind: Int) {
        unit.write(START)
        if (kind == 5) key = true                           // an IDR slice
    }

    /** Add one packet's payload (data[start until end]); `time`: the phone time of its frame. */
    fun feed(marker: Boolean, data: ByteArray, start: Int, end: Int, time: Double?) {
        val size = end - start
        if (size <= 0) return
        val kind = data[start].toInt() and 0x1F
        when {
            kind in 1..23 -> {
                begin(kind)
                unit.write(data, start, size)
            }
            kind == 24 -> {                                 // several units in one packet
                var at = start + 1
                while (at + 2 <= end) {
                    val length = u16(data, at)
                    if (length == 0 || at + 2 + length > end) break
                    begin(data[at + 2].toInt() and 0x1F)
                    unit.write(data, at + 2, length)
                    at += 2 + length
                }
            }
            kind == 28 && size > 2 -> {                     // one unit over several packets
                val head = data[start + 1].toInt()
                if ((head and 0x80) != 0) {
                    begin(head and 0x1F)
                    unit.write((data[start].toInt() and 0xE0) or (head and 0x1F))
                }
                unit.write(data, start + 2, size - 2)
            }
        }
        if (!marker) return
        val frame = unit.toByteArray()
        val whole = key
        unit.reset()
        key = false
        val ahead = forward
        if (ahead != null) {                                // the frame as it is, to the server; no picture made here
            still?.let {
                still = null
                dropped = true
                wanted = null
                gathering = null
                release(it)
            }
            ahead.add(if (whole) prefix + frame else frame, whole, time)
        } else {
            if (dropped && still == null && Edition.PROBLEMS) {         // (forwarded no more: pictures here again, from
                dropped = false                                         // the next key frame)
                still = inMemory()
                stillKeyed = false
                stillWaited = 0
            }
            inMemory(frame, whole, time)
        }
        if (!keyed) {                                       // nothing can be shown before a key frame (three seconds
            if (!whole && ++waited < 90) return             // at most: a stream without any is decoded as it comes)
            keyed = true
        }
        val index = codec.dequeueInputBuffer(10_000)
        if (index < 0) {                                    // the decoder is not taking frames: begin again at a key frame
            keyed = false
            waited = 0
            drain()
            return
        }
        val buffer = codec.getInputBuffer(index)
        if (buffer == null || buffer.capacity() < frame.size) {
            codec.queueInputBuffer(index, 0, 0, 0, 0)
            keyed = false
            waited = 0
            return
        }
        buffer.clear()
        buffer.put(frame)
        val stamp = ++frames * 33_333L
        if (times.size > 64) times.clear()
        times[stamp] = time
        codec.queueInputBuffer(index, 0, frame.size, stamp, 0)
        drain()
    }

    private fun drain() {
        while (true) {
            val index = codec.dequeueOutputBuffer(info, 0)
            if (index >= 0) {
                val time = times.remove(info.presentationTimeUs)
                val now = System.nanoTime()
                val show = now - painted >= SHOWN           // (not every picture goes to the screen: see SHOWN)
                codec.releaseOutputBuffer(index, show)
                if (show) {
                    painted = now
                    shown(time, width, height)
                }
            } else if (index == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                val format = codec.outputFormat
                width = if (format.containsKey("crop-right")) format.getInteger("crop-right") - format.getInteger("crop-left") + 1
                else format.getInteger(MediaFormat.KEY_WIDTH)
                height = if (format.containsKey("crop-bottom")) format.getInteger("crop-bottom") - format.getInteger("crop-top") + 1
                else format.getInteger(MediaFormat.KEY_HEIGHT)
            } else if (index == MediaCodec.INFO_TRY_AGAIN_LATER) {
                return
            }
        }
    }

    /** The frame to the second decoder too (from a key frame on, as the first); a failing one is let go for good. */
    private fun inMemory(frame: ByteArray, whole: Boolean, time: Double?) {
        val decoder = still ?: return
        if (!stillKeyed) {
            if (!whole && ++stillWaited < 90) return
            stillKeyed = true
        }
        try {
            val index = decoder.dequeueInputBuffer(5_000)
            if (index < 0) {
                stillKeyed = false
                stillWaited = 0
                drainStill(decoder)
                return
            }
            val buffer = decoder.getInputBuffer(index)
            if (buffer == null || buffer.capacity() < frame.size) {
                decoder.queueInputBuffer(index, 0, 0, 0, 0)
                stillKeyed = false
                stillWaited = 0
                return
            }
            buffer.clear()
            buffer.put(frame)
            val stamp = ++stillFrames * 33_333L
            if (stillTimes.size > 64) stillTimes.clear()
            stillTimes[stamp] = time
            decoder.queueInputBuffer(index, 0, frame.size, stamp, 0)
            drainStill(decoder)
        } catch (_: Exception) {                            // (a codec error) the looks go back to the screen's picture
            still = null
            release(decoder)
        }
    }

    private fun drainStill(decoder: MediaCodec) {
        while (true) {
            val index = decoder.dequeueOutputBuffer(stillInfo, 0)
            if (index == MediaCodec.INFO_TRY_AGAIN_LATER) return
            if (index < 0) continue                         // its format or buffers changed: nothing to do here
            val time = stillTimes.remove(stillInfo.presentationTimeUs)
            if (time != null) weigh(decoder, index, time)
            decoder.releaseOutputBuffer(index, false)
            val take = wanted                               // (the head turning: a moment's wait for a still one - HOLD)
            if (take != null && candidate.time != null && (!candidateTurning || System.nanoTime() - handed > HOLD)) {
                wanted = null                               // the sharpest since the last: handed out; the one handed out
                val given = candidate                       // before is free again (the next grab is asked only after
                candidate = held                            // its look is done)
                held = given
                candidate.time = null
                sharpest = -1.0
                candidateTurning = false
                handed = System.nanoTime()
                take(held)
            }
        }
    }

    /** Picture `index`: how sharp around the gaze - kept (candidate) when the sharpest since the last handed out, or when
     *  the one kept is STALE - and its part for a burst being gathered. */
    private fun weigh(decoder: MediaCodec, index: Int, time: Double) {
        val image = try {
            decoder.getOutputImage(index)
        } catch (_: Exception) {
            null
        } ?: return
        try {
            if (image.planes.size < 3) return
            val crop = image.cropRect
            val luma = image.planes[0]
            val buffer = luma.buffer
            val row = luma.rowStride
            val step = luma.pixelStride
            val w = crop.width()
            val h = crop.height()
            val gaze = aim()
            val gx = if (gaze != null && gaze.worn) gaze.x.toInt() else w / 2
            val gy = if (gaze != null && gaze.worn) gaze.y.toInt() else h / 2
            val left = (gx - AIM / 2).coerceIn(0, maxOf(w - AIM, 0))
            val top = (gy - AIM / 2).coerceIn(0, maxOf(h - AIM, 0))
            var sum = 0L
            var count = 0
            var y = top
            while (y < minOf(top + AIM, h - 2)) {
                var at = (crop.top + y) * row + (crop.left + left) * step
                var x = left
                while (x < minOf(left + AIM, w - 2)) {
                    val v = buffer.get(at).toInt() and 0xFF
                    sum += abs(v - (buffer.get(at + 2 * step).toInt() and 0xFF)) + abs(v - (buffer.get(at + 2 * row).toInt() and 0xFF))
                    count++
                    at += 2 * step
                    x += 2
                }
                y += 2
            }
            val spun = turn(time)
            val turning = spun != null && spun > STILL_TURN
            var sharp = sum.toDouble() / maxOf(count, 1)
            if (spun != null) sharp /= 1.0 + (spun / TURNED) * (spun / TURNED)
            val kept = candidate.time                       // (a still head's picture goes before any of a turning one)
            if (kept == null || time - kept > STALE || (candidateTurning && !turning) ||
                (candidateTurning == turning && sharp > sharpest)) {
                if (copy(image, candidate, time)) {
                    sharpest = sharp
                    candidateTurning = turning
                }
            }
            gathering?.let { gather(image, it, time, spun == null || spun <= STILL_TURN) }
        } catch (_: Exception) {
        } finally {
            image.close()
        }
    }

    /** The picture into `into`: its crop and its three planes as they are. */
    private fun copy(image: android.media.Image, into: Still, time: Double): Boolean {
        return try {
            val crop = image.cropRect
            into.left = crop.left
            into.top = crop.top
            into.width = crop.width()
            into.height = crop.height()
            for (k in 0 until 3) {
                val plane = image.planes[k]
                val buffer = plane.buffer
                buffer.rewind()
                val size = buffer.remaining()
                buffer.get(into.room(k, size), 0, size)
                into.rows[k] = plane.rowStride
                into.steps[k] = plane.pixelStride
            }
            into.time = time
            true
        } catch (_: Exception) {
            into.time = null
            false
        }
    }

    /** The picture's part for the burst being gathered (full range luma) - only of a still head (still: the gyro says so,
     *  or there is none); done() once there are enough, or two seconds have gone by. */
    private fun gather(image: android.media.Image, burst: Burst, time: Double, still: Boolean) {
        val crop = image.cropRect
        val (left, top, right, bottom) = burst.box.toList()
        if (still && right <= crop.width() && bottom <= crop.height()) {
            val luma = image.planes[0]
            val buffer = luma.buffer
            val row = luma.rowStride
            val step = luma.pixelStride
            val w = right - left
            val out = ByteArray(w * (bottom - top))
            val line = ByteArray(w)
            var at = 0
            for (y in top until bottom) {
                val from = (crop.top + y) * row + (crop.left + left) * step
                if (step == 1) {
                    buffer.position(from)
                    buffer.get(line, 0, w)
                    for (x in 0 until w) out[at++] = Still.LUMA[line[x].toInt() and 0xFF]
                } else {
                    for (x in 0 until w) out[at++] = Still.LUMA[buffer.get(from + x * step).toInt() and 0xFF]
                }
            }
            burst.crops.add(Pair(time, out))
        }
        if (burst.crops.size >= burst.count || System.nanoTime() > burst.until) {
            gathering = null
            burst.done(burst.crops, right - left, bottom - top)
        }
    }

    private fun release(decoder: MediaCodec) {
        try {
            decoder.stop()
        } catch (_: Exception) {
        }
        try {
            decoder.release()
        } catch (_: Exception) {
        }
    }

    fun close() {
        release(codec)
        still?.let { release(it) }
        still = null
        wanted = null
        gathering = null
    }

    companion object {
        private val START = byteArrayOf(0, 0, 0, 1)

        /**
         * ns between the pictures that go to the screen: about five a second of the camera's 12.5 (every third one), the
         * pace of the looks. 2026-12-07, the user, of the phone warming up and the glasses' pictures then coming slower:
         * "전송 hz를 좀 낮추는거 어때. 보여지는게 좀 끊겨서 보여도 괜찮을 것 같아 오히려 느려지는게 문제지" - what the
         * glasses send and the Companion app hands on cannot be asked for slower, and every frame has to be decoded (each
         * builds on the one before); what can be left out is drawing them all. The pictures in memory (the looks, the
         * bursts) are not touched: they still see every frame.
         * 0 again since 2026-12-07 18:10 - every picture is shown, the camera's 12.5 a second (the user: "12.5장으로
         * 되돌리기", once the looks' decoding, weighing and JPEGs had moved to the server: Forward).
         */
        private const val SHOWN = 0L
        private const val AIM = 384                        // px: the square around the gaze a picture's sharpness is told by
        private const val STALE = 0.35                      // s: a kept picture older than this gives way to the next
        private const val TURNED = 12.0                     // deg/s at which a picture's sharpness counts half
        private const val STILL_TURN = 6.0                  // deg/s: the head is still (a burst takes only such pictures)
        private const val HOLD = 600_000_000L               // ns a look waits, at most, for a still head's picture
    }
}
