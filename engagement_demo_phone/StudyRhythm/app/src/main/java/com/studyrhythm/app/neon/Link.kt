package com.studyrhythm.app.neon

import android.util.Log
import android.view.Surface
import com.studyrhythm.app.core.Clip
import com.studyrhythm.app.core.Span
import java.net.HttpURLConnection
import java.net.Proxy
import java.net.URL
import java.nio.ByteBuffer
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference
import kotlin.concurrent.thread
import kotlin.math.abs
import kotlin.math.roundToInt
import org.json.JSONObject

/** A gaze sample: the phone's time (unix s), where in the scene camera's picture, and whether the glasses are on the head. */
class Gaze(val t: Double, val x: Float, val y: Float, val worn: Boolean)

/** {"gaze": url, "world": url, "eye_events": url, ...}: the streams the phone has running (direct RTSP). */
fun status(address: String, timeout: Int = 2000): Map<String, String> {
    val host = address.substringBefore(':')
    val connection = URL("http://$address/api/status").openConnection(Proxy.NO_PROXY) as HttpURLConnection    // never by a proxy
    connection.connectTimeout = timeout
    connection.readTimeout = timeout
    try {
        val result = JSONObject(connection.inputStream.bufferedReader().use { it.readText() }).getJSONArray("result")
        val urls = HashMap<String, String>()
        for (i in 0 until result.length()) {
            val item = result.getJSONObject(i)
            val data = item.optJSONObject("data") ?: continue
            if (item.optString("model") == "Sensor" && data.optString("conn_type") == "DIRECT" && data.optBoolean("connected")) {
                urls[data.getString("sensor")] = "${data.optString("protocol", "rtsp")}://$host:${data.getInt("port")}/?${data.getString("params")}"
            }
        }
        return urls
    } finally {
        connection.disconnect()
    }
}

/** The protobuf varint at data[at]: (its value, where the next field begins). */
private fun varint(data: ByteArray, from: Int, end: Int): Pair<Long, Int> {
    var at = from
    var value = 0L
    var shift = 0
    while (true) {
        if (at >= end || shift > 63) throw IllegalArgumentException("varint")
        val byte = data[at++].toInt() and 0xFF
        value = value or ((byte and 0x7F).toLong() shl shift)
        if (byte and 0x80 == 0) return Pair(value, at)
        shift += 7
    }
}

/** The float fields 1, 2, 3 of a protobuf message (a zero is left out of one: 0 then). */
private fun floats(data: ByteArray, from: Int, end: Int): DoubleArray {
    val out = DoubleArray(3)
    var at = from
    while (at < end) {
        val (key, next) = varint(data, at, end)
        at = next
        val number = (key ushr 3).toInt()
        when ((key and 7).toInt()) {
            5 -> {
                if (at + 4 > end) throw IllegalArgumentException("fixed32")
                val bits = (data[at].toInt() and 0xFF) or ((data[at + 1].toInt() and 0xFF) shl 8) or
                    ((data[at + 2].toInt() and 0xFF) shl 16) or ((data[at + 3].toInt() and 0xFF) shl 24)
                if (number in 1..3) out[number - 1] = Float.fromBits(bits).toDouble()
                at += 4
            }
            0 -> at = varint(data, at, end).second
            1 -> at += 8
            2 -> { val (size, after) = varint(data, at, end); at = after + size.toInt() }
            else -> throw IllegalArgumentException("wire type")
        }
    }
    return out
}

/**
 * One packet of the glasses' motion sensor (rtsp ...?camera=imu, about 110 a second): protobuf ImuPacket - tsNs (1, the
 * phone's unix ns), accelData (2), gyroData (3: x, y, z floats, deg/s), rotVecData (4) (Pupil Labs' realtime API,
 * streaming/imu.py and imu_pb2.py, MIT) - read by hand, no protobuf library. (phone time s, how fast the head turns,
 * deg/s); null: no gyro in it, or not as described.
 */
fun imuTurn(data: ByteArray, start: Int, end: Int): Pair<Double, Double>? = try {
    var at = start
    var t: Long? = null
    var gyro: DoubleArray? = null
    while (at < end) {
        val (key, next) = varint(data, at, end)
        at = next
        val number = (key ushr 3).toInt()
        when ((key and 7).toInt()) {
            0 -> { val (value, after) = varint(data, at, end); at = after; if (number == 1) t = value }
            5 -> at += 4
            1 -> at += 8
            2 -> {
                val (size, after) = varint(data, at, end)
                val stop = after + size.toInt()
                if (stop > end) throw IllegalArgumentException("cut short")
                if (number == 3) gyro = floats(data, after, stop)
                at = stop
            }
            else -> throw IllegalArgumentException("wire type")
        }
    }
    val g = gyro
    if (t == null || g == null) null else Pair(t!! / 1e9, Math.sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]))
} catch (_: Exception) {
    null
}

/**
 * The glasses, live (the PC program's neon.Link): keeps the streams running on threads of their own and starts again
 * whatever stops (the Companion app closed, the glasses unplugged). Nothing is sent but the requests that start the
 * streams. The scene picture is asked for only while there is a Surface to show it on (show()).
 *
 *     link = Link(listOf("127.0.0.1:8080", ...))      the places to ask, in turn, until one answers
 *     link.connected      gaze has arrived within the last two seconds
 *     link.now()          the phone's clock (unix s) as the streams give it; null before the first sample
 *     link.gaze           the latest sample
 *     link.pictured       the time of the scene picture now on the Surface (null: none)
 *     link.grab(take)     the next scene picture in memory, for looking at it (take(still) on the stream's thread)
 *     link.span(a, b)     what the window a <= t < b holds, as Features.eye() wants it
 *     link.turn(t)        how fast the head turned around the phone time t, deg/s (the gyro); null: no IMU then
 */
class Link(addresses: List<String>) {
    val addresses = addresses.map { if (":" in it) it else "$it:8080" }

    @Volatile var address = this.addresses[0]               // the one that answered last
    @Volatile var urls: Map<String, String> = emptyMap()
    @Volatile var problem = ""
    @Volatile var closed = false
    @Volatile var gaze: Gaze? = null
    @Volatile var offset: Double? = null
    @Volatile private var heard = -1e9
    @Volatile var pictured: Double? = null
    @Volatile var pictures = 0                              // scene pictures shown so far
    @Volatile var arrived = 0L                              // scene frames that came so far (설정 > 개발자 모드 > FPS 보기)
    @Volatile var width = 1600                              // of the scene camera's picture, until a frame says otherwise
    @Volatile var height = 1200

    private val lock = Any()
    private val samples = ArrayDeque<Gaze>()
    private val fixations = ArrayDeque<DoubleArray>()       // (start, duration)
    private val saccades = ArrayDeque<DoubleArray>()
    private val blinks = ArrayDeque<DoubleArray>()
    private val spin = Any()
    private val turnTimes = DoubleArray(TURNS)              // the gyro's samples, a ring: phone time, deg/s
    private val turnSpeeds = DoubleArray(TURNS)
    private var turnCount = 0L

    private val video = Any()
    private var surface: Surface? = null
    @Volatile private var decoder: Decoder? = null
    private var decoded: Media? = null
    private val sending = Forward()

    /** The scene's frames go to the server as they are (Forward, forwarded()) instead of being made pictures here: set
     *  by the looks while the server decodes video (2026-12-07 evening). */
    @Volatile var forward = false
        set(value) {
            if (field == value) return
            field = value
            sending.broke()
            decoder?.forward = if (value) sending else null
        }

    init {
        thread(name = "neon-status", isDaemon = true) { look() }
        thread(name = "neon-gaze", isDaemon = true) { run("gaze", ::onGaze) }
        thread(name = "neon-events", isDaemon = true) { run("eye_events", ::onEvent) }
        thread(name = "neon-scene", isDaemon = true) { scene() }
        thread(name = "neon-imu", isDaemon = true) { run("imu", ::onImu) }
    }

    val connected: Boolean
        get() = monotonic() - heard < 2.0

    fun now(): Double? = offset?.let { monotonic() + it }

    fun close() {
        closed = true
        show(null)
    }

    /** Where the scene picture is to be shown from now on (null: nowhere - the stream is dropped). */
    fun show(target: Surface?) {
        synchronized(video) {
            surface = target
            decoder?.close()
            decoder = null
            decoded = null
            if (target == null) pictured = null
        }
    }

    // the threads --------------------------------------------------------------------------------------------------------------
    private fun look() {
        while (!closed) {
            var pause = 2.0
            if (!connected || urls.isEmpty() || (watching() && pictured == null)) {
                for (place in listOf(address) + addresses.filter { it != address }) {
                    try {
                        urls = status(place)
                        problem = ""
                        address = place
                        break
                    } catch (error: Exception) {
                        urls = emptyMap()
                        problem = "$place: $error"
                    }
                }
                if (urls.isEmpty()) pause = 5.0             // nobody there: ask less often
            }
            var waited = 0.0
            while (waited < pause && !closed) {
                Thread.sleep(500)
                waited += 0.5
            }
        }
    }

    private fun watching(): Boolean = synchronized(video) { surface != null }

    /**
     * The next scene picture, in memory (Decoder.grab): take(still) is called with it on the stream's thread. False when
     * there is none to be had that way (no stream yet, or the phone runs no second decoder) - the screen's picture then.
     * Not under the video lock: the thread that asks (the one that draws) is not to wait for the stream's.
     */
    fun grab(take: ((Still) -> Unit)?): Boolean = decoder?.grab(take) ?: false

    /** The next `count` scene pictures' part `box` for the server (Decoder.burst): done(crops, width, height) on the
     *  stream's thread. False: none to be had that way. */
    fun burst(box: IntArray, count: Int, done: (List<Pair<Double, ByteArray>>, Int, Int) -> Unit): Boolean =
        decoder?.burst(box, count, done) ?: false

    /**
     * Keep one stream running: handle(clock, media, packet) for every RTP packet. The connection is read on a thread of
     * its own and the packets handled here (2026-12-04): the scene's packets are decoded here, and a decoder that falls
     * behind must not leave the server's side of the connection full - its answer to a request then lands inside the
     * stream (Rtsp). Behind by more than QUEUED packets: what waits is let go, and gap() is called before the next one
     * (the decoder then waits for a key frame).
     */
    private fun run(name: String, handle: (Clock, Media, Packet) -> Unit, wanted: () -> Boolean = { true }, kind: String? = null,
                    gap: () -> Unit = {}) {
        while (!closed) {
            val url = urls[name]
            if (url == null || !wanted()) {
                Thread.sleep(300)
                continue
            }
            var rtsp: Rtsp? = null
            val began = monotonic()
            var reader: Thread? = null
            try {
                val mine = Rtsp(url)
                rtsp = mine
                val media = mine.play(kind)
                val clock = Clock(media.clock)
                val queue = ArrayBlockingQueue<Pair<Int, ByteArray>>(QUEUED)
                val ended = AtomicReference<Exception?>(null)
                val behind = AtomicInteger(0)
                reader = thread(name = "neon-$name-read", isDaemon = true) {
                    try {
                        while (!closed && wanted()) {
                            val got = mine.next()
                            if (!queue.offer(got)) {
                                queue.clear()
                                behind.incrementAndGet()
                                queue.offer(got)
                            }
                        }
                    } catch (error: Exception) {
                        ended.set(error)
                    } finally {
                        ended.compareAndSet(null, EndOfStream)
                    }
                }
                var dropped = 0
                var slips = 0
                while (true) {
                    val got = queue.poll(500, TimeUnit.MILLISECONDS)
                    if (got == null) {
                        if (ended.get() != null || closed) break
                        continue
                    }
                    if (behind.get() != dropped) {          // packets were let go: what is being put together is broken
                        dropped = behind.get()
                        gap()
                    }
                    if (mine.slips != slips) {
                        slips = mine.slips
                        Log.w(TAG, "$name: out of step and found again ($slips)")
                        gap()
                    }
                    val (channel, data) = got
                    if (channel % 2 == 1) senderReport(data)?.let { clock.report = it }
                    else rtp(data)?.let { handle(clock, media, it) }
                }
                ended.get()?.takeIf { it !== EndOfStream }?.let { throw it }
            } catch (error: Exception) {
                problem = "$name: $error"
                if (!closed) Log.w(TAG, "$name: ended after ${"%.1f".format(monotonic() - began)} s: $error")
            } finally {
                rtsp?.close()
                reader?.interrupt()
            }
            Thread.sleep(1000)
        }
    }

    private fun onGaze(clock: Clock, media: Media, packet: Packet) {
        val t = clock.at(packet.stamp) ?: return
        if (packet.end - packet.start < 9) return
        val buffer = ByteBuffer.wrap(packet.data, packet.start, packet.end - packet.start)
        val x = buffer.float
        val y = buffer.float
        val worn = (buffer.get().toInt() and 0xFF) == 255
        val sample = Gaze(t, x, y, worn && !x.isNaN() && !y.isNaN())
        heard = monotonic()
        offset = t - heard
        synchronized(lock) {
            samples.addLast(sample)
            if (samples.size > KEPT) samples.removeFirst()
        }
        gaze = sample
    }

    private fun onEvent(clock: Clock, media: Media, packet: Packet) {
        if (packet.end - packet.start < 20) return
        val buffer = ByteBuffer.wrap(packet.data, packet.start, packet.end - packet.start)
        val kind = buffer.int
        val start = buffer.long
        val end = buffer.long
        val store = when (kind) {
            0 -> saccades
            1 -> fixations
            4 -> blinks
            else -> return
        }
        if (end < start) return
        synchronized(lock) {
            store.addLast(doubleArrayOf(start / 1e9, (end - start) / 1e9))
            if (store.size > 6000) store.removeFirst()
        }
    }

    private fun onImu(clock: Clock, media: Media, packet: Packet) {
        val (t, speed) = imuTurn(packet.data, packet.start, packet.end) ?: return
        synchronized(spin) {
            if (turnCount > 0 && t <= turnTimes[((turnCount - 1) % TURNS).toInt()]) return     // (in order only)
            val at = (turnCount % TURNS).toInt()
            turnTimes[at] = t
            turnSpeeds[at] = speed
            turnCount++
        }
    }

    /**
     * deg/s: how fast the head turned around the phone time t - the fastest gyro sample within `reach` seconds of it (a
     * picture smears by the fastest moment of its exposure); null: no IMU stream, or none of its samples there (yet).
     * 2026-12-06 night, the user, of smeared captures: frames of moments the head is still ("넣어주고").
     */
    fun turn(t: Double, reach: Double = REACH): Double? {
        synchronized(spin) {
            var fastest: Double? = null
            val first = maxOf(0L, turnCount - TURNS)
            var i = turnCount - 1
            while (i >= first) {                            // from the latest back (a picture is a fraction of a second old)
                val at = (i % TURNS).toInt()
                val time = turnTimes[at]
                if (time < t - reach) break
                if (time <= t + reach) fastest = maxOf(fastest ?: 0.0, turnSpeeds[at])
                i--
            }
            return fastest
        }
    }

    /**
     * The scene stream onto the Surface. Started again (the same stream - its parameter sets unchanged), the decoders are
     * kept and wait for the next key frame: the last picture stays on the screen meanwhile (before 2026-12-04 both were
     * made anew every time).
     */
    private fun scene() {
        run("world", { clock, media, packet ->
            synchronized(video) {
                val target = surface ?: return@synchronized
                var mine = decoder
                if (mine == null || decoded !== media) {
                    if (mine != null && mine.same(media)) mine.again()
                    else {
                        mine?.close()
                        mine = Decoder(target, media) { time, wide, high ->
                            width = wide
                            height = high
                            pictured = time ?: pictured
                            pictures++
                        }
                        mine.aim = { gaze }                 // (a picture's sharpness is told around the gaze)
                        mine.turn = { time -> turn(time) }  // (... and weighed by the gyro, where there is one)
                        sending.broke()                     // (a new stream: forwarded from its first key frame)
                        mine.forward = if (forward) sending else null
                        decoder = mine
                    }
                    decoded = media
                }
                if (packet.marker) arrived++                // (a frame's last packet)
                mine.feed(packet.marker, packet.data, packet.start, packet.end, clock.at(packet.stamp))
            }
        }, ::watching, "video", gap = { synchronized(video) { decoder?.again() } })
    }

    // what the screens and the session read -------------------------------------------------------------------------------------
    /** The first sample at or after the phone time t (samples.size: none). The samples are in the order of their times. */
    private fun from(t: Double): Int {
        var low = 0
        var high = samples.size
        while (low < high) {
            val middle = (low + high) ushr 1
            if (samples[middle].t < t) low = middle + 1 else high = middle
        }
        return low
    }

    /**
     * The sample nearest to the phone time t (the latest when t is unknown). The picture may be seconds behind the gaze
     * (a slow decoder): the sample is looked up by its time, not among the latest ones.
     */
    fun gazeAt(t: Double?): Gaze? {
        if (t == null) return gaze
        synchronized(lock) {
            if (samples.isEmpty()) return null
            val after = from(t)
            if (after == 0) return samples[0]
            if (after == samples.size) return samples[after - 1]
            return if (abs(samples[after].t - t) < abs(samples[after - 1].t - t)) samples[after] else samples[after - 1]
        }
    }

    /** Where the gaze was (picture pixels) in the samples taken on the head within `reach` seconds of the phone time t. */
    fun near(t: Double, reach: Double): Pair<DoubleArray, DoubleArray> {
        val xs = ArrayList<Double>()
        val ys = ArrayList<Double>()
        synchronized(lock) {
            var i = from(t - reach)
            while (i < samples.size && samples[i].t <= t + reach) {
                val sample = samples[i++]
                if (sample.worn) {
                    xs.add(sample.x.toDouble())
                    ys.add(sample.y.toDouble())
                }
            }
        }
        return Pair(xs.toDoubleArray(), ys.toDoubleArray())
    }

    /**
     * The scene's frames since the last call, for the server (forward): with the gyro's turn at each, and the gaze samples
     * on the head over the last of them (the server judges the sharpest of those - film.py). null: none came.
     */
    fun forwarded(): Clip? {
        val units = sending.take()
        if (units.isEmpty()) return null
        val n = units.size
        val data = ByteArray(units.sumOf { it.data.size })
        var at = 0
        for (unit in units) {
            System.arraycopy(unit.data, 0, data, at, unit.data.size)
            at += unit.data.size
        }
        val known = units.mapNotNull { it.time }
        val gaze = ArrayList<Double>()
        if (known.isNotEmpty()) synchronized(lock) {
            val end = known.max() + AROUND
            var i = from(maxOf(known.min(), known.max() - LATEST) - AROUND)
            while (i < samples.size && samples[i].t <= end) {
                val sample = samples[i++]
                if (sample.worn) {
                    gaze.add(sample.t)
                    gaze.add(sample.x.toDouble())
                    gaze.add(sample.y.toDouble())
                }
            }
        }
        return Clip(sending.run, LongArray(n) { units[it].seq }, DoubleArray(n) { units[it].time ?: Double.NaN },
            BooleanArray(n) { units[it].key }, DoubleArray(n) { k -> units[k].time?.let { turn(it) } ?: Double.NaN },
            IntArray(n) { units[it].data.size }, data, gaze.toDoubleArray())
    }

    /** The frames last forwarded did not reach the server: sent again from the last key frame with the next ones. */
    fun lost() = sending.lost()

    /** What the phone-clock stretch a <= t < b holds. */
    fun span(a: Double, b: Double): Span {
        val xs = ArrayList<Double>()
        val ys = ArrayList<Double>()
        val slots = HashSet<Int>()
        val events = ArrayList<DoubleArray>(3)
        synchronized(lock) {
            var i = from(a)
            while (i < samples.size && samples[i].t < b) {
                val sample = samples[i++]
                if (sample.worn) {
                    xs.add(sample.x.toDouble())
                    ys.add(sample.y.toDouble())
                    slots.add(((sample.t - a) / SLOT).toInt())
                }
            }
            for (store in listOf(fixations, saccades, blinks)) {
                events.add(store.filter { it[0] >= a && it[0] < b }.map { it[1] }.toDoubleArray())
            }
        }
        val all = maxOf(1, ((b - a) / SLOT).roundToInt())   // whatever the rate the phone sends at
        return Span(xs.toDoubleArray(), ys.toDoubleArray(), events[0], events[1], events[2], minOf(1.0, slots.size.toDouble() / all))
    }

    /** Blinks a minute over the last `seconds` (null: no stream yet). */
    fun blinkRate(seconds: Double = 60.0): Double? {
        val now = now() ?: return null
        synchronized(lock) {
            return blinks.count { it[0] >= now - seconds } * 60.0 / seconds
        }
    }

    companion object {
        const val KEPT = 40000              // gaze samples kept (more than three minutes at 200 a second)
        const val SLOT = 0.1                // s: the glasses count as on the head in a slot that has a worn sample
        const val QUEUED = 1200             // packets read and not yet handled, at most (the scene's: some three seconds)
        const val TURNS = 1500              // gyro samples kept (some thirteen seconds at 110 a second)
        const val REACH = 0.04              // s on either side of a picture's time whose gyro samples tell how still it was
        const val AROUND = 0.15             // s: the gaze samples forwarded reach this far beyond the frames (forwarded())
        const val LATEST = 0.6              // s: ... over the frames this near the last only (the server judges among those)
        const val TAG = "StudyRhythm"
        private val EndOfStream = Exception("the stream ended")

        fun monotonic(): Double = System.nanoTime() / 1e9
    }
}
