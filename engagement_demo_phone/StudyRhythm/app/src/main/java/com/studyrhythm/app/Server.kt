package com.studyrhythm.app

import android.content.Context
import com.studyrhythm.app.core.Ask
import com.studyrhythm.app.core.Event
import com.studyrhythm.app.core.Judge
import com.studyrhythm.app.core.Settled
import com.studyrhythm.app.core.Shot
import com.studyrhythm.app.core.Thumb
import com.studyrhythm.app.core.Told
import org.json.JSONArray
import org.json.JSONObject

/**
 * The judging on the user's server3, straight from the phone (the PC program's remote.py and served.py): the worker
 * there (studyrhythm_server/run.sh), reached over SSH (Remote.kt); server1 has the same worker and is asked only when
 * server3 does not come up.
 *
 * Until 2026-12-05 the worker only searched a picture for lines of text and read them, and the app did the rest. Now a
 * look goes there whole - the picture as a JPEG, the gaze samples near it - and the worker's judging.py works out what
 * the app used to: the sheet and where it is, the problem the gaze is at, whether the gaze is on the work, a new
 * problem's text, its picture where the focus fell (the user: "문제 위치 계산이나 이런 부분은 서버에서 처리해도 될 것
 * 같아"). The picture went there before as well, so nothing more leaves the phone.
 *
 * The phone's key for it is "server_key" in the app's folder; its public half has to be put on the servers by the user,
 * in ~/.ssh/authorized_keys with command="/home/user/Workspace/studyrhythm_server/run.sh" (it lets that key run the
 * worker and nothing else).
 */
/** What the server's paper model cut out under the gaze in the picture of phone time `t`: its edge in that picture's
 *  pixels, and what it was told to be - a sheet (true), none (false: a screen, a phone), not told (null). */
class Face(val t: Double, val xs: FloatArray, val ys: FloatArray, val paper: Boolean?)

class Server(context: Context, test: String? = null) : Judge {
    private val link = Remote(context, "server_key", "studyrhythm-phone", Remote.OCR_PLACES, LOADING, test)

    /** The worker runs, has its models on the GPU, and judges looks (an older worker, or a test stand-in, does not). */
    override val ready: Boolean get() = link.ready && link.health.optBoolean("judge")

    /** What 설정 says while the server is not ready (empty: it is). */
    val state: String get() = if (link.ready && !link.health.optBoolean("judge")) OLD else link.state

    fun close() = link.close()

    /** The worker decodes the phone's video itself (film.py, 2026-12-07 evening): the looks send the frames (Shot.clip). */
    val video: Boolean get() = ready && link.health.optBoolean("video")

    override fun look(picture: Shot, ask: Ask): Told {
        val gaze = JSONArray()
        val clip = picture.clip
        if (clip != null) {                                 // (the video: the samples with their own times, the stretch's)
            var i = 0
            while (i + 2 < clip.gaze.size) {
                gaze.put(JSONArray().put(Math.round(clip.gaze[i] * 1000) / 1000.0).put(tenth(clip.gaze[i + 1])).put(tenth(clip.gaze[i + 2])).put(true))
                i += 3
            }
        } else for (i in ask.xs.indices) gaze.put(JSONArray().put(ask.t).put(tenth(ask.xs[i])).put(tenth(ask.ys[i])).put(true))
        val scores = JSONArray()
        for (s in ask.scores) scores.put(JSONArray().put(s[0]).put(orNull(s[1])).put(s[2]).put(orNull(s[3])))
        val way = Session.method                            // 설정's 인식 방식: OCR, SAM, ft-SAM, D-FINE or 룰
        val paper = way == "sam" || way == "ft"             // (ft-SAM: the paper model as under SAM. D-FINE: not asked -
                                                            // the detector alone, 2026-12-08 - and the problems' regions by
        val solving = Session.solve                         // 설정's 문제 분석 보기: off, no picture is kept or captured
        val meta = JSONObject().put("t", ask.t).put("gaze", gaze).put("solving", solving).put("quick", way == "rule")     // a
            .put("surface", paper).put("learnt", if (way == "det") "det" else way == "ft")      // fine-tuned model: ft-SAM's,
            .put("models", if (way == "ft" || way == "det") Session.models else "v1")      // or the detector's - "det", 2026-12-06
            .put("show", (paper || way == "det") && Session.show)     // night; that model's version, 2026-12-07)
            .put("fresh", ask.fresh).put("kept", ask.kept).put("scores", scores).put("burst", false)
        // (no bursts since 2026-12-07 evening - the user: "그냥 묶음 캡처 말고, 사진 한장만 보내도 될 것 같아. 캡쳐 결과가
        // 크게 의미가 없었던것 같아": the server asks for none, the problem's picture is chosen among the looks')
        val (reply, data) = if (clip != null) {
            val frames = JSONArray()
            for (k in clip.seqs.indices) frames.put(JSONArray().put(clip.seqs[k]).put(orNull(clip.times[k])).put(clip.sizes[k])
                .put(clip.keys[k]).put(if (clip.turns[k].isNaN()) JSONObject.NULL else tenth(clip.turns[k])))
            meta.put("video", JSONObject().put("run", clip.run).put("frames", frames))
            link.call("look", meta, clip.data, 8.0)
        } else {
            Session.link?.turn(ask.t)?.let { meta.put("turn", tenth(it)) }    // how fast the head turned then (the gyro)
            link.call("look", meta, picture.jpeg(QUALITY), 8.0)
        }
        reply.optJSONObject("burst")?.let { wanted = Pair(System.nanoTime(), it) }     // (an older worker's: burst())
        val at = if (reply.isNull("t")) ask.t else reply.optDouble("t", ask.t)        // (the video: the frame judged)
        if (reply.optBoolean("waiting")) return Told(null, if (reply.isNull("current")) null else reply.getString("current"),
            reply.optInt("kept"), null, emptyList(), events(reply, data), null, null, null, true)
        val cut = reply.optJSONObject("surface")            // (under "sam", 분석용 모드: what the model cut out under the gaze)
        Session.face = if (cut == null) null else {
            val edge = cut.optJSONArray("outline") ?: JSONArray()
            Face(at, FloatArray(edge.length()) { edge.getJSONArray(it).getDouble(0).toFloat() },
                FloatArray(edge.length()) { edge.getJSONArray(it).getDouble(1).toFloat() },
                if (cut.isNull("paper")) null else cut.optBoolean("paper"))
        }
        val events = events(reply, data)
        val shown = reply.optJSONArray("target")
        val sheet = shown?.getJSONArray(0)?.let { box(it) }
        val regions = ArrayList<Pair<String, DoubleArray>>()
        if (shown != null) {
            val list = shown.getJSONArray(1)
            for (i in 0 until list.length()) regions.add(Pair(list.getJSONArray(i).getString(0), box(list.getJSONArray(i).getJSONArray(1))))
        }
        return Told(if (reply.isNull("on")) null else reply.getDouble("on"), if (reply.isNull("current")) null else reply.getString("current"),
            reply.optInt("kept"), sheet, regions, events, if (reply.isNull("trouble")) null else reply.optString("trouble"),
            if (reply.isNull("raw")) null else reply.optDouble("raw"), if (clip != null) at else null)
    }

    /** What a reply tells of the session (its "events"; the one picture among them is the reply's data part). */
    private fun events(reply: JSONObject, data: ByteArray): List<Event> {
        val events = ArrayList<Event>()
        val told = reply.optJSONArray("events") ?: return events
        for (i in 0 until told.length()) {
            val event = told.getJSONObject(i)
            val kind = event.optString("kind")
            val image = if (kind == "image" || kind == "seen" || kind == "sheet") {       // (one picture a reply: its data part)
                val w = event.optInt("w")
                val h = event.optInt("h")
                if (w > 0 && h > 0 && data.size == w * h) Thumb(w, h, data) else null
            } else null
            events.add(Event(kind, event.optString("key"), event.optDouble("since", 0.0), event.optString("text"),
                event.optDouble("sure", 0.0), event.optDouble("seen", 0.0), image))
        }
        return events
    }

    /** The problems' pictures as the server's choice of them stands (the worker's op "final", 2026-12-06): asked when
     *  문제 분석 is opened. null: the worker there is an older one that does not answer it. */
    override fun settle(again: Boolean, keys: List<String>, sense: Map<String, List<Pair<Double, Boolean>>>): Settled? {
        if (!ready || !link.health.optBoolean("final")) return null
        val said = JSONObject()
        for ((key, marks) in sense) said.put(key, JSONArray().also { list -> for ((at, fine) in marks) list.put(JSONArray().put(at).put(fine)) })
        val meta = JSONObject().put("again", again).put("wait", 6.0).put("ask", JSONArray(keys)).put("sense", said)
        val (reply, data) = link.call("final", meta, null, 14.0)
        val asks = ArrayList<Triple<String, Double, String>>()
        val asked = reply.optJSONArray("asks")
        if (asked != null) for (i in 0 until asked.length()) {
            val one = asked.getJSONArray(i)
            asks.add(Triple(one.getString(0), one.getDouble(1), one.getString(2)))
        }
        return Settled(events(reply, data), reply.optBoolean("more"), reply.optBoolean("busy"), asks)
    }

    @Volatile private var wanted: Pair<Long, JSONObject>? = null

    /** The burst the last reply asked for (judging.py: the wearer has been calm at a problem - the next frames of its
     *  part), taken once; null: none, or asked for more than a second ago. */
    fun wantedBurst(): JSONObject? {
        val held = wanted ?: return null
        wanted = null
        return if (System.nanoTime() - held.first < 1_000_000_000L) held.second else null
    }

    /** The frames gathered for it (Decoder.burst: full-range luma, w x h each), sent as gray JPEGs of quality FINE in one
     *  data part (op "burst", 2026-12-06 evening, the user: "정지된 순간에만 고화질 연속 묶음으로 캡처하기 ... 대신 너무
     *  느리지 않게끔"). Returns how many the server laid into a stretch. */
    fun burst(asked: JSONObject, crops: List<Pair<Double, ByteArray>>, w: Int, h: Int): Int {
        val out = java.io.ByteArrayOutputStream(1 shl 20)
        val sizes = JSONArray()
        val times = JSONArray()
        val turns = JSONArray()                             // deg/s of each frame (the gyro; null: none)
        val glasses = Session.link
        val packed = ByteArray(w * h * 3 / 2)
        java.util.Arrays.fill(packed, w * h, packed.size, 128.toByte())     // (no colour: gray)
        for ((time, luma) in crops) {
            if (luma.size != w * h) continue
            System.arraycopy(luma, 0, packed, 0, w * h)
            val before = out.size()
            android.graphics.YuvImage(packed, android.graphics.ImageFormat.NV21, w, h, null)
                .compressToJpeg(android.graphics.Rect(0, 0, w, h), FINE, out)
            sizes.put(out.size() - before)
            times.put(time)
            turns.put(glasses?.turn(time)?.let { tenth(it) } ?: JSONObject.NULL)
        }
        if (sizes.length() == 0) return 0
        val meta = JSONObject().put("key", asked.opt("key")).put("t", asked.opt("t")).put("box", asked.opt("box"))
            .put("times", times).put("sizes", sizes).put("turns", turns)
        val (reply, _) = link.call("burst", meta, out.toByteArray(), 10.0)
        return reply.optInt("taken")
    }

    /** A sight the server keeps of problem `key` (one of settle()'s asks: its time `at`) as a picture, for the language
     *  model to look at (the worker's op "sight", 2026-12-07: the model is shown pictures, no longer what was read of
     *  them). null: not there, or this worker does not do that. */
    override fun sight(key: String, at: Double): Thumb? {
        if (!ready || !link.health.optBoolean("sight")) return null
        val (reply, data) = link.call("sight", JSONObject().put("key", key).put("at", at), null, 6.0)
        if (reply.optBoolean("gone") || data.isEmpty()) return null
        return gray(data)
    }

    private fun box(numbers: JSONArray) = DoubleArray(4) { numbers.getDouble(it) }

    private fun tenth(value: Double) = Math.round(value * 10) / 10.0

    private fun orNull(value: Double): Any = if (value.isNaN()) JSONObject.NULL else value

    companion object {
        /** A problem's picture as a gray JPEG, for the language model (MainActivity.kinds, Writer). */
        fun jpeg(thumb: Thumb, quality: Int = QUALITY): ByteArray {
            val packed = ByteArray(thumb.w * thumb.h + 2 * ((thumb.w + 1) / 2) * ((thumb.h + 1) / 2))
            System.arraycopy(thumb.v, 0, packed, 0, minOf(thumb.v.size, thumb.w * thumb.h))
            java.util.Arrays.fill(packed, thumb.w * thumb.h, packed.size, 128.toByte())     // (no colour: gray)
            val out = java.io.ByteArrayOutputStream(64 shl 10)
            android.graphics.YuvImage(packed, android.graphics.ImageFormat.NV21, thumb.w, thumb.h, null)
                .compressToJpeg(android.graphics.Rect(0, 0, thumb.w and 1.inv(), thumb.h and 1.inv()), quality, out)
            return out.toByteArray()
        }

        /** A JPEG as a gray picture. */
        fun gray(data: ByteArray): Thumb? {
            val bitmap = android.graphics.BitmapFactory.decodeByteArray(data, 0, data.size) ?: return null
            val w = bitmap.width
            val h = bitmap.height
            val pixels = IntArray(w * h)
            bitmap.getPixels(pixels, 0, w, 0, 0, w, h)
            bitmap.recycle()
            return Thumb(w, h, ByteArray(w * h) { (pixels[it] shr 8 and 0xff).toByte() })     // (gray: its green)
        }

        const val QUALITY = 90              // of the JPEG a picture is sent as
        const val FINE = 97                 // ... a burst's frame (burst())
        const val LOADING = "서버에서 판정을 준비하는 중"
        const val OLD = "서버의 판정 프로그램이 예전 것입니다"
    }
}
