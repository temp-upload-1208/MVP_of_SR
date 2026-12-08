package com.studyrhythm.app.core

import com.studyrhythm.app.neon.Link
import kotlin.concurrent.thread
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min

/** The score of a moment: the model's reading it rests on (row, worn) and the text's part (null: there was none). */
class Reading(val end: Double, val row: DoubleArray?, val score: Double, val worn: Double, val text: Double?)

/**
 * A session as it happens (the PC program's live.py, without a PPG): the glasses' stream -> an engagement score five
 * times a second.
 *
 * The score has two parts. The model's part: every HOP seconds the 30 s that just ended are read into the six eye
 * features, normalised within the wearer against the wearer's own windows so far (one is kept every 30 s: the baseline),
 * and the model gives a score - once BASELINE windows are there (two minutes with the glasses on). The text's part: how
 * settled the gaze is on text at the moment (Reader.settled). Every TICK seconds the score is WEIGHT of the text's part
 * and the rest the model's; all of it the text's while the model has nothing to say yet.
 *
 *   - The session starts by itself once the glasses have been on the head for START seconds.
 *   - A stretch in which the glasses are off the head, or silent, has no score (NaN) and counts as away.
 *   - detach() ends the session and keeps what it came to; attach() begins anew, baseline and all.
 *
 * The model has learnt from made-up people (ModelData.LEARNT) unless the PC program had measured data when it was
 * exported; its scores have not been checked against anyone's reported engagement.
 */
class Live(private val reader: Reader, private val weight: Double = WEIGHT) {
    /** Told every score as it is made: (phone time, score, the focus threshold, the session's start - null: not begun).
     *  The problems' capture goes by it (Problems.scored). */
    @Volatile var scored: ((Double, Double, Double, Double?) -> Unit)? = null

    private class Part(val end: Double, val row: DoubleArray?, val model: Double, val worn: Double)

    private val lock = Any()

    @Volatile var link: Link? = null
        private set
    @Volatile var latest: Reading? = null
        private set
    @Volatile var problem = ""
        private set
    @Volatile private var warm = false                      // the glasses have been on for START seconds
    @Volatile private var first: Double? = null             // when the glasses were first found on the head
    @Volatile private var part: Part? = null
    @Volatile private var joining: Double? = null           // when the model's part first came into the score (beat())

    private var rows = ArrayList<DoubleArray>()             // the baseline: features of the wearer's windows
    private var based: Double? = null                       // when the last of them ended
    private var wanted = false
    private var origin: Double? = null
    private var stopped: Double? = null
    private var scores = DoubleArray(4096)
    private var count = 0
    private var made: Pair<Int, Tracker>? = null

    init {
        thread(name = "live-session", isDaemon = true) { work() }
    }

    private fun clear() {
        rows = ArrayList()
        based = null
        first = null
        warm = false
        latest = null
        part = null
        joining = null
        problem = ""
        wanted = false
        origin = null
        stopped = null
        count = 0
        made = null
    }

    // the glasses ----------------------------------------------------------------------------------------------------------------
    fun attach(link: Link) = synchronized(lock) {
        clear()
        this.link = link
        wanted = true
    }

    fun detach() = synchronized(lock) {
        end()
        link = null
    }

    // the session --------------------------------------------------------------------------------------------------------------
    /** The wearer's own baseline is there: the model's score is part of the whole. */
    val personal: Boolean
        get() = synchronized(lock) { rows.size >= BASELINE }

    val begun: Boolean
        get() = synchronized(lock) { origin != null || stopped != null }

    /** The phone time the session began at (null: not begun). */
    val began: Double?
        get() = synchronized(lock) { origin }

    /** The session starts again (the wearer's baseline stays). */
    fun begin() = synchronized(lock) {
        wanted = link != null
        origin = null
        stopped = null
        count = 0
        made = null
    }

    fun end() = synchronized(lock) {
        if (stopped == null && origin != null) stopped = floor(elapsed())
        wanted = false
    }

    fun elapsed(): Double = synchronized(lock) {
        stopped?.let { return it }
        val start = origin ?: return 0.0
        val now = link?.now() ?: return 0.0
        max(0.0, min(now - start, count * TICK))
    }

    fun tracker(): Tracker? = synchronized(lock) {
        if (count == 0) return null
        val held = made
        if (held != null && held.first == count) return held.second
        val fresh = Tracker(scores.copyOf(count), TICK, Features.THRESHOLD)
        made = Pair(count, fresh)
        fresh
    }

    fun stats(): Stats? = synchronized(lock) { tracker()?.stats(elapsed()) }

    // where it stands ----------------------------------------------------------------------------------------------------------
    /** "unlinked" · "absent" no stream · "off" not on the head · "baseline" the first START seconds · "ready" */
    fun state(): String {
        val link = this.link ?: return "unlinked"
        if (!link.connected) return "absent"
        val gaze = link.gaze
        if (gaze == null || !gaze.worn) return "off"
        return if (warm && (Edition.PROBLEMS || personal)) "ready" else "baseline"
    }

    /** About how many seconds until the session starts (0 once it has). */
    fun wait(): Double {
        val now = link?.now()
        if ((warm && (Edition.PROBLEMS || personal)) || now == null) return 0.0
        val need = if (Edition.PROBLEMS) START else BASELINE * Features.WIN + LAG + HOP / 2    // (the baseline's windows)
        val since = first ?: return need
        return max(0.0, need - (now - since))
    }

    // the reading --------------------------------------------------------------------------------------------------------------
    private fun work() {
        var due: Double? = null                             // the phone time of the model's next reading
        var beat: Double? = null                            // ... of the next score
        var seen: Link? = null
        while (true) {
            Thread.sleep(50)
            val link = this.link
            if (link !== seen) {
                due = null
                beat = null
                seen = link
            }
            val now = link?.now() ?: continue
            var start: Double? = null
            var counted = 0
            var started = false
            val mine = synchronized(lock) {
                if (this.link !== link) return@synchronized false
                val gaze = link.gaze
                if (first == null && gaze != null && gaze.worn) first = now
                val since = first
                if (!warm && since != null && now - since >= START) warm = true
                if (wanted && origin == null && warm && (Edition.PROBLEMS || rows.size >= BASELINE)) {     // the session
                    // starts here (without the problems - Edition.kt - there is no score before the wearer's baseline)
                    origin = now
                    started = true
                }
                start = if (stopped == null) origin else null
                counted = count
                true
            }
            if (!mine) continue
            if (started) reader.anew(now)                   // its first score of the text is 0.5 (Reader.BEGIN)
            var next = due
            if (next == null || now - next > Features.WIN) next = now
            if (next <= now) {                              // the model's part: every HOP seconds
                try {
                    read(link, next)
                } catch (error: Exception) {                // the next reading may do better
                    problem = error.toString()
                    synchronized(lock) { if (this.link === link) part = null }
                }
                next += HOP
            }
            due = next
            val origin = start
            var tick = beat
            if (origin != null) tick = origin + counted * TICK              // in step with the session: one score a TICK
            else if (tick == null || now - tick > 1.0) tick = now
            while (tick <= now) {                           // the score: every TICK seconds
                beat(link, tick, origin)
                tick += TICK
            }
            beat = tick
        }
    }

    /** The model's reading at phone time `end`: the features of the WIN seconds up to LAG before it, and their score. */
    private fun read(link: Link, end: Double) {
        val a = end - LAG - Features.WIN
        val b = end - LAG
        val span = link.span(a, b)
        var row: DoubleArray? = null
        var score = Double.NaN
        val mine: ArrayList<DoubleArray>
        var last: Double?
        synchronized(lock) {
            mine = ArrayList(rows)
            last = based
        }
        if (span.worn >= WORN) {
            val features = Features.eye(span)
            row = features
            val since = last
            val kept = span.worn >= FULL && (since == null || b - since >= Features.WIN - 1e-6)
            if (kept) {                                     // one window in every WIN seconds: they do not overlap
                mine.add(features)
                last = b
            }
            if (mine.size >= BASELINE) score = Features.score(if (kept) mine else mine + listOf(features))
        }
        synchronized(lock) {
            if (this.link !== link) return
            rows = mine
            based = last
            part = Part(end, row, score, span.worn)
        }
    }

    /** The score at phone time t: the model's part as it was last read, with how settled the gaze is on the text now.
     *  The model's part comes into the score little by little, over JOIN seconds from its first reading (the PC program's
     *  live.JOIN; 2026-12-07, the user: "2분쯤에 모델 점수가 들어오면서 임의로 확 낮아지는 경우가 있어 ... 현재의 몰입도
     *  점수에다가 기여를 하게 되는거지, 갑자기 확 떨어지게끔 하지는 않았으면 좋겠어") - until then it was half of the score
     *  from the tick it was first there. */
    private fun beat(link: Link, t: Double, origin: Double?) {
        var read = part
        if (read != null && t - read.end > 3 * HOP) read = null             // not read for long: there is none
        var score = read?.model ?: Double.NaN
        var text: Double? = null
        if (!score.isNaN() && joining == null) joining = t
        if (weight > 0) {
            text = reader.settled(t)                        // (null: no look lately, or the glasses off the head)
            if (text != null && !score.isNaN()) {
                val share = (1 - weight) * min(1.0, max(0.0, t - (joining ?: t)) / JOIN)
                score = (1 - share) * text + share * score
            } else if (text != null) score = text
        }
        synchronized(lock) {
            if (this.link !== link) return
            latest = Reading(t, read?.row, score, read?.worn ?: 0.0, text)
            if (origin != null && this.origin == origin && stopped == null) {
                if (count == scores.size) scores = scores.copyOf(count * 2)
                scores[count++] = score
            }
        }
        try {
            scored?.invoke(t, score, Features.THRESHOLD, origin)
        } catch (error: Exception) {                        // (what is told of it never stops the scores)
            problem = error.toString()
        }
    }

    companion object {
        const val HOP = 5.0                 // s between the model's readings; each is of the WIN seconds before it
        const val TICK = 0.2                // s between scores
        const val LAG = 1.5                 // s a window is read after its end: a fixation or a blink is reported once it is over
        const val BASELINE = 4              // windows of the wearer before the model's score
        const val START = 10.0              // s with the glasses on before the session starts
        const val WORN = 0.5                // the share of a window with the glasses on: to be read at all,
        const val FULL = 0.8                // ... to join the baseline
        const val WEIGHT = 0.5              // of the text's score in the whole, once the model's is there
        const val JOIN = 60.0               // s over which the model's part comes to its full share of the score
    }
}
