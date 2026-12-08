package com.studyrhythm.app.core

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * What judges a look (Server.kt: the worker on the user's server, its judging.py - the PC program's own reading.py,
 * target.py, flat.py and blocks.py run there): the picture and the gaze samples go there, what it found comes back.
 */
interface Judge {
    /** Its worker runs, has its models on the GPU, and judges looks. */
    val ready: Boolean

    fun look(picture: Shot, ask: Ask): Told

    /** 문제 분석 is opened: the problems' pictures as the server's choice of them stands now (the worker's
     *  judging.Judge.final - Problems.settle). null: this judge does not do that. */
    fun settle(again: Boolean, keys: List<String>, sense: Map<String, List<Pair<Double, Boolean>>>): Settled? = null

    /** A sight of problem `key` the server keeps (one of settle()'s asks: its time `at`), as a picture - for the
     *  language model to look at (2026-12-07). null: not there, or this judge does not do that. */
    fun sight(key: String, at: Double): Thumb? = null
}

/** What the server told when asked to make its choice of the problems' pictures final: what happened (as a look's),
 *  whether pictures are left to tell (`more`) or still being chosen (`busy`), and - of the problems named - what was read
 *  from their best sights, for the language model to say whether it can make the problem out: (key, a sight's time, text). */
class Settled(val events: List<Event>, val more: Boolean, val busy: Boolean, val asks: List<Triple<String, Double, String>>)

/** A look as it is asked: the picture's phone time, the gaze samples near it, and what the server has to be told with
 *  it - the session began again (`fresh`), how many problems were named "캡처 n" so far, the session's scores since the
 *  last look ([phone time, score (NaN: none), bar, the session's start (NaN: none)]). */
class Ask(val t: Double, val xs: DoubleArray, val ys: DoubleArray, val fresh: Boolean, val kept: Int, val scores: List<DoubleArray>)

/** Something that happened in the session, as the server tells it: "entered" (the wearer came to problem `key` at
 *  `since`), "relabel" (the looks from `since` on were at it), "problem" (one not known before: what was read of it, how
 *  surely, when it was first seen), "image" (its picture: since 2026-12-06 of every recognised problem, chosen among all
 *  the looks at it - a sight that can be read), "unread" (the choice was made: no sight of it could be read, it has no
 *  picture) - and, for 캡처 상황, "seen" (that problem's picture as it was recognised) and "sheet" (what was taken for the
 *  sheet). */
class Event(val kind: String, val key: String, val since: Double = 0.0, val text: String = "", val sure: Double = 0.0,
            val seen: Double = 0.0, val image: Thumb? = null)

/** A look as it was judged: the share of the gaze on the work (null: no gaze), the problem the wearer is at, where the
 *  sheet and its problems are in the picture (null: out of sight), what happened since the last look. */
class Told(val on: Double?, val current: String?, val kept: Int, val sheet: DoubleArray?, val regions: List<Pair<String, DoubleArray>>,
           val events: List<Event>, val trouble: String?, val raw: Double? = null, val t: Double? = null,
           val waiting: Boolean = false)
// (t: the phone time of the frame judged, where the server chose it among the video's - Shot.clip; waiting: no frame of
// the video came out there yet - a key frame is waited for -, nothing was judged)

/** A problem: its key, what was read of it, its picture (null: none - not chosen yet, or no sight of it could be read),
 *  how sure the reading was, the phone time it was first seen, its picture as it was recognised (캡처 상황), and what the
 *  choice of its picture came to (null: not made yet; true: `image` is a sight a person can read it by; false: none was). */
class Problem(val key: String, val text: String, val image: Thumb?, val sure: Double, val seen: Double, val first: Thumb? = null,
              val clear: Boolean? = null) {
    fun holding(image: Thumb?) = Problem(key, text, image, sure, seen, first, true)
    fun seeing(first: Thumb?) = Problem(key, text, image, sure, seen, first, clear)
    fun unread() = if (image != null) this else Problem(key, text, null, sure, seen, first, false)
}

/** The looks the server judged, counted (캡처 상황: what the score's text part was made of): all with a gaze; those
 *  counted as on the work with print under the gaze (`text`), counted without any (`region`: in a known problem's
 *  region), and those on print that did not count (`beside`: not the sheet's). */
class Tally(val looks: Int, val text: Int, val region: Int, val beside: Int)

/**
 * The sheet's problems as the wearer works them - as the server tells them since 2026-12-05 (the user: "문제 위치 계산이나
 * 이런 부분은 서버에서 처리해도 될 것 같아", "폰이나 로컬에서는 계산을 최소한으로 해주고 UI/UX만 있게 해도 될 것 같아").
 * Until then this class did the work itself, in a port of the PC program's modules: followed the sheet (Sheet.kt, with
 * FFTs that ran the app out of memory), laid it flat and found the problems' regions (Flat.kt, Blocks.kt), held and cut
 * their pictures. All of that now runs once, on the server, for the PC program and this app alike (the worker's
 * judging.py); those files are gone from the app.
 *
 * What is kept here is what the screens ask: the problem the wearer is at, where the sheet and its problems are in the
 * picture (GazeView), the problems and their pictures, and when each was come to (drops(): 문제 분석). The session's
 * scores are passed on with the next look - where the focus falls is decided where the picture of the problem is held.
 *
 * Without the server nothing of this works: look() says so (null), and the gaze on text is judged by rule alone.
 */
class Problems {
    private val lock = Any()
    @Volatile var judge: Judge? = null
    @Volatile var error: String? = null
        private set

    private var epoch = 0                               // one more with every restart(): an answer about what is gone is let go
    private var renew = true                            // the server is to begin again with the next look
    @Volatile var current: String? = null
        private set
    private val entered = ArrayList<Pair<Double, String>>()
    private val problems = LinkedHashMap<String, Problem>()
    private var kept = 0
    private val scores = ArrayList<DoubleArray>()
    private var sheet: Thumb? = null                    // what was taken for the sheet (캡처 상황)
    private val counts = IntArray(4)                    // looks: all, on print and counted, counted off print, on print not counted

    /** 초기화: everything found so far is let go - the sheet, its problems, their pictures - here and on the server. */
    fun restart() = synchronized(lock) {
        epoch++
        renew = true
        view = null
        current = null
        entered.clear()
        problems.clear()
        kept = 0
        scores.clear()
        sheet = null
        counts.fill(0)
    }

    /** What the server took for the sheet, as it was when it was taken (null: none yet). */
    fun taken(): Thumb? = synchronized(lock) { sheet }

    /** The looks judged on the server so far, by what they came to. */
    fun tally(): Tally = synchronized(lock) { Tally(counts[0], counts[1], counts[2], counts[3]) }

    /** The problems as they were found, in that order. */
    fun captured(): List<Problem> = synchronized(lock) { problems.values.toList() }

    /** (the sheet's box, [(key, box)]) where they were in the picture last looked at; null: out of sight. */
    fun shown() = view

    @Volatile private var view: Pair<DoubleArray, List<Pair<String, DoubleArray>>>? = null

    /** The wearer was at problem `key` from phone time `since` on (Reader.relabel: the looks since then are marked so). */
    @Volatile var came: ((Double, String) -> Unit)? = null

    /**
     * A look at phone time t, judged on the server: the picture and the gaze samples near it (xs, ys). The share of the
     * gaze on the work, as a one-element list (null in it: the server found no gaze) - or null when the look was not
     * judged there (no server, the call failed, 초기화 meanwhile): the caller then judges it by rule. With the video
     * (picture.clip) the list holds the judged frame's phone time as well, or is empty (nothing judged yet).
     */
    fun look(t: Double, picture: Shot, xs: DoubleArray, ys: DoubleArray): List<Double?>? {
        val far = judge ?: return null
        if (!far.ready) return null
        val made: Int
        val ask: Ask
        synchronized(lock) {
            made = epoch
            ask = Ask(t, xs, ys, renew, kept, ArrayList(scores))
            scores.clear()
            renew = false
        }
        val told = try {
            far.look(picture, ask)
        } catch (e: Exception) {
            error = e.toString()
            synchronized(lock) {                            // not heard there: said again with the next look
                if (made == epoch) {
                    scores.addAll(0, ask.scores)
                    renew = renew || ask.fresh
                }
            }
            return null
        }
        val relabelled = ArrayList<Pair<Double, String>>()
        synchronized(lock) {
            if (made != epoch) return null
            take(told.events, relabelled)
            if (told.on != null) {
                val counted = told.on >= 0.5
                val print = (told.raw ?: told.on) >= 0.5
                counts[0]++
                if (counted && print) counts[1]++
                if (counted && !print) counts[2]++
                if (!counted && print) counts[3]++
            }
            current = told.current
            kept = max(kept, told.kept)
            if (!told.waiting) view = told.sheet?.let { Pair(it, told.regions) }
            if (told.trouble != null) error = told.trouble
        }
        for ((since, key) in relabelled) came?.invoke(since, key)
        return when {                                       // (the video: nothing judged yet - or the frame's time with it)
            told.waiting -> emptyList()
            told.t != null -> listOf(told.on, told.t)
            else -> listOf(told.on)
        }
    }

    /** What the server tells of the session (a look's answer, or settle()'s): kept. Under the lock. */
    private fun take(events: List<Event>, relabelled: MutableList<Pair<Double, String>>) {
        for (event in events) when (event.kind) {
            "entered" -> entered.add(Pair(event.since, event.key))
            "relabel" -> relabelled.add(Pair(event.since, event.key))
            "problem" -> problems[event.key] = Problem(event.key, event.text, problems[event.key]?.image, event.sure, event.seen,
                problems[event.key]?.first, problems[event.key]?.clear)
            "image" -> if (event.image != null) problems[event.key] =
                (problems[event.key] ?: Problem(event.key, "", null, 0.0, event.seen)).holding(event.image)
            "unread" -> problems[event.key]?.let { known -> problems[event.key] = known.unread() }
            "seen" -> problems[event.key]?.let { known -> if (event.image != null) problems[event.key] = known.seeing(event.image) }
            "sheet" -> if (event.image != null) sheet = event.image
        }
    }

    /**
     * 문제 분석 is opened: the server makes its choice of the problems' pictures as it stands - of the problem the wearer is
     * still at as well - and what it has to tell is taken in before the page is made (2026-12-06, the user: "분석 결과
     * 탭을 눌렀을 때, 아주 살짝의 로딩이 있어도 되니, 더 정확하고 확실한 상태가 모두 로딩 되면 보여주도록 해줘"; the PC
     * program's served.Reading.settle). keys: the problems whose sights' texts the language model will be asked about;
     * sense: what it said of them. The texts to ask it about - null: there is no server that does this. Not on the
     * main thread: it waits for the server (PATIENCE at most).
     */
    fun settle(keys: List<String>, sense: Map<String, List<Pair<Double, Boolean>>> = emptyMap()): List<Triple<String, Double, String>>? {
        val far = judge ?: return null
        if (!far.ready) return null
        val made = synchronized(lock) { epoch }
        val until = System.currentTimeMillis() + PATIENCE
        var again = false
        var said = sense
        while (true) {
            val told = try {
                far.settle(again, keys, said) ?: return null
            } catch (e: Exception) {
                error = e.toString()
                return null
            }
            val relabelled = ArrayList<Pair<Double, String>>()
            synchronized(lock) {
                if (made != epoch) return null
                take(told.events, relabelled)
            }
            for ((since, key) in relabelled) came?.invoke(since, key)
            again = true
            said = emptyMap()
            if (!(told.more || told.busy) || System.currentTimeMillis() > until) return told.asks
        }
    }

    /** A sight of problem `key` (one of settle()'s asks) as a picture, for the language model (2026-12-07: it is shown
     *  pictures, no longer what was read of them). null: not there. Not on the main thread. */
    fun sight(key: String, at: Double): Thumb? {
        val far = judge ?: return null
        return try { far.sight(key, at) } catch (_: Exception) { null }
    }

    /** The session's score at phone time t (origin: the session's start): passed on to the server with the next look,
     *  where the problem the wearer is at is held and - where the focus falls - captured (the PC program's reading.scored). */
    fun scored(t: Double, score: Double, bar: Double, origin: Double?) = synchronized(lock) {
        scores.add(doubleArrayOf(t, score, bar, origin ?: Double.NaN))
        while (scores.size > UNSENT) scores.removeAt(0)
    }

    /**
     * Where the focus was low, and at which problem: {key: [(start, end) s after a]}. Every stretch of `least` seconds or
     * more the session counted as not focused (`segments`, s after a; the first is the session's start, no fall) is laid
     * at the problems the wearer was at during it: each from the moment it was come to till the next one was - a problem
     * come back to counts again from then on. Pieces shorter than `piece` seconds are left out; time before the first
     * problem belongs to none (the PC program's reading.drops, 2026-12-04: before, a whole stretch went to one problem).
     * Since 2026-12-07 the stretches it is given are Stats.falls: a stretch under the threshold for more than a minute
     * (이탈) is no fall of the focus, and comes here as focused.
     */
    fun drops(a: Double, segments: List<Run>, least: Double = 2.0, piece: Double = 1.0): Map<String, List<Pair<Double, Double>>> {
        val came = synchronized(lock) { entered.sortedBy { it.first } }
        val out = LinkedHashMap<String, MutableList<Pair<Double, Double>>>()
        for ((i, part) in segments.withIndex()) {
            if (part.on || i == 0 || part.end - part.start < least) continue
            for ((k, entry) in came.withIndex()) {
                val (since, key) = entry
                val until = if (k + 1 < came.size) came[k + 1].first else Double.POSITIVE_INFINITY
                val lo = max(a + part.start, since)
                val hi = min(a + part.end, until)
                if (hi - lo < piece) continue
                val spans = out.getOrPut(key) { ArrayList() }
                val last = spans.lastOrNull()
                if (last != null && abs(last.second - (lo - a)) < 1e-6) spans[spans.size - 1] = Pair(last.first, hi - a)
                else spans.add(Pair(lo - a, hi - a))
            }
        }
        return out
    }

    companion object {
        const val UNSENT = 600                          // scores kept for the server while it is not there (two minutes)
        const val PATIENCE = 25000L                     // ms the server's choice of the pictures is waited for (settle())

        /** A problem as it is called on the screen: '12번' when its number was read, else as it was kept ('캡처 3'). */
        fun named(key: String): String = if (key.firstOrNull()?.isDigit() == true) "${key.split('·')[0]}번" else key

        /** The sheet's own number was read of this problem (its key is that number, not the order it was kept in). */
        fun numbered(key: String): Boolean = key.firstOrNull()?.isDigit() == true

        /** What the problems the focus fell at are called in 문제 분석: 문제 1, 문제 2, ... in the order they were come to
         *  (`seen`), with the sheet's own number where it was read ("문제 2 · 12번") - the PC program's reading.labels. */
        fun labels(problems: List<Problem>): Map<String, String> {
            val out = LinkedHashMap<String, String>()
            for ((i, problem) in problems.sortedBy { it.seen }.withIndex())
                out[problem.key] = "문제 ${i + 1}" + if (numbered(problem.key)) " · ${named(problem.key)}" else ""
            return out
        }
    }
}
