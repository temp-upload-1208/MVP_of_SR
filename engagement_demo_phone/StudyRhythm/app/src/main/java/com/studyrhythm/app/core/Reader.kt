package com.studyrhythm.app.core

import kotlin.math.expm1
import kotlin.math.ln1p
import kotlin.math.max
import kotlin.math.min

/** A look at the picture: when (phone time), the share of the gaze on text (null: the glasses off the head), the settled
 *  level, the problem the wearer was at (Problems.current; null: none yet). */
class Mark(val t: Double, val on: Double?, val level: Double, val key: String? = null)

/** What a problem took of a stretch (the PC program's reading.Reading.stays): s the wearer was at it, s of that with the
 *  gaze on text, times come to it (for three seconds or more), when first (s after the stretch's start). */
class Stay(val key: String, val problem: Problem) {
    var at = 0.0
    var on = 0.0
    var visits = 0
    var first: Double? = null
}

/** A stretch at one problem, in the order the session went (reading.Reading.visits): s after the start, the share of it
 *  the gaze was on text. */
class Visit(val key: String, val start: Double, var end: Double, var on: Double, var seconds: Double)

/** A stretch of the reading: on text or not, s after the beginning asked for. */
class Run(val start: Double, val end: Double, val on: Boolean)

/** How the reading of a stretch went (the PC program's reading.Reading.course). */
class Course(
    val looked: Double,                     // s with the glasses on
    val on: Double,                         // s of that with the gaze on text
    val longest: Double,                    // the longest stretch read on end
    val leaves: List<Run>,                  // every time the gaze was off the text for three seconds or more
    val runs: List<Run>,                    // the whole of it in order
)

/**
 * The gaze on the text, look by look (the PC program's reading.py, without its reading of problems: whether the gaze is
 * on text is all that is asked here, by rule - Rules.kt).
 *
 * How settled the gaze is on the text is a level 0-1: it rises along a logarithmic curve while the gaze is on text -
 * fast at first - and falls the same curve backwards while it is off. That level is the text's part of the score (Live).
 * It starts at half (BEGIN) and is put back there as the session starts (anew()): a session's first score is 0.5
 * (2026-12-04, as the user asked for it, on the PC program too).
 */
class Reader {
    private val marks = ArrayList<Mark>()
    private var place = uncurve(BEGIN)      // seconds along the settling curve (0..RISE)
    private var stepped: Double? = null     // the last look's time
    private var fresh: Double? = null       // the phone time the level was put back to BEGIN at

    @Synchronized
    fun clear() {
        marks.clear()
        place = uncurve(BEGIN)
        stepped = null
        fresh = null
    }

    /** The session starts at phone time t (Live): the level is put back to BEGIN; the looks noted so far stay. */
    @Synchronized
    fun anew(t: Double) {
        place = uncurve(BEGIN)
        stepped = t
        fresh = t
    }

    /** A look at phone time t found this share of the gaze on text (null: no gaze - the glasses off the head), the
     *  wearer at problem `key`. */
    @Synchronized
    fun note(t: Double, on: Double?, key: String? = null) {
        val before = stepped
        val passed = if (before != null) min(max(t - before, 0.0), SPAN) else 0.0
        stepped = if (before != null) max(t, before) else t
        place = min(RISE, max(0.0, place + (2.0 * (on ?: 0.0) - 1.0) * passed))
        marks.add(Mark(t, on, curve(place), key))
    }

    /** The wearer was at problem `key` from phone time `since` on (Problems: the region was found after the gaze had
     *  rested there): the looks since then are marked so (the PC program's reading.region()). */
    @Synchronized
    fun relabel(since: Double, key: String) {
        for (i in marks.indices.reversed()) {
            val mark = marks[i]
            if (mark.t < since) break
            if (mark.key != key) marks[i] = Mark(mark.t, mark.on, mark.level, key)
        }
    }

    /** What each of the `known` problems took of the phone-time stretch a..b, in their order; those never been at are
     *  left out. Time before the first problem was come to belongs to none. */
    @Synchronized
    fun stays(a: Double, b: Double, known: List<Problem>): List<Stay> {
        val mine = marks.filter { it.t >= a && it.t < b }
        val out = LinkedHashMap<String, Stay>()
        for (problem in known) out[problem.key] = Stay(problem.key, problem)
        val runs = ArrayList<Pair<String, Double>>()        // (key, s) of each stretch at one problem
        for ((i, mark) in mine.withIndex()) {
            val row = out[mark.key ?: continue] ?: continue
            val step = min((if (i + 1 < mine.size) mine[i + 1].t else b) - mark.t, SPAN)
            row.at += step
            row.on += step * (mark.on ?: 0.0)
            if (row.first == null) row.first = mark.t - a
            val last = runs.lastOrNull()
            if (last != null && last.first == row.key) runs[runs.size - 1] = Pair(last.first, last.second + step)
            else runs.add(Pair(row.key, step))
        }
        for ((key, seconds) in runs) if (seconds >= 3.0) out[key]!!.visits++
        return out.values.filter { it.at > 0 }
    }

    /** The phone-time stretch a..b in the order it went: every stretch of `least` seconds or more at one of the `known`
     *  problems; stretches at the same problem that follow one another are one. */
    @Synchronized
    fun visits(a: Double, b: Double, known: Set<String>, least: Double = 3.0): List<Visit> {
        val mine = marks.filter { it.t >= a && it.t < b }
        val runs = ArrayList<DoubleArray>()                 // [start, end, s on text, s] of each, its key beside
        val keys = ArrayList<String>()
        for ((i, mark) in mine.withIndex()) {
            val key = mark.key ?: continue
            if (key !in known) continue
            val step = min((if (i + 1 < mine.size) mine[i + 1].t else b) - mark.t, SPAN)
            if (keys.lastOrNull() == key) {
                val run = runs.last()
                run[1] = mark.t + step
                run[2] += step * (mark.on ?: 0.0)
                run[3] += step
            } else {
                keys.add(key)
                runs.add(doubleArrayOf(mark.t, mark.t + step, step * (mark.on ?: 0.0), step))
            }
        }
        val out = ArrayList<Visit>()
        for ((i, run) in runs.withIndex()) {
            val seconds = run[3]
            if (seconds < least) continue
            val last = out.lastOrNull()
            if (last != null && last.key == keys[i]) {
                last.on = (last.on * last.seconds + run[2]) / (last.seconds + seconds)
                last.end = run[1] - a
                last.seconds += seconds
            } else out.add(Visit(keys[i], run[0] - a, run[1] - a, run[2] / seconds, seconds))
        }
        return out
    }

    /** How settled the gaze was on the text at phone time t; null: no look in the four seconds before, or glasses off. */
    @Synchronized
    fun settled(t: Double): Double? {
        val since = fresh
        for (i in marks.indices.reversed()) {
            val mark = marks[i]
            if (mark.t <= t) {
                if (t - mark.t > 4.0 || mark.on == null) return null
                return if (since != null && mark.t < since && since <= t) BEGIN else mark.level
            }
        }
        return null
    }

    /** How the reading of the phone-time stretch a..b went, whatever the text was. */
    @Synchronized
    fun course(a: Double, b: Double, gap: Double = 2.0, left: Double = 3.0): Course {
        val mine = marks.filter { it.t >= a && it.t < b && it.on != null }
        val step = SPAN
        val runs = ArrayList<DoubleArray>()                 // [on text (1/0), start, end]
        for ((i, mark) in mine.withIndex()) {
            val next = if (i + 1 < mine.size) mine[i + 1].t else b
            val length = min(next - mark.t, step)
            val on = if (mark.on!! >= 0.5) 1.0 else 0.0
            val last = runs.lastOrNull()
            if (last != null && last[0] == on && mark.t - last[2] <= step + 1e-6) last[2] = mark.t + length
            else runs.add(doubleArrayOf(on, mark.t, mark.t + length))
        }
        val joined = ArrayList<DoubleArray>()               // a short look aside belongs to the reading around it
        for ((i, run) in runs.withIndex()) {
            var on = run[0]
            val last = joined.lastOrNull()
            if (on == 0.0 && run[2] - run[1] < gap && last != null && last[0] == 1.0 && i + 1 < runs.size && runs[i + 1][0] == 1.0) on = 1.0
            if (last != null && last[0] == on && run[1] - last[2] <= step + 1e-6) last[2] = run[2]
            else joined.add(doubleArrayOf(on, run[1], run[2]))
        }
        return Course(
            looked = runs.sumOf { it[2] - it[1] },
            on = runs.filter { it[0] == 1.0 }.sumOf { it[2] - it[1] },
            longest = joined.filter { it[0] == 1.0 }.maxOfOrNull { it[2] - it[1] } ?: 0.0,
            leaves = joined.filter { it[0] == 0.0 && it[2] - it[1] >= left }.map { Run(it[1] - a, it[2] - a, false) },
            runs = joined.map { Run(it[1] - a, it[2] - a, it[0] == 1.0) },
        )
    }

    companion object {
        const val EVERY = 1.0               // s between looks here (0.2 until 2026-12-11)
        const val SPAN = 1.5 * EVERY        // s a look counts for at most: the next is due in EVERY seconds, and a longer
                                            // gap (the server slow, the glasses off) is not stretched over
        const val RISE = 12.0               // s of the gaze on text that take the settled level from nothing to all of it
        const val SHARP = 9.0               // how far the curve bends: half the level is there after a quarter of RISE
        const val NEAR = 0.12               // s: the gaze samples this near a picture's time are judged against it
        const val TOLERANCE = 0.022         // of the picture's width: how far beside the print the gaze still counts as on it
        const val BEGIN = 0.5               // the level a session starts at

        /** The settled level 0-1 for `place` seconds along the curve: logarithmic, steep at its start. */
        fun curve(place: Double): Double = ln1p(SHARP * min(max(place, 0.0), RISE) / RISE) / ln1p(SHARP)

        /** The place along the curve (s) where it gives `level`. */
        fun uncurve(level: Double): Double = RISE * expm1(min(max(level, 0.0), 1.0) * ln1p(SHARP)) / SHARP
    }
}
