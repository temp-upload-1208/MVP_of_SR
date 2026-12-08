package com.studyrhythm.app.core

import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min

/** A stretch of a session: focused or not, from `start` to `end` seconds after its beginning. */
class Stretch(val start: Double, val end: Double, val focused: Boolean)

/** A stretch of a session by its state: "focus", "low" (저하) or "gone" (이탈) - Tracker.states. */
class Phase(val start: Double, val end: Double, val state: String)

/** The figures of a session (the PC program's session.Tracker.stats). */
class Stats(
    val total: Double,
    val focus: Double,
    val away: Double,                       // under the threshold: low + gone
    val low: Double,                        // ... of it 저하: a minute at most at a stretch
    val gone: Double,                       // ... and 이탈: in stretches longer than that (Tracker.GONE)
    val share: Double,
    val longest: Double,
    val mean: Double,
    val runs: List<Double>,
    val breaks: List<Double>,               // when the focus was left (s after the beginning)
    val segments: List<Stretch>,            // the session as stretches, the short ones taken into their neighbours
    val states: List<Phase>,                // ... by their three states
    val falls: List<Stretch>,               // ... with only the 저하 ones counted as not focused: what the problems the
                                            // focus fell at are found by (an 이탈 is no fall of the focus at a problem)
)

/**
 * Focus time: which stretches of a session count as focused, and what they add up to (the PC program's session.py).
 * A session is a row of scores (0-1), one a `window` seconds; a window is focused when its score is at or above the
 * threshold (no score - the glasses off the head - is away). The time is counted as it is, but a stretch is not made of
 * every crossing: a glance away shorter than BLIP between two focused stretches does not end the focus, and a focused
 * moment shorter than BLIP is not a stretch of focus.
 *
 * Under the threshold is one of two things since 2026-12-07 (the user: "몰입 저하는 최대 1분이 넘어갈 경우, 아에 이탈로써,
 * 몰입 저하로써 취급하지 말아줘 ... 지금의 이탈은 저하로 다시 표시해줘"): 저하 (low) - the focus fell, for a minute at most -
 * and 이탈 (gone) - a stretch longer than that: the wearer has left the work. A stretch is the one or the other as a whole:
 * once it has lasted GONE seconds, all of it is 이탈. (What the app called 이탈 until then is 저하.)
 */
class Tracker(val scores: DoubleArray, val window: Double, val threshold: Double) {
    val focused = BooleanArray(scores.size) { scores[it] >= threshold }
    val seconds = scores.size * window

    fun segments(upto: Double? = null): List<Stretch> {
        val limit = if (upto == null) seconds else min(max(upto, 0.0), seconds)
        val count = min(focused.size, ceil(limit / window - 1e-9).toInt())
        val out = ArrayList<Stretch>()
        var from = 0
        for (i in 1..count) {
            if (i == count || focused[i] != focused[from]) {
                out.add(Stretch(from * window, min(i * window, limit), focused[from]))
                from = i
            }
        }
        return out
    }

    /** The stretches of the first `upto` seconds by their three states: the short ones taken into their neighbours
     *  (calm()), those under the threshold told apart by their length (the companion's states()). */
    fun states(upto: Double? = null): List<Phase> = states(calm(segments(upto)))

    /** The figures of 분석하기 and the report, for the first `upto` seconds. away = low + gone (저하, 이탈); the time is
     *  counted as it is, so what the stretches say of 이탈 is never more than the time under the threshold. */
    fun stats(upto: Double? = null): Stats {
        val raw = segments(upto)
        val total = raw.lastOrNull()?.end ?: 0.0
        val focus = raw.filter { it.focused }.sumOf { it.end - it.start }
        val parts = calm(raw)
        val told = states(parts)
        val runs = parts.filter { it.focused }.map { it.end - it.start }
        val breaks = parts.filterIndexed { i, part -> !part.focused && i > 0 && (i < parts.size - 1 || part.end - part.start >= BLIP) }
            .map { it.start }
        val gone = min(total - focus, told.filter { it.state == "gone" }.sumOf { it.end - it.start })
        return Stats(total, focus, total - focus, total - focus - gone, gone, if (total > 0) focus / total else 0.0,
            runs.maxOrNull() ?: 0.0, if (runs.isNotEmpty()) runs.sum() / runs.size else 0.0, runs, breaks, parts, told,
            told.map { Stretch(it.start, it.end, it.state != "low") })
    }

    companion object {
        const val BLIP = 2.0                // s: a stretch shorter than this neither ends a run of focus nor is one
        const val GONE = 60.0               // s under the threshold at a stretch, above which it is 이탈 and not 저하

        private fun joined(stretches: List<Stretch>): List<Stretch> {
            val out = ArrayList<Stretch>()
            for (part in stretches) {
                val last = out.lastOrNull()
                if (last != null && last.focused == part.focused) out[out.size - 1] = Stretch(last.start, part.end, part.focused)
                else out.add(part)
            }
            return out
        }

        /** Stretches with the short ones taken into their neighbours. */
        fun calm(parts: List<Stretch>, least: Double = BLIP): List<Stretch> {
            val last = parts.size - 1
            val bridged = joined(parts.mapIndexed { i, part ->
                Stretch(part.start, part.end, part.focused || (i in 1 until last && part.end - part.start < least))
            })
            return joined(bridged.map { Stretch(it.start, it.end, it.focused && it.end - it.start >= least) })
        }

        /** Stretches (calm()) by their state: "focus", "low" (저하) or "gone" (이탈: longer than `least` seconds). */
        fun states(parts: List<Stretch>, least: Double = GONE): List<Phase> =
            parts.map { Phase(it.start, it.end, if (it.focused) "focus" else if (it.end - it.start > least) "gone" else "low") }

        /** 754 -> "12:34" */
        fun clock(seconds: Double): String {
            val whole = max(seconds, 0.0).toInt()
            return "%02d:%02d".format(whole / 60, whole % 60)
        }

        /** 185 -> "3:05": a time of the session */
        fun moment(seconds: Double): String {
            val whole = max(seconds, 0.0).toInt()
            return "%d:%02d".format(whole / 60, whole % 60)
        }

        /** 2700 -> "45분", 675 -> "11분 15초", 40 -> "40초" */
        fun span(seconds: Double): String {
            val whole = Math.rint(seconds).toInt()
            val minutes = whole / 60
            val rest = whole % 60
            return if (minutes == 0) "${rest}초" else if (rest != 0) "${minutes}분 ${rest}초" else "${minutes}분"
        }

        /** 0.75 -> "75%" - a half goes to the even figure (0.125 -> "12%"), as the PC program writes a share (Python's
         *  ":.0%"): the two say the same of the same session. */
        fun percent(share: Double): String = "${Math.rint(share * 100).toInt()}%"
    }
}
