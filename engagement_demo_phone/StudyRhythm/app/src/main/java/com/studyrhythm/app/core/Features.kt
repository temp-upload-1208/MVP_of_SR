package com.studyrhythm.app.core

import kotlin.math.ln
import kotlin.math.sqrt

/**
 * A stretch of what the glasses gave (the PC program's neon.Span): the gaze of the samples taken while worn (scene-camera
 * pixels), the lengths (s) of the fixations, saccades and blinks that began in it, and the share of the stretch the
 * glasses were on the head and sending (0-1).
 */
class Span(
    val x: DoubleArray,
    val y: DoubleArray,
    val fixations: DoubleArray,
    val saccades: DoubleArray,
    val blinks: DoubleArray,
    val worn: Double,
)

/**
 * From a window of the glasses' signals to an engagement score: the PC program's engine.py, for the six eye features.
 *
 *   eye(span)       module 1's gaze 3 + blink 3 features of a 30 s window
 *   score(rows)     module 2: each feature normalised within the wearer (against the wearer's own windows, `rows`),
 *                   the ridge regression's E (1-5) of the last window, brought to 0-1: (E - 1) / 4
 *
 * The coefficients are the PC program's (ModelData.kt, written by tools/export_model.py); the unit test compares both
 * functions with the PC program's own numbers.
 */
object Features {
    const val WIN = ModelData.WIN
    const val THRESHOLD = ModelData.THRESHOLD       // of the score: focused from here up

    /** The standard deviation as numpy's std(ddof=1); NaN for fewer than two values. */
    fun deviation(values: DoubleArray): Double {
        if (values.size < 2) return Double.NaN
        val mean = values.average()
        var squares = 0.0
        for (value in values) squares += (value - mean) * (value - mean)
        return sqrt(squares / (values.size - 1))
    }

    /** gaze_dispersion, fix_dur_mean, saccade_rate, blink_rate, blink_dur_mean, eye_closed_frac (NaN: not to be had). */
    fun eye(span: Span): DoubleArray {
        val out = DoubleArray(6)
        out[0] = if (span.x.size > 10) ln(deviation(span.x) + deviation(span.y)) else Double.NaN
        out[1] = if (span.fixations.isNotEmpty()) ln(span.fixations.average()) else Double.NaN
        out[2] = span.saccades.size / WIN
        out[3] = span.blinks.size / WIN * 60
        out[4] = if (span.blinks.isNotEmpty()) span.blinks.average() else Double.NaN
        out[5] = span.blinks.sum() / WIN
        for (i in out.indices) if (!out[i].isFinite()) out[i] = Double.NaN
        return out
    }

    /** The score (0-1) of the last of the wearer's windows `rows` (six features each). */
    fun score(rows: List<DoubleArray>): Double {
        val last = rows.last()
        var e = ModelData.LEVEL
        for (c in ModelData.COLUMNS.indices) {
            var count = 0
            var sum = 0.0
            for (row in rows) if (!row[c].isNaN()) {
                count++
                sum += row[c]
            }
            val mean = if (count > 0) sum / count else Double.NaN
            var spread = Double.NaN
            if (count > 1) {
                var squares = 0.0
                for (row in rows) if (!row[c].isNaN()) squares += (row[c] - mean) * (row[c] - mean)
                spread = sqrt(squares / (count - 1))
            }
            if (!(spread > 1e-9)) spread = 1.0
            var z = (last[c] - mean) / spread
            if (z.isNaN()) z = 0.0                          // not to be had: the wearer's average
            e += (z - ModelData.MEAN[c]) * ModelData.WEIGHT[c]
        }
        return ((e.coerceIn(1.0, 5.0) - 1) / 4).coerceIn(0.0, 1.0)
    }
}
