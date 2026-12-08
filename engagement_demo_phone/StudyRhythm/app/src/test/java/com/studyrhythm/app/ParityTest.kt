package com.studyrhythm.app

import com.studyrhythm.app.core.Features
import com.studyrhythm.app.core.Rules
import com.studyrhythm.app.core.Span
import com.studyrhythm.app.core.Tracker
import java.io.DataInputStream
import kotlin.math.abs
import kotlin.math.max
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * The app's own code against the PC program's numbers for the same inputs (src/test/resources/fixtures, written by
 * tools/export_model.py from the PC program's modules): the eye features and the model's score, the rule that says
 * whether the gaze is on text, and the figures of a session.
 */
class ParityTest {
    private fun rows(name: String): Iterator<String> =
        javaClass.getResourceAsStream("/fixtures/$name")!!.bufferedReader().readLines().iterator()

    private fun number(text: String): Double = if (text == "nan") Double.NaN else text.toDouble()

    private fun same(what: String, wanted: Double, got: Double, within: Double = 1e-9) {
        if (wanted.isNaN() || got.isNaN()) assertTrue("$what: $wanted, $got", wanted.isNaN() && got.isNaN())
        else assertEquals(what, wanted, got, within * max(1.0, abs(wanted)))
    }

    @Test
    fun featuresAndScore() {
        val lines = rows("windows.txt")
        val count = lines.next().split(' ')[1].toInt()
        val mine = ArrayList<DoubleArray>()
        var scored = 0
        repeat(count) { k ->
            lines.next()                                    // window k
            val tables = HashMap<String, List<DoubleArray>>()
            repeat(4) {
                val (name, size) = lines.next().split(' ')
                tables[name] = List(size.toInt()) { lines.next().split(' ').map(::number).toDoubleArray() }
            }
            val wanted = lines.next().split(' ').drop(1).map(::number)
            val score = number(lines.next().split(' ')[1])
            val gaze = tables["gaze"]!!
            val span = Span(gaze.map { it[1] }.toDoubleArray(), gaze.map { it[2] }.toDoubleArray(),
                tables["fixations"]!!.map { it[1] }.toDoubleArray(), tables["saccades"]!!.map { it[1] }.toDoubleArray(),
                tables["blinks"]!!.map { it[1] }.toDoubleArray(), 1.0)
            val row = Features.eye(span)
            for (i in row.indices) same("window $k, feature $i", wanted[i], row[i])
            mine.add(row)
            if (!score.isNaN()) {
                same("window $k, score", score, Features.score(mine), 1e-7)
                scored++
            }
        }
        assertTrue("scores compared: $scored", scored >= 5)
    }

    @Test
    fun gazeOnText() {
        val stream = DataInputStream(javaClass.getResourceAsStream("/fixtures/picture.bin")!!)
        val width = stream.readInt()
        val height = stream.readInt()
        val bytes = ByteArray(width * height)
        stream.readFully(bytes)
        val lines = rows("rules.txt")
        val count = lines.next().split(' ')[1].toInt()
        repeat(count) {
            val head = lines.next().split(' ')
            val points = head[1].toInt()
            val wanted = number(head[2])
            val map = lines.next().split(' ').drop(1).map { it.toLong() }
            val xs = DoubleArray(points)
            val ys = DoubleArray(points)
            for (i in 0 until points) {
                val (x, y) = lines.next().split(' ').map(::number)
                xs[i] = x
                ys[i] = y
            }
            val patch = Rules.patch(Rules.median(xs), Rules.median(ys), width, height)
            if (patch == null) {
                same(head[3], wanted, 0.0)
                return@repeat
            }
            val (left, top, w, h) = patch
            val gray = FloatArray(w * h) { (bytes[(top + it / w) * width + left + it % w].toInt() and 0xFF).toFloat() }
            val there = Rules.found(gray, w, h)
            var set = 0L
            var across = 0L
            var down = 0L
            for (i in there.indices) if (there[i]) {
                set++
                across += i % w
                down += i / w
            }
            assertEquals("${head[3]}: the map of text", map, listOf(set, across, down))
            same(head[3], wanted, Rules.judge(gray, w, h, left, top, xs, ys, 0.022 * width))
        }
    }

    @Test
    fun sessionFigures() {
        val lines = rows("scores.txt")
        val count = lines.next().split(' ')[1].toInt()
        val scores = DoubleArray(count) { number(lines.next()) }
        val tracker = Tracker(scores, 0.2, Features.THRESHOLD)
        var compared = 0
        while (lines.hasNext()) {
            val wanted = lines.next().split(' ').drop(1)
            val breaks = lines.next().split(' ').drop(1).filter { it.isNotEmpty() }.map(::number)
            val upto = number(wanted[0])
            val stats = tracker.stats(if (upto < 0) null else upto)
            same("total", number(wanted[1]), stats.total)
            same("focus", number(wanted[2]), stats.focus, 1e-7)
            same("longest", number(wanted[3]), stats.longest, 1e-7)
            same("mean", number(wanted[4]), stats.mean, 1e-7)
            assertEquals("runs", wanted[5].toInt(), stats.runs.size)
            assertEquals("breaks", wanted[6].toInt(), stats.breaks.size)
            assertEquals("segments", wanted[7].toInt(), stats.segments.size)
            for (i in breaks.indices) same("break $i", breaks[i], stats.breaks[i], 1e-7)
            compared++
        }
        assertEquals(2, compared)
    }

    /** 집중 · 저하 · 이탈 (2026-12-07): a row made here, against what the PC program's session.py says of the same row
     *  (run by hand that day) - a stretch under the threshold is 이탈 as a whole once it is longer than a minute, a
     *  minute exactly is still 저하, and only the 저하 stretches are falls of the focus. */
    @Test
    fun threeStates() {
        val row = ArrayList<Double>()
        for ((windows, score) in listOf(50 to 0.9, 150 to 0.3, 50 to 0.9, 350 to 0.3, 25 to 0.9, 5 to 0.3, 25 to 0.9,
                                        300 to 0.3, 20 to 0.9, 305 to 0.3)) repeat(windows) { row.add(score) }
        val tracker = Tracker(row.toDoubleArray(), 0.2, 0.7)
        val stats = tracker.stats()
        same("total", 256.0, stats.total, 1e-7)
        same("focus", 34.0, stats.focus, 1e-7)
        same("low", 91.0, stats.low, 1e-7)
        same("gone", 131.0, stats.gone, 1e-7)
        same("away", stats.away, stats.low + stats.gone, 1e-7)
        assertEquals(listOf("focus", "low", "focus", "gone", "focus", "low", "focus", "gone"), stats.states.map { it.state })
        val ends = listOf(10.0, 40.0, 50.0, 120.0, 131.0, 191.0, 195.0, 256.0)
        for (i in ends.indices) same("state $i ends", ends[i], stats.states[i].end, 1e-7)
        assertEquals(listOf(true, false, true, true, true, false, true, true), stats.falls.map { it.focused })
        assertEquals("low", tracker.states(100.0).last().state)         // 50 s under the threshold so far: 저하
        assertEquals("gone", tracker.states(111.0).last().state)        // 61 s: the whole stretch is 이탈 now
        same("gone so far", 61.0, tracker.stats(111.0).gone, 1e-7)
        same("low so far", 30.0, tracker.stats(111.0).low, 1e-7)
    }
}
