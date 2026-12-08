package com.studyrhythm.app.core

import kotlin.math.max
import kotlin.math.min

/**
 * Is the gaze on text? - judged by rule from the picture's light and dark (the PC program's rules.py; no OCR model).
 *
 * What makes a patch of a picture text, whatever it says: strokes. Along a row through a line of print the light crosses
 * from paper to ink and back many times within a short run, and so it does down a column; between the lines it does not.
 * In the PATCH around the gaze every pixel is called ink or paper by the middle between the darkest and the lightest of
 * its neighbourhood (WINDOW) where those are CONTRAST apart; a row is a stroke row where its run of CELL pixels has
 * STROKES crossings, a column likewise (CROSSED); a place is text where ROWS of its rows and COLUMNS of its columns are
 * such. Asked at three sizes, so that letters from about 6 to 80 pixels high are met.
 *
 * It cannot tell text from other fine, contrasty patterns (a keyboard, a weave), and it reads nothing.
 */
object Rules {
    const val PATCH = 256
    const val WINDOW = 15
    const val CONTRAST = 28f
    const val CELL = 24
    const val STROKES = 4
    const val CROSSED = 2
    const val ROWS = 6                      // of CELL rows: a quarter
    const val COLUMNS = 5                   // of CELL columns: a fifth (4.8, so five)
    private val SIZES = intArrayOf(2, 4)    // besides the patch as it is

    /** (left, top, width, height) of the patch around the gaze in a picture of that size; null: the gaze is not in it. */
    fun patch(x: Double, y: Double, width: Int, height: Int): IntArray? {
        if (!(x >= 0 && x < width && y >= 0 && y < height)) return null
        val left = min(max(x - PATCH / 2, 0.0), max(width - PATCH, 0).toDouble()).toInt()
        val top = min(max(y - PATCH / 2, 0.0), max(height - PATCH, 0).toDouble()).toInt()
        return intArrayOf(left, top, min(PATCH, width - left), min(PATCH, height - top))
    }

    /** The least (or greatest) value of each place's WINDOW x WINDOW neighbourhood (cut off at the edges). */
    private fun extreme(src: FloatArray, w: Int, h: Int, least: Boolean): FloatArray {
        val longest = max(w, h)
        val room = (longest + WINDOW - 1 + WINDOW - 1) / WINDOW * WINDOW
        val padded = FloatArray(room)
        val ahead = FloatArray(room)
        val behind = FloatArray(room)
        val line = FloatArray(longest)
        val across = FloatArray(w * h)
        val out = FloatArray(w * h)
        for (y in 0 until h) {
            val row = y * w
            for (x in 0 until w) line[x] = src[row + x]
            slide(line, w, least, padded, ahead, behind)
            for (x in 0 until w) across[row + x] = line[x]
        }
        for (x in 0 until w) {
            for (y in 0 until h) line[y] = across[y * w + x]
            slide(line, h, least, padded, ahead, behind)
            for (y in 0 until h) out[y * w + x] = line[y]
        }
        return out
    }

    private fun pick(a: Float, b: Float, least: Boolean): Float = if (least) (if (b < a) b else a) else (if (b > a) b else a)

    /**
     * line[0 until n] -> the least (greatest) of each place's neighbours within WINDOW / 2, in place: van Herk / Gil-Werman,
     * three steps a place whatever the WINDOW - the same values as looking at every neighbour.
     */
    private fun slide(line: FloatArray, n: Int, least: Boolean, padded: FloatArray, ahead: FloatArray, behind: FloatArray) {
        val reach = WINDOW / 2
        val none = if (least) Float.POSITIVE_INFINITY else Float.NEGATIVE_INFINITY
        val blocks = (n + 2 * reach + WINDOW - 1) / WINDOW * WINDOW
        for (i in 0 until blocks) padded[i] = if (i >= reach && i < reach + n) line[i - reach] else none
        for (i in 0 until blocks) ahead[i] = if (i % WINDOW == 0) padded[i] else pick(ahead[i - 1], padded[i], least)
        for (i in blocks - 1 downTo 0) behind[i] = if (i % WINDOW == WINDOW - 1) padded[i] else pick(behind[i + 1], padded[i], least)
        for (x in 0 until n) line[x] = pick(behind[x], ahead[x + WINDOW - 1], least)
    }

    /** How many of the CELL places around each place are set, along the rows (or down the columns): from 12 before to 11 after. */
    private fun counted(set: BooleanArray, w: Int, h: Int, down: Boolean): IntArray {
        val out = IntArray(w * h)
        val before = CELL / 2
        val after = CELL - before - 1
        if (!down) {
            val sums = IntArray(w + 1)
            for (y in 0 until h) {
                for (x in 0 until w) sums[x + 1] = sums[x] + if (set[y * w + x]) 1 else 0
                for (x in 0 until w) out[y * w + x] = sums[min(w, x + after + 1)] - sums[max(0, x - before)]
            }
        } else {
            val sums = IntArray(h + 1)
            for (x in 0 until w) {
                for (y in 0 until h) sums[y + 1] = sums[y] + if (set[y * w + x]) 1 else 0
                for (y in 0 until h) out[y * w + x] = sums[min(h, y + after + 1)] - sums[max(0, y - before)]
            }
        }
        return out
    }

    /** Where a gray picture (0-255, row by row) looks like text. */
    fun text(gray: FloatArray, w: Int, h: Int): BooleanArray {
        val low = extreme(gray, w, h, true)
        val high = extreme(gray, w, h, false)
        val count = w * h
        val clear = BooleanArray(count) { high[it] - low[it] >= CONTRAST }
        val ink = BooleanArray(count) { gray[it] > (high[it] + low[it]) / 2 }
        val across = BooleanArray(count)
        val down = BooleanArray(count)
        for (y in 0 until h) for (x in 0 until w) {
            val at = y * w + x
            if (x > 0) across[at] = ink[at] != ink[at - 1] && clear[at] && clear[at - 1]
            if (y > 0) down[at] = ink[at] != ink[at - w] && clear[at] && clear[at - w]
        }
        val crossings = counted(across, w, h, false)
        val falls = counted(down, w, h, true)
        val rows = BooleanArray(count) { crossings[it] >= STROKES }
        val columns = BooleanArray(count) { falls[it] >= CROSSED }
        val strokeRows = counted(rows, w, h, true)
        val strokeColumns = counted(columns, w, h, false)
        return BooleanArray(count) { strokeRows[it] >= ROWS && strokeColumns[it] >= COLUMNS }
    }

    /** text() of a patch at its three sizes, as one map of the patch's own size. */
    fun found(gray: FloatArray, w: Int, h: Int): BooleanArray {
        val out = text(gray, w, h)
        for (size in SIZES) {
            val wide = w / size
            val high = h / size
            if (min(wide, high) < CELL) continue
            val small = FloatArray(wide * high)
            for (y in 0 until high) for (x in 0 until wide) {
                var sum = 0f
                for (dy in 0 until size) for (dx in 0 until size) sum += gray[(y * size + dy) * w + x * size + dx]
                small[y * wide + x] = sum / (size * size)
            }
            val there = text(small, wide, high)
            for (y in 0 until high * size) for (x in 0 until wide * size) {
                if (there[(y / size) * wide + x / size]) out[y * w + x] = true
            }
        }
        return out
    }

    /**
     * The share of the gaze points (picture pixels) on text or within `reach` of it. `gray` is the patch of the picture
     * that patch() named: its place (left, top) and size (w, h).
     */
    fun judge(gray: FloatArray, w: Int, h: Int, left: Int, top: Int, x: DoubleArray, y: DoubleArray, reach: Double): Double {
        if (x.isEmpty()) return 0.0
        return each(gray, w, h, left, top, x, y, reach).count { it }.toDouble() / x.size
    }

    /** ... for every gaze point: on text or within `reach` of it. */
    fun each(gray: FloatArray, w: Int, h: Int, left: Int, top: Int, x: DoubleArray, y: DoubleArray, reach: Double): BooleanArray {
        val hits = BooleanArray(x.size)
        if (x.isEmpty()) return hits
        val there = found(gray, w, h)
        val near = max(2, Math.rint(reach - CELL / 3.0).toInt())    // the map already reaches a third of a cell beyond the print
        val sums = IntArray((w + 1) * (h + 1))
        for (row in 0 until h) {
            var run = 0
            for (column in 0 until w) {
                if (there[row * w + column]) run++
                sums[(row + 1) * (w + 1) + column + 1] = sums[row * (w + 1) + column + 1] + run
            }
        }
        for (i in x.indices) {
            if (!(x[i] >= left && x[i] < left + w && y[i] >= top && y[i] < top + h)) continue
            val column = min(max(Math.rint(x[i] - left).toInt(), 0), w - 1)
            val row = min(max(Math.rint(y[i] - top).toInt(), 0), h - 1)
            val a = max(0, column - near)
            val b = min(w, column + near + 1)
            val c = max(0, row - near)
            val d = min(h, row + near + 1)
            hits[i] = sums[d * (w + 1) + b] - sums[c * (w + 1) + b] - sums[d * (w + 1) + a] + sums[c * (w + 1) + a] > 0
        }
        return hits
    }

    /** The middle value as numpy's median. */
    fun median(values: DoubleArray): Double {
        val sorted = values.sortedArray()
        val half = sorted.size / 2
        return if (sorted.size % 2 == 1) sorted[half] else (sorted[half - 1] + sorted[half]) / 2
    }
}
