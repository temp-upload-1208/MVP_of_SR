package com.studyrhythm.app

import com.studyrhythm.app.neon.Still
import org.junit.Assert.assertEquals
import org.junit.Test

/** The second decoder's picture (Still) to pixels: planes laid out as an NV12 decoder gives them, with a crop. */
class StillTest {
    private fun rgb(pixel: Int) = Triple((pixel shr 16) and 0xFF, (pixel shr 8) and 0xFF, pixel and 0xFF)

    @Test
    fun nv12WithCropAndStrides() {
        val w = 4
        val h = 2
        val row = 8                                         // a row is wider than the picture
        val still = Still()
        still.width = w
        still.height = h
        still.left = 2                                      // the picture begins two pixels in
        still.top = 0
        val y = ByteArray(row * h) { 16 }                   // black ...
        y[row + 2 + 3] = 235.toByte()                       // ... but the last pixel of the second row white
        val uv = ByteArray(row) { 128.toByte() }            // one chroma row, U and V interleaved (NV12)
        uv[2] = 90.toByte()                                 // the first chroma pair of the picture (x 2-3 of the planes):
        uv[3] = 240.toByte()                                // U low, V high - red
        still.room(0, y.size).also { y.copyInto(it) }
        still.room(1, uv.size).also { uv.copyInto(it) }
        still.room(2, uv.size - 1).also { uv.copyInto(it, 0, 1, uv.size) }
        still.rows[0] = row; still.steps[0] = 1
        still.rows[1] = row; still.steps[1] = 2
        still.rows[2] = row; still.steps[2] = 2

        val px = still.argb()
        assertEquals(w * h, px.size)
        assertEquals(Triple(255, 255, 255), rgb(px[w + 3]))                  // white stays white
        val (r, g, b) = rgb(px[0])                                          // black with that chroma: red-ish
        assertEquals(true, r > 100 && g == 0 && b == 0)
        assertEquals(Triple(0, 0, 0), rgb(px[2]))                           // black with no chroma: black

        // the same picture for the JPEG (nv21): luma spread to the full range, then V and U by turns
        val packed = ByteArray(w * h * 3 / 2)
        still.nv21(packed, w, h)
        assertEquals(0, packed[0].toInt() and 0xFF)                         // black
        assertEquals(255, packed[w + 3].toInt() and 0xFF)                   // white
        val v = packed[w * h].toInt() and 0xFF
        val u = packed[w * h + 1].toInt() and 0xFF
        assertEquals(true, v == 255 && u in 80..90)                         // the first pair: V high, U low (240 -> 255, 90 -> 85)
        assertEquals(128, packed[w * h + 2].toInt() and 0xFF)               // the second: none
        assertEquals(128, packed[w * h + 3].toInt() and 0xFF)
        val gray = still.gray(2, 1, 2, 1)                                   // the last two pixels of the second row
        assertEquals(listOf(0f, 255f), gray.toList())
    }
}
