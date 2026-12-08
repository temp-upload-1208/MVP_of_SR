package com.studyrhythm.app.neon

import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import java.io.ByteArrayOutputStream

/**
 * A scene picture as the second decoder made it (Decoder.grab): for looking at, not for showing. Its Y, U and V planes
 * are kept as they lay in the decoder's buffer (with their strides), so that taking it costs the stream's thread no more
 * than three copies; what is wanted of it is made on the thread that wants it: jpeg() for the server (straight from the
 * planes - until 2026-12-05 every look made 1.9 million ARGB pixels first, then a Bitmap, then the JPEG: a third of a
 * processor core and 15 MB of garbage a look, five times a second, on a phone that was running hot), gray() for the
 * rule's patch, argb() where pixels are asked for.
 *
 * Its decoder uses two by turns (2026-12-06 evening): one is filled with the sharpest frame since the last grab, the
 * other is the one handed out - what is in that is good until the next grab() is asked for.
 */
class Still {
    @Volatile var time: Double? = null                      // the phone time of the picture
    var width = 0                                           // of the picture (the decoder's crop)
    var height = 0
    var left = 0                                            // where the crop begins in the planes
    var top = 0
    val planes = arrayOfNulls<ByteArray>(3)                 // Y, U, V
    val rows = IntArray(3)                                  // bytes from one row of a plane to the next
    val steps = IntArray(3)                                 // bytes from one pixel of a plane to the next

    /** Room for a plane of `size` bytes (the one there if it is big enough). */
    fun room(plane: Int, size: Int): ByteArray {
        val held = planes[plane]
        if (held != null && held.size >= size) return held
        return ByteArray(size).also { planes[plane] = it }
    }

    private var packed = ByteArray(0)                       // the planes as NV21, used again

    /** The picture as a JPEG. Its luma and chroma are taken as they are, only spread to the full range a JPEG has
     *  (the stream's is the limited one) - the colours come out as argb() gives them. An odd last column or row is left out. */
    fun jpeg(quality: Int): ByteArray {
        val w = width and 1.inv()
        val h = height and 1.inv()
        if (packed.size != w * h * 3 / 2) packed = ByteArray(w * h * 3 / 2)
        nv21(packed, w, h)
        val out = ByteArrayOutputStream(1 shl 19)
        YuvImage(packed, ImageFormat.NV21, w, h, null).compressToJpeg(Rect(0, 0, w, h), quality, out)
        return out.toByteArray()
    }

    /** The planes into `out` as NV21 (w x h luma, then V and U by turns for every 2 x 2), full range. */
    fun nv21(out: ByteArray, w: Int, h: Int) {
        val y = planes[0] ?: return
        val u = planes[1] ?: return
        val v = planes[2] ?: return
        var at = 0
        for (row in 0 until h) {
            var from = (top + row) * rows[0] + left * steps[0]
            for (col in 0 until w) {
                out[at++] = LUMA[y[from].toInt() and 0xFF]
                from += steps[0]
            }
        }
        for (row in 0 until h / 2) {
            val line = (top shr 1) + row
            var ua = line * rows[1] + (left shr 1) * steps[1]
            var va = line * rows[2] + (left shr 1) * steps[2]
            for (col in 0 until w / 2) {
                out[at++] = CHROMA[v[va].toInt() and 0xFF]
                out[at++] = CHROMA[u[ua].toInt() and 0xFF]
                ua += steps[1]
                va += steps[2]
            }
        }
    }

    /** A part of the picture as gray values 0..255, row by row (the rule's patch around the gaze: Rules.judge). */
    fun gray(x: Int, y: Int, w: Int, h: Int): FloatArray {
        val luma = planes[0] ?: return FloatArray(w * h)
        val out = FloatArray(w * h)
        for (row in 0 until h) {
            var from = (top + y + row) * rows[0] + (left + x) * steps[0]
            val at = row * w
            for (col in 0 until w) {
                out[at + col] = (LUMA[luma[from].toInt() and 0xFF].toInt() and 0xFF).toFloat()
                from += steps[0]
            }
        }
        return out
    }

    /** The picture as ARGB pixels, row by row (BT.601, limited range - as the H.264 of the Neon's scene camera is). */
    fun argb(): IntArray {
        val w = width
        val h = height
        val y = planes[0] ?: return IntArray(0)
        val u = planes[1] ?: return IntArray(0)
        val v = planes[2] ?: return IntArray(0)
        val out = IntArray(w * h)
        for (row in 0 until h) {
            val ya = (top + row) * rows[0] + left * steps[0]
            val ua = ((top + row) shr 1) * rows[1]
            val va = ((top + row) shr 1) * rows[2]
            val at = row * w
            for (col in 0 until w) {
                val c = 298 * (((y[ya + col * steps[0]].toInt() and 0xFF) - 16).coerceAtLeast(0))
                val half = (left + col) shr 1
                val d = (u[ua + half * steps[1]].toInt() and 0xFF) - 128
                val e = (v[va + half * steps[2]].toInt() and 0xFF) - 128
                val r = ((c + 409 * e + 128) shr 8).coerceIn(0, 255)
                val g = ((c - 100 * d - 208 * e + 128) shr 8).coerceIn(0, 255)
                val b = ((c + 516 * d + 128) shr 8).coerceIn(0, 255)
                out[at + col] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            }
        }
        return out
    }

    companion object {
        /** The limited range (16..235, chroma 16..240) spread to the full one. */
        internal val LUMA = ByteArray(256) { (((it - 16) * 255 + 109) / 219).coerceIn(0, 255).toByte() }
        private val CHROMA = ByteArray(256) { (128 + ((it - 128) * 255) / 224).coerceIn(0, 255).toByte() }
    }
}
