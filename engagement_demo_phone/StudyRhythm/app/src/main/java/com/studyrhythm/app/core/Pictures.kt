package com.studyrhythm.app.core

/*
 * Pictures as they pass through the app: plain arrays, no Android classes - so that the JVM tests run the core as it is.
 * (Until 2026-12-05 the tools of the app's own problem finding were here as well - gray pictures, lines as quads, their
 * distances; that work is the server's now, Problems.kt.)
 */

/** A scene picture as it is handed to what judges it: its size, and itself as a JPEG - made only when it is asked for
 *  (the phone: Still.jpeg, straight from the decoder's planes with no pixels in between - 2026-12-05, the battery). */
class Shot(val w: Int, val h: Int, val clip: Clip? = null, val jpeg: (quality: Int) -> ByteArray)

/** The scene video itself instead of a picture (2026-12-07 evening: neon.Forward): the frames since the last look as the
 *  glasses sent them - their numbers in the run, phone times (NaN: not known), key frames or not, the gyro's turn at each
 *  (deg/s, NaN: none), their sizes, their bytes one after another - and the gaze samples on the head over their stretch
 *  (phone time, x, y; one after another). The server decodes them and judges the sharpest. */
class Clip(val run: Long, val seqs: LongArray, val times: DoubleArray, val keys: BooleanArray, val turns: DoubleArray,
           val sizes: IntArray, val data: ByteArray, val gaze: DoubleArray)

/** A problem's picture as it is kept: gray, w x h bytes (the server cuts it and makes it small: at most 640 pixels a side). */
class Thumb(val w: Int, val h: Int, val v: ByteArray)
