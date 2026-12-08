package com.studyrhythm.app.neon

/**
 * The scene video's frames as the glasses sent them (H.264, Annex B), held for the server (2026-12-07 evening, the user,
 * of the phone warming up and then slowing the Companion: "0.2초마다 사진 보내기, 선명도 재기, (큰 변경) 영상을 풀지 않고
 * 서버로 3개 그냥 다 적용해줘"). Until then a second decoder made pictures in memory, each was weighed, and one became a
 * JPEG every 0.2 s; now each look takes the frames since the last one, and the server decodes them, weighs them and judges
 * the sharpest (studyrhythm_server/film.py). The screen's decoder is the only one left on the phone.
 *
 * Each frame builds on the ones before it since a key frame: the server must get them all, in order. A look lost on its
 * way (lost()) sends the frames since the last key frame again (the server leaves out those it has); a break in the
 * stream (broke()) waits for the next key frame. Pure Kotlin, no Android: the JVM tests run it as it is.
 */
class Forward(val run: Long = System.currentTimeMillis()) {
    /** A frame: its number in this run, its phone time (null: not known), a key frame or not, its bytes. */
    class Unit(val seq: Long, val time: Double?, val key: Boolean, val data: ByteArray)

    private val lock = Any()
    private val chain = ArrayList<Unit>()                   // since the last key frame (what a server that lost its place needs)
    private var chained = 0L
    private var whole = false                               // the chain begins with a key frame
    private val pending = ArrayList<Unit>()                 // not taken yet
    private var waiting = 0L
    private var seq = 0L
    private var keyed = false                               // a key frame has come since the last break

    /** A frame as the stream gave it (`key`: an IDR frame, the parameter sets in front of it). On the stream's thread. */
    fun add(frame: ByteArray, key: Boolean, time: Double?) {
        synchronized(lock) {
            if (!keyed) {
                if (!key) return
                keyed = true
            }
            val unit = Unit(++seq, time, key, frame)
            if (key) {
                chain.clear()
                chained = 0
                whole = true
            }
            if (whole) {
                chain.add(unit)
                chained += frame.size
                if (chained > MOST) {                       // (key frames far apart: no going back to one)
                    chain.clear()
                    chained = 0
                    whole = false
                }
            }
            pending.add(unit)
            waiting += frame.size
            if (waiting > MOST) {                           // nobody takes them: let go, and begin again at a key frame
                pending.clear()
                waiting = 0
                keyed = false
                seq++                                       // (the server sees the gap)
            }
        }
    }

    /** The stream broke off: what is held is let go, and frames are held again from the next key frame. */
    fun broke() {
        synchronized(lock) {
            chain.clear()
            chained = 0
            whole = false
            pending.clear()
            waiting = 0
            keyed = false
            seq++
        }
    }

    /** The frames since the last take, in order (empty: none). */
    fun take(): List<Unit> = synchronized(lock) {
        val out = ArrayList(pending)
        pending.clear()
        waiting = 0
        out
    }

    /** The frames last taken did not reach the server: the next take() begins at the last key frame again. */
    fun lost() {
        synchronized(lock) {
            if (!whole) return
            pending.clear()
            pending.addAll(chain)
            waiting = chained
        }
    }

    companion object {
        const val MOST = 6L shl 20                          // bytes held, at most (some 20 s of the scene video)
    }
}
