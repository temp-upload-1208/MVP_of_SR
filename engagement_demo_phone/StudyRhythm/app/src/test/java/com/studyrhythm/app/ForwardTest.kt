package com.studyrhythm.app

import com.studyrhythm.app.neon.Forward
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** neon.Forward: the scene's frames held for the server - from a key frame on, in order, sent again after a loss. */
class ForwardTest {
    private fun frame(n: Int) = ByteArray(10) { n.toByte() }

    @Test
    fun waitsForKeyFrame() {
        val held = Forward(1)
        held.add(frame(1), false, 1.0)                      // before any key frame: of no use to the server
        held.add(frame(2), true, 1.1)
        held.add(frame(3), false, 1.2)
        val taken = held.take()
        assertEquals(listOf(true, false), taken.map { it.key })
        assertEquals(listOf(1L, 2L), taken.map { it.seq })
        assertTrue(held.take().isEmpty())
    }

    @Test
    fun lostSendsFromKeyFrameAgain() {
        val held = Forward(1)
        held.add(frame(1), true, 1.0)
        held.add(frame(2), false, 1.1)
        held.take()
        held.add(frame(3), false, 1.2)
        held.take()
        held.lost()                                         // that look did not reach the server
        held.add(frame(4), false, 1.3)
        assertEquals(listOf(1L, 2L, 3L, 4L), held.take().map { it.seq })
    }

    @Test
    fun breakLeavesGapAndWaits() {
        val held = Forward(1)
        held.add(frame(1), true, 1.0)
        held.take()
        held.broke()
        held.add(frame(2), false, 1.1)                      // no key frame yet: not held
        held.add(frame(3), true, 1.2)
        val taken = held.take()
        assertEquals(1, taken.size)
        assertTrue(taken[0].seq > 2)                        // the server sees the gap, and that it is a key frame
        assertTrue(taken[0].key)
    }
}
