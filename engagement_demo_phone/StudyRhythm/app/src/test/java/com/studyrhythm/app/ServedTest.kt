package com.studyrhythm.app

import com.studyrhythm.app.core.Ask
import com.studyrhythm.app.core.Event
import com.studyrhythm.app.core.Judge
import com.studyrhythm.app.core.Problems
import com.studyrhythm.app.core.Run
import com.studyrhythm.app.core.Shot
import com.studyrhythm.app.core.Thumb
import com.studyrhythm.app.core.Told
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** What the server tells of a session, as Problems keeps it (2026-12-05: the judging is the server's; a stand-in here). */
class ServedTest {
    private class Stand : Judge {
        override var ready = true
        var fail = false
        val asked = ArrayList<Ask>()
        var next = Told(1.0, null, 0, null, emptyList(), emptyList(), null)
        override fun look(picture: Shot, ask: Ask): Told {
            asked.add(ask)
            if (fail) throw IllegalStateException("no answer")
            return next
        }
    }

    private val picture = Shot(2, 2) { ByteArray(0) }
    private val one = doubleArrayOf(1.0)

    @Test
    fun keptAsTold() {
        val far = Stand()
        val problems = Problems().also { it.judge = far }
        val relabelled = ArrayList<Pair<Double, String>>()
        problems.came = { since, key -> relabelled.add(Pair(since, key)) }
        problems.scored(9.8, 0.9, 0.7, 5.0)
        far.next = Told(1.0, "12", 0, doubleArrayOf(0.0, 0.0, 10.0, 10.0), listOf(Pair("12", doubleArrayOf(1.0, 1.0, 5.0, 5.0))),
            listOf(Event("problem", "12", text = "12. 다음을 구하시오.", sure = 0.9, seen = 10.0), Event("relabel", "12", since = 8.5),
                Event("entered", "12", since = 8.5)), null)
        assertEquals(listOf<Double?>(1.0), problems.look(10.0, picture, one, one))
        assertTrue(far.asked[0].fresh)                      // the first look says the session is new
        assertEquals(1, far.asked[0].scores.size)           // ... and passes the score on
        assertEquals("12", problems.current)
        assertEquals(listOf(Pair(8.5, "12")), relabelled)
        assertEquals("12. 다음을 구하시오.", problems.captured().single().text)
        assertNotNull(problems.shown())
        assertNull(problems.taken())                        // (no picture of the sheet was told yet)

        far.next = Told(0.0, "12", 1, null, emptyList(), listOf(Event("image", "12", image = Thumb(2, 1, ByteArray(2))),
            Event("problem", "캡처 1", seen = 30.0), Event("entered", "캡처 1", since = 30.0)), null, raw = 1.0)
        assertEquals(listOf<Double?>(0.0), problems.look(10.2, picture, one, one))
        assertTrue(!far.asked[1].fresh && far.asked[1].scores.isEmpty())
        assertNotNull(problems.captured().first().image)
        assertNull(problems.captured().first().first)       // captured where the focus fell, its first picture not told yet
        // 캡처 상황: the sheet as it was taken, a problem as it was recognised - and what the looks came to
        far.next = Told(1.0, "12", 1, null, emptyList(), listOf(Event("sheet", "", image = Thumb(1, 1, ByteArray(1)))), null, raw = 0.0)
        problems.look(10.4, picture, one, one)
        far.next = Told(null, "12", 1, null, emptyList(), listOf(Event("seen", "캡처 1", image = Thumb(3, 1, ByteArray(3)))), null)
        problems.look(10.6, picture, one, one)
        assertEquals(1, problems.taken()!!.w)
        assertEquals(3, problems.captured().last().first!!.w)
        assertNotNull(problems.captured().first().image)    // (the capture stays)
        val tally = problems.tally()                        // 10.0: print, counted; 10.2: print, not counted; 10.4: counted off print
        assertEquals(listOf(3, 1, 1, 1), listOf(tally.looks, tally.text, tally.region, tally.beside))
        assertNull(problems.shown())                        // the sheet is out of sight
        // the focus low from 20 s to 40 s of a session begun at 0: at 12 until 30, at 캡처 1 from then on
        val drops = problems.drops(0.0, listOf(Run(0.0, 20.0, true), Run(20.0, 40.0, false)))
        assertEquals(listOf(Pair(20.0, 30.0)), drops["12"])
        assertEquals(listOf(Pair(30.0, 40.0)), drops["캡처 1"])
    }

    @Test
    fun askedAgainWhatWasNotHeard() {
        val far = Stand()
        val problems = Problems().also { it.judge = far }
        far.fail = true
        problems.scored(1.0, 0.5, 0.7, null)
        assertNull(problems.look(1.1, picture, one, one))   // not judged there: the caller judges by rule
        far.fail = false
        problems.scored(1.2, 0.5, 0.7, null)
        assertNotNull(problems.look(1.3, picture, one, one))
        assertTrue(far.asked[1].fresh)                      // still to be told that the session is new
        assertEquals(2, far.asked[1].scores.size)           // ... and both scores, in order
        assertEquals(1.0, far.asked[1].scores[0][0], 0.0)
        far.ready = false
        assertNull(problems.look(1.5, picture, one, one))
        assertEquals(2, far.asked.size)                     // (not asked while it is not there)
    }

    @Test
    fun begunAgain() {
        val far = Stand()
        val problems = Problems().also { it.judge = far }
        far.next = Told(1.0, "3", 2, null, emptyList(), listOf(Event("problem", "3", seen = 1.0), Event("entered", "3", since = 1.0)), null)
        problems.look(1.0, picture, one, one)
        problems.restart()
        assertTrue(problems.captured().isEmpty())
        assertEquals(0, problems.tally().looks)
        assertNull(problems.current)
        far.next = Told(1.0, null, 0, null, emptyList(), emptyList(), null)
        problems.look(2.0, picture, one, one)
        assertTrue(far.asked[1].fresh)
        assertEquals(0, far.asked[1].kept)
    }
}
