package com.studyrhythm.app

import com.studyrhythm.app.core.Problem
import com.studyrhythm.app.core.Problems
import com.studyrhythm.app.ui.Glide
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** What the screen calls the problems (분석하기: 문제 1, 문제 2, ...) and how their boxes on the picture are drawn (Glide). */
class ShownTest {
    private fun problem(key: String, seen: Double) = Problem(key, "", null, 0.0, seen)

    @Test
    fun namedInTheOrderTheyWereComeTo() {
        val names = Problems.labels(listOf(problem("캡처 2", 40.0), problem("12", 10.0), problem("캡처 1", 25.0)))
        assertEquals("문제 1 · 12번", names["12"])
        assertEquals("문제 2", names["캡처 1"])
        assertEquals("문제 3", names["캡처 2"])
    }

    @Test
    fun aBoxKeepsStillForWhatIsNoMove() {
        val box = Glide()
        box.toward(doubleArrayOf(100.0, 100.0, 500.0, 400.0), 0f, 1600f, 0L)
        box.toward(doubleArrayOf(105.0, 100.0, 505.0, 400.0), 0.016f, 1600f, 1L)         // five pixels of 1600: not a move
        assertEquals(100f, box.at[0], 0f)
        assertEquals(500f, box.at[2], 0f)
    }

    @Test
    fun aBoxGlidesToWhereItWasFoundAndLeapsWhenThatIsFar() {
        val box = Glide()
        box.toward(doubleArrayOf(100.0, 100.0, 500.0, 400.0), 0f, 1600f, 0L)
        val goal = doubleArrayOf(140.0, 100.0, 540.0, 400.0)                             // forty pixels: followed, slowly
        box.toward(goal, 0.016f, 1600f, 1L)
        assertTrue(box.at[0] > 100f && box.at[0] < 110f)
        for (i in 0 until 120) box.toward(goal, 0.016f, 1600f, 2L + i)                   // two seconds on: nearly there
        assertEquals(140f, box.at[0], 7f)
        box.toward(doubleArrayOf(900.0, 100.0, 1300.0, 400.0), 0.016f, 1600f, 200L)      // half the picture away: at once
        assertEquals(900f, box.at[0], 0f)
    }
}
