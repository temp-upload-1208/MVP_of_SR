// Written by tools/export_model.py from the PC program's engine.Models.eye - do not edit by hand.
package com.studyrhythm.app.core

/** The eye model (module 2's ridge regression on the six eye features, each normalised within the wearer):
 *  E = (z - MEAN) . WEIGHT + LEVEL, kept within 1..5. LEARNT says from what it has learnt. */
object ModelData {
    const val LEARNT = "made-up"
    const val WIN = 30.0
    const val THRESHOLD = 0.7
    val COLUMNS = arrayOf("gaze_dispersion", "fix_dur_mean", "saccade_rate", "blink_rate", "blink_dur_mean", "eye_closed_frac")
    val MEAN = doubleArrayOf(3.3491727909525555e-16, -1.6653345369377347e-17, 5.514107688971611e-16, 2.590520390792032e-17, 1.0732155904709847e-16, -7.401486830834377e-17)
    val WEIGHT = doubleArrayOf(-0.19611494655961323, 0.11636343235657104, -0.07036132949784078, -0.17018844650409165, -0.2523096745927008, 0.07893997610440003)
    const val LEVEL = 3.957635977898184
}
