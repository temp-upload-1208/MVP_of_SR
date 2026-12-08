package com.studyrhythm.app

import com.studyrhythm.app.neon.imuTurn
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

/** One IMU packet as the PC program's stand-in glasses send it (tools/fake_neon.py imu_packet(1765000000.123456,
 *  [0, -12.5, 3.25])): tsNs, accelData, gyroData (x left out - a zero), rotVecData. */
class ImuTest {
    private fun bytes(hex: String) = ByteArray(hex.length / 2) { hex.substring(2 * it, 2 * it + 2).toInt(16).toByte() }

    private val packet = bytes("088094b19fe1c4a2bf18120a15000080bf1d0ad7a33c1a0a15000048c11d0000504022050d0000803f")

    @Test
    fun gyroOfAPacket() {
        val (t, speed) = imuTurn(packet, 0, packet.size)!!
        assertEquals(1765000000.123456, t, 1e-5)
        assertEquals(Math.hypot(12.5, 3.25), speed, 1e-4)
    }

    @Test
    fun cutShortIsNone() {
        assertNull(imuTurn(packet, 0, 20))
    }
}
