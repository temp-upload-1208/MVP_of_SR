package com.studyrhythm.app.neon

import java.io.BufferedInputStream
import java.io.ByteArrayOutputStream
import java.io.DataInputStream
import java.io.IOException
import java.net.InetSocketAddress
import java.net.Socket
import java.net.URI

/*
 * The Neon Companion app's Real-Time API, as the PC program reads it (neon.py), with plain sockets:
 *   http://<phone>:8080/api/status            what is connected and where each stream is
 *   rtsp://<phone>:8086/?camera=gaze          gaze, one RTP packet a sample: x, y (scene-camera pixels, float32) and worn
 *                                             (uint8, 255 = on the head), big-endian
 *   rtsp://<phone>:8086/?camera=eye_events    int32 type, then start, end (int64 ns): 0 saccade, 1 fixation, 4 blink
 *   rtsp://<phone>:8086/?camera=world         the scene camera, H.264 (RFC 6184)
 * The times of gaze and picture are the phone's clock: each stream's RTCP sender reports say which RTP timestamp is which
 * wall-clock time. This file is the protocol; Link.kt keeps the streams running.
 */

const val NTP_TO_UNIX = 2208988800L        // seconds from 1900 (the RTCP clock) to 1970

/** One medium of a session description (SDP). */
class Media(val kind: String, val payload: Int) {
    var encoding = ""
    var clock = 90000
    val fmtp = HashMap<String, String>()
    var control = ""
}

fun described(text: String): List<Media> {
    val media = ArrayList<Media>()
    var current: Media? = null
    for (raw in text.lines()) {
        val line = raw.trim()
        if (line.startsWith("m=")) {
            val parts = line.substring(2).trim().split(Regex("\\s+"))
            val made = Media(parts[0], parts.getOrNull(3)?.toIntOrNull() ?: -1)
            media.add(made)
            current = made
            continue
        }
        val mine = current ?: continue
        when {
            line.startsWith("a=rtpmap:") -> {
                val rest = line.substringAfter(' ', "")
                mine.encoding = rest.substringBefore('/')
                mine.clock = rest.substringAfter('/', "90000").substringBefore('/').trim().toIntOrNull() ?: 90000
            }
            line.startsWith("a=fmtp:") -> for (part in line.substringAfter(' ', "").split(';')) {
                val item = part.trim()
                if (item.isNotEmpty()) mine.fmtp[item.substringBefore('=')] = item.substringAfter('=', "")
            }
            line.startsWith("a=control:") -> mine.control = line.substring("a=control:".length)
        }
    }
    return media
}

fun u16(data: ByteArray, at: Int): Int = ((data[at].toInt() and 0xFF) shl 8) or (data[at + 1].toInt() and 0xFF)

fun u32(data: ByteArray, at: Int): Long = (u16(data, at).toLong() shl 16) or u16(data, at + 2).toLong()

fun i64(data: ByteArray, at: Int): Long = (u32(data, at) shl 32) or u32(data, at + 4)

/** An RTP packet: its payload is data[start until end]. */
class Packet(val marker: Boolean, val type: Int, val stamp: Long, val data: ByteArray, val start: Int, val end: Int)

fun rtp(packet: ByteArray): Packet? {
    if (packet.size < 12) return null
    val first = packet[0].toInt() and 0xFF
    if ((first and 0xC0) != 0x80) return null               // not RTP version 2: a piece of something else (Rtsp.read)
    val second = packet[1].toInt() and 0xFF
    var at = 12 + 4 * (first and 0x0F)
    if ((first and 0x10) != 0) {                            // a header extension
        if (at + 4 > packet.size) return null
        at += 4 + 4 * u16(packet, at + 2)
    }
    val end = packet.size - if ((first and 0x20) != 0) (packet[packet.size - 1].toInt() and 0xFF) else 0
    if (at > end) return null
    return Packet((second and 0x80) != 0, second and 0x7F, u32(packet, 4), packet, at, end)
}

/** (unix seconds, RTP timestamp) from the sender report of an RTCP packet; null when it has none. */
fun senderReport(packet: ByteArray): Pair<Double, Long>? {
    var at = 0
    while (at + 8 <= packet.size) {
        val kind = packet[at + 1].toInt() and 0xFF
        val words = u16(packet, at + 2)
        if (kind == 200 && at + 20 <= packet.size) {
            return Pair(u32(packet, at + 8) - NTP_TO_UNIX + u32(packet, at + 12) / 4294967296.0, u32(packet, at + 16))
        }
        at += 4 * (words + 1)
    }
    return null
}

/** RTP timestamps -> the sender's wall clock, once a sender report has said how they lie to each other. */
class Clock(private val rate: Int) {
    @Volatile
    var report: Pair<Double, Long>? = null

    fun at(stamp: Long): Double? {
        val (unix, base) = report ?: return null
        return unix + ((stamp - base + (1L shl 31)).mod(1L shl 32) - (1L shl 31)) / rate.toDouble()
    }
}

/**
 * One RTSP session with the data interleaved on its own TCP connection (no UDP ports to open).
 *
 * The Companion app's server writes the answer to a request (the OPTIONS that keeps the session) into the same connection
 * as the stream, and it can land inside a packet of it: then what follows is out of step. Before 2026-12-04 that ended
 * the stream - on the phone the scene stream was started again every 20 to 60 s (always at an OPTIONS, the decoder made
 * anew each time, the picture stopped for a second or more). Now read() finds its step again (`slips` counts how often).
 * No TEARDOWN is sent: the server gives every connection the same session (seen 2026-12-04), so it could end the others'.
 */
class Rtsp(private val url: String, timeout: Int = 5000) {
    private val socket = Socket()
    private val input: DataInputStream
    private var count = 0
    private var session: String? = null
    private var keep = 20.0
    private var kept = System.nanoTime()
    private val early = ArrayDeque<Pair<Int, ByteArray>>()  // data that came before the answer to a request
    @Volatile var slips = 0                                 // times the stream was out of step and found again
        private set

    private class Answer(val code: Int, val headers: Map<String, String>, val body: ByteArray)

    init {
        val uri = URI(url)
        socket.tcpNoDelay = true
        socket.connect(InetSocketAddress(uri.host, if (uri.port > 0) uri.port else 554), timeout)
        socket.soTimeout = timeout
        input = DataInputStream(BufferedInputStream(socket.getInputStream(), 1 shl 18))
    }

    private fun send(method: String, target: String? = null, vararg headers: Pair<String, String>) {
        count++
        val lines = ArrayList<String>()
        lines.add("$method ${target ?: url} RTSP/1.0")
        lines.add("CSeq: $count")
        lines.add("User-Agent: StudyRhythm")
        session?.let { lines.add("Session: $it") }
        for ((name, value) in headers) lines.add("$name: $value")
        val out = socket.getOutputStream()
        out.write((lines.joinToString("\r\n") + "\r\n\r\n").toByteArray(Charsets.US_ASCII))
        out.flush()
    }

    private fun line(): String {
        val bytes = ByteArrayOutputStream(96)
        while (true) {
            val byte = input.readUnsignedByte()
            if (byte == '\n'.code) break
            if (byte != '\r'.code) bytes.write(byte)
        }
        return bytes.toString("ISO-8859-1")
    }

    /**
     * An interleaved packet (channel, data), or the answer to a request. Out of step (neither begins where one is to): the
     * bytes are passed over until one does - '$' with a channel, a length and an RTP/RTCP first byte, or "RTSP/".
     */
    private fun read(): Any {
        var passed = 0
        while (true) {
            val first = input.readUnsignedByte()
            if (first == '$'.code) {
                input.mark(4)
                val channel = input.readUnsignedByte()
                val size = input.readUnsignedShort()
                val head = input.readUnsignedByte()
                if (channel <= 3 && size >= 4 && (head and 0xC0) == 0x80) {
                    val data = ByteArray(size)
                    data[0] = head.toByte()
                    input.readFully(data, 1, size - 1)
                    if (passed > 0) slips++
                    return Pair(channel, data)
                }
                input.reset()
            } else if (first == 'R'.code) {
                input.mark(4)
                val rest = ByteArray(4)
                input.readFully(rest)
                if (String(rest, Charsets.US_ASCII) == "TSP/") {
                    input.reset()
                    if (passed > 0) slips++
                    return answer(first)
                }
                input.reset()
            }
            if (++passed > LOST) throw IOException("RTSP: out of step")
        }
    }

    /** The answer to a request, its first byte read. */
    private fun answer(first: Int): Answer {
        val status = first.toChar() + line()
        val headers = HashMap<String, String>()
        while (true) {
            val row = line()
            if (row.isEmpty()) break
            headers[row.substringBefore(':').trim().lowercase()] = row.substringAfter(':', "").trim()
        }
        val code = status.split(' ').getOrNull(1)?.toIntOrNull() ?: throw IOException("RTSP: $status")
        val body = ByteArray(headers["content-length"]?.toIntOrNull() ?: 0)
        input.readFully(body)
        return Answer(code, headers, body)
    }

    private fun ask(method: String, target: String? = null, vararg headers: Pair<String, String>): Answer {
        send(method, target, *headers)
        while (true) {
            val got = read()
            if (got is Answer) {
                if (got.code != 200) throw IOException("$method: ${got.code}")
                return got
            }
            @Suppress("UNCHECKED_CAST")
            early.addLast(got as Pair<Int, ByteArray>)
        }
    }

    /** Start the stream (of its media, the one of `kind` when it has several); returns that media's description. */
    fun play(kind: String? = null): Media {
        val description = ask("DESCRIBE", null, "Accept" to "application/sdp")
        val media = described(String(description.body, Charsets.UTF_8))
        val chosen = media.firstOrNull { kind == null || it.kind == kind } ?: throw IOException("no such media in the stream")
        val base = description.headers["content-base"] ?: url
        val control = chosen.control
        val track = if ("://" in control) control else if (control.isEmpty() || control == "*") base else base.trimEnd('/') + "/" + control
        val setup = ask("SETUP", track, "Transport" to "RTP/AVP/TCP;unicast;interleaved=0-1")
        val named = setup.headers["session"] ?: ""
        session = named.substringBefore(';').trim()
        if ("timeout=" in named) {
            named.substringAfter("timeout=").substringBefore(';').trim().toDoubleOrNull()?.let { keep = maxOf(5.0, it / 3) }
        }
        ask("PLAY", base, "Range" to "npt=0.000-")
        return chosen
    }

    /** The next (channel, data), for as long as the connection lasts: even channels RTP, odd ones RTCP. */
    fun next(): Pair<Int, ByteArray> {
        while (true) {
            early.removeFirstOrNull()?.let { return it }
            if ((System.nanoTime() - kept) / 1e9 > keep) {  // the session lasts only while it is asked after
                kept = System.nanoTime()
                send("OPTIONS")
            }
            val got = read()
            if (got is Pair<*, *>) {
                @Suppress("UNCHECKED_CAST")
                return got as Pair<Int, ByteArray>
            }
        }
    }

    /** The connection closed (that ends the stream; no TEARDOWN - see the top). */
    fun close() {
        try {
            socket.close()
        } catch (_: Exception) {
        }
    }

    private companion object {
        const val LOST = 1 shl 20                           // bytes passed over before the connection is given up
    }
}
