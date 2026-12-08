package com.studyrhythm.app

import android.content.Context
import com.jcraft.jsch.ChannelExec
import com.jcraft.jsch.JSch
import com.jcraft.jsch.JSchException
import com.jcraft.jsch.KeyPair
import com.jcraft.jsch.Session as SshSession
import org.json.JSONObject
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.DataInputStream
import java.io.File
import java.io.InputStream
import java.io.OutputStream
import java.net.InetSocketAddress
import java.net.Socket
import java.nio.ByteBuffer
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import kotlin.concurrent.thread

/** One of the user's servers as the phone reaches it: where, its own keys (as the PC knows them), the worker it runs. */
class Place(val name: String, val host: String, val port: Int, val known: String, val command: String)

/**
 * A worker on the user's servers, straight from the phone (the PC program's server.Link): one SSH connection that runs it
 * there, and the requests and replies over that connection's stdin and stdout - no port, no web service, nothing but that
 * server. Used for the OCR (Server.kt) and the language model that writes the report (Writer.kt).
 *
 * The phone has SSH keys of its own (made here once, in the app's private folder; the PC's keys never leave the PC): one
 * a worker, since a server lets each key run one command and nothing else (its line in ~/.ssh/authorized_keys says which).
 * A server's own keys are the ones the PC knows it by: no other machine is talked to.
 *
 * `places`: the server first asked, then its backups (2026-12-04, the user: server3 is the one used, server1 only a
 * backup). When a connection does not come up there - it cannot be opened, the worker has not answered at all within
 * PATIENCE, or it reports that it failed (no GPU memory, say) - the next try is made at the next place, and so on in turn
 * (a worker that answers and is still loading its models is waited for). One that works is kept; a connection that was up
 * and dropped is first tried again at the same place.
 *
 * A frame is 8 bytes (the JSON's length, the data's: big-endian), the JSON ("id", "op" and what the op asks), the data.
 * Replies carry the request's "id".
 *
 * Test builds only: `test` = "tcp:host:port" talks the same frames to a stand-in over a plain socket instead (never in a
 * release build; nothing on the screen offers it).
 */
class Remote(
    context: Context,
    private val key: String,                    // the key's file in the app's folder
    private val comment: String,                // ... and the name in its public line
    private val places: List<Place>,
    private val loading: String,                // what is said while the worker loads its models
    private val test: String? = null,
) {
    private val folder = context.filesDir
    private val waiting = ConcurrentHashMap<Int, LinkedBlockingQueue<Any>>()
    private val ids = AtomicInteger(1)
    private val pen = Any()
    @Volatile private var output: OutputStream? = null
    @Volatile private var closing = false
    @Volatile private var opened: Any? = null              // the SSH session or the socket, to end it
    @Volatile private var at = 0                            // the place in use
    @Volatile private var tried = false                     // a connection has been tried
    @Volatile private var served = false                    // ... and its worker has been ready
    @Volatile private var answered = false                  // ... has answered at all (it may still be loading)
    @Volatile private var since = 0L                        // when it was opened (ms)

    @Volatile var ready = false
        private set

    /** What 설정 or a page says while the worker is not ready (empty: it is). */
    @Volatile var state = CONNECTING
        private set

    /** The worker's last answer to "health". */
    @Volatile var health = JSONObject()
        private set

    /** The server in use. */
    val place: Place get() = places[at]

    init {
        thread(name = "$key-link", isDaemon = true) { keep() }
    }

    fun close() {
        closing = true
        end()
    }

    // the connection ----------------------------------------------------------------------------------------------------------
    /** This key: made once (RSA 3072), kept in the app's private folder. (private PEM, public OpenSSH line) */
    private fun keys(): Pair<ByteArray, ByteArray> = synchronized(KEYS) {
        val private = File(folder, key)
        val public = File(folder, "$key.pub")
        if (!private.exists() || !public.exists()) {
            val pair = KeyPair.genKeyPair(JSch(), KeyPair.RSA, 3072)
            val a = ByteArrayOutputStream()
            val b = ByteArrayOutputStream()
            pair.writePrivateKey(a)
            pair.writePublicKey(b, comment)
            pair.dispose()
            private.writeBytes(a.toByteArray())
            public.writeBytes(b.toByteArray())
        }
        Pair(private.readBytes(), public.readBytes())
    }

    /** Keep the worker running; ask how it is until its models are loaded, then now and then. */
    private fun keep() {
        while (!closing) {
            if (output == null) {
                ready = false
                drop("서버와의 연결이 끊겼습니다")
                if (tried && !served && places.size > 1) at = (at + 1) % places.size   // it never came up there: the next
                tried = true
                served = false
                answered = false
                since = System.currentTimeMillis()
                try {
                    open()
                } catch (e: Exception) {
                    state = said(e)
                    end()
                    Thread.sleep(if (places.size > 1) 1000 else 5000)
                    continue
                }
            }
            try {
                val (meta, _) = call("health", JSONObject(), null, 8.0, false)
                health = meta
                ready = meta.optBoolean("ready")
                served = served || ready
                answered = true
                val failed = meta.optJSONObject("failed")
                val broken = failed != null && failed.length() > 0
                state = when {
                    ready -> ""
                    broken -> "서버 오류: ${failed!!.optString(failed.keys().next())}"
                    else -> loading
                }
                if (broken && !ready && places.size > 1) end()  // it cannot work there: the next try is the next place
            } catch (e: Exception) {
                ready = false
                if (output == null) state = CONNECTING
            }
            if (!answered && places.size > 1 && System.currentTimeMillis() - since > PATIENCE) end()
            Thread.sleep(if (ready) 5000 else 1000)
        }
    }

    private fun said(e: Exception): String {
        val text = e.message ?: e.toString()
        return when {
            e is JSchException && text.contains("Auth fail", true) -> KEY
            text.contains("timeout", true) || text.contains("timed out", true) -> "서버에 닿지 않습니다"
            else -> "서버 연결 실패: ${text.take(60)}"
        }
    }

    private fun open() {
        val input: InputStream
        if (test != null && test.startsWith("tcp:")) {
            val (host, port) = test.removePrefix("tcp:").split(":")
            val socket = Socket()
            socket.connect(InetSocketAddress(host, port.toInt()), 8000)
            opened = socket
            input = socket.getInputStream()
            output = socket.getOutputStream()
        } else {
            val place = places[at]
            val (private, public) = keys()
            val jsch = JSch()
            jsch.addIdentity(comment, private, public, null)
            jsch.setKnownHosts(ByteArrayInputStream(place.known.toByteArray()))
            val session = jsch.getSession(USER, place.host, place.port)
            session.setConfig("StrictHostKeyChecking", "yes")
            session.setConfig("PreferredAuthentications", "publickey")
            session.setConfig("server_host_key", "ecdsa-sha2-nistp256,rsa-sha2-512,rsa-sha2-256")
            session.setConfig("PubkeyAcceptedAlgorithms", "rsa-sha2-512,rsa-sha2-256")
            session.setServerAliveInterval(15000)
            session.setServerAliveCountMax(3)
            session.connect(10000)
            opened = session
            val channel = session.openChannel("exec") as ChannelExec
            channel.setCommand(place.command)                // (the server runs the command its key line names in any case)
            input = channel.inputStream
            val out = channel.outputStream
            channel.connect(10000)
            output = out
        }
        state = loading
        val mine = output
        thread(name = "$key-replies", isDaemon = true) { read(input, mine) }
    }

    private fun end() {
        output = null
        ready = false
        when (val held = opened) {
            is SshSession -> try { held.disconnect() } catch (_: Exception) {}
            is Socket -> try { held.close() } catch (_: Exception) {}
        }
        opened = null
    }

    /** Hand every reply to the request that waits for it. */
    private fun read(input: InputStream, mine: OutputStream?) {
        val data = DataInputStream(input)
        try {
            while (true) {
                val head = data.readInt()
                val body = data.readInt()
                val text = ByteArray(head)
                data.readFully(text)
                val bytes = ByteArray(body)
                if (body > 0) data.readFully(bytes)
                val meta = JSONObject(String(text, Charsets.UTF_8))
                waiting[meta.optInt("id", -1)]?.put(Pair(meta, bytes))
            }
        } catch (_: Exception) {
        }
        if (output === mine) {                              // nothing more can be read: keep() opens a new one
            end()
            drop("서버와의 연결이 끊겼습니다")
        }
    }

    private fun drop(error: String) {
        for (queue in waiting.values) queue.put(error)
    }

    private fun send(meta: JSONObject, data: ByteArray?) {
        val out = output ?: throw IllegalStateException(state.ifEmpty { CONNECTING })
        val head = meta.toString().toByteArray(Charsets.UTF_8)
        val frame = ByteBuffer.allocate(8).putInt(head.size).putInt(data?.size ?: 0).array()
        synchronized(pen) {
            out.write(frame)
            out.write(head)
            if (data != null) out.write(data)
            out.flush()
        }
    }

    // requests ----------------------------------------------------------------------------------------------------------------
    /** One request, one reply: (its JSON, its data). */
    fun call(op: String, meta: JSONObject, data: ByteArray?, timeout: Double, wait: Boolean = true): Pair<JSONObject, ByteArray> {
        if (wait && !ready) throw IllegalStateException(state.ifEmpty { CONNECTING })
        val id = ids.getAndIncrement()
        val queue = LinkedBlockingQueue<Any>()
        waiting[id] = queue
        val reply: Any?
        try {
            meta.put("id", id).put("op", op)
            send(meta, data)
            reply = queue.poll((timeout * 1000).toLong(), TimeUnit.MILLISECONDS)
        } finally {
            waiting.remove(id)
        }
        if (reply == null) throw IllegalStateException("서버가 응답하지 않습니다")
        if (reply is String) throw IllegalStateException(reply)
        @Suppress("UNCHECKED_CAST")
        val got = reply as Pair<JSONObject, ByteArray>
        if (got.first.has("error")) throw IllegalStateException(got.first.optString("error"))
        return got
    }

    /**
     * A request answered in pieces: each reply's JSON is handed to `each` until the one that has "done". `each` returning
     * false ends it before that, and the worker is told to stop (as when the connection drops or no piece comes in time).
     * data: the request's data part (the pictures, for the model that sees: server_ocr/vlm.py).
     */
    fun stream(op: String, meta: JSONObject, timeout: Double, data: ByteArray? = null, each: (JSONObject) -> Boolean) {
        if (!ready) throw IllegalStateException(state.ifEmpty { CONNECTING })
        val id = ids.getAndIncrement()
        val queue = LinkedBlockingQueue<Any>()
        waiting[id] = queue
        var finished = false
        try {
            meta.put("id", id).put("op", op)
            send(meta, data)
            while (true) {
                val reply = queue.poll((timeout * 1000).toLong(), TimeUnit.MILLISECONDS)
                    ?: throw IllegalStateException("서버가 응답하지 않습니다")
                if (reply is String) throw IllegalStateException(reply)
                @Suppress("UNCHECKED_CAST")
                val got = (reply as Pair<JSONObject, ByteArray>).first
                if (got.has("error")) {
                    finished = true
                    throw IllegalStateException(got.optString("error"))
                }
                finished = got.has("done")
                if (!each(got) || finished) return
            }
        } finally {
            waiting.remove(id)
            if (!finished) try { send(JSONObject().put("op", "cancel").put("target", id), null) } catch (_: Exception) {}
        }
    }

    companion object {
        const val USER = "user"
        const val PATIENCE = 20000L         // ms a connection may take to answer before the next place is tried
        const val CONNECTING = "서버에 연결하는 중"
        const val KEY = "서버에 이 폰의 키를 등록해야 합니다"
        private val KEYS = Any()

        /** The servers' IPs: from .env when the app is built (app/build.gradle.kts -> BuildConfig), never in the code. */
        private val MAIN = BuildConfig.SERVER_MAIN_IP
        private val BACKUP = BuildConfig.SERVER_BACKUP_IP

        /** The servers' own SSH keys - what a ~/.ssh/known_hosts line holds after the address ("kind key"; several
         *  with ;). From .env when the app is built (app/build.gradle.kts -> BuildConfig), like the IPs: never in the
         *  code, so never in git (2026-12-08). */
        private fun known(host: String, keys: String) =
            keys.split(';').map { it.trim() }.filter { it.isNotEmpty() }.joinToString("\n") { "[$host]:8022 $it" }
        private val SERVER3 = known(MAIN, BuildConfig.SERVER_MAIN_KEYS)
        private val SERVER1 = known(BACKUP, BuildConfig.SERVER_BACKUP_KEYS)

        private const val OCR = "/home/user/Workspace/studyrhythm_server/run.sh"
        /** The language model, on the servers' GPU 1 (the PC program's goes to GPU 0: the two fit side by side). Since
         *  2026-12-07 StudyRhythm's own, which looks at pictures (Qwen3.5-9B: studyrhythm_server/vlm.py; the user:
         *  "Qwen3.5-9B 이걸로 바꿔줘. 그리고 문제를 OCR을 읽는게 아니고, 사진을 읽어서 판단할 수 있도록 해줘"), reached
         *  with the OCR's key: the command that key runs (run.sh) starts it for exactly these words. Until then the rPPG
         *  viewer's (Qwen3-8B, text only), with a key of its own (llm_key). */
        private const val LLM = "/home/user/Workspace/studyrhythm_server/run.sh llm gpu1"

        val OCR_PLACES = listOf(Place("server3", MAIN, 8022, SERVER3, OCR), Place("server1", BACKUP, 8022, SERVER1, OCR))
        val LLM_PLACES = listOf(Place("server3", MAIN, 8022, SERVER3, LLM), Place("server1", BACKUP, 8022, SERVER1, LLM))
    }
}
