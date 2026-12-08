package com.studyrhythm.app

import com.studyrhythm.app.core.Thumb
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

/**
 * 저장한 문제 (the PC program's shelf.py): the problems kept with 저장하기 on 몰입도가 떨어진 문제, to be worked again later -
 * 2026-12-07, the user: "저장하기(초록색 체크)를 누르면 ... \"저장한 문제\" 를 볼 수 있또록 해줘 ... 반복이 필요하다고
 * 생각된다면 저장하기를 눌러서 추후에 반복할 수 있도록 저장됩니다".
 *
 * They outlive the session and the app: kept in the app's own folder on the phone (files/saved_problems - nothing of it
 * leaves the phone), a list (index.json: what each was called, the model's word on its kind as it stood, how long the
 * focus was low at it, when it was kept) and beside it each problem's picture as a gray JPEG (<id>.jpg).
 *
 * A problem is known by the session it is of and its key there (ident()): kept twice, it is there once.
 */
class Shelf(private val root: File) {
    /** A problem kept: what it is known by, what the page called it, its kind as the model said (""), how long the
     *  focus was low at it (s), when it was kept (ms). */
    class Entry(val id: String, val name: String, val kind: String, val low: Double, val saved: Long)

    private var held: MutableList<Entry>? = null

    private val index get() = File(root, INDEX)

    private fun load(): MutableList<Entry> {
        held?.let { return it }
        val made = ArrayList<Entry>()
        try {
            val told = JSONArray(index.readText(Charsets.UTF_8))
            for (i in 0 until told.length()) {
                val row = told.getJSONObject(i)
                val id = row.optString("id")
                if (id.isNotEmpty()) made.add(Entry(id, row.optString("name"), row.optString("kind"), row.optDouble("low", 0.0), row.optLong("saved")))
            }
        } catch (_: Exception) {                            // (none kept yet, or the list cannot be read: begun anew)
        }
        held = made
        return made
    }

    private fun write(rows: List<Entry>) {
        val told = JSONArray()
        for (row in rows) told.put(JSONObject().put("id", row.id).put("name", row.name).put("kind", row.kind).put("low", row.low).put("saved", row.saved))
        root.mkdirs()
        val fresh = File(root, "$INDEX.new")                // (written beside it and put in its place: never half a list)
        fresh.writeText(told.toString(1), Charsets.UTF_8)
        if (!fresh.renameTo(index)) {
            index.delete()
            fresh.renameTo(index)
        }
    }

    /** The problems kept, the one kept last first. */
    @Synchronized
    fun listed(): List<Entry> = load().sortedByDescending { it.saved }

    @Synchronized
    fun has(id: String) = load().any { it.id == id }

    /** Keep a problem with its picture. False: it could not be written. */
    @Synchronized
    fun put(id: String, image: Thumb, name: String, kind: String, low: Double): Boolean = try {
        root.mkdirs()
        File(root, "$id.jpg").writeBytes(Server.jpeg(image, QUALITY))
        val rows = load()
        rows.removeAll { it.id == id }
        rows.add(Entry(id, name, kind, low, System.currentTimeMillis()))
        write(rows)
        true
    } catch (_: Exception) {
        false
    }

    /** What the model has said of its kind since it was kept. */
    @Synchronized
    fun note(id: String, kind: String) {
        val rows = load()
        val at = rows.indexOfFirst { it.id == id }
        if (at < 0 || kind.isEmpty() || rows[at].kind == kind) return
        rows[at] = rows[at].let { Entry(it.id, it.name, kind, it.low, it.saved) }
        try {
            write(rows)
        } catch (_: Exception) {
        }
    }

    /** Let a kept problem go: its line and its picture. */
    @Synchronized
    fun drop(id: String) {
        val rows = load()
        if (!rows.removeAll { it.id == id }) return
        try {
            write(rows)
        } catch (_: Exception) {
        }
        File(root, "$id.jpg").delete()
    }

    /** A kept problem's picture (null: it is not there any more). */
    fun image(id: String): Thumb? = try {
        File(root, "$id.jpg").takeIf { it.isFile }?.let { Server.gray(it.readBytes()) }
    } catch (_: Exception) {
        null
    } catch (_: OutOfMemoryError) {
        null
    }

    /** ... and small, for a row of the list: `most` pixels a side or a little more (read at a fraction of its size). */
    fun picture(id: String, most: Int): android.graphics.Bitmap? = try {
        val path = File(root, "$id.jpg").path
        val size = android.graphics.BitmapFactory.Options().apply { inJustDecodeBounds = true }
        android.graphics.BitmapFactory.decodeFile(path, size)
        var step = 1
        while (maxOf(size.outWidth, size.outHeight) / (step * 2) >= most) step *= 2
        android.graphics.BitmapFactory.decodeFile(path, android.graphics.BitmapFactory.Options().apply { inSampleSize = step })
    } catch (_: Exception) {
        null
    } catch (_: OutOfMemoryError) {
        null
    }

    companion object {
        const val FOLDER = "saved_problems"
        const val INDEX = "index.json"
        const val QUALITY = 92              // of the JPEG a kept picture is written as

        /** What a problem of a session is known by: the session's start (phone time, s) and the problem's key there -
         *  in letters a file may be named with. */
        fun ident(began: Double, key: String): String =
            began.toLong().toString() + "_" + key.replace(Regex("[^0-9A-Za-z가-힣]+"), "-").trim('-').ifEmpty { "x" }
    }
}
