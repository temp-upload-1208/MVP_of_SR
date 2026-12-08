package com.studyrhythm.app

import com.studyrhythm.app.core.Coach
import com.studyrhythm.app.core.Item
import com.studyrhythm.app.core.Thumb
import org.json.JSONArray
import org.json.JSONObject
import kotlin.concurrent.thread

/**
 * One report, written by the language model on the user's server (the PC program's coach.Writer): it is sent the rules
 * and the record of the session, and its answer is kept as it comes (`shown`) - the page shows it whole once it is
 * written out (`done`; 2026-12-07 afternoon, the user: "분석이 다 끝나면 한번에 리포팅 되는 상태로 보여줄래?" - until then
 * as the words came) and says only "분석 중" meanwhile, not how the server stands (`state`). When the model cannot be
 * had - not ready within PATIENCE, or it fails - the rules' report is shown instead (`source` "fallback").
 *
 * Two reports are written this way since 2026-12-07 noon (the user: "원래 학습 리포트쪽에서는 몰입도에 대한 통계적 수치를
 * 기반으로 리포트가 나와야 해 ... 시간과 몰입도의 측면에서만 분석하고 문제와는 별개라는거야"):
 *
 *   문제 분석's (stats false)       Coach.RULES and the record of the problems the focus fell at, with their pictures:
 *                                 four items (Coach.HEADINGS)
 *   AI 학습 리포트 (stats true)      Coach.RULES_STATS and the session's figures in words (Coach.recordStats), no picture:
 *                                 three items (Coach.HEADINGS_STATS; the PC program's Writer.tell). Its figures are
 *                                 written as the page writes them (Coach.tidied), and an item of the model's that speaks
 *                                 of the problems after all, or misses a sentence, gives way to the rule's (Coach.apart) -
 *                                 as does a 제안 with a figure that is not the record's (`figures`: Coach.known).
 *
 * Both go over the one connection to the model (Session.llm), as do the questions about the problems' pictures
 * (MainActivity.sense, kinds): whichever comes second waits for its first words a little longer.
 */
class Writer(private val llm: Remote?, private val rules: List<Item>, private val record: String?,
             private val pictures: List<Pair<String, Thumb>> = emptyList(),      // (their label, the picture: Coach.pictured)
             private val stats: Boolean = false,
             private val figures: Set<String>? = null) {     // (AI 학습 리포트: the figures 제안 may state - Coach.known)
    @Volatile var shown: List<Item> = emptyList()
        private set
    @Volatile var state = ""
        private set
    @Volatile var source = ""               // "llm": the model's words; "fallback": the rules', the server not had;
                                            // "rules": the rules', there being nothing to ask (record null: no problem
                                            // the focus fell at was read)
        private set
    @Volatile var done = false              // written out to its end - the model's words, or the rules'
        private set
    @Volatile private var stopped = false

    init {
        thread(name = if (stats) "report-stats" else "report", isDaemon = true) { run() }
    }

    /** The page was left: the server is told to stop writing. */
    fun stop() {
        stopped = true
    }

    private fun run() {
        val started = System.currentTimeMillis()
        val record = record
        if (record == null) {
            shown = rules
            source = "rules"
            done = true
            return
        }
        val names = if (stats) Coach.HEADINGS_STATS else Coach.HEADINGS
        val labels = if (stats) Coach.LABELS_STATS else Coach.LABELS
        try {
            val link = llm ?: throw IllegalStateException("no server")
            while (!link.ready) {                           // the connection is made, the model loaded
                if (stopped) return
                val now = link.state
                if (now.startsWith("서버 오류") || now == Remote.KEY || System.currentTimeMillis() - started > PATIENCE)
                    throw IllegalStateException(now)
                state = now
                Thread.sleep(200)
            }
            state = WRITING
            val (parts, sizes, data) = shown(if (!stats && link.health.optBoolean("pictures")) pictures else emptyList())
            val asked = if (stats) Coach.requestStats(record) else Coach.request(record)
            val request = JSONObject()
                .put("messages", JSONArray()
                    .put(JSONObject().put("role", "system").put("content", if (stats) Coach.RULES_STATS else Coach.RULES))
                    .put(JSONObject().put("role", "user").put("content",
                        if (parts.length() > 0) parts.put(JSONObject().put("type", "text").put("text", asked)) else asked)))
                .put("images", sizes).put("max_tokens", if (stats) Coach.MAX_TOKENS_STATS else Coach.MAX_TOKENS)
                .put("temperature", if (stats) 0.2 else 0.4).put("top_p", 0.8)    // (the PC's Writer.heat: the stats
                                                                                  // report's sentences have a set form)
            val raw = StringBuilder()
            link.stream("llm", request, 120.0, data) { piece ->
                if (piece.has("text")) {
                    raw.append(piece.optString("text"))
                    val coming = Coach.items(raw.toString(), names = names, labels = labels)
                    shown = if (stats) Coach.tidied(coming) else coming
                    source = "llm"
                }
                !stopped                                    // (false: the server is told to stop)
            }
            if (stopped) return
            val final = Coach.items(raw.toString(), complete = true, names = names, labels = labels)
            if (final.size < labels.size || final.any { it.headline.isEmpty() }) throw IllegalStateException("서버의 답을 읽지 못했습니다")
            shown = if (stats) Coach.apart(Coach.tidied(final), rules, figures) else final
            state = ""
            done = true
        } catch (_: Exception) {
            if (stopped) return
            shown = rules
            source = "fallback"
            state = ""
            done = true
        }
    }

    companion object {
        /** Pictures for a request to the model that sees (the PC program's coach.shown): the user message's parts - each
         *  picture under its label -, their sizes ("images") and the data part (JPEGs one after another). */
        fun shown(pictures: List<Pair<String, Thumb>>): Triple<JSONArray, JSONArray, ByteArray?> {
            val parts = JSONArray()
            val sizes = JSONArray()
            val out = java.io.ByteArrayOutputStream()
            for ((n, picture) in pictures.withIndex()) {
                val body = Server.jpeg(picture.second)
                parts.put(JSONObject().put("type", "text").put("text", picture.first))
                    .put(JSONObject().put("type", "image").put("image", n))
                sizes.put(body.size)
                out.write(body)
            }
            return Triple(parts, sizes, if (out.size() > 0) out.toByteArray() else null)
        }

        const val PATIENCE = 45000L         // ms the server may take to be ready before the rules write it
        const val WRITING = "리포트 작성 중…"
    }
}
