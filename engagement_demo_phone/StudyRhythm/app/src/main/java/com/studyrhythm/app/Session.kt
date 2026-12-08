package com.studyrhythm.app

import android.content.Context
import com.studyrhythm.app.core.Edition
import com.studyrhythm.app.core.Live
import com.studyrhythm.app.core.Problems
import com.studyrhythm.app.core.Reader
import com.studyrhythm.app.neon.Link

/**
 * What outlives a screen: the link to the glasses and the session read from it. (The screen may be made anew - the
 * session goes on.)
 */
object Session {
    val reader = Reader()
    val live = Live(reader, if (Edition.PROBLEMS) Live.WEIGHT else 0.0)     // (no looks without the problems: the eyes alone)
    val problems = Problems().also { found ->
        live.scored = { t, score, bar, origin -> found.scored(t, score, bar, origin) }
        found.came = { since, key -> reader.relabel(since, key) }
    }

    /** The server that judges the looks (server3, Server.kt): made once, when the app first starts. */
    @Volatile
    var server: Server? = null
        private set

    /** 설정's 인식 방식: how the server tells the sheet and the gaze on it - "ocr" (by the lines of text, as before),
     *  "sam" (the paper model as well: the server's paper.py), "ft" (as "sam", and a problem's region is cut by the model
     *  fine-tuned for that: the server's cutter.py; 2026-12-06), "det" (the problems found by the detector taught for
     *  that, D-FINE) or "rule" (the light and dark around the gaze). Server.kt says it with every look. D-FINE unless
     *  another is picked in 설정 (2026-12-07 noon, the user: "그리고 모델 default를 Dfine 디텍팅 계열로 지정해줘. 우선은
     *  v1으로"; ft-SAM until then) - MainActivity.settingsPage sets it at the start. */
    @Volatile
    var method = "det"

    /** Which version of ft-SAM's and D-FINE's model the server uses, said with every look (Server.kt: "models"): "v2"
     *  alone since the afternoon of 2026-12-07 - the user: "문제 인식 방식에서 v1들은 모두 없애줘. v2만 남기되 v2를 겉으로는
     *  보이지 않게 해주고" (until then 설정 offered v1 and v2 of each, v1 the default). The v2 models are on server3. */
    @Volatile
    var models = "v2"

    /** 설정's 문제 분석 보기 (2026-12-07, the user: "설정에서 문제 분석 보기 란에서 체크박스로 두고, 이를 해제하면 애초에
     *  카드가 안보이게 해줘. 그리고 캡처와 관련해서 실행도 하지 말고"): on, the problems are kept and captured and 문제 분석
     *  shows them; off, the server is told with every look not to keep any (Server.kt: "solving"), no burst is asked for,
     *  and the tab is not there. The problems themselves are judged either way: under D-FINE the server still finds their
     *  boxes and the score is made of the gaze in them (2026-12-08) - off means no picture, no capture, no tab.
     *  Off by default (2026-12-08): the capture and the 문제 분석 tab are outside the MVP, so they run only once turned on
     *  in 설정. */
    @Volatile
    var solve = false

    /** 설정's 분석용 모드 is on: under "sam" the server is then asked to tell what its model cut out under the gaze with
     *  every look (Server.kt: "show"), and `face` is the last it told (null: nothing, or not asked) - GazeView lays it
     *  over the picture. */
    @Volatile
    var show = true

    @Volatile
    var face: Face? = null

    /** The language model that writes the two reports - AI 학습 리포트 (분석하기) and 문제 분석's - and tells of the
     *  problems' pictures (server3's GPU 1, server1 as its backup: Remote.kt). */
    @Volatile
    var llm: Remote? = null
        private set

    /** The app has started: the server's judging and language model are asked for (`test`: a debug build's stand-in
     *  for the first, see Remote). */
    @Synchronized
    fun start(context: Context, test: String?) {
        if (server != null || llm != null) return
        if (Edition.PROBLEMS) {                             // (without the problems the judging server is not asked for)
            val made = Server(context.applicationContext, test)
            server = made
            problems.judge = made
        }
        llm = Remote(context.applicationContext, "server_key", "studyrhythm-phone", Remote.LLM_PLACES, LOADING)     // (the
        // OCR's key since 2026-12-07: its command starts the model that looks at pictures too - Remote.LLM)
    }

    private const val LOADING = "서버에서 언어 모델을 준비하는 중"

    @Volatile
    var link: Link? = null
        private set

    /** 연동: look for the glasses at these places, and begin a session once they are on the head. */
    fun connect(addresses: List<String>): Link {
        disconnect()
        val made = Link(addresses)
        reader.clear()
        problems.restart()
        live.attach(made)
        link = made
        return made
    }

    /** 초기화 (메인): the measuring begins again - the score, the looks, the sheet and its problems, what was captured. */
    fun reset() {
        reader.clear()
        problems.restart()
        live.begin()
    }

    /** 연동 해제: the session ends; what it came to stays for 분석하기. */
    fun disconnect() {
        live.detach()
        link?.close()
        link = null
    }
}
