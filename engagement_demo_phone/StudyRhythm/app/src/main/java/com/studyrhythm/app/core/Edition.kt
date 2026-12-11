package com.studyrhythm.app.core

import com.studyrhythm.app.BuildConfig

/**
 * Which edition of the app this is: with the problems, or without them (the PC program's edition.py).
 *
 * PROBLEMS true (a plain build) is the app as it is: every second a look (Reader.EVERY; 0.2 s until 2026-12-11) - the
 * scene's video since the last look, and the gaze with it - goes to the user's server, which judges the sharpest frame
 * of it and tells the sheet, its problems and the gaze on them; the problems the focus fell at are captured, and the
 * language model says of what kind they are.
 *
 * PROBLEMS false is the app without that (2026-12-07, the user, of the glasses' frames getting fewer as a session goes
 * on: "몰입도가 낮은 문제 체크하고 LLM으로 나중에 유형분석해주는 이 기능 때문일 수도 있으니까 이 부분을 덜어낸 버전을
 * 만들어줘"): the second decoder is not started, no picture is weighed, taken or sent, the judging server is not
 * connected to, and there is no 문제 분석. What stays: the glasses' picture with the gaze, the engagement score - of the
 * eyes alone, so the session begins once the wearer's baseline is there (two minutes) -, and 분석하기 with its figures
 * and AI 학습 리포트 (asked of the language model when that page is opened).
 *
 * A build's choice (app/build.gradle.kts: -Pproblems=false; build.cmd lean), not a setting.
 */
object Edition {
    val PROBLEMS: Boolean = BuildConfig.PROBLEMS
}
