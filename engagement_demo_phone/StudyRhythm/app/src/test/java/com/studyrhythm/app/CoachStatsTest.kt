package com.studyrhythm.app

import com.studyrhythm.app.core.Coach
import com.studyrhythm.app.core.Item
import com.studyrhythm.app.core.Stats
import com.studyrhythm.app.core.Tracker
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * AI 학습 리포트 (Coach.reportStats, recordStats, mostly, thirds, plan, aim, known, items, tidied, apart; RULES_STATS) against what the PC
 * program says of the same made-up sessions: src/test/resources/fixtures/coach_stats.txt, written from the PC program's
 * coach.py by src/test/tools/export_coach_stats.py. The same session is to read the same on the PC and on the phone,
 * sentence for sentence (2026-12-07 noon, the user: "PC와 폰에 모두 적용시켜줘").
 */
class CoachStatsTest {
    private class Case(val name: String, val stats: Stats, val mostly: String?, val thirds: List<Pair<Int, Double>>,
                       val items: List<Item>, val record: String, val known: List<String>, val aim: Int)

    /** The model's answer as far as `upto` characters of it had come (complete: all of it), and its items then. */
    private class Parsed(val complete: Boolean, val upto: Int, val items: List<Item>)

    private class Told(val rules: String, val request: String, val headings: List<String>, val labels: List<String>,
                       val apart: List<String>, val most: Int, val stretches: Int, val cases: List<Case>, val answer: String,
                       val parsed: List<Parsed>, val mend: List<Pair<List<Item>, List<Item>>>,
                       val guard: List<Pair<List<Item>, List<Item>>>, val tidy: List<Pair<String, String>>)

    /** A session of `count` scores, one every 0.2 s: `base`, but for its dips (from which score to which, the score meanwhile). */
    private fun session(count: Int, base: Double, dips: List<Triple<Int, Int, Double>>): Stats {
        val scores = DoubleArray(count) { base }
        for ((a, b, value) in dips) for (i in a until b) scores[i] = value
        return Tracker(scores, 0.2, 0.7).stats()
    }

    private val told: Told by lazy {
        val lines = javaClass.getResourceAsStream("/fixtures/coach_stats.txt")!!.bufferedReader().readLines().iterator()
        fun words(name: String): List<String> = lines.next().split(' ').also { assertEquals(name, it[0]) }.drop(1)
        fun block(name: String) = List(words(name)[0].toInt()) { lines.next() }.joinToString("\n")
        fun listed(name: String) = lines.next().also { assertTrue(it, it.startsWith("$name ")) }.removePrefix("$name ").split('|')
        fun item(line: String) = line.split('\t').let { Item(it[0], it[1], it[2].replace("\\n", "\n")) }
        assertEquals("3", words("coach_stats")[0])
        val rules = block("rules")
        val request = block("request")
        val headings = listed("headings")
        val labels = listed("labels")
        val apart = listed("apart")
        val (most, stretches) = words("most").map { it.toInt() }
        val cases = List(words("cases")[0].toInt()) {
            val (name, count, base, dips) = words("case")
            val stats = session(count.toInt(), base.toDouble(), List(dips.toInt()) {
                lines.next().split(' ').let { Triple(it[0].toInt(), it[1].toInt(), it[2].toDouble()) }
            })
            val mostly = words("mostly")[0].takeIf { it != "-" }
            val thirds = words("thirds").map { it.split(':').let { (broke, share) -> Pair(broke.toInt(), share.toDouble()) } }
            val items = List(3) { item(lines.next().removePrefix("item ")) }
            val record = block("record")
            val known = words("known").filter { it.isNotEmpty() }       // 제안's figures, in order
            Case(name, stats, mostly, thirds, items, record, known, words("aim")[0].toInt())
        }
        val answer = block("answer")
        val parsed = List(4) {
            val (count, complete, upto) = words("parsed").map { it.toInt() }
            Parsed(complete == 1, upto, List(count) { item(lines.next()) })
        }
        val mend = List(words("mend")[0].toInt()) { Pair(List(3) { item(lines.next()) }, List(3) { item(lines.next()) }) }
        val guard = List(words("guard")[0].toInt()) { Pair(List(3) { item(lines.next()) }, List(3) { item(lines.next()) }) }
        val tidy = List(words("tidy")[0].toInt()) { lines.next().split('\t').let { Pair(it[0], it[1]) } }
        Told(rules, request, headings, labels, apart, most, stretches, cases, answer, parsed, mend, guard, tidy)
    }

    @Test
    fun whatTheModelIsToldIsThePcProgramsLetterForLetter() {
        assertEquals(told.rules, Coach.RULES_STATS)
        assertEquals(told.request, Coach.requestStats("<<record>>"))
        assertEquals(told.headings, Coach.HEADINGS_STATS)
        assertEquals(told.labels, Coach.LABELS_STATS)
        assertEquals(told.apart, Coach.APART)
        assertEquals(told.most, Coach.MAX_TOKENS_STATS)
        assertEquals(told.stretches, Coach.STRETCHES)
    }

    @Test
    fun theRulesSayOfASessionWhatThePcProgramSays() {
        assertTrue("sessions compared: ${told.cases.size}", told.cases.size >= 10)
        for (case in told.cases) {
            assertEquals("${case.name}: mostly", case.mostly, Coach.mostly(case.stats))
            val thirds = Coach.thirds(case.stats)
            assertEquals("${case.name}: thirds", case.thirds.map { it.first }, thirds.map { it.broke })
            for ((i, third) in thirds.withIndex()) assertEquals("${case.name}: third $i", case.thirds[i].second, third.share, 1e-6)
            assertEquals("${case.name}: the report", case.items, Coach.reportStats(case.stats))
            assertEquals("${case.name}: the record", case.record, Coach.recordStats(case.stats))
            assertEquals("${case.name}: 제안's figures", case.known, Coach.known(case.stats).sortedBy { it.toInt() })
            assertEquals("${case.name}: the focused time to aim at", case.aim, Coach.aim(case.stats.focus))
        }
    }

    /** The session of the task's brief, its sentences written out here: twenty minutes, the focus broken five times. */
    @Test
    fun twentyMinutesBrokenFiveTimes() {
        val stats = session(6000, 0.85, listOf(190 to 215, 560 to 600, 800 to 905, 980 to 1010, 1090 to 1130).map { (a, b) -> Triple(a * 5, b * 5, 0.4) })
        assertEquals("후반", Coach.mostly(stats))
        assertEquals(listOf(
            Item("오늘의 학습 요약", "20분 중 16분을 집중하여 보냈습니다.", "가장 긴 집중 구간은 5분 45초로, 집중 비율은 80%입니다."),
            Item("집중 패턴 진단", "집중은 5번 끊겼고, 주로 후반부에 끊겼습니다.", "후반 집중 구간은 길어야 3분 20초로, 집중 유지 시간이 짧아지는 패턴이 관찰됩니다. " +
                "끊긴 뒤 4번은 1분 안에 돌아왔고, 1번은 1분 넘는 이탈로 이어졌습니다."),
            // (제안: the next session's schedule and what to do about what was found - Coach.plan, 2026-12-07 afternoon)
            Item("다음 학습을 위한 제안", "5~10분마다 2분 쉬는 시간을 미리 정해 보세요.", "1분 넘게 흐트러지면 자리에서 일어나 2분 쉬고 다시 시작해 보세요. " +
                "이탈 1번을 줄이면 집중 비율을 80%에서 최대 89%까지 올릴 수 있습니다.")),
            Coach.reportStats(stats))
        val plan = Coach.plan(stats)
        assertEquals("집중 5~10분 + 휴식 2분, 2번 반복", plan.said)
        assertTrue(plan.methods.toString(), "끊김이 후반부에 몰렸으니, 시작 10분쯤에 쉬는 시간을 먼저 넣어 보세요." in plan.methods)
        val record = Coach.recordStats(stats).lines()
        assertEquals("전체 학습 시간: 20분", record[0])
        assertEquals("집중한 시간(순공시간): 16분", record[1])
        assertEquals("집중 비율: 80%", record[2])
        assertTrue(record.toString(), "끊김이 몰린 구간: 후반부" in record)
        assertTrue(record.toString(), "권장 스케줄: 집중 5~10분 + 휴식 2분, 2번 반복" in record)
        assertTrue(record.toString(), record.none { "문제" in it })
    }

    @Test
    fun theModelsAnswerIsReadAsItComes() {
        for (parsed in told.parsed) {
            val got = Coach.items(told.answer.take(parsed.upto), parsed.complete, Coach.HEADINGS_STATS, Coach.LABELS_STATS)
            assertEquals("the answer's first ${parsed.upto} characters", parsed.items, got)
        }
    }

    @Test
    fun anItemThatSpeaksOfTheProblemsGivesWayToTheRules() {
        val rule = told.cases[0].items
        for ((i, pair) in told.mend.withIndex()) assertEquals("written $i", pair.second, Coach.apart(Coach.tidied(pair.first), rule))
        val figures = Coach.known(told.cases[0].stats)                                       // 제안 is held to the record's figures
        for ((i, pair) in told.guard.withIndex()) assertEquals("guarded $i", pair.second, Coach.apart(Coach.tidied(pair.first), rule, figures))
        assertEquals("a schedule of the record's figures is the model's own", told.guard[0].first[2].headline, told.guard[0].second[2].headline)
        assertEquals("one of the model's reckoning is the rule's", rule[2], told.guard[1].second[2])
        for ((spaced, tidy) in told.tidy) assertEquals(tidy, Coach.tidy(spaced))
        val fine = listOf(Item("오늘의 학습 요약", "20분 중 16분을 집중하여 보냈습니다.", "집중 비율은 80%입니다."),
            Item("집중 패턴 진단", "집중은 10번 끊겼습니다.", "후반부에 집중 유지 시간이 짧아지는 패턴이 관찰됩니다."),
            Item("다음 학습을 위한 제안", "5~10분 집중 후 짧은 휴식을 계획해 보세요.", "다음 학습에서 집중 유지 시간을 비교해 보세요."))
        // nothing of the problems: the model's own - with what the rule read out of the figures after it, where the
        // model left that out (its figures are never the model's)
        val read = rule.map { Coach.halved(it.detail).second }
        assertEquals(fine.mapIndexed { i, item -> if (read[i].isEmpty()) item else item.copy(detail = "${item.detail} ${read[i]}") }, Coach.apart(fine, rule))
        val poor = fine.map { it.copy(detail = it.detail.replace("집중", "문제 풀이")) }
        assertEquals(rule, Coach.apart(poor, rule))                                          // every item speaks of them: the rules'
        assertEquals(rule[1], Coach.apart(fine.map { it.copy(headline = it.headline.replace("10번", "0번")) }, rule)[1])
    }
}
