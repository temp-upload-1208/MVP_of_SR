package com.studyrhythm.app.ui

import android.content.Context
import android.graphics.BlendMode
import android.graphics.Canvas
import android.graphics.DashPathEffect
import android.graphics.Paint
import android.graphics.Path
import android.graphics.PorterDuff
import android.graphics.PorterDuffXfermode
import android.graphics.RectF
import android.graphics.Typeface
import android.os.Build
import android.util.AttributeSet
import android.util.TypedValue
import android.view.View
import android.widget.FrameLayout
import com.studyrhythm.app.Face
import com.studyrhythm.app.R
import com.studyrhythm.app.core.Phase
import com.studyrhythm.app.core.Problems
import com.studyrhythm.app.core.Run
import com.studyrhythm.app.core.Tracker
import com.studyrhythm.app.neon.Link
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

/*
 * What the screens draw themselves: the box of the glasses' picture, the gaze on it, the gauge of the engagement state,
 * and the charts of 분석하기. Colours are the theme's (res/values/colors.xml); a state is never said by its colour
 * alone - the word, or the place on a chart, says it too.
 */

private fun View.dp(value: Float): Float = value * resources.displayMetrics.density

private fun View.sp(value: Float): Float = TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_SP, value, resources.displayMetrics)

/** A box as wide as it may be and as high as the picture's shape asks (the scene camera's is 4 : 3). */
class AspectFrame @JvmOverloads constructor(context: Context, attrs: AttributeSet? = null) : FrameLayout(context, attrs) {
    private var shape = 0.75f

    /** The picture is `wide` x `high`. */
    fun shape(wide: Int, high: Int) {
        if (wide <= 0 || high <= 0) return
        val wanted = high.toFloat() / wide
        if (abs(wanted - shape) > 0.001f) {
            shape = wanted
            requestLayout()
        }
    }

    override fun onMeasure(widthSpec: Int, heightSpec: Int) {
        val wide = MeasureSpec.getSize(widthSpec)
        super.onMeasure(MeasureSpec.makeMeasureSpec(wide, MeasureSpec.EXACTLY),
            MeasureSpec.makeMeasureSpec((wide * shape).toInt(), MeasureSpec.EXACTLY))
    }
}

/** Where the wearer is looking, on the scene picture: a ring in the state's colour - and the problem the wearer has
 *  just come to, marked with its name for a moment (drawSheet). */
class GazeView @JvmOverloads constructor(context: Context, attrs: AttributeSet? = null) : View(context, attrs) {
    var link: Link? = null
        set(value) {
            field = value
            invalidate()
        }
    var color = 0xFFFFFFFF.toInt()
    var problems: Problems? = null
    var ring = 1f                                           // 설정's 시선 원 크기: times the usual
    var analysis = true                                     // 분석용 모드: the sheet and its problems drawn (off: the gaze alone)
    var face: () -> Face? = { null }                        // ... and, under 인식 방식 "SAM", what the server's model cut out

    private val paint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val label = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        typeface = Typeface.DEFAULT_BOLD
        textSize = sp(12f)
    }
    private val box = RectF()
    private val edge = Path()
    private val finding = context.getString(R.string.finding)
    private val sheetBox = Glide()                          // the sheet and its problems' regions as they are drawn
    private val boxes = LinkedHashMap<String, Glide>()
    private var drawnAt = 0L                                // when they were last drawn (ns)
    private var come: String? = null                        // the problem the wearer was last seen to come to
    private var cameAt = 0L                                 // ... and when (ns)

    override fun onDraw(canvas: Canvas) {
        val link = this.link ?: return
        postInvalidateDelayed(FRAME)                        // follows the picture: a little oftener than one is put on the
                                                            // screen (Decoder.SHOWN: every one again since 2026-12-07 18:10;
                                                            // 100 ms 17:12-18:10; until 2026-12-05 the screen's 120: battery)
        if (analysis) drawFace(canvas, link)
        if (analysis) problems?.let { drawSheet(canvas, link, it) }
        val time = link.pictured ?: return
        val gaze = link.gazeAt(time) ?: return
        if (!gaze.worn) return
        val x = gaze.x / link.width * width
        val y = gaze.y / link.height * height
        val r = dp(15f) * ring
        paint.style = Paint.Style.FILL
        paint.color = (color and 0x00FFFFFF) or 0x33000000
        canvas.drawCircle(x, y, r, paint)
        paint.style = Paint.Style.STROKE
        paint.strokeWidth = dp(3f)
        paint.color = color
        canvas.drawCircle(x, y, r, paint)
    }

    /**
     * Under 설정's 인식 방식 "SAM" (2026-12-05, the user: "세그멘테이션 결과 오버랩해서 보여주는 방식 ... 분석용 모드일 땐
     * 켜지도록"): what the server's model cut out under the gaze, laid over the picture as such models' results are shown -
     * green where it was taken for a sheet (or could not be told), red where it is none (a screen, a phone). It is the
     * cut of one picture: gone once the picture shown is HELD seconds from that one.
     */
    private fun drawFace(canvas: Canvas, link: Link) {
        val cut = face() ?: return
        val time = link.pictured ?: return
        if (abs(time - cut.t) > HELD || cut.xs.size < 3) return
        edge.rewind()
        for (i in cut.xs.indices) {
            val x = cut.xs[i] / link.width * width
            val y = cut.ys[i] / link.height * height
            if (i == 0) edge.moveTo(x, y) else edge.lineTo(x, y)
        }
        edge.close()
        val tone = context.ink(if (cut.paper == false) R.attr.c_away else R.attr.c_focus)
        paint.pathEffect = null
        paint.style = Paint.Style.FILL
        paint.color = (tone and 0x00FFFFFF) or 0x38000000
        canvas.drawPath(edge, paint)
        paint.style = Paint.Style.STROKE
        paint.strokeWidth = dp(2f)
        paint.color = tone
        canvas.drawPath(edge, paint)
    }

    /**
     * The problem the wearer has just come to, marked and named for MARKED seconds - its number when that was read, else
     * "문제 인식 중…" - and then nothing until the wearer comes to another one (2026-12-05, the user's wishes; before,
     * it stayed marked, named "캡처 3"). One box at most: the sheet (dashed) and the other problems' regions (faint) were
     * drawn as well until the user found them lying over one another the same day - they are still followed here, so
     * that a box is in its place when its turn comes. The box is not drawn where it was last found but glides there
     * (Glide; the user: they moved too restlessly) - only what is drawn: where the gaze is judged to be is not touched.
     */
    private fun drawSheet(canvas: Canvas, link: Link, problems: Problems) {
        val now = System.nanoTime()
        val current = problems.current
        if (current != come) {
            come = current
            cameAt = now
        }
        val marked = current != null && now - cameAt < MARKED
        val dt = if (drawnAt == 0L) 0f else min((now - drawnAt) / 1e9f, 0.1f)
        drawnAt = now
        val wide = link.width.toFloat()
        problems.shown()?.let { (sheet, regions) ->
            sheetBox.toward(sheet, dt, wide, now)
            for ((key, region) in regions) boxes.getOrPut(key) { Glide() }.toward(region, dt, wide, now)
        }
        boxes.values.removeAll { now - it.found > Glide.HOLD }                // (not found for a while: gone)
        if (!sheetBox.set || now - sheetBox.found > Glide.HOLD) {
            sheetBox.set = false
            boxes.clear()
            return
        }
        if (!marked) return                                 // one box at most, and only for that second
        val key = current ?: return
        val region = boxes[key] ?: return
        box.set(region.at[0] * width / link.width, region.at[1] * height / link.height,
                region.at[2] * width / link.width, region.at[3] * height / link.height)
        paint.pathEffect = null
        paint.style = Paint.Style.STROKE
        paint.strokeWidth = dp(2.5f)
        paint.color = context.ink(R.attr.c_brand)
        canvas.drawRect(box, paint)
        val name = if (Problems.numbered(key)) Problems.named(key) else finding
        val w = label.measureText(name) + dp(10f)
        val h = dp(20f)
        val top = max(box.top - h, 0f)
        paint.style = Paint.Style.FILL
        canvas.drawRect(box.left, top, box.left + w, top + h, paint)
        label.color = 0xFFFFFFFF.toInt()
        canvas.drawText(name, box.left + dp(5f), top + h - dp(6f), label)
    }

    companion object {
        const val MARKED = 1_000_000_000L                   // ns the problem the wearer came to stays marked and named
        const val FRAME = 33L                               // ms between drawings while the glasses are linked
        const val HELD = 1.0                                // s a cut-out surface stays on the picture
    }
}

/**
 * A box of the scene picture as it is drawn (the picture's pixels: left, top, right, bottom). The sheet is found a few
 * times a second, to the nearest few pixels and in one of a few sizes, so a box drawn where it was last found jumps
 * about though nothing moved. This one glides there: a change too small to be the head's is let be, a small one is
 * followed slowly, a large one quickly, a very large one (another place altogether) at once - and a box not found for
 * a moment stays where it was (HOLD) instead of going out and coming back.
 */
internal class Glide {
    val at = FloatArray(4)
    var set = false
    var found = 0L                                          // when it was last found (ns)

    /** It was found at `goal`; `dt` seconds have gone by since the last drawing, the picture is `wide` pixels wide. */
    fun toward(goal: DoubleArray, dt: Float, wide: Float, now: Long) {
        found = now
        var far = 0f
        for (i in 0 until 4) far = max(far, abs(goal[i].toFloat() - at[i]))
        val share = far / max(wide, 1f)
        if (!set || share >= LEAP) {
            for (i in 0 until 4) at[i] = goal[i].toFloat()
            set = true
            return
        }
        if (share < STILL) return
        val quick = ((share - NEAR) / (FAR - NEAR)).coerceIn(0f, 1f)
        val k = 1f - exp(-dt / (SLOW + (QUICK - SLOW) * quick))
        for (i in 0 until 4) at[i] += (goal[i].toFloat() - at[i]) * k
    }

    companion object {
        const val STILL = 0.004f                            // of the picture's width: less than this is no move at all
        const val NEAR = 0.03f                              // up to here it is followed slowly ...
        const val FAR = 0.10f                               // ... from here on quickly
        const val LEAP = 0.30f                              // from here on: at once
        const val SLOW = 0.35f                              // s the box takes for most of the way, slowly and quickly
        const val QUICK = 0.10f
        const val HOLD = 800_000_000L                       // ns a box stays after it was last found
    }
}

/**
 * 메인's 밝기 (2026-12-05, the user's wish): the scene picture made lighter or darker for the eye, by the program - the
 * camera is left as it is. Drawn over the video and under the gaze: the colour under it is multiplied by `gain` (over
 * 1: divided by 1 - 1/gain's rest, which is the same). The picture itself is not touched, so what is judged and what is
 * captured stay as the camera gave them.
 */
class ShadeView @JvmOverloads constructor(context: Context, attrs: AttributeSet? = null) : View(context, attrs) {
    var gain = 1f                                           // times as light (1: as it is)
        set(value) {
            if (value != field) {
                field = value
                invalidate()
            }
        }
    var on = false                                          // a picture is shown (the empty box is left as it is)
        set(value) {
            if (value != field) {
                field = value
                invalidate()
            }
        }
    private val paint = Paint()

    override fun onDraw(canvas: Canvas) {
        if (!on || abs(gain - 1f) < 0.005f) return
        val part = if (gain < 1f) gain else 1f - 1f / gain
        val v = (part * 255).toInt().coerceIn(0, 255)
        paint.color = (0xFF shl 24) or (v shl 16) or (v shl 8) or v
        when {
            gain < 1f -> paint.xfermode = PorterDuffXfermode(PorterDuff.Mode.MULTIPLY)
            Build.VERSION.SDK_INT >= 29 -> paint.blendMode = BlendMode.COLOR_DODGE
            else -> paint.xfermode = PorterDuffXfermode(PorterDuff.Mode.SCREEN)       // (older Android: nearly the same)
        }
        canvas.drawPaint(paint)
    }
}

/**
 * The engagement state of this moment: the score on an arc with the focus threshold marked, and the word for it. Three
 * looks since 2026-12-07 (the user: "몰입 저하는 최대 1분이 넘어갈 경우, 아에 이탈로써 ... 지금의 이탈은 저하로 다시
 * 표시해줘"): 집중 green, 저하 red (what 이탈 looked like until then), 이탈 - under the threshold for more than a minute -
 * the muted gray, its word in the sub ink (the PC program's Main.tick_state).
 */
class GaugeView @JvmOverloads constructor(context: Context, attrs: AttributeSet? = null) : View(context, attrs) {
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val words = Paint(Paint.ANTI_ALIAS_FLAG).apply { textAlign = Paint.Align.CENTER }
    private val box = RectF()
    private var target = Float.NaN                          // the score (NaN: there is none)
    private var shown = 0f                                  // ... as drawn: it moves towards the score
    private var state = "low"                               // "focus", "low" (저하) or "gone" (이탈): Tracker.states
    private var word = ""
    private var waiting = ""
    var threshold = 0.7f
    var label = ""

    private val grid = context.ink(R.attr.c_grid)
    private val ink = context.ink(R.attr.c_text)
    private val sub = context.ink(R.attr.c_sub)
    private val muted = context.ink(R.attr.c_muted)
    private val focus = context.ink(R.attr.c_focus)
    private val focusInk = context.ink(R.attr.c_focus_ink)
    private val away = context.ink(R.attr.c_away)
    private val awayInk = context.ink(R.attr.c_away_ink)

    fun show(score: Double, state: String, word: String) {
        if (target.isNaN()) shown = score.toFloat()         // from nothing: no sweep up from zero
        target = score.toFloat()
        this.state = state
        this.word = word
        invalidate()
    }

    fun wait(words: String) {
        target = Float.NaN
        waiting = words
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        val wide = width.toFloat()
        val high = height.toFloat()
        val stroke = dp(14f)
        val under = dp(30f)                                 // room under the arc for the threshold's words
        val radius = min(min((wide - 2 * stroke) / 2, (high - stroke - under) / 1.5f), dp(132f)).coerceAtLeast(dp(20f))
        val cx = wide / 2
        val cy = (high - (1.5f * radius + stroke + under)) / 2 + stroke / 2 + radius
        box.set(cx - radius, cy - radius, cx + radius, cy + radius)
        paint.style = Paint.Style.STROKE
        paint.strokeCap = Paint.Cap.ROUND
        paint.strokeWidth = stroke
        paint.color = grid
        canvas.drawArc(box, START, SWEEP, false, paint)
        val known = !target.isNaN()
        if (known) {
            shown += (target - shown) * 0.25f
            if (abs(target - shown) < 0.003f) shown = target else postInvalidateOnAnimation()
            paint.color = when (state) { "focus" -> focus; "gone" -> muted; else -> away }
            canvas.drawArc(box, START, max(SWEEP * shown.coerceIn(0f, 1f), 0.5f), false, paint)
        }
        val angle = Math.toRadians((START + SWEEP * threshold).toDouble())      // the focus threshold: a mark across the arc
        val inner = radius - stroke / 2 - dp(4f)
        val outer = radius + stroke / 2 + dp(4f)
        paint.strokeCap = Paint.Cap.BUTT
        paint.strokeWidth = dp(2f)
        paint.color = sub
        canvas.drawLine(cx + inner * cos(angle).toFloat(), cy + inner * sin(angle).toFloat(),
            cx + outer * cos(angle).toFloat(), cy + outer * sin(angle).toFloat(), paint)

        if (known) {
            words.typeface = Typeface.DEFAULT_BOLD
            words.color = ink
            words.textSize = sp(46f)
            canvas.drawText("%.2f".format(shown), cx, cy + dp(4f), words)
            words.color = when (state) { "focus" -> focusInk; "gone" -> sub; else -> awayInk }
            words.textSize = sp(21f)
            canvas.drawText(word, cx, cy + dp(40f), words)
        } else {
            words.typeface = Typeface.DEFAULT
            words.color = muted
            words.textSize = sp(18f)
            canvas.drawText(waiting, cx, cy + dp(10f), words)
        }
        words.typeface = Typeface.DEFAULT
        words.color = muted
        words.textSize = sp(12f)
        canvas.drawText(label, cx, cy + radius / 2 + stroke / 2 + dp(20f), words)
    }

    companion object {
        private const val START = 150f                      // degrees: the arc begins at the lower left
        private const val SWEEP = 240f
    }
}

/** A share (0-1) as a ring, the figure in its middle. (On no page since 2026-12-07 noon: 분석하기's 지금까지의 학습 became
 *  분석에 활용된 데이터, the figures a row each - the user: "분석에 활용된 데이터를 간략하게". Kept for when a ring is wanted.) */
class RingView @JvmOverloads constructor(context: Context, attrs: AttributeSet? = null) : View(context, attrs) {
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val words = Paint(Paint.ANTI_ALIAS_FLAG).apply { textAlign = Paint.Align.CENTER }
    private val box = RectF()
    private var share = 0f
    var label = ""

    fun show(share: Double) {
        this.share = share.toFloat().coerceIn(0f, 1f)
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        val stroke = dp(11f)
        val radius = min(width, height) / 2f - stroke / 2
        val cx = width / 2f
        val cy = height / 2f
        box.set(cx - radius, cy - radius, cx + radius, cy + radius)
        paint.style = Paint.Style.STROKE
        paint.strokeWidth = stroke
        paint.strokeCap = Paint.Cap.BUTT
        paint.color = context.ink(R.attr.c_away_fill)
        canvas.drawArc(box, 0f, 360f, false, paint)
        paint.color = context.ink(R.attr.c_focus)
        canvas.drawArc(box, -90f, 360f * share, false, paint)
        words.typeface = Typeface.DEFAULT_BOLD
        words.color = context.ink(R.attr.c_text)
        words.textSize = sp(22f)
        canvas.drawText("%d%%".format(Math.round(share * 100)), cx, cy + dp(3f), words)
        words.typeface = Typeface.DEFAULT
        words.color = context.ink(R.attr.c_muted)
        words.textSize = sp(11f)
        canvas.drawText(label, cx, cy + dp(21f), words)
    }
}

/**
 * The scores of a session over its time: a line (green at or above the threshold, red below), the minutes under it.
 * Behind the line the stretches of the session are shaded by their state (2026-12-07, the user: "그래프에서도 해당 구간
 * 배경 색상을 초록(집중) 저하(현재의 이탈 색) 이탈(흰색) 으로 처리해줘"): 집중 a soft green, 저하 the soft red, 이탈 - a
 * stretch under the threshold for more than a minute (Tracker.GONE) - left as the card is (the PC program's
 * screens.chart).
 */
class ChartView @JvmOverloads constructor(context: Context, attrs: AttributeSet? = null) : View(context, attrs) {
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val words = Paint(Paint.ANTI_ALIAS_FLAG)
    private val dashes = DashPathEffect(floatArrayOf(dp(5f), dp(4f)), 0f)
    private val line = Path()
    private var scores = DoubleArray(0)
    private var tick = 0.2
    private var total = 0.0
    private var states: List<Phase> = emptyList()           // the session's stretches by their state (Tracker.states)
    var threshold = 0.7
    var label = ""                                          // the threshold's words
    var begin = ""                                          // the word at the left end of the time

    fun show(scores: DoubleArray, tick: Double, total: Double, states: List<Phase>) {
        this.scores = scores
        this.tick = tick
        this.total = total
        this.states = states
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        val wide = width.toFloat()
        val base = height - dp(20f)                         // the minutes are written under it
        val top = dp(4f)
        fun y(score: Double) = (base - (base - top) * score).toFloat()

        if (total > 0) {                                    // the stretches' ground: 집중, 저하 - 이탈 is left unshaded
            paint.style = Paint.Style.FILL
            for (part in states) {
                if (part.state == "gone") continue
                paint.color = context.ink(if (part.state == "focus") R.attr.c_focus_soft else R.attr.c_away_soft)
                canvas.drawRect((part.start / total * wide).toFloat(), y(1.0), (part.end / total * wide).toFloat(), y(0.0), paint)
            }
        }
        paint.style = Paint.Style.STROKE
        paint.strokeWidth = dp(1f)
        paint.pathEffect = null
        paint.color = context.ink(R.attr.c_grid)
        for (level in doubleArrayOf(0.0, 0.5, 1.0)) canvas.drawLine(0f, y(level), wide, y(level), paint)
        paint.color = context.ink(R.attr.c_muted)
        paint.pathEffect = dashes
        line.reset()
        line.moveTo(0f, y(threshold))
        line.lineTo(wide, y(threshold))
        canvas.drawPath(line, paint)
        paint.pathEffect = null
        words.textSize = sp(11f)
        words.color = context.ink(R.attr.c_muted)
        words.textAlign = Paint.Align.RIGHT
        canvas.drawText(label, wide, y(threshold) - dp(5f), words)

        if (total > 0 && scores.isNotEmpty()) {
            val columns = max(2, (wide / dp(2f)).toInt())
            paint.strokeWidth = dp(2f)
            paint.strokeCap = Paint.Cap.ROUND
            var before = Double.NaN
            var beforeX = 0f
            for (column in 0 until columns) {
                val from = (column * total / columns / tick).toInt()
                val to = min(scores.size, max(from + 1, ((column + 1) * total / columns / tick).toInt()))
                var sum = 0.0
                var count = 0
                for (i in from until to) if (!scores[i].isNaN()) {
                    sum += scores[i]
                    count++
                }
                val value = if (count > 0) sum / count else Double.NaN
                val x = (column + 0.5f) * wide / columns
                if (!value.isNaN() && !before.isNaN()) {
                    paint.color = context.ink(if ((value + before) / 2 >= threshold) R.attr.c_focus_ink else R.attr.c_away)
                    canvas.drawLine(beforeX, y(before), x, y(value), paint)
                }
                before = value
                beforeX = x
            }
        }

        words.textAlign = Paint.Align.LEFT
        canvas.drawText(begin, 0f, height - dp(4f), words)
        if (total > 0) {
            val minutes = total / 60
            val step = intArrayOf(1, 2, 5, 10, 15, 30, 60, 120).firstOrNull { minutes / it <= 6 } ?: 240
            var minute = step
            while (minute <= floor(minutes + 1e-9)) {
                val x = (minute * 60 / total * wide).toFloat()
                words.textAlign = if (x > wide - dp(16f)) Paint.Align.RIGHT else Paint.Align.CENTER
                canvas.drawText("${minute}분", min(x, wide), height - dp(4f), words)
                minute += step
            }
        }
    }
}

/**
 * A session as a band: the stretches that were on (focused, on text) and those that were not, with their words under it.
 * 몰입도 변화's band has three kinds since 2026-12-07 (told(); the user's wish, see ChartView): 집중 green, 저하 the pale
 * red 이탈 had until then, 이탈 the card's white with a thin line around it - and `gone`, its word, as the third under
 * the band (the PC program's screens.timeline and the legend of Results.whole). 글 읽기's band stays of two (show()).
 */
class BandView @JvmOverloads constructor(context: Context, attrs: AttributeSet? = null) : View(context, attrs) {
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val words = Paint(Paint.ANTI_ALIAS_FLAG)
    private val clip = Path()
    private val box = RectF()
    private var parts: List<Phase> = emptyList()            // "focus": on, "low": not, "gone": the third kind
    private var total = 0.0
    var on = ""
    var off = ""
    var gone = ""                                           // the third kind's word (empty: the band is of two kinds)

    /** A band of two kinds: on or not. */
    fun show(runs: List<Run>, total: Double) = told(runs.map { Phase(it.start, it.end, if (it.on) "focus" else "low") }, total)

    /** A band of the session's stretches by their state (Tracker.states). */
    fun told(parts: List<Phase>, total: Double) {
        this.parts = parts
        this.total = total
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        val wide = width.toFloat()
        val high = dp(14f)
        box.set(0f, 0f, wide, high)
        clip.reset()
        clip.addRoundRect(box, dp(4f), dp(4f), Path.Direction.CW)
        canvas.save()
        canvas.clipPath(clip)
        paint.style = Paint.Style.FILL
        paint.color = context.ink(R.attr.c_inset)
        canvas.drawRect(box, paint)
        val edge = dp(1f)
        if (total > 0) {
            for (part in parts) {
                val left = (part.start / total * wide).toFloat()
                val right = (part.end / total * wide).toFloat()
                val away = part.state == "gone"             // 이탈: the card's white, a thin line around it
                paint.color = context.ink(if (away) R.attr.c_panel else if (part.state == "focus") R.attr.c_focus else R.attr.c_away_fill)
                canvas.drawRect(left, 0f, right, high, paint)
                if (away && right - left > 2 * edge) {
                    paint.style = Paint.Style.STROKE
                    paint.strokeWidth = edge
                    paint.color = context.ink(R.attr.c_grid)
                    canvas.drawRect(left + edge / 2, edge / 2, right - edge / 2, high - edge / 2, paint)
                    paint.style = Paint.Style.FILL
                }
            }
        }
        canvas.restore()

        words.textSize = sp(11f)
        words.color = context.ink(R.attr.c_muted)
        var x = 0f
        val y = high + dp(17f)
        val kinds = arrayListOf(on to R.attr.c_focus, off to R.attr.c_away_fill)
        if (gone.isNotEmpty()) kinds.add(gone to R.attr.c_panel)
        for ((name, color) in kinds) {
            paint.color = context.ink(color)
            canvas.drawRect(x, y - dp(9f), x + dp(9f), y, paint)
            if (color == R.attr.c_panel) {                  // (white on the white card: told by its outline)
                paint.style = Paint.Style.STROKE
                paint.strokeWidth = edge
                paint.color = context.ink(R.attr.c_muted)
                canvas.drawRect(x + edge / 2, y - dp(9f) + edge / 2, x + dp(9f) - edge / 2, y - edge / 2, paint)
                paint.style = Paint.Style.FILL
            }
            canvas.drawText(name, x + dp(14f), y, words)
            x += dp(14f) + words.measureText(name) + dp(16f)
        }
        if (total > 0) {
            words.textAlign = Paint.Align.RIGHT
            canvas.drawText(Tracker.span(total), wide, y, words)
            words.textAlign = Paint.Align.LEFT
        }
    }
}

/**
 * 시선이 글에서 벗어난 때, a row each: when (m:ss), a bar as long as the gaze stayed away - the longest of them fills the
 * row -, and how long; the times in a column, the bars from one edge, the lengths at the right. The MOST longest of
 * them, in the order they came. Until 2026-12-07 they stood in one run of words, "0:30 (3초) · 1:26 (20초) · ...",
 * broken wherever the line ended (the user: "이 부분이 너무 더러운데"); the PC program has shown them this way.
 */
class LeavesView @JvmOverloads constructor(context: Context, attrs: AttributeSet? = null) : View(context, attrs) {
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val words = Paint(Paint.ANTI_ALIAS_FLAG)
    private val box = RectF()
    private var rows: List<Run> = emptyList()

    fun show(leaves: List<Run>) {
        rows = leaves.sortedByDescending { it.end - it.start }.take(MOST).sortedBy { it.start }
        requestLayout()
        invalidate()
    }

    override fun onMeasure(widthSpec: Int, heightSpec: Int) {
        setMeasuredDimension(MeasureSpec.getSize(widthSpec), (rows.size * dp(ROW)).toInt())
    }

    override fun onDraw(canvas: Canvas) {
        if (rows.isEmpty()) return
        val wide = width.toFloat()
        val row = dp(ROW)
        val most = rows.maxOf { it.end - it.start }
        words.typeface = Typeface.DEFAULT_BOLD
        words.textSize = sp(14f)
        val times = rows.maxOf { words.measureText(Tracker.moment(it.start)) }
        words.textSize = sp(13f)
        val lengths = rows.maxOf { words.measureText(Tracker.span(it.end - it.start)) }
        val left = times + dp(12f)
        val room = wide - left - lengths - dp(10f)
        for ((n, leave) in rows.withIndex()) {
            val middle = n * row + row / 2
            words.textSize = sp(14f)
            words.color = context.ink(R.attr.c_text)
            words.textAlign = Paint.Align.LEFT
            canvas.drawText(Tracker.moment(leave.start), 0f, middle - (words.descent() + words.ascent()) / 2, words)
            paint.color = context.ink(R.attr.c_away_fill)
            val bar = max(dp(4f), (room * (leave.end - leave.start) / most).toFloat())
            box.set(left, middle - dp(4.5f), left + bar, middle + dp(4.5f))
            canvas.drawRoundRect(box, dp(3f), dp(3f), paint)
            words.textSize = sp(13f)
            words.color = context.ink(R.attr.c_away_ink)
            words.textAlign = Paint.Align.RIGHT
            canvas.drawText(Tracker.span(leave.end - leave.start), wide, middle - (words.descent() + words.ascent()) / 2, words)
        }
        words.textAlign = Paint.Align.LEFT
        words.typeface = Typeface.DEFAULT
    }

    companion object {
        const val MOST = 6                                  // rows at most: the longest
        const val ROW = 30f                                 // dp a row
    }
}
