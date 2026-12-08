package com.studyrhythm.app.ui

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.util.TypedValue
import android.view.View
import com.studyrhythm.app.R

/** A colour of the look chosen in 설정 (R.attr.c_...: attrs.xml, themes.xml), as this context's theme gives it. */
fun Context.ink(attr: Int): Int {
    val value = TypedValue()
    theme.resolveAttribute(attr, value, true)
    return value.data
}

/**
 * One of the looks as a small picture of itself (the PC program's settings window, options.swatch): its page, a card on
 * it, its mark, a line of its ink, what can be pressed. `look` is a context in that theme (a ContextThemeWrapper); the
 * one chosen has an edge in the present theme's mark colour.
 */
class Swatch(context: Context, private val look: Context, private val chosen: Boolean) : View(context) {
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val edge = context.ink(R.attr.c_brand)

    override fun onDraw(canvas: Canvas) {
        val d = resources.displayMetrics.density
        val w = width.toFloat()
        val h = height.toFloat()
        fun box(color: Int, l: Float, t: Float, r: Float, b: Float, line: Int? = null) {
            paint.style = Paint.Style.FILL
            paint.color = color
            canvas.drawRect(l, t, r, b, paint)
            if (line != null) {
                paint.style = Paint.Style.STROKE
                paint.strokeWidth = d
                paint.color = line
                canvas.drawRect(l + d / 2, t + d / 2, r - d / 2, b - d / 2, paint)
            }
        }
        if (chosen) box(edge, 0f, 0f, w, h)
        val m = 3 * d                                       // the page inside the edge
        box(look.ink(R.attr.c_bg), m, m, w - m, h - m, look.ink(R.attr.c_grid))
        val c = m + 7 * d                                   // the card on it
        box(look.ink(R.attr.c_panel), c, c, w - c, h - c, look.ink(R.attr.c_grid))
        val x = c + 6 * d
        val y = c + 6 * d
        val inner = w - c - 6 * d
        box(look.ink(R.attr.c_brand), x, y, x + 10 * d, y + 10 * d)
        box(look.ink(R.attr.c_text), x + 15 * d, y + 3.5f * d, inner, y + 6.5f * d)
        val y2 = h - c - 6 * d - 9 * d
        box(look.ink(R.attr.c_press), x, y2, x + (inner - x) * 0.55f, y2 + 9 * d, look.ink(R.attr.c_press_line))
        box(look.ink(R.attr.c_muted), x + (inner - x) * 0.65f, y2 + 3 * d, inner, y2 + 6 * d)
    }
}
