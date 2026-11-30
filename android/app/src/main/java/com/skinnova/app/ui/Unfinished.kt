package com.skinnova.app.ui

/** An interrupted check can be continued from Home. Held in memory only: nothing half-answered is ever written to disk, and it is gone when the app is closed or after [MAX_AGE_MS]. */
object Unfinished {
    const val MAX_AGE_MS = 2 * 60 * 60 * 1000L
    /** Answers the user really gave: age and skin tone may come from the profile, so they do not count. */
    fun started(d: Draft) = listOf(d.bodySite, d.duration, d.itch, d.pain, d.changing, d.bleeding, d.fever, d.others, d.product, d.safety).any { it != null }
    fun canContinue(d: Draft, hasSubject: Boolean, hasResult: Boolean, running: Boolean, startedAt: Long, now: Long) = started(d) && hasSubject && !hasResult && !running && now - startedAt in 0..MAX_AGE_MS
    /** First question without an answer; optional ones are skipped; everything answered -> the last card (its button starts the analysis, never by itself). */
    fun firstOpen(answered: List<Boolean>, optional: List<Boolean>): Int = answered.indices.firstOrNull { !answered[it] && !optional[it] } ?: answered.lastIndex
}
