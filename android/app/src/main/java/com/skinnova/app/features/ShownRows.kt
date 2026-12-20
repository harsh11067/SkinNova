package com.skinnova.app.features

import com.skinnova.app.ml.Fallback
import com.skinnova.app.model.Category
import com.skinnova.app.model.CvScore

/**
 * The rows of "Possible conditions" (owner 2026-12-20: "why does every analysis lead to Other"). The app key "other" folds 26 of the photo
 * model's 35 classes, so it led about half of all results. Where it stands, the photo model's own classes inside it that reach [pick] are
 * shown instead (at most two), by name, with the photo model's likelihood. A spread-out "other" (none reaches [pick]) stays as it is.
 * Display only: the advice level is set before this, by the rules and [com.skinnova.app.safety.TierResolver].
 */
object ShownRows {
    data class Row(val key: String, val likelihood: String, val why: String?, val p: Double, val leaf: Boolean)

    fun of(cats: List<Category>, cvTop3: List<CvScore>, leaves: List<CvScore>, old: Map<String, String>, pick: Double = 0.15, max: Int = 3): List<Row> {
        val p = cvTop3.associate { it.key to it.p }
        val known = leaves.isNotEmpty() && leaves.all { it.key in old }
        val folded = if (!known) emptyList() else leaves.filter { old[it.key] == "other" && it.p >= pick }.sortedByDescending { it.p }.take(2)
        val out = ArrayList<Row>()
        for (c in cats) {
            if (c.key == "other" && folded.isNotEmpty()) folded.forEach { l -> out += Row(l.key, Fallback.likelihood(out.size, l.p), null, l.p, true) }
            else out += Row(c.key, c.likelihood, c.why, p[c.key] ?: 0.0, false)
        }
        return out.distinctBy { it.key }.take(max)
    }

    /** "Other" still leads after naming: nothing specific stood out. */
    fun unplaced(rows: List<Row>) = rows.firstOrNull()?.key == "other"
}
