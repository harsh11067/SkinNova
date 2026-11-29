package com.skinnova.app.ml

import com.skinnova.app.model.CvScore

/**
 * One model, two views (rule ND-h17, docs/rules.md): the v4 model answers in 35 leaves, while the emergency rules, class floor and LLM prompt keep reading the old keys.
 * Twin of ml/common/v4_view.py; both run tests/fixtures/v4_view_cases.json.
 */
object V4View {
    fun checkMap(old: Map<String, String>, classes: List<String>, oldKeys: List<String>) {
        require(classes.all { it in old } && old.values.all { it in oldKeys }) { "map incomplete" }
        require(classes.filter { old[it] == "suspicious_lesion" } == listOf("suspicious_lesion")) { "only the suspicious leaf may feed suspicious_lesion" }
    }

    fun oldScores(leaf: Map<String, Double>, old: Map<String, String>, oldKeys: List<String>): List<CvScore> {
        require(leaf.isNotEmpty() && leaf.values.all { it.isFinite() && it >= 0 } && Math.abs(leaf.values.sum() - 1) <= 1e-2) { "leaf probabilities must be finite, non-negative and sum to 1" }
        val s = LinkedHashMap<String, Double>().apply { oldKeys.forEach { put(it, 0.0) } }
        leaf.forEach { (k, p) -> val o = old.getValue(k); s[o] = s.getValue(o) + p }      // an unmapped leaf throws: never silently dropped
        return s.map { (k, p) -> CvScore(k, p) }
    }

    fun softmax(logits: DoubleArray, temperature: Double): DoubleArray {
        val m = logits.max(); val e = DoubleArray(logits.size) { Math.exp((logits[it] - m) / temperature) }; val t = e.sum(); return DoubleArray(e.size) { e[it] / t }
    }

    enum class Kind { LEAF, GROUP, UNSURE }
    /** Selective answer (rule V5-sel, twin of scorecard.modes): the photo alone supports a condition, a family of conditions, or neither. Never changes the tier. */
    data class Answer(val kind: Kind, val keys: List<String>)

    fun decide(leaves: List<CvScore>, groups: Map<String, String>, tLeaf: Double?, tGroup: Double?): Answer {
        if (leaves.isEmpty()) return Answer(Kind.UNSURE, emptyList())
        val top = leaves.sortedByDescending { it.p }
        if (tLeaf != null && top.first().p >= tLeaf) return Answer(Kind.LEAF, top.take(3).map { it.key })
        val g = LinkedHashMap<String, Double>(); leaves.forEach { val k = groups.getValue(it.key); g[k] = (g[k] ?: 0.0) + it.p }
        val best = g.maxByOrNull { it.value }!!
        return if (tGroup != null && best.value >= tGroup) Answer(Kind.GROUP, listOf(best.key)) else Answer(Kind.UNSURE, emptyList())
    }

    private val GROWTH = setOf("benign_lesion", "suspicious_lesion", "other_growths")
    private val CHANGES = setOf("growing", "changing_color", "changing_shape")

    /** Shown only in one serious situation (Harsh, 2026-11-30: no warnings everywhere): the app would otherwise reassure (LOW or MODERATE, so no red banner about the spot)
     *  although a growth leads the photo model's answer, or is plausible (≥ 15 %) and the answers say it changes or bleeds. External biopsy test: reports/v5/ddi_v4b0.json. */
    fun growthWarning(tier: com.skinnova.app.model.Tier, old: List<CvScore>, leaves: List<CvScore>, a: com.skinnova.app.model.QuestionnaireAnswers): Boolean {
        if (tier >= com.skinnova.app.model.Tier.HIGH) return false
        val lists = listOf(old, leaves).filter { it.isNotEmpty() }
        val leads = lists.any { it.maxByOrNull { s -> s.p }!!.key in GROWTH }
        val plausible = lists.any { l -> l.any { it.key in GROWTH && it.p >= 0.15 } }
        return leads || (plausible && (a.changing in CHANGES || a.bleedingOrCrusting))
    }
}
