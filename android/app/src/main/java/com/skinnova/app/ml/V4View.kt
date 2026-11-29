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
}
