package com.skinnova.app.ml

import com.skinnova.app.model.FinalResult
import com.skinnova.app.model.Tier

/** "Why this advice level": only what really set it. Never computes a level and never changes one. */
object WhyTier {
    const val RULES = "rules"; const val PHOTO = "photo"; const val AI = "ai"; const val LATER = "later"; const val NOTHING = "nothing"
    fun parts(rules: Tier, floor: Tier, llm: Tier?): Map<String, String> = buildMap { put(RULES, rules.name); put(PHOTO, floor.name); if (llm != null) put(AI, llm.name) }
    /** The parts that asked for exactly the level shown. LATER = something added afterwards (check-in, touch test, cream) raised it. Empty = unknown (older result): show nothing. */
    fun sources(r: FinalResult): List<String> {
        if (r.tierParts.isEmpty()) return emptyList()
        val t = Tier.parse(r.finalTier) ?: return emptyList(); val p = r.tierParts.mapNotNull { (k, v) -> Tier.parse(v)?.let { k to it } }
        if (p.any { it.second > t }) return emptyList()                              // would contradict the level on screen: say nothing rather than something false
        if (t == Tier.LOW) return listOf(NOTHING)
        return p.filter { it.second == t }.map { it.first }.ifEmpty { listOf(LATER) }
    }
}
