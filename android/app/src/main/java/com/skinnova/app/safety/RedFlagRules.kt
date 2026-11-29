package com.skinnova.app.safety

import com.skinnova.app.model.CvScore
import com.skinnova.app.model.Labels
import com.skinnova.app.model.QuestionnaireAnswers
import com.skinnova.app.model.Tier
import com.skinnova.app.model.TimelineRuleInput

/**
 * Deterministic rules R1–R8, T1–T3 (contracts §4). Pure functions; Python twin: ml/eval/redflags.py.
 * Both run tests/fixtures/redflag_cases.json. Messages are strings.xml keys (rf_r1 …), never LLM text.
 */
data class RuleResult(
    val tier: Tier = Tier.LOW,
    val fired: List<String> = emptyList(),
    val messages: List<String> = emptyList(),
    val forceUncertaintyHigh: Boolean = false,
) {
    fun raiseTo(t: Tier, rule: String, msgKey: String?): RuleResult = copy(
        tier = Tier.max(tier, t),
        fired = if (rule in fired) fired else fired + rule,
        messages = if (msgKey == null || msgKey in messages) messages else messages + msgKey,
    )
}

object RedFlagRules {
    private val LESION_CHANGES = setOf("growing", "changing_color", "changing_shape")
    private val LONG_DURATIONS = setOf("1_4w", "1_6m", "gt_6m")
    const val CLASS_FLOOR_P = 0.15
    const val SUSPICIOUS_P = 0.15

    fun top3(cv: List<CvScore>) = cv.sortedByDescending { it.p }.take(3)

    fun evaluate(
        a: QuestionnaireAnswers, cv: List<CvScore>, labels: Labels,
        qualityForced: Boolean = false, timeline: TimelineRuleInput? = null,
    ): RuleResult {
        var r = RuleResult()
        val t3 = top3(cv)
        if (a.feverOrUnwell && (a.pain >= 2 || a.changing == "spreading")) r = r.raiseTo(Tier.URGENT, "R1", "rf_r1")
        if (a.changing in LESION_CHANGES && t3.any { labels.byKey(it.key)?.lesionType == true }) r = r.raiseTo(Tier.HIGH, "R2", "rf_r2")
        if (a.bleedingOrCrusting && a.duration in LONG_DURATIONS) r = r.raiseTo(Tier.HIGH, "R3", "rf_r3")
        val sus = cv.firstOrNull { it.key == "suspicious_lesion" }?.p ?: 0.0
        if (sus >= SUSPICIOUS_P) r = r.raiseTo(Tier.HIGH, "R4", "rf_r4")
        if (a.ageBand == "lt_12") r = r.raiseTo(Tier.MODERATE, "R5", "rf_r5")
        if (a.bodySite in setOf("groin", "face") && a.pain >= 2) r = r.raiseTo(Tier.MODERATE, "R6", "rf_r6")
        if (a.othersAffected && a.itch >= 2) r = r.raiseTo(Tier.MODERATE, "R7", "rf_r7")
        if (qualityForced && "R8" !in r.fired) r = r.copy(forceUncertaintyHigh = true, fired = r.fired + "R8", messages = r.messages + "rf_r8")
        r = applySafety(r, a)
        if (timeline != null) r = applyTimeline(r, timeline)
        return r
    }

    /** v4 safety card (plan_v4 §B2): always-shown keys; answers are stored as the list of keys answered "yes". */
    val SAFETY_FIRST = listOf("blisters", "hives", "face_swelling", "breathing_trouble", "new_medicine_8w")

    /** Extra questions opened by a cue (SF2). Python twin: ml/eval/redflags.py safety_followups. */
    fun safetyFollowups(safety: Collection<String>?, fever: Boolean, ageBand: String?): List<String> {
        val s = safety?.toSet() ?: emptySet()
        return buildList {
            if ("blisters" in s || "new_medicine_8w" in s) add("sores_mucosa")
            if ("blisters" in s) add("near_eye")
            if (fever) { add("non_fading"); add("hot_red_spreading") }
            if (fever || "blisters" in s) { add("known_eczema"); add("clustered_sores") }
            if (fever && ageBand == "lt_12") add("infant_lt_3m")
        }
    }

    /** R9–R15. Answers whose question is not shown (any more) are ignored, so a stale tick can never fire a rule. */
    private fun applySafety(r0: RuleResult, a: QuestionnaireAnswers): RuleResult {
        val given = a.safety ?: return r0
        val shown = SAFETY_FIRST + safetyFollowups(given, a.feverOrUnwell, a.ageBand)
        val s = given.filter { it in shown }.toSet()
        var r = r0
        if (s.containsAll(listOf("blisters", "sores_mucosa", "new_medicine_8w"))) r = r.raiseTo(Tier.URGENT, "R9", "rf_r9")
        if (a.feverOrUnwell && "non_fading" in s) r = r.raiseTo(Tier.URGENT, "R10", "rf_r10")
        // trouble breathing alone is enough: never wait for hives
        if ("breathing_trouble" in s || s.containsAll(listOf("hives", "face_swelling"))) r = r.raiseTo(Tier.URGENT, "R11", "rf_r11")
        if (s.containsAll(listOf("blisters", "near_eye")) && a.pain >= 1) r = r.raiseTo(Tier.URGENT, "R12", "rf_r12")
        if (a.feverOrUnwell && "hot_red_spreading" in s && a.pain >= 1) r = r.raiseTo(Tier.URGENT, "R13", "rf_r13")
        if (a.feverOrUnwell && s.containsAll(listOf("known_eczema", "clustered_sores"))) r = r.raiseTo(Tier.URGENT, "R14", "rf_r14")
        if (a.feverOrUnwell && "infant_lt_3m" in s) r = r.raiseTo(Tier.URGENT, "R15", "rf_r15")
        return r
    }

    /** Leprosy sign check (plan_v4 §B3, WHO sign; refer-only, no image used). feeling: same | reduced | unsure. */
    fun leprosyCheck(patch: Boolean, feeling: String, nerve: Boolean): Pair<Tier, String?> = when {
        patch && feeling == "reduced" -> Tier.HIGH to "rf_l1"
        nerve || (patch && feeling == "unsure") -> Tier.MODERATE to "rf_l2"
        else -> Tier.LOW to null
    }

    /** T1–T3. confidence=low disables T1/T2 (contracts §8); T3 still allowed. */
    fun applyTimeline(r0: RuleResult, t: TimelineRuleInput): RuleResult {
        if (!t.alignOk) return r0
        var r = r0
        val confOk = t.confidence == "ok"
        val area = t.areaRatio
        val contrast = t.contrastDelta
        if (confOk && t.lesionType && t.coinInBoth && area != null && area >= 1.25) r = r.raiseTo(Tier.HIGH, "T1", "rf_t1")
        if (confOk && t.lesionType && contrast != null && contrast >= maxOf(5.0, 2 * t.noiseContrast)) r = r.raiseTo(Tier.HIGH, "T2", "rf_t2")
        if (!t.lesionType && area != null && area >= 1.5) r = r.raiseTo(Tier.MODERATE, "T3", "rf_t3")
        return r
    }
}

object TierResolver {
    /** tier_floor of any class in top-3 with calibrated p ≥ 0.15. */
    fun classFloor(cv: List<CvScore>, labels: Labels): Tier =
        RedFlagRules.top3(cv).filter { it.p >= RedFlagRules.CLASS_FLOOR_P }
            .mapNotNull { labels.byKey(it.key)?.let { c -> Tier.parse(c.tierFloor) } }
            .fold(Tier.LOW) { acc, t -> Tier.max(acc, t) }

    /** Monotone max: the LLM can raise but never lower. */
    fun resolve(llm: Tier?, rule: Tier, floor: Tier, timeline: Tier? = null): Tier = Tier.max(rule, floor, llm, timeline)
}
