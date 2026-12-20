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

    /** Mole / spot check: the weighted 7-point checklist of NICE NG12 (1.7.2; major signs 2 points: grown, uneven or changed shape,
     *  several or changed colours; minor 1 point: 7 mm or wider, red or swollen around it, oozing or crusting, feels different).
     *  3 points or more → HIGH (NICE: suspected-cancer referral). A new dark line in a nail or a growing dark spot on a palm or sole
     *  (acral melanoma, the most common melanoma on darker skin) → HIGH. A sore that has not healed for 4 weeks (NICE NG12 1.7.4–1.7.6,
     *  squamous / basal cell) → HIGH. 1–2 points → MODERATE. Python twin: redflags.mole_check; cases: tests/fixtures/sign_check_cases.json. */
    val MOLE_MAJOR = setOf("size", "shape", "colour"); val MOLE_MINOR = setOf("d7", "inflamed", "oozing", "sensation")
    fun moleScore(ticks: Set<String>): Int = ticks.count { it in MOLE_MAJOR } * 2 + ticks.count { it in MOLE_MINOR }
    fun moleCheck(ticks: Set<String>, acral: Boolean, notHealing: Boolean): Pair<Tier, String?> {
        require(ticks.all { it in MOLE_MAJOR || it in MOLE_MINOR }) { "unknown sign in $ticks" }
        val score = moleScore(ticks)
        return when {
            score >= 3 -> Tier.HIGH to "rf_m1"
            acral -> Tier.HIGH to "rf_m2"
            notHealing -> Tier.HIGH to "rf_m3"
            score >= 1 -> Tier.MODERATE to "rf_m4"
            else -> Tier.LOW to null
        }
    }

    /** Glass (tumbler) test: spots that stay visible under a pressed glass, with fever or feeling very unwell → URGENT (the R10 message);
     *  without → HIGH (unexplained non-fading spots need a blood test within 2 days, NICE NG12 1.10.1). */
    fun glassCheck(notFading: Boolean, unwell: Boolean): Pair<Tier, String?> = when {
        notFading && unwell -> Tier.URGENT to "rf_r10"
        notFading -> Tier.HIGH to "rf_g1"
        else -> Tier.LOW to null
    }

    /** Severe medicine reaction: sores in the mouth, eyes or genitals, or blisters / skin peeling off → URGENT (the R9 message). */
    fun reactionCheck(mucosa: Boolean, peeling: Boolean): Pair<Tier, String?> = if (mucosa || peeling) Tier.URGENT to "rf_r9" else Tier.LOW to null

    /** Which early-warning checks a photo calls for, most urgent first: conditions with floor HIGH that the photo cannot rule out
     *  (p ≥ [LeafFloors.guard], as the leaf floor's guard) and growths or granulomatous disease the photo shows (p ≥ [LeafFloors.p]). */
    fun signsWanted(leaves: List<CvScore>, f: LeafFloors = LeafFloors.NONE): List<String> {
        val p = leaves.associate { it.key to it.p }; fun at(k: String) = p[k] ?: 0.0
        return buildList {
            if (at("drug_eruption") >= f.guard || at("bullous") >= f.guard) add("reaction")
            if (at("vasculitis_purpura") >= f.guard) add("glass")
            if (at("suspicious_lesion") >= f.guard || at("benign_lesion") >= f.p || at("other_growths") >= f.p) add("mole")
            if (at("granulomatous") >= f.p) add("leprosy")
        }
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

/** assets/safety/leaf_floors.json (ml/eval/leaf_floors.py): each photo-model class, the app key it folds into, and its own floor. */
@kotlinx.serialization.Serializable
data class LeafFloors(val p: Double, val guard: Double, val old: Map<String, String>, val floor: Map<String, String>) {
    companion object { val NONE = LeafFloors(RedFlagRules.CLASS_FLOOR_P, 0.03, emptyMap(), emptyMap()) }
}

object TierResolver {
    /**
     * tier_floor of any class in top-3 with calibrated p ≥ 0.15. With the photo model's own classes ([leaves]) the folded key "other"
     * adds the floors of its classes that reach p ≥ 0.15 instead of its own MODERATE; MODERATE stays when none does, the classes are
     * unknown, or a serious class (floor HIGH) has p ≥ 0.03. Every other key is unchanged. Twin of ml/eval/redflags.py class_floor (tests/fixtures/leaf_floor_cases.json).
     */
    fun classFloor(cv: List<CvScore>, labels: Labels, leaves: List<CvScore> = emptyList(), floors: LeafFloors = LeafFloors.NONE): Tier =
        RedFlagRules.top3(cv).filter { it.p >= RedFlagRules.CLASS_FLOOR_P }
            .mapNotNull { s -> labels.byKey(s.key)?.let { c -> Tier.parse(c.tierFloor)?.let { f -> if (s.key == "other") otherFloor(leaves, floors, f) else f } } }
            .fold(Tier.LOW) { acc, t -> Tier.max(acc, t) }

    fun otherFloor(leaves: List<CvScore>, floors: LeafFloors, default: Tier): Tier {
        if (leaves.isEmpty() || floors.floor.isEmpty() || leaves.any { it.key !in floors.floor }) return default
        val own = leaves.filter { floors.old[it.key] == "other" && it.p >= floors.p }.mapNotNull { Tier.parse(floors.floor.getValue(it.key)) }
        if (own.isEmpty()) return default
        val out = own.fold(Tier.LOW) { a, t -> Tier.max(a, t) }
        val serious = leaves.any { floors.floor[it.key] == "HIGH" && it.p >= floors.guard }   // never lower while a serious class is plausible
        return if (serious && out < default) default else out
    }

    /** The condition that set [classFloor] (a photo-model class when "other" was read class by class), for "Why this advice level"; null when LOW. */
    fun floorKey(cv: List<CvScore>, labels: Labels, leaves: List<CvScore> = emptyList(), floors: LeafFloors = LeafFloors.NONE): String? {
        val floor = classFloor(cv, labels, leaves, floors); if (floor == Tier.LOW) return null
        val known = leaves.isNotEmpty() && floors.floor.isNotEmpty() && leaves.all { it.key in floors.floor }
        val cands = RedFlagRules.top3(cv).filter { it.p >= RedFlagRules.CLASS_FLOOR_P }.mapNotNull { s ->
            val f = labels.byKey(s.key)?.let { Tier.parse(it.tierFloor) } ?: return@mapNotNull null
            if (s.key != "other") return@mapNotNull Triple(s.key, f, s.p)
            val of = otherFloor(leaves, floors, f)
            val leaf = if (!known) null else leaves.filter { floors.old[it.key] == "other" && it.p >= floors.p && Tier.parse(floors.floor.getValue(it.key)) == of }.maxByOrNull { it.p }
            Triple(leaf?.key ?: "other", of, leaf?.p ?: s.p)
        }
        return cands.filter { it.second == floor }.maxByOrNull { it.third }?.first
    }

    /**
     * The language model's tier, except a MODERATE that only repeats the folded "other" key's old floor (it was trained on that view):
     * dropped when the class-by-class floor is lower and none of its own categories has a floor of MODERATE or more. HIGH and URGENT
     * always stand, and it still can never lower anything. Twin of redflags.llm_tier.
     */
    fun llmTier(tier: Tier?, llmKeys: List<String>, cv: List<CvScore>, labels: Labels, leaves: List<CvScore>, floors: LeafFloors): Tier? {
        if (tier != Tier.MODERATE || leaves.isEmpty() || floors.floor.isEmpty()) return tier
        if (classFloor(cv, labels) != Tier.MODERATE || classFloor(cv, labels, leaves, floors) >= Tier.MODERATE) return tier
        if (llmKeys.any { k -> k != "other" && (labels.byKey(k)?.let { Tier.parse(it.tierFloor) } ?: Tier.LOW) >= Tier.MODERATE }) return tier
        return null
    }

    /** Monotone max: the LLM can raise but never lower. */
    fun resolve(llm: Tier?, rule: Tier, floor: Tier, timeline: Tier? = null): Tier = Tier.max(rule, floor, llm, timeline)
}
