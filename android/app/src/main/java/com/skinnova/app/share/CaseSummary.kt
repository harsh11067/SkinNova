package com.skinnova.app.share

import com.skinnova.app.model.FinalResult

/** Plain-text case summary for the QR code and SMS (no_dermatologist_route §6): readable by any phone, no photo, no name, no free text (people type names there). ASCII English so that every reader shows it. */
object CaseSummary {
    const val MAX_BYTES = 520
    private val W = mapOf("lt_1w" to "under 1 week", "1_4w" to "1-4 weeks", "1_6m" to "1-6 months", "gt_6m" to "over 6 months", "lt_12" to "under 12", "12_17" to "12-17", "18_39" to "18-39", "40_59" to "40-59", "60_plus" to "60+", "gte_60" to "60+",
        "new_medicine_8w" to "new medicine in last 8 weeks", "infant_lt_3m" to "infant under 3 months")
    private val RULES = mapOf("R1" to "possible infection with fever", "R2" to "changing spot", "R3" to "bleeding/crust that persists", "R4" to "suspicious spot (photo model)", "R5" to "child", "R6" to "painful face/groin", "R7" to "itch spreading in household", "R8" to "poor photo",
        "R9" to "blisters + sores + new medicine", "R10" to "non-fading rash + fever", "R11" to "hives with swelling or trouble breathing", "R12" to "painful blisters near the eye", "R13" to "hot red spreading area + fever", "R14" to "known eczema + clustered sores + fever", "R15" to "fever in infant under 3 months",
        "T1" to "spot grew", "T2" to "spot changed colour", "T3" to "area grew")
    fun ruleWords(k: String) = RULES[k] ?: k
    private fun words(k: String) = W[k] ?: k.replace('_', ' ')
    private fun rule(k: String) = RULES[k]?.let { "$it ($k)" } ?: k
    fun text(r: FinalResult): String {
        val a = r.answers
        val lines = listOf("SKINNOVA SUMMARY (not a diagnosis)", "Advice level: ${r.finalTier}", "Warning signs: " + (if (r.ruleMessages.isEmpty()) "none ticked" else (r.rulesFired.map(::rule) + r.ruleMessages.filter { it.startsWith("rf_l") }.map { if (it == "rf_l1") "LEPROSY SIGN" else "LEPROSY CHECK UNCLEAR" }).distinct().joinToString("; ")),
            "Photo model: " + r.cvTop3.take(3).joinToString("; ") { "${words(it.key)} ${Math.round(it.p * 100)}%" } + (if (r.qualityForced) " (POOR PHOTO)" else ""),
            "Site ${words(a.bodySite)}, for ${words(a.duration)}, itch ${a.itch}/3, pain ${a.pain}/3, change ${words(a.changing)}",
            "Bleeding/crust ${yn(a.bleedingOrCrusting)}, fever/unwell ${yn(a.feverOrUnwell)}, others affected ${yn(a.othersAffected)}, new product ${yn(a.newProductOrExposure)}, age ${words(a.ageBand)}")
        val s = a.safety; val t = (lines + (if (s == null) "Safety questions: not asked" else "Safety yes: " + (if (s.isEmpty()) "none" else s.joinToString(", ") { words(it) })) + "Model ${r.modelSha.ifEmpty { "image-only" }}").joinToString("\n")
        return if (t.toByteArray().size <= Qr.capacity(Qr.MAX_VERSION)) t else lines.joinToString("\n")      // the advice level and warning signs always fit
    }
    private fun yn(b: Boolean) = if (b) "yes" else "no"
}

/** Private mode: photos of these sites are never written to history (the text result still is). "chest" is included because it covers the breast. */
object Privacy { val PRIVATE_SITES = setOf("groin", "chest"); fun keepPhoto(site: String) = site !in PRIVATE_SITES }
