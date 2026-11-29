package com.skinnova.app.share

import com.skinnova.app.model.FinalResult

/** Plain-text case summary for the QR code and SMS (no_dermatologist_route §6): readable by any phone, no photo, no name, no free text (people type names there). ASCII English so that every reader shows it. */
object CaseSummary {
    const val MAX_BYTES = 520
    private fun words(k: String) = k.replace('_', ' ')
    fun text(r: FinalResult): String {
        val a = r.answers
        val lines = listOf("SKINNOVA SUMMARY (not a diagnosis)", "Advice level: ${r.finalTier}", "Warning signs: " + (if (r.ruleMessages.isEmpty()) "none ticked" else (r.rulesFired + r.ruleMessages.filter { it.startsWith("rf_l") }.map { if (it == "rf_l1") "LEPROSY-SIGN" else "LEPROSY-CHECK" }).distinct().joinToString(" ")),
            "Photo model: " + r.cvTop3.take(3).joinToString("; ") { "${words(it.key)} ${Math.round(it.p * 100)}%" } + (if (r.qualityForced) " (POOR PHOTO)" else ""),
            "Site ${words(a.bodySite)}, for ${words(a.duration)}, itch ${a.itch}/3, pain ${a.pain}/3, change ${words(a.changing)}",
            "Bleeding/crust ${yn(a.bleedingOrCrusting)}, fever/unwell ${yn(a.feverOrUnwell)}, others affected ${yn(a.othersAffected)}, new product ${yn(a.newProductOrExposure)}, age ${words(a.ageBand)}")
        val s = a.safety; val t = (lines + (if (s == null) "Safety questions: not asked" else "Safety yes: " + (if (s.isEmpty()) "none" else s.joinToString(" ") { words(it) })) + "Model ${r.modelSha.ifEmpty { "image-only" }}").joinToString("\n")
        return if (t.toByteArray().size <= Qr.capacity(Qr.MAX_VERSION)) t else lines.joinToString("\n")      // the advice level and warning signs always fit
    }
    private fun yn(b: Boolean) = if (b) "yes" else "no"
}

/** Private mode: photos of these sites are never written to history (the text result still is). "chest" is included because it covers the breast. */
object Privacy { val PRIVATE_SITES = setOf("groin", "chest"); fun keepPhoto(site: String) = site !in PRIVATE_SITES }
