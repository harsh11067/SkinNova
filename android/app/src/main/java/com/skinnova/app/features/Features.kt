package com.skinnova.app.features

import com.skinnova.app.model.FinalResult
import com.skinnova.app.model.Tier
import kotlinx.serialization.Serializable

/** Check-ins (plan_v4 B7, rule T4). Twin of ml/eval/redflags.py checkin_rule; "better" never lowers anything. */
object CheckIns {
    val DAYS = listOf(7, 14)
    fun rule(days: Int, answer: String): Pair<Tier, String?> {
        require(answer in setOf("better", "same", "worse"))
        return if (answer == "worse" || (answer == "same" && days >= 14)) Tier.MODERATE to "rf_t4" else Tier.LOW to null
    }
    /** Stored result after a check-in: tier only rises, message added once. */
    fun apply(r: FinalResult, c: CheckIn): FinalResult {
        val (t, msg) = rule(c.days, c.answer)
        return r.copy(finalTier = Tier.max(Tier.parse(r.finalTier), t).name, ruleMessages = (r.ruleMessages + listOfNotNull(msg)).distinct(), checkIns = r.checkIns + c)
    }
}

@Serializable data class CheckIn(val days: Int, val answer: String, val at: Long)

/** Cream check (plan_v4 B4). Twin of ml/eval/redflags.py cream_check. Reads ingredient names only: never a brand, never "safe", never another medicine. */
object CreamCheck {
    enum class Status { steroid, none_found, unreadable }
    data class Out(val status: Status, val found: List<String>, val tier: Tier, val reasons: List<String>)

    val STEROIDS = linkedMapOf("clobetasol" to "very strong", "halobetasol" to "very strong", "ulobetasol" to "very strong", "betamethasone" to "strong", "beclomethasone" to "strong", "beclometasone" to "strong", "mometasone" to "strong", "fluticasone" to "strong",
        "triamcinolone" to "strong", "fluocinolone" to "strong", "fluocinonide" to "strong", "halcinonide" to "strong", "halometasone" to "strong", "diflucortolone" to "strong", "desoximetasone" to "strong", "desoxymetasone" to "strong", "methylprednisolone" to "strong",
        "prednicarbate" to "strong", "hydrocortisone" to "mild", "desonide" to "mild", "clobetasone" to "moderate", "alclometasone" to "mild", "fluocortolone" to "moderate", "dexamethasone" to "moderate", "prednisolone" to "mild", "budesonide" to "strong")

    private fun near(a: String, b: String): Boolean {
        if (a == b) return true
        if (minOf(a.length, b.length) < 8 || kotlin.math.abs(a.length - b.length) > 1) return false
        if (a.length == b.length) return a.indices.count { a[it] != b[it] } == 1
        val s = if (a.length < b.length) a else b; val l = if (a.length < b.length) b else a; var i = 0
        while (i < s.length && s[i] == l[i]) i++
        return s.substring(i) == l.substring(i + 1)
    }

    fun check(text: String, fungalPossible: Boolean, site: String, ageBand: String): Out {
        val words = Regex("[a-z]+").findAll(text.lowercase(java.util.Locale.ROOT)).map { it.value }.toList()
        val found = words.flatMap { w -> if (w in STEROIDS) listOf(w) else STEROIDS.keys.filter { near(w, it) } }.toSortedSet().toList()
        if (words.sumOf { it.length } < 4) return Out(Status.unreadable, emptyList(), Tier.LOW, emptyList())
        if (found.isEmpty()) return Out(Status.none_found, emptyList(), Tier.LOW, emptyList())
        val reasons = listOfNotNull("fungal".takeIf { fungalPossible }, "sensitive_site".takeIf { site == "face" || site == "groin" }, "child".takeIf { ageBand == "lt_12" })
        return Out(Status.steroid, found, if (reasons.isEmpty()) Tier.LOW else Tier.MODERATE, reasons)
    }

    /** A fungal condition is plausible on this result (photo model's own classes when present). */
    fun fungalPossible(r: FinalResult): Boolean {
        val fungal = setOf("tinea", "tinea_incognito", "other_fungal", "candidiasis", "pityriasis_versicolor", "onychomycosis")
        return r.cvTop3.any { it.key == "tinea" && it.p >= 0.10 } || r.leaves.filter { it.key in fungal }.sumOf { it.p } >= 0.15 || r.output.possibleCategories.any { it.key == "tinea" }
    }
}

/** Which contagious-condition plan fits a result (plan_v4 B6). Only when the photo model gives the condition ≥ 20 % or it is a listed category; null = no plan is shown. */
object Household {
    private val OF = mapOf("scabies" to "scabies", "tinea" to "tinea", "other_fungal" to "tinea", "tinea_incognito" to "tinea", "impetigo" to "impetigo", "other_parasitic" to "lice", "pediculosis" to "lice", "molluscum" to "molluscum", "warts" to "molluscum")
    fun planFor(r: FinalResult): String? = (r.leaves.filter { it.p >= 0.20 }.sortedByDescending { it.p }.map { it.key } + r.output.possibleCategories.filter { it.likelihood != "less_likely" }.map { it.key }).firstNotNullOfOrNull { OF[it] }
}

/** Health-worker mode (plan_v4 B9): codes instead of names; everything stays on the phone until the worker exports. */
@Serializable data class Patient(val code: String, val village: String, val at: Long, val tier: String, val top: String, val rules: List<String>, val referred: Boolean, val reached: String = "unknown", val leprosySign: Boolean = false)

object Register {
    private val CODE = Regex("^[A-Z0-9-]{3,16}$")
    /** A code must not look like a name: capital letters, digits and dashes, with at least one digit. */
    fun validCode(c: String) = CODE.matches(c) && c.any { it.isDigit() }
    fun nextCode(village: String, n: Int): String = (village.uppercase(java.util.Locale.ROOT).filter { it in 'A'..'Z' }.take(3).ifEmpty { "PT" }) + "-" + (n + 1).toString().padStart(4, '0')

    private val SCABIES = setOf("scabies"); private val FUNGAL = setOf("tinea", "other_fungal", "candidiasis", "pityriasis_versicolor", "onychomycosis")
    data class Tally(val week: String, val village: String, val seen: Int, val scabies: Int, val fungal: Int, val leprosySign: Int, val urgent: Int, val referred: Int, val reached: Int)

    /** ISO week (Monday start) in the phone's time zone: "2026-W49". */
    fun week(at: Long, tz: java.util.TimeZone): String {
        val c = java.util.Calendar.getInstance(tz).apply { firstDayOfWeek = java.util.Calendar.MONDAY; minimalDaysInFirstWeek = 4; timeInMillis = at }
        return "%04d-W%02d".format(java.util.Locale.ROOT, c.weekYear, c.get(java.util.Calendar.WEEK_OF_YEAR))
    }
    fun tally(p: List<Patient>, tz: java.util.TimeZone): List<Tally> = p.groupBy { week(it.at, tz) to it.village }.map { (k, v) ->
        Tally(k.first, k.second, v.size, v.count { it.top in SCABIES }, v.count { it.top in FUNGAL }, v.count { it.leprosySign }, v.count { it.tier == "URGENT" }, v.count { it.referred }, v.count { it.referred && it.reached == "yes" }) }
        .sortedWith(compareBy({ it.week }, { it.village }))

    private fun cell(s: String): String { val t = if (s.isNotEmpty() && s[0] in "=+-@\t\r") "'$s" else s; return if (t.any { it in ",\"\n\r" }) "\"" + t.replace("\"", "\"\"") + "\"" else t }      // no formula injection when the PHC opens it in a spreadsheet
    /** Weekly counts only: no codes, no photos. */
    fun tallyCsv(p: List<Patient>, tz: java.util.TimeZone): String = "week,village,seen,scabies,fungal,leprosy_sign,urgent,referred,reached_doctor\n" +
        tally(p, tz).joinToString("") { "${it.week},${cell(it.village)},${it.seen},${it.scabies},${it.fungal},${it.leprosySign},${it.urgent},${it.referred},${it.reached}\n" }
}

/** Low-storage mode: which saved photos may be deleted (never a tracked spot's, never when switched off). */
object PhotoRetention { fun expired(createdAt: Long, now: Long, keepDays: Int): Boolean = keepDays > 0 && now - createdAt > keepDays * 86_400_000L }

object Merge {
    private val KEEP = setOf("rf_l1", "rf_l2", "rf_cream", "rf_t4")
    fun keepUserWork(cur: FinalResult, next: FinalResult): FinalResult {
        val extra = cur.ruleMessages.filter { it in KEEP }
        if (extra.isEmpty() && cur.checkIns.isEmpty() && cur.doctorSays == null) return next
        return next.copy(ruleMessages = (next.ruleMessages + extra).distinct(), checkIns = cur.checkIns, doctorSays = cur.doctorSays, finalTier = if (extra.isEmpty()) next.finalTier else Tier.max(Tier.parse(next.finalTier), Tier.parse(cur.finalTier)).name)
    }
}
