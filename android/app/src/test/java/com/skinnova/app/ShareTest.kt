package com.skinnova.app

import com.skinnova.app.model.*
import com.skinnova.app.share.CaseSummary
import com.skinnova.app.share.Privacy
import com.skinnova.app.share.Qr
import org.junit.Assert.*
import org.junit.Test
import java.io.File

class ShareTest {
    private val ans = QuestionnaireAnswers("groin", "1_4w", 2, 1, "spreading", false, true, false, false, "18_39", "fitz_5_6", "my name is Ramesh 9876543210", safety = listOf("blisters", "new_medicine_8w", "sores_mucosa"))
    private fun res(a: QuestionnaireAnswers = ans, rules: List<String> = listOf("R9", "R1"), msgs: List<String> = listOf("rf_r9", "rf_r1")) = FinalResult(
        AnalysisOutput(listOf(Category("tinea", "possible", "w")), Uncertainty("high"), "free text explanation", triage = Triage("URGENT", "")), listOf(CvScore("tinea", .61), CvScore("other", .2), CvScore("eczema_atopic", .1)),
        msgs, rules, "URGENT", Mode.basic, null, "p1", "abcdef123456", answers = a)

    @Test fun summaryHasTheEssentialsAndNothingPersonal() {
        val t = CaseSummary.text(res()); assertTrue("Advice level: URGENT" in t); assertTrue("R9" in t && "R1" in t); assertTrue("tinea 61%" in t); assertTrue("blisters" in t)
        assertFalse("Ramesh" in t || "98765" in t || "free text" in t); assertTrue(t.all { it.code < 128 }); assertTrue(t.toByteArray().size <= CaseSummary.MAX_BYTES)
        assertTrue("LEPROSY SIGN" in CaseSummary.text(res(msgs = listOf("rf_l1"), rules = emptyList())))
    }
    @Test fun longestSummaryFitsAndKeepsTheWarnings() {
        val t = CaseSummary.text(res(ans.copy(safety = List(60) { "a_very_long_safety_key_$it" }))); Qr.encode(t); assertTrue("Advice level: URGENT" in t && "R9" in t)
    }
    /** A doctor must never see a raw key: every answer option and every rule has words. */
    @Test fun noCodesWithoutWords() {
        val cat = File("src/main/java/com/skinnova/app/safety/RedFlagRules.kt").readText(); val ids = Regex("\"(R[0-9]+|T[1-3])\"").findAll(cat).map { it.groupValues[1] }.toSet(); assertTrue(ids.size >= 15)
        ids.forEach { val t = CaseSummary.text(res(rules = listOf(it), msgs = listOf("x"))); assertTrue(it, "($it)" in t) }
        val q = File("src/main/java/com/skinnova/app/ui/screens/Questions.kt").readText()
        val opts = Regex("Opt\\(\"([a-z0-9_]+)\", R\\.string\\.(dur|age)_").findAll(q).map { it.groupValues[1] }.toList(); assertEquals(9, opts.size)
        opts.forEach { k -> val t = CaseSummary.text(res(ans.copy(duration = k, ageBand = k))); assertFalse("$k is not in words", Regex("(for|age) (lt|gt|gte|[0-9]+ [0-9a-z]+)").containsMatchIn(t)) }
    }
    @Test fun tooLongIsRefusedNotCut() { Qr.encode("x".repeat(Qr.capacity(20))); assertTrue(runCatching { Qr.encode("x".repeat(Qr.capacity(20) + 1)) }.isFailure) }
    @Test fun privateSites() { assertFalse(Privacy.keepPhoto("groin")); assertFalse(Privacy.keepPhoto("chest")); assertTrue(Privacy.keepPhoto("arm")) }

    /** Symbols for the independent decoder (ml/tests/test_qr.py): every version 1–20 at full and at 1-byte-over-previous length, plus a real summary. */
    @Test fun dumpForPython() {
        val d = File("build/qr").apply { deleteRecursively(); mkdirs() }; val abc = "SKINNOVA advice: see a doctor today. itch 2/3; "
        val texts = (1..20).flatMap { v -> listOf(Qr.capacity(v), (if (v == 1) 0 else Qr.capacity(v - 1)) + 1).distinct().map { n -> "v%02d_%03d".format(v, n) to (1..n).joinToString("") { i -> abc[(i * 7 + v) % abc.length].toString() } } } + ("summary" to CaseSummary.text(res())) + ("hindi" to "डॉक्टर को दिखाएँ")
        texts.forEach { (n, t) -> val m = Qr.encode(t); File(d, "$n.txt").writeText(t); File(d, "$n.qr").writeText(m.joinToString("\n") { r -> r.joinToString("") { if (it) "1" else "0" } }) }
    }

    @Test fun growthWarningOnlyInTheOneSeriousSituation() {
        fun g(vararg x: Pair<String, Double>): List<CvScore> { return x.map { CvScore(it.first, it.second) } }
        val v = com.skinnova.app.ml.V4View
        val calm = ans.copy(changing = "no", bleedingOrCrusting = false); val mole = g("benign_lesion" to .9, "tinea" to .1); val rash = g("tinea" to .8, "acne" to .18, "benign_lesion" to .02)
        assertTrue(v.growthWarning(Tier.LOW, mole, emptyList(), calm)); assertTrue(v.growthWarning(Tier.MODERATE, g("other" to .9), g("other_growths" to .6, "tinea" to .4), calm))
        assertFalse(v.growthWarning(Tier.HIGH, mole, emptyList(), calm)); assertFalse(v.growthWarning(Tier.URGENT, mole, emptyList(), calm))      // the red banner already says it
        assertFalse(v.growthWarning(Tier.LOW, rash, rash, calm)); assertFalse(v.growthWarning(Tier.LOW, rash, rash, calm.copy(changing = "growing")))          // a rash never gets a cancer warning
        val half = g("tinea" to .6, "benign_lesion" to .2, "acne" to .2); assertFalse(v.growthWarning(Tier.LOW, half, emptyList(), calm))
        assertTrue(v.growthWarning(Tier.LOW, half, emptyList(), calm.copy(changing = "growing"))); assertTrue(v.growthWarning(Tier.LOW, half, emptyList(), calm.copy(bleedingOrCrusting = true))); assertFalse(v.growthWarning(Tier.LOW, emptyList(), emptyList(), calm))
    }
}
