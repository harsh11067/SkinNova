package com.skinnova.app

import com.skinnova.app.features.*
import com.skinnova.app.model.*
import kotlinx.serialization.json.*
import org.junit.Assert.*
import org.junit.Test
import java.io.File
import java.util.TimeZone

class FeatureV5Test {
    private val fx = SnJson.parseToJsonElement(javaClass.classLoader!!.getResource("features_cases.json")!!.readText()).jsonObject
    private val ans = QuestionnaireAnswers("arm", "1_4w", 1, 0, "no", false, false, false, false, "18_39")
    private fun res(tier: String = "LOW", top: String = "eczema_atopic", lk: String = "possible", leaves: List<CvScore> = emptyList(), cv: List<CvScore> = emptyList(), msgs: List<String> = emptyList()) =
        FinalResult(AnalysisOutput(listOf(Category(top, lk, "w")), Uncertainty("high"), "e", triage = Triage(tier, "")), cv, msgs, emptyList(), tier, Mode.basic, null, "p", "", answers = ans, leaves = leaves)

    @Test fun checkInsMatchPython() { for (c in fx["checkin"]!!.jsonArray.map { it.jsonObject }) { val (t, m) = CheckIns.rule(c["days"]!!.jsonPrimitive.int, c["answer"]!!.jsonPrimitive.content); val e = c["expected"]!!.jsonArray
        assertEquals(e[0].jsonPrimitive.content, t.name); assertEquals(e[1].jsonPrimitive.contentOrNull, m) }; assertTrue(runCatching { CheckIns.rule(3, "fine") }.isFailure) }
    @Test fun creamMatchesPython() { for (c in fx["cream"]!!.jsonArray.map { it.jsonObject }) { val o = CreamCheck.check(c["text"]!!.jsonPrimitive.content, c["fungal"]!!.jsonPrimitive.boolean, c["site"]!!.jsonPrimitive.content, c["age"]!!.jsonPrimitive.content); val e = c["expected"]!!.jsonObject
        assertEquals(c.toString(), e["status"]!!.jsonPrimitive.content, o.status.name); assertEquals(c.toString(), e["found"]!!.jsonArray.map { it.jsonPrimitive.content }, o.found); assertEquals(e["tier"]!!.jsonPrimitive.content, o.tier.name); assertEquals(e["reasons"]!!.jsonArray.map { it.jsonPrimitive.content }, o.reasons) } }

    @Test fun checkInsOnlyRaiseAndAreKept() {
        assertEquals("URGENT", CheckIns.apply(res("URGENT"), CheckIn(20, "better", 1)).finalTier)
        val r = CheckIns.apply(CheckIns.apply(res(), CheckIn(7, "same", 1)), CheckIn(14, "same", 2)); assertEquals("MODERATE", r.finalTier); assertEquals(listOf("rf_t4"), r.ruleMessages); assertEquals(2, r.checkIns.size)
        val b = SnJson.decodeFromString(FinalResult.serializer(), SnJson.encodeToString(FinalResult.serializer(), r.copy(doctorSays = "tinea"))); assertEquals(r.checkIns, b.checkIns); assertEquals("tinea", b.doctorSays)
    }
    @Test fun resultsSavedByOlderVersionsStillOpen() {
        val o = SnJson.encodeToJsonElement(FinalResult.serializer(), res()).jsonObject; val old = JsonObject(o - setOf("leaves", "checkIns", "doctorSays", "noPhoto")); val r = SnJson.decodeFromJsonElement(FinalResult.serializer(), old); assertTrue(r.leaves.isEmpty() && r.checkIns.isEmpty() && r.doctorSays == null && !r.noPhoto)
    }
    /** Swap early → full result: the user's checks survive and the level never falls, for every pair of levels. */
    @Test fun userWorkSurvivesTheSwapAndLevelNeverFalls() {
        for (a in Tier.entries) for (b in Tier.entries) for (m in listOf("rf_l1", "rf_l2", "rf_cream", "rf_t4")) {
            val n = Merge.keepUserWork(res(a.name, msgs = listOf(m, "rf_r1")).copy(doctorSays = "x", checkIns = listOf(CheckIn(7, "same", 1))), res(b.name, msgs = listOf("rf_r2"))); assertEquals(maxOf(a, b).name, n.finalTier); assertTrue(m in n.ruleMessages && "rf_r2" in n.ruleMessages && "rf_r1" !in n.ruleMessages); assertEquals("x", n.doctorSays); assertEquals(1, n.checkIns.size) }
        val p = res("LOW"); assertSame(p, Merge.keepUserWork(res("URGENT"), p))
    }
    @Test fun householdPlanOnlyWhenPlausible() {
        assertNull(Household.planFor(res())); assertNull(Household.planFor(res(top = "scabies", lk = "less_likely"))); assertEquals("scabies", Household.planFor(res(top = "scabies")))
        assertEquals("impetigo", Household.planFor(res(leaves = listOf(CvScore("impetigo", .4), CvScore("acne", .6))))); assertNull(Household.planFor(res(leaves = listOf(CvScore("impetigo", .19), CvScore("acne", .81)))))
    }
    @Test fun fungalPossible() { assertFalse(CreamCheck.fungalPossible(res())); assertTrue(CreamCheck.fungalPossible(res(cv = listOf(CvScore("tinea", .1))))); assertTrue(CreamCheck.fungalPossible(res(leaves = listOf(CvScore("tinea", .08), CvScore("candidiasis", .08))))) }
    @Test fun contentIsCompleteInBothLanguages() {
        for (f in listOf("household", "lessons")) { val o = SnJson.parseToJsonElement(File("src/main/assets/features/$f.json").readText()).jsonObject; assertTrue("DRAFT" in o["review"]!!.jsonPrimitive.content)
            fun walk(e: JsonElement) { when (e) { is JsonObject -> if ("en" in e) { assertTrue(e["en"]!!.jsonPrimitive.content.isNotBlank()); assertTrue(e["hi"]!!.jsonPrimitive.content.any { it in 'ऀ'..'ॿ' }); assertTrue(e["kn"]!!.jsonPrimitive.content.any { it.code in 0x0C80..0x0CFF })
                val num = Regex("[0-9]+"); for (l in listOf("hi", "kn")) assertEquals(e.toString(), num.findAll(e["en"]!!.jsonPrimitive.content).map { it.value }.toSortedSet().toList(), num.findAll(e[l]!!.jsonPrimitive.content).map { it.value }.toSortedSet().toList())
                } else e.values.forEach(::walk); is JsonArray -> e.forEach(::walk); else -> {} } }; walk(o) }
        val plans = SnJson.parseToJsonElement(File("src/main/assets/features/household.json").readText()).jsonObject["plans"]!!.jsonObject.keys
        for (k in listOf("scabies", "tinea", "other_fungal", "impetigo", "other_parasitic", "pediculosis", "molluscum", "warts")) assertTrue(k, Household.planFor(res(leaves = listOf(CvScore(k, .9)))) in plans)
        SnJson.parseToJsonElement(File("src/main/assets/features/lessons.json").readText()).jsonObject["lessons"]!!.jsonArray.forEach { val q = it.jsonObject["quiz"]!!.jsonObject; assertTrue(q["right"]!!.jsonPrimitive.int in q["a"]!!.jsonArray.indices) }
    }

    private val tz = TimeZone.getTimeZone("Asia/Kolkata")
    private fun at(s: String) = java.text.SimpleDateFormat("yyyy-MM-dd HH:mm", java.util.Locale.ROOT).apply { timeZone = tz }.parse(s)!!.time
    private fun p(c: String, w: String, top: String, tier: String = "LOW", ref: Boolean = false, reach: String = "unknown", v: String = "Hosur", lep: Boolean = false) = Patient(c, v, at(w), tier, top, emptyList(), ref, reach, lep)
    @Test fun tallyOfFiftyPatientsAddsUp() {
        val l = (1..50).map { p("HOS-%04d".format(it), if (it <= 30) "2026-11-30 09:00" else "2026-12-06 23:59", if (it % 5 == 0) "scabies" else if (it % 3 == 0) "tinea" else "acne", if (it % 10 == 0) "URGENT" else "LOW", it % 10 == 0, if (it == 50) "yes" else "unknown", if (it % 2 == 0) "Hosur" else "Anekal", it == 7) }
        val t = Register.tally(l, tz); assertEquals(50, t.sumOf { it.seen }); assertEquals(10, t.sumOf { it.scabies }); assertEquals(l.count { it.top == "tinea" }, t.sumOf { it.fungal }); assertEquals(5, t.sumOf { it.urgent }); assertEquals(5, t.sumOf { it.referred }); assertEquals(1, t.sumOf { it.reached }); assertEquals(1, t.sumOf { it.leprosySign })
        assertEquals(setOf("2026-W49"), t.map { it.week }.toSet()); val csv = Register.tallyCsv(l, tz); assertFalse("HOS-" in csv); assertEquals(t.size + 1, csv.trim().lines().size)
    }
    @Test fun weeksAreIsoWeeks() { for ((d, w) in listOf("2026-12-31 10:00" to "2026-W53", "2027-01-03 10:00" to "2026-W53", "2027-01-04 00:00" to "2027-W01", "2026-11-29 23:59" to "2026-W48", "2026-11-30 00:00" to "2026-W49")) assertEquals(d, w, Register.week(at(d), tz)) }
    @Test fun codesAreNotNamesAndCsvIsInert() {
        listOf("HOS-0001", "PT-12", "A1B").forEach { assertTrue(it, Register.validCode(it)) }; listOf("RAMESH", "Ramesh 1", "ab1", "", "A1", "X".repeat(17) + "1").forEach { assertFalse(it, Register.validCode(it)) }
        assertEquals("HOS-0008", Register.nextCode("Hosur", 7)); assertTrue(Register.validCode(Register.nextCode("होसूर", 0)))
        val csv = Register.tallyCsv(listOf(p("A1B", "2026-11-30 09:00", "acne", v = "=HYPERLINK(\"x\")"), p("A2B", "2026-11-30 09:00", "acne", v = "a,b\nc")), tz); assertFalse(csv.lines().any { it.split(",").getOrElse(1) { "" }.startsWith("=") }); assertTrue("\"a,b\nc\"" in csv)
    }
    @Test fun retention() { val d = 86_400_000L; assertFalse(PhotoRetention.expired(0, 400 * d, 0)); assertFalse(PhotoRetention.expired(0, 30 * d, 30)); assertTrue(PhotoRetention.expired(0, 30 * d + 1, 30)) }
    @Test fun answersOnlyResultIsNeverLow() { assertEquals(Tier.MODERATE, Tier.max(Tier.LOW, Tier.MODERATE)); val f = File("src/main/java/com/skinnova/app/ui/SessionViewModel.kt").readText(); assertTrue("Tier.max(rules.tier, com.skinnova.app.model.Tier.MODERATE)" in f.substringAfter("fun analyzeNoPhoto")) }

    // ---- case bundle: written here, read back by ml/tests/test_bundle_kotlin.py (the Python reader is the judge) ----
    private fun jpeg(exif: Boolean): ByteArray {
        val im = java.awt.image.BufferedImage(40, 30, java.awt.image.BufferedImage.TYPE_INT_RGB).apply { for (x in 0 until 40) for (y in 0 until 30) setRGB(x, y, 0x9A6E50 + x) }; val o = java.io.ByteArrayOutputStream(); javax.imageio.ImageIO.write(im, "jpg", o); val b = o.toByteArray()
        if (!exif) return b
        fun seg(m: Int, t: String): ByteArray { val d = t.toByteArray(); return byteArrayOf(0xFF.toByte(), m.toByte(), ((d.size + 2) shr 8).toByte(), (d.size + 2).toByte()) + d }
        return b.copyOfRange(0, 2) + seg(0xE1, "Exif\u0000\u0000GPS 12.97N 77.59E") + seg(0xFE, "taken by Ramesh") + seg(0xED, "Photoshop") + b.copyOfRange(2, b.size)
    }
    @Test fun bundlesForThePythonReader() {
        val d = File("build/bundle").apply { deleteRecursively(); mkdirs() }; val a = ans.copy(freeText = "I am Ramesh, 9876543210", safety = listOf("blisters")); val r = res("HIGH", leaves = listOf(CvScore("tinea", .61), CvScore("acne", .39))).copy(answers = a, rulesFired = listOf("R2"))
        File(d, "ok_care.zip").writeBytes(CaseBundleW(r, false, null)); File(d, "ok_train.zip").writeBytes(CaseBundleW(r.copy(doctorSays = "Tinea corporis"), true, "doctor")); File(d, "ok_nodoctor.zip").writeBytes(CaseBundleW(r.copy(doctorSays = "my guess"), true, null)); File(d, "ok_nophoto_classes.zip").writeBytes(CaseBundleW(r.copy(leaves = emptyList(), cvTop3 = emptyList()), false, null))
        val raw = String(CaseBundleW(r, true, null), Charsets.ISO_8859_1); val json = java.util.zip.ZipInputStream(CaseBundleW(r, true, null).inputStream()).let { it.nextEntry; String(it.readBytes()) }; assertFalse("Ramesh" in json || "98765" in json || "GPS" in raw)
    }
    private fun CaseBundleW(r: FinalResult, improve: Boolean, role: String?) = com.skinnova.app.share.CaseBundle.write(r, jpeg(true), "SN-ABCD2345", true, improve, 1_764_460_800_000L, role)
    @Test fun noBundleWithoutConsentOrWithABadPhoto() {
        val w = com.skinnova.app.share.CaseBundle; assertTrue(runCatching { w.write(res(), jpeg(false), "SN-1234", false, true, 0, null) }.isFailure); for (b in listOf(ByteArray(0), "not a jpeg at all".toByteArray(), jpeg(true).copyOf(30))) assertTrue(runCatching { w.write(res(), b, "SN-1234", true, false, 0, null) }.isFailure)
        assertTrue(runCatching { w.write(res(), jpeg(false), "Ramesh K", true, false, 0, null) }.isFailure); repeat(200) { assertTrue(Regex("^SN-[A-Z2-9]{8}$").matches(w.newCode())) }; assertArrayEquals(jpeg(false), w.strip(jpeg(true)))
    }
    @Test fun examplesAreOnlyRedistributableAndOwnToneFirst() {
        val c = SnJson.parseToJsonElement(File("src/main/assets/library/credits.json").readText()).jsonObject; var n = 0
        for (k in c["photos"]!!.jsonObject.keys) for (t in listOf("fitz_1_2", "fitz_3_4", "fitz_5_6", "unknown")) { val l = Examples.of(c, k, t); n += l.size; l.forEach { assertTrue(it.res, File("src/main/res/drawable-nodpi/${it.res}.webp").exists()) }; val own = l.map { it.tone == t }; assertEquals(own.sortedDescending(), own) }
        assertTrue(n > 0); val bad = JsonObject(mapOf("photos" to JsonObject(mapOf("x" to JsonArray(listOf(buildJsonObject { put("res", "a"); put("license", "CC BY-NC 4.0") }, buildJsonObject { put("res", "b") })))))); assertTrue(Examples.of(bad, "x", "unknown").isEmpty())
    }

    @Test fun bodyMapEveryRegionIsTappableAndNothingOverlaps() {
        val sites = Regex("\"([a-z]+)\" to R\\.string\\.site_").findAll(File("src/main/java/com/skinnova/app/ui/screens/Questions.kt").readText().substringAfter("private val SITES").substringBefore("private val LEVELS")).map { it.groupValues[1] }.toSet(); assertEquals(13, sites.size)
        for (v in listOf(BodyMap.FRONT, BodyMap.BACK)) { for (r in v) { assertTrue(r.site, r.site in sites); assertTrue(r.x >= 0 && r.y >= 0 && r.x + r.w <= 1.0001f && r.y + r.h <= 1.0001f)
                for (fx in listOf(.02f, .5f, .98f)) for (fy in listOf(.02f, .5f, .98f)) assertEquals("${r.site} $fx $fy", r.site, BodyMap.hit(v, r.x + r.w * fx, r.y + r.h * fy)) }
            for (i in v.indices) for (j in 0 until i) { val a = v[i]; val b = v[j]; assertFalse("${a.site} overlaps ${b.site}", a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h) }
            for ((x, y) in listOf(.0f to .0f, .99f to .02f, .02f to .9f, .98f to .95f, .5f to 1.3f)) assertNull("$x $y", BodyMap.hit(v, x, y)) }
        assertEquals(sites - setOf("nails", "other", "back"), BodyMap.FRONT.map { it.site }.toSet()); assertTrue(BodyMap.BACK.any { it.site == "back" }); assertTrue(BodyMap.BACK.none { it.site in setOf("chest", "abdomen", "face", "groin") })
    }
    @Test fun tapNearANarrowRegionStillCounts() { val n = BodyMap.FRONT.first { it.site == "neck" }; assertEquals("neck", BodyMap.hit(BodyMap.FRONT, n.x - .03f, n.y + n.h / 2)); assertNull(BodyMap.hit(BodyMap.FRONT, n.x - .12f, n.y + n.h / 2)) }
}
