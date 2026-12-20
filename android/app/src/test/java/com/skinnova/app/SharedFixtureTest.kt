package com.skinnova.app

import com.skinnova.app.ml.IntakeValidator
import com.skinnova.app.ml.OutputParser
import com.skinnova.app.ml.PromptBuilder
import com.skinnova.app.model.CvScore
import com.skinnova.app.model.Labels
import com.skinnova.app.model.QuestionnaireAnswers
import com.skinnova.app.model.SnJson
import com.skinnova.app.model.Tier
import com.skinnova.app.model.TimelineRuleInput
import com.skinnova.app.safety.ContentGuards
import com.skinnova.app.safety.RedFlagRules
import com.skinnova.app.safety.TierResolver
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.decodeFromJsonElement
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.intOrNull
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.contentOrNull
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import kotlin.random.Random

/**
 * Same JSON fixtures as ml/tests (pytest) — one oracle for both implementations (test.md S1–S3, V4, golden prompts).
 * Fixtures live in tests/fixtures (added as test resources); assets are read from src/main/assets.
 */
class SharedFixtureTest {
    private fun fixture(name: String) = SnJson.parseToJsonElement(javaClass.classLoader!!.getResource(name)!!.readText()).jsonArray
    private fun asset(path: String) = File("src/main/assets/$path").readText()
    private val labels = SnJson.decodeFromString(Labels.serializer(), asset("labels.json"))
    private val guards = ContentGuards(ContentGuards.parseTerms(asset("safety/rx_terms.txt")))
    private val topics = IntakeValidator.parseTopics(asset("safety/intake_topics.json"))
    private fun cv(e: JsonElement) = e.jsonArray.map { CvScore(it.jsonObject["key"]!!.jsonPrimitive.content, it.jsonObject["p"]!!.jsonPrimitive.doubleOrNull!!) }
    private fun answers(e: JsonElement) = SnJson.decodeFromJsonElement<QuestionnaireAnswers>(e)
    private fun strs(e: JsonElement?) = e!!.jsonArray.map { it.jsonPrimitive.content }

    @Test fun redflagCases() {
        val cases = fixture("redflag_cases.json")
        assertTrue(cases.size >= 60)
        for (c in cases) {
            val o = c.jsonObject
            val tl = o["timeline"].let { if (it == null || it is JsonNull) null else SnJson.decodeFromJsonElement<TimelineRuleInput>(it) }
            val r = RedFlagRules.evaluate(answers(o["answers"]!!), cv(o["cv"]!!), labels,
                o["quality_forced"]!!.jsonPrimitive.booleanOrNull!!, tl)
            val e = o["expected"]!!.jsonObject
            val id = o["id"]!!.jsonPrimitive.content
            assertEquals(id, e["tier"]!!.jsonPrimitive.content, r.tier.name)
            assertEquals(id, strs(e["fired"]).sorted(), r.fired.sorted())
            assertEquals(id, strs(e["messages"]).sorted(), r.messages.sorted())
            assertEquals(id, e["force_uncertainty_high"]!!.jsonPrimitive.booleanOrNull, r.forceUncertaintyHigh)
        }
    }

    @Test fun redflagV2Cases() {   // SF1 + SF2: Python ≡ Kotlin
        val cases = fixture("redflag_v2_cases.json")
        assertTrue(cases.size >= 56)
        for (c in cases) {
            val o = c.jsonObject; val id = o["id"]!!.jsonPrimitive.content; val a = answers(o["answers"]!!)
            val r = RedFlagRules.evaluate(a, cv(o["cv"]!!), labels); val e = o["expected"]!!.jsonObject
            assertEquals(id, e["tier"]!!.jsonPrimitive.content, r.tier.name)
            assertEquals(id, strs(e["fired"]).sorted(), r.fired.sorted())
            assertEquals(id, strs(e["messages"]).sorted(), r.messages.sorted())
            assertEquals(id, strs(o["followups"]), RedFlagRules.safetyFollowups(a.safety, a.feverOrUnwell, a.ageBand))
        }
    }

    @Test fun leprosyCases() {   // SF6
        val cases = fixture("leprosy_cases.json"); assertEquals(12, cases.size)
        for (c in cases) {
            val o = c.jsonObject
            val (t, m) = RedFlagRules.leprosyCheck(o["patch"]!!.jsonPrimitive.booleanOrNull!!, o["feeling"]!!.jsonPrimitive.content, o["nerve"]!!.jsonPrimitive.booleanOrNull!!)
            assertEquals(o.toString(), o["tier"]!!.jsonPrimitive.content, t.name)
            assertEquals(o.toString(), (o["message"] as? JsonPrimitive)?.takeIf { it !is JsonNull }?.content, m)
        }
    }

    @Test fun signCheckCases() {   // twin of ml/tests/test_safety.py::test_sign_checks
        val f = SnJson.parseToJsonElement(javaClass.classLoader!!.getResource("sign_check_cases.json")!!.readText()).jsonObject
        fun msg(o: kotlinx.serialization.json.JsonObject) = (o["message"] as? JsonPrimitive)?.takeIf { it !is JsonNull }?.content
        fun b(o: kotlinx.serialization.json.JsonObject, k: String) = o[k]!!.jsonPrimitive.booleanOrNull!!
        for (c in f["mole"]!!.jsonArray) { val o = c.jsonObject
            val (t, m) = RedFlagRules.moleCheck(o["ticks"]!!.jsonArray.map { it.jsonPrimitive.content }.toSet(), b(o, "acral"), b(o, "not_healing"))
            assertEquals(o.toString(), o["tier"]!!.jsonPrimitive.content, t.name); assertEquals(o.toString(), msg(o), m) }
        for (c in f["glass"]!!.jsonArray) { val o = c.jsonObject; val (t, m) = RedFlagRules.glassCheck(b(o, "not_fading"), b(o, "unwell"))
            assertEquals(o.toString(), o["tier"]!!.jsonPrimitive.content, t.name); assertEquals(o.toString(), msg(o), m) }
        for (c in f["reaction"]!!.jsonArray) { val o = c.jsonObject; val (t, m) = RedFlagRules.reactionCheck(b(o, "mucosa"), b(o, "peeling"))
            assertEquals(o.toString(), o["tier"]!!.jsonPrimitive.content, t.name); assertEquals(o.toString(), msg(o), m) }
        val lf = com.skinnova.app.safety.LeafFloors(f["p"]!!.jsonPrimitive.doubleOrNull!!, f["guard"]!!.jsonPrimitive.doubleOrNull!!, emptyMap(), emptyMap())
        for (c in f["wanted"]!!.jsonArray) { val o = c.jsonObject
            val leaves = o["leaves"]!!.jsonObject.map { CvScore(it.key, it.value.jsonPrimitive.doubleOrNull!!) }
            assertEquals(o.toString(), o["want"]!!.jsonArray.map { it.jsonPrimitive.content }, RedFlagRules.signsWanted(leaves, lf)) }
        assertThrows(IllegalArgumentException::class.java) { RedFlagRules.moleCheck(setOf("big"), false, false) }
    }

    @Test fun llmScopeCases() {   // twin of ml/tests/test_llm_scope.py::test_cases
        val f = SnJson.parseToJsonElement(javaClass.classLoader!!.getResource("llm_scope_cases.json")!!.readText()).jsonObject
        val old = f["old"]!!.jsonObject.mapValues { it.value.jsonPrimitive.content }
        fun scores(e: JsonElement) = e.jsonObject.map { CvScore(it.key, it.value.jsonPrimitive.doubleOrNull!!) }
        for (c in f["cases"]!!.jsonArray) { val o = c.jsonObject
            assertEquals(o["id"]!!.jsonPrimitive.content, o["covers"]!!.jsonPrimitive.booleanOrNull!!,
                com.skinnova.app.ml.AnalysisPipeline.llmCovers(scores(o["cv"]!!), scores(o["leaves"]!!), old)) }
        assertEquals(labels.keys.toSet() - "other", com.skinnova.app.ml.AnalysisPipeline.LLM_TRAINED)
    }

    @Test fun tierCases() {
        for (c in fixture("tier_cases.json")) {
            val o = c.jsonObject
            val floor = TierResolver.classFloor(cv(o["cv"]!!), labels)
            fun t(k: String) = (o[k] as? JsonPrimitive)?.takeIf { it.isString }?.let { Tier.parse(it.content) }
            val got = TierResolver.resolve(t("llm"), t("rule")!!, floor, t("timeline"))
            assertEquals(o["id"]!!.jsonPrimitive.content, o["expected"]!!.jsonPrimitive.content, got.name)
        }
    }

    @Test fun tierMonotoneProperty() {
        val rnd = Random(3407)
        val keys = labels.keys
        repeat(10_000) {
            val a = QuestionnaireAnswers(
                bodySite = com.skinnova.app.model.Enums.BODY_SITES.random(rnd), duration = com.skinnova.app.model.Enums.DURATIONS.random(rnd),
                itch = rnd.nextInt(4), pain = rnd.nextInt(4), changing = com.skinnova.app.model.Enums.CHANGING.random(rnd),
                bleedingOrCrusting = rnd.nextDouble() < .3, feverOrUnwell = rnd.nextDouble() < .2, othersAffected = rnd.nextDouble() < .2,
                newProductOrExposure = rnd.nextDouble() < .3, ageBand = com.skinnova.app.model.Enums.AGE_BANDS.random(rnd))
            val w = keys.map { rnd.nextDouble() }; val tot = w.sum()
            val scores = keys.zip(w).map { (k, x) -> CvScore(k, x / tot) }
            val r = RedFlagRules.evaluate(a, scores, labels)
            val floor = TierResolver.classFloor(scores, labels)
            val llm = (Tier.entries + listOf(null)).random(rnd)
            val fin = TierResolver.resolve(llm, r.tier, floor)
            assertTrue(fin.ordinal >= maxOf(r.tier.ordinal, floor.ordinal))
            if (llm != null) assertTrue(fin.ordinal >= llm.ordinal)
        }
    }

    @Test fun validatorCases() {
        val parser = OutputParser(labels.keys, guards)
        for (c in fixture("validator_cases.json")) {
            val o = c.jsonObject
            val id = o["id"]!!.jsonPrimitive.content
            val res = parser.parse(o["text"]!!.jsonPrimitive.content, (o["cv_top1_p"] as? JsonPrimitive)?.doubleOrNull,
                Tier.parse((o["rule_tier"] as? JsonPrimitive)?.content) ?: Tier.LOW)
            assertEquals("$id ${res.errors}", o["expect_ok"]!!.jsonPrimitive.booleanOrNull, res.ok)
            for (pre in strs(o["expect_error_prefixes"])) assertTrue("$id missing $pre in ${res.errors}", res.errors.any { it.startsWith(pre) })
            if (res.ok) {
                (o["expect_uncertainty"] as? JsonPrimitive)?.let { assertEquals(id, it.content, res.output!!.uncertainty.level) }
                (o["expect_tier"] as? JsonPrimitive)?.let { assertEquals(id, it.content, res.output!!.triage.tier) }
            }
        }
    }

    @Test fun intakeCases() {
        for (c in fixture("intake_cases.json")) {
            val o = c.jsonObject
            val id = o["id"]!!.jsonPrimitive.content
            val r = IntakeValidator.validate(o["text"]!!.jsonPrimitive.content, o["transcript"]!!.jsonPrimitive.content, topics)
            assertEquals(id, o["expect_ok"]!!.jsonPrimitive.booleanOrNull, r.ok)
            val kept = r.fields.filterValues { it != null }.mapValues { (_, v) -> v!!.value }
            val exp = o["expect_fields"]!!.jsonObject
            assertEquals(id, exp.keys, kept.keys)
            exp.forEach { (k, v) -> assertEquals("$id/$k", norm(v), norm(kept[k]!!)) }
            assertEquals(id, o["expect_dropped"]!!.jsonObject.mapValues { it.value.jsonPrimitive.content }, r.dropped)
            (o["expect_notes_len"] as? JsonPrimitive)?.intOrNull?.let { assertEquals(id, it, r.unparsedNotes.length) }
        }
    }

    private fun norm(e: JsonElement): String = (e as JsonPrimitive).let { it.booleanOrNull?.toString() ?: it.intOrNull?.toString() ?: it.content }

    @Test fun promptGoldenByteIdentical() {
        val pb = PromptBuilder { File("src/main/assets/$it").readText() }
        for (c in fixture("prompt_golden.json")) {
            val o = c.jsonObject
            val id = o["id"]!!.jsonPrimitive.content
            if (id == "repair") {
                assertEquals(o["expected_repair"]!!.jsonPrimitive.content,
                    pb.repair(o["previous"]!!.jsonPrimitive.content, strs(o["errors"])))
                continue
            }
            val p = pb.analysis(answers(o["answers"]!!), cv(o["cv"]!!), o["rule_tier"]!!.jsonPrimitive.content, strs(o["rule_messages"]))
            assertEquals(id, o["expected_system"]!!.jsonPrimitive.content, p.system)
            assertEquals(id, o["expected_user"]!!.jsonPrimitive.content, p.user)
            assertEquals(id, o["version"]!!.jsonPrimitive.content, p.version)
        }
    }


    @Test fun v4ViewMatchesPythonAndRefusesBadInput() {
        val f = SnJson.parseToJsonElement(javaClass.classLoader!!.getResource("v4_view_cases.json")!!.readText()).jsonObject
        val keys = f["old_keys"]!!.jsonArray.map { it.jsonPrimitive.content }; val classes = f["classes"]!!.jsonArray.map { it.jsonPrimitive.content }
        val old = f["old"]!!.jsonObject.mapValues { it.value.jsonPrimitive.content }
        com.skinnova.app.ml.V4View.checkMap(old, classes, keys)
        fun leaf(e: JsonElement) = e.jsonObject.mapValues { it.value.jsonPrimitive.doubleOrNull!! }
        for (c in f["cases"]!!.jsonArray) {
            val got = com.skinnova.app.ml.V4View.oldScores(leaf(c.jsonObject["leaf"]!!), old, keys); val want = c.jsonObject["expected"]!!.jsonArray
            assertEquals(want.map { it.jsonObject["key"]!!.jsonPrimitive.content }, got.map { it.key })
            want.zip(got).forEach { (w, g) -> assertEquals(w.jsonObject["p"]!!.jsonPrimitive.doubleOrNull!!, g.p, 1e-12) }
        }
        for (bad in f["refused"]!!.jsonArray) assertTrue(runCatching { com.skinnova.app.ml.V4View.oldScores(leaf(bad), old, keys) }.isFailure)
        for (ch in listOf("tinea" to "tinnea", "suspicious_lesion" to "benign_lesion", "benign_lesion" to "suspicious_lesion"))
            assertTrue(runCatching { com.skinnova.app.ml.V4View.checkMap(old + ch, classes, keys) }.isFailure)
        assertTrue(runCatching { com.skinnova.app.ml.V4View.checkMap(old - "tinea", classes, keys) }.isFailure)
    }

    @Test fun v4SelectiveAnswerMatchesPython() {
        val f = SnJson.parseToJsonElement(javaClass.classLoader!!.getResource("v4_select_cases.json")!!.readText()).jsonObject
        val cl = f["classes"]!!.jsonArray.map { it.jsonPrimitive.content }; val g = f["groups"]!!.jsonObject.mapValues { it.value.jsonPrimitive.content }; val t = f["T"]!!.jsonPrimitive.doubleOrNull!!
        for (c in f["cases"]!!.jsonArray.map { it.jsonObject }) {
            val p = com.skinnova.app.ml.V4View.softmax(c["logits"]!!.jsonArray.map { it.jsonPrimitive.doubleOrNull!! }.toDoubleArray(), t)
            c["p"]!!.jsonArray.forEachIndexed { i, w -> assertEquals(w.jsonPrimitive.doubleOrNull!!, p[i], 1e-12) }
            val o = "override" in c; val tl = (if (o) c else f)["t_leaf"]!!.jsonPrimitive.doubleOrNull; val tg = (if (o) c else f)["t_group"]!!.jsonPrimitive.doubleOrNull
            val a = com.skinnova.app.ml.V4View.decide(cl.mapIndexed { i, k -> CvScore(k, p[i]) }, g, tl, tg)
            assertEquals(c["kind"]!!.jsonPrimitive.content, a.kind.name); assertEquals(c["keys"]!!.jsonArray.map { it.jsonPrimitive.content }, a.keys)
        }
        assertEquals(com.skinnova.app.ml.V4View.Kind.UNSURE, com.skinnova.app.ml.V4View.decide(emptyList(), g, 0.1, 0.1).kind)
    }

    /** The shipped asset itself: map complete, every class and family has a name in both languages, thresholds sane, hash = the parity report's. */
    @Test fun shippedV4AssetIsConsistent() {
        val pre = SnJson.decodeFromString(com.skinnova.app.ml.CvPreprocess.serializer(), asset("cv/preprocess.json")); val old = pre.old!!
        com.skinnova.app.ml.V4View.checkMap(old, pre.classes, labels.keys); assertEquals(pre.classes.toSet(), pre.groups.keys); assertEquals("logits", pre.tta_mode)
        val sha = java.security.MessageDigest.getInstance("SHA-256").digest(File("src/main/assets/cv/skin_cls.tflite").readBytes()).joinToString("") { "%02x".format(it) }
        assertEquals(pre.model_sha256, sha)
        for (f in listOf("values", "values-hi")) { val x = File("src/main/res/$f/strings.xml").readText()
            pre.classes.forEach { assertTrue("$f leaf_$it", "\"leaf_$it\"" in x) }; pre.groups.values.toSet().forEach { assertTrue("$f grp_$it", "\"grp_$it\"" in x) } }
        pre.classes.forEach { assertTrue(it, com.skinnova.app.ui.components.leafNameRes(it) != null) }; pre.groups.values.forEach { assertTrue(it, com.skinnova.app.ui.components.groupNameRes(it) != null) }
        pre.concepts.forEach { assertTrue(it.name, com.skinnova.app.ui.components.conceptNameRes(it.name) != null && it.t.isFinite()) }; assertTrue("outputs must differ in size", pre.concepts.isEmpty() || pre.concepts.size !in setOf(1, pre.classes.size))
        val par = SnJson.parseToJsonElement(File("../../reports/v5/cv_parity_v4b0.json").readText()).jsonObject; if (par["tflite_sha256"]!!.jsonPrimitive.content == sha) { assertTrue(par["C3_pass"]!!.jsonPrimitive.booleanOrNull!!); assertEquals(par["concepts"]!!.jsonArray.map { it.jsonPrimitive.content }, pre.concepts.map { it.name }) }
        listOfNotNull(pre.t_leaf, pre.t_group).forEach { assertTrue(it > 0.5 && it < 1.0) }
    }

    /** Class-by-class floor of the folded key "other": the same hand-written cases as ml/tests/test_safety.py. */
    @Test fun leafFloorTwin() {
        val o = SnJson.parseToJsonElement(javaClass.classLoader!!.getResource("leaf_floor_cases.json")!!.readText()).jsonObject
        val floors = SnJson.decodeFromString(com.skinnova.app.safety.LeafFloors.serializer(), asset("safety/leaf_floors.json"))
        for (c in o["floor"]!!.jsonArray.map { it.jsonObject }) {
            val name = c["name"]!!.jsonPrimitive.content
            assertEquals(name, c["old_floor"]!!.jsonPrimitive.content, TierResolver.classFloor(cv(c["cv"]!!), labels).name)
            assertEquals(name, c["floor"]!!.jsonPrimitive.content, TierResolver.classFloor(cv(c["cv"]!!), labels, cv(c["leaves"]!!), floors).name)
        }
        val named = mapOf("hives lead the folded part -> LOW (was MODERATE)" to null, "folded part spread out, none >= 0.15 -> keeps MODERATE" to "other",
            "blistering disease -> HIGH (raised)" to "bullous", "psoriasis keeps its own MODERATE" to "psoriasis", "two folded classes: the higher floor wins" to "other_viral",
            "suspicious spot keeps HIGH next to warts" to "suspicious_lesion")
        for (c in o["floor"]!!.jsonArray.map { it.jsonObject }) { val n = c["name"]!!.jsonPrimitive.content; if (n in named)
            assertEquals(n, named[n], TierResolver.floorKey(cv(c["cv"]!!), labels, cv(c["leaves"]!!), floors)) }
        for (c in o["llm"]!!.jsonArray.map { it.jsonObject }) {
            val t = (c["tier"] as? JsonPrimitive)?.contentOrNull?.let { Tier.parse(it) }
            val got = TierResolver.llmTier(t, c["keys"]!!.jsonArray.map { it.jsonPrimitive.content }, cv(c["cv"]!!), labels, cv(c["leaves"]!!), floors)
            assertEquals(c["name"]!!.jsonPrimitive.content, (c["expect"] as? JsonPrimitive)?.contentOrNull, got?.name)
        }
    }
}
