package com.skinnova.app

import com.skinnova.app.care.AboutMath
import com.skinnova.app.ml.*
import com.skinnova.app.model.*
import kotlinx.serialization.json.*
import org.junit.Assert.*
import org.junit.Test
import java.io.File

/** 0.5.0: the photo-model chooser (PhotoModels) and "About these possibilities" (assets/care/about.json). */
class PhotoModelsTest {
    private fun spec(n: String) = SnJson.decodeFromString(BigSpec.serializer(), File("src/main/assets/cv/$n").readText())
    private val pair = spec("pair.json"); private val full = spec("big.json")
    private val C = PhotoModels.Choice.values()

    @Test fun theChosenSetAnswersOnlyWhenItIsThereAndCompactAlwaysCan() {
        for (c in C) for (p in listOf(true, false)) for (f in listOf(true, false)) {
            val r = PhotoChoice.resolve(c, p, f)
            when (r) { PhotoModels.Choice.PAIR -> assertTrue(p); PhotoModels.Choice.FULL -> assertTrue(f); else -> {} }
            assertTrue("never a bigger set than chosen", r.ordinal <= c.ordinal)
            if (c == PhotoModels.Choice.COMPACT) assertEquals(PhotoModels.Choice.COMPACT, r)
        }
        assertEquals(PhotoModels.Choice.PAIR, PhotoChoice.resolve(PhotoModels.Choice.FULL, true, false))   // MedSigLIP missing: the pair answers
    }
    @Test fun defaults() {
        assertEquals(PhotoModels.Choice.FULL, PhotoChoice.default(pairBundled = true, hadFullOn = true))      // 0.4.x users keep what they installed
        assertEquals(PhotoModels.Choice.PAIR, PhotoChoice.default(pairBundled = true, hadFullOn = false))
        assertEquals(PhotoModels.Choice.COMPACT, PhotoChoice.default(pairBundled = false, hadFullOn = false))
        assertEquals(PhotoModels.Choice.COMPACT, PhotoChoice.default(pairBundled = true, hadFullOn = false, ramMb = 3_000))   // a 3 GB phone starts on Compact
        assertEquals(PhotoModels.Choice.PAIR, PhotoChoice.default(pairBundled = true, hadFullOn = false, ramMb = 6_000))
    }
    @Test fun suggestion() { assertEquals(PhotoModels.Choice.COMPACT, PhotoChoice.suggest(3_000)); assertEquals(PhotoModels.Choice.PAIR, PhotoChoice.suggest(6_000)); assertEquals(PhotoModels.Choice.PAIR, PhotoChoice.suggest(0)) }
    /** Import: one file picker for every set, a file is matched by its exact size before hashing, so every accepted file has its own size. */
    @Test fun everyAcceptedFileHasItsOwnSize() {
        val all = (pair.models + full.models).associateBy { it.file }.values.toList()
        assertEquals(all.size, all.map { it.bytes }.toSet().size)
        all.forEach { assertEquals(it, PhotoChoice.match(all, it.bytes)) }; assertNull(PhotoChoice.match(all, 0)); assertNull(PhotoChoice.match(all, -1)); assertNull(PhotoChoice.match(all, 77))
        // the same file in both sets is the same file (name, size, hash, temperature)
        pair.models.forEach { p -> full.models.firstOrNull { it.file == p.file }?.let { assertEquals(p, it) } }
    }
    @Test fun specsFitThisAppAndCanBeDownloaded() {
        val pre = SnJson.decodeFromString(CvPreprocess.serializer(), File("src/main/assets/cv/preprocess.json").readText())
        for (s in listOf(pair, full)) { assertEquals(pre.classes, s.classes); s.models.forEach { assertTrue(it.url, it.url.startsWith("https://github.com/harsh11067/SkinNova/releases/download/") && it.url.endsWith("/" + it.file)) } }
        assertEquals(2, pair.models.size); assertEquals(pair.models, full.models.take(2))
        assertNotNull("the full pack was timed on the phone", full.secs); assertTrue(full.need_mb >= (full.extra_mb ?: 0))
    }

    private val about = Json.parseToJsonElement(File("src/main/assets/care/about.json").readText()).jsonObject["conditions"]!!.jsonObject
    /** The time to see a doctor is never later than the result's advice level asks, whatever the condition's usual time. */
    @Test fun aboutNeverLaterThanTheAdviceLevel() {
        for (u in AboutMath.Soon.values()) for (t in Tier.values()) { val s = AboutMath.soon(u, t); assertTrue(s >= u); assertTrue(s >= AboutMath.ofTier(t)); assertTrue(s == u || s == AboutMath.ofTier(t)) }
        assertEquals(AboutMath.Soon.TODAY, AboutMath.soon(AboutMath.Soon.WATCH, Tier.URGENT))
    }
    @Test fun aboutCoversEveryNameTheAppShowsInThreeLanguages() {
        val groups = Json.parseToJsonElement(File("src/main/assets/labels.json").readText()).jsonObject["classes"]!!.jsonArray.map { it.jsonObject["key"]!!.jsonPrimitive.content }
        val leaves = SnJson.decodeFromString(CvPreprocess.serializer(), File("src/main/assets/cv/preprocess.json").readText()).classes
        assertEquals((groups + leaves).toSet(), about.keys)
        for ((k, v) in about) { val o = v.jsonObject
            assertTrue(k, o["level"]!!.jsonPrimitive.content in setOf("mild", "treat", "serious", "varies")); AboutMath.Soon.valueOf(o["soon"]!!.jsonPrimitive.content.uppercase())
            assertTrue(k, o["spread"]!!.jsonPrimitive.content in setOf("yes", "no", "some"))
            for (part in listOf("signs", "care", "now")) { val items = o[part]!!.jsonArray; assertTrue("$k $part", items.isNotEmpty())
                items.forEach { val t = it.jsonObject; for (l in listOf("en", "hi", "kn")) assertTrue("$k $part $l", t[l]!!.jsonPrimitive.content.isNotBlank()) } }
        }
        // a suspicious spot is never "watch and wait"
        assertTrue(AboutMath.Soon.valueOf(about["suspicious_lesion"]!!.jsonObject["soon"]!!.jsonPrimitive.content.uppercase()) >= AboutMath.Soon.DAYS)
        assertEquals("serious", about["suspicious_lesion"]!!.jsonObject["level"]!!.jsonPrimitive.content)
    }
    @Test fun aboutKeys() { assertEquals(listOf("a", "b", "c"), AboutMath.keys(listOf("a", "b"), listOf("b", "c", "d"), setOf("a", "b", "c", "d"))); assertEquals(listOf("b"), AboutMath.keys(listOf("x", "b"), emptyList(), setOf("b"))) }

    /** A file handed over by the browser switches on the largest set it completes, and nothing while that set still misses files. */
    @Test fun anAddedFileSwitchesOnTheSetItCompletes() {
        val pair = setOf("big_dinov2b_int8.tflite", "big_dinov2b48_int8.tflite"); val full = pair + "big_medsiglip_int8.tflite"
        assertEquals(PhotoModels.Choice.FULL, PhotoChoice.completes("big_medsiglip_int8.tflite", pair, full, pairOk = true, fullOk = true))
        assertNull(PhotoChoice.completes("big_medsiglip_int8.tflite", pair, full, pairOk = false, fullOk = false))
        assertEquals(PhotoModels.Choice.PAIR, PhotoChoice.completes("big_dinov2b_int8.tflite", pair, full, pairOk = true, fullOk = false))
        assertEquals(PhotoModels.Choice.FULL, PhotoChoice.completes("big_dinov2b_int8.tflite", pair, full, pairOk = true, fullOk = true))
        assertNull(PhotoChoice.completes("big_dinov2b_int8.tflite", pair, full, pairOk = false, fullOk = false))
        assertNull(PhotoChoice.completes("other.bin", pair, full, pairOk = true, fullOk = true))
    }

    /** "Other" is replaced by the photo model's own classes inside it that stand out; a spread-out "other" stays. */
    @Test fun otherIsNamedWhenSomethingStandsOut() {
        val old = mapOf("urticaria" to "other", "warts" to "other", "acne" to "acne", "insect_bite" to "other", "normal_skin" to "other")
        val cats = listOf(Category("other", "higher", "x"), Category("acne", "possible", "y"))
        val cv = listOf(CvScore("other", 0.8), CvScore("acne", 0.2))
        val rows = com.skinnova.app.features.ShownRows.of(cats, cv, listOf(CvScore("urticaria", 0.55), CvScore("insect_bite", 0.2), CvScore("acne", 0.2), CvScore("warts", 0.05)), old)
        assertEquals(listOf("urticaria", "insect_bite", "acne"), rows.map { it.key })
        assertEquals(listOf("higher", "possible"), rows.take(2).map { it.likelihood })
        assertTrue(rows[0].leaf && !rows[2].leaf)
        assertFalse(com.skinnova.app.features.ShownRows.unplaced(rows))
        val spread = com.skinnova.app.features.ShownRows.of(cats, cv, listOf(CvScore("urticaria", 0.1), CvScore("insect_bite", 0.1), CvScore("warts", 0.1), CvScore("normal_skin", 0.1), CvScore("acne", 0.6)), old)
        assertTrue(com.skinnova.app.features.ShownRows.unplaced(spread))
        val unknown = com.skinnova.app.features.ShownRows.of(cats, cv, listOf(CvScore("new_class", 0.9), CvScore("acne", 0.1)), old)
        assertEquals("other", unknown.first().key)
        assertEquals(listOf("other", "acne"), com.skinnova.app.features.ShownRows.of(cats, cv, emptyList(), old).map { it.key })
    }
}
