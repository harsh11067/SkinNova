package com.skinnova.app

import com.skinnova.app.ml.*
import com.skinnova.app.model.*
import org.junit.Assert.*
import org.junit.Test
import java.io.File

class BigPairTest {
    private val S = BigMath.SUSPICIOUS
    private val spec = SnJson.decodeFromString(BigSpec.serializer(), File("src/main/assets/cv/big.json").readText()); private val pre = SnJson.decodeFromString(CvPreprocess.serializer(), File("src/main/assets/cv/preprocess.json").readText()); private val labels = SnJson.decodeFromString(Labels.serializer(), File("src/main/assets/labels.json").readText())
    @Test fun temperatureIsIdentityAtOneAndSharpensBelow() { val p = floatArrayOf(.5f, .3f, .2f); BigMath.temper(p, 1.0).forEachIndexed { i, v -> assertEquals(p[i].toDouble(), v, 1e-6) }; assertTrue(BigMath.temper(p, .5)[0] > .5); assertEquals(1.0, BigMath.temper(p, .9).sum(), 1e-9); assertTrue(BigMath.temper(floatArrayOf(1f, 0f), .9).all { it.isFinite() }) }
    @Test fun badNumbersAreErrors() { for (bad in listOf(floatArrayOf(Float.NaN, 1f), floatArrayOf(-1f, 2f))) assertThrows(IllegalArgumentException::class.java) { BigMath.temper(bad, 1.0) }; assertThrows(IllegalArgumentException::class.java) { BigMath.temper(floatArrayOf(1f), 0.0) }; assertThrows(IllegalArgumentException::class.java) { BigMath.blend(listOf(doubleArrayOf(1.0), doubleArrayOf(.5, .5))) } }
    @Test fun blendIsTheMean() { assertArrayEquals(doubleArrayOf(.4, .6), BigMath.blend(listOf(doubleArrayOf(.2, .8), doubleArrayOf(.6, .4))), 1e-12) }
    /** For every pair of values: the alert of the app's own model is never lost, and nothing else changes. */
    @Test fun aCancerAlertIsNeverRemoved() { for (a in 0..100) for (b in 0..100) { val pa = a / 100.0; val pb = b / 100.0; val pair = listOf(CvScore(S, pb), CvScore("tinea", 1 - pb)).sortedByDescending { it.p }; val g = BigMath.guard(pair, listOf(CvScore(S, pa), CvScore("tinea", 1 - pa))); val s = g.first { it.key == S }.p
        assertTrue(s >= pb); if (pa >= BigMath.FLAG || pb >= BigMath.FLAG) assertTrue("$pa $pb", s >= BigMath.FLAG) else assertEquals(pb, s, 0.0); assertEquals(1 - pb, g.first { it.key == "tinea" }.p, 0.0); assertEquals(g.sortedByDescending { it.p }, g) } }
    @Test fun guardWithoutThatClassChangesNothing() { val p = listOf(CvScore("tinea", 1.0)); assertEquals(p, BigMath.guard(p, listOf(CvScore(S, .9)))); assertEquals(p, BigMath.guard(p, emptyList())) }
    @Test fun flagIsTheRulesOwnThreshold() { assertEquals(com.skinnova.app.safety.RedFlagRules.CLASS_FLOOR_P, BigMath.FLAG, 0.0) }
    /** Import matches a picked file to a pack model by its exact size before hashing: the sizes must be distinct. */
    @Test fun importMatchesByDistinctSize() { assertEquals(spec.models.size, spec.models.map { it.bytes }.toSet().size); spec.models.forEach { assertEquals(it, BigMath.match(spec, it.bytes)) }; assertNull(BigMath.match(spec, 12345L)); assertNull(BigMath.match(spec, -1L)) }
    @Test fun specFitsThisApp() { assertEquals(pre.classes, spec.classes); V4View.checkMap(pre.old!!, spec.classes, labels.keys); assertEquals(3, spec.models.size); assertEquals(spec.models.size, spec.models.map { it.file }.toSet().size); spec.models.forEach { m -> assertTrue(m.sha256.matches(Regex("[0-9a-f]{64}")) && m.bytes > 50_000_000 && m.temperature in .5..2.0 && m.size % 14 == 0) }; assertTrue(spec.t_leaf!! in .3.. .99) }
}
