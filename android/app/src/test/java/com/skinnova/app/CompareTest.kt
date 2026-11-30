package com.skinnova.app

import com.skinnova.app.ui.components.Compare
import org.junit.Assert.*
import org.junit.Test

class CompareTest {
    @Test fun dividerAlwaysInsideThePicture() { for (x in listOf(-500f, -0.1f, 0f, 50f, 100f, 100.1f, 9999f, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY)) assertTrue(Compare.fraction(x, 100) in 0f..1f); assertEquals(.25f, Compare.fraction(25f, 100), 1e-6f); assertEquals(.5f, Compare.fraction(3f, 0), 0f); assertEquals(.5f, Compare.fraction(Float.NaN, 100), 0f) }
    @Test fun comparesBaselineWithNewest() { assertEquals("b" to "c", Compare.pair(listOf("a", "b", "c"), "b")); assertEquals("a" to "c", Compare.pair(listOf("a", "b", "c"), null)); assertEquals("a" to "c", Compare.pair(listOf("a", "b", "c"), "deleted")) }
    @Test fun nothingToCompare() { assertNull(Compare.pair(emptyList<String>(), null)); assertNull(Compare.pair(listOf("a"), "a")); assertNull(Compare.pair(listOf("a", "b"), "b")) }
}
