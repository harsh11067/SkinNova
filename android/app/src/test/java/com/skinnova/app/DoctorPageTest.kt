package com.skinnova.app

import com.skinnova.app.share.DoctorPage
import org.junit.Assert.*
import org.junit.Test

class DoctorPageTest {
    private val m = { s: String -> s.length.toFloat() }
    @Test fun everyLineFitsAndNoCharacterIsLost() {
        for (t in listOf("a short line", "word ".repeat(60).trim(), "x".repeat(95), "start " + "y".repeat(50) + " end", "two\nlines here", "")) for (w in listOf(7f, 20f, 80f)) {
            val l = DoctorPage.wrap(t, w, m); assertTrue(l.all { m(it) <= w }); assertEquals(t.replace(Regex("\\s"), ""), l.joinToString("").replace(Regex("\\s"), "")) }
    }
    @Test fun photoOnlyWithTickAndNeverForPrivateAreas() { assertTrue(DoctorPage.photoAllowed(true, "arm")); assertFalse(DoctorPage.photoAllowed(false, "arm")); for (s in com.skinnova.app.share.Privacy.PRIVATE_SITES) assertFalse(DoctorPage.photoAllowed(true, s)) }
}
