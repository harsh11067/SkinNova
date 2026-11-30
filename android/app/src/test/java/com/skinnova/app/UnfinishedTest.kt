package com.skinnova.app

import com.skinnova.app.ui.Draft
import com.skinnova.app.ui.Unfinished
import org.junit.Assert.*
import org.junit.Test

class UnfinishedTest {
    private val d = Draft(bodySite = "arm", ageBand = "18_39")
    private fun can(x: Draft = d, subject: Boolean = true, result: Boolean = false, running: Boolean = false, age: Long = 1000) = Unfinished.canContinue(x, subject, result, running, 5_000_000_000, 5_000_000_000 + age)
    @Test fun offeredOnlyForARealUnfinishedCheck() { assertTrue(can()); assertFalse(can(subject = false)); assertFalse(can(result = true)); assertFalse(can(running = true)) }
    @Test fun profilePrefillIsNotAnAnswer() { assertFalse(can(Draft())); assertFalse(can(Draft(ageBand = "18_39", skinTone = "fitz_5_6"))); assertTrue(can(Draft(itch = 0))); assertTrue(can(Draft(fever = false))); assertTrue(can(Draft(safety = emptySet()))) }
    @Test fun endsAfterTwoHoursOrAClockChange() { assertTrue(can(age = Unfinished.MAX_AGE_MS)); assertFalse(can(age = Unfinished.MAX_AGE_MS + 1)); assertFalse(can(age = -1)) }
    @Test fun opensAtTheFirstOpenQuestion() { assertEquals(1, Unfinished.firstOpen(listOf(true, false, false), listOf(false, false, false))); assertEquals(2, Unfinished.firstOpen(listOf(true, false, false), listOf(false, true, false))); assertEquals(2, Unfinished.firstOpen(listOf(true, true, true), listOf(false, false, true))); assertEquals(0, Unfinished.firstOpen(listOf(false, true), listOf(false, false))) }
}
