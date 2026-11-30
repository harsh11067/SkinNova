package com.skinnova.app

import com.skinnova.app.reminders.MedReminder
import org.junit.Assert.*
import org.junit.Test

class MedReminderTest {
    @Test fun nextTimeIsRightForEveryMinuteOfTheDay() { for (h in MedReminder.SLOTS.values) for (m in 0 until 1440) { val d = MedReminder.delayMinutes(m, h); assertTrue(d in 1..1440); assertEquals(h * 60, ((m + d) % 1440).toInt()) } }
    @Test fun onlyKnownSlotsAreRead() { assertEquals(setOf("morning", "night"), MedReminder.parse("night,morning,hacked,")); assertTrue(MedReminder.parse(null).isEmpty()); assertTrue(MedReminder.parse("").isEmpty()) }
}
