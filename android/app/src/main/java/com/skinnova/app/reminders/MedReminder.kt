package com.skinnova.app.reminders

import android.content.Context
import androidx.work.ExistingPeriodicWorkPolicy
import androidx.work.PeriodicWorkRequestBuilder
import androidx.work.WorkManager
import androidx.work.workDataOf
import java.util.Calendar
import java.util.concurrent.TimeUnit

/** Daily "time for your care" at times the user picks. No medicine name is asked for or stored, and the notification never says what it is for. */
object MedReminder {
    val SLOTS = linkedMapOf("morning" to 8, "noon" to 14, "night" to 21)
    const val TAG = "med_reminder"
    /** Minutes from now to the next [hour]:00, always 1..1440: never in the past and never more than a day away. */
    fun delayMinutes(nowMinuteOfDay: Int, hour: Int): Long { val d = Math.floorMod(hour * 60 - nowMinuteOfDay, 1440); return (if (d == 0) 1440 else d).toLong() }
    fun parse(s: String?): Set<String> = (s ?: "").split(',').filter { it in SLOTS }.toSet()

    /** Makes the scheduled jobs equal to [on]: anything not chosen is cancelled. */
    fun apply(ctx: Context, on: Set<String>) {
        val wm = WorkManager.getInstance(ctx); val now = Calendar.getInstance().let { it.get(Calendar.HOUR_OF_DAY) * 60 + it.get(Calendar.MINUTE) }
        SLOTS.forEach { (k, h) ->
            if (k !in on) wm.cancelUniqueWork("med_$k")
            else wm.enqueueUniquePeriodicWork("med_$k", ExistingPeriodicWorkPolicy.CANCEL_AND_REENQUEUE, PeriodicWorkRequestBuilder<ReminderWorker>(24, TimeUnit.HOURS).setInitialDelay(delayMinutes(now, h), TimeUnit.MINUTES).addTag(TAG).setInputData(workDataOf("med" to k)).build())
        }
    }
}
