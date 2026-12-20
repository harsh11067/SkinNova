package com.skinnova.app.reminders

import android.Manifest
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import androidx.core.app.NotificationCompat
import androidx.core.app.NotificationManagerCompat
import androidx.core.content.ContextCompat
import androidx.work.CoroutineWorker
import androidx.work.ExistingPeriodicWorkPolicy
import androidx.work.PeriodicWorkRequestBuilder
import androidx.work.WorkManager
import androidx.work.WorkerParameters
import androidx.work.workDataOf
import com.skinnova.app.MainActivity
import com.skinnova.app.R
import java.util.concurrent.TimeUnit

/** "Time to re-check …" — WorkManager periodic job, local notification only (architecture §7). */
class ReminderWorker(ctx: Context, params: WorkerParameters) : CoroutineWorker(ctx, params) {
    override suspend fun doWork(): Result {
        if (inputData.getBoolean("update", false)) { if (applicationContext.getSharedPreferences("settings", Context.MODE_PRIVATE).getBoolean("updRemind", true)) postUpdate(applicationContext); return Result.success() }
        if (inputData.getInt("checkin", 0) > 0) { notifyCheckIn(applicationContext, inputData.getString("id") ?: "", inputData.getInt("checkin", 0)); return Result.success() }
        inputData.getString("med")?.let { k ->
            if (k in MedReminder.parse(applicationContext.getSharedPreferences("settings", Context.MODE_PRIVATE).getString("medTimes", ""))) post(applicationContext, "med_$k", R.string.med_notif)      // switched off meanwhile → nothing
            return Result.success()
        }
        val name = inputData.getString("name") ?: return Result.success()
        notify(applicationContext, inputData.getString("spotId") ?: "", name)
        return Result.success()
    }

    companion object {
        private const val CHANNEL = "spot_reminders"

        fun schedule(ctx: Context, spotId: String, name: String, days: Int) {
            val req = PeriodicWorkRequestBuilder<ReminderWorker>(days.toLong(), TimeUnit.DAYS)
                .setInitialDelay(days.toLong(), TimeUnit.DAYS).addTag("spot_reminder")
                .setInputData(workDataOf("spotId" to spotId, "name" to name)).build()
            WorkManager.getInstance(ctx).enqueueUniquePeriodicWork("reminder_$spotId", ExistingPeriodicWorkPolicy.UPDATE, req)
        }

        /** One-time "is it getting better?" on day 7 and day 14 of a saved result. Neutral text: nothing about skin on the lock screen. */
        fun scheduleCheckIn(ctx: Context, id: String, day: Int) {
            val req = androidx.work.OneTimeWorkRequestBuilder<ReminderWorker>().setInitialDelay(day.toLong(), TimeUnit.DAYS).addTag("spot_reminder").setInputData(workDataOf("checkin" to day, "id" to id)).build()
            WorkManager.getInstance(ctx).enqueueUniqueWork("checkin_${id}_$day", androidx.work.ExistingWorkPolicy.KEEP, req)
        }

        private fun notifyCheckIn(ctx: Context, id: String, day: Int) = post(ctx, id + day, R.string.ci_notif)

        private fun post(ctx: Context, key: String, text: Int) {
            ctx.getSystemService(NotificationManager::class.java).createNotificationChannel(NotificationChannel(CHANNEL, "Re-check reminders", NotificationManager.IMPORTANCE_DEFAULT))
            if (ContextCompat.checkSelfPermission(ctx, Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED && android.os.Build.VERSION.SDK_INT >= 33) return
            val pi = PendingIntent.getActivity(ctx, key.hashCode(), Intent(ctx, MainActivity::class.java), PendingIntent.FLAG_IMMUTABLE)
            NotificationManagerCompat.from(ctx).notify(key.hashCode(), NotificationCompat.Builder(ctx, CHANNEL).setSmallIcon(R.drawable.ic_launcher).setContentTitle(ctx.getString(R.string.app_name))
                .setContentText(ctx.getString(text)).setContentIntent(pi).setAutoCancel(true).setVisibility(NotificationCompat.VISIBILITY_PRIVATE).build())
        }

        fun cancel(ctx: Context, spotId: String) = WorkManager.getInstance(ctx).cancelUniqueWork("reminder_$spotId")

        /** Where new versions are published (opened in the browser; the offline app never connects itself). */
        const val RELEASES = "https://github.com/harsh11067/SkinNova/releases/latest"
        /** Every 30 days, "Is there a newer SkinNova?": the offline app cannot know, so it only reminds; tapping opens the releases page in the browser. */
        fun updateReminder(ctx: Context, on: Boolean) {
            val wm = WorkManager.getInstance(ctx)
            if (!on) { wm.cancelUniqueWork("update_reminder"); return }
            val req = PeriodicWorkRequestBuilder<ReminderWorker>(30, TimeUnit.DAYS).setInitialDelay(30, TimeUnit.DAYS).setInputData(workDataOf("update" to true)).build()
            wm.enqueueUniquePeriodicWork("update_reminder", ExistingPeriodicWorkPolicy.KEEP, req)
        }
        private fun postUpdate(ctx: Context) {
            ctx.getSystemService(NotificationManager::class.java).createNotificationChannel(NotificationChannel(UPD_CHANNEL, ctx.getString(R.string.upd_channel), NotificationManager.IMPORTANCE_DEFAULT))
            if (ContextCompat.checkSelfPermission(ctx, Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED && android.os.Build.VERSION.SDK_INT >= 33) return
            val pi = PendingIntent.getActivity(ctx, 7301, Intent(Intent.ACTION_VIEW, android.net.Uri.parse(RELEASES)), PendingIntent.FLAG_IMMUTABLE)
            NotificationManagerCompat.from(ctx).notify(7301, NotificationCompat.Builder(ctx, UPD_CHANNEL).setSmallIcon(R.drawable.ic_launcher).setContentTitle(ctx.getString(R.string.upd_notif_title))
                .setContentText(ctx.getString(R.string.upd_notif_body, com.skinnova.app.BuildConfig.VERSION_NAME)).setContentIntent(pi).setAutoCancel(true).build())
        }
        private const val UPD_CHANNEL = "app_updates"

        fun notify(ctx: Context, spotId: String, name: String) {
            val nm = ctx.getSystemService(NotificationManager::class.java)
            nm.createNotificationChannel(NotificationChannel(CHANNEL, "Re-check reminders", NotificationManager.IMPORTANCE_DEFAULT))
            if (ContextCompat.checkSelfPermission(ctx, Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED &&
                android.os.Build.VERSION.SDK_INT >= 33) return
            val pi = PendingIntent.getActivity(ctx, spotId.hashCode(), Intent(ctx, MainActivity::class.java), PendingIntent.FLAG_IMMUTABLE)
            val n = NotificationCompat.Builder(ctx, CHANNEL).setSmallIcon(R.drawable.ic_launcher)
                .setContentTitle(ctx.getString(R.string.tl_reminder_title, name)).setContentText(ctx.getString(R.string.tl_reminder_body))
                .setContentIntent(pi).setAutoCancel(true)
                // the spot name ("groin spot") is health data: neutral text on the lock screen
                .setVisibility(NotificationCompat.VISIBILITY_PRIVATE)
                .setPublicVersion(NotificationCompat.Builder(ctx, CHANNEL).setSmallIcon(R.drawable.ic_launcher).setContentTitle(ctx.getString(R.string.app_name)).build())
                .build()
            NotificationManagerCompat.from(ctx).notify(spotId.hashCode(), n)
        }
    }
}
