package com.skinnova.app.setup

import android.app.ActivityManager
import android.content.Context

/** Memory Android can still give out, in MB. */
fun freeMemMb(ctx: Context): Long = ActivityManager.MemoryInfo().also { ctx.getSystemService(ActivityManager::class.java).getMemoryInfo(it) }.availMem / 1_048_576
