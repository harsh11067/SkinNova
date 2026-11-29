package com.skinnova.app.setup

/** plan_v4 §B1: which language-model tier suits this phone. The result itself never needs an LLM (Lite is complete). */
enum class ModelTier { LITE, STANDARD, FULL;
    companion object {
        private const val GB = 1024L * 1024 * 1024
        /** Files: Standard ≈ 1.0 GB, Full ≈ 3.9 GB; 1 GB is kept free for photos, the engine cache and the system. */
        const val NEED_STANDARD = 2L * GB
        const val NEED_FULL = 5L * GB

        /**
         * [totalMem] = ActivityManager.MemoryInfo.totalMem, which is a few hundred MB below the advertised RAM (an "8 GB" phone
         * reports ~7.4–7.8 GB), so the bands are 3.5 / 7.0 GB for the plan's 4 / 8 GB.
         * [standardAvailable] = false until the Standard (1B) model passes its gates (TR3–TR6): 4–7 GB phones get Lite then.
         */
        fun recommend(totalMem: Long, freeStorage: Long, sdk: Int, standardAvailable: Boolean): ModelTier = when {
            sdk < 28 || totalMem < 3.5 * GB -> LITE
            totalMem >= 7.0 * GB && freeStorage >= NEED_FULL -> FULL
            standardAvailable && freeStorage >= NEED_STANDARD -> STANDARD
            else -> LITE
        }
    }
}
