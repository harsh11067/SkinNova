package com.skinnova.app

import com.skinnova.app.setup.ModelTier
import com.skinnova.app.setup.ModelTier.FULL
import com.skinnova.app.setup.ModelTier.LITE
import com.skinnova.app.setup.ModelTier.STANDARD
import org.junit.Assert.assertEquals
import org.junit.Test

/** TR2: tier recommendation for each RAM / storage band. */
class ModelTierTest {
    private val gb = 1024L * 1024 * 1024
    private fun r(ram: Double, disk: Double, sdk: Int = 34, std: Boolean = true) = ModelTier.recommend((ram * gb).toLong(), (disk * gb).toLong(), sdk, std)

    @Test fun bands() {
        assertEquals(LITE, r(1.9, 50.0)); assertEquals(LITE, r(3.4, 50.0))
        assertEquals(STANDARD, r(3.6, 50.0)); assertEquals(STANDARD, r(5.6, 50.0)); assertEquals(STANDARD, r(6.9, 50.0))
        assertEquals(FULL, r(7.4, 50.0)); assertEquals(FULL, r(11.5, 50.0))
    }
    @Test fun storage() {
        assertEquals(STANDARD, r(7.4, 4.9)); assertEquals(LITE, r(7.4, 1.9)); assertEquals(LITE, r(5.6, 1.9)); assertEquals(FULL, r(7.4, 5.0))
    }
    @Test fun oldAndroidOrNoStandardModel() {
        assertEquals(LITE, r(11.5, 50.0, sdk = 27))
        assertEquals(LITE, r(5.6, 50.0, std = false)); assertEquals(FULL, r(7.4, 50.0, std = false))
    }
}
