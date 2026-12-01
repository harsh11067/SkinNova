package com.skinnova.app

import com.skinnova.app.ml.EnginePolicy
import org.junit.Assert.*
import org.junit.Test

class EnginePolicyTest {
    @Test fun freshInstallUsesGpu() { val (p, g) = EnginePolicy().begin(3, false); assertTrue(g); assertEquals(0, p.fails) }
    @Test fun oneUnfinishedLoadCostsOneCpuStartOnly() { val (p1, g1) = EnginePolicy(0, 3).begin(3, true); assertFalse(g1); assertEquals(1, p1.fails); assertTrue(p1.begin(3, false).second) }
    @Test fun twoUnfinishedLoadsGiveUpForThisVersion() { var p = EnginePolicy(0, 3).begin(3, true).first; p = p.begin(3, true).first; repeat(5) { val r = p.begin(3, false); assertFalse(r.second); p = r.first } }
    @Test fun aNewAppVersionTriesAgain() { val (p, g) = EnginePolicy(2, 3).begin(4, false); assertTrue(g); assertEquals(0, p.fails); assertEquals(4, p.version) }
    @Test fun errorsCountToo() { val p = EnginePolicy(0, 3).gpuError().gpuError(); assertFalse(p.begin(3, false).second) }
    @Test fun successClearsTheCount() { assertEquals(0, EnginePolicy(1, 3).gpuWorked().fails) }
    @Test fun neverGpuRightAfterAnUnfinishedGpuLoad() { for (f in 0..3) for (v in 3..4) for (k in listOf(null, "GPU", "CPU")) assertFalse(EnginePolicy(f, v, k).begin(3, true).second) }
    @Test fun phonesPinnedByOldVersionsAreFreed() { assertTrue(EnginePolicy(0, 0).begin(3, false).second) }      // old versions stored no counter
    @Test fun testsCanForceCpu() { assertFalse(EnginePolicy(0, 3, "CPU").begin(3, false).second) }
    @Test fun closingTheAppIsNoFailure() { for (r in listOf(1, 7, 8, 10, 11, 12, 13, 14, 15, 16)) assertFalse("$r", EnginePolicy.isFailure(r)); for (r in listOf(2, 3, 4, 5, 6, 9)) assertTrue("$r", EnginePolicy.isFailure(r)); assertTrue(EnginePolicy.isFailure(null)) }
}
