package com.skinnova.app

import android.Manifest
import android.app.Application
import android.graphics.Bitmap
import androidx.camera.core.ImageCapture
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import androidx.test.core.app.ApplicationProvider
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import androidx.test.rule.GrantPermissionRule
import com.skinnova.app.ml.Quality
import com.skinnova.app.ml.QualityGate
import com.skinnova.app.ml.toRgb
import com.skinnova.app.ui.screens.CameraPreview
import com.skinnova.app.ui.screens.captureBurst
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

/** The real camera through the app's own preview and burst capture: live hints arrive, a photo is taken, the skin check judges it. Pictures stay in memory; only numbers are written (bench/live_camera.txt). */
@RunWith(AndroidJUnit4::class)
class LiveCameraTest {
    @get:Rule val perm: GrantPermissionRule = GrantPermissionRule.grant(Manifest.permission.CAMERA)
    @get:Rule val compose = createAndroidComposeRule<androidx.activity.ComponentActivity>()
    @Test fun newSettings() = run(com.skinnova.app.ui.screens.photoCapture(), "new")
    @Test fun oldSettings() = run(ImageCapture.Builder().setCaptureMode(ImageCapture.CAPTURE_MODE_MAXIMIZE_QUALITY).build(), "old")
    private fun run(cap: ImageCapture, name: String) {
        val app = ApplicationProvider.getApplicationContext<Application>() as SkinNovaApp; val hints = java.util.Collections.synchronizedList(ArrayList<Quality>())
        compose.setContent { CameraPreview(cap, onFrame = { hints += it }) }
        val end = System.currentTimeMillis() + 15_000; while (hints.size < 4 && System.currentTimeMillis() < end) Thread.sleep(100)
        val out = StringBuilder("$name live_hints=${hints.size} first=${hints.firstOrNull()?.issues}\n"); assertTrue("no live frames from the camera", hints.isNotEmpty())
        repeat(3) { n ->
            val done = CountDownLatch(1); var bmp: Bitmap? = null; val t0 = System.nanoTime()
            InstrumentationRegistry.getInstrumentation().runOnMainSync { captureBurst(cap, app, 3) { bmp = it; done.countDown() } }
            assertTrue("no photo within 20 s", done.await(20, TimeUnit.SECONDS)); val b = bmp; assertTrue("burst gave no picture", b != null); val ms = (System.nanoTime() - t0) / 1_000_000
            val rgb = com.skinnova.app.ui.SessionViewModel.downscale(b!!, 1024).toRgb(); val q = QualityGate.check(rgb); val t1 = System.nanoTime(); val look = app.container.skinGate.look(rgb)
            out.append("shot=$n ${b.width}x${b.height} burst_ms=$ms issues=${q.issues} sharp=${"%.0f".format(q.blurVar)} gate=${look.verdict} p_skin=${"%.4f".format(look.p)} coverage=${"%.2f".format(look.coverage)} gate_ms=${(System.nanoTime() - t1) / 1_000_000}\n")
        }
        File(app.getExternalFilesDir("bench"), "live_camera_$name.txt").writeText(out.toString())
    }
}
