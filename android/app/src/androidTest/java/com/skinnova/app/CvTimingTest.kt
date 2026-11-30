package com.skinnova.app

import android.app.Application
import android.graphics.BitmapFactory
import androidx.test.core.app.ApplicationProvider
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.skinnova.app.ml.toRgb
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

/** Time of the whole photo step (skin gate + 4-view model) on this phone, sample photos only. Writes bench/cv_timing.json. */
@RunWith(AndroidJUnit4::class)
class CvTimingTest {
    @Test fun photoStep() {
        val app = ApplicationProvider.getApplicationContext<Application>() as SkinNovaApp; val ctx = InstrumentationRegistry.getInstrumentation().context
        val im = (0..9).map { ctx.assets.open("cv_fixtures/%02d.jpg".format(it)).use { s -> BitmapFactory.decodeStream(s) }.toRgb() }
        val t = ArrayList<Double>(); repeat(3) { im.forEach { x -> val t0 = System.nanoTime(); app.container.cv.classifyWithSkin(x); t += (System.nanoTime() - t0) / 1e6 } }
        val first = t[0]; val w = t.drop(1).sorted(); File(app.getExternalFilesDir("bench"), "cv_timing.json").writeText("""{"n":${w.size},"first_ms":$first,"median_ms":${w[w.size / 2]},"p90_ms":${w[(w.size * 9) / 10]},"max_ms":${w.last()},"from_pack":${app.container.cv.fromPack}}""")
        assertTrue(w[w.size / 2] < 5000)
    }
}
