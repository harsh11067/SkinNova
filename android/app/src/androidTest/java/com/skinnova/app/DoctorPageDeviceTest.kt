package com.skinnova.app

import android.app.Application
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.pdf.PdfRenderer
import android.os.ParcelFileDescriptor
import androidx.test.core.app.ApplicationProvider
import androidx.test.ext.junit.runners.AndroidJUnit4
import com.skinnova.app.ml.AnalysisPipeline
import com.skinnova.app.ml.Llm
import com.skinnova.app.ml.LlmTask
import com.skinnova.app.ml.toRgb
import com.skinnova.app.model.QuestionnaireAnswers
import com.skinnova.app.share.DoctorPage
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.runBlocking
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith

/** The doctor PDF as the phone really draws it: one page, text inside the margins, photo only when ticked and never for a private area. Touches no user data. */
@RunWith(AndroidJUnit4::class)
class DoctorPageDeviceTest {
    private val app get() = ApplicationProvider.getApplicationContext<Application>() as SkinNovaApp
    private fun result(site: String) = runBlocking {
        val c = app.container; val bmp = InstrumentationRegistry.getInstrumentation().context.assets.open("cv_fixtures/00.jpg").use { android.graphics.BitmapFactory.decodeStream(it) }
        val none = object : Llm { override val available = false; override suspend fun generate(task: LlmTask, system: String, user: String, imagePath: String?, audio: ByteArray?, onToken: (String) -> Unit) = "" }
        AnalysisPipeline(c.labels, c.prompts, c.parser, c.guards, none).run(QuestionnaireAnswers(site, "1_6m", 3, 3, "growing", true, true, true, true, "60_plus"), c.cv.classify(bmp.toRgb()), false, null, "en") {}
    }
    private fun render(site: String, tick: Boolean): Bitmap {
        val red = Bitmap.createBitmap(400, 300, Bitmap.Config.ARGB_8888).apply { eraseColor(Color.RED) }; val f = DoctorPage.build(app, result(site), red, tick)
        PdfRenderer(ParcelFileDescriptor.open(f, ParcelFileDescriptor.MODE_READ_ONLY)).use { p -> assertEquals(1, p.pageCount); p.openPage(0).use { g -> assertEquals(595, g.width); assertEquals(842, g.height); val b = Bitmap.createBitmap(595, 842, Bitmap.Config.ARGB_8888).apply { eraseColor(Color.WHITE) }; g.render(b, null, null, PdfRenderer.Page.RENDER_MODE_FOR_PRINT); f.delete(); return b } }
    }
    private fun px(b: Bitmap, f: (Int, Int, Int) -> Boolean): Int { var n = 0; for (y in 0 until b.height) for (x in 0 until b.width) if (f(x, y, b.getPixel(x, y))) n++; return n }
    private fun red(p: Int) = Color.red(p) > 200 && Color.green(p) < 60 && Color.blue(p) < 60
    private fun ink(p: Int) = Color.red(p) < 120 && Color.green(p) < 120
    @Test fun onePageInsideTheMargins() { val b = render("arm", true); assertTrue(px(b) { _, _, p -> ink(p) } > 1500); assertEquals(0, px(b) { x, y, p -> p != Color.WHITE && (x < 40 || x > 556 || y < 30 || y > 806) }) }
    @Test fun photoOnlyWhenTicked() { assertTrue(px(render("arm", true)) { _, _, p -> red(p) } > 20000); assertEquals(0, px(render("arm", false)) { _, _, p -> red(p) }) }
    @Test fun privateAreaNeverCarriesAPhoto() { for (s in com.skinnova.app.share.Privacy.PRIVATE_SITES) assertEquals(0, px(render(s, true)) { _, _, p -> red(p) }) }
}
