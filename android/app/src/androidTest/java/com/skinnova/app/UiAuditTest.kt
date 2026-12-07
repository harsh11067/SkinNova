package com.skinnova.app

import android.app.Application
import android.content.res.Configuration
import android.graphics.BitmapFactory
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.SemanticsActions
import androidx.compose.ui.semantics.SemanticsProperties
import androidx.compose.ui.semantics.getOrNull
import androidx.compose.ui.graphics.asAndroidBitmap
import androidx.compose.ui.test.captureToImage
import androidx.compose.ui.test.hasClickAction
import androidx.compose.ui.test.SemanticsMatcher
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import androidx.compose.ui.text.TextLayoutResult
import androidx.compose.ui.unit.Density
import androidx.test.core.app.ApplicationProvider
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.skinnova.app.ml.AnalysisState
import com.skinnova.app.ml.Llm
import com.skinnova.app.ui.Draft
import com.skinnova.app.ui.SessionViewModel
import com.skinnova.app.ui.theme.SkinNovaTheme
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.After
import org.junit.Assume.assumeTrue
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

/** Every screen without personal content × 3 languages × light/dark × text size 1.0/1.5/2.0: clipped or ellipsised text, touch targets < 48 dp, crashes.
 *  Reads nothing of the user (home, history, timeline, profile and register screens are left out), erases nothing; history is off while it runs and then restored. Writes bench/ui_audit.txt. */
@RunWith(AndroidJUnit4::class)
class UiAuditTest {
    @get:Rule val compose = createAndroidComposeRule<androidx.activity.ComponentActivity>()
    private val app get() = ApplicationProvider.getApplicationContext<Application>() as SkinNovaApp
    private lateinit var realLlm: Llm
    private var history0 = false
    @Before fun before() { realLlm = app.container.llm; history0 = app.container.settings.history.value; app.container.llm = FakeLlm(FAKE_ANALYSIS_NAV); app.container.settings.setHistory(false) }
    @After fun after() { app.container.llm = realLlm; app.container.settings.setHistory(history0) }

    @Test fun everyScreen() {
        assumeTrue(app.container.cv.available)
        val vm = SessionViewModel(app); val bmp = InstrumentationRegistry.getInstrumentation().context.assets.open("cv_fixtures/00.jpg").use { BitmapFactory.decodeStream(it) }
        InstrumentationRegistry.getInstrumentation().runOnMainSync { vm.setPhoto(bmp); vm.update { Draft("arm", "1_4w", 2, 1, "no", false, false, false, false, "18_39", safety = emptySet()) }; vm.analyze() }
        runBlocking { withTimeout(90_000) { vm.state.first { it is AnalysisState.Done || it is AnalysisState.Failed } } }
        val screens: List<Pair<String, @androidx.compose.runtime.Composable () -> Unit>> = listOf(
            "onboarding" to { com.skinnova.app.ui.screens.OnboardingScreen(app.container) {} }, "setup" to { com.skinnova.app.ui.screens.SetupScreen(app.container) {} },
            "questions" to { com.skinnova.app.ui.screens.QuestionsScreen(vm, {}, {}) }, "result" to { com.skinnova.app.ui.screens.ResultScreen(vm, {}, {}, {}, {}) },
            "library" to { com.skinnova.app.ui.screens.LibraryScreen(vm) {} }, "insights" to { com.skinnova.app.ui.screens.InsightsScreen(vm, "tinea") {} }, "learn" to { com.skinnova.app.features.LearnScreen(vm) {} },
            "compare" to { com.skinnova.app.ui.components.SnCard(framed = false) { com.skinnova.app.ui.components.CompareSlider(bmp, bmp, "compare") } })
        var cur by mutableStateOf(0); var lang by mutableStateOf("en"); var dark by mutableStateOf(false); var fs by mutableStateOf(1f)
        compose.setContent {
            val base = LocalContext.current; val cfg = Configuration(androidx.compose.ui.platform.LocalConfiguration.current).apply { setLocale(java.util.Locale(lang)); fontScale = fs }; val d = LocalDensity.current
            key(cur, lang, dark, fs) { CompositionLocalProvider(LocalConfiguration provides cfg, LocalContext provides object : android.content.ContextWrapper(base) { private val r = base.createConfigurationContext(cfg).resources; override fun getResources() = r },
                androidx.compose.ui.platform.LocalResources provides base.createConfigurationContext(cfg).resources, LocalDensity provides Density(d.density, fs)) { SkinNovaTheme(dark) { screens[cur].second() } } }
        }
        val out = StringBuilder()
        for (i in screens.indices) for (l in listOf("en", "hi", "kn")) for (f in listOf(1f, 1.5f, 2f)) for (dk in if (f == 1f) listOf(false, true) else listOf(false)) {
            val tag = "${screens[i].first}|$l|$f|${if (dk) "dark" else "light"}"
            try {
                cur = i; lang = l; fs = f; dark = dk; compose.waitForIdle(); val den = compose.activity.resources.displayMetrics.density; val w = compose.activity.window.decorView.width
                var texts = 0
                compose.onAllNodes(SemanticsMatcher("text") { it.config.contains(SemanticsActions.GetTextLayoutResult) }, useUnmergedTree = true).fetchSemanticsNodes().forEach { n ->
                    val r = ArrayList<TextLayoutResult>(); n.config[SemanticsActions.GetTextLayoutResult].action?.invoke(r); texts++
                    r.firstOrNull()?.let { t -> val cut = (0 until t.lineCount).any { t.isLineEllipsized(it) }; val dw = (0 until t.lineCount).maxOf { t.getLineRight(it) - t.getLineLeft(it) } - n.size.width; val dh = t.multiParagraph.height - n.size.height    // the drawn size against the node's own size; below 2 px is rounding
                        if (cut || dw > 2 || dh > 2 || t.multiParagraph.didExceedMaxLines) out.append("$tag|CLIP|${if (cut) "ellipsis " else ""}w+${dw.toInt()} h+${dh.toInt()} |${t.layoutInput.text.text.take(50).replace('\n', ' ')}\n") }
                    val b = n.boundsInRoot; if (n.size.width > 0 && (n.positionInRoot.x < -1 || n.positionInRoot.x + n.size.width > w + 1)) out.append("$tag|OFFSCREEN|${n.config.getOrNull(SemanticsProperties.Text)?.joinToString { it.text }?.take(40)} ${b.left}\n")
                }
                compose.onAllNodes(hasClickAction()).fetchSemanticsNodes().filter { it.size.width < 48 * den - 1 || it.size.height < 48 * den - 1 }.forEach { n ->
                    out.append("$tag|SMALL|${(n.config.getOrNull(SemanticsProperties.Text)?.joinToString { it.text } ?: n.config.getOrNull(SemanticsProperties.ContentDescription)?.joinToString())?.take(40)} ${(n.size.width / den).toInt()}x${(n.size.height / den).toInt()}\n") }
                compose.onAllNodes(hasClickAction()).fetchSemanticsNodes().filter { n -> n.config.getOrNull(SemanticsProperties.Text) == null && n.config.getOrNull(SemanticsProperties.ContentDescription) == null }.forEach { n -> out.append("$tag|NOLABEL|${n.size.width}x${n.size.height} id ${n.id}\n") }
                if ((f == 1f && l != "hi") || f == 2f && l == "en") { compose.onAllNodes(androidx.compose.ui.test.isRoot())[0].captureToImage().asAndroidBitmap().let { b -> File(app.getExternalFilesDir("bench"), "ui_${tag.replace('|', '_')}.jpg").outputStream().use { o -> b.compress(android.graphics.Bitmap.CompressFormat.JPEG, 80, o) } } }
                out.append("$tag|OK|$texts texts\n")
            } catch (e: Throwable) { out.append("$tag|CRASH|${e.javaClass.simpleName} ${e.message?.take(160)?.replace('\n', ' ')}\n"); if (e is Error && e !is AssertionError) throw e }
        }
        File(app.getExternalFilesDir("bench"), "ui_audit.txt").writeText(out.toString())
    }
}
