package com.skinnova.app

import android.Manifest
import android.app.Application
import android.graphics.BitmapFactory
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.hasClickAction
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.junit4.createEmptyComposeRule
import androidx.compose.ui.test.onAllNodesWithText
import androidx.compose.ui.test.onFirst
import androidx.compose.ui.test.onRoot
import androidx.compose.ui.test.printToString
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performScrollToNode
import androidx.compose.ui.test.performScrollToIndex
import androidx.compose.ui.test.performSemanticsAction
import androidx.compose.ui.semantics.SemanticsActions
import com.skinnova.app.ui.screens.RESULT_LIST
import androidx.compose.ui.semantics.SemanticsProperties
import androidx.compose.ui.semantics.getOrNull
import androidx.compose.ui.unit.Density
import androidx.test.core.app.ActivityScenario
import androidx.test.core.app.ApplicationProvider
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import androidx.test.rule.GrantPermissionRule
import com.skinnova.app.ml.AnalysisState
import com.skinnova.app.ml.Llm
import com.skinnova.app.ml.LlmTask
import com.skinnova.app.model.Mode
import com.skinnova.app.model.Tier
import com.skinnova.app.ui.Draft
import com.skinnova.app.ui.SessionViewModel
import com.skinnova.app.ui.screens.ResultScreen
import com.skinnova.app.ui.screens.deleteEverything
import com.skinnova.app.ui.theme.SkinNovaTheme
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith

/** A validator-valid analysis (a real SFT target: eczema first, tier LOW) — the rules, not the LLM, must raise the tier. */
private const val FAKE_ANALYSIS = """{"possible_categories":[{"key":"eczema_atopic","likelihood":"higher","why":"Supported by moderate itching; commonly on brown skin may look dark brown, purple or grey rather than red."},{"key":"psoriasis","likelihood":"less_likely","why":"Less likely: psoriasis plaques are thicker with silvery scale and sharp borders."},{"key":"vitiligo","likelihood":"less_likely","why":"Less likely: your answers fit it less well."}],"uncertainty":{"level":"low","reasons":[]},"explanation":"Based on your answers, it has been present for one to six months on the foot, with moderate itching. Eczema / atopic dermatitis fits best so far. A long-lasting tendency to dry, itchy, inflamed skin that comes and goes in flares.","what_would_help":["A doctor's examination in person"],"self_care_info":["Short lukewarm baths and gentle soap-free wash.","Moisturise often with a plain, fragrance-free cream."],"triage":{"tier":"LOW","advice":"Watch it and use gentle care. See a doctor if it spreads, hurts, or doesn't improve in 2 weeks."},"disagreement_with_image_model":false}"""

/** test.md §10 A1: the pipeline with a fake LLM, no model file needed. */
class FakeLlm(private val reply: String) : Llm {
    var calls = 0; private set
    override val available = true
    override suspend fun generate(task: LlmTask, system: String, user: String, imagePath: String?, audio: ByteArray?,
                                  onToken: (String) -> Unit): String { calls++; onToken(reply); return reply }
}

private val app get() = ApplicationProvider.getApplicationContext<Application>() as SkinNovaApp
private fun s(id: Int) = app.getString(id)
private val testAssets get() = InstrumentationRegistry.getInstrumentation().context.assets

/** A child (lt_12) with eczema-like answers: R5 must fire and lift the LLM's LOW to ≥ MODERATE. */
private val CHILD_ECZEMA = Draft("foot", "1_6m", 2, 0, "no", false, false, false, false, "lt_12", safety = emptySet())

private fun analyzeWithFake(vm: SessionViewModel) = runBlocking {
    val bmp = testAssets.open("cv_fixtures/00.jpg").use { BitmapFactory.decodeStream(it) }
    InstrumentationRegistry.getInstrumentation().runOnMainSync { vm.setPhoto(bmp); vm.update { CHILD_ECZEMA }; vm.analyze() }
    withTimeout(90_000) { vm.state.first { it is AnalysisState.Done || it is AnalysisState.Failed } }
}

/** A1a: first run navigation on the real activity (onboarding → setup → home → scan). Started directly with
 *  startActivitySync: ActivityScenario's helper activity stayed on top of MainActivity on vivo (touches could not reach it). */
@RunWith(AndroidJUnit4::class)
class FirstRunFlowTest {
    @get:Rule val compose = createEmptyComposeRule()
    @get:Rule val camera: GrantPermissionRule = GrantPermissionRule.grant(Manifest.permission.CAMERA)

    @Test fun onboardingSetupHomeScan() {
        val st = app.container.settings
        val before = listOf(st.onboarded.value, st.setupSeen.value, st.history.value); val lang0 = st.lang.value
        try { runFirstRun() } finally {   // the phone's own settings come back (a tester's history stays on)
            st.setOnboarded(before[0]); st.setSetupSeen(before[1]); st.setHistory(before[2]); st.setLang(lang0)
        }
    }

    private fun runFirstRun() {
        app.container.settings.apply { setOnboarded(false); setSetupSeen(false); setHistory(false); setLang("en") }
        val inst = InstrumentationRegistry.getInstrumentation()
        val act = inst.startActivitySync(android.content.Intent(inst.targetContext, MainActivity::class.java)
            .addFlags(android.content.Intent.FLAG_ACTIVITY_NEW_TASK or android.content.Intent.FLAG_ACTIVITY_CLEAR_TASK))
        try {
            // "Get Started" appears once the model check (off the UI thread, not tracked by Compose idling) finishes
            compose.waitUntil(120_000) { compose.onAllNodesWithText(s(R.string.load_get_started)).fetchSemanticsNodes().isNotEmpty() }
            compose.onNodeWithText(s(R.string.load_get_started)).performClick()
            repeat(2) { compose.onNodeWithText(s(R.string.onb_next), substring = true).performClick() }
            compose.onNodeWithText(s(R.string.onb_understand), substring = true).performClick()
            compose.waitForIdle()
            // with a verified model already on the phone the app skips setup (ModelManager), otherwise skip it here
            if (compose.onAllNodesWithText(s(R.string.setup_skip), substring = true).fetchSemanticsNodes().isNotEmpty())
                compose.onNodeWithText(s(R.string.setup_skip), substring = true).performClick()
            compose.onNodeWithText(s(R.string.home_scan), substring = true).assertIsDisplayed().performClick()
            compose.onNodeWithText(s(R.string.scan_title)).assertIsDisplayed()
            assertTrue(app.container.settings.onboarded.value)
        } finally { inst.runOnMainSync { act.finish() } }
    }
}

/** A1b, A7, A10 on composables driven by a real SessionViewModel + real CV + real rules + fake LLM. */
@RunWith(AndroidJUnit4::class)
class ResultFlowTest {
    @get:Rule val compose = createComposeRule()
    private lateinit var realLlm: Llm

    private var history0 = false
    @Before fun swapLlm() { realLlm = app.container.llm; app.container.llm = FakeLlm(FAKE_ANALYSIS); history0 = app.container.settings.history.value
        app.container.settings.setHistory(false) }   // fake results must never land in a tester's real history
    @After fun restore() { app.container.llm = realLlm; app.container.settings.setHistory(history0) }

    /** A1b: result shows the red-flag banner, the categories, the rule-raised tier and the disclaimer. */
    @Test fun resultRendersSafetyFirst() {
        assumeTrue("CV model not bundled", app.container.cv.available)
        val vm = SessionViewModel(app)
        val end = analyzeWithFake(vm)
        assertTrue("analysis failed: $end", end is AnalysisState.Done)
        val r = vm.result.value!!
        assertEquals(Mode.full, r.mode)
        assertTrue("R5 (child) must fire", "rf_r5" in r.ruleMessages)
        assertTrue("rules lift the LLM's LOW", Tier.parse(r.finalTier)!! >= Tier.MODERATE)
        compose.setContent { SkinNovaTheme(false) { ResultScreen(vm, {}, {}, {}, {}) } }
        compose.onNodeWithText(s(R.string.rf_r5), substring = true).assertExists()
        // the result is a lazy list: rows below the screen are not composed until scrolled to
        val list = compose.onNodeWithTag(RESULT_LIST)
        list.performScrollToNode(hasText(s(R.string.cat_eczema_atopic), substring = true))
        compose.onAllNodesWithText(s(R.string.cat_eczema_atopic), substring = true).onFirst().assertIsDisplayed()   // also named in the explanation
        list.performScrollToNode(hasText(s(R.string.disclaimer)))
        compose.onNodeWithText(s(R.string.disclaimer)).assertIsDisplayed()
    }

    /** A7: history is off by default; once on, a result is stored; "delete everything" removes DB rows and image files. */
    @Test fun historyOptInAndDeleteEverything() = runBlocking {
        assumeTrue(app.container.cv.available)
        val c = app.container
        val vm = SessionViewModel(app)
        requireNoPersonalData()
        deleteEverything(vm, alsoModel = false)
        assertEquals("history must be opt-in", false, c.settings.history.value)
        c.settings.setHistory(true)
        analyzeWithFake(vm)
        withTimeout(10_000) { c.db.dao().analysisCount().first { it == 1 } }
        assertTrue("encrypted photo stored", c.images.count() >= 1)
        deleteEverything(vm, alsoModel = false)
        assertEquals(0, c.db.dao().analysisCount().first())
        assertEquals(0, c.images.count())
    }

    /** A10: every clickable element on the result screen is ≥ 48 dp in both dimensions (touch target), at font scale 1.5. */
    @Test fun resultTouchTargetsAndLargeFont() {
        assumeTrue(app.container.cv.available)
        val vm = SessionViewModel(app)
        analyzeWithFake(vm)
        var density = 0f
        compose.setContent {
            val d = androidx.compose.ui.platform.LocalDensity.current
            androidx.compose.runtime.CompositionLocalProvider(androidx.compose.ui.platform.LocalDensity provides Density(d.density, 1.5f)) {
                density = d.density
                SkinNovaTheme(false) { ResultScreen(vm, {}, {}, {}, {}) }
            }
        }
        val list = compose.onNodeWithTag(RESULT_LIST)
        list.performScrollToNode(hasText(s(R.string.disclaimer)))
        compose.onNodeWithText(s(R.string.disclaimer)).assertIsDisplayed()   // nothing clipped away at 1.5×
        val minPx = 48 * density - 1
        // a lazy list composes only the rows on screen: walk it from the top, one screenful at a time, and check every
        // clickable seen. The node's own size: boundsInRoot is clipped to the visible screen, so off-screen buttons read as 0×0
        list.performScrollToIndex(0)
        val small = linkedSetOf<String>(); var sawEnd = false; var steps = 0
        val step = list.fetchSemanticsNode().size.height * 0.7f
        while (true) {
            compose.onAllNodes(hasClickAction()).fetchSemanticsNodes().filter { n -> n.size.width < minPx || n.size.height < minPx }.forEach { n ->
                val label = n.config.getOrNull(SemanticsProperties.Text)?.joinToString { it.text }
                    ?: n.config.getOrNull(SemanticsProperties.ContentDescription)?.joinToString() ?: "?"
                small += "$label ${(n.size.width / density).toInt()}x${(n.size.height / density).toInt()}dp"
            }
            if (compose.onAllNodesWithText(s(R.string.disclaimer)).fetchSemanticsNodes().isNotEmpty()) sawEnd = true
            val before = list.fetchSemanticsNode().config[SemanticsProperties.VerticalScrollAxisRange].value()
            list.performSemanticsAction(SemanticsActions.ScrollBy) { it(0f, step) }; compose.waitForIdle()
            if (list.fetchSemanticsNode().config[SemanticsProperties.VerticalScrollAxisRange].value() <= before || ++steps > 80) break
        }
        assertTrue("the walk reached the end of the result ($steps screens)", sawEnd)
        assertTrue("touch targets below 48 dp: $small", small.isEmpty())
    }
}

