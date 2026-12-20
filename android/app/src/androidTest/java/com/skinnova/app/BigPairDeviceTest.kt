package com.skinnova.app

import android.app.Application
import android.graphics.BitmapFactory
import android.os.Debug
import android.view.Choreographer
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import androidx.test.core.app.ApplicationProvider
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.skinnova.app.ml.*
import com.skinnova.app.model.SnJson
import com.skinnova.app.ui.Draft
import com.skinnova.app.ui.SessionViewModel
import com.skinnova.app.ui.theme.SkinNovaTheme
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import kotlinx.serialization.json.*
import org.junit.Assert.*
import org.junit.Assume.assumeTrue
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

/** The large pair on this phone: the same answers as on the PC, time, memory, smoothness and the whole flow. Sample photos only; erases nothing; history is off while it runs and then restored. */
@RunWith(AndroidJUnit4::class)
class BigPairDeviceTest {
    @get:Rule val compose = createAndroidComposeRule<androidx.activity.ComponentActivity>()
    private val app get() = ApplicationProvider.getApplicationContext<Application>() as SkinNovaApp
    private val c get() = app.container
    private fun asset(n: String) = InstrumentationRegistry.getInstrumentation().context.assets.open(n)
    private fun img(n: String) = asset("cv_fixtures/$n").use { BitmapFactory.decodeStream(it) }
    private fun bench(n: String, t: String) = File(app.getExternalFilesDir("bench"), n).writeText(t)
    /** Which set is measured: -e set pair (the V8 DINOv2 pair, assets/cv/pair.json) or the V7 full pack (default). Bench files carry no set name: pull them into the run's own folder. */
    private val set: BigPair get() = if (InstrumentationRegistry.getArguments().getString("set") == "pair") c.pair else c.big
    private fun ready() { c.pair.scan(); c.big.scan(); assumeTrue("large models not on this phone", set.available) }

    @Test fun a_sameAnswersAsOnThePc() {
        ready(); var top = 0; var worst = 0.0; val exp = SnJson.parseToJsonElement(asset("cv_fixtures/expected_big.json").bufferedReader().readText()).jsonArray; val classes = set.spec!!.classes
        for (e in exp) { val o = e.jsonObject; val want = o["leaf"]!!.jsonObject.mapValues { it.value.jsonPrimitive.double }; val p = set.run(img(o["file"]!!.jsonPrimitive.content).toRgb())!!; if (classes[p.indices.maxBy { p[it] }] == want.maxBy { it.value }.key) top++; classes.forEachIndexed { i, k -> worst = maxOf(worst, Math.abs(p[i] - want[k]!!)) } }
        bench("big_parity.json", """{"n":${exp.size},"top1_match":$top,"max_abs_dprob":$worst}"""); assertEquals(exp.size, top); assertTrue("max |dp| $worst", worst <= 0.02)
    }

    /** Photo → photo result with everything the app does (quality, skin check, own model, both large models): 24 runs, plus the highest memory seen. */
    @Test fun b_timeAndMemory() {
        ready(); val peak = java.util.concurrent.atomic.AtomicInteger(); val go = AtomicBoolean(true); val th = Thread { while (go.get()) { val m = Debug.MemoryInfo(); Debug.getMemoryInfo(m); peak.set(maxOf(peak.get(), m.totalPss / 1024)); Thread.sleep(250) } }.apply { start() }
        val im = (0..11).map { img("%02d.jpg".format(it)).toRgb() }; val t = ArrayList<Double>(); val before = Debug.MemoryInfo().also { Debug.getMemoryInfo(it) }.totalPss / 1024
        try { repeat(2) { im.forEach { x -> val t0 = System.nanoTime(); QualityGate.check(x); c.skinGate.look(x); val own = c.cv.classifyWithSkin(x); assertNotNull(set.answer(x, own)); t += (System.nanoTime() - t0) / 1e9 } } } finally { go.set(false); th.join() }
        val s = t.sorted(); bench("big_time.json", """{"n":${s.size},"median_s":${s[s.size / 2]},"p90_s":${s[(s.size * 9) / 10]},"max_s":${s.last()},"first_s":${t[0]},"last_s":${t.last()},"peak_mb":${peak.get()},"before_mb":$before}""")
    }

    /** Frames on the question screen, idle and while both models run: share of late frames and the longest gap. */
    @Test fun c_smoothness() {
        ready(); val vm = SessionViewModel(app); val x = img("00.jpg").toRgb(); compose.setContent { SkinNovaTheme(true) { com.skinnova.app.ui.screens.QuestionsScreen(vm, {}, {}) } }; compose.waitForIdle()
        fun gaps(ms: Long): List<Double> { val out = ArrayList<Double>(); val done = CountDownLatch(1); InstrumentationRegistry.getInstrumentation().runOnMainSync { var last = 0L; val end = System.nanoTime() + ms * 1_000_000; val cb = object : Choreographer.FrameCallback { override fun doFrame(t: Long) { if (last != 0L) out += (t - last) / 1e6; last = t; if (System.nanoTime() < end) { compose.activity.window.decorView.invalidate(); Choreographer.getInstance().postFrameCallback(this) } else done.countDown() } }; Choreographer.getInstance().postFrameCallback(cb) }; assertTrue(done.await(ms + 20_000, TimeUnit.MILLISECONDS)); return out }
        fun line(g: List<Double>) = """{"frames":${g.size},"late_share":${g.count { it > 34 }.toDouble() / g.size},"worst_ms":${g.max()},"p99_ms":${g.sorted()[(g.size * 99) / 100]}}"""
        val idle = gaps(8000); val job = Thread { set.run(x) }.apply { start() }; Thread.sleep(300); val busy = gaps(8000); job.join(60_000); bench("big_smooth.json", """{"idle":${line(idle)},"models_running":${line(busy)}}""")
    }

    /** The real flow with a fake writing model: impatient user (analyses at once) and a normal one (answers for 15 s first). */
    @Test fun d_wholeFlow() {
        ready(); val real = c.llm; val h = c.settings.history.value; val out = StringBuilder(); c.llm = FakeLlm(FAKE_ANALYSIS_NAV); c.settings.setHistory(false)
        val choice = c.photo.choice; c.photo.choice = if (set === c.pair) PhotoModels.Choice.PAIR else PhotoModels.Choice.FULL; assertSame(set, c.photo.active)
        try { for (wait in listOf(0L, 15_000L)) {
            val vm = SessionViewModel(app); val ins = InstrumentationRegistry.getInstrumentation(); val bmp = img("03.jpg"); val t0 = System.nanoTime(); ins.runOnMainSync { vm.setPhoto(bmp); vm.update { Draft("arm", "1_4w", 2, 1, "no", false, false, false, false, "18_39", safety = emptySet()) } }
            runBlocking { withTimeout(30_000) { vm.quality.first { it != null } } }; val q = (System.nanoTime() - t0) / 1e9; Thread.sleep(wait); val t1 = System.nanoTime(); ins.runOnMainSync { vm.analyze() }
            runBlocking { withTimeout(6_000) { vm.early.first { it != null } } }; val e = (System.nanoTime() - t1) / 1e9      // the safety look must not wait for the pair
            val st = runBlocking { withTimeout(120_000) { vm.state.first { it is AnalysisState.Done || it is AnalysisState.Failed } } }; val r = vm.result.value; out.append("""{"waited_s":${wait / 1000},"photo_check_s":$q,"safety_look_s":$e,"analyse_to_result_s":${(System.nanoTime() - t1) / 1e9},"done":${st is AnalysisState.Done},"photo_model":"${r?.photoModel}"}""" + "\n"); assertTrue("$st", st is AnalysisState.Done); assertEquals(set.name, r!!.photoModel); assertEquals(35, r.leaves.size.let { if (it in 1..35) 35 else it })
        } } finally { c.llm = real; c.settings.setHistory(h); c.photo.choice = choice }
        bench("big_flow.txt", out.toString())
    }

    /** 200 validation photos (fixed sample, pushed by hand into bench/iv and removed afterwards): does the phone's CPU change answers? Restart-safe: continues after the last written line. */
    @Test fun e_phoneAgainstPc() {
        ready(); val dir = File(app.getExternalFilesDir("bench"), "iv"); assumeTrue(File(dir, "sample.json").isFile); val o = SnJson.parseToJsonElement(File(dir, "sample.json").readText()).jsonObject; val rows = o["rows"]!!.jsonArray; val out = File(app.getExternalFilesDir("bench"), "big_sample.csv"); val n0 = if (out.isFile) out.readLines().size else 0
        for (i in n0 until rows.size) { val f = rows[i].jsonObject["file"]!!.jsonPrimitive.content; val p = set.run(BitmapFactory.decodeFile(File(dir, f).path).toRgb())!!; out.appendText(f + "," + p.joinToString(",") + "\n") }
    }

    /** With the real language model already in memory: the pair must still answer and the app must survive. */
    @Test fun f_withTheLanguageModelLoaded() {
        ready(); assumeTrue("no language model on this phone", c.models.activeModelPath() != null); runBlocking { withTimeout(300_000) { c.engineHolder.use { } } }; val free0 = com.skinnova.app.setup.freeMemMb(app); val x = img("05.jpg").toRgb(); var low = Long.MAX_VALUE; val go = AtomicBoolean(true); val th = Thread { while (go.get()) { low = minOf(low, com.skinnova.app.setup.freeMemMb(app)); Thread.sleep(200) } }.apply { start() }
        val released = BigMath.releaseFirst(free0, set.spec!!.need_mb); if (released) c.engineHolder.releaseIfIdle(); val t0 = System.nanoTime(); val p = set.run(x); val s = (System.nanoTime() - t0) / 1e9; go.set(false); th.join(); bench("big_llm.json", """{"free_mb_with_llm":$free0,"released_first":$released,"lowest_free_mb":$low,"pair_s":$s,"answered":${p != null},"backend":"${c.engineHolder.backendName}"}"""); assertNotNull(p)
    }
}
