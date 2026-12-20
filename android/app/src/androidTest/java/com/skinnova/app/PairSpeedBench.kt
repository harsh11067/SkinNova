package com.skinnova.app

import android.app.Application
import android.graphics.BitmapFactory
import androidx.test.core.app.ApplicationProvider
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.skinnova.app.ml.*
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.tensorflow.lite.Interpreter
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.concurrent.thread

/** Where the pair's ~10 s go on this phone, and what a faster way would change: the photo preparation, each model on the CPU
 *  (as the app runs it), both models at the same time, and each model on the GPU (LiteRT CompiledModel, fp16 and fp32) with its
 *  answers compared to the CPU's. Sample photos only; touches no user data. Writes bench/pair_speed.txt. */
@RunWith(AndroidJUnit4::class)
class PairSpeedBench {
    private val app get() = ApplicationProvider.getApplicationContext<Application>() as SkinNovaApp
    private val c get() = app.container
    private fun img(n: String) = InstrumentationRegistry.getInstrumentation().context.assets.open("cv_fixtures/$n").use { BitmapFactory.decodeStream(it) }
    private fun ms(t0: Long) = (System.nanoTime() - t0) / 1e6
    private fun med(v: List<Double>) = v.sorted()[v.size / 2].toInt()

    private fun cpu(file: String, x: FloatArray, n: Int, threads: Int = 2): FloatArray {
        val buf = ByteBuffer.allocateDirect(x.size * 4).order(ByteOrder.nativeOrder()); buf.asFloatBuffer().put(x)
        val out = Array(1) { FloatArray(n) }
        app.assets.openFd("cv/$file").use { a -> java.io.FileInputStream(a.fileDescriptor).channel.use { ch ->
            val it = Interpreter(ch.map(java.nio.channels.FileChannel.MapMode.READ_ONLY, a.startOffset, a.declaredLength), Interpreter.Options().setNumThreads(threads))
            try { it.run(buf, out) } finally { it.close() } } }
        return out[0]
    }

    @Test fun speed() {
        c.pair.scan(); assumeTrue("pair not in this APK", c.pair.available)
        val s = c.pair.spec!!; val n = s.classes.size; val log = StringBuilder()
        fun line(t: String) { log.append(t).append('\n'); File(app.getExternalFilesDir("bench"), "pair_speed.txt").writeText(log.toString()) }
        val ims = (0..4).map { img("%02d.jpg".format(it)).toRgb() }
        val pre = CvPreprocess(s.models[0].size, listOf(0f, 0f, 0f), listOf(1f, 1f, 1f), 1.0, emptyList())
        val tp = ims.map { x -> val t0 = System.nanoTime(); CvClassifier.preprocess(x, pre); ms(t0) }
        line("photo_size ${ims.map { "${it.w}x${it.h}" }} preprocess_ms median ${med(tp)} all ${tp.map { it.toInt() }}")
        val ta = ims.map { x -> val t0 = System.nanoTime(); c.pair.run(x); ms(t0) }
        line("app_pair_run_ms median ${med(ta)} all ${ta.map { it.toInt() }}")
        val xs = ims.map { CvClassifier.preprocess(it, pre) }
        for (m in s.models) for (th in listOf(2, 4)) {
            val t = xs.map { x -> val t0 = System.nanoTime(); cpu(m.file, x, n, th); ms(t0) }
            line("cpu ${m.file} threads=$th load+run_ms median ${med(t)}")
        }
        val tc = xs.map { x ->
            val t0 = System.nanoTime(); val ws = s.models.map { m -> thread { cpu(m.file, x, n) } }; ws.forEach { it.join() }; ms(t0)
        }
        line("cpu both_at_once_ms median ${med(tc)} all ${tc.map { it.toInt() }}")
        val ref = s.models.associate { m -> m.file to xs.map { cpu(m.file, it, n) } }
        for (prec in listOf(CompiledModel.GpuOptions.Precision.FP16, CompiledModel.GpuOptions.Precision.FP32)) for (m in s.models) {
            try {
                val o = CompiledModel.Options(Accelerator.GPU); o.gpuOptions = CompiledModel.GpuOptions(precision = prec)
                val t0 = System.nanoTime(); val cm = CompiledModel.create(app.assets, "cv/${m.file}", o); val load = ms(t0)
                val ins = cm.createInputBuffers(); val outs = cm.createOutputBuffers(); val t = ArrayList<Double>(); var worst = 0.0; var top = 0
                xs.forEachIndexed { i, x ->
                    val t1 = System.nanoTime(); ins[0].writeFloat(x); cm.run(ins, outs); val y = outs[0].readFloat(); t += ms(t1)
                    val r = ref.getValue(m.file)[i]; worst = maxOf(worst, y.indices.maxOf { k -> Math.abs(y[k] - r[k]).toDouble() })
                    if (y.indices.maxBy { y[it] } == r.indices.maxBy { r[it] }) top++
                }
                ins.forEach { it.close() }; outs.forEach { it.close() }; cm.close()
                line("gpu ${prec.name} ${m.file} load_ms ${load.toInt()} first_ms ${t[0].toInt()} median_ms ${med(t.drop(1))} top1_same ${top}/${xs.size} max_abs_dprob ${"%.4f".format(worst)}")
            } catch (e: Throwable) { line("gpu ${prec.name} ${m.file} FAILED ${e.javaClass.simpleName}: ${e.message?.take(160)}") }
        }
        line("done")
    }
}
