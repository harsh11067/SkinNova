package com.skinnova.app

import android.app.Application
import android.os.Debug
import androidx.test.core.app.ApplicationProvider
import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.tensorflow.lite.Interpreter
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Time and memory of a large photo model on this phone (files in the app's bench folder, pushed by hand). Touches no user data. Writes bench/big_model.txt. */
@RunWith(AndroidJUnit4::class)
class BigModelBench {
    @Test fun timeEachModel() {
        val app = ApplicationProvider.getApplicationContext<Application>(); val dir = app.getExternalFilesDir("bench")!!; val models = dir.listFiles()?.filter { it.name.startsWith("big_") && it.name.endsWith(".tflite") }?.sortedBy { it.length() } ?: emptyList(); assumeTrue(models.isNotEmpty())
        val out = File(dir, "big_model.txt"); out.writeText("")
        for (f in models) for (th in listOf(4, 2)) {
            val t0 = System.nanoTime(); val it = Interpreter(f, Interpreter.Options().setNumThreads(th)); val load = (System.nanoTime() - t0) / 1e6
            val n = it.getInputTensor(0).numBytes(); val x = ByteBuffer.allocateDirect(n).order(ByteOrder.nativeOrder()); val rnd = java.util.Random(1); while (x.hasRemaining()) x.putFloat(rnd.nextFloat()); val y = ByteBuffer.allocateDirect(it.getOutputTensor(0).numBytes()).order(ByteOrder.nativeOrder())
            val t = (0 until 6).map { _ -> x.rewind(); y.rewind(); val s = System.nanoTime(); it.run(x, y); (System.nanoTime() - s) / 1e6 }
            val mi = Debug.MemoryInfo(); Debug.getMemoryInfo(mi); it.close(); val w = t.drop(1).sorted()
            out.appendText("${f.name} MB=${f.length() / 1_000_000} threads=$th load_ms=${load.toInt()} first_ms=${t[0].toInt()} median_ms=${w[2].toInt()} max_ms=${w.last().toInt()} pss_mb=${mi.totalPss / 1024}\n")
        }
    }
}
