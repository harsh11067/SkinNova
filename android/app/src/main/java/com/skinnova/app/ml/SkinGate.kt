package com.skinnova.app.ml

import android.content.Context
import com.skinnova.app.model.SnJson
import kotlinx.serialization.Serializable
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import kotlin.math.exp

/** assets/cv/skin_gate.json — written by ml/cv/export_gate.py together with skin_gate.tflite (rules SG1–SG3, decisions 2026-11-29). */
@Serializable
data class SkinGateSpec(val size: Int, val map: Int, val mean: List<Float>, val std: List<Float>, val t_block: Double, val t_pass: Double, val model_sha256: String = "")

enum class SkinVerdict { SKIN, UNSURE, NOT_SKIN }

/** [p] = p(close photo of skin); [map] = row-major skin probabilities per cell of the centre square. */
class SkinLook(val p: Double, val map: FloatArray, val side: Int, val verdict: SkinVerdict) {
    /** Share of the centre square that is skin. */
    val coverage: Double get() = map.count { it > 0.5f }.toDouble() / map.size
}

/** Skin detector: is this a photo of skin, and where is the skin? (ml/cv/gate3.py). Below t_block no result is produced at all. */
class SkinGateModel(private val ctx: Context) {
    val spec: SkinGateSpec? by lazy {
        runCatching { SnJson.decodeFromString(SkinGateSpec.serializer(), ctx.assets.open("cv/skin_gate.json").bufferedReader().readText()) }.getOrNull()
    }
    val available: Boolean get() = spec != null && runCatching { ctx.assets.openFd("cv/skin_gate.tflite").close() }.isSuccess
    private val interpreter: Interpreter by lazy {
        val fd = ctx.assets.openFd("cv/skin_gate.tflite")
        Interpreter(FileInputStream(fd.fileDescriptor).channel.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength), Interpreter.Options().setNumThreads(2))
    }

    @Synchronized
    fun look(src: Rgb): SkinLook {
        val s = spec!!
        val x = CvClassifier.preprocess(src, CvPreprocess(s.size, s.mean, s.std, 1.0, emptyList()))
        val buf = ByteBuffer.allocateDirect(x.size * 4).order(ByteOrder.nativeOrder()); buf.asFloatBuffer().put(x)
        val n = s.map * s.map
        val mapBuf = ByteBuffer.allocateDirect(n * 4).order(ByteOrder.nativeOrder()); val img = ByteBuffer.allocateDirect(4).order(ByteOrder.nativeOrder())
        // TFLite does not guarantee the output order: tell the two apart by size
        val outs = HashMap<Int, Any>()
        for (i in 0 until interpreter.outputTensorCount) outs[i] = if (interpreter.getOutputTensor(i).numElements() == 1) img else mapBuf
        interpreter.runForMultipleInputsOutputs(arrayOf<Any>(buf), outs)
        mapBuf.rewind(); img.rewind()
        val p = sig(img.float)
        val m = FloatArray(n) { sig(mapBuf.float).toFloat() }
        return SkinLook(p, m, s.map, verdict(p, s.t_block, s.t_pass))
    }

    companion object {
        private fun sig(v: Float) = 1.0 / (1.0 + exp(-v.toDouble()))
        fun verdict(p: Double, block: Double, pass: Double) = when { p < block -> SkinVerdict.NOT_SKIN; p < pass -> SkinVerdict.UNSURE; else -> SkinVerdict.SKIN }
    }
}
