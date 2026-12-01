package com.skinnova.app.ml

import android.content.Context
import com.skinnova.app.model.CvScore
import com.skinnova.app.model.SnJson
import kotlinx.serialization.Serializable
import org.tensorflow.lite.Interpreter
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

@Serializable data class BigModel(val file: String, val size: Int, val bytes: Long, val sha256: String, val temperature: Double)
/** assets/cv/big.json (ml/eval/big_app.py): the two large photo models this build accepts, their calibration and the selective thresholds measured for the pair. */
@Serializable data class BigSpec(val version: Int, val classes: List<String>, val t_leaf: Double?, val t_group: Double?, val models: List<BigModel>)

/** Pure parts (JVM-tested). */
object BigMath {
    const val SUSPICIOUS = "suspicious_lesion"; const val FLAG = 0.15
    /** Temperature on probabilities: softmax(log p / T), twin of ml/eval/big_app.temper. */
    fun temper(p: FloatArray, t: Double): DoubleArray { require(t > 0 && p.all { it.isFinite() && it >= 0 }); val l = DoubleArray(p.size) { Math.log(p[it].toDouble().coerceIn(1e-12, 1.0)) / t }; val m = l.max(); val e = DoubleArray(p.size) { Math.exp(l[it] - m) }; val s = e.sum(); return DoubleArray(p.size) { e[it] / s } }
    fun blend(ps: List<DoubleArray>): DoubleArray { require(ps.isNotEmpty() && ps.all { it.size == ps[0].size }); return DoubleArray(ps[0].size) { i -> ps.sumOf { it[i] } / ps.size } }
    /** The advice and its messages can only grow when the pair answers: never below what the app's own model and the rules gave for the same photo and answers. */
    fun atLeast(r: com.skinnova.app.model.FinalResult, least: com.skinnova.app.model.Tier, messages: List<String>): com.skinnova.app.model.FinalResult {
        val t = com.skinnova.app.model.Tier.parse(r.finalTier) ?: com.skinnova.app.model.Tier.LOW; val m = (r.ruleMessages + messages).distinct(); if (least <= t) return if (m == r.ruleMessages) r else r.copy(ruleMessages = m)
        return r.copy(finalTier = least.name, ruleMessages = m, output = r.output.copy(triage = r.output.triage.copy(tier = least.name)), tierParts = if (r.tierParts.isEmpty()) r.tierParts else r.tierParts + (WhyTier.PHOTO to least.name))
    }
    /** The pair needs about 0.9 GB at its peak (measured 863 MB): with less than this much free memory the idle language model gives way first. */
    const val NEED_MB = 1800
    fun releaseFirst(freeMb: Long) = freeMb < NEED_MB
    /** The pair may add a cancer alert and never remove one: when only the app's own model reaches the rule's threshold, its value is what the rules read. Other classes are untouched. */
    fun guard(pair: List<CvScore>, app: List<CvScore>): List<CvScore> {
        val a = app.firstOrNull { it.key == SUSPICIOUS }?.p ?: return pair; val b = pair.firstOrNull { it.key == SUSPICIOUS }?.p ?: return pair
        return if (a >= FLAG && b < FLAG) pair.map { if (it.key == SUSPICIOUS) it.copy(p = a) else it }.sortedByDescending { it.p } else pair
    }
}

/** Two large photo models (about 400 MB) kept in the app's private storage, optional. One after the other, each closed again before the next: the peak stays near one model. Anything wrong with a file → not available, and the app's own model is used. */
class BigPair(private val ctx: Context, private val oldKeys: List<String>, private val own: () -> CvPreprocess?) {
    val spec: BigSpec? by lazy { runCatching { SnJson.decodeFromString(BigSpec.serializer(), ctx.assets.open("cv/big.json").bufferedReader().readText()) }.getOrNull() }
    private val dir = File(ctx.filesDir, "cvbig")
    private fun ok(m: BigModel) = File(dir, m.file).let { it.isFile && it.length() == m.bytes && File(dir, m.file + ".sha256").let { s -> s.isFile && s.readText() == m.sha256 } }
    val available: Boolean get() = spec?.let { s -> s.models.isNotEmpty() && s.models.all(::ok) } ?: false

    /** Takes over files put into Android/data/<app>/files/cvbig: hash checked while copying into private storage; a wrong or incomplete file is never installed. Returns true when both models are ready. */
    @Synchronized fun scan(): Boolean {
        val s = spec ?: return false; val src = File(ctx.getExternalFilesDir(null) ?: return available, "cvbig")
        for (m in s.models) {
            val f = File(src, m.file); if (ok(m) || !f.isFile || f.length() != m.bytes) continue
            dir.mkdirs(); if (dir.usableSpace < m.bytes + 300_000_000L) continue
            val part = File(dir, m.file + ".part"); val md = java.security.MessageDigest.getInstance("SHA-256")
            val done = runCatching { f.inputStream().use { i -> part.outputStream().use { o -> val b = ByteArray(1 shl 20); while (true) { val n = i.read(b); if (n < 0) break; md.update(b, 0, n); o.write(b, 0, n) }; o.fd.sync() } } }.isSuccess
            if (done && md.digest().joinToString("") { "%02x".format(it) } == m.sha256 && part.renameTo(File(dir, m.file))) { File(dir, m.file + ".sha256").writeText(m.sha256); f.delete() } else part.delete()
        }
        return available
    }
    fun remove() { dir.deleteRecursively() }

    /** Leaf probabilities of the pair, or null when it cannot run (missing, damaged, out of memory, cancelled): the caller then keeps the app's own answer. */
    @Synchronized fun run(src: Rgb, stop: () -> Boolean = { false }): DoubleArray? {
        val s = spec ?: return null; if (!available) return null
        return try {
            val ps = ArrayList<DoubleArray>()
            for (m in s.models) {
                if (stop()) return null
                val x = CvClassifier.preprocess(src, CvPreprocess(m.size, listOf(0f, 0f, 0f), listOf(1f, 1f, 1f), 1.0, emptyList())); val buf = ByteBuffer.allocateDirect(x.size * 4).order(ByteOrder.nativeOrder()); buf.asFloatBuffer().put(x)
                val out = Array(1) { FloatArray(s.classes.size) }; val it = Interpreter(File(dir, m.file), Interpreter.Options().setNumThreads(2))
                try { it.run(buf, out) } finally { it.close() }
                require(Math.abs(out[0].sum() - 1f) < 0.02f); ps += BigMath.temper(out[0], m.temperature)
            }
            BigMath.blend(ps)
        } catch (e: Exception) { null } catch (e: OutOfMemoryError) { null }
    }

    /** The pair's answer in the app's terms. [app] = the app model's own answer for the same photo (its signs are kept; its cancer alert can only be added to). */
    fun answer(src: Rgb, app: CvOut, stop: () -> Boolean = { false }): CvOut? {
        val s = spec ?: return null; val o = own()?.takeIf { it.classes == s.classes }?.old ?: return null; val p = run(src, stop) ?: return null; val named = s.classes.mapIndexed { i, c -> c to p[i] }.toMap()
        return CvOut(BigMath.guard(V4View.oldScores(named, o, oldKeys).sortedByDescending { it.p }, app.scores), app.pSkin, named.map { CvScore(it.key, it.value) }.sortedByDescending { it.p }, app.concepts)
    }
    companion object { const val NAME = "big" }
}
