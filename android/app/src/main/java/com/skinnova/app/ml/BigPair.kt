package com.skinnova.app.ml

import android.content.Context
import com.skinnova.app.model.CvScore
import com.skinnova.app.model.SnJson
import kotlinx.serialization.Serializable
import org.tensorflow.lite.Interpreter
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** [url]: where people can download the file (a GitHub release asset); the app only opens it in the browser, it never downloads. */
@Serializable data class BigModel(val file: String, val size: Int, val bytes: Long, val sha256: String, val temperature: Double, val url: String = "")
/** assets/cv/<pack>.json (ml/eval/big_app.py): one set of photo models (big.json = the V7 full pack, pair.json = the V8 DINOv2 pair), their calibration and the selective
 * thresholds measured for them. From the test phone (big_app --finish): [secs] median seconds per photo, [extra_mb] memory above the app, [need_mb] that plus 20 %
 * (with less free memory the idle language model gives way first). Null = not measured yet. */
@Serializable data class BigSpec(val version: Int, val classes: List<String>, val t_leaf: Double?, val t_group: Double?, val models: List<BigModel>, val need_mb: Int = BigMath.NEED_MB,
    val secs: Int? = null, val extra_mb: Int? = null)

/** Pure parts (JVM-tested). */
object BigMath {
    const val SUSPICIOUS = "suspicious_lesion"; const val FLAG = 0.15
    /** Temperature on probabilities: softmax(log p / T), twin of ml/eval/big_app.temper. */
    fun temper(p: FloatArray, t: Double): DoubleArray { require(t > 0 && p.all { it.isFinite() && it >= 0 }); val l = DoubleArray(p.size) { Math.log(p[it].toDouble().coerceIn(1e-12, 1.0)) / t }; val m = l.max(); val e = DoubleArray(p.size) { Math.exp(l[it] - m) }; val s = e.sum(); return DoubleArray(p.size) { e[it] / s } }
    fun blend(ps: List<DoubleArray>): DoubleArray { require(ps.isNotEmpty() && ps.all { it.size == ps[0].size }); return DoubleArray(ps[0].size) { i -> ps.sumOf { it[i] } / ps.size } }
    /** The advice and its messages can only grow when the pair answers: never below what the app's own model and the rules gave for the same photo and answers. */
    fun atLeast(r: com.skinnova.app.model.FinalResult, least: com.skinnova.app.model.Tier, messages: List<String>, leastKey: String? = null): com.skinnova.app.model.FinalResult {
        val t = com.skinnova.app.model.Tier.parse(r.finalTier) ?: com.skinnova.app.model.Tier.LOW; val m = (r.ruleMessages + messages).distinct(); if (least <= t) return if (m == r.ruleMessages) r else r.copy(ruleMessages = m)
        return r.copy(finalTier = least.name, ruleMessages = m, output = r.output.copy(triage = r.output.triage.copy(tier = least.name)), tierParts = if (r.tierParts.isEmpty()) r.tierParts else r.tierParts + (WhyTier.PHOTO to least.name) + listOfNotNull(leastKey?.let { WhyTier.PHOTO_KEY to it }, leastKey?.let { WhyTier.PHOTO_BY to "compact" }))
    }
    /** The pack needs about 1.5 GB above the app (measured 1,466 MB, reports/device/v7): with less than this much free memory the idle language model gives way first. */
    const val NEED_MB = 1800
    fun releaseFirst(freeMb: Long, need: Int = NEED_MB) = freeMb < need
    /** Which of the pack's files a picked file is: by its exact size (the pack's sizes are distinct, checked by a test); the hash decides after copying. */
    fun match(s: BigSpec, bytes: Long): BigModel? = s.models.firstOrNull { it.bytes == bytes }
    /** The pair may add a cancer alert and never remove one: when only the app's own model reaches the rule's threshold, its value is what the rules read. Other classes are untouched. */
    fun guard(pair: List<CvScore>, app: List<CvScore>): List<CvScore> {
        val a = app.firstOrNull { it.key == SUSPICIOUS }?.p ?: return pair; val b = pair.firstOrNull { it.key == SUSPICIOUS }?.p ?: return pair
        return if (a >= FLAG && b < FLAG) pair.map { if (it.key == SUSPICIOUS) it.copy(p = a) else it }.sortedByDescending { it.p } else pair
    }
}

/** The large photo models (the V7 pack: three files, about 620 MB) kept in the app's private storage, optional and switchable. One after the other, each closed again before the next: the peak stays near one model. Anything wrong with a file → not available, and the app's own model is used. */
class BigPair(private val ctx: Context, private val oldKeys: List<String>, private val own: () -> CvPreprocess?, private val specAsset: String = "cv/big.json", val name: String = NAME) {
    val spec: BigSpec? by lazy { runCatching { SnJson.decodeFromString(BigSpec.serializer(), ctx.assets.open(specAsset).bufferedReader().readText()) }.getOrNull() }
    private val dir = File(ctx.filesDir, "cvbig")      // shared by every set: the same file is kept once
    /** In this APK (assets/cv/<file>, stored uncompressed): its integrity is the APK's signature, so only the size is checked. */
    private val inApk = HashMap<String, Boolean>()
    fun bundled(m: BigModel): Boolean = synchronized(inApk) { inApk.getOrPut(m.file) { runCatching { ctx.assets.openFd("cv/${m.file}").use { it.length == m.bytes } }.getOrDefault(false) } }
    internal fun fileOk(m: BigModel) = File(dir, m.file).let { it.isFile && it.length() == m.bytes && File(dir, m.file + ".sha256").let { s -> s.isFile && s.readText() == m.sha256 } }
    fun ok(m: BigModel) = bundled(m) || fileOk(m)
    val available: Boolean get() = spec?.let { s -> s.models.isNotEmpty() && s.models.all(::ok) } ?: false
    /** How many of the set's files are ready (bundled or installed and verified; 0 when this build has no such set). */
    val installed: Int get() = spec?.models?.count(::ok) ?: 0
    /** The files still to download and import. */
    val missing: List<BigModel> get() = spec?.models?.filterNot(::ok).orEmpty()
    /** Bumped whenever an import or a removal changes what is available: screens collect it to redraw. */
    val changes = kotlinx.coroutines.flow.MutableStateFlow(0)
    internal fun changed() { changes.value = changes.value + 1 }

    /** Copy while hashing into private storage; installed only when the hash matches. A wrong or incomplete file is never installed. */
    internal fun install(m: BigModel, input: java.io.InputStream): Boolean {
        dir.mkdirs(); if (dir.usableSpace < m.bytes + 300_000_000L) return false
        val part = File(dir, m.file + ".part"); val md = java.security.MessageDigest.getInstance("SHA-256")
        val done = runCatching { part.outputStream().use { o -> val b = ByteArray(1 shl 20); while (true) { val n = input.read(b); if (n < 0) break; md.update(b, 0, n); o.write(b, 0, n) }; o.fd.sync() } }.isSuccess
        if (done && md.digest().joinToString("") { "%02x".format(it) } == m.sha256 && part.renameTo(File(dir, m.file))) { File(dir, m.file + ".sha256").writeText(m.sha256); return true }
        part.delete(); return false
    }

    /** Takes over files put into Android/data/<app>/files/cvbig (adb): same check as an import. Returns true when every model is ready. */
    @Synchronized fun scan(): Boolean {
        val s = spec ?: return false; val src = File(ctx.getExternalFilesDir(null) ?: return available, "cvbig")
        for (m in s.models) {
            val f = File(src, m.file); if (ok(m) || !f.isFile || f.length() != m.bytes) continue
            if (runCatching { f.inputStream().use { install(m, it) } }.getOrDefault(false)) f.delete()
        }
        return available
    }

    /** Result of an import: files installed (or already there), files that are not this pack's or failed their check, files skipped for lack of space. */
    data class Imported(val installed: Int, val wrong: Int, val noSpace: Int)

    /** Import files the user picked (system file picker): each is matched to a pack model by its exact size, then installed only if its SHA-256 matches. [onFile] gets (n, of) before each file. */
    @Synchronized fun import(uris: List<android.net.Uri>, onFile: (Int, Int) -> Unit = { _, _ -> }): Imported {
        val s = spec ?: return Imported(0, uris.size, 0); var good = 0; var wrong = 0; var space = 0
        uris.forEachIndexed { i, u ->
            onFile(i + 1, uris.size)
            val m = BigMath.match(s, sizeOf(ctx, u))
            when {
                m == null -> wrong++
                ok(m) -> good++
                dir.apply { mkdirs() }.usableSpace < m.bytes + 300_000_000L -> space++
                runCatching { ctx.contentResolver.openInputStream(u)!!.use { install(m, it) } }.getOrDefault(false) -> good++
                else -> wrong++
            }
        }
        changed(); return Imported(good, wrong, space)
    }
    companion object {
        const val NAME = "big"
        /** A picked file's size, without reading it. -1 when unknown. */
        fun sizeOf(ctx: Context, u: android.net.Uri): Long {
            val fd = runCatching { ctx.contentResolver.openAssetFileDescriptor(u, "r")?.use { it.length } }.getOrNull() ?: -1L
            if (fd >= 0) return fd
            return runCatching { ctx.contentResolver.query(u, arrayOf(android.provider.OpenableColumns.SIZE), null, null, null)?.use { c -> if (c.moveToFirst() && !c.isNull(0)) c.getLong(0) else -1L } }.getOrNull() ?: -1L
        }
    }
    /** Deletes the named installed files (never the bundled ones, which live in the APK). */
    fun removeFiles(files: Collection<String>) { files.forEach { File(dir, it).delete(); File(dir, "$it.sha256").delete(); File(dir, "$it.part").delete() }; changed() }
    /** Deletes this set's installed files. */
    fun remove() = removeFiles(spec?.models?.map { it.file }.orEmpty())
    /** Installed files nobody needs: not in any accepted set, or a copy of a file this APK carries. */
    fun cleanup(known: Map<String, BigModel>) {
        dir.listFiles()?.forEach { f ->
            val base = f.name.removeSuffix(".sha256").removeSuffix(".part"); val m = known[base]
            if (m == null || bundled(m)) f.delete()
        }
    }
    private fun open(m: BigModel, o: Interpreter.Options): Interpreter =
        if (fileOk(m)) Interpreter(File(dir, m.file), o)
        else ctx.assets.openFd("cv/${m.file}").use { a -> java.io.FileInputStream(a.fileDescriptor).channel.use { ch -> Interpreter(ch.map(java.nio.channels.FileChannel.MapMode.READ_ONLY, a.startOffset, a.declaredLength), o) } }

    /** Leaf probabilities of the pair, or null when it cannot run (missing, damaged, out of memory, cancelled): the caller then keeps the app's own answer. */
    @Synchronized fun run(src: Rgb, stop: () -> Boolean = { false }): DoubleArray? {
        val s = spec ?: return null; if (!available) return null
        return try {
            val ps = ArrayList<DoubleArray>()
            for (m in s.models) {
                if (stop()) return null
                val x = CvClassifier.preprocess(src, CvPreprocess(m.size, listOf(0f, 0f, 0f), listOf(1f, 1f, 1f), 1.0, emptyList())); val buf = ByteBuffer.allocateDirect(x.size * 4).order(ByteOrder.nativeOrder()); buf.asFloatBuffer().put(x)
                val out = Array(1) { FloatArray(s.classes.size) }; val it = open(m, Interpreter.Options().setNumThreads(2))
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
}
