package com.skinnova.app.packs

import com.skinnova.app.ml.CvPreprocess
import com.skinnova.app.ml.V4View
import com.skinnova.app.model.SnJson
import kotlinx.serialization.Serializable
import java.io.File
import java.io.InputStream
import java.security.KeyFactory
import java.security.MessageDigest
import java.security.Signature
import java.security.spec.X509EncodedKeySpec
import java.util.zip.ZipInputStream

/** Photo-model update without a new app (plan_v5 §4.5). A pack is a zip: manifest.json, manifest.sig (ECDSA P-256 over the manifest bytes), model.tflite, preprocess.json.
 *  Installed only if: signed by the project's key, hashes match, the ladder and the parity check passed, it is newer, and this app has a name for every class. The previous pack is kept for rollback. */
@Serializable
data class PackManifest(val format: Int, val version: Int, val tag: String, val model_sha256: String, val preprocess_sha256: String, val ladder_passed: Boolean, val parity_passed: Boolean, val min_app: Int, val created: String = "")

/** Version of the photo model that ships inside the app; a pack must be newer. Raise it with every built-in model. */
const val BUILT_IN_VERSION = 1

object ModelPack {
    enum class Err { NOT_A_PACK, TOO_LARGE, BAD_SIGNATURE, BAD_HASH, NOT_PROVEN, NOT_NEWER, NEEDS_NEWER_APP, BROKEN_MODEL_INFO }
    class PackException(val err: Err) : Exception(err.name)
    class Pack(val manifest: PackManifest, val model: ByteArray, val preprocess: ByteArray)

    const val MAX = 80_000_000L
    private val NAMES = setOf("manifest.json", "manifest.sig", "model.tflite", "preprocess.json")
    private fun sha(b: ByteArray) = MessageDigest.getInstance("SHA-256").digest(b).joinToString("") { "%02x".format(it) }

    private fun unzip(input: InputStream): Map<String, ByteArray> {
        val out = HashMap<String, ByteArray>(); var total = 0L
        ZipInputStream(input).use { z ->
            while (true) {
                val e = z.nextEntry ?: break
                if (e.name !in NAMES || e.name in out) throw PackException(Err.NOT_A_PACK)          // exact names only: no paths, no extras, no duplicates
                val o = java.io.ByteArrayOutputStream(); val buf = ByteArray(65536)
                while (true) { val n = z.read(buf); if (n < 0) break; total += n; if (total > MAX) throw PackException(Err.TOO_LARGE); o.write(buf, 0, n) }
                out[e.name] = o.toByteArray()
            }
        }
        if (out.keys != NAMES) throw PackException(Err.NOT_A_PACK)
        return out
    }

    /** Pure: every check happens before anything is written. [publicKey] = X.509 DER. [known] = classes this app can name; [groupsKnown] likewise. */
    fun verify(input: InputStream, publicKey: ByteArray, installedVersion: Int, appVersion: Int, oldKeys: List<String>, known: (String) -> Boolean, groupsKnown: (String) -> Boolean): Pack {
        val f = try { unzip(input) } catch (e: PackException) { throw e } catch (e: Exception) { throw PackException(Err.NOT_A_PACK) }
        val m = f.getValue("manifest.json")
        val ok = try { Signature.getInstance("SHA256withECDSA").run { initVerify(KeyFactory.getInstance("EC").generatePublic(X509EncodedKeySpec(publicKey))); update(m); verify(f.getValue("manifest.sig")) } } catch (e: Exception) { false }
        if (!ok) throw PackException(Err.BAD_SIGNATURE)                                              // nothing in the manifest is believed before this line
        val man = try { SnJson.decodeFromString(PackManifest.serializer(), String(m)) } catch (e: Exception) { throw PackException(Err.NOT_A_PACK) }
        if (man.format != 1) throw PackException(Err.NEEDS_NEWER_APP)
        if (sha(f.getValue("model.tflite")) != man.model_sha256 || sha(f.getValue("preprocess.json")) != man.preprocess_sha256) throw PackException(Err.BAD_HASH)
        if (!man.ladder_passed || !man.parity_passed) throw PackException(Err.NOT_PROVEN)
        if (man.version <= installedVersion) throw PackException(Err.NOT_NEWER)
        if (man.min_app > appVersion) throw PackException(Err.NEEDS_NEWER_APP)
        val pre = try { SnJson.decodeFromString(CvPreprocess.serializer(), String(f.getValue("preprocess.json"))) } catch (e: Exception) { throw PackException(Err.BROKEN_MODEL_INFO) }
        try { V4View.checkMap(pre.old ?: throw IllegalArgumentException(), pre.classes, oldKeys); require(pre.groups.keys == pre.classes.toSet() && pre.size in 64..1024 && pre.model_sha256 == man.model_sha256 && pre.temperature > 0 && pre.temperature.isFinite()) }
        catch (e: IllegalArgumentException) { throw PackException(Err.BROKEN_MODEL_INFO) }
        if (!pre.classes.all(known) || !pre.groups.values.all(groupsKnown)) throw PackException(Err.NEEDS_NEWER_APP)
        return Pack(man, f.getValue("model.tflite"), f.getValue("preprocess.json"))
    }
}

/** Installed packs: dir/<version>/{model.tflite,preprocess.json} and dir/current. Written to a temp folder and renamed, so a crash never leaves half a pack in use. */
class PackStore(private val dir: File) {
    private val cur get() = File(dir, "current")
    fun versions(): List<Int> = dir.listFiles()?.filter { it.isDirectory && File(it, "ok").isFile }?.mapNotNull { it.name.toIntOrNull() }?.sorted() ?: emptyList()
    /** 0 = the model inside the app. */
    fun current(): Int = runCatching { cur.readText().trim().toInt() }.getOrDefault(0).let { if (it in versions()) it else 0 }
    fun file(name: String): File? = current().takeIf { it > 0 }?.let { File(File(dir, it.toString()), name) }
    private fun point(v: Int) { dir.mkdirs(); val t = File(dir, "current.tmp"); t.writeText(v.toString()); check(t.renameTo(cur)) { "pack pointer" } }

    @Synchronized fun install(p: ModelPack.Pack) {
        val before = current(); val d = File(dir, p.manifest.version.toString()); val t = File(dir, "tmp"); t.deleteRecursively(); check(t.mkdirs())
        File(t, "model.tflite").writeBytes(p.model); File(t, "preprocess.json").writeBytes(p.preprocess); File(t, "ok").writeText(p.manifest.model_sha256)
        d.deleteRecursively(); check(t.renameTo(d)) { "pack not saved" }; point(p.manifest.version)
        versions().filter { it != p.manifest.version && it != before }.forEach { File(dir, it.toString()).deleteRecursively() }      // keep one previous pack
    }
    /** Previous pack, or the model inside the app. Returns the version now in use. */
    @Synchronized fun rollback(): Int { val v = versions().filter { it < current() }.maxOrNull() ?: 0; point(v); return v }
    @Synchronized fun clear() { dir.deleteRecursively() }
}
