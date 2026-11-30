package com.skinnova.app

import com.skinnova.app.model.*
import com.skinnova.app.packs.*
import com.skinnova.app.packs.ModelPack.Err
import org.junit.Assert.*
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.io.File
import java.security.KeyPairGenerator
import java.security.MessageDigest
import java.security.Signature
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

class ModelPackTest {
    private val kp = KeyPairGenerator.getInstance("EC").apply { initialize(256) }.generateKeyPair(); private val other = KeyPairGenerator.getInstance("EC").apply { initialize(256) }.generateKeyPair()
    private val labels = SnJson.decodeFromString(Labels.serializer(), File("src/main/assets/labels.json").readText()); private val realPre = File("src/main/assets/cv/preprocess.json").readText()
    private fun sha(b: ByteArray) = MessageDigest.getInstance("SHA-256").digest(b).joinToString("") { "%02x".format(it) }
    private val model = ByteArray(5000) { (it * 7).toByte() }
    private fun pre(edit: (String) -> String = { it }) = edit(realPre.replace(Regex("\"model_sha256\": \"[0-9a-f]+\""), "\"model_sha256\": \"${sha(model)}\"")).toByteArray()
    private fun man(p: ByteArray, v: Int = 2, lad: Boolean = true, par: Boolean = true, minApp: Int = 1, fmt: Int = 1, ms: String = sha(model)) = SnJson.encodeToString(PackManifest.serializer(), PackManifest(fmt, v, "_x", ms, sha(p), lad, par, minApp)).toByteArray()
    private fun zip(vararg e: Pair<String, ByteArray>): ByteArray { val o = ByteArrayOutputStream(); ZipOutputStream(o).use { z -> e.forEach { z.putNextEntry(ZipEntry(it.first)); z.write(it.second); z.closeEntry() } }; return o.toByteArray() }
    private fun sign(b: ByteArray, k: java.security.PrivateKey = kp.private) = Signature.getInstance("SHA256withECDSA").run { initSign(k); update(b); sign() }
    private fun pack(p: ByteArray = pre(), m: ByteArray = man(p), sig: ByteArray = sign(m), mod: ByteArray = model) = zip("manifest.json" to m, "manifest.sig" to sig, "model.tflite" to mod, "preprocess.json" to p)
    private fun verify(b: ByteArray, installed: Int = 1, known: (String) -> Boolean = { com.skinnova.app.ui.components.leafNameRes(it) != null }) = ModelPack.verify(b.inputStream(), kp.public.encoded, installed, 3, labels.keys, known) { com.skinnova.app.ui.components.groupNameRes(it) != null }
    private fun err(b: ByteArray, installed: Int = 1): Err? = try { verify(b, installed); null } catch (e: ModelPack.PackException) { e.err }

    @Test fun goodPackIsAccepted() { val p = verify(pack()); assertEquals(2, p.manifest.version); assertArrayEquals(model, p.model) }
    @Test fun everyTamperedPackIsRefused() {
        val p = pre(); val m = man(p)
        assertEquals(Err.BAD_SIGNATURE, err(pack(sig = sign(m, other.private)))); assertEquals(Err.BAD_SIGNATURE, err(pack(m = man(p, v = 9), sig = sign(m)))); assertEquals(Err.BAD_SIGNATURE, err(pack(sig = ByteArray(0)))); assertEquals(Err.BAD_SIGNATURE, err(pack(sig = ByteArray(70) { 1 })))
        assertEquals(Err.BAD_HASH, err(pack(mod = model.copyOf().also { it[77] = (it[77] + 1).toByte() }))); assertEquals(Err.BAD_HASH, err(pack(p = p + " ".toByteArray(), m = m)))
        assertEquals(Err.NOT_A_PACK, err(ByteArray(100) { 3 })); assertEquals(Err.NOT_A_PACK, err(ByteArray(0))); assertEquals(Err.NOT_A_PACK, err(zip("manifest.json" to m, "manifest.sig" to sign(m), "model.tflite" to model)))
        assertEquals(Err.NOT_A_PACK, err(zip("manifest.json" to m, "manifest.sig" to sign(m), "model.tflite" to model, "preprocess.json" to p, "../evil" to model))); assertEquals(Err.NOT_A_PACK, err(zip("x/manifest.json" to m)))
    }
    @Test fun unprovenOldOrUnknownPacksAreRefused() {
        val p = pre(); assertEquals(Err.NOT_PROVEN, err(pack(m = man(p, lad = false)))); assertEquals(Err.NOT_PROVEN, err(pack(m = man(p, par = false)))); assertEquals(Err.NOT_NEWER, err(pack(), installed = 2)); assertEquals(Err.NOT_NEWER, err(pack(m = man(p, v = 1))))
        assertEquals(Err.NEEDS_NEWER_APP, err(pack(m = man(p, minApp = 4)))); assertEquals(Err.NEEDS_NEWER_APP, err(pack(m = man(p, fmt = 2))))
        assertEquals(Err.NEEDS_NEWER_APP, try { verify(pack(), known = { it != "tinea" }); null } catch (e: ModelPack.PackException) { e.err })
    }
    /** A signed pack that would break the safety rules is still refused: suspicious must map to itself, every class needs a family, hash must be the model's. */
    @Test fun signedButDangerousPacksAreRefused() {
        for (e in listOf<(String) -> String>({ it.replaceFirst(Regex("\"suspicious_lesion\": \"suspicious_lesion\""), "\"suspicious_lesion\": \"benign_lesion\"") }, { it.replaceFirst("\"tinea\": \"fungal\"", "\"tinee\": \"fungal\"") }, { realPre }, { it.replaceFirst(Regex("\"temperature\": [0-9.]+"), "\"temperature\": 0.0") }, { "{}" }, { "x" })) {
            val q = pre(e); assertFalse("edit had no effect", q.contentEquals(pre())); assertEquals(Err.BROKEN_MODEL_INFO, err(pack(p = q, m = man(q)))) }
    }
    @Test fun tooLargeIsRefusedWithoutReadingItAll() { assertEquals(Err.TOO_LARGE, err(zip("model.tflite" to ByteArray((ModelPack.MAX + 10).toInt())))) }
    @Test fun installKeepsOnePreviousAndRollsBack() {
        val d = kotlin.io.path.createTempDirectory("packs").toFile(); val s = PackStore(File(d, "p")); assertEquals(0, s.current()); assertNull(s.file("model.tflite"))
        fun v(n: Int) = ModelPack.Pack(PackManifest(1, n, "_x", "a", "b", true, true, 1), model, pre())
        s.install(v(2)); assertEquals(2, s.current()); s.install(v(3)); s.install(v(5)); assertEquals(listOf(3, 5), s.versions()); assertEquals(5, s.current()); assertArrayEquals(model, s.file("model.tflite")!!.readBytes())
        assertEquals(3, s.rollback()); assertEquals(3, s.current()); assertEquals(0, s.rollback()); assertEquals(0, s.current()); assertEquals(0, PackStore(File(d, "p")).current())
        File(File(d, "p"), "current").writeText("99"); assertEquals(0, s.current()); File(File(d, "p"), "7").mkdirs(); assertFalse(7 in s.versions()); File(File(d, "p"), "current").writeText("garbage"); assertEquals(0, s.current()); d.deleteRecursively()
    }
    @Test fun shippedPublicKeyIsARealP256Key() { val k = java.security.KeyFactory.getInstance("EC").generatePublic(java.security.spec.X509EncodedKeySpec(File("src/main/assets/cv/pack_pub.der").readBytes())) as java.security.interfaces.ECPublicKey; assertEquals(256, k.params.order.bitLength()) }

    /** Signed by scripts/make_pack.py's OpenSSL key (the fixture can never be installed: it says ladder_passed=false and has no model). */
    @Test fun opensslSignatureOfTheRealKeyVerifiesHere() {
        val m = javaClass.classLoader!!.getResource("pack_sig.json")!!.readBytes(); val s = javaClass.classLoader!!.getResource("pack_sig.der")!!.readBytes(); val pub = File("src/main/assets/cv/pack_pub.der").readBytes()
        fun e(man: ByteArray) = try { ModelPack.verify(zip("manifest.json" to man, "manifest.sig" to s, "model.tflite" to model, "preprocess.json" to pre()).inputStream(), pub, 0, 3, labels.keys, { true }, { true }); null } catch (x: ModelPack.PackException) { x.err }
        assertEquals(Err.BAD_HASH, e(m)); assertEquals(Err.BAD_SIGNATURE, e(m.copyOf().also { it[10] = (it[10] + 1).toByte() }))
    }
}
