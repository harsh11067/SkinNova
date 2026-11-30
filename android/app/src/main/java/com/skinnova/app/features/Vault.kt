package com.skinnova.app.features

import android.content.Context
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import com.skinnova.app.model.SnJson
import kotlinx.serialization.builtins.ListSerializer
import java.io.File
import java.security.KeyStore
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec

/** Health-worker register on disk: AES-256-GCM, key in the Android Keystore, written to a temp file first so that a crash never leaves half a register. */
class FieldStore(ctx: Context) {
    private val f = File(ctx.filesDir, "field_register.enc"); private val alias = "skinnova_field_v1"
    private fun key(): SecretKey {
        val ks = KeyStore.getInstance("AndroidKeyStore").apply { load(null) }
        (ks.getEntry(alias, null) as? KeyStore.SecretKeyEntry)?.let { return it.secretKey }
        return KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, "AndroidKeyStore").apply {
            init(KeyGenParameterSpec.Builder(alias, KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT).setBlockModes(KeyProperties.BLOCK_MODE_GCM).setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE).setKeySize(256).build()) }.generateKey()
    }
    private val ser = ListSerializer(Patient.serializer())
    @Synchronized fun all(): List<Patient> {
        if (!f.isFile) return emptyList()
        val b = f.readBytes(); val c = Cipher.getInstance("AES/GCM/NoPadding").apply { init(Cipher.DECRYPT_MODE, key(), GCMParameterSpec(128, b, 0, 12)) }
        return SnJson.decodeFromString(ser, String(c.doFinal(b, 12, b.size - 12)))
    }
    @Synchronized fun save(l: List<Patient>) {
        val c = Cipher.getInstance("AES/GCM/NoPadding").apply { init(Cipher.ENCRYPT_MODE, key()) }; val t = File(f.path + ".tmp")
        t.outputStream().use { it.write(c.iv); it.write(c.doFinal(SnJson.encodeToString(ser, l).toByteArray())); it.fd.sync() }
        check(t.renameTo(f)) { "register not saved" }
    }
    @Synchronized fun add(p: Patient) { val l = all(); require(l.none { it.code == p.code && it.at == p.at }); save(l + p) }
    @Synchronized fun update(code: String, at: Long, g: (Patient) -> Patient) = save(all().map { if (it.code == code && it.at == at) g(it) else it })
    @Synchronized fun clear() { f.delete() }
}
