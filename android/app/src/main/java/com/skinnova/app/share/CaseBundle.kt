package com.skinnova.app.share

import com.skinnova.app.model.FinalResult
import com.skinnova.app.model.SnJson
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.add
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import kotlinx.serialization.json.putJsonArray
import kotlinx.serialization.json.putJsonObject
import java.io.ByteArrayOutputStream
import java.security.MessageDigest
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

/** Case bundle v1 (plan_v5 §4.4): zip = case.json + photo. Read back by ml/common/case_bundle.py (tested both ways).
 *  Never contains: names, the free-text note (people type names there), the profile, any other history item. Made only after the consent screen. */
object CaseBundle {
    private val CODE = Regex("^[A-Z0-9-]{3,24}$")
    private fun utc(t: Long) = java.text.SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss'Z'", java.util.Locale.ROOT).apply { timeZone = java.util.TimeZone.getTimeZone("UTC") }.format(java.util.Date(t))
    fun newCode(rnd: java.util.Random = java.security.SecureRandom()) = "SN-" + (1..8).map { "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"[rnd.nextInt(32)] }.joinToString("")

    /** JPEG without EXIF / comment / IPTC segments: location and device names live there. Throws on anything that is not a plain JPEG. */
    fun strip(b: ByteArray): ByteArray {
        require(b.size > 4 && b[0] == 0xFF.toByte() && b[1] == 0xD8.toByte()) { "not a JPEG" }
        val o = ByteArrayOutputStream(); o.write(b, 0, 2); var i = 2
        while (i + 4 <= b.size) {
            require(b[i] == 0xFF.toByte()) { "broken JPEG" }
            val m = b[i + 1].toInt() and 0xFF
            if (m == 0xDA) { o.write(b, i, b.size - i); return o.toByteArray() }
            val n = ((b[i + 2].toInt() and 0xFF) shl 8) or (b[i + 3].toInt() and 0xFF); require(n >= 2 && i + 2 + n <= b.size) { "broken JPEG" }
            if (m != 0xE1 && m != 0xFE && m != 0xED) o.write(b, i, 2 + n)
            i += 2 + n
        }
        throw IllegalArgumentException("broken JPEG")
    }

    fun write(r: FinalResult, jpeg: ByteArray, code: String, forCare: Boolean, forImprovement: Boolean, consentAt: Long, doctorRole: String?): ByteArray {
        require(forCare) { "no consent to share this case" }; require(CODE.matches(code)) { "code" }
        val photo = strip(jpeg); val sha = MessageDigest.getInstance("SHA-256").digest(photo).joinToString("") { "%02x".format(it) }; val a = r.answers
        val case = buildJsonObject {
            put("schema_version", "1.0"); put("case_code", code); put("created_utc", utc(r.createdAt))
            putJsonObject("consent") { put("share_for_care", forCare); put("share_for_improvement", forImprovement); put("recorded_utc", utc(consentAt)); put("method", "app screen") }
            putJsonObject("answers") { put("body_site", a.bodySite); put("duration", a.duration); put("itch", a.itch); put("pain", a.pain); put("changing", a.changing); put("bleeding_or_crusting", a.bleedingOrCrusting); put("fever_or_unwell", a.feverOrUnwell)
                put("others_affected", a.othersAffected); put("new_product_or_exposure", a.newProductOrExposure); put("age_band", a.ageBand); put("skin_tone", a.skinTone); a.safety?.let { s -> put("safety", buildJsonArray { s.forEach { add(JsonPrimitive(it)) } }) } }
            putJsonArray("rules") { r.rulesFired.forEach { add(it) } }; put("tier", r.finalTier)
            val res = (r.leaves.ifEmpty { r.cvTop3 }).sortedByDescending { it.p }.take(5)
            putJsonArray("results") { res.forEach { s -> add(buildJsonObject { put("label", s.key); put("p", s.p) }) } }; if (res.isEmpty()) put("abstained", true)
            putJsonObject("models") { put("llm", r.modelSha); put("prompt", r.promptVersion) }
            putJsonArray("photos") { add(buildJsonObject { put("file", "photos/close_up.jpg"); put("kind", "close_up"); put("sha256", sha) }) }
            r.doctorSays?.takeIf { it.isNotBlank() && doctorRole != null }?.let { d -> putJsonObject("doctor_reply") { put("role", doctorRole); put("diagnosis", d) } }
        }
        val out = ByteArrayOutputStream()
        ZipOutputStream(out).use { z -> z.putNextEntry(ZipEntry("case.json")); z.write(SnJson.encodeToString(kotlinx.serialization.json.JsonObject.serializer(), case).toByteArray()); z.closeEntry(); z.putNextEntry(ZipEntry("photos/close_up.jpg")); z.write(photo); z.closeEntry() }
        return out.toByteArray()
    }
}
