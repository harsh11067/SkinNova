package com.skinnova.app.care

import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive

/** Condition notes in the app language. Screen text only: prompts and safety rules keep using the English cards. */
object CardText {
    private val FIELDS = listOf("summary", "typical_features", "general_care", "see_doctor_if")
    /** The translated card, or the English one unless the translation is complete (same fields, same number of lines): a half-translated note is never shown. */
    fun local(en: JsonObject, i18n: JsonObject, key: String, lang: String): Pair<JsonObject, String> {
        val t = (i18n[lang] as? JsonObject)?.get(key) as? JsonObject ?: return en to "en"
        val ok = FIELDS.all { f -> val a = en[f]; val b = t[f]; when (a) { is JsonArray -> b is JsonArray && b.size == a.size && b.all { it is JsonPrimitive && it.content.isNotBlank() }; is JsonPrimitive -> b is JsonPrimitive && b.content.isNotBlank(); else -> true } }
        return if (ok) JsonObject(en + t.filterKeys { it in FIELDS }) to lang else en to "en"
    }
    fun firstSentence(s: String): String { val i = listOf(s.indexOf(". "), s.indexOf("। ")).filter { it >= 0 }.minOrNull() ?: return s; return s.substring(0, i + 1) }
}
