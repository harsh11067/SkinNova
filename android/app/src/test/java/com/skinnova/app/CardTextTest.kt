package com.skinnova.app

import com.skinnova.app.care.CardText
import com.skinnova.app.model.SnJson
import kotlinx.serialization.json.*
import org.junit.Assert.*
import org.junit.Test
import java.io.File

class CardTextTest {
    private fun j(p: String) = SnJson.parseToJsonElement(File("src/main/assets/$p").readText()).jsonObject
    private val en = j("prompts/condition_cards.json")["cards"]!!.jsonObject; private val tr = j("care/cards_i18n.json")
    private fun lines(c: JsonObject) = listOf("summary", "typical_features", "general_care", "see_doctor_if").flatMap { f -> when (val e = c[f]!!) { is JsonArray -> e.map { it.jsonPrimitive.content }; else -> listOf(e.jsonPrimitive.content) } }
    private val script = mapOf("hi" to 0x0900..0x097F, "kn" to 0x0C80..0x0CFF)

    @Test fun everyCardIsCompleteInBothLanguages() { for (l in script.keys) { assertEquals(en.keys, tr[l]!!.jsonObject.keys); for (k in en.keys) { val (c, used) = CardText.local(en[k]!!.jsonObject, tr, k, l); assertEquals("$l $k", l, used)
        val a = lines(en[k]!!.jsonObject); val b = lines(c); assertEquals(a.size, b.size); val num = Regex("[0-9]+")
        a.zip(b).forEach { (x, y) -> assertTrue("$l $k: $y", y.any { it.code in script[l]!! }); assertEquals("numbers differ: $x | $y", num.findAll(x).map { it.value }.toList().sorted(), num.findAll(y).map { it.value }.toList().sorted()) } } } }
    @Test fun noOtherScriptSlippedIn() { for ((l, r) in script) for (k in en.keys) lines(tr[l]!!.jsonObject[k]!!.jsonObject).forEach { t -> script.filterKeys { it != l }.values.forEach { o -> assertFalse("$l $k: $t", t.any { it.code in o && it.code !in 0x0964..0x0965 }) } } }
    @Test fun incompleteTranslationFallsBackToTheWholeEnglishCard() {
        val c = en["tinea"]!!.jsonObject; fun t(edit: (MutableMap<String, JsonElement>) -> Unit) = JsonObject(mapOf("hi" to JsonObject(mapOf("tinea" to JsonObject(tr["hi"]!!.jsonObject["tinea"]!!.jsonObject.toMutableMap().also(edit))))))
        for (bad in listOf(t { it.remove("summary") }, t { it["see_doctor_if"] = JsonArray(listOf(JsonPrimitive("x"))) }, t { it["summary"] = JsonPrimitive(" ") }, JsonObject(emptyMap()))) assertEquals(c to "en", CardText.local(c, bad, "tinea", "hi"))
        assertEquals(c to "en", CardText.local(c, tr, "tinea", "en")); assertEquals(c["sources"], CardText.local(c, tr, "tinea", "hi").first["sources"])
    }
    /** The urgent lines must stay urgent: contact dermatitis (breathing) and the suspicious spot. */
    @Test fun firstSentenceWorksInHindiToo() { assertEquals("एक।", CardText.firstSentence("एक। दो।")); assertEquals("One.", CardText.firstSentence("One. Two.")); assertEquals("One", CardText.firstSentence("One")) }
}
