package com.skinnova.app.care

import com.skinnova.app.model.SnJson
import com.skinnova.app.model.Tier
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive

/**
 * assets/care/about.json: for each condition the app can name (11 groups + 35 photo-model classes), how serious it usually is, early signs,
 * what to do now, when to get care the same day, and how soon to see a doctor. Draft text (EN/HI/KN), not reviewed by a doctor.
 * Safety: the time shown is the more urgent of the condition's usual time and the result's own advice level, never less ([AboutMath.soon]).
 */
object AboutMath {
    enum class Soon { WATCH, WEEKS, DAYS, TODAY }
    fun ofTier(t: Tier): Soon = when (t) { Tier.LOW -> Soon.WATCH; Tier.MODERATE -> Soon.WEEKS; Tier.HIGH -> Soon.DAYS; Tier.URGENT -> Soon.TODAY }
    /** The time shown: never later than the advice level asks. */
    fun soon(usual: Soon, tier: Tier): Soon = if (ofTier(tier) > usual) ofTier(tier) else usual
    /** Which conditions the card explains: the possible categories in their order, then conditions the photo model named on its own; at most [max]. */
    fun keys(possible: List<String>, named: List<String>, have: Set<String>, max: Int = 3): List<String> = (possible + named).distinct().filter { it in have }.take(max)
}

data class AboutEntry(val level: String, val soon: AboutMath.Soon, val spread: String, val signs: List<String>, val care: List<String>, val now: List<String>)

object AboutDb {
    @Volatile private var raw: JsonObject? = null
    private fun load(ctx: android.content.Context): JsonObject = raw ?: SnJson.parseToJsonElement(ctx.assets.open("care/about.json").bufferedReader().readText()).jsonObject["conditions"]!!.jsonObject.also { raw = it }
    fun keys(ctx: android.content.Context): Set<String> = runCatching { load(ctx).keys }.getOrDefault(emptySet())
    /** The entry in the app language (Hindi or Kannada when present, else English); null when unknown or the asset is missing. */
    fun get(ctx: android.content.Context, key: String, lang: String): AboutEntry? = runCatching {
        val o = load(ctx)[key]?.jsonObject ?: return null
        fun list(n: String) = o[n]!!.jsonArray.map { it.jsonObject.let { t -> (t[lang] ?: t["en"])!!.jsonPrimitive.content } }
        AboutEntry(o["level"]!!.jsonPrimitive.content, AboutMath.Soon.valueOf(o["soon"]!!.jsonPrimitive.content.uppercase()), o["spread"]!!.jsonPrimitive.content, list("signs"), list("care"), list("now"))
    }.getOrNull()
}
