package com.skinnova.app.ml

import com.skinnova.app.model.AnalysisOutput
import com.skinnova.app.model.Category
import com.skinnova.app.model.CvScore
import com.skinnova.app.model.FinalResult
import com.skinnova.app.model.Labels
import com.skinnova.app.model.Localized
import com.skinnova.app.model.Mode
import com.skinnova.app.model.QuestionnaireAnswers
import com.skinnova.app.model.SnJson
import com.skinnova.app.model.Tier
import com.skinnova.app.model.Triage
import com.skinnova.app.model.Uncertainty
import com.skinnova.app.safety.ContentGuards
import com.skinnova.app.safety.RedFlagRules
import com.skinnova.app.safety.TierResolver
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.TimeoutCancellationException
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.put

/** architecture §3 state machine. */
sealed interface AnalysisState {
    data object Idle : AnalysisState
    data object CheckingPhoto : AnalysisState
    data object Classifying : AnalysisState
    data object Rules : AnalysisState
    data object LoadingModel : AnalysisState
    /** v2.1 item 2: a complete deterministic result (image model + rules + notes) before the LLM starts. */
    data class Preliminary(val result: FinalResult) : AnalysisState
    data class Generating(val partialText: String) : AnalysisState
    data object Validating : AnalysisState
    data object Translating : AnalysisState
    data class Done(val result: FinalResult) : AnalysisState
    data class Failed(val message: String) : AnalysisState
}

/** OUT_OF_SCOPE: the photo points at a condition the fine-tuned model was not trained on, so it is not asked (LLM-SCOPE); the app writes the analysis. */
enum class FallbackReason { NO_MODEL, ENGINE_ERROR, INVALID_JSON, TIMEOUT, OUT_OF_SCOPE }

/**
 * Pure orchestration (no Android types) so the full path incl. Basic mode is JVM-testable with a fake [Llm] (test.md A1, S7).
 */
class AnalysisPipeline(
    private val labels: Labels,
    private val prompts: PromptBuilder,
    private val parser: OutputParser,
    private val guards: ContentGuards,
    private val llm: Llm,
    private val isModelLoaded: () -> Boolean = { true },
    private val modelSha: () -> String = { "" },
    private val floors: com.skinnova.app.safety.LeafFloors = com.skinnova.app.safety.LeafFloors.NONE,
) {
    suspend fun run(
        answers: QuestionnaireAnswers, cv: List<CvScore>, qualityForced: Boolean, imagePath: String?, lang: String,
        leaves: List<CvScore> = emptyList(), concepts: List<String> = emptyList(), emit: (AnalysisState) -> Unit,
    ): FinalResult {
        emit(AnalysisState.Rules)
        val rules = RedFlagRules.evaluate(answers, cv, labels, qualityForced)
        val floor = TierResolver.classFloor(cv, labels, leaves, floors)
        val top3 = RedFlagRules.top3(cv)
        val top1p = top3.firstOrNull()?.p
        val basicTier = TierResolver.resolve(null, rules.tier, floor)
        // LLM-SCOPE (owner 2026-12-21): Gemma writes only about the conditions it was trained on; otherwise the app's own analysis, at once
        val inScope = llmCovers(cv, leaves, floors.old)
        val useLlm = llm.available && inScope
        if (useLlm) {   // result first, explanation after: the screen shows this while Gemma writes
            var b = Fallback.build(answers, top3, prompts.cards, rules.forceUncertaintyHigh, basicTier, pending = true)
            if (rules.forceUncertaintyHigh) b = b.copy(uncertainty = b.uncertainty.copy(level = "high"))
            emit(AnalysisState.Preliminary(FinalResult(output = b, cvTop3 = top3, ruleMessages = rules.messages, rulesFired = rules.fired,
                finalTier = basicTier.name, mode = Mode.basic, fallbackReason = PENDING, promptVersion = prompts.version, modelSha = modelSha(),
                lang = lang, answers = answers, qualityForced = qualityForced, leaves = leaves.take(LEAVES_KEPT), concepts = concepts, tierParts = WhyTier.parts(rules.tier, floor, null, TierResolver.floorKey(cv, labels, leaves, floors)))))
        }

        var output: AnalysisOutput? = null
        var reason: FallbackReason? = null; var said: Tier? = null
        if (!llm.available) reason = FallbackReason.NO_MODEL else if (!inScope) reason = FallbackReason.OUT_OF_SCOPE else {
            try {
                if (!isModelLoaded()) emit(AnalysisState.LoadingModel)
                val p = prompts.analysis(answers, cv, rules.tier.name, rules.messages)
                val first = llm.generate(LlmTask.ANALYZE, p.system, p.user, imagePath) { emit(AnalysisState.Generating(it)) }
                emit(AnalysisState.Validating)
                var res = parser.parse(first, top1p, rules.tier)
                if (!res.ok) {
                    val again = llm.generate(LlmTask.REPAIR, p.system, prompts.repair(first, res.errors), null) { emit(AnalysisState.Generating(it)) }
                    emit(AnalysisState.Validating)
                    res = parser.parse(again, top1p, rules.tier)
                }
                if (res.ok) { output = res.output; said = res.saidTier } else reason = FallbackReason.INVALID_JSON
            } catch (e: TimeoutCancellationException) {
                reason = FallbackReason.TIMEOUT
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                reason = FallbackReason.ENGINE_ERROR
            }
        }
        val llmTier = output?.let { o -> TierResolver.llmTier(Tier.parse(o.triage.tier), o.possibleCategories.map { it.key }, cv, labels, leaves, floors) }
        val finalTier = Tier.max(TierResolver.resolve(llmTier, rules.tier, floor), basicTier)   // never below the early result
        var out = output ?: Fallback.build(answers, top3, prompts.cards, rules.forceUncertaintyHigh, finalTier, appOnly = reason == FallbackReason.OUT_OF_SCOPE)
        if (rules.forceUncertaintyHigh && out.uncertainty.level != "high")
            out = out.copy(uncertainty = out.uncertainty.copy(level = "high"))
        out = out.copy(triage = out.triage.copy(tier = finalTier.name))

        var localized: Localized? = null
        if (lang in LLM_LANGS && output != null && llm.available) {
            emit(AnalysisState.Translating)
            localized = runCatching { translate(out, lang) }.getOrNull()
        }
        return FinalResult(
            output = out, cvTop3 = top3, ruleMessages = rules.messages, rulesFired = rules.fired, finalTier = finalTier.name,
            mode = if (output != null) Mode.full else Mode.basic, fallbackReason = reason?.name, promptVersion = prompts.version,
            modelSha = modelSha(), lang = lang, localized = localized, answers = answers, qualityForced = qualityForced, leaves = leaves.take(LEAVES_KEPT), concepts = concepts, tierParts = WhyTier.parts(rules.tier, floor, said, TierResolver.floorKey(cv, labels, leaves, floors)),
        )
    }

    /** contracts §10: translate free text only; guards re-run on the translation (digits+units); any failure → English only. */
    suspend fun translate(o: AnalysisOutput, lang: String): Localized? {
        val target = LANG_NAMES[lang] ?: return null
        val src = buildJsonObject {
            put("explanation", o.explanation)
            put("what_would_help", buildJsonArray { o.whatWouldHelp.forEach { add(JsonPrimitive(it)) } })
            put("self_care_info", buildJsonArray { o.selfCareInfo.forEach { add(JsonPrimitive(it)) } })
            put("category_why", buildJsonObject { o.possibleCategories.forEach { put(it.key, it.why) } })
        }
        val text = llm.generate(LlmTask.TRANSLATE, prompts.translateSystem(target), PromptBuilder.cj(src), null)
        val obj = OutputParser.extractJson(text)?.let { runCatching { SnJson.parseToJsonElement(it).jsonObject }.getOrNull() } ?: return null
        fun list(k: String) = (obj[k] as? JsonArray)?.mapNotNull { (it as? JsonPrimitive)?.content }
        val exp = (obj["explanation"] as? JsonPrimitive)?.content ?: return null
        val wh = list("what_would_help") ?: return null
        val sc = list("self_care_info") ?: return null
        val why = (obj["category_why"] as? JsonObject)?.mapValues { it.value.jsonPrimitive.content } ?: emptyMap()
        val all = listOf(exp) + wh + sc + why.values
        if (all.any { guards.check(it).isNotEmpty() }) return null
        if (wh.size != o.whatWouldHelp.size || sc.size != o.selfCareInfo.size) return null
        return Localized(lang, exp, wh, sc, why)
    }

    companion object {
        /** fallbackReason of the early result while the LLM is still writing (never stored as a final result). */
        const val PENDING = "PENDING"
        const val STOPPED = "STOPPED"
        const val NO_PHOTO = "NO_PHOTO"
        const val OUT_OF_SCOPE = "OUT_OF_SCOPE"   // = FallbackReason.OUT_OF_SCOPE.name (CoreTests)
        const val LEAVES_KEPT = 40
        /** Languages whose model-written text passed its gate; every other language keeps the model's English and the app's own translated text. */
        val LLM_LANGS = setOf("hi")
        /** The 11 categories of the Gemma fine-tune (assets/labels.json) minus "other". Twin: ml/eval/llm_scope.py TRAINED. */
        val LLM_TRAINED = setOf("eczema_atopic", "contact_dermatitis", "seborrheic_dermatitis", "tinea", "scabies", "acne", "psoriasis", "vitiligo", "benign_lesion", "suspicious_lesion")

        /**
         * LLM-SCOPE: true when the top of [cv] (the 11 categories) is a trained one and, when the photo model's own classes are
         * known, its top class folds ([old]) into a trained one too. Twin of ml/eval/llm_scope.covers (tests/fixtures/llm_scope_cases.json).
         * On India val with the Advanced pair it holds for 53 % of photos, whose top answer is right 78 % of the time (39 % for the rest).
         */
        fun llmCovers(cv: List<CvScore>, leaves: List<CvScore>, old: Map<String, String>): Boolean {
            val top = cv.maxByOrNull { it.p } ?: return false
            if (top.key !in LLM_TRAINED) return false
            if (leaves.isEmpty() || old.isEmpty()) return true
            return old[leaves.maxByOrNull { it.p }!!.key] in LLM_TRAINED
        }

        val LANG_NAMES = mapOf("hi" to "Hindi", "kn" to "Kannada", "ta" to "Tamil", "te" to "Telugu", "bn" to "Bengali", "mr" to "Marathi")
    }
}

/** Basic mode (architecture §3 Fallback renderer): CV top-3 + condition cards + rules. Deterministic, English. */
object Fallback {
    fun likelihood(rank: Int, p: Double) = when {
        rank == 0 && p >= 0.5 -> "higher"
        p >= 0.15 -> "possible"
        else -> "less_likely"
    }

    fun uncertainty(top1: Double?, forced: Boolean): String = when {
        forced || top1 == null -> "high"
        top1 >= 0.7 -> "low"
        top1 >= 0.4 -> "moderate"
        else -> "high"
    }

    private fun firstSentence(s: String): String = (Regex("""^[^.!?]*[.!?]""").find(s)?.value ?: s).take(200)

    /** [appOnly]: the app's analysis is the whole answer by design (LLM-SCOPE), so no "Basic mode" reason. */
    fun build(a: QuestionnaireAnswers, top3: List<CvScore>, cards: JsonObject, forcedHigh: Boolean, tier: Tier, pending: Boolean = false, appOnly: Boolean = false): AnalysisOutput {
        val cats = top3.filter { it.p >= 0.05 }.ifEmpty { top3.take(1) }.mapIndexed { i, s ->
            val card = cards[s.key] as? JsonObject
            val summary = (card?.get("summary") as? JsonPrimitive)?.content ?: ""
            Category(s.key, likelihood(i, s.p), firstSentence(summary).ifEmpty { "Closest match from the image model." })
        }
        val top1 = top3.firstOrNull()
        val unc = uncertainty(top1?.p, forcedHigh)
        val reasons = buildList {
            if (!pending && !appOnly) add("Basic mode: written explanation not available")
            if (top1 != null && top1.p < 0.5) add("The image model is not confident")
            if (forcedHigh) add("Photo quality was poor")
        }
        // no longer the answers read back (owner 2026-12-20): the screen writes the analysis from the photo model; this text is what is stored
        val explanation = "The conditions above are the photo model's closest matches. " +
            "'About these possibilities' gives the usual signs, what you can do now and how soon to see a doctor for each."
        val care = top1?.let { (cards[it.key] as? JsonObject)?.get("general_care")?.jsonArray?.map { e -> e.jsonPrimitive.content } } ?: emptyList()
        return AnalysisOutput(
            possibleCategories = cats,
            uncertainty = Uncertainty(unc, reasons),
            explanation = explanation,
            whatWouldHelp = listOf("A clear photo in daylight, 15–20 cm away", "Answering every question, including where it is and how long it has been there"),
            selfCareInfo = care,
            triage = Triage(tier.name, ""),
            disagreementWithImageModel = false,
        )
    }
}
