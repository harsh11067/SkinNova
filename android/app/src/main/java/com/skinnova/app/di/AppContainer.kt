package com.skinnova.app.di

import android.content.Context
import com.skinnova.app.data.ImageStore
import com.skinnova.app.data.Settings
import com.skinnova.app.data.SnDb
import com.skinnova.app.ml.AnalysisPipeline
import com.skinnova.app.ml.CvClassifier
import com.skinnova.app.ml.EngineHolder
import com.skinnova.app.ml.GemmaEngine
import com.skinnova.app.ml.IntakeValidator
import com.skinnova.app.ml.Llm
import com.skinnova.app.ml.OutputParser
import com.skinnova.app.ml.PromptBuilder
import com.skinnova.app.model.Labels
import com.skinnova.app.model.SnJson
import com.skinnova.app.safety.ContentGuards
import com.skinnova.app.setup.ModelManager

/** Manual DI (architecture §2): process-wide singletons. */
class AppContainer(val ctx: Context) {
    private fun asset(path: String) = ctx.assets.open(path).bufferedReader().use { it.readText() }

    val settings = Settings(ctx)
    val lock = com.skinnova.app.security.AppLock(com.skinnova.app.security.PrefsLockStore(ctx))
    val profiles by lazy { com.skinnova.app.data.ProfileStore(ctx) }
    val labels: Labels = SnJson.decodeFromString(Labels.serializer(), asset("labels.json"))
    /** Floor per photo-model class (assets/safety/leaf_floors.json): "other" is read class by class. Missing file → the old folded floor. */
    val leafFloors: com.skinnova.app.safety.LeafFloors = runCatching { SnJson.decodeFromString(com.skinnova.app.safety.LeafFloors.serializer(), asset("safety/leaf_floors.json")) }.getOrDefault(com.skinnova.app.safety.LeafFloors.NONE)
    val guards = ContentGuards(ContentGuards.parseTerms(asset("safety/rx_terms.txt")))
    val intakeTopics = IntakeValidator.parseTopics(asset("safety/intake_topics.json"))
    val relief by lazy { com.skinnova.app.care.ReliefDb.parse(asset("care/relief.json")) }
    val prompts = PromptBuilder(::asset)
    val parser = OutputParser(labels.keys, guards)
    val models = ModelManager(ctx)
    val engineHolder = EngineHolder(ctx, models)
    var llm: Llm = GemmaEngine(engineHolder, models)
    val packs = com.skinnova.app.packs.PackStore(java.io.File(ctx.filesDir, "cvpacks"))
    val cv = CvClassifier(ctx, labels.keys, packs)

    /** Checks and installs a photo-model pack; used from the next app start. Throws ModelPack.PackException when anything is wrong (nothing is written then). */
    fun installPack(input: java.io.InputStream): Int {
        val p = com.skinnova.app.packs.ModelPack.verify(input, ctx.assets.open("cv/pack_pub.der").readBytes(), packs.versions().maxOrNull() ?: com.skinnova.app.packs.BUILT_IN_VERSION, com.skinnova.app.BuildConfig.VERSION_CODE, labels.keys,
            { com.skinnova.app.ui.components.leafNameRes(it) != null }, { com.skinnova.app.ui.components.groupNameRes(it) != null })
        packs.install(p); return p.manifest.version
    }
    /** The two large photo models, if they were put on this phone. */
    private val ownPre: () -> com.skinnova.app.ml.CvPreprocess? = { if (cv.fromPack) null else cv.pre }
    /** The V7 full pack (DINOv2 x2 + MedSigLIP) and the V8 DINOv2 pair; [photo] says which one answers (docs/rules.md V8-PAIR). */
    val big: com.skinnova.app.ml.BigPair = com.skinnova.app.ml.BigPair(ctx, labels.keys, ownPre)
    val pair: com.skinnova.app.ml.BigPair = com.skinnova.app.ml.BigPair(ctx, labels.keys, ownPre, "cv/pair.json", "pair")
    val photo = com.skinnova.app.ml.PhotoModels(ctx, pair, big)
    /** Model files handed over by another app (browser "Open with", Share): added without a picker. */
    val inbox = com.skinnova.app.setup.ModelInbox(ctx, photo, models)
    val skinGate = com.skinnova.app.ml.SkinGateModel(ctx)
    val db by lazy { SnDb.build(ctx) }
    val images by lazy { ImageStore(ctx) }

    /** What the optimising step was done for; null without a model. Changes with every app update or new model. */
    fun optimizeKey(): String? = models.activeModel()?.let { "${com.skinnova.app.BuildConfig.VERSION_CODE}|${it.sha256.take(12)}" }
    fun needsOptimizing(): Boolean = optimizeKey()?.let { it != settings.optimizedKey.value } ?: false

    fun pipeline() = AnalysisPipeline(labels, prompts, parser, guards, llm, { engineHolder.isLoaded },
        { models.activeModel()?.sha256?.take(12) ?: "" }, leafFloors)
}
