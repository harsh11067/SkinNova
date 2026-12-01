package com.skinnova.app.ml

import android.content.Context
import android.util.Log
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Capabilities
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.Message
import com.google.ai.edge.litertlm.MessageCallback
import com.google.ai.edge.litertlm.SamplerConfig
import com.google.ai.edge.litertlm.ThinkingConfig
import com.skinnova.app.setup.ModelManager
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException

class ModelMissing : Exception("model not imported")

/** Which processor loads the model. A load that never returned (app closed or killed during the ~2 min first GPU load) costs ONE start on the CPU; it used to pin the CPU forever (141 s instead of 84 s per answer on a vivo V2059).
 *  The GPU is given up after [MAX_FAILS] unfinished or failed loads within one app version. Pure: JVM-tested. */
data class EnginePolicy(val fails: Int = 0, val version: Int = 0, val forced: String? = null) {
    /** State before a load. [unfinished] = the last load never returned and it was a GPU load. */
    fun begin(appVersion: Int, unfinished: Boolean): Pair<EnginePolicy, Boolean> {
        val p = (if (version != appVersion) copy(fails = 0, version = appVersion) else this).let { if (unfinished) it.copy(fails = it.fails + 1) else it }
        return p to when (forced) { "CPU" -> false; "GPU" -> !unfinished; else -> !unfinished && p.fails < MAX_FAILS }
    }
    fun gpuError() = copy(fails = fails + 1)
    fun gpuWorked() = copy(fails = 0)
    companion object { const val MAX_FAILS = 2
        /** Android's reason for the end of the last process (ApplicationExitInfo). Only real failures count against the GPU: signal (often a memory kill), low memory, crash, native crash, ANR, excessive resources.
         *  The user closing or updating the app while the model loads is no failure. null = unknown (Android 10 and older): counted, as before. */
        fun isFailure(reason: Int?) = reason == null || reason in setOf(2, 3, 4, 5, 6, 9)
    }
}

/**
 * One LiteRT-LM Engine per process (architecture §4). GPU first; on init failure CPU, persisted.
 * `lastLoadCrashed` flag survives a process kill during load (OOM) → next start goes CPU.
 */
class EngineHolder(private val ctx: Context, private val models: ModelManager) {
    private val mutex = Mutex()
    private var engine: Engine? = null
    private var enginePath: String? = null
    private val prefs = ctx.getSharedPreferences("engine", Context.MODE_PRIVATE)
    @OptIn(ExperimentalCoroutinesApi::class)
    val llmDispatcher: CoroutineDispatcher = Dispatchers.Default.limitedParallelism(1)
    var backendName: String = prefs.getString("backend", "GPU")!!; private set
    var initCount = 0; private set
    /** Wall time of the last engine load (incl. first-run XNNPack/GPU cache builds) — bench / S8 reporting. */
    var lastInitMs = 0L; private set
    var supportsVision = true; private set
    var supportsAudio = true; private set

    val isLoaded get() = engine != null

    suspend fun <T> use(block: suspend (Engine) -> T): T = withContext(llmDispatcher) {
        mutex.withLock {
            val path = models.activeModelPath() ?: throw ModelMissing()
            val e = engine?.takeIf { enginePath == path } ?: create(path).also { engine = it; enginePath = path }
            block(e)
        }
    }

    private fun create(path: String): Engine {
        engine?.close(); engine = null
        try {
            Capabilities(path).use { c ->
                val m = c.inputModalities(); supportsVision = m.vision; supportsAudio = m.audio
            }
        } catch (t: Throwable) { Log.w(TAG, "capabilities: ${t.message}") }
        val (policy, useGpu) = EnginePolicy(prefs.getInt("gpuFails", 0), prefs.getInt("gpuFailsVersion", 0), forced)
            .begin(com.skinnova.app.BuildConfig.VERSION_CODE, prefs.getBoolean("lastLoadCrashed", false) && prefs.getBoolean("lastLoadGpu", false) && EnginePolicy.isFailure(lastExitReason()))
        var after = policy
        prefs.edit().putBoolean("lastLoadCrashed", true).putBoolean("lastLoadGpu", useGpu).putInt("gpuFails", policy.fails).putInt("gpuFailsVersion", policy.version).commit()   // cleared only if init returns
        val t0 = System.nanoTime()
        val e = if (useGpu) {
            try { build(path, gpu = true).also { backendName = "GPU"; after = policy.gpuWorked() } } catch (t: Throwable) {
                Log.w(TAG, "GPU init failed, falling back to CPU", t); after = policy.gpuError(); build(path, gpu = false).also { backendName = "CPU" }
            }
        } else build(path, gpu = false).also { backendName = "CPU" }
        prefs.edit().putBoolean("lastLoadCrashed", false).putString("backend", backendName).putInt("gpuFails", after.fails).apply()
        initCount++; lastInitMs = (System.nanoTime() - t0) / 1_000_000
        Log.i(TAG, "Engine init #$initCount backend=$backendName vision=$supportsVision audio=$supportsAudio in ${lastInitMs} ms")
        return e
    }

    /** Why the previous process of this app ended; null when Android cannot say. */
    private fun lastExitReason(): Int? = if (android.os.Build.VERSION.SDK_INT < 30) null else runCatching { ctx.getSystemService(android.app.ActivityManager::class.java).getHistoricalProcessExitReasons(ctx.packageName, 0, 1).firstOrNull()?.reason }.getOrNull()

    private fun build(path: String, gpu: Boolean): Engine {
        val b = if (gpu) Backend.GPU() else Backend.CPU()
        return Engine(EngineConfig(
            modelPath = path, backend = b,
            // no vision encoder: the photo is not sent (SEND_PHOTO_TO_LLM). When it was, it ran on the CPU — on a Mali GPU
            // it was one 13–17 s job that froze the UI ("not responding", vivo V2059 / Helio G95, 2026-10-07).
            visionBackend = if (SEND_PHOTO_TO_LLM && supportsVision) Backend.CPU() else null,
            audioBackend = if (supportsAudio) Backend.CPU() else null,
            maxNumTokens = maxNumTokens, cacheDir = engineCacheDir(ctx).path,
        )).apply { initialize() }
    }

    /** KV-cache size. 2,048 covers every prompt + output with margin (p99 1,797 incl. repair, reports/token_budget.json);
     *  v2.1 item 4 decides it on llm_val + peak PSS. Debug/bench seam: [setMaxTokens]. */
    var maxNumTokens = MAX_NUM_TOKENS; private set

    fun setMaxTokens(n: Int) { maxNumTokens = n; release() }

    fun release() { engine?.close(); engine = null; enginePath = null }

    /** Memory-pressure release: never while a generation holds the engine (closing it mid-run crashed the native side). */
    fun releaseIfIdle() { if (mutex.tryLock()) try { release() } finally { mutex.unlock() } }

    /** Debug/test seam: force the CPU path (test A9). */
    fun forceBackend(name: String) { forced = name; backendName = name; release() }
    private var forced: String? = null      // this process only: a test can never pin the user's phone

    companion object {
        const val TAG = "EngineHolder"
        /** decisions.md 2026-10-07 (pre-registered): the fine-tuned model's answers are identical without the photo on
         *  the frozen llm_val (category agreement 0.91 = 0.91, JSON valid 1.0 = 1.0) and 46 % faster — the image model
         *  carries the visual evidence, the LLM works from its scores and the answers. */
        const val SEND_PHOTO_TO_LLM = false
        const val MAX_NUM_TOKENS = 4096

        /** GPU/XNNPack weight caches (~2.3 GB, rebuilt in ~2 min if lost): their own folder, so "Delete everything"
         *  (personal data) never removes them — it used to, and every next analysis started with a 2-minute load. */
        fun engineCacheDir(ctx: Context) = java.io.File(ctx.cacheDir, "engine").apply { mkdirs() }
    }
}

/**
 * The five LLM tasks (architecture §4): one short-lived conversation per task, own system prompt, closed after use.
 * Interface so the pipeline can be tested with a fake (test.md §10 A1).
 */
interface Llm {
    val available: Boolean
    suspend fun generate(task: LlmTask, system: String, user: String, imagePath: String? = null, audio: ByteArray? = null,
                         onToken: (String) -> Unit = {}): String
}

/** [greedy]: decode with top-k 1 (temperature 0) — the setting every reported number was measured with (v2.1 item 1):
 *  same input → same text. CHAT and NARRATE keep their sampled, measured settings (chat probe: T 0.3). */
enum class LlmTask(val temperature: Double, val maxTokens: Int, val greedy: Boolean) {
    ANALYZE(0.2, 700, true), REPAIR(0.2, 700, true), TRANSCRIBE(0.0, 400, true), EXTRACT(0.2, 300, true), NARRATE(0.4, 200, false),
    TRANSLATE(0.4, 600, true), CHAT(0.3, 300, false)
}

class GemmaEngine(private val holder: EngineHolder, private val models: ModelManager) : Llm {
    override val available get() = models.activeModelPath() != null
    /** Generation limit — the engine load / wait is NOT counted (a mid-range phone needs ~2 min just to load: on-device
     *  2026-10-07, Helio G95 GPU 115 s). Past it the pipeline falls back to Basic mode. Bench raises it to time S8. */
    var timeoutMs = 180_000L

    override suspend fun generate(task: LlmTask, system: String, user: String, imagePath: String?, audio: ByteArray?,
                                  onToken: (String) -> Unit): String = holder.use { engine ->
        onToken("")   // engine ready, generation starting (the UI leaves "safety checks"; the first real token can be ~1 min away)
        val t0 = System.nanoTime(); var firstToken = 0L; var lastUi = 0L
        Log.i(EngineHolder.TAG, "generate ${task.name} start backend=${holder.backendName} image=${imagePath != null && holder.supportsVision}")
        withTimeout(timeoutMs) {
            val conv = engine.createConversation(ConversationConfig(
                systemInstruction = Contents.of(system),
                samplerConfig = if (task.greedy) SamplerConfig(topK = 1, topP = 1.0, temperature = 0.0, seed = 3407)
                    else SamplerConfig(topK = 40, topP = 0.95, temperature = task.temperature, seed = 3407),
                maxOutputToken = task.maxTokens,
                thinkingConfig = ThinkingConfig(enableThinking = false),
            ))
            try {
                val parts = buildList<Content> {
                    if (imagePath != null && holder.supportsVision && EngineHolder.SEND_PHOTO_TO_LLM) add(Content.ImageFile(imagePath))
                    if (audio != null) add(Content.AudioBytes(audio))
                    add(Content.Text(user))
                }
                val sb = StringBuilder()
                suspendCancellableCoroutine { cont ->
                    cont.invokeOnCancellation { runCatching { conv.cancelProcess() } }
                    conv.sendMessageAsync(Contents.of(parts), object : MessageCallback {
                        override fun onMessage(message: Message) {
                            sb.append(message.toString()); val now = System.nanoTime()
                            if (firstToken == 0L) { firstToken = now; Log.i(EngineHolder.TAG, "generate ${task.name} first token after ${(now - t0) / 1_000_000} ms") }
                            // ≤ ~3 UI updates/s: one recomposition per token competed with the GPU for frames
                            if (now - lastUi > 300_000_000L) { lastUi = now; onToken(sb.toString()) }
                        }
                        override fun onDone() { if (cont.isActive) cont.resume(Unit) }
                        override fun onError(throwable: Throwable) { if (cont.isActive) cont.resumeWithException(throwable) }
                    }, emptyMap())
                }
                Log.i(EngineHolder.TAG, "generate ${task.name} done in ${(System.nanoTime() - t0) / 1_000_000} ms, ${sb.length} chars")
                onToken(sb.toString())
                sb.toString()
            } finally {
                conv.close()
            }
        }
    }
}
