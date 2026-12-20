package com.skinnova.app.ml

import android.content.Context

/**
 * Which photo model answers (owner's request 2026-12-20, docs/rules.md V8-PAIR):
 * - COMPACT: "SkinNova Compact", the built-in v4b0 model, small and fast, always present;
 * - PAIR:    DINOv2-35 + DINOv2-48 (assets/cv/pair.json), bundled in the APK when V8-PAIR adopted it, otherwise downloaded and imported;
 * - FULL:    the pair + MedSigLIP (assets/cv/big.json, the V7 pack).
 * The user picks one in Profile; a set that is not (fully) there falls back to the next smaller one that is, and COMPACT always answers
 * when the chosen set cannot run (missing file, low memory). Files are downloaded in the browser (the offline build has no internet) and
 * imported with the system file picker; each is matched by its exact size and installed only if its SHA-256 matches.
 */
class PhotoModels(private val ctx: Context, val pair: BigPair, val full: BigPair) {
    enum class Choice { COMPACT, PAIR, FULL }

    private val prefs by lazy { ctx.getSharedPreferences("photo_models", Context.MODE_PRIVATE) }
    val changes = kotlinx.coroutines.flow.MutableStateFlow(0)
    private fun changed() { changes.value = changes.value + 1; pair.changed(); full.changed() }

    /** Every file any set accepts, by name (the pair's two files are also the full pack's first two). */
    val known: Map<String, BigModel> get() = (pair.spec?.models.orEmpty() + full.spec?.models.orEmpty()).associateBy { it.file }

    /** The default for a phone that never chose: the pair when this APK carries it and the phone has 4 GB or more (the same line as [PhotoChoice.suggest]),
     *  otherwise COMPACT. Users of 0.4.x who had the large models switched on keep them (their old switch, prefs "big_models"/"use"). */
    val default: Choice get() = PhotoChoice.default(pairBundled = pair.spec?.models?.let { ms -> ms.isNotEmpty() && ms.all(pair::bundled) } == true,
        hadFullOn = ctx.getSharedPreferences("big_models", Context.MODE_PRIVATE).getBoolean("use", true) && full.available, ramMb = totalRamMb())

    var choice: Choice
        get() = prefs.getString("choice", null)?.let { runCatching { Choice.valueOf(it) }.getOrNull() } ?: default
        set(v) { prefs.edit().putString("choice", v.name).apply(); changed() }

    /** The set analyses use now, or null for COMPACT (also when the chosen set is not there). */
    val active: BigPair? get() = when (PhotoChoice.resolve(choice, pair.available, full.available)) { Choice.PAIR -> pair; Choice.FULL -> full; else -> null }

    fun byName(n: String): BigPair? = when (n) { pair.name -> pair; full.name -> full; else -> null }
    fun available(c: Choice) = when (c) { Choice.COMPACT -> true; Choice.PAIR -> pair.available; Choice.FULL -> full.available }
    fun set(c: Choice): BigPair? = when (c) { Choice.COMPACT -> null; Choice.PAIR -> pair; Choice.FULL -> full }

    /** Files adb put into Android/data/<app>/files/cvbig, then files nobody needs any more (an older set, or copies of files the APK now carries). */
    fun startUp() { runCatching { pair.scan(); full.scan(); full.cleanup(known) }; changed() }

    /** Import picked files for any set. */
    @Synchronized fun import(uris: List<android.net.Uri>, onFile: (Int, Int) -> Unit = { _, _ -> }): BigPair.Imported {
        val all = known.values.toList(); var good = 0; var wrong = 0; var space = 0
        uris.forEachIndexed { i, u ->
            onFile(i + 1, uris.size)
            val m = PhotoChoice.match(all, BigPair.sizeOf(ctx, u)); val owner = if (m != null && pair.spec?.models?.any { it.file == m.file } == true) pair else full
            when {
                m == null -> wrong++
                owner.ok(m) -> good++
                java.io.File(ctx.filesDir, "cvbig").apply { mkdirs() }.usableSpace < m.bytes + 300_000_000L -> space++
                runCatching { ctx.contentResolver.openInputStream(u)!!.use { owner.install(m, it) } }.getOrDefault(false) -> good++
                else -> wrong++
            }
        }
        changed(); return BigPair.Imported(good, wrong, space)
    }

    /** Removes what only [c] needs: for FULL the MedSigLIP file, for PAIR the two DINOv2 files (unless the APK carries them; FULL then also needs them again). */
    fun remove(c: Choice) {
        val mine = set(c)?.spec?.models.orEmpty().map { it.file }.toSet(); val others = Choice.values().filter { it != c && it != Choice.COMPACT }.flatMap { set(it)?.spec?.models.orEmpty() }.map { it.file }.toSet()
        full.removeFiles(if (c == Choice.FULL) mine - others else mine)
        if (choice == c) choice = Choice.COMPACT else changed()
    }

    /** Total memory of this phone in MB (for the suggestion only; any set can be chosen). */
    fun totalRamMb(): Long = runCatching { android.app.ActivityManager.MemoryInfo().also { ctx.getSystemService(android.app.ActivityManager::class.java).getMemoryInfo(it) }.totalMem / 1_048_576 }.getOrDefault(0L)
}

/** Pure parts (JVM-tested). */
object PhotoChoice {
    fun default(pairBundled: Boolean, hadFullOn: Boolean, ramMb: Long = 0): PhotoModels.Choice = when {
        hadFullOn -> PhotoModels.Choice.FULL
        pairBundled && suggest(ramMb) == PhotoModels.Choice.PAIR -> PhotoModels.Choice.PAIR
        else -> PhotoModels.Choice.COMPACT
    }
    /** The set that answers: the chosen one if it is there, else the next smaller one that is; COMPACT always is. */
    fun resolve(c: PhotoModels.Choice, pair: Boolean, full: Boolean): PhotoModels.Choice = when {
        c == PhotoModels.Choice.FULL && full -> PhotoModels.Choice.FULL
        c != PhotoModels.Choice.COMPACT && pair -> PhotoModels.Choice.PAIR
        else -> PhotoModels.Choice.COMPACT
    }
    /** After [file] was added from outside (browser "Open with", Share): the set it completes, the larger first; null when that set still misses files. */
    fun completes(file: String, pairFiles: Set<String>, fullFiles: Set<String>, pairOk: Boolean, fullOk: Boolean): PhotoModels.Choice? = when {
        file in fullFiles && fullOk -> PhotoModels.Choice.FULL
        file in pairFiles && pairOk -> PhotoModels.Choice.PAIR
        else -> null
    }
    /** Which accepted file a picked file is, by its exact size (sizes are distinct, tested); the hash decides after copying. */
    fun match(all: List<BigModel>, bytes: Long): BigModel? = if (bytes <= 0) null else all.firstOrNull { it.bytes == bytes }
    /** The set suggested for a phone with [ramMb] MB: COMPACT below 4 GB (the pair needs room next to the language model), the pair otherwise.
     *  FULL is never suggested (about 30 s per photo on a mid-range phone); it is for people who choose it. */
    fun suggest(ramMb: Long): PhotoModels.Choice = if (ramMb in 1 until 3_800) PhotoModels.Choice.COMPACT else PhotoModels.Choice.PAIR
}
