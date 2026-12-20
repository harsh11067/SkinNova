package com.skinnova.app.setup

import android.content.Context
import android.net.Uri
import com.skinnova.app.ml.BigPair
import com.skinnova.app.ml.PhotoChoice
import com.skinnova.app.ml.PhotoModels
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch

/**
 * A model file another app hands to SkinNova: the browser's "Open with" after a download, the "Download complete"
 * notification, or Share from a file manager (owner 2026-12-20: "after downloading why is it not importing directly").
 * Its exact size says which file it is, the SHA-256 decides while it is copied, and the model it completes is switched on.
 * No file picker and no internet: the other app grants read access to this one file.
 */
class ModelInbox(private val ctx: Context, private val photo: PhotoModels, private val models: ModelManager) {
    sealed interface State {
        data object Idle : State
        /** [ai]: the language model (fraction known), else a photo model file (indeterminate). */
        data class Working(val ai: Boolean, val fraction: Float?) : State
        data class PhotoReady(val choice: PhotoModels.Choice) : State
        data class PhotoMore(val choice: PhotoModels.Choice, val missing: Int) : State
        data object AiReady : State
        data class Failed(val why: Why, val detail: String = "") : State
    }
    enum class Why { NOT_MODEL, WRONG, SPACE, IO }

    private val _state = MutableStateFlow<State>(State.Idle)
    val state: StateFlow<State> = _state.asStateFlow()
    /** Not the screen's scope: turning the phone must not stop a copy half-way. */
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)

    /** Starts adding [uri] unless a file is already being added. */
    fun take(uri: Uri) {
        if (_state.value is State.Working) return
        _state.value = State.Working(ai = false, fraction = null)
        scope.launch { _state.value = runCatching { add(uri) }.getOrElse { State.Failed(Why.IO, it.message ?: it.javaClass.simpleName) } }
    }

    fun clear() { if (_state.value !is State.Working) _state.value = State.Idle }

    private suspend fun add(uri: Uri): State {
        val size = BigPair.sizeOf(ctx, uri)
        val m = PhotoChoice.match(photo.known.values.toList(), size)
        return when {
            m != null -> addPhoto(uri, m.file, m.bytes)
            size > 0 && models.accepted.any { it.bytes == size } -> addAi(uri)
            else -> State.Failed(Why.NOT_MODEL)
        }
    }

    private fun addPhoto(uri: Uri, file: String, bytes: Long): State {
        val r = photo.import(listOf(uri))
        if (r.noSpace > 0) return State.Failed(Why.SPACE, android.text.format.Formatter.formatShortFileSize(ctx, bytes + 300_000_000L))
        if (r.installed == 0) return State.Failed(Why.WRONG)
        val files = { c: PhotoModels.Choice -> photo.set(c)?.spec?.models.orEmpty().map { it.file }.toSet() }
        val done = PhotoChoice.completes(file, files(PhotoModels.Choice.PAIR), files(PhotoModels.Choice.FULL),
            photo.available(PhotoModels.Choice.PAIR), photo.available(PhotoModels.Choice.FULL))
        if (done != null) { photo.choice = done; return State.PhotoReady(done) }
        val owner = if (file in files(PhotoModels.Choice.PAIR)) PhotoModels.Choice.PAIR else PhotoModels.Choice.FULL
        return State.PhotoMore(owner, photo.set(owner)?.missing?.size ?: 0)
    }

    private suspend fun addAi(uri: Uri): State {
        _state.value = State.Working(ai = true, fraction = 0f)
        val s = models.import(uri) { st ->
            when (st) {
                is ImportState.Copying -> _state.value = State.Working(ai = true, fraction = st.fraction)
                ImportState.Verifying -> _state.value = State.Working(ai = true, fraction = 1f)
                else -> {}
            }
        }
        return when (s) {
            is ImportState.Ready -> State.AiReady
            is ImportState.Error -> when (s.kind) {
                ImportState.Error.Kind.SPACE -> State.Failed(Why.SPACE, android.text.format.Formatter.formatShortFileSize(ctx, s.detail.toLongOrNull() ?: 0L))
                ImportState.Error.Kind.WRONG_FILE -> State.Failed(Why.WRONG)
                ImportState.Error.Kind.IO -> State.Failed(Why.IO, s.detail)
            }
            else -> State.Failed(Why.IO)
        }
    }
}
