package com.skinnova.app

import android.content.Intent
import android.net.Uri
import android.os.Bundle
import androidx.activity.OnBackPressedCallback
import androidx.activity.compose.setContent
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import androidx.core.content.IntentCompat
import com.skinnova.app.ml.PhotoModels
import com.skinnova.app.setup.ModelInbox
import com.skinnova.app.ui.components.OutlineButton
import com.skinnova.app.ui.components.PrimaryButton
import com.skinnova.app.ui.components.SnCard
import com.skinnova.app.ui.theme.LocalSn
import com.skinnova.app.ui.theme.SkinNovaTheme
import com.skinnova.app.ui.theme.SnType

/**
 * "Add to SkinNova": listed when the browser offers to open a finished download (or in Share). Adds a model file without a
 * picker. It stays open while the file is copied, because the read permission the other app granted lives with this screen.
 */
class OpenFileActivity : androidx.activity.ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val c = (application as SkinNovaApp).container
        if (savedInstanceState == null) uriOf(intent)?.let { c.inbox.take(it) }
        // nothing to add (no file handed over, or the screen came back after Android closed the app): close instead of a wrong message
        if (c.inbox.state.value == ModelInbox.State.Idle) { finish(); return }
        val back = object : OnBackPressedCallback(false) { override fun handleOnBackPressed() {} }   // no leaving half-way
        onBackPressedDispatcher.addCallback(this, back)
        setContent {
            val dark by c.settings.dark.collectAsState()
            val st by c.inbox.state.collectAsState()
            LaunchedEffect(st) { back.isEnabled = st is ModelInbox.State.Working }
            SkinNovaTheme(dark) { InboxCard(st, onOpen = { open(); done() }, onDone = { done() }) }
        }
    }

    override fun onNewIntent(intent: Intent) { super.onNewIntent(intent); setIntent(intent); uriOf(intent)?.let { (application as SkinNovaApp).container.inbox.take(it) } }

    private fun uriOf(i: Intent?): Uri? = when (i?.action) {
        Intent.ACTION_VIEW -> i.data
        Intent.ACTION_SEND -> IntentCompat.getParcelableExtra(i, Intent.EXTRA_STREAM, Uri::class.java)
        else -> null
    }

    private fun open() = startActivity(Intent(this, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_SINGLE_TOP))
    private fun done() { (application as SkinNovaApp).container.inbox.clear(); finish() }
}

@Composable
private fun InboxCard(st: ModelInbox.State, onOpen: () -> Unit, onDone: () -> Unit) {
    val sn = LocalSn.current
    Box(Modifier.fillMaxSize().background(Color.Black.copy(alpha = 0.55f)).padding(20.dp), contentAlignment = Alignment.Center) {
        SnCard(Modifier.fillMaxWidth()) {
            Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                Text(stringResource(R.string.inbox_title), style = SnType.title, color = sn.ink)
                val names = mapOf(PhotoModels.Choice.COMPACT to stringResource(R.string.pm_compact), PhotoModels.Choice.PAIR to stringResource(R.string.pm_pair), PhotoModels.Choice.FULL to stringResource(R.string.pm_full))
                val name = { ch: PhotoModels.Choice -> names.getValue(ch) }
                when (st) {
                    ModelInbox.State.Idle -> Text(stringResource(R.string.inbox_not_model), style = SnType.body, color = sn.ink)
                    is ModelInbox.State.Working -> {
                        Text(if (st.ai) stringResource(R.string.inbox_ai_work, ((st.fraction ?: 0f) * 100).toInt()) else stringResource(R.string.inbox_photo_work), style = SnType.body, color = sn.ink)
                        if (st.fraction != null) LinearProgressIndicator(progress = { st.fraction }, modifier = Modifier.fillMaxWidth(), color = sn.acc, trackColor = sn.surf2)
                        else LinearProgressIndicator(Modifier.fillMaxWidth(), color = sn.acc, trackColor = sn.surf2)
                        Text(stringResource(R.string.inbox_keep), style = SnType.caption, color = sn.mut)
                    }
                    is ModelInbox.State.PhotoReady -> { Text("✓ " + stringResource(R.string.inbox_photo_ready, name(st.choice)), style = SnType.body, color = sn.ink); Text(stringResource(R.string.inbox_delete), style = SnType.caption, color = sn.mut) }
                    is ModelInbox.State.PhotoMore -> Text(stringResource(R.string.inbox_photo_more, name(st.choice), st.missing), style = SnType.body, color = sn.ink)
                    ModelInbox.State.AiReady -> { Text("✓ " + stringResource(R.string.inbox_ai_ready), style = SnType.body, color = sn.ink); Text(stringResource(R.string.inbox_delete), style = SnType.caption, color = sn.mut) }
                    is ModelInbox.State.Failed -> Text(when (st.why) {
                        ModelInbox.Why.NOT_MODEL -> stringResource(R.string.inbox_not_model)
                        ModelInbox.Why.WRONG -> stringResource(R.string.inbox_wrong)
                        ModelInbox.Why.SPACE -> stringResource(R.string.inbox_space, st.detail)
                        ModelInbox.Why.IO -> stringResource(R.string.inbox_io)
                    }, style = SnType.body, color = if (st.why == ModelInbox.Why.NOT_MODEL) sn.ink else sn.urgent)
                }
                if (st !is ModelInbox.State.Working) {
                    PrimaryButton(stringResource(R.string.inbox_open), Modifier.fillMaxWidth(), onClick = onOpen)
                    OutlineButton(stringResource(R.string.inbox_done), Modifier.fillMaxWidth(), onClick = onDone)
                }
            }
        }
    }
}
