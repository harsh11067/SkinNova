package com.skinnova.app.ui.screens

import android.content.Context
import android.content.Intent
import android.net.Uri
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import com.skinnova.app.R
import com.skinnova.app.model.Tier
import com.skinnova.app.ui.components.Chip
import com.skinnova.app.ui.components.OutlineButton
import com.skinnova.app.ui.components.PrimaryButton
import com.skinnova.app.ui.components.SnCard
import com.skinnova.app.ui.theme.LocalSn
import com.skinnova.app.ui.theme.SnType

/** Where do I go? (plan_v4 §B5). Every button hands over to another app on the user's tap: SkinNova itself stays offline. */
object CareIntents {
    fun maps(query: String): Intent = Intent(Intent.ACTION_VIEW, Uri.parse("geo:0,0?q=" + Uri.encode(query)))
    fun dial(number: String): Intent = Intent(Intent.ACTION_DIAL, Uri.parse("tel:$number"))     // opens the dialler, never calls by itself
    fun web(url: String): Intent = Intent(Intent.ACTION_VIEW, Uri.parse(url))
    fun share(text: String): Intent = Intent.createChooser(Intent(Intent.ACTION_SEND).setType("text/plain").putExtra(Intent.EXTRA_TEXT, text), null)
    fun sms(text: String): Intent = Intent(Intent.ACTION_SENDTO, Uri.parse("smsto:")).putExtra("sms_body", text)      // opens the SMS app; the person picks who gets it and presses send
    fun open(ctx: Context, i: Intent): Boolean = runCatching { ctx.startActivity(i) }.isSuccess
}

@Composable
fun CareNavCard(tier: Tier, summary: String) {
    if (tier.ordinal < Tier.MODERATE.ordinal) return
    val sn = LocalSn.current; val ctx = LocalContext.current
    var failed by remember { mutableStateOf(false) }
    fun go(i: Intent) { failed = !CareIntents.open(ctx, i) }
    val query = stringResource(if (tier == Tier.URGENT) R.string.care_q_hospital else R.string.care_q_skin)
    SnCard(framed = false, border = if (tier == Tier.URGENT) sn.urgent else null) {
        Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Text(stringResource(R.string.care_title), style = SnType.title, color = sn.ink)
            Text(stringResource(R.string.care_gov), style = SnType.body, color = sn.mut)
            if (tier == Tier.URGENT) {
                PrimaryButton(stringResource(R.string.care_call112), Modifier.fillMaxWidth()) { go(CareIntents.dial("112")) }
                OutlineButton(stringResource(R.string.care_call108), Modifier.fillMaxWidth()) { go(CareIntents.dial("108")) }
            }
            OutlineButton(stringResource(R.string.care_maps), Modifier.fillMaxWidth()) { go(CareIntents.maps(query)) }
            OutlineButton(stringResource(R.string.care_esanjeevani), Modifier.fillMaxWidth()) { go(CareIntents.web("https://esanjeevani.mohfw.gov.in")) }
            OutlineButton(stringResource(R.string.care_share), Modifier.fillMaxWidth()) { go(CareIntents.share(summary)) }
            OutlineButton(stringResource(R.string.care_sms), Modifier.fillMaxWidth()) { go(CareIntents.sms(summary)) }
            if (failed) Text(stringResource(R.string.care_noapp), style = SnType.caption, color = sn.moderate)
            Text(stringResource(R.string.care_private), style = SnType.micro, color = sn.mut)
        }
    }
}

/** Guided touch test (plan_v4 §B3). Deterministic, refer-only; the image model is not used. */
@Composable
fun LeprosyCheckCard(onDone: (Boolean, String, Boolean) -> Unit) {
    val sn = LocalSn.current
    // saveable: the card lives in a lazy list and a collapsible row; scrolling away must not erase the answers
    var open by androidx.compose.runtime.saveable.rememberSaveable { mutableStateOf(false) }
    var patch by androidx.compose.runtime.saveable.rememberSaveable { mutableStateOf<Boolean?>(null) }
    var feeling by androidx.compose.runtime.saveable.rememberSaveable { mutableStateOf<String?>(null) }
    var nerve by androidx.compose.runtime.saveable.rememberSaveable { mutableStateOf<Boolean?>(null) }
    var done by androidx.compose.runtime.saveable.rememberSaveable { mutableStateOf(false) }
    SnCard(framed = false) {
        Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
            com.skinnova.app.ui.components.CardTitle(stringResource(R.string.lep_title))
            Text(stringResource(R.string.lep_intro), style = SnType.caption, color = sn.mut)
            if (!open) OutlineButton(stringResource(R.string.lep_start), Modifier.fillMaxWidth()) { open = true }
            else {
                @Composable fun yn(q: Int, v: Boolean?, set: (Boolean) -> Unit) {
                    Text(stringResource(q), style = SnType.label, color = sn.ink)
                    Chip(stringResource(R.string.yes), v == true, { set(true); done = false }, Modifier.fillMaxWidth())
                    Chip(stringResource(R.string.no), v == false, { set(false); done = false }, Modifier.fillMaxWidth())
                }
                yn(R.string.lep_patch, patch) { patch = it }
                if (patch == true) {
                    Text(stringResource(R.string.lep_how), style = SnType.body, color = sn.ink)
                    listOf("same" to R.string.lep_same, "reduced" to R.string.lep_reduced, "unsure" to R.string.lep_unsure).forEach { (k, l) ->
                        Chip(stringResource(l), feeling == k, { feeling = k; done = false }, Modifier.fillMaxWidth())
                    }
                }
                yn(R.string.lep_nerve, nerve) { nerve = it }
                val ready = patch != null && nerve != null && (patch == false || feeling != null)
                PrimaryButton(stringResource(if (done) R.string.lep_done else R.string.lep_check), Modifier.fillMaxWidth(), enabled = ready && !done) {
                    onDone(patch!!, if (patch == true) feeling!! else "same", nerve!!); done = true
                }
                if (done && patch == true && feeling == "same" && nerve == false) Text(stringResource(R.string.lep_ok), style = SnType.body, color = sn.mut)
            }
        }
    }
}
