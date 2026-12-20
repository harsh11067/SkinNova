package com.skinnova.app.ui.screens

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import com.skinnova.app.R
import com.skinnova.app.model.Tier
import com.skinnova.app.safety.RedFlagRules
import com.skinnova.app.ui.components.Chip
import com.skinnova.app.ui.components.OutlineButton
import com.skinnova.app.ui.components.PrimaryButton
import com.skinnova.app.ui.components.SnCard
import com.skinnova.app.ui.theme.LocalSn
import com.skinnova.app.ui.theme.SnType

/** Early warning signs of the serious conditions this photo cannot rule out ([RedFlagRules.signsWanted]), each with a one-minute
 *  check. Every text is a reviewed string; every check is a deterministic rule twinned in ml/eval/redflags.py and can only raise
 *  the advice level ([onCheck]: which check, its level, its message key). */
@Composable
fun WarningSignsCard(kinds: List<String>, createdAt: Long, onCheck: (String, Tier, String?) -> Unit, onLeprosy: (Boolean, String, Boolean) -> Unit) {
    if (kinds.isEmpty()) return
    val sn = LocalSn.current
    SnCard(framed = false) {
        Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Text(stringResource(R.string.ws_title), style = SnType.title, color = sn.ink)
            Text(stringResource(R.string.ws_sub), style = SnType.caption, color = sn.mut)
            kinds.forEach { k ->
                when (k) {
                    "reaction" -> Section(k, createdAt, R.string.ws_reaction_title, listOf(R.string.ws_reaction_s1, R.string.ws_reaction_s2, R.string.ws_reaction_s3, R.string.ws_reaction_s4)) { ReactionCheck(onCheck) }
                    "glass" -> Section(k, createdAt, R.string.ws_glass_title, listOf(R.string.ws_glass_s1, R.string.ws_glass_s2, R.string.ws_glass_s3)) { GlassCheck(onCheck) }
                    "mole" -> Section(k, createdAt, R.string.ws_mole_title, listOf(R.string.ws_mole_s1, R.string.ws_mole_s2, R.string.ws_mole_s3, R.string.ws_mole_s4, R.string.ws_mole_s5, R.string.ws_mole_s6)) { MoleCheck(onCheck) }
                    "leprosy" -> Section(k, createdAt, R.string.ws_lep_title, listOf(R.string.ws_lep_s1, R.string.ws_lep_s2, R.string.ws_lep_s3, R.string.ws_lep_s4), gated = false) {
                        LeprosyCheckCard(onLeprosy) }
                }
            }
        }
    }
}

@Composable
private fun Section(kind: String, createdAt: Long, title: Int, signs: List<Int>, gated: Boolean = true, check: @Composable () -> Unit) {
    val sn = LocalSn.current
    var open by rememberSaveable(kind, createdAt) { mutableStateOf(false) }
    Column(Modifier.fillMaxWidth().clip(RoundedCornerShape(16.dp)).background(sn.surf2).padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
        Text(stringResource(title), style = SnType.label, color = sn.ink)
        Text(stringResource(R.string.ws_signs), style = SnType.overline, color = sn.mut)
        signs.forEach { s -> Row { Text("•  ", color = sn.urgent, style = SnType.body); Text(stringResource(s), style = SnType.body, color = sn.ink) } }
        if (gated && !open) OutlineButton(stringResource(R.string.ws_check), Modifier.fillMaxWidth()) { open = true } else check()
    }
}

/** Shared tail of a check: the button, then the outcome in words (the raised level shows on the result itself). */
@Composable
private fun Outcome(ready: Boolean, done: Boolean, msg: String?, okText: Int, onGo: () -> Unit) {
    val sn = LocalSn.current
    PrimaryButton(stringResource(if (done) R.string.ws_done else R.string.ws_see), Modifier.fillMaxWidth(), enabled = ready && !done) { onGo() }
    if (done) {
        val res = msg?.let { com.skinnova.app.ui.components.ruleMessageRes(it) }
        Text(stringResource(res ?: okText), style = SnType.body, color = if (res != null) sn.urgent else sn.mut)
    }
}

@Composable
private fun MoleCheck(onCheck: (String, Tier, String?) -> Unit) {
    val sn = LocalSn.current
    var ticks by rememberSaveable { mutableStateOf(listOf<String>()) }
    var acral by rememberSaveable { mutableStateOf(false) }; var heal by rememberSaveable { mutableStateOf(false) }
    var done by rememberSaveable { mutableStateOf(false) }; var msg by rememberSaveable { mutableStateOf<String?>(null) }
    Text(stringResource(R.string.ws_mole_q), style = SnType.body, color = sn.ink)
    listOf("size" to R.string.ws_mole_size, "shape" to R.string.ws_mole_shape, "colour" to R.string.ws_mole_colour, "d7" to R.string.ws_mole_d7,
        "inflamed" to R.string.ws_mole_inflamed, "oozing" to R.string.ws_mole_oozing, "sensation" to R.string.ws_mole_sensation).forEach { (k, l) ->
        Chip(stringResource(l), k in ticks, { ticks = if (k in ticks) ticks - k else ticks + k; done = false }, Modifier.fillMaxWidth())
    }
    Chip(stringResource(R.string.ws_mole_acral), acral, { acral = !acral; done = false }, Modifier.fillMaxWidth())
    Chip(stringResource(R.string.ws_mole_heal), heal, { heal = !heal; done = false }, Modifier.fillMaxWidth())
    Text(stringResource(R.string.ws_mole_src), style = SnType.micro, color = sn.mut)
    Outcome(true, done, msg, R.string.ws_mole_ok) { val (t, m) = RedFlagRules.moleCheck(ticks.toSet(), acral, heal); msg = m; done = true; onCheck("mole", t, m) }
}

@Composable
private fun GlassCheck(onCheck: (String, Tier, String?) -> Unit) {
    val sn = LocalSn.current
    var stays by rememberSaveable { mutableStateOf<Boolean?>(null) }; var unwell by rememberSaveable { mutableStateOf<Boolean?>(null) }
    var done by rememberSaveable { mutableStateOf(false) }; var msg by rememberSaveable { mutableStateOf<String?>(null) }
    Text(stringResource(R.string.ws_glass_how), style = SnType.body, color = sn.ink)
    YesNo(R.string.ws_glass_q1, stays) { stays = it; done = false }
    YesNo(R.string.ws_glass_q2, unwell) { unwell = it; done = false }
    Outcome(stays != null && unwell != null, done, msg, R.string.ws_glass_ok) { val (t, m) = RedFlagRules.glassCheck(stays!!, unwell!!); msg = m; done = true; onCheck("glass", t, m) }
}

@Composable
private fun ReactionCheck(onCheck: (String, Tier, String?) -> Unit) {
    var mucosa by rememberSaveable { mutableStateOf<Boolean?>(null) }; var peel by rememberSaveable { mutableStateOf<Boolean?>(null) }
    var done by rememberSaveable { mutableStateOf(false) }; var msg by rememberSaveable { mutableStateOf<String?>(null) }
    YesNo(R.string.ws_reaction_q1, mucosa) { mucosa = it; done = false }
    YesNo(R.string.ws_reaction_q2, peel) { peel = it; done = false }
    Outcome(mucosa != null && peel != null, done, msg, R.string.ws_reaction_ok) { val (t, m) = RedFlagRules.reactionCheck(mucosa!!, peel!!); msg = m; done = true; onCheck("reaction", t, m) }
}

@Composable
private fun YesNo(q: Int, v: Boolean?, set: (Boolean) -> Unit) {
    val sn = LocalSn.current
    Text(stringResource(q), style = SnType.label, color = sn.ink)
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        Chip(stringResource(R.string.yes), v == true, { set(true) }, Modifier.weight(1f))
        Chip(stringResource(R.string.no), v == false, { set(false) }, Modifier.weight(1f))
    }
}
