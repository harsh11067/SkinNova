package com.skinnova.app.features

import android.content.Context
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.foundation.Image
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.ui.draw.clip
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.res.painterResource
import com.skinnova.app.ui.components.categoryNameRes
import com.skinnova.app.ui.components.Toggle
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import com.skinnova.app.R
import com.skinnova.app.model.FinalResult
import com.skinnova.app.model.SnJson
import com.skinnova.app.ui.SessionViewModel
import com.skinnova.app.ui.components.Chip
import com.skinnova.app.ui.components.OutlineButton
import com.skinnova.app.ui.components.PrimaryButton
import com.skinnova.app.ui.components.SnCard
import com.skinnova.app.ui.components.SpeakButton
import com.skinnova.app.ui.screens.CareIntents
import com.skinnova.app.ui.theme.LocalSn
import com.skinnova.app.ui.theme.SnType
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive

/** assets/features/{household,lessons}.json: fixed, versioned content (draft until a clinician reviews it), English and Hindi. */
object FeatureContent {
    private val cache = HashMap<String, JsonObject>()
    @Synchronized fun load(ctx: Context, name: String): JsonObject = cache.getOrPut(name) { SnJson.parseToJsonElement(ctx.assets.open("features/$name.json").bufferedReader().readText()).jsonObject }
    fun t(o: JsonObject, lang: String): String = (o[lang] ?: o["en"]!!).jsonPrimitive.content
}

@Composable
fun HouseholdCard(r: FinalResult, tts: Boolean, lang: String) {
    val plan = Household.planFor(r) ?: return
    val sn = LocalSn.current; val ctx = LocalContext.current
    val h = remember { FeatureContent.load(ctx, "household") }
    val p = h["plans"]!!.jsonObject[plan]!!.jsonObject
    val steps = p["steps"]!!.jsonArray.map { FeatureContent.t(it.jsonObject, lang) }
    val done = remember(r.createdAt) { androidx.compose.runtime.mutableStateListOf<Int>() }
    SnCard(framed = false) {
        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Row { Text(FeatureContent.t(p["title"]!!.jsonObject, lang), style = SnType.title, color = sn.ink, modifier = Modifier.weight(1f)); if (tts) SpeakButton({ steps.joinToString(" ") }, lang) }
            Text(stringResource(R.string.hh_sub), style = SnType.caption, color = sn.mut)
            steps.forEachIndexed { i, s -> Chip((if (i in done) "✓  " else "○  ") + s, i in done, { if (!done.remove(i)) done.add(i) }, Modifier.fillMaxWidth()) }
            OutlineButton(stringResource(R.string.hh_note), Modifier.fillMaxWidth()) { CareIntents.open(ctx, CareIntents.share(FeatureContent.t(h["school_note"]!!.jsonObject, lang))) }
        }
    }
}

/** Type or paste what is printed on the tube. Says what it read and nothing more. */
@Composable
fun CreamCard(vm: SessionViewModel, r: FinalResult) {
    val sn = LocalSn.current
    var open by rememberSaveable(r.createdAt) { mutableStateOf(false) }
    var text by rememberSaveable(r.createdAt) { mutableStateOf("") }
    var out by remember(r.createdAt) { mutableStateOf<CreamCheck.Out?>(null) }
    SnCard(framed = false) {
        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            com.skinnova.app.ui.components.CardTitle(stringResource(R.string.cream_title))
            if (!open) { Text(stringResource(R.string.cream_sub), style = SnType.caption, color = sn.mut); OutlineButton(stringResource(R.string.cream_open), Modifier.fillMaxWidth()) { open = true } }
            else {
                OutlinedTextField(text, { text = it.take(600); out = null }, Modifier.fillMaxWidth(), label = { Text(stringResource(R.string.cream_field)) }, minLines = 2)
                PrimaryButton(stringResource(R.string.cream_check_btn), enabled = text.isNotBlank()) { out = CreamCheck.check(text, CreamCheck.fungalPossible(r), r.answers.bodySite, r.answers.ageBand).also { vm.applyCream(it) } }
                out?.let { o ->
                    when (o.status) {
                        CreamCheck.Status.unreadable -> Text(stringResource(R.string.cream_unreadable), style = SnType.body, color = sn.ink)
                        CreamCheck.Status.none_found -> Text(stringResource(R.string.cream_none), style = SnType.body, color = sn.ink)
                        CreamCheck.Status.steroid -> {
                            Text(stringResource(R.string.cream_found, o.found.joinToString(", ")), style = SnType.label, color = sn.ink)
                            if ("fungal" in o.reasons) Text(stringResource(R.string.cream_why_fungal), style = SnType.body, color = sn.ink)
                            if ("sensitive_site" in o.reasons) Text(stringResource(R.string.cream_why_site), style = SnType.body, color = sn.ink)
                            if ("child" in o.reasons) Text(stringResource(R.string.cream_why_child), style = SnType.body, color = sn.ink)
                            Text(stringResource(R.string.cream_show), style = SnType.body, color = sn.ink)
                        }
                    }
                }
            }
        }
    }
}

/** "Is it getting better?" on a saved result (day 7 and 14), and what the doctor said. */
@Composable
fun FollowUpCard(vm: SessionViewModel, r: FinalResult) {
    val sn = LocalSn.current
    val days = ((System.currentTimeMillis() - r.createdAt) / 86_400_000L).toInt()
    var says by rememberSaveable(r.createdAt) { mutableStateOf(r.doctorSays ?: "") }
    SnCard(framed = false) {
        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            com.skinnova.app.ui.components.CardTitle(stringResource(R.string.ci_title))
            if (r.checkIns.isEmpty() && days < 1) Text(stringResource(R.string.ci_later), style = SnType.caption, color = sn.mut)
            else {
                r.checkIns.forEach { Text(stringResource(R.string.ci_row, it.days, stringResource(ciRes(it.answer))), style = SnType.caption, color = sn.mut) }
                Text(stringResource(R.string.ci_ask), style = SnType.label, color = sn.ink)
                listOf("better", "same", "worse").forEach { a -> Chip(stringResource(ciRes(a)), false, { vm.addCheckIn(days, a) }, Modifier.fillMaxWidth()) }
            }
            Text(stringResource(R.string.dr_title), style = SnType.label, color = sn.ink)
            OutlinedTextField(says, { says = it.take(120) }, Modifier.fillMaxWidth(), label = { Text(stringResource(R.string.dr_field)) }, singleLine = true)
            OutlineButton(stringResource(if (r.doctorSays != null && r.doctorSays == says.trim()) R.string.dr_saved else R.string.dr_save), Modifier.fillMaxWidth().heightIn(min = 52.dp)) { vm.setDoctorSays(says.trim()) }
            Text(stringResource(R.string.dr_local), style = SnType.micro, color = sn.mut)
        }
    }
}

private fun ciRes(a: String) = when (a) { "better" -> R.string.ci_better; "same" -> R.string.ci_same; else -> R.string.ci_worse }

/** Example photos of the categories already in this result (plan_v4 B10, FT7): redistributable CC BY 4.0 only (assets/library/credits.json). Examples, never "matches". */
object Examples {
    data class Photo(val res: String, val tone: String)
    fun of(credits: JsonObject, key: String, tone: String): List<Photo> {
        val l = credits["photos"]!!.jsonObject[key]?.jsonArray?.map { it.jsonObject }.orEmpty().filter { it["license"]?.jsonPrimitive?.content == "CC BY 4.0" }.map { Photo(it["res"]!!.jsonPrimitive.content, it["tone"]?.jsonPrimitive?.content ?: "unknown") }
        return l.sortedBy { if (it.tone == tone) 0 else 1 }          // photos on the person's own skin tone first
    }
}

@Composable
fun ExamplesCard(r: FinalResult) {
    val rows = exampleRows(r)
    if (rows.isEmpty()) return
    var open by rememberSaveable(r.createdAt) { mutableStateOf(false) }
    ExamplesBody(rows, open || com.skinnova.app.ui.components.LocalCardFlat.current) { open = true }   // opened from "More for you": show the photos at once
}

/** Example photos per listed condition (drawable ids, up to 3, matched to the user's skin tone); empty = the card is not shown. */
@Composable
fun exampleRows(r: FinalResult): List<Pair<String, List<Int>>> {
    val ctx = LocalContext.current
    val credits = remember { SnJson.parseToJsonElement(ctx.assets.open("library/credits.json").bufferedReader().readText()).jsonObject }
    val keys = r.output.possibleCategories.map { it.key }.filter { it != "other" }.distinct()
    return remember(r.createdAt, keys) { keys.map { k -> k to Examples.of(credits, k, r.answers.skinTone).map { ctx.resources.getIdentifier(it.res, "drawable", ctx.packageName) }.filter { it != 0 }.take(3) }.filter { it.second.isNotEmpty() } }
}

@Composable
private fun ExamplesBody(rows: List<Pair<String, List<Int>>>, open: Boolean, onOpen: () -> Unit) {
    val sn = LocalSn.current
    SnCard(framed = false) {
        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            com.skinnova.app.ui.components.CardTitle(stringResource(R.string.ex_title)); Text(stringResource(R.string.ex_sub), style = SnType.caption, color = sn.mut)
            if (!open) OutlineButton(stringResource(R.string.ex_show), Modifier.fillMaxWidth()) { onOpen() }
            else rows.forEach { (k, l) ->
                val name = stringResource(categoryNameRes(k)); Text(name, style = SnType.label, color = sn.ink)
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) { l.forEach { Image(painterResource(it), name, Modifier.weight(1f).aspectRatio(1f).clip(RoundedCornerShape(14.dp)), contentScale = ContentScale.Crop) }; repeat(3 - l.size) { androidx.compose.foundation.layout.Spacer(Modifier.weight(1f)) } }
            }
        }
    }
}

/** Two separate yes/no choices, then the system share sheet. Nothing is sent by the app itself. */
@Composable
fun ContributeCard(vm: SessionViewModel, r: FinalResult) {
    val sn = LocalSn.current; val ctx = LocalContext.current
    var open by rememberSaveable(r.createdAt) { mutableStateOf(false) }; var care by rememberSaveable(r.createdAt) { mutableStateOf(false) }; var improve by rememberSaveable(r.createdAt) { mutableStateOf(false) }; var seen by rememberSaveable(r.createdAt) { mutableStateOf(false) }; var fail by remember { mutableStateOf(false) }
    SnCard(framed = false) {
        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            com.skinnova.app.ui.components.CardTitle(stringResource(R.string.ct_title)); Text(stringResource(R.string.ct_body), style = SnType.caption, color = sn.mut)
            if (!open) OutlineButton(stringResource(R.string.ct_open), Modifier.fillMaxWidth()) { open = true }
            else {
                Chip((if (care) "✓  " else "○  ") + stringResource(R.string.ct_care), care, { care = !care }, Modifier.fillMaxWidth())
                Chip((if (improve) "✓  " else "○  ") + stringResource(R.string.ct_improve), improve, { improve = !improve }, Modifier.fillMaxWidth())
                if (r.doctorSays != null) Chip((if (seen) "✓  " else "○  ") + stringResource(R.string.ct_doctor, r.doctorSays), seen, { seen = !seen }, Modifier.fillMaxWidth())
                PrimaryButton(stringResource(R.string.ct_share), enabled = care) { vm.shareCase(improve, if (seen) "doctor" else null, ctx) { fail = true } }
                if (fail) Text(stringResource(R.string.ct_fail), style = SnType.caption, color = sn.urgent)
                Text(stringResource(R.string.ct_withdraw), style = SnType.micro, color = sn.mut)
            }
        }
    }
}
