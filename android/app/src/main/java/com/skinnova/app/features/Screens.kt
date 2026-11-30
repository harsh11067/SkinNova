package com.skinnova.app.features

import android.content.Context
import android.content.Intent
import android.graphics.Paint
import android.graphics.Typeface
import android.graphics.pdf.PdfDocument
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import androidx.core.content.FileProvider
import com.skinnova.app.R
import com.skinnova.app.share.CaseSummary
import com.skinnova.app.ui.SessionViewModel
import com.skinnova.app.ui.components.Chip
import com.skinnova.app.ui.components.OutlineButton
import com.skinnova.app.ui.components.Overline
import com.skinnova.app.ui.components.PrimaryButton
import com.skinnova.app.ui.components.SnCard
import com.skinnova.app.ui.components.SpeakButton
import com.skinnova.app.ui.components.TopBar
import com.skinnova.app.ui.screens.CareIntents
import com.skinnova.app.ui.screens.tierRes
import com.skinnova.app.ui.theme.LocalSn
import com.skinnova.app.ui.theme.SnType
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import java.io.File
import java.text.DateFormat
import java.util.Date

/** Learn (plan_v4 B13): short fixed lessons with one question each; nothing is generated. */
@Composable
fun LearnScreen(vm: SessionViewModel, onBack: () -> Unit) {
    val sn = LocalSn.current; val ctx = LocalContext.current
    val lang by vm.c.settings.lang.collectAsState(); val tts by vm.c.settings.tts.collectAsState()
    val lessons = remember { FeatureContent.load(ctx, "lessons")["lessons"]!!.jsonArray.map { it.jsonObject } }
    var open by rememberSaveable { mutableStateOf("") }
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).statusBarsPadding().navigationBarsPadding().padding(18.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
        TopBar(stringResource(R.string.learn_title), onBack)
        lessons.forEach { l ->
            val id = l["id"]!!.jsonPrimitive.content; val title = FeatureContent.t(l["title"]!!.jsonObject, lang); val pts = l["points"]!!.jsonArray.map { FeatureContent.t(it.jsonObject, lang) }
            SnCard(onClick = { open = if (open == id) "" else id }) {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Row { Text(title, style = SnType.title, color = sn.ink, modifier = Modifier.weight(1f)); if (tts && open == id) SpeakButton({ title + ". " + pts.joinToString(" ") }, lang) }
                    if (open == id) {
                        pts.forEach { Text("• $it", style = SnType.body, color = sn.ink) }
                        val q = l["quiz"]!!.jsonObject; val right = q["right"]!!.jsonPrimitive.int; val opts = q["a"]!!.jsonArray.map { FeatureContent.t(it.jsonObject, lang) }
                        // the right answer is stored first; shown in a fixed shuffled order so that "always the top one" does not work
                        val order = remember(id) { opts.indices.sortedBy { (it * 7 + id.sumOf { c -> c.code }) % (opts.size * 3 + 1) } }
                        var picked by remember(id) { mutableStateOf(-1) }
                        Text(FeatureContent.t(q["q"]!!.jsonObject, lang), style = SnType.label, color = sn.ink)
                        order.forEach { i -> Chip((if (picked == i) (if (i == right) "✓ " else "✗ ") else "") + opts[i], picked == i, { picked = i }, Modifier.fillMaxWidth()) }
                        if (picked >= 0 && picked != right) Text(stringResource(R.string.learn_right, opts[right]), style = SnType.caption, color = sn.mut)
                    }
                }
            }
        }
        Text(stringResource(R.string.learn_draft), style = SnType.micro, color = sn.mut)
    }
}

/** Health-worker mode (plan_v4 B9): register by code, referral slip, follow-up, weekly tally. The decision stays the health worker's. */
@Composable
fun FieldScreen(vm: SessionViewModel, onBack: () -> Unit, onScan: () -> Unit) {
    val sn = LocalSn.current; val ctx = LocalContext.current; val scope = rememberCoroutineScope()
    val store = remember { FieldStore(ctx) }
    var list by remember { mutableStateOf<List<Patient>?>(null) }; var err by remember { mutableStateOf(false) }
    val village by vm.c.settings.village.collectAsState()
    suspend fun reload() { runCatching { withContext(Dispatchers.IO) { store.all() } }.onSuccess { list = it }.onFailure { err = true } }
    LaunchedEffect(Unit) { reload() }
    val p = list.orEmpty()
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).statusBarsPadding().navigationBarsPadding().padding(18.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
        TopBar(stringResource(R.string.fw_title), onBack)
        Text(stringResource(R.string.fw_sub), style = SnType.caption, color = sn.mut)
        if (err) Text(stringResource(R.string.fw_err), style = SnType.body, color = sn.urgent)
        OutlinedTextField(village, { vm.c.settings.setVillage(it.take(40)) }, Modifier.fillMaxWidth(), label = { Text(stringResource(R.string.fw_village)) }, singleLine = true)
        PrimaryButton(stringResource(R.string.fw_next), enabled = village.isNotBlank() && !err) { vm.fieldCode = Register.nextCode(village, p.size); onScan() }
        val week = Register.tally(p, java.util.TimeZone.getDefault()).filter { it.week == Register.week(System.currentTimeMillis(), java.util.TimeZone.getDefault()) }
        if (week.isNotEmpty()) SnCard(framed = false) {
            Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Text(stringResource(R.string.fw_week), style = SnType.title, color = sn.ink)
                week.forEach { Text(stringResource(R.string.fw_week_row, it.village, it.seen, it.scabies, it.fungal, it.leprosySign, it.urgent, it.referred, it.reached), style = SnType.body, color = sn.ink) }
                OutlineButton(stringResource(R.string.fw_csv), Modifier.fillMaxWidth()) {
                    val f = File(File(ctx.cacheDir, "reports").apply { mkdirs() }, "skinnova_tally.csv"); f.writeText(Register.tallyCsv(p, java.util.TimeZone.getDefault())); share(ctx, f, "text/csv")
                }
            }
        }
        Overline(stringResource(R.string.fw_patients, p.size))
        p.asReversed().take(60).forEach { x ->
            SnCard(framed = false) {
                Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    Row { Text(x.code, style = SnType.title, color = sn.ink, modifier = Modifier.weight(1f)); Text(stringResource(tierRes(x.tier)), style = SnType.caption, color = sn.tier(com.skinnova.app.model.Tier.parse(x.tier) ?: com.skinnova.app.model.Tier.LOW)) }
                    Text(DateFormat.getDateTimeInstance(DateFormat.SHORT, DateFormat.SHORT).format(Date(x.at)) + " · " + x.village, style = SnType.micro, color = sn.mut)
                    Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                        Chip(stringResource(R.string.fw_referred), x.referred, { scope.launch { withContext(Dispatchers.IO) { store.update(x.code, x.at) { it.copy(referred = !it.referred) } }; reload() } }, Modifier.weight(1f))
                        if (x.referred) Chip(stringResource(R.string.fw_reached), x.reached == "yes", { scope.launch { withContext(Dispatchers.IO) { store.update(x.code, x.at) { it.copy(reached = if (it.reached == "yes") "unknown" else "yes") } }; reload() } }, Modifier.weight(1f))
                    }
                    if (x.referred) OutlineButton(stringResource(R.string.fw_slip), Modifier.fillMaxWidth()) { share(ctx, ReferralSlip.build(ctx, x), "application/pdf") }
                }
            }
        }
        Spacer(Modifier.height(24.dp))
    }
}

internal fun share(ctx: Context, f: File, type: String) {
    val uri = FileProvider.getUriForFile(ctx, ctx.packageName + ".files", f)
    CareIntents.open(ctx, Intent.createChooser(Intent(Intent.ACTION_SEND).setType(type).putExtra(Intent.EXTRA_STREAM, uri).addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION), null))
}

/** One-page referral slip: code, findings, warning signs, date. No name, no photo. */
object ReferralSlip {
    fun build(ctx: Context, p: Patient): File {
        val doc = PdfDocument(); val page = doc.startPage(PdfDocument.PageInfo.Builder(420, 595, 1).create()); val c = page.canvas; var y = 44f
        val h = Paint().apply { textSize = 18f; typeface = Typeface.DEFAULT_BOLD }; val b = Paint().apply { textSize = 12f }; val s = Paint().apply { textSize = 9f }
        fun line(t: String, k: Paint, dy: Float) { var x = t; while (x.isNotEmpty()) { val n = k.breakText(x, true, 340f, null).coerceAtLeast(1); val cut = if (n < x.length) x.lastIndexOf(' ', n).takeIf { it > 0 } ?: n else n; c.drawText(x.substring(0, cut), 40f, y, k); y += dy; x = x.substring(cut).trimStart() } }
        line(ctx.getString(R.string.slip_title), h, 26f); line(ctx.getString(R.string.slip_code, p.code), b, 18f); line(ctx.getString(R.string.slip_village, p.village), b, 18f)
        line(DateFormat.getDateTimeInstance(DateFormat.MEDIUM, DateFormat.SHORT).format(Date(p.at)), b, 24f)
        line(ctx.getString(R.string.slip_level, ctx.getString(tierRes(p.tier))), b, 20f)
        if (p.rules.isNotEmpty()) { line(ctx.getString(R.string.slip_signs), b, 18f); p.rules.forEach { line("• " + CaseSummary.ruleWords(it), b, 17f) } }
        if (p.leprosySign) line("• " + ctx.getString(R.string.slip_leprosy), b, 17f)
        y += 10f; line(ctx.getString(R.string.slip_possible, p.top.replace('_', ' ')), b, 20f); y += 30f; line(ctx.getString(R.string.slip_doctor), b, 60f); line(ctx.getString(R.string.disclaimer), s, 12f)
        doc.finishPage(page)
        val f = File(File(ctx.cacheDir, "reports").apply { mkdirs() }, "referral_${p.code}.pdf"); f.outputStream().use { doc.writeTo(it) }; doc.close(); return f
    }
}

@Composable
fun SavedToRegister(code: String) { val sn = LocalSn.current; Text(stringResource(R.string.fw_saved, code), style = SnType.label, color = sn.accT) }
