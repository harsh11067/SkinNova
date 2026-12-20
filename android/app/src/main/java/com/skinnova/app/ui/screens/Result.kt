package com.skinnova.app.ui.screens

import kotlinx.coroutines.launch
import androidx.compose.animation.animateContentSize
import androidx.compose.animation.core.tween
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.saveable.rememberSaveableStateHolder
import com.skinnova.app.ui.components.AiDots
import com.skinnova.app.ui.components.AiSpark
import com.skinnova.app.ui.components.CardTitle
import com.skinnova.app.ui.components.GrowBar
import com.skinnova.app.ui.components.MoreTile
import com.skinnova.app.ui.components.RevealOnce
import com.skinnova.app.ui.components.TypewriterText
import com.skinnova.app.ui.components.reduceMotion
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.skinnova.app.R
import com.skinnova.app.ml.AnalysisState
import com.skinnova.app.model.FinalResult
import com.skinnova.app.model.Mode
import com.skinnova.app.model.Tier
import com.skinnova.app.ui.SessionViewModel
import com.skinnova.app.ui.components.Bar
import com.skinnova.app.ui.components.Disclaimer
import com.skinnova.app.ui.components.OutlineButton
import com.skinnova.app.ui.components.SpeakButton
import com.skinnova.app.ui.components.RedFlagBanner
import com.skinnova.app.ui.components.SmallTag
import com.skinnova.app.ui.components.SnCard
import com.skinnova.app.ui.components.SpinRing
import com.skinnova.app.ui.components.TopBar
import com.skinnova.app.ui.components.TriageCard
import com.skinnova.app.ui.components.categoryNameRes
import com.skinnova.app.ui.components.ruleMessageRes
import com.skinnova.app.ui.theme.LocalSn
import com.skinnova.app.ui.theme.SnType

/** The result list's test tag: it is lazy, so tests scroll it with performScrollToNode (rows off screen are not composed). */
const val RESULT_LIST = "result_list"

@Composable
fun AnalyzingScreen(vm: SessionViewModel, onDone: () -> Unit, onCancel: () -> Unit, onExplore: () -> Unit = {}) {
    val sn = LocalSn.current
    val st by vm.state.collectAsState()
    val photo by vm.photo.collectAsState()
    val early by vm.result.collectAsState()
    // result first (v2.1 item 2): leave as soon as the early result exists; Gemma keeps writing in the background
    androidx.compose.runtime.LaunchedEffect(st, early) { if (st is AnalysisState.Done || early != null) onDone() }
    val order = listOf(R.string.an_step_photo, R.string.an_step_cv, R.string.an_step_rules, R.string.an_step_llm, R.string.an_step_translate)
    val idx = when (st) {
        AnalysisState.CheckingPhoto -> 0; AnalysisState.Classifying -> 1; AnalysisState.Rules -> 2
        AnalysisState.LoadingModel, is AnalysisState.Generating, AnalysisState.Validating -> 3; AnalysisState.Translating -> 4; else -> 0
    }
    val early0 by vm.early.collectAsState()
    val looking by vm.bigLooking.collectAsState()
    val ring = if (early0 != null) 150.dp else 220.dp   // smaller once the early look needs the space
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).statusBarsPadding().navigationBarsPadding().padding(horizontal = 26.dp, vertical = 24.dp),
        horizontalAlignment = Alignment.CenterHorizontally) {
        Box(Modifier.size(ring), contentAlignment = Alignment.Center) {
            val llmBusy = st is AnalysisState.LoadingModel || st is AnalysisState.Generating || st is AnalysisState.Validating
            SpinRing(ring, sn.line, 18000, dotted = false, spinning = !llmBusy)
            Box(Modifier.size(ring * 0.84f), contentAlignment = Alignment.Center) { SpinRing(ring * 0.84f, sn.acc, 9000, reverse = true, spinning = !llmBusy) }
            photo?.let { Image(it.asImageBitmap(), null, Modifier.size(ring * 0.65f).clip(CircleShape), contentScale = ContentScale.Crop) }
        }
        Spacer(Modifier.height(30.dp))
        Text(stringResource(R.string.an_title), style = SnType.headline, color = sn.ink)
        Spacer(Modifier.height(8.dp))
        Text(stringResource(R.string.an_sub), style = SnType.caption, color = sn.mut)
        Spacer(Modifier.height(24.dp))
        SnCard(framed = false) {
            Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                order.forEachIndexed { k, l ->
                    if (k == 4 && vm.c.settings.lang.value == "en") return@forEachIndexed
                    val done = k < idx; val cur = k == idx
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Box(Modifier.size(22.dp).clip(RoundedCornerShape(8.dp)).background(if (done) sn.acc else sn.surf2)
                            .border(1.dp, if (cur) sn.acc else sn.line2, RoundedCornerShape(8.dp)), contentAlignment = Alignment.Center) {
                            Text(if (done) "✓" else if (cur) "•" else "", color = sn.onAcc, fontSize = 11.sp)
                        }
                        Spacer(Modifier.width(12.dp))
                        Text(stringResource(l), style = SnType.body, color = if (done || cur) sn.ink else sn.mut)
                    }
                }
            }
        }
        Spacer(Modifier.height(12.dp))
        if (st !is AnalysisState.Failed) { AiDots(null); Spacer(Modifier.height(12.dp)) }
        val early by vm.early.collectAsState()
        early?.let { EarlyLookCard(it) }
        if (looking && st is AnalysisState.Classifying) Text(stringResource(R.string.big_looking), style = SnType.body, color = sn.ink)
        if (st !is AnalysisState.Failed) { Spacer(Modifier.height(12.dp)); NotifyExplore(onExplore) }
        when (val s = st) {
            AnalysisState.LoadingModel -> Text(stringResource(R.string.an_loading_model), style = SnType.caption, color = sn.mut)
            // never the model's raw, unchecked text: only validated output reaches the screen (V7)
            is AnalysisState.Generating -> Text(stringResource(if (s.partialText.isEmpty()) R.string.an_reading else R.string.wb_writing), style = SnType.caption, color = sn.mut)
            is AnalysisState.Failed -> Text(s.message, style = SnType.caption, color = sn.urgent)
            else -> {}
        }
        Spacer(Modifier.height(16.dp))
        KeepRunningTip()
        OutlineButton(stringResource(R.string.an_cancel), Modifier.fillMaxWidth()) { vm.cancel(); onCancel() }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun ResultScreen(vm: SessionViewModel, onHome: () -> Unit, onRetake: () -> Unit, onLearn: (String) -> Unit, onTrack: () -> Unit, onExplore: () -> Unit = {}) {
    val sn = LocalSn.current
    androidx.compose.runtime.DisposableEffect(Unit) { vm.resultOnScreen = true; com.skinnova.app.notify.Notifier.cancelReady(vm.c.ctx); onDispose { vm.resultOnScreen = false } }
    val res by vm.result.collectAsState()
    val photo by vm.photo.collectAsState()
    val history by vm.c.settings.history.collectAsState()
    val tts by vm.c.settings.tts.collectAsState()
    val appLang by vm.c.settings.lang.collectAsState()
    val pending by vm.pending.collectAsState()
    val updated by vm.updatedTop.collectAsState()
    // screen-lifetime state, kept across the early → full swap: cards that made their entrance, open "More for you" rows, their inner state
    val seen = remember { HashSet<String>() }; val startedAt = remember { android.os.SystemClock.uptimeMillis() }
    val openRows = remember { mutableStateMapOf<String, Boolean>() }
    val holder = rememberSaveableStateHolder()
    var watchedWriting by remember { mutableStateOf(false) }   // the user saw the model write: its explanation types itself in when it lands
    LaunchedEffect(pending) { if (pending) watchedWriting = true }
    val still = reduceMotion()
    val r: FinalResult = res ?: return
    var showHi by remember(r.createdAt) { mutableStateOf(r.localized != null && r.lang == "hi") }   // re-read when the full result swaps in
    var saved by remember(r.createdAt) { mutableStateOf(vm.savedId != null) }
    var askSave by remember { mutableStateOf(false) }
    LaunchedEffect(r.localized) { if (r.localized != null && !showHi) showHi = true }
    val loc = if (showHi) r.localized else null
    val lang = if (showHi) "hi" else "en"
    val topOther = r.output.possibleCategories.firstOrNull()?.key == "other"
    val uncertain = topOther || r.output.uncertainty.level == "high" || (r.cvTop3.firstOrNull()?.p ?: 0.0) < 0.5
    val tier = Tier.parse(r.finalTier) ?: Tier.MODERATE
    val p = r.cvTop3.associate { it.key to it.p }
    // everything a list item needs from resources or composables is read here (the list builder itself is not composable)
    val msgs = r.ruleMessages.mapNotNull { k -> ruleMessageRes(k)?.let { if (k.startsWith("rf_t")) stringResource(it, "") else stringResource(it) } }
    val careSummary = stringResource(R.string.care_summary, stringResource(tierRes(r.finalTier)),
        r.output.possibleCategories.map { stringResource(categoryNameRes(it.key)) }.joinToString(", "), answerChips(r).joinToString(", "))
    val household = com.skinnova.app.features.Household.planFor(r) != null
    val growth = com.skinnova.app.ml.V4View.growthWarning(tier, r.cvTop3, r.leaves, r.answers)
    val keepPhoto = com.skinnova.app.share.Privacy.keepPhoto(r.answers.bodySite)
    val hasRelief = reliefAvailable(vm, r, tier)
    val hasExamples = !r.noPhoto && com.skinnova.app.features.exampleRows(r).isNotEmpty()
    val pre = vm.c.cv.pre?.let { q -> if (r.photoModel.isNotEmpty()) vm.c.photo.byName(r.photoModel)?.spec?.let { q.copy(t_leaf = it.t_leaf, t_group = it.t_group) } else q }
    LazyColumn(Modifier.fillMaxSize().statusBarsPadding().navigationBarsPadding().testTag(RESULT_LIST),
        contentPadding = PaddingValues(start = 18.dp, end = 18.dp, top = 8.dp, bottom = 24.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
        var order = 0
        fun card(key: String, content: @Composable () -> Unit) { val o = order++; item(key = key) {
            Box(if (still) Modifier else Modifier.animateItem(fadeInSpec = tween(320), fadeOutSpec = tween(180))) { RevealOnce(key, o, seen, startedAt) { content() } } } }
        fun more(key: String, title: Int, teaser: Int, glyph: String, content: @Composable () -> Unit) = card(key) {
            MoreTile(key, stringResource(title), stringResource(teaser), glyph, openRows[key] == true, { openRows[key] = openRows[key] != true }, holder, content) }

        item(key = "top") { TopBar(stringResource(R.string.res_title), onHome) }
        if (pending) card("writing") { WritingBanner(vm, onExplore) }
        if (updated) card("updated") {
            Box(Modifier.clip(RoundedCornerShape(12.dp)).background(sn.surf2).border(1.dp, sn.acc, RoundedCornerShape(12.dp))
                .padding(horizontal = 12.dp, vertical = 6.dp)) { Text("✦ " + stringResource(R.string.res_updated), style = SnType.caption, color = sn.accT) }
        }
        card("photo") {
            Row(verticalAlignment = Alignment.CenterVertically) {
                photo?.let {
                    Box(Modifier.size(112.dp).clip(RoundedCornerShape(26.dp)).border(1.5.dp, sn.acc, RoundedCornerShape(26.dp)).padding(4.dp)) {
                        Image(it.asImageBitmap(), null, Modifier.fillMaxSize().clip(RoundedCornerShape(21.dp)), contentScale = ContentScale.Crop)
                    }
                }
                Spacer(Modifier.width(14.dp))
                FlowRow(Modifier.weight(1f), horizontalArrangement = Arrangement.spacedBy(6.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    Text(stringResource(R.string.res_answers), style = SnType.overline.copy(fontSize = 10.sp), color = sn.mut, modifier = Modifier.fillMaxWidth())
                    answerChips(r).forEach { SmallTag(it) }
                }
            }
        }
        // 1 red flags (strings.xml, never LLM text)
        if (msgs.isNotEmpty()) card("flags") { RedFlagBanner(msgs) }
        // 2 triage
        card("triage") { Column { TriageCard(tier); WhyTierText(r) } }
        if (r.mode == Mode.basic && !r.noPhoto && r.fallbackReason != com.skinnova.app.ml.AnalysisPipeline.PENDING) card("basic") {
            Box(Modifier.fillMaxWidth().clip(RoundedCornerShape(20.dp)).background(sn.surf2).padding(14.dp)) {
                Text(stringResource(if (r.fallbackReason == com.skinnova.app.ml.AnalysisPipeline.STOPPED) R.string.res_stopped else R.string.res_basic_mode),
                    style = SnType.caption, color = sn.mut)
            }
        }
        // 2a where to go (MODERATE and above); household plan (scabies) when it applies
        if (tier != Tier.LOW) card("carenav") { CareNavCard(tier, careSummary) }
        if (household) card("household") { com.skinnova.app.features.HouseholdCard(r, tts, appLang) }
        // 2b no clear match: "other" leads → say what that means and show the closest known conditions (never a dead end)
        if (topOther && !r.noPhoto) card("nomatch") {
            SnCard(framed = true) {
                Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    Text(stringResource(R.string.res_nomatch_title), style = SnType.title, color = sn.ink)
                    Text(stringResource(R.string.res_nomatch_body), style = SnType.body, color = sn.mut)
                    // a 2nd "other" in a row (e.g. after a retake): recommend a doctor — the advice level itself is unchanged
                    if (vm.otherStreak >= 2) Text("⚠  " + stringResource(R.string.res_nomatch_twice), style = SnType.body, color = sn.urgent)
                    Text(stringResource(R.string.res_nomatch_tips), style = SnType.caption, color = sn.accT)
                    OutlineButton(stringResource(R.string.res_nomatch_retake), Modifier.fillMaxWidth()) { onRetake() }
                }
            }
        }
        // 3 possible categories (likelihood words; bar = calibrated image-model score, no big numbers)
        card("possible") {
            SnCard {
                Column {
                    Text(stringResource(R.string.res_possible), style = SnType.title, color = sn.ink)
                    Spacer(Modifier.height(4.dp))
                    Text(stringResource(R.string.res_possible_sub), style = SnType.caption, color = sn.mut)
                    Spacer(Modifier.height(14.dp))
                    // "other" first and fewer than 3 rows → add the image model's next closest known conditions (as less likely)
                    val shown = r.output.possibleCategories.map { it.key }.toSet()
                    val extra = if (!topOther) emptyList() else r.cvTop3.filter { it.key !in shown && it.key != "other" }
                        .take(3 - r.output.possibleCategories.size.coerceAtMost(3))
                        .map { com.skinnova.app.model.Category(it.key, "less_likely", stringResource(R.string.res_nomatch_why)) }
                    (r.output.possibleCategories + extra).forEachIndexed { k, c ->
                        Column(Modifier.fillMaxWidth().clip(RoundedCornerShape(14.dp)).clickable(role = Role.Button) { onLearn(c.key) }.padding(vertical = 8.dp, horizontal = 4.dp)) {
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                Box(Modifier.defaultMinSize(26.dp, 26.dp).clip(CircleShape).border(1.dp, sn.line, CircleShape), contentAlignment = Alignment.Center) {
                                    Text("${k + 1}", fontSize = 10.sp, color = sn.mut)
                                }
                                Spacer(Modifier.width(10.dp))
                                Text(stringResource(categoryNameRes(c.key)), style = SnType.label, color = sn.ink, modifier = Modifier.weight(1f))
                                LikelihoodPill(c.likelihood)
                            }
                            Spacer(Modifier.height(7.dp))
                            GrowBar(((p[c.key] ?: 0.0)).toFloat().coerceAtLeast(0.03f), modifier = Modifier.padding(start = 32.dp))
                            Spacer(Modifier.height(6.dp))
                            Text(loc?.categoryWhy?.get(c.key) ?: c.why, style = SnType.caption, color = sn.mut, modifier = Modifier.padding(start = 32.dp))
                        }
                    }
                }
            }
        }
        if (growth) card("growth") {
            SnCard(framed = false, border = sn.moderate) {
                Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    Text(stringResource(R.string.growth_title), style = SnType.title, color = sn.ink)
                    Text(stringResource(R.string.growth_body), style = SnType.body, color = sn.ink)
                }
            }
        }
        if (photoOnlyShown(r, pre)) card("photoonly") { PhotoOnlyCard(r, pre) }
        // 4 uncertainty
        card("uncertainty") {
            val lvl = r.output.uncertainty.level
            SnCard(framed = false) {
                Column {
                    Row { Text(stringResource(R.string.res_uncertainty), style = SnType.title, color = sn.ink, modifier = Modifier.weight(1f))
                        Text(stringResource(when (lvl) { "low" -> R.string.res_unc_low; "moderate" -> R.string.res_unc_moderate; else -> R.string.res_unc_high }), style = SnType.label, color = sn.accT) }
                    Spacer(Modifier.height(10.dp))
                    GrowBar(when (lvl) { "low" -> .85f; "moderate" -> .5f; else -> .2f })
                    Spacer(Modifier.height(10.dp))
                    r.output.uncertainty.reasons.forEach { Text("• $it", style = SnType.caption, color = sn.mut) }
                    if (r.output.disagreementWithImageModel) Text("• " + stringResource(R.string.res_disagree), style = SnType.caption, color = sn.mut)
                }
            }
        }
        // 5 explanation (+ language toggle, read aloud); the model's text types itself in when it lands
        card("explanation") {
            SnCard(framed = false, modifier = if (still) Modifier else Modifier.animateContentSize(tween(300))) {
                Column {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Text(stringResource(R.string.res_explanation), style = SnType.title, color = sn.ink, modifier = Modifier.weight(1f))
                        if (r.localized != null) {
                            SmallTag(if (showHi) stringResource(R.string.res_lang_en) else stringResource(R.string.res_lang_hi))
                            Spacer(Modifier.width(4.dp))
                            val switchLabel = stringResource(if (showHi) R.string.res_lang_en else R.string.res_lang_hi)
                            Box(Modifier.size(48.dp).semantics { contentDescription = switchLabel }.clickable(role = Role.Button) { showHi = !showHi },
                                contentAlignment = Alignment.Center) { Text("⇄", color = sn.accT) }
                        }
                        if (tts) SpeakButton({ loc?.explanation ?: r.output.explanation }, lang)
                    }
                    if (pending) Row(Modifier.padding(top = 6.dp), verticalAlignment = Alignment.CenterVertically) {
                        AiSpark(sn.accT); Spacer(Modifier.width(8.dp)); Text(stringResource(R.string.res_exp_writing), style = SnType.caption, color = sn.accT)
                    }
                    // on-demand Hindi from the fine-tuned model (only full results: Basic mode has no LLM text to translate)
                    if (r.localized == null && r.mode == Mode.full && vm.c.llm.available && !pending) {
                        val busy by vm.translating.collectAsState()
                        val failMsg = stringResource(R.string.res_translate_fail)
                        val ctx2 = androidx.compose.ui.platform.LocalContext.current
                        Box(Modifier.heightIn(min = 48.dp).clip(RoundedCornerShape(14.dp)).clickable(enabled = !busy, role = Role.Button) {
                            vm.translateResult { android.widget.Toast.makeText(ctx2, failMsg, android.widget.Toast.LENGTH_LONG).show() }
                        }.padding(horizontal = 4.dp), contentAlignment = Alignment.CenterStart) {
                            Text(if (busy) stringResource(R.string.res_translating) else "अ  " + stringResource(R.string.res_translate),
                                style = SnType.label, color = sn.accT)
                        }
                    }
                    Spacer(Modifier.height(8.dp))
                    TypewriterText(loc?.explanation ?: r.output.explanation, animate = watchedWriting && r.mode == Mode.full, style = SnType.bodyL, color = sn.ink)
                }
            }
        }
        if ((loc?.whatWouldHelp ?: r.output.whatWouldHelp).isNotEmpty()) card("help") { BulletCard(stringResource(R.string.res_help), loc?.whatWouldHelp ?: r.output.whatWouldHelp, tts, lang) }
        card("about") { AboutCard(r, pre, appLang, tts) }
        if ((loc?.selfCareInfo ?: r.output.selfCareInfo).isNotEmpty()) card("selfcare") { BulletCard(stringResource(R.string.res_care), loc?.selfCareInfo ?: r.output.selfCareInfo, tts, lang) }
        // 6 More for you: secondary tools as one quiet list of rows that open in place (V7: the screen read as a crowded library)
        item(key = "more_header") { Box(if (still) Modifier else Modifier.animateItem()) { com.skinnova.app.ui.components.Overline(stringResource(R.string.res_more)) } }
        if (!pending && vm.c.llm.available) more("more_ask", R.string.ask_title, R.string.ask_sub, "?") { AskCard(vm, tts, lang) }
        if (!pending && hasExamples) more("more_examples", R.string.ex_title, R.string.ex_sub, "▦") { com.skinnova.app.features.ExamplesCard(r) }
        // 6b home care, food and pharmacy relief: curated + cited (assets/care/relief.json), never LLM text
        if (hasRelief) more("more_relief", R.string.rl_title, R.string.rl_sub, "✚") { ReliefCard(vm, r, tier, tts, lang) }
        more("more_leprosy", R.string.lep_title, R.string.lep_intro, "◌") { LeprosyCheckCard { p2, f, n -> vm.applyLeprosy(p2, f, n) } }
        if (!pending) more("more_cream", R.string.cream_title, R.string.cream_sub, "◍") { com.skinnova.app.features.CreamCard(vm, r) }
        if (!pending) more("more_doctor", R.string.dp_title, R.string.dp_body, "▤") { DoctorPageCard(vm, r) }
        if (!pending) more("more_qr", R.string.qr_title, R.string.qr_body, "▣") { DoctorQrCard(r) }
        if (!pending && vm.savedId != null) more("more_followup", R.string.ci_title, R.string.ci_later, "↻") { com.skinnova.app.features.FollowUpCard(vm, r) }
        if (!pending && photo != null && keepPhoto) more("more_share", R.string.ct_title, R.string.ct_body, "⇪") { com.skinnova.app.features.ContributeCard(vm, r) }
        if (!keepPhoto) item(key = "private") { Text(stringResource(R.string.private_note), style = SnType.caption, color = sn.mut) }
        item(key = "disclaimer") { Disclaimer() }
        if (uncertain) item(key = "retake_tip") {   // the honest way to a surer answer: a better photo (a 2nd photo of the same spot added < 2 pts top-3 on val)
            Text(stringResource(R.string.res_retake_tip), style = SnType.caption, color = sn.mut)
        }
        item(key = "buttons") {
            Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    OutlineButton(stringResource(R.string.res_learn), Modifier.weight(1f)) { onLearn(r.output.possibleCategories.first().key) }
                    OutlineButton(stringResource(if (saved) R.string.res_saved else R.string.res_save), Modifier.weight(1f)) {
                        when {
                            saved -> {}
                            history -> { vm.save(); saved = true }
                            else -> askSave = true   // history is opt-in: one tap explains it, turns it on and saves
                        }
                    }
                }
                Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    OutlineButton(stringResource(R.string.res_track), Modifier.weight(1f)) { onTrack() }
                    OutlineButton(stringResource(R.string.res_retake), Modifier.weight(1f)) { onRetake() }
                }
            }
        }
    }
    if (!com.skinnova.app.ui.LocalAppLocked.current && askSave) AlertDialog(onDismissRequest = { askSave = false },
        title = { Text(stringResource(R.string.res_save_title)) },
        text = { Text(stringResource(R.string.res_save_body)) },
        confirmButton = { TextButton({ askSave = false; vm.c.settings.setHistory(true); vm.save(); saved = true }) { Text(stringResource(R.string.res_save_ok)) } },
        dismissButton = { TextButton({ askSave = false }) { Text(stringResource(R.string.cancel)) } })
}

/** One tap under the advice level: which part really set it. */
@Composable
private fun WhyTierText(r: FinalResult) {
    val sn = LocalSn.current; val why = remember(r) { com.skinnova.app.ml.WhyTier.sources(r) }; if (why.isEmpty()) return
    var open by androidx.compose.runtime.saveable.rememberSaveable(r.createdAt) { mutableStateOf(false) }
    Box(Modifier.fillMaxWidth().heightIn(min = 48.dp).clip(RoundedCornerShape(14.dp)).clickable(role = Role.Button) { open = !open }.padding(horizontal = 6.dp), contentAlignment = Alignment.CenterStart) {
        Text((if (open) "▾  " else "▸  ") + stringResource(R.string.why_title), style = SnType.label, color = sn.accT) }
    if (open) Column(Modifier.padding(horizontal = 6.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
        why.forEach { Text("• " + stringResource(when (it) { com.skinnova.app.ml.WhyTier.RULES -> R.string.why_rules; com.skinnova.app.ml.WhyTier.PHOTO -> R.string.why_photo; com.skinnova.app.ml.WhyTier.AI -> R.string.why_ai; com.skinnova.app.ml.WhyTier.LATER -> R.string.why_later; else -> R.string.why_nothing }), style = SnType.caption, color = sn.mut) }
    }
}

/** One-page PDF for the doctor: share through any app, or print. Photo off unless ticked; never offered for private areas. */
@Composable
private fun DoctorPageCard(vm: SessionViewModel, r: FinalResult) {
    val sn = LocalSn.current; val ctx = androidx.compose.ui.platform.LocalContext.current; val scope = rememberCoroutineScope()
    val photo by vm.photo.collectAsState(); var withPhoto by remember(r.createdAt) { mutableStateOf(false) }; var failed by remember { mutableStateOf(false) }
    val canPhoto = photo != null && !r.noPhoto && com.skinnova.app.share.Privacy.keepPhoto(r.answers.bodySite)
    fun make(then: (java.io.File) -> Unit) { failed = false; scope.launch { try { then(kotlinx.coroutines.withContext(kotlinx.coroutines.Dispatchers.IO) { com.skinnova.app.share.DoctorPage.build(ctx, r, if (canPhoto) photo else null, withPhoto) }) } catch (e: kotlinx.coroutines.CancellationException) { throw e } catch (e: Exception) { failed = true } } }
    SnCard(framed = false) {
        Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
            CardTitle(stringResource(R.string.dp_title))
            Text(stringResource(R.string.dp_body), style = SnType.caption, color = sn.mut)
            if (canPhoto) com.skinnova.app.ui.components.Chip((if (withPhoto) "☑  " else "☐  ") + stringResource(R.string.dp_photo), withPhoto, { withPhoto = !withPhoto })
            OutlineButton(stringResource(R.string.dp_share), Modifier.fillMaxWidth()) { make { vm.c.lock.expectExternal(); com.skinnova.app.features.share(ctx, it, "application/pdf") } }
            OutlineButton(stringResource(R.string.dp_print), Modifier.fillMaxWidth()) { make { f -> vm.c.lock.expectExternal(); (ctx.getSystemService(android.content.Context.PRINT_SERVICE) as android.print.PrintManager).print("SkinNova", com.skinnova.app.share.PdfPrintAdapter(f), null) } }
            if (failed) Text(stringResource(R.string.dp_failed), style = SnType.caption, color = sn.moderate)
        }
    }
}

/** A doctor reads the summary from the screen with any phone: no internet, no account, no photo, no name. */
@Composable
private fun DoctorQrCard(r: FinalResult) {
    val sn = LocalSn.current
    var open by androidx.compose.runtime.saveable.rememberSaveable(r.createdAt) { mutableStateOf(false) }
    val text = remember(r) { com.skinnova.app.share.CaseSummary.text(r) }
    SnCard(framed = false) {
        Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
            CardTitle(stringResource(R.string.qr_title))
            Text(stringResource(R.string.qr_body), style = SnType.caption, color = sn.mut)
            if (!open) OutlineButton(stringResource(R.string.qr_show), Modifier.fillMaxWidth()) { open = true }
            else {
                val m = remember(text) { runCatching { com.skinnova.app.share.Qr.encode(text) }.getOrNull() }
                val desc = stringResource(R.string.qr_desc)
                if (m != null) androidx.compose.foundation.Canvas(Modifier.fillMaxWidth().heightIn(max = 360.dp).aspectRatio(1f).background(androidx.compose.ui.graphics.Color.White).semantics { contentDescription = desc }) {
                    val n = m.size + 8; val c = kotlin.math.floor(size.minDimension / n); val o = (size.minDimension - c * n) / 2 + 4 * c      // 4 quiet modules on every side; whole pixels
                    for (y in m.indices) for (x in m.indices) if (m[y][x]) drawRect(androidx.compose.ui.graphics.Color.Black, androidx.compose.ui.geometry.Offset(o + x * c, o + y * c), androidx.compose.ui.geometry.Size(c, c))
                }
                Text(text, style = SnType.micro, color = sn.mut)
                OutlineButton(stringResource(R.string.qr_hide), Modifier.fillMaxWidth()) { open = false }
            }
        }
    }
}

/** v4 selective answer: up to three names, a family, or "not enough to tell". Never one headline diagnosis; the tier is untouched by this card. */
@Composable
private fun PhotoOnlyCard(r: FinalResult, pre: com.skinnova.app.ml.CvPreprocess?) {
    if (!photoOnlyShown(r, pre) || pre == null) return
    val sn = LocalSn.current
    val a = remember(r.createdAt) { com.skinnova.app.ml.V4View.decide(r.leaves, pre.groups, pre.t_leaf, pre.t_group) }
    SnCard(framed = false) {
        Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Text(stringResource(R.string.v4_title), style = SnType.title, color = sn.ink)
            val signs = r.concepts.mapNotNull { com.skinnova.app.ui.components.conceptNameRes(it) }
            if (signs.isNotEmpty()) Text(stringResource(R.string.con_sees, signs.map { stringResource(it) }.joinToString(", ")), style = SnType.body, color = sn.ink)
            when (a.kind) {
                com.skinnova.app.ml.V4View.Kind.LEAF -> {
                    Text(stringResource(R.string.v4_leaf), style = SnType.body, color = sn.mut)
                    a.keys.mapNotNull { com.skinnova.app.ui.components.leafNameRes(it) }.forEach { Text("• " + stringResource(it), style = SnType.body, color = sn.ink) }
                }
                com.skinnova.app.ml.V4View.Kind.GROUP ->
                    Text(stringResource(R.string.v4_group, stringResource(com.skinnova.app.ui.components.groupNameRes(a.keys.first()) ?: R.string.grp_other)), style = SnType.body, color = sn.ink)
                com.skinnova.app.ml.V4View.Kind.UNSURE -> Text(stringResource(R.string.v4_unsure), style = SnType.body, color = sn.ink)
            }
        }
    }
}

private fun photoOnlyShown(r: FinalResult, pre: com.skinnova.app.ml.CvPreprocess?) = !(r.leaves.isEmpty() || pre?.old == null || r.leaves.any { it.key !in pre.groups })

@Composable
private fun LikelihoodPill(l: String) {
    val sn = LocalSn.current
    val (txt, col) = when (l) { "higher" -> R.string.res_lk_higher to sn.accT; "possible" -> R.string.res_lk_possible to sn.pur; else -> R.string.res_lk_less_likely to sn.mut }
    Box(Modifier.heightIn(min = 24.dp).clip(RoundedCornerShape(12.dp)).border(1.dp, col, RoundedCornerShape(12.dp)).padding(horizontal = 10.dp, vertical = 3.dp)) {
        Text(stringResource(txt), style = SnType.micro, color = col)
    }
}

/**
 * "About these possibilities" (owner's request 2026-12-20): for the possible categories (and conditions the photo model named on its own), how serious
 * each usually is, early signs, what to do now, when to get care the same day and how soon to see a doctor — never later than the result's advice level.
 * Draft text from assets/care/about.json. The first condition is open; the others open on tap.
 */
@Composable
private fun AboutCard(r: FinalResult, pre: com.skinnova.app.ml.CvPreprocess?, lang: String, tts: Boolean) {
    val sn = LocalSn.current; val ctx = androidx.compose.ui.platform.LocalContext.current
    val tier = com.skinnova.app.model.Tier.parse(r.finalTier) ?: com.skinnova.app.model.Tier.MODERATE
    val keys = remember(r.createdAt, r.output.possibleCategories) {
        val named = if (pre == null || !photoOnlyShown(r, pre)) emptyList() else com.skinnova.app.ml.V4View.decide(r.leaves, pre.groups, pre.t_leaf, pre.t_group).let { if (it.kind == com.skinnova.app.ml.V4View.Kind.LEAF) it.keys else emptyList() }
        com.skinnova.app.care.AboutMath.keys(r.output.possibleCategories.map { it.key }, named, com.skinnova.app.care.AboutDb.keys(ctx))
    }
    if (keys.isEmpty()) return
    val open = remember(r.createdAt) { mutableStateMapOf(keys.first() to true) }
    SnCard(framed = false) {
        Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Text(stringResource(R.string.ab_title), style = SnType.title, color = sn.ink)
            Text(stringResource(R.string.ab_sub), style = SnType.caption, color = sn.mut)
            keys.forEach { k ->
                val e = remember(k, lang) { com.skinnova.app.care.AboutDb.get(ctx, k, lang) } ?: return@forEach
                val name = stringResource(com.skinnova.app.ui.components.leafNameRes(k)?.takeIf { k !in setOf("tinea", "scabies", "acne", "psoriasis", "vitiligo", "eczema_atopic", "contact_dermatitis", "benign_lesion", "suspicious_lesion") } ?: categoryNameRes(k))
                val isOpen = open[k] == true
                val shown = com.skinnova.app.care.AboutMath.soon(e.soon, tier); val raised = shown != e.soon
                val levelText = stringResource(when (e.level) { "mild" -> R.string.ab_level_mild; "treat" -> R.string.ab_level_treat; "serious" -> R.string.ab_level_serious; else -> R.string.ab_level_varies })
                val whenText = stringResource(when (shown) { com.skinnova.app.care.AboutMath.Soon.WATCH -> R.string.ab_when_watch; com.skinnova.app.care.AboutMath.Soon.WEEKS -> R.string.ab_when_weeks
                    com.skinnova.app.care.AboutMath.Soon.DAYS -> R.string.ab_when_days; com.skinnova.app.care.AboutMath.Soon.TODAY -> R.string.ab_when_today })
                Column(Modifier.fillMaxWidth().clip(RoundedCornerShape(16.dp)).background(sn.surf2)) {
                    Row(Modifier.fillMaxWidth().heightIn(min = 52.dp).clickable(role = Role.Button) { open[k] = !isOpen }.padding(horizontal = 12.dp), verticalAlignment = Alignment.CenterVertically) {
                        Text(name, style = SnType.label, color = sn.ink, modifier = Modifier.weight(1f))
                        Text(if (isOpen) "–" else "+", style = SnType.title, color = sn.accT)
                    }
                    if (isOpen) Column(Modifier.padding(start = 12.dp, end = 12.dp, bottom = 12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                        Text(levelText, style = SnType.body, color = sn.ink)
                        Text(stringResource(when (e.spread) { "yes" -> R.string.ab_spread_yes; "no" -> R.string.ab_spread_no; else -> R.string.ab_spread_some }), style = SnType.caption, color = sn.mut)
                        Text(stringResource(R.string.ab_signs), style = SnType.overline, color = sn.mut)
                        e.signs.forEach { Row { Text("•  ", color = sn.accT, style = SnType.body); Text(it, style = SnType.body, color = sn.ink) } }
                        Text(stringResource(R.string.ab_care), style = SnType.overline, color = sn.mut)
                        e.care.forEach { Row { Text("•  ", color = sn.accT, style = SnType.body); Text(it, style = SnType.body, color = sn.ink) } }
                        Text(stringResource(R.string.ab_when), style = SnType.overline, color = sn.mut)
                        Text(whenText, style = SnType.body, color = if (shown >= com.skinnova.app.care.AboutMath.Soon.DAYS) sn.urgent else sn.ink)
                        if (raised) Text(stringResource(R.string.ab_when_raised), style = SnType.caption, color = sn.mut)
                        Text(stringResource(R.string.ab_now), style = SnType.overline, color = sn.mut)
                        e.now.forEach { Row { Text("!  ", color = sn.urgent, style = SnType.body); Text(it, style = SnType.body, color = sn.ink) } }
                        if (tts) SpeakButton({ listOf(name, levelText, whenText).plus(e.signs).plus(e.care).plus(e.now).joinToString(". ") }, lang)
                    }
                }
            }
            Text(stringResource(R.string.ab_doctor_ok), style = SnType.caption, color = sn.ink)
            Text(stringResource(R.string.ab_draft), style = SnType.micro, color = sn.mut)
        }
    }
}

@Composable
internal fun BulletCard(title: String, items: List<String>, tts: Boolean, lang: String) {
    if (items.isEmpty()) return
    val sn = LocalSn.current
    SnCard(framed = false) {
        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(title, style = SnType.title, color = sn.ink, modifier = Modifier.weight(1f))
                if (tts) SpeakButton({ title + ". " + items.joinToString(". ") }, lang)
            }
            items.forEach { Row { Text("•  ", color = sn.accT, style = SnType.body); Text(it, style = SnType.body, color = sn.mut) } }
        }
    }
}

@Composable
private fun answerChips(r: FinalResult): List<String> {
    val a = r.answers
    val site = mapOf("face" to R.string.site_face, "scalp" to R.string.site_scalp, "neck" to R.string.site_neck, "chest" to R.string.site_chest,
        "back" to R.string.site_back, "abdomen" to R.string.site_abdomen, "arm" to R.string.site_arm, "hand" to R.string.site_hand,
        "leg" to R.string.site_leg, "foot" to R.string.site_foot, "groin" to R.string.site_groin, "nails" to R.string.site_nails)[a.bodySite] ?: R.string.site_other
    val dur = mapOf("lt_1w" to R.string.dur_lt_1w, "1_4w" to R.string.dur_1_4w, "1_6m" to R.string.dur_1_6m, "gt_6m" to R.string.dur_gt_6m)[a.duration]!!
    val lv = listOf(R.string.lvl_0, R.string.lvl_1, R.string.lvl_2, R.string.lvl_3)
    return listOf(stringResource(site), stringResource(dur), stringResource(R.string.chip_itch) + ": " + stringResource(lv[a.itch]),
        stringResource(R.string.chip_pain) + ": " + stringResource(lv[a.pain]))
}

/** While the model writes: if the phone may stop SkinNova in the background, offer the "keep running" exemption. */
@Composable
fun KeepRunningTip() {
    val sn = LocalSn.current
    val ctx = androidx.compose.ui.platform.LocalContext.current
    var exempt by remember { mutableStateOf(com.skinnova.app.notify.Background.exempt(ctx)) }
    val lifecycle = androidx.lifecycle.compose.LocalLifecycleOwner.current
    androidx.compose.runtime.DisposableEffect(lifecycle) {   // re-check when the user comes back from the settings screen
        val obs = androidx.lifecycle.LifecycleEventObserver { _, e -> if (e == androidx.lifecycle.Lifecycle.Event.ON_RESUME) exempt = com.skinnova.app.notify.Background.exempt(ctx) }
        lifecycle.lifecycle.addObserver(obs); onDispose { lifecycle.lifecycle.removeObserver(obs) }
    }
    if (exempt && !com.skinnova.app.notify.Background.aggressiveMaker) return
    Column(Modifier.fillMaxWidth().clip(RoundedCornerShape(18.dp)).background(sn.surf2).padding(12.dp)) {
        Text(stringResource(R.string.bg_title), style = SnType.label, color = sn.ink)
        Text(stringResource(if (com.skinnova.app.notify.Background.aggressiveMaker) R.string.bg_body_maker else R.string.bg_body), style = SnType.caption, color = sn.mut)
        if (!exempt) Box(Modifier.heightIn(min = 48.dp).clickable(role = Role.Button) { com.skinnova.app.notify.Background.request(ctx) }, contentAlignment = Alignment.CenterStart) {
            Text(stringResource(R.string.bg_allow) + "  →", style = SnType.label, color = sn.accT)
        }
    }
    Spacer(Modifier.height(10.dp))
}

/** Analyzing screen: what is already known while the model writes (deterministic, from strings.xml + the image model). */
@Composable
private fun EarlyLookCard(e: com.skinnova.app.ui.EarlyLook) {
    val sn = LocalSn.current
    Column(Modifier.fillMaxWidth()) {
        val msgs = e.ruleMessages.mapNotNull { k -> ruleMessageRes(k)?.let { if (k.startsWith("rf_t")) stringResource(it, "") else stringResource(it) } }
        if (msgs.isNotEmpty()) { RedFlagBanner(msgs); Spacer(Modifier.height(10.dp)) }
        SnCard(framed = false) {
            Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                Text(stringResource(R.string.an_early_title), style = SnType.title, color = sn.ink)
                Text(stringResource(R.string.an_early_sub), style = SnType.micro, color = sn.mut)
                e.top3.filter { it.p >= 0.05 }.forEachIndexed { i, s ->
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Text(stringResource(categoryNameRes(s.key)), style = SnType.label, color = sn.ink, modifier = Modifier.weight(1f))
                        LikelihoodPill(com.skinnova.app.ml.Fallback.likelihood(i, s.p))
                    }
                }
                Spacer(Modifier.height(4.dp))
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text(stringResource(R.string.an_early_level), style = SnType.caption, color = sn.mut, modifier = Modifier.weight(1f))
                    Text(stringResource(when (e.tier) { Tier.LOW -> R.string.tier_LOW; Tier.MODERATE -> R.string.tier_MODERATE
                        Tier.HIGH -> R.string.tier_HIGH; Tier.URGENT -> R.string.tier_URGENT }), style = SnType.label, color = sn.tier(e.tier))
                }
            }
        }
        Spacer(Modifier.height(10.dp))
    }
}

/**
 * Result screen while Gemma writes (V7): a breathing spark, a dot-matrix strip that is both the progress bar and the "AI at work" wave
 * (~10 fps: the decoder shares the GPU), the phase with an honest time left, and one reviewed skin tip at a time (assets/features/lessons.json,
 * never model text) so the wait teaches something. Stop keeps the early result.
 */
@Composable
private fun WritingBanner(vm: SessionViewModel, onExplore: () -> Unit) {
    val sn = LocalSn.current
    val pr by vm.progress.collectAsState()
    val p = pr
    val phase = when (p?.phase) {
        com.skinnova.app.ui.GenPhase.LOADING -> stringResource(R.string.wb_loading)
        com.skinnova.app.ui.GenPhase.WRITING -> p.etaSec?.let { stringResource(R.string.wb_writing_eta, it) } ?: stringResource(R.string.wb_writing)
        com.skinnova.app.ui.GenPhase.CHECKING -> stringResource(R.string.wb_checking)
        com.skinnova.app.ui.GenPhase.TRANSLATING -> stringResource(R.string.wb_translating)
        else -> stringResource(R.string.wb_reading)
    }
    val lang by vm.c.settings.lang.collectAsState()
    val ctx = androidx.compose.ui.platform.LocalContext.current
    val tips = remember(lang) { lessonTips(ctx, lang) }
    var tip by remember { mutableIntStateOf(0) }
    if (tips.size > 1) LaunchedEffect(tips) { while (true) { kotlinx.coroutines.delay(9000); tip = (tip + 1) % tips.size } }
    val still = reduceMotion()
    SnCard(framed = true) {
        Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                AiSpark(sn.accT)
                Spacer(Modifier.width(8.dp))
                Text(stringResource(R.string.wb_title), style = SnType.label, color = sn.ink, modifier = Modifier.weight(1f))
                Box(Modifier.heightIn(min = 48.dp).clip(RoundedCornerShape(12.dp)).clickable(role = Role.Button) { vm.cancel() }
                    .padding(horizontal = 10.dp), contentAlignment = Alignment.Center) { Text(stringResource(R.string.wb_stop), style = SnType.caption, color = sn.mut) }
            }
            AiDots(p?.fraction)
            Text(phase, style = SnType.caption, color = sn.accT)
            if (tips.isNotEmpty()) Column(Modifier.fillMaxWidth().clip(RoundedCornerShape(16.dp)).background(sn.surf2)
                .then(if (still) Modifier else Modifier.animateContentSize(tween(300))).padding(12.dp)) {
                Text(stringResource(R.string.wb_wait), style = SnType.overline, color = sn.mut)
                Spacer(Modifier.height(4.dp))
                androidx.compose.animation.Crossfade(tip % tips.size, animationSpec = tween(if (still) 0 else 600), label = "tip") { i ->
                    Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                        Text(tips[i].first, style = SnType.label, color = sn.ink)
                        Text(tips[i].second, style = SnType.caption, color = sn.mut)
                    }
                }
            }
            Text(stringResource(R.string.wb_sub), style = SnType.micro, color = sn.mut)
            NotifyExplore(onExplore)
        }
    }
}

/** While the photo models or the AI work: the user need not wait on this screen. A notification says when the result is ready (it opens the result). */
@Composable
private fun NotifyExplore(onExplore: () -> Unit) {
    val sn = LocalSn.current
    Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Text("🔔 " + stringResource(R.string.wait_notify), style = SnType.body, color = sn.ink)
        com.skinnova.app.ui.components.OutlineButton(stringResource(R.string.wait_explore), Modifier.fillMaxWidth()) { onExplore() }
    }
}

/** Every point of every reviewed lesson as (lesson title, point), in the app language, shuffled once per screen. */
private fun lessonTips(ctx: android.content.Context, lang: String): List<Pair<String, String>> = runCatching {
    com.skinnova.app.features.FeatureContent.load(ctx, "lessons")["lessons"]!!.jsonArray.flatMap { l ->
        val o = l.jsonObject; val t = com.skinnova.app.features.FeatureContent.t(o["title"]!!.jsonObject, lang)
        o["points"]!!.jsonArray.map { t to com.skinnova.app.features.FeatureContent.t(it.jsonObject, lang) }
    }.shuffled()
}.getOrDefault(emptyList())
