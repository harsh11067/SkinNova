package com.skinnova.app.ui.screens

import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.selection.toggleable
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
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
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.skinnova.app.BuildConfig
import com.skinnova.app.R
import com.skinnova.app.data.AnalysisEntity
import com.skinnova.app.ml.CvPreprocess
import com.skinnova.app.ui.SessionViewModel
import com.skinnova.app.ui.components.Chip
import com.skinnova.app.ui.components.Disclaimer
import com.skinnova.app.ui.components.OutlineButton
import com.skinnova.app.ui.components.Overline
import com.skinnova.app.ui.components.PixelImage
import com.skinnova.app.ui.components.SnCard
import com.skinnova.app.ui.components.Toggle
import com.skinnova.app.ui.components.TopBar
import com.skinnova.app.ui.components.categoryArt
import com.skinnova.app.ui.components.categoryPhotos
import com.skinnova.app.ui.components.categoryNameRes
import com.skinnova.app.ui.theme.LocalSn
import com.skinnova.app.ui.theme.SnType
import kotlinx.coroutines.launch
import kotlinx.serialization.json.JsonArray
import androidx.compose.foundation.lazy.items
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import java.text.DateFormat
import java.util.Calendar
import java.util.Date

private fun JsonObject.strs(k: String) = (this[k] as? JsonArray)?.mapNotNull { (it as? JsonPrimitive)?.content } ?: emptyList()
private fun JsonObject.str(k: String) = (this[k] as? JsonPrimitive)?.content ?: ""

/** 07 Detailed Insights: About / Care / See a doctor tabs, from condition_cards.json (same notes the LLM sees). */
@Composable
fun InsightsScreen(vm: SessionViewModel, key: String, onBack: () -> Unit) {
    val sn = LocalSn.current
    val appLang by vm.c.settings.lang.collectAsState()
    val (card, cardLang) = com.skinnova.app.care.CardText.local(vm.c.prompts.cards[key] as? JsonObject ?: JsonObject(emptyMap()), vm.c.prompts.cardsI18n, key, appLang)   // never a blank screen
    var tab by remember { mutableIntStateOf(0) }
    val tts by vm.c.settings.tts.collectAsState()
    val photos = categoryPhotos(key)
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).statusBarsPadding().navigationBarsPadding().padding(horizontal = 18.dp, vertical = 8.dp)) {
        TopBar(stringResource(R.string.ins_title), onBack)
        Row(Modifier.fillMaxWidth().clip(RoundedCornerShape(20.dp)).background(sn.surf).border(1.dp, sn.line2, RoundedCornerShape(20.dp)).padding(4.dp),
            horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            listOf(R.string.ins_tab_about, R.string.ins_tab_care, R.string.ins_tab_doctor).forEachIndexed { i, l ->
                Box(Modifier.weight(1f).heightIn(min = 48.dp).clip(RoundedCornerShape(16.dp)).background(if (tab == i) sn.surf2 else Color.Transparent)
                    .border(1.dp, if (tab == i) sn.acc else Color.Transparent, RoundedCornerShape(16.dp)).clickable(role = Role.Tab) { tab = i },
                    contentAlignment = Alignment.Center) { Text(stringResource(l), style = SnType.body, color = if (tab == i) sn.accT else sn.ink, textAlign = androidx.compose.ui.text.style.TextAlign.Center) }
            }
        }
        Spacer(Modifier.height(14.dp))
        SnCard {
            Column {
                if (photos.isEmpty()) Row(verticalAlignment = Alignment.CenterVertically) {
                    PixelImage(categoryArt(key), Modifier.size(64.dp).clip(RoundedCornerShape(18.dp)).border(1.5.dp, sn.acc, RoundedCornerShape(18.dp)))
                    Spacer(Modifier.width(14.dp))
                    Text(stringResource(categoryNameRes(key)), style = SnType.title, color = sn.ink)
                } else {
                    Text(stringResource(categoryNameRes(key)), style = SnType.title, color = sn.ink)
                    Spacer(Modifier.height(10.dp))
                    // real example photos on different skin tones (SCIN / PAD-UFES-20, CC BY 4.0)
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        photos.forEach { res ->
                            Image(painterResource(res), null, Modifier.weight(1f).aspectRatio(1f).clip(RoundedCornerShape(16.dp))
                                .border(1.dp, sn.line, RoundedCornerShape(16.dp)), contentScale = ContentScale.Crop)
                        }
                        repeat(3 - photos.size) { Spacer(Modifier.weight(1f)) }
                    }
                    Spacer(Modifier.height(6.dp))
                    Text(stringResource(R.string.lib_photo_credit), style = SnType.micro, color = sn.mut)
                }
                Spacer(Modifier.height(10.dp))
                Text(card.str("summary"), style = SnType.body, color = sn.mut)
            }
        }
        Spacer(Modifier.height(12.dp))
        val (title, items) = when (tab) {
            0 -> stringResource(R.string.ins_signs) to card.strs("typical_features")
            1 -> stringResource(R.string.ins_care) to card.strs("general_care")
            else -> stringResource(R.string.ins_see) to card.strs("see_doctor_if")
        }
        SnCard(framed = false) {
            Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text(title, style = SnType.title, color = sn.ink, modifier = Modifier.weight(1f))
                    if (tts) com.skinnova.app.ui.components.SpeakButton({ title + ". " + items.joinToString(". ") }, cardLang)
                }
                items.forEach { t ->
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Box(Modifier.defaultMinSize(24.dp, 24.dp).clip(RoundedCornerShape(9.dp)).border(1.dp, sn.line, RoundedCornerShape(9.dp)), contentAlignment = Alignment.Center) {
                            Text(if (tab == 2) "!" else "✓", color = sn.accT, fontSize = 10.sp)
                        }
                        Spacer(Modifier.width(12.dp))
                        Text(t.replaceFirstChar { it.uppercase() }, style = SnType.body, color = sn.ink)
                    }
                }
            }
        }
        Spacer(Modifier.height(12.dp))
        if (cardLang != "en") Text(stringResource(R.string.card_draft), style = SnType.micro, color = sn.mut)
        Text(stringResource(R.string.ins_sources) + ": " + card.strs("sources").joinToString(" · "), style = SnType.micro, color = sn.mut)
        Spacer(Modifier.height(12.dp))
        PixelImage(R.drawable.px_insights, Modifier.fillMaxWidth().height(96.dp).clip(RoundedCornerShape(24.dp)))
        Spacer(Modifier.height(12.dp))
        Disclaimer()
        Spacer(Modifier.height(24.dp))
    }
}

/** 08 Skin Library: offline condition notes with filter chips. */
@Composable
fun LibraryScreen(vm: SessionViewModel, onOpen: (String) -> Unit) {
    val sn = LocalSn.current
    val appLang by vm.c.settings.lang.collectAsState()
    var filter by remember { mutableIntStateOf(0) }
    val groups = listOf(
        vm.c.labels.keys,
        listOf("eczema_atopic", "contact_dermatitis", "seborrheic_dermatitis", "psoriasis", "acne", "vitiligo"),
        listOf("tinea", "scabies"),
        listOf("benign_lesion", "suspicious_lesion", "other"),
    )
    val ctx = androidx.compose.ui.platform.LocalContext.current
    val leaves = remember { LeafCards.load(ctx) }
    val leafGroup = listOf(null, "rash", "infection", "spots")[filter]
    val shownLeaves = leaves.filter { (k, c) -> com.skinnova.app.ui.components.leafNameRes(k) != null && (leafGroup == null || c.group == leafGroup) }
    val open = remember { androidx.compose.runtime.mutableStateMapOf<String, Boolean>() }
    val holder = androidx.compose.runtime.saveable.rememberSaveableStateHolder()
    androidx.compose.foundation.lazy.LazyColumn(Modifier.fillMaxSize().statusBarsPadding(),
        contentPadding = androidx.compose.foundation.layout.PaddingValues(start = 18.dp, end = 18.dp, top = 18.dp, bottom = 110.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp)) {
        item(key = "head") {
            Column {
                Text(stringResource(R.string.lib_title), style = SnType.headline, color = sn.ink)
                Spacer(Modifier.height(6.dp))
                Text(stringResource(R.string.lib_sub), style = SnType.body, color = sn.mut)
                if (appLang != "en") Text(stringResource(R.string.card_draft), style = SnType.micro, color = sn.mut)
                Spacer(Modifier.height(6.dp))
                androidx.compose.foundation.layout.FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    listOf(R.string.lib_all, R.string.lib_rash, R.string.lib_infection, R.string.lib_spots).forEachIndexed { i, l -> Chip(stringResource(l), filter == i, { filter = i }) }
                }
                Spacer(Modifier.height(6.dp))
            }
        }
        items(groups[filter], key = { "cat_$it" }) { k ->
            val card = (vm.c.prompts.cards[k] as? JsonObject)?.let { com.skinnova.app.care.CardText.local(it, vm.c.prompts.cardsI18n, k, appLang).first }
            SnCard(Modifier.animateItem(), onClick = { onOpen(k) }) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    val ph = categoryPhotos(k).firstOrNull()
                    if (ph != null) Image(painterResource(ph), null, Modifier.size(58.dp).clip(RoundedCornerShape(16.dp)), contentScale = ContentScale.Crop)
                    else PixelImage(categoryArt(k), Modifier.size(58.dp).clip(RoundedCornerShape(16.dp)))
                    Spacer(Modifier.width(14.dp))
                    Column(Modifier.weight(1f)) {
                        Text(stringResource(categoryNameRes(k)), style = SnType.label, color = sn.ink)
                        Spacer(Modifier.height(4.dp))
                        // the whole first sentence (V6 audit: two lines cut it mid-sentence at every font size)
                        Text(card?.str("summary")?.let { com.skinnova.app.care.CardText.firstSentence(it) } ?: "", style = SnType.caption, color = sn.mut)
                    }
                    Spacer(Modifier.width(8.dp)); Text("›", color = sn.mut, fontSize = 18.sp)
                }
            }
        }
        if (shownLeaves.isNotEmpty()) item(key = "more_head") {
            Column(Modifier.animateItem()) {
                com.skinnova.app.ui.components.Overline(stringResource(R.string.lib_more))
                Text(stringResource(R.string.lib_more_sub), style = SnType.caption, color = sn.mut)
            }
        }
        items(shownLeaves, key = { "leaf_${it.first}" }) { (k, c) ->
            Box(Modifier.animateItem()) {
                com.skinnova.app.ui.components.MoreTile("leaf_$k", stringResource(com.skinnova.app.ui.components.leafNameRes(k)!!), com.skinnova.app.care.CardText.firstSentence(c.summary.get(appLang)),
                    when (c.group) { "infection" -> "✲"; "spots" -> "●"; else -> "≈" }, open[k] == true, { open[k] = open[k] != true }, holder) { LeafBody(c, appLang) }
            }
        }
        item(key = "quote") {
            Box(Modifier.fillMaxWidth().height(110.dp).clip(RoundedCornerShape(24.dp))) {
                PixelImage(R.drawable.px_library, Modifier.fillMaxSize())
                Text(stringResource(R.string.lib_quote), style = SnType.caption, color = Color(0xFFECE4F2), modifier = Modifier.padding(start = 66.dp, top = 22.dp))
            }
        }
    }
}

/** One extra condition from assets/library/leaf_cards.json: what it is, signs, when to see a doctor (emergencies in red), care, sources. */
@Composable
private fun LeafBody(c: LeafCards.Card, lang: String) {
    val sn = LocalSn.current
    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
        Text(c.summary.get(lang), style = SnType.body, color = sn.ink)
        @Composable fun part(title: Int, lines: List<LeafCards.Text>) {
            Text(stringResource(title), style = SnType.label, color = sn.accT, modifier = Modifier.padding(top = 6.dp))
            lines.forEach { l -> val urgent = l.en.startsWith("EMERGENCY")
                Row { Text("•  ", color = if (urgent) sn.urgent else sn.accT, style = SnType.body); Text(l.get(lang), style = SnType.body, color = if (urgent) sn.urgent else sn.mut) } }
        }
        part(R.string.ins_signs, c.signs); part(R.string.ins_see, c.doctor); part(R.string.ins_care, c.care)
        Text(stringResource(R.string.ins_sources) + ": " + c.sources.joinToString(" · "), style = SnType.micro, color = sn.mut, modifier = Modifier.padding(top = 6.dp))
    }
}

/** assets/library/leaf_cards.json: library-only notes for conditions the photo models name that have no condition card. Never sent to the language model. */
object LeafCards {
    data class Text(val en: String, val hi: String, val kn: String) { fun get(lang: String) = when (lang) { "hi" -> hi; "kn" -> kn; else -> en }.ifBlank { en } }
    data class Card(val group: String, val summary: Text, val signs: List<Text>, val doctor: List<Text>, val care: List<Text>, val sources: List<String>)
    private fun t(o: JsonObject) = Text(o.str("en"), o.str("hi"), o.str("kn"))
    private fun ts(o: JsonObject, k: String) = (o[k] as? JsonArray)?.map { t(it as JsonObject) } ?: emptyList()
    fun parse(text: String): List<Pair<String, Card>> = (com.skinnova.app.model.SnJson.parseToJsonElement(text) as JsonObject)["leaves"].let { it as JsonObject }.map { (k, v) ->
        val o = v as JsonObject; k to Card(o.str("group"), t(o["summary"] as JsonObject), ts(o, "signs"), ts(o, "doctor"), ts(o, "care"), o.strs("sources")) }
    fun load(ctx: android.content.Context): List<Pair<String, Card>> = runCatching { parse(ctx.assets.open("library/leaf_cards.json").bufferedReader().readText()) }.getOrDefault(emptyList())
}

/** 09 Your Journey: day strip, saved analyses (opt-in), tracked spots. */
@Composable
fun HistoryScreen(vm: SessionViewModel, onOpen: (AnalysisEntity) -> Unit, onSpot: (String) -> Unit, onScan: () -> Unit) {
    val sn = LocalSn.current
    val history by vm.c.settings.history.collectAsState()
    val items by vm.c.db.dao().analyses().collectAsState(emptyList())
    val spots by vm.c.db.dao().spots().collectAsState(emptyList())
    val days = remember { (4 downTo 0).map { Calendar.getInstance().apply { add(Calendar.DAY_OF_YEAR, -it) } } }
    var day by remember { mutableStateOf<Int?>(null) }
    fun sameDay(t: Long, c: Calendar) = Calendar.getInstance().apply { timeInMillis = t }.let { it.get(Calendar.YEAR) == c.get(Calendar.YEAR) && it.get(Calendar.DAY_OF_YEAR) == c.get(Calendar.DAY_OF_YEAR) }
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).statusBarsPadding().padding(start = 18.dp, end = 18.dp, top = 18.dp, bottom = 110.dp)) {
        Text(stringResource(R.string.hist_title), style = SnType.headline, color = sn.ink)
        Spacer(Modifier.height(6.dp))
        Text(stringResource(R.string.hist_sub), style = SnType.body, color = sn.mut)
        Spacer(Modifier.height(16.dp))
        Row(horizontalArrangement = Arrangement.spacedBy(7.dp)) {
            days.forEachIndexed { i, c ->
                val has = items.any { sameDay(it.createdAt, c) }; val sel = day == i
                Column(Modifier.weight(1f).height(62.dp).clip(RoundedCornerShape(18.dp)).background(if (sel) sn.surf2 else sn.surf)
                    .border(if (sel) 1.5.dp else 1.dp, if (sel) sn.acc else sn.line2, RoundedCornerShape(18.dp)).clickable(role = Role.Tab) { day = if (sel) null else i },
                    horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.Center) {
                    Text(c.getDisplayName(Calendar.DAY_OF_WEEK, Calendar.SHORT, java.util.Locale.getDefault()) ?: "", style = SnType.caption, color = sn.mut)
                    Text("${c.get(Calendar.DAY_OF_MONTH)}", style = SnType.title, color = sn.ink)
                    Box(Modifier.size(5.dp).clip(RoundedCornerShape(3.dp)).background(if (has) sn.accT else Color.Transparent))
                }
            }
        }
        Spacer(Modifier.height(16.dp))
        if (!history) Text(stringResource(R.string.hist_off), style = SnType.body, color = sn.mut)
        val shown = items.filter { e -> day?.let { sameDay(e.createdAt, days[it]) } ?: true }
        if (history && shown.isEmpty()) {
            Box(Modifier.fillMaxWidth().clip(RoundedCornerShape(22.dp)).border(1.dp, sn.line, RoundedCornerShape(22.dp)).padding(26.dp), contentAlignment = Alignment.Center) {
                Text(stringResource(if (day != null) R.string.hist_empty else R.string.hist_none), style = SnType.body, color = sn.mut)
            }
        }
        shown.forEach { e ->
            HistoryRow(vm, e) { onOpen(e) }
            Spacer(Modifier.height(10.dp))
        }
        if (spots.isNotEmpty()) {
            Overline(stringResource(R.string.hist_spots))
            if (spots.isNotEmpty()) { com.skinnova.app.features.BodyMapView(null, spots.groupingBy { it.bodySite }.eachCount(), null); Spacer(Modifier.height(10.dp)) }
            spots.forEach { s -> SpotRow(s) { onSpot(s.id) }; Spacer(Modifier.height(8.dp)) }
        }
        Spacer(Modifier.height(14.dp))
        OutlineButton("+  " + stringResource(R.string.hist_add), Modifier.fillMaxWidth(), onScan)
        Spacer(Modifier.height(16.dp))
        Box(Modifier.fillMaxWidth().height(140.dp).clip(RoundedCornerShape(24.dp))) {
            PixelImage(R.drawable.px_journey, Modifier.fillMaxSize())
            Text(stringResource(R.string.hist_quote), style = SnType.caption, color = Color(0xFFECE4F2), modifier = Modifier.align(Alignment.Center))
        }
    }
}

@Composable
private fun HistoryRow(vm: SessionViewModel, e: AnalysisEntity, onClick: () -> Unit) {
    val sn = LocalSn.current
    var thumb by remember(e.id) { mutableStateOf<android.graphics.Bitmap?>(null) }
    androidx.compose.runtime.LaunchedEffect(e.id) { thumb = vm.c.images.load(e.imageRef) }
    SnCard(onClick = onClick) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            thumb?.let { Image(it.asImageBitmap(), null, Modifier.size(56.dp).clip(RoundedCornerShape(16.dp)), contentScale = ContentScale.Crop) }
                ?: Box(Modifier.size(56.dp).clip(RoundedCornerShape(16.dp)).background(sn.surf2))
            Spacer(Modifier.width(14.dp))
            Column(Modifier.weight(1f)) {
                Text(DateFormat.getDateTimeInstance(DateFormat.MEDIUM, DateFormat.SHORT).format(Date(e.createdAt)), style = SnType.label, color = sn.ink)
                val people by vm.c.profiles.people.collectAsState()
                if (people.others.isNotEmpty()) { val who = remember(e.id, e.resultJson) { runCatching { com.skinnova.app.model.SnJson.decodeFromString(com.skinnova.app.model.FinalResult.serializer(), e.resultJson).person }.getOrDefault("") }
                    Text(people.find(who)?.name?.ifBlank { null } ?: stringResource(if (people.find(who) == null) R.string.pp_removed else if (who.isEmpty() || who == com.skinnova.app.data.People.ME) R.string.pp_me else R.string.pp_noname), style = SnType.caption, color = sn.accT) }
                Text(stringResource(R.string.hist_possible, stringResource(categoryNameRes(e.topKey))), style = SnType.caption, color = sn.mut)
                Text(stringResource(tierRes(e.tier)), style = SnType.caption, color = sn.tier(com.skinnova.app.model.Tier.parse(e.tier) ?: com.skinnova.app.model.Tier.LOW))
            }
            Text("›", color = sn.mut, fontSize = 18.sp)
        }
    }
}

/** 10 Profile: appearance, language, on-device model, privacy & data, about. */
@Composable
fun ProfileScreen(vm: SessionViewModel, onReplayIntro: () -> Unit, onSetup: () -> Unit, onEdit: () -> Unit = {}, onPin: (String) -> Unit = {},
                  onStart: () -> Unit = {}) {
    val sn = LocalSn.current
    val c = vm.c
    val scope = rememberCoroutineScope()
    val dark by c.settings.dark.collectAsState()
    val lang by c.settings.lang.collectAsState()
    val history by c.settings.history.collectAsState()
    val tts by c.settings.tts.collectAsState()
    val coin by c.settings.coinMm.collectAsState()
    val count by c.db.dao().analysisCount().collectAsState(0)
    val spots by c.db.dao().spots().collectAsState(emptyList())
    var confirm by remember { mutableStateOf(false) }
    var alsoModel by remember { mutableStateOf(false) }
    val model = remember { c.models.activeModel() }
    val cvInfo: CvPreprocess? = remember { c.cv.pre }
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).statusBarsPadding().padding(start = 18.dp, end = 18.dp, top = 18.dp, bottom = 110.dp)) {
        val prof by c.profiles.profile.collectAsState()
        Row(Modifier.fillMaxWidth().clip(RoundedCornerShape(22.dp)).clickable(role = Role.Button, onClick = onEdit), verticalAlignment = Alignment.CenterVertically) {
            Box(Modifier.size(60.dp).clip(RoundedCornerShape(22.dp)).background(sn.surf2).border(1.5.dp, sn.acc, RoundedCornerShape(22.dp)), contentAlignment = Alignment.Center) {
                Text(prof.initial, fontFamily = com.skinnova.app.ui.theme.Pixelify, fontSize = 26.sp, color = sn.accT)
            }
            Spacer(Modifier.width(14.dp))
            Column(Modifier.weight(1f)) {
                Text(prof.name.ifBlank { stringResource(R.string.prof_guest) }, style = SnType.titleL, color = sn.ink)
                Text(stringResource(R.string.prof_summary, count, spots.size), style = SnType.caption, color = sn.mut)
            }
            Text(stringResource(R.string.prof_edit), style = SnType.caption, color = sn.accT)
        }
        PeopleSection(c)
        if (!prof.complete) {
            Spacer(Modifier.height(12.dp))
            SnCard(onClick = onEdit) {
                Column {
                    Text(stringResource(R.string.prof_complete), style = SnType.label, color = sn.ink)
                    Spacer(Modifier.height(4.dp))
                    Text(stringResource(R.string.prof_complete_sub), style = SnType.caption, color = sn.mut)
                }
            }
        }
        Overline(stringResource(R.string.sec_title))
        com.skinnova.app.ui.screens.SecuritySection(c.lock, onPin)
        MedSection(c)
        Overline(stringResource(R.string.prof_appearance))
        Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            Chip(stringResource(R.string.prof_dark), dark, { c.settings.setDark(true) }, Modifier.weight(1f))
            Chip(stringResource(R.string.prof_light), !dark, { c.settings.setDark(false) }, Modifier.weight(1f))
        }
        Overline(stringResource(R.string.prof_language))
        Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            Chip("English", lang == "en", { c.settings.setLang("en") }, Modifier.weight(1f))
            Chip("हिन्दी", lang == "hi", { c.settings.setLang("hi") }, Modifier.weight(1f))
            Chip("ಕನ್ನಡ β", lang == "kn", { c.settings.setLang("kn") }, Modifier.weight(1f))
        }
        Overline(stringResource(R.string.prof_model))
        SnCard(onClick = onSetup) {
            Column {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text(stringResource(R.string.prof_model_name), style = SnType.title, color = sn.ink, modifier = Modifier.weight(1f))
                    com.skinnova.app.ui.components.SmallTag(if (model?.id?.startsWith("skinnova") == true) stringResource(R.string.prof_model_badge)
                        else model?.let { "stock" } ?: stringResource(R.string.prof_model_missing), sn.accT)
                }
                Spacer(Modifier.height(12.dp))
                KV(stringResource(R.string.prof_runtime), "LiteRT-LM")
                KV(stringResource(R.string.prof_vision), cvInfo?.let { "SkinNova CV · ${it.classes.size} classes" } ?: "—")
                KV(stringResource(R.string.pm_title_short), stringResource(when (c.photo.changes.collectAsState().value.let { c.photo.active?.name }) { c.photo.pair.name -> R.string.pm_pair; c.photo.full.name -> R.string.pm_full; else -> R.string.pm_compact }))
                KV(stringResource(R.string.prof_backend), c.engineHolder.backendName)
                KV(stringResource(R.string.prof_network), stringResource(R.string.prof_network_none))
            }
        }
        PhotoModelSection(c)
        // owner 2026-12-20: "remove photo model in general, keep the specific ones": the model cards above are the one place. The pack
        // card stays only for a phone that already installed a Compact update pack, so it can still go back.
        if (remember { c.packs.current() } > 0) PackSection(c)
        Overline(stringResource(R.string.prof_privacy))
        SnCard(framed = false) {
            Column {
                ToggleRow(stringResource(R.string.prof_history), stringResource(R.string.prof_history_sub), history) { c.settings.setHistory(!history) }
                ToggleRow(stringResource(R.string.prof_tts), stringResource(R.string.prof_tts_sub), tts) { c.settings.setTts(!tts) }
                val keep by c.settings.keepDays.collectAsState(); val big by c.settings.bigText.collectAsState()
                ToggleRow(stringResource(R.string.prof_big), stringResource(R.string.prof_big_sub), big) { c.settings.setBigText(!big) }
                Text(stringResource(R.string.prof_keep), style = SnType.bodyL, color = sn.ink, modifier = Modifier.padding(top = 12.dp)); Text(stringResource(R.string.prof_keep_sub), style = SnType.micro, color = sn.mut)
                Row(horizontalArrangement = Arrangement.spacedBy(6.dp), modifier = Modifier.padding(vertical = 8.dp)) {
                    listOf(0 to R.string.prof_keep_all, 30 to R.string.prof_keep_30, 90 to R.string.prof_keep_90).forEach { (d, l) -> Chip(stringResource(l), keep == d, { c.settings.setKeepDays(d); vm.applyRetention() }) }
                }
                Text(stringResource(R.string.prof_coin), style = SnType.bodyL, color = sn.ink, modifier = Modifier.padding(top = 12.dp))
                Text(stringResource(R.string.prof_coin_sub, coin), style = SnType.micro, color = sn.mut)
                Row(horizontalArrangement = Arrangement.spacedBy(6.dp), modifier = Modifier.padding(vertical = 8.dp)) {
                    listOf(20.0, 21.93, 23.0, 25.0, 27.0).forEach { mm -> Chip("%.1f".format(mm), coin == mm, { c.settings.setCoinMm(mm) }) }
                }
                Row(Modifier.fillMaxWidth().heightIn(min = 56.dp).clickable(role = Role.Button, onClick = onStart), verticalAlignment = Alignment.CenterVertically) {
                    Text(stringResource(R.string.prof_start), style = SnType.bodyL, color = sn.ink, modifier = Modifier.weight(1f)); Text("›", color = sn.mut)
                }
                Row(Modifier.fillMaxWidth().heightIn(min = 56.dp).clickable(role = Role.Button, onClick = onReplayIntro), verticalAlignment = Alignment.CenterVertically) {
                    Text(stringResource(R.string.prof_replay), style = SnType.bodyL, color = sn.ink, modifier = Modifier.weight(1f)); Text("›", color = sn.mut)
                }
                Row(Modifier.fillMaxWidth().heightIn(min = 56.dp).clickable(role = Role.Button) { confirm = true }, verticalAlignment = Alignment.CenterVertically) {
                    Text(stringResource(R.string.prof_clear), style = SnType.bodyL, color = Color(0xFFE0787A), modifier = Modifier.weight(1f))
                    Text("$count", style = SnType.caption, color = sn.mut)
                }
            }
        }
        UpdateSection(c)
        Overline(stringResource(R.string.prof_about))
        SnCard(framed = false) {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text(stringResource(R.string.about_sources), style = SnType.label, color = sn.ink)
                Text(stringResource(R.string.about_sources_body), style = SnType.caption, color = sn.mut)
                Text(stringResource(R.string.about_limits), style = SnType.label, color = sn.ink)
                Text(stringResource(R.string.about_limits_body), style = SnType.caption, color = sn.mut)
                Text(stringResource(R.string.v4_limit), style = SnType.caption, color = sn.mut)
                Text(stringResource(R.string.about_version, BuildConfig.VERSION_NAME, c.prompts.version, model?.label ?: "—", model?.sha256?.take(12) ?: "—"),
                    style = SnType.micro, color = sn.mut)
            }
        }
        Spacer(Modifier.height(16.dp))
        Box(Modifier.fillMaxWidth().clip(RoundedCornerShape(20.dp)).background(sn.surf2).padding(16.dp)) {
            Text(stringResource(R.string.prof_about_body), style = SnType.caption, color = sn.mut)
        }
    }
    if (!com.skinnova.app.ui.LocalAppLocked.current && confirm) AlertDialog(onDismissRequest = { confirm = false },
        confirmButton = { TextButton({ confirm = false; scope.launch { deleteEverything(vm, alsoModel) } }) { Text(stringResource(R.string.delete), color = Color(0xFFE0787A)) } },
        dismissButton = { TextButton({ confirm = false }) { Text(stringResource(R.string.cancel)) } },
        text = {
            Column {
                Text(stringResource(R.string.prof_clear_confirm))
                Row(Modifier.padding(top = 12.dp).heightIn(min = 48.dp).clickable(role = Role.Checkbox) { alsoModel = !alsoModel }, verticalAlignment = Alignment.CenterVertically) {
                    Toggle(alsoModel); Spacer(Modifier.width(10.dp)); Text(stringResource(R.string.prof_clear_model))
                }
            }
        })
}

/** "Delete everything" (architecture §9): DB, encrypted images, temp files; model only if selected. */
suspend fun deleteEverything(vm: SessionViewModel, alsoModel: Boolean) {
    val c = vm.c
    kotlinx.coroutines.withContext(kotlinx.coroutines.Dispatchers.IO) {
        val d = c.db.dao(); d.clearMetrics(); d.clearCaptures(); d.clearSpots(); d.clearAnalyses()
        c.images.deleteAll()
        c.profiles.delete(); com.skinnova.app.features.FieldStore(c.ctx).clear()
        // personal temp files only; the AI engine's weight caches (cache/engine) are not personal and cost ~2 min to rebuild
        c.ctx.cacheDir.listFiles()?.filter { it.name != "engine" }?.forEach { it.deleteRecursively() }
        androidx.work.WorkManager.getInstance(c.ctx).cancelAllWorkByTag("spot_reminder")
        c.settings.setMedTimes(emptySet()); c.settings.setVillage(""); com.skinnova.app.reminders.MedReminder.apply(c.ctx, emptySet())
        if (alsoModel) { c.engineHolder.release(); c.models.deleteModels() }
    }
    kotlinx.coroutines.withContext(kotlinx.coroutines.Dispatchers.Main) { vm.clearSession() }
}

@Composable
private fun KV(k: String, v: String) {
    val sn = LocalSn.current
    Row(Modifier.fillMaxWidth().padding(vertical = 4.dp)) { Text(k, style = SnType.caption, color = sn.mut, modifier = Modifier.weight(1f)); Text(v, style = SnType.caption, color = sn.ink) }
}

@Composable
private fun ToggleRow(label: String, sub: String, on: Boolean, onClick: () -> Unit) {
    val sn = LocalSn.current
    Row(Modifier.fillMaxWidth().heightIn(min = 62.dp).clickable(role = Role.Switch, onClick = onClick), verticalAlignment = Alignment.CenterVertically) {
        Column(Modifier.weight(1f)) { Text(label, style = SnType.bodyL, color = sn.ink); Text(sub, style = SnType.micro, color = sn.mut) }
        Toggle(on)
    }
}

/** Photo-model update from a file (USB, Bluetooth, SD card): signed packs only, previous one kept. */
@Composable
private fun PackSection(c: com.skinnova.app.di.AppContainer) {
    val sn = LocalSn.current; val ctx = androidx.compose.ui.platform.LocalContext.current; val scope = rememberCoroutineScope()
    var cur by remember { mutableStateOf(c.packs.current()) }; var msg by remember { mutableStateOf<Int?>(null) }
    val pick = androidx.activity.compose.rememberLauncherForActivityResult(androidx.activity.result.contract.ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) scope.launch {
            msg = kotlinx.coroutines.withContext(kotlinx.coroutines.Dispatchers.IO) {
                try { ctx.contentResolver.openInputStream(uri)!!.use { c.installPack(it) }; R.string.pk_ok }
                catch (e: com.skinnova.app.packs.ModelPack.PackException) { when (e.err) { com.skinnova.app.packs.ModelPack.Err.NOT_NEWER -> R.string.pk_old; com.skinnova.app.packs.ModelPack.Err.NEEDS_NEWER_APP -> R.string.pk_app; com.skinnova.app.packs.ModelPack.Err.BAD_SIGNATURE -> R.string.pk_sig; else -> R.string.pk_bad } }
                catch (e: Exception) { R.string.pk_bad } }
            cur = c.packs.current()
        }
    }
    SnCard(framed = false) {
        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text(stringResource(R.string.pk_title), style = SnType.title, color = sn.ink)
            Text(if (cur == 0) stringResource(R.string.pk_builtin) else stringResource(R.string.pk_version, cur), style = SnType.caption, color = sn.mut)
            com.skinnova.app.ui.components.OutlineButton(stringResource(R.string.pk_install), Modifier.fillMaxWidth()) { c.lock.expectExternal(); pick.launch(arrayOf("application/zip", "application/octet-stream", "*/*")) }
            if (cur > 0) com.skinnova.app.ui.components.OutlineButton(stringResource(R.string.pk_back), Modifier.fillMaxWidth()) { cur = c.packs.rollback(); msg = R.string.pk_ok }
            msg?.let { Text(stringResource(it), style = SnType.caption, color = sn.accT) }
        }
    }
}

/** Daily care reminder: pick times, nothing else. The notification permission is asked for only when the first time is picked. */
@Composable
private fun MedSection(c: com.skinnova.app.di.AppContainer) {
    val sn = LocalSn.current; val ctx = androidx.compose.ui.platform.LocalContext.current; val on by c.settings.medTimes.collectAsState(); var pending by remember { mutableStateOf<String?>(null) }; var denied by remember { mutableStateOf(false) }
    fun set(v: Set<String>) { c.settings.setMedTimes(v); com.skinnova.app.reminders.MedReminder.apply(ctx, v) }
    val ask = androidx.activity.compose.rememberLauncherForActivityResult(androidx.activity.result.contract.ActivityResultContracts.RequestPermission()) { ok -> denied = !ok; pending?.let { if (ok) set(c.settings.medTimes.value + it) }; pending = null }
    Overline(stringResource(R.string.med_title))
    Text(stringResource(R.string.med_body), style = SnType.caption, color = sn.mut)
    Spacer(Modifier.height(8.dp))
    androidx.compose.foundation.layout.FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
        com.skinnova.app.reminders.MedReminder.SLOTS.forEach { (k, h) ->
            Chip(stringResource(when (k) { "morning" -> R.string.med_morning; "noon" -> R.string.med_noon; else -> R.string.med_night }, h % 12), k in on, {
                val need = k !in on && android.os.Build.VERSION.SDK_INT >= 33 && androidx.core.content.ContextCompat.checkSelfPermission(ctx, android.Manifest.permission.POST_NOTIFICATIONS) != android.content.pm.PackageManager.PERMISSION_GRANTED
                if (need) { pending = k; ask.launch(android.Manifest.permission.POST_NOTIFICATIONS) } else { denied = false; set(if (k in on) on - k else on + k) } })
        }
    }
    if (denied) Text(stringResource(R.string.med_denied), style = SnType.caption, color = sn.mut)
}

/** Who a check is for. The owner's profile is always there; removing someone keeps their saved results. */
@Composable
internal fun PersonChips(c: com.skinnova.app.di.AppContainer) {
    val people by c.profiles.people.collectAsState(); val scope = rememberCoroutineScope()
    androidx.compose.foundation.layout.FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
        people.all.forEach { p -> Chip(p.profile.name.ifBlank { stringResource(if (p.id == com.skinnova.app.data.People.ME) R.string.pp_me else R.string.pp_noname) }, people.active == p.id, { scope.launch { kotlinx.coroutines.withContext(kotlinx.coroutines.Dispatchers.IO) { c.profiles.select(p.id) } } }) }
    }
}

@Composable
private fun PeopleSection(c: com.skinnova.app.di.AppContainer) {
    val sn = LocalSn.current; val people by c.profiles.people.collectAsState(); val scope = rememberCoroutineScope(); var ask by remember { mutableStateOf(false) }
    fun io(f: () -> Unit) { scope.launch { kotlinx.coroutines.withContext(kotlinx.coroutines.Dispatchers.IO) { f() } } }
    Overline(stringResource(R.string.pp_title))
    Text(stringResource(R.string.pp_body), style = SnType.caption, color = sn.mut)
    Spacer(Modifier.height(8.dp))
    if (people.others.isNotEmpty()) { PersonChips(c); Spacer(Modifier.height(8.dp)) }
    if (people.others.size < com.skinnova.app.data.People.MAX_OTHERS) com.skinnova.app.ui.components.OutlineButton(stringResource(R.string.pp_add), Modifier.fillMaxWidth()) { ask = false; io { c.profiles.add() } }
    if (people.active != com.skinnova.app.data.People.ME) { Spacer(Modifier.height(8.dp))
        com.skinnova.app.ui.components.OutlineButton(stringResource(if (ask) R.string.pp_sure else R.string.pp_remove, people.current.name.ifBlank { stringResource(R.string.pp_noname) }), Modifier.fillMaxWidth()) { if (ask) { val id = people.active; ask = false; io { c.profiles.remove(id) } } else ask = true } }
    Spacer(Modifier.height(12.dp))
}

/** Download links open in the browser: the offline build has no internet permission and never downloads anything itself. */
internal fun openInBrowser(c: com.skinnova.app.di.AppContainer, ctx: android.content.Context, url: String): Boolean {
    c.lock.expectExternal()
    return runCatching { ctx.startActivity(android.content.Intent(android.content.Intent.ACTION_VIEW, android.net.Uri.parse(url)).addFlags(android.content.Intent.FLAG_ACTIVITY_NEW_TASK)) }.isSuccess
}

/** The system file picker for several files, opening in Downloads where the browser saved them (a hint; the picker may ignore it). */
internal class PickDownloads : ActivityResultContracts.OpenMultipleDocuments() {
    override fun createIntent(context: android.content.Context, input: Array<String>): android.content.Intent = super.createIntent(context, input).apply {
        putExtra(android.provider.DocumentsContract.EXTRA_INITIAL_URI, android.net.Uri.parse("content://com.android.externalstorage.documents/document/primary%3ADownload"))
    }
}

/**
 * Which photo model looks at the photos (PhotoModels): Compact (built in), Advanced (the DINOv2 pair) and Max (the pair + MedSigLIP).
 * For each: what it is good for, how long a photo takes and how much memory it needs (measured on the test phone; no accuracy numbers here),
 * whether it is ready, the files still to download (opened in the browser) and one import for all of them. The chosen one is used from the next photo.
 */
@Composable
private fun PhotoModelSection(c: com.skinnova.app.di.AppContainer) {
    val sn = LocalSn.current; val scope = rememberCoroutineScope(); val ctx = androidx.compose.ui.platform.LocalContext.current; val pm = c.photo
    val tick by pm.changes.collectAsState()
    val choice = remember(tick) { pm.choice }; val active = remember(tick) { com.skinnova.app.ml.PhotoChoice.resolve(choice, pm.pair.available, pm.full.available) }
    val suggest = remember { com.skinnova.app.ml.PhotoChoice.suggest(pm.totalRamMb()) }
    var busy by remember { mutableStateOf<Pair<Int, Int>?>(null) }; var last by remember { mutableStateOf<com.skinnova.app.ml.BigPair.Imported?>(null) }
    var ask by remember { mutableStateOf<com.skinnova.app.ml.PhotoModels.Choice?>(null) }; var noBrowser by remember { mutableStateOf(false) }
    val picker = rememberLauncherForActivityResult(PickDownloads()) { uris ->
        if (uris.isNotEmpty()) scope.launch {
            busy = 0 to uris.size
            last = kotlinx.coroutines.withContext(kotlinx.coroutines.Dispatchers.IO) { pm.import(uris) { n, of -> busy = n to of } }
            busy = null
        }
    }
    Overline(stringResource(R.string.pm_title))
    Text(stringResource(R.string.pm_body), style = SnType.caption, color = sn.mut)
    Spacer(Modifier.height(8.dp))
    Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
        com.skinnova.app.ml.PhotoModels.Choice.values().forEach { ch ->
            val set = pm.set(ch); val spec = set?.spec
            if (ch != com.skinnova.app.ml.PhotoModels.Choice.COMPACT && spec == null) return@forEach
            val ready = remember(tick) { pm.available(ch) }; val missing = remember(tick) { set?.missing.orEmpty() }
            val inApk = remember(tick) { spec?.models?.let { ms -> ms.isNotEmpty() && ms.all { set.bundled(it) } } == true }
            val selected = choice == ch
            SnCard(framed = true, border = if (active == ch) sn.acc else null, onClick = if (ready && !selected) ({ pm.choice = ch }) else null) {
                Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Text(stringResource(when (ch) { com.skinnova.app.ml.PhotoModels.Choice.COMPACT -> R.string.pm_compact; com.skinnova.app.ml.PhotoModels.Choice.PAIR -> R.string.pm_pair; else -> R.string.pm_full }),
                            style = SnType.title, color = sn.ink, modifier = Modifier.weight(1f))
                        when {
                            active == ch -> com.skinnova.app.ui.components.SmallTag("✓ " + stringResource(R.string.pm_in_use), sn.low)
                            suggest == ch -> com.skinnova.app.ui.components.SmallTag(stringResource(R.string.pm_suggested), sn.accT)
                        }
                    }
                    Text(stringResource(when (ch) { com.skinnova.app.ml.PhotoModels.Choice.COMPACT -> R.string.pm_compact_sub; com.skinnova.app.ml.PhotoModels.Choice.PAIR -> R.string.pm_pair_sub; else -> R.string.pm_full_sub }),
                        style = SnType.caption, color = sn.mut)
                    Text(when {
                        ch == com.skinnova.app.ml.PhotoModels.Choice.COMPACT -> stringResource(R.string.pm_speed_compact)
                        spec?.secs != null && spec.extra_mb != null -> stringResource(R.string.pm_speed, spec.secs, android.text.format.Formatter.formatShortFileSize(ctx, spec.extra_mb * 1_048_576L))
                        else -> stringResource(R.string.pm_speed_unmeasured)
                    }, style = SnType.caption, color = sn.ink)
                    Text(when {
                        ch == com.skinnova.app.ml.PhotoModels.Choice.COMPACT || inApk -> stringResource(R.string.pm_builtin)
                        ready -> stringResource(R.string.pm_ready)
                        else -> stringResource(R.string.pm_need, android.text.format.Formatter.formatShortFileSize(ctx, missing.sumOf { it.bytes }), missing.size)
                    }, style = SnType.label, color = if (ready) sn.low else sn.accT)
                    if (!ready) {
                        missing.forEachIndexed { i, m -> if (m.url.isNotEmpty()) com.skinnova.app.ui.components.OutlineButton(
                            stringResource(R.string.pm_download, i + 1, missing.size, android.text.format.Formatter.formatShortFileSize(ctx, m.bytes)), Modifier.fillMaxWidth()) { noBrowser = !openInBrowser(c, ctx, m.url) } }
                        val b = busy
                        if (b != null) Text(stringResource(R.string.big_importing, b.first, b.second), style = SnType.caption, color = sn.ink)
                        else com.skinnova.app.ui.components.OutlineButton(stringResource(R.string.pm_import), Modifier.fillMaxWidth()) { c.lock.expectExternal(); picker.launch(arrayOf("*/*")) }
                    } else if (!selected) {
                        com.skinnova.app.ui.components.PrimaryButton(stringResource(R.string.pm_use)) { pm.choice = ch }
                    }
                    if (ready && !inApk && ch != com.skinnova.app.ml.PhotoModels.Choice.COMPACT)
                        com.skinnova.app.ui.components.OutlineButton(stringResource(if (ask == ch) R.string.big_sure else R.string.pm_remove), Modifier.fillMaxWidth()) {
                            if (ask == ch) { ask = null; scope.launch { kotlinx.coroutines.withContext(kotlinx.coroutines.Dispatchers.IO) { pm.remove(ch) } } } else ask = ch }
                    if (ch == com.skinnova.app.ml.PhotoModels.Choice.FULL) Text(stringResource(R.string.big_notice), style = SnType.micro, color = sn.mut)
                }
            }
        }
    }
    if (choice != active) { Spacer(Modifier.height(8.dp)); Text(stringResource(R.string.pm_fallback), style = SnType.caption, color = sn.mut) }
    if (noBrowser) Text(stringResource(R.string.pm_no_browser), style = SnType.caption, color = sn.urgent)
    last?.let { r ->
        Spacer(Modifier.height(6.dp))
        Text(stringResource(R.string.pm_import_done, r.installed), style = SnType.caption, color = sn.ink)
        if (r.wrong > 0) Text(stringResource(R.string.big_import_bad, r.wrong), style = SnType.caption, color = sn.mut)
        if (r.noSpace > 0) Text(stringResource(R.string.big_import_space), style = SnType.caption, color = sn.mut)
    }
    Spacer(Modifier.height(6.dp))
    Text(stringResource(R.string.pm_how), style = SnType.micro, color = sn.mut)
}

/** New versions: the offline app cannot look for them itself. A button opens the releases page in the browser; an optional monthly reminder. */
@Composable
private fun UpdateSection(c: com.skinnova.app.di.AppContainer) {
    val sn = LocalSn.current; val ctx = androidx.compose.ui.platform.LocalContext.current; val on by c.settings.updRemind.collectAsState()
    Overline(stringResource(R.string.upd_title))
    SnCard(framed = false) {
        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text(stringResource(R.string.upd_body, BuildConfig.VERSION_NAME), style = SnType.caption, color = sn.mut)
            com.skinnova.app.ui.components.OutlineButton(stringResource(R.string.upd_check), Modifier.fillMaxWidth()) { openInBrowser(c, ctx, com.skinnova.app.reminders.ReminderWorker.RELEASES) }
            ToggleRow(stringResource(R.string.upd_remind), stringResource(R.string.upd_remind_sub), on) { c.settings.setUpdRemind(!on); com.skinnova.app.reminders.ReminderWorker.updateReminder(ctx, !on) }
        }
    }
}
