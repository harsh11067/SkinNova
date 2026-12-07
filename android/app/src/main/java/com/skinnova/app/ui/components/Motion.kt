package com.skinnova.app.ui.components

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.MutableTransitionState
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.animation.expandVertically
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.shrinkVertically
import androidx.compose.animation.slideInVertically
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.SaveableStateHolder
import androidx.compose.runtime.setValue
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.ProgressBarRangeInfo
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.progressBarRangeInfo
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.skinnova.app.R
import com.skinnova.app.ui.theme.LocalSn
import com.skinnova.app.ui.theme.SnType
import com.skinnova.app.ui.theme.snCard
import kotlinx.coroutines.delay
import kotlin.math.sin

/*
 * V7 motion for the result flow. Calm and cheap on purpose:
 *  - the model's decoder shares the Mali GPU with the screen (commit ed6a7bd), so nothing here draws at 60 fps while it writes:
 *    the dot wave redraws ~10 times a second and only its draw phase is invalidated;
 *  - every effect is skipped when the phone's animations are off (Accessibility → Remove animations).
 */

/** Inside a "More for you" row the card body is drawn flat (no second surface) and without its title (the row shows it). */
val LocalCardFlat = staticCompositionLocalOf { false }
val LocalCardTitleHidden = staticCompositionLocalOf { false }

/** A card's own title; hidden when the card sits inside a [MoreTile], whose header already says it. */
@Composable
fun CardTitle(text: String, modifier: Modifier = Modifier) {
    if (LocalCardTitleHidden.current) { if (modifier !== Modifier) Spacer(modifier); return }   // keeps a Row's weight when hidden
    Text(text, style = SnType.title, color = LocalSn.current.ink, modifier = modifier)
}

/** True when the user turned animations off (system animator duration scale 0). */
@Composable
fun reduceMotion(): Boolean {
    val ctx = LocalContext.current
    return remember { runCatching { android.provider.Settings.Global.getFloat(ctx.contentResolver, android.provider.Settings.Global.ANIMATOR_DURATION_SCALE, 1f) == 0f }.getOrDefault(false) }
}

/**
 * Dot-matrix "AI at work" strip that doubles as the progress bar: columns left of [fraction] are lit solid (written so far),
 * a slow wave runs through the rest. [fraction] null = no estimate yet (wave only). ~10 fps; static when motion is off.
 */
@Composable
fun AiDots(fraction: Float?, modifier: Modifier = Modifier, cols: Int = 32, rows: Int = 5) {
    val sn = LocalSn.current
    val still = reduceMotion()
    var frame by remember { mutableIntStateOf(0) }
    if (!still) LaunchedEffect(Unit) { while (true) { delay(100); frame++ } }
    val f = fraction?.coerceIn(0f, 1f)
    val shown by animateFloatAsState(f ?: 0f, tween(if (still) 0 else 600), label = "aiDotsProgress")
    val sem = if (f != null) Modifier.semantics { progressBarRangeInfo = ProgressBarRangeInfo(f, 0f..1f) } else Modifier.semantics { progressBarRangeInfo = ProgressBarRangeInfo.Indeterminate }
    val lit = sn.acc; val dim = sn.track; val glow = sn.accT
    Canvas(modifier.fillMaxWidth().height((rows * 7 + 6).dp).then(sem)) {
        val t = frame * 0.1f                                    // read only here: a new frame redraws, it never recomposes
        val gap = 2.dp.toPx(); val cw = (size.width - gap * (cols - 1)) / cols; val ch = (size.height - gap * (rows - 1)) / rows; val d = minOf(cw, ch)
        val done = (shown * cols).toInt()
        for (i in 0 until cols) for (j in 0 until rows) {
            val x = i * (cw + gap) + (cw - d) / 2; val y = j * (ch + gap) + (ch - d) / 2
            val (c, a) = if (i < done) lit to 1f else {
                val w = 0.5f + 0.5f * sin(i * 0.42f - t * 2.2f + j * 0.85f)           // travelling wave
                val s = 0.5f + 0.5f * sin(i * 12.9898f + j * 78.233f + t * 0.9f)      // gentle sparkle
                if (w * s > 0.55f) glow to (0.25f + 0.6f * w * s) else dim to 1f
            }
            drawRoundRect(c.copy(alpha = c.alpha * a), Offset(x, y), Size(d, d), androidx.compose.ui.geometry.CornerRadius(d * 0.22f))
        }
    }
}

/** A small four-point star that breathes slowly next to "SkinNova is writing". */
@Composable
fun AiSpark(color: Color, modifier: Modifier = Modifier) {
    val still = reduceMotion()
    var frame by remember { mutableIntStateOf(0) }
    if (!still) LaunchedEffect(Unit) { while (true) { delay(100); frame++ } }
    Canvas(modifier.size(18.dp)) {
        val k = if (still) 1f else 0.75f + 0.25f * sin(frame * 0.25f)
        val c = center; val r = size.minDimension / 2 * k; val w = r * 0.28f
        val p = androidx.compose.ui.graphics.Path().apply {
            moveTo(c.x, c.y - r); quadraticTo(c.x + w * 0.35f, c.y - w * 0.35f, c.x + r, c.y); quadraticTo(c.x + w * 0.35f, c.y + w * 0.35f, c.x, c.y + r)
            quadraticTo(c.x - w * 0.35f, c.y + w * 0.35f, c.x - r, c.y); quadraticTo(c.x - w * 0.35f, c.y - w * 0.35f, c.x, c.y - r); close()
        }
        drawPath(p, color)
    }
}

/**
 * Types [text] in word by word (~14 words a second) when [animate]; otherwise shows it at once. The not-yet-typed part is laid out
 * but transparent, so the card has its final height from the first frame (no jumps while scrolling) and TalkBack reads all of it.
 */
@Composable
fun TypewriterText(text: String, animate: Boolean, style: TextStyle, color: Color, modifier: Modifier = Modifier, msPerWord: Long = 70) {
    val still = reduceMotion() || !animate
    var shown by remember(text) { mutableIntStateOf(if (still) text.length else 0) }
    LaunchedEffect(text, still) {
        if (still) { shown = text.length; return@LaunchedEffect }
        delay(250)
        while (shown < text.length) {
            var n = shown; while (n < text.length && text[n] == ' ') n++; while (n < text.length && text[n] != ' ') n++
            shown = n; delay(if (n > 0 && text[n - 1] in ".!?।") msPerWord * 4 else msPerWord)   // a short breath after each sentence
        }
    }
    val s = shown.coerceIn(0, text.length)
    Text(if (s >= text.length) buildAnnotatedString { append(text) } else buildAnnotatedString { append(text.substring(0, s)); withStyle(SpanStyle(color = Color.Transparent)) { append(text.substring(s)) } },
        style = style, color = color, modifier = modifier)
}

/**
 * Fades and lifts a result card in once, in order, when the screen first shows. Cards that come into view later by scrolling,
 * and cards already shown, appear at once (no delays while scrolling). [seen] lives as long as the screen.
 */
@Composable
fun RevealOnce(key: String, order: Int, seen: MutableSet<String>, startedAt: Long, content: @Composable () -> Unit) {
    val still = reduceMotion()
    val animate = remember(key) { !still && key !in seen && android.os.SystemClock.uptimeMillis() - startedAt < 900 }
    val state = remember(key) { MutableTransitionState(!animate).apply { targetState = true } }
    androidx.compose.runtime.SideEffect { seen += key }
    val wait = (order.coerceAtMost(7)) * 60
    AnimatedVisibility(state, enter = fadeIn(tween(380, delayMillis = wait)) + slideInVertically(tween(420, delayMillis = wait)) { it / 8 }) { content() }
}

/**
 * One row of "More for you": a 64 dp header (title, one-line teaser, chevron) that opens into the card's body, drawn flat.
 * The body keeps its state (answers, typed text) while closed or scrolled away, through [holder].
 */
@Composable
fun MoreTile(key: String, title: String, teaser: String, glyph: String, open: Boolean, onToggle: () -> Unit, holder: SaveableStateHolder,
             content: @Composable () -> Unit) {
    val sn = LocalSn.current
    val still = reduceMotion()
    val turn by animateFloatAsState(if (open) 90f else 0f, tween(if (still) 0 else 220), label = "chevron")
    val state = stringResource(if (open) R.string.more_expanded else R.string.more_collapsed)
    Column(Modifier.fillMaxWidth().snCard(sn, 22.dp, false, if (open) sn.acc else null)) {
        Row(Modifier.fillMaxWidth().heightIn(min = 64.dp).clickable(role = Role.Button, onClick = onToggle).semantics { stateDescription = state }
            .padding(horizontal = 14.dp, vertical = 10.dp), verticalAlignment = Alignment.CenterVertically) {
            Box(Modifier.size(38.dp).clip(RoundedCornerShape(12.dp)).background(sn.surf2), contentAlignment = Alignment.Center) { Text(glyph, color = sn.accT, fontSize = 17.sp) }
            Spacer(Modifier.width(12.dp))
            Column(Modifier.weight(1f)) {
                Text(title, style = SnType.label, color = sn.ink)
                if (!open) Text(teaser, style = SnType.caption, color = sn.mut)
            }
            Spacer(Modifier.width(8.dp))
            Text("›", color = sn.mut, fontSize = 22.sp, modifier = Modifier.graphicsLayer { rotationZ = turn })
        }
        AnimatedVisibility(open, enter = if (still) fadeIn(tween(0)) else expandVertically(tween(260), expandFrom = Alignment.Top) + fadeIn(tween(260)),
            exit = if (still) fadeOut(tween(0)) else shrinkVertically(tween(200)) + fadeOut(tween(160))) {
            CompositionLocalProvider(LocalCardFlat provides true, LocalCardTitleHidden provides true) {
                Box(Modifier.padding(start = 14.dp, end = 14.dp, bottom = 14.dp)) { holder.SaveableStateProvider(key) { content() } }
            }
        }
    }
}

/** A bar that grows from empty to [fraction] the first time it is shown (likelihood bars); static when motion is off. */
@Composable
fun GrowBar(fraction: Float, color: Color? = null, modifier: Modifier = Modifier) {
    val still = reduceMotion()
    val a = remember { Animatable(if (still) fraction else 0f) }
    LaunchedEffect(fraction) { if (still) a.snapTo(fraction) else a.animateTo(fraction, tween(700)) }
    Bar(a.value, color, modifier)
}
