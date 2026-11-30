package com.skinnova.app.ui.components

import android.graphics.Bitmap
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.gestures.detectHorizontalDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.semantics.ProgressBarRangeInfo
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.progressBarRangeInfo
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.setProgress
import androidx.compose.ui.unit.dp
import com.skinnova.app.ui.theme.LocalSn

object Compare {
    /** Where the divider goes: a share of the width, always inside 0..1 (a drag can report positions outside the picture). */
    fun fraction(x: Float, width: Int): Float = if (width <= 0 || x.isNaN()) 0.5f else (x / width).coerceIn(0f, 1f)
    /** First against newest; null when there is nothing to compare. */
    fun <T> pair(items: List<T>, baseline: T?): Pair<T, T>? { val a = baseline?.takeIf { it in items } ?: items.firstOrNull() ?: return null; val b = items.last(); return if (a == b) null else a to b }
}

/** Two photos of one spot, newer on the right of the line. Drag sideways or tap; up/down still scrolls the page; TalkBack can step it. The photos are shown as taken: nothing is aligned or retouched. */
@Composable
fun CompareSlider(before: Bitmap, after: Bitmap, label: String) {
    val sn = LocalSn.current; var f by remember(before, after) { mutableFloatStateOf(0.5f) }
    Box(Modifier.fillMaxWidth().aspectRatio(1f).clip(RoundedCornerShape(20.dp)).border(1.dp, sn.line, RoundedCornerShape(20.dp)).background(sn.surf2)
        .semantics { contentDescription = label; progressBarRangeInfo = ProgressBarRangeInfo(f, 0f..1f); setProgress { f = it.coerceIn(0f, 1f); true } }
        .pointerInput(Unit) { detectTapGestures { f = Compare.fraction(it.x, size.width) } }
        .pointerInput(Unit) { detectHorizontalDragGestures { c, _ -> c.consume(); f = Compare.fraction(c.position.x, size.width) } }
        .drawWithContent {
            drawContent(); val x = size.width * f
            drawLine(Color.Black, Offset(x, 0f), Offset(x, size.height), 5.dp.toPx()); drawLine(Color.White, Offset(x, 0f), Offset(x, size.height), 2.dp.toPx())
            drawCircle(Color.Black, 13.dp.toPx(), Offset(x, size.height / 2)); drawCircle(Color.White, 11.dp.toPx(), Offset(x, size.height / 2))      // black + white: visible on every skin tone
        }) {
        Image(before.asImageBitmap(), null, Modifier.fillMaxSize(), contentScale = ContentScale.Crop)
        Image(after.asImageBitmap(), null, Modifier.fillMaxSize().drawWithContent { val x = size.width * f; clipRect(left = x) { this@drawWithContent.drawContent() } }, contentScale = ContentScale.Crop)
    }
}
