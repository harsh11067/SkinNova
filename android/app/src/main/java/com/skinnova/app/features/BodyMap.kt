package com.skinnova.app.features

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import com.skinnova.app.R
import com.skinnova.app.ui.components.siteNameRes
import com.skinnova.app.ui.theme.LocalSn
import com.skinnova.app.ui.theme.SnType

/** Simple front / back outline made of rounded boxes (no image). Coordinates are fractions of a 1 : 2 box; the keys are the questionnaire's body sites. */
object BodyMap {
    data class Region(val site: String, val x: Float, val y: Float, val w: Float, val h: Float, val round: Float = .04f)
    const val ASPECT = 0.5f
    private val LIMBS = listOf(Region("arm", .10f, .21f, .15f, .25f), Region("arm", .75f, .21f, .15f, .25f), Region("hand", .06f, .47f, .16f, .09f), Region("hand", .78f, .47f, .16f, .09f),
        Region("leg", .29f, .56f, .19f, .34f), Region("leg", .52f, .56f, .19f, .34f), Region("foot", .24f, .91f, .24f, .08f), Region("foot", .52f, .91f, .24f, .08f))
    val FRONT = listOf(Region("scalp", .37f, .00f, .26f, .05f, .10f), Region("face", .37f, .055f, .26f, .085f, .10f), Region("neck", .42f, .145f, .16f, .045f), Region("chest", .27f, .20f, .46f, .125f), Region("abdomen", .27f, .33f, .46f, .125f), Region("groin", .29f, .46f, .42f, .09f)) + LIMBS
    val BACK = listOf(Region("scalp", .37f, .00f, .26f, .14f, .10f), Region("neck", .42f, .145f, .16f, .045f), Region("back", .27f, .20f, .46f, .255f), Region("other", .29f, .46f, .42f, .09f)) + LIMBS

    /** Region under a tap, or the nearest one within [slack] (a finger is bigger than a neck); null = outside the body. */
    fun hit(view: List<Region>, px: Float, py: Float, slack: Float = .035f): String? {
        fun d(r: Region): Float { val dx = maxOf(r.x - px, 0f, px - (r.x + r.w)); val dy = maxOf(r.y - py, 0f, py - (r.y + r.h)); return kotlin.math.hypot(dx, dy / ASPECT) }
        return view.minByOrNull(::d)!!.takeIf { d(it) <= slack }?.site
    }
}

/** [selected] is highlighted; [marks] = number of tracked spots per site. Chips next to the map stay the accessible way to choose. */
@Composable
fun BodyMapView(selected: String?, marks: Map<String, Int>, onPick: ((String) -> Unit)?) {
    val sn = LocalSn.current; val ctx = LocalContext.current
    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
        val res = androidx.compose.ui.platform.LocalResources.current   // follows a language change (LocalContext resources do not)
        listOf(BodyMap.FRONT to R.string.bm_front, BodyMap.BACK to R.string.bm_back).forEach { (view, label) ->
            val name = stringResource(label)
            val desc = name + ". " + (selected?.let { res.getString(siteNameRes(it)) } ?: "") + " " + marks.entries.joinToString(", ") { res.getString(siteNameRes(it.key)) + " " + it.value }
            Column(Modifier.weight(1f), horizontalAlignment = Alignment.CenterHorizontally) {
                Canvas(Modifier.fillMaxWidth().aspectRatio(BodyMap.ASPECT).semantics { contentDescription = desc }
                    .then(if (onPick == null) Modifier else Modifier.pointerInput(view) { detectTapGestures { p -> BodyMap.hit(view, p.x / size.width, p.y / size.height)?.let(onPick) } })) {
                    view.forEach { r ->
                        val o = Offset(r.x * size.width, r.y * size.height); val s = Size(r.w * size.width, r.h * size.height); val c = CornerRadius(r.round * size.width * 1.4f)
                        drawRoundRect(if (r.site == selected) sn.acc else sn.surf2, o, s, c); drawRoundRect(sn.line, o, s, c, style = Stroke(1.dp.toPx()))
                        val n = marks[r.site] ?: 0; if (n > 0) { drawCircle(sn.moderate, 7.dp.toPx(), o + Offset(s.width / 2, s.height / 2)) }
                    }
                }
                Text(name, style = SnType.micro, color = sn.mut)
            }
        }
    }
}
