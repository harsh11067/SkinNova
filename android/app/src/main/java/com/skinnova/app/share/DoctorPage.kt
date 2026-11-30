package com.skinnova.app.share

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface
import android.graphics.pdf.PdfDocument
import com.skinnova.app.R
import com.skinnova.app.model.FinalResult
import java.io.File
import java.text.DateFormat
import java.util.Date

/** One A4 page for the doctor: the same text as the QR code (no name, no free text), a write-in space, and the photo only if the user ticked it. */
object DoctorPage {
    const val W = 595; const val H = 842; const val M = 42
    /** Pure line breaking: every line fits [width]; a word longer than the line is cut, never dropped. */
    fun wrap(text: String, width: Float, measure: (String) -> Float): List<String> = text.lines().flatMap { para ->
        val out = ArrayList<String>(); var cur = ""
        for (w0 in para.split(' ')) {
            var w = w0
            if (cur.isNotEmpty() && measure("$cur $w") <= width) { cur = "$cur $w"; continue }
            if (cur.isNotEmpty()) { out += cur; cur = "" }
            while (measure(w) > width && w.length > 1) { var n = w.length - 1; while (n > 1 && measure(w.substring(0, n)) > width) n--; out += w.substring(0, n); w = w.substring(n) }
            cur = w
        }
        out + cur
    }
    /** Photo only with the tick and never for a private body area (same rule as history). */
    fun photoAllowed(ticked: Boolean, site: String) = ticked && Privacy.keepPhoto(site)

    fun build(ctx: Context, r: FinalResult, photo: Bitmap?, withPhoto: Boolean): File {
        val ph = photo?.takeIf { photoAllowed(withPhoto, r.answers.bodySite) }; val text = CaseSummary.text(r).lines()
        val doc = PdfDocument(); val page = doc.startPage(PdfDocument.PageInfo.Builder(W, H, 1).create()); val c = page.canvas; val width = (W - 2 * M).toFloat(); var y = M + 18f
        val head = Paint(Paint.ANTI_ALIAS_FLAG).apply { textSize = 18f; typeface = Typeface.DEFAULT_BOLD }; val small = Paint(Paint.ANTI_ALIAS_FLAG).apply { textSize = 8.5f }
        wrap(ctx.getString(R.string.dp_title), width, head::measureText).forEach { c.drawText(it, M.toFloat(), y, head); y += 24f }
        c.drawText(DateFormat.getDateInstance(DateFormat.MEDIUM).format(Date(r.createdAt)), M.toFloat(), y, small); y += 18f
        val foot = wrap(ctx.getString(R.string.disclaimer), width, small::measureText); val photoH = if (ph != null) 210f else 0f
        val room = H - M - foot.size * 11f - 130f - photoH - y                                        // 130 = the doctor's write-in space
        var size = 12f; val body = Paint(Paint.ANTI_ALIAS_FLAG); var lines: List<String>
        do { body.textSize = size; lines = text.drop(1).flatMap { wrap(it, width, body::measureText) }; if (lines.size * size * 1.45f <= room) break; size -= 0.5f } while (size >= 7f)
        lines.forEach { c.drawText(it, M.toFloat(), y, body); y += size * 1.45f }
        if (ph != null) { val s = minOf(width / ph.width, 200f / ph.height); c.drawBitmap(ph, null, RectF(M.toFloat(), y, M + ph.width * s, y + ph.height * s), Paint(Paint.FILTER_BITMAP_FLAG)); y += photoH }
        y += 14f; body.textSize = 12f; c.drawText(ctx.getString(R.string.dp_doctor), M.toFloat(), y, body); val rule = Paint().apply { strokeWidth = .6f }
        repeat(3) { y += 28f; c.drawLine(M.toFloat(), y, (W - M).toFloat(), y, rule) }
        var fy = H - M - (foot.size - 1) * 11f; foot.forEach { c.drawText(it, M.toFloat(), fy, small); fy += 11f }
        doc.finishPage(page)
        val dir = File(ctx.cacheDir, "reports").apply { mkdirs() }; dir.listFiles()?.filter { it.name.startsWith("skinnova_summary") }?.forEach { it.delete() }      // only the newest page stays in the cache
        return File(dir, "skinnova_summary.pdf").also { f -> f.outputStream().use { doc.writeTo(it) }; doc.close() }
    }
}

/** Hands a finished PDF to Android's print service (also "save as PDF"). Nothing is sent by the app itself. */
class PdfPrintAdapter(private val f: File) : android.print.PrintDocumentAdapter() {
    override fun onLayout(old: android.print.PrintAttributes?, new: android.print.PrintAttributes?, cancel: android.os.CancellationSignal?, cb: LayoutResultCallback, extras: android.os.Bundle?) {
        if (cancel?.isCanceled == true) cb.onLayoutCancelled() else cb.onLayoutFinished(android.print.PrintDocumentInfo.Builder(f.name).setPageCount(1).setContentType(android.print.PrintDocumentInfo.CONTENT_TYPE_DOCUMENT).build(), old != new)
    }
    override fun onWrite(pages: Array<out android.print.PageRange>?, out: android.os.ParcelFileDescriptor, cancel: android.os.CancellationSignal?, cb: WriteResultCallback) {
        try { java.io.FileOutputStream(out.fileDescriptor).use { o -> f.inputStream().use { it.copyTo(o) } }; cb.onWriteFinished(arrayOf(android.print.PageRange.ALL_PAGES)) } catch (e: Exception) { cb.onWriteFailed(null) }
    }
}
