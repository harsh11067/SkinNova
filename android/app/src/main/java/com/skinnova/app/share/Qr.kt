package com.skinnova.app.share

/** QR code encoder (ISO/IEC 18004): byte mode, error level L, versions 1–20. Own code, no library: the app must work without Play services or internet.
 *  Checked by decoding its output with an independent reader (ml/tests/test_qr.py, OpenCV). */
object Qr {
    private val ECC = intArrayOf(7, 10, 15, 20, 26, 18, 20, 24, 30, 18, 20, 24, 26, 30, 22, 24, 28, 30, 28, 28)
    private val BLOCKS = intArrayOf(1, 1, 1, 1, 1, 2, 2, 2, 2, 4, 4, 4, 4, 4, 6, 6, 6, 6, 7, 8)
    const val MAX_VERSION = 20

    private fun rawModules(v: Int): Int {
        var r = (16 * v + 128) * v + 64
        if (v >= 2) { val n = v / 7 + 2; r -= (25 * n - 10) * n - 55; if (v >= 7) r -= 36 }
        return r
    }
    private fun dataCodewords(v: Int) = rawModules(v) / 8 - ECC[v - 1] * BLOCKS[v - 1]
    /** Bytes of text that fit into version [v]. */
    fun capacity(v: Int) = (dataCodewords(v) * 8 - 4 - (if (v < 10) 8 else 16)) / 8

    private fun mul(a: Int, b: Int): Int { var z = 0; for (i in 7 downTo 0) { z = (z shl 1) xor ((z ushr 7) * 0x11D); z = z xor (((b ushr i) and 1) * a) }; return z and 0xFF }
    private fun divisor(deg: Int): IntArray {
        val r = IntArray(deg); r[deg - 1] = 1; var root = 1
        repeat(deg) { for (j in r.indices) { r[j] = mul(r[j], root); if (j + 1 < r.size) r[j] = r[j] xor r[j + 1] }; root = mul(root, 2) }
        return r
    }
    private fun remainder(data: IntArray, div: IntArray): IntArray {
        val r = IntArray(div.size)
        for (b in data) { val f = b xor r[0]; System.arraycopy(r, 1, r, 0, r.size - 1); r[r.size - 1] = 0; for (i in r.indices) r[i] = r[i] xor mul(div[i], f) }
        return r
    }

    /** Square matrix, true = dark. Throws if the text does not fit (nothing is ever cut off silently). */
    fun encode(text: String): Array<BooleanArray> {
        val bytes = text.toByteArray(Charsets.UTF_8); val v = (1..MAX_VERSION).firstOrNull { capacity(it) >= bytes.size } ?: throw IllegalArgumentException("text too long for a QR code: ${bytes.size} bytes")
        val bits = ArrayList<Int>(); fun put(x: Int, n: Int) { for (i in n - 1 downTo 0) bits.add((x ushr i) and 1) }
        put(4, 4); put(bytes.size, if (v < 10) 8 else 16); bytes.forEach { put(it.toInt() and 0xFF, 8) }
        val cap = dataCodewords(v) * 8; put(0, minOf(4, cap - bits.size)); put(0, (8 - bits.size % 8) % 8); var pad = 0xEC; while (bits.size < cap) { put(pad, 8); pad = pad xor (0xEC xor 0x11) }
        val data = IntArray(bits.size / 8) { i -> (0..7).fold(0) { a, k -> (a shl 1) or bits[i * 8 + k] } }
        // blocks
        val nb = BLOCKS[v - 1]; val el = ECC[v - 1]; val raw = rawModules(v) / 8; val short = nb - raw % nb; val shortLen = raw / nb; val div = divisor(el); val bl = ArrayList<IntArray>(); val ec = ArrayList<IntArray>(); var k = 0
        for (i in 0 until nb) { val n = shortLen - el + (if (i < short) 0 else 1); val d = data.copyOfRange(k, k + n); k += n; bl.add(d); ec.add(remainder(d, div)) }
        val cw = ArrayList<Int>(); for (i in 0..(shortLen - el)) bl.forEach { if (i < it.size) cw.add(it[i]) }; for (i in 0 until el) ec.forEach { cw.add(it[i]) }
        // function patterns
        val s = v * 4 + 17; val m = Array(s) { BooleanArray(s) }; val f = Array(s) { BooleanArray(s) }
        fun set(x: Int, y: Int, d: Boolean) { m[y][x] = d; f[y][x] = true }
        for (i in 0 until s) { set(6, i, i % 2 == 0); set(i, 6, i % 2 == 0) }
        fun finder(cx: Int, cy: Int) { for (dy in -4..4) for (dx in -4..4) { val x = cx + dx; val y = cy + dy; if (x in 0 until s && y in 0 until s) { val r = maxOf(kotlin.math.abs(dx), kotlin.math.abs(dy)); set(x, y, r != 2 && r != 4) } } }
        finder(3, 3); finder(s - 4, 3); finder(3, s - 4)
        if (v >= 2) {
            val n = v / 7 + 2; val step = (v * 4 + n * 2 + 1) / (n * 2 - 2) * 2; val pos = IntArray(n) { if (it == 0) 6 else s - 7 - (n - 1 - it) * step }
            for (i in 0 until n) for (j in 0 until n) if (!((i == 0 && j == 0) || (i == 0 && j == n - 1) || (i == n - 1 && j == 0)))
                for (dy in -2..2) for (dx in -2..2) set(pos[i] + dx, pos[j] + dy, maxOf(kotlin.math.abs(dx), kotlin.math.abs(dy)) != 1)
        }
        fun format(mask: Int) {
            val d = (1 shl 3) or mask; var r = d; repeat(10) { r = (r shl 1) xor ((r ushr 9) * 0x537) }; val b = ((d shl 10) or r) xor 0x5412; fun g(i: Int) = (b ushr i) and 1 == 1
            for (i in 0..5) set(8, i, g(i)); set(8, 7, g(6)); set(8, 8, g(7)); set(7, 8, g(8)); for (i in 9..14) set(14 - i, 8, g(i))
            for (i in 0..7) set(s - 1 - i, 8, g(i)); for (i in 8..14) set(8, s - 15 + i, g(i)); set(8, s - 8, true)
        }
        format(0)
        if (v >= 7) { var r = v; repeat(12) { r = (r shl 1) xor ((r ushr 11) * 0x1F25) }; val b = (v shl 12) or r; for (i in 0..17) { val d = (b ushr i) and 1 == 1; val p = s - 11 + i % 3; val q = i / 3; set(p, q, d); set(q, p, d) } }
        // data zig-zag
        var i = 0; var right = s - 1
        while (right >= 1) { if (right == 6) right = 5
            for (vert in 0 until s) for (j in 0..1) { val x = right - j; val up = ((right + 1) and 2) == 0; val y = if (up) s - 1 - vert else vert
                if (!f[y][x] && i < cw.size * 8) { m[y][x] = (cw[i ushr 3] ushr (7 - (i and 7))) and 1 == 1; i++ } }
            right -= 2 }
        fun cond(k: Int, x: Int, y: Int) = when (k) { 0 -> (x + y) % 2; 1 -> y % 2; 2 -> x % 3; 3 -> (x + y) % 3; 4 -> (x / 3 + y / 2) % 2; 5 -> x * y % 2 + x * y % 3; 6 -> (x * y % 2 + x * y % 3) % 2; else -> ((x + y) % 2 + x * y % 3) % 2 } == 0
        fun apply(k: Int) { for (y in 0 until s) for (x in 0 until s) if (!f[y][x] && cond(k, x, y)) m[y][x] = !m[y][x] }
        var best = 0; var min = Int.MAX_VALUE
        for (k2 in 0..7) { apply(k2); format(k2); val p = penalty(m); if (p < min) { min = p; best = k2 }; apply(k2) }
        apply(best); format(best); return m
    }

    /** Readability score of a masked symbol; any mask decodes, the lowest score scans best. */
    private fun penalty(m: Array<BooleanArray>): Int {
        val s = m.size; var p = 0; var dark = 0
        for (t in 0..1) for (a in 0 until s) { var run = 0; var last = false; for (b in 0 until s) { val c = if (t == 0) m[a][b] else m[b][a]; if (b > 0 && c == last) { run++; if (run == 5) p += 3 else if (run > 5) p++ } else { run = 1; last = c } } }
        for (y in 0 until s) for (x in 0 until s) { if (m[y][x]) dark++; if (x + 1 < s && y + 1 < s && m[y][x] == m[y][x + 1] && m[y][x] == m[y + 1][x] && m[y][x] == m[y + 1][x + 1]) p += 3 }
        return p + kotlin.math.abs(dark * 20 - s * s * 10) / (s * s) * 10
    }
}
