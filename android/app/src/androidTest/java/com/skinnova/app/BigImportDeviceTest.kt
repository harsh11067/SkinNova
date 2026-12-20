package com.skinnova.app

import android.app.Application
import android.net.Uri
import androidx.test.core.app.ApplicationProvider
import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.Assert.*
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.io.RandomAccessFile

/**
 * The public way to install the large photo models (0.4.1): files picked by the user are matched by size and installed only
 * when their SHA-256 matches, and the user's switch decides whether analyses use them. Runs only in the QA copy
 * (`QA=1 scripts/device_tests.sh`), with the three release files pushed to Android/data/<qa package>/files/import_test:
 * it removes and re-installs the large models of the app it runs in, so it refuses to run in the real app.
 */
@RunWith(AndroidJUnit4::class)
class BigImportDeviceTest {
    private val app get() = ApplicationProvider.getApplicationContext<Application>() as SkinNovaApp
    private val c get() = app.container

    @Test fun importChecksEveryFileAndTheChooserDecides() {
        assumeTrue("only in the QA copy", app.packageName.endsWith(".qa"))
        val spec = c.big.spec!!
        val files = File(app.getExternalFilesDir(null), "import_test").listFiles { f -> f.name.endsWith(".tflite") }?.sortedBy { it.name }.orEmpty()
        assumeTrue("the three release files are not pushed", files.size == spec.models.size)
        c.big.remove(); assertFalse(c.big.available); assertEquals(0, c.big.installed)

        // Right size, wrong content: matched by size, refused by the hash, nothing installed, no partial file left.
        val m = spec.models.first(); val fake = File(app.cacheDir, "fake.tflite")
        RandomAccessFile(fake, "rw").use { it.setLength(m.bytes) }
        val r0 = c.big.import(listOf(Uri.fromFile(fake))); fake.delete()
        assertEquals(0, r0.installed); assertEquals(1, r0.wrong); assertEquals(0, c.big.installed)
        assertFalse(File(app.filesDir, "cvbig/${m.file}.part").exists())

        // The three real files plus a file that is not a model: three installed, one refused.
        val junk = File(app.cacheDir, "notes.txt").apply { writeText("not a model") }
        var seen = 0
        val r = c.big.import(files.map { Uri.fromFile(it) } + Uri.fromFile(junk)) { n, of -> seen = n; assertEquals(files.size + 1, of) }
        junk.delete()
        assertEquals(files.size + 1, seen); assertEquals(spec.models.size, r.installed); assertEquals(1, r.wrong); assertEquals(0, r.noSpace)
        assertTrue(c.big.available); assertEquals(spec.models.size, c.big.installed)

        // Importing again changes nothing; the chooser alone decides which set analyses use (PhotoModels).
        assertEquals(spec.models.size, c.photo.import(files.map { Uri.fromFile(it) }).installed)
        val pm = c.photo; val tick = pm.changes.value; val before = pm.choice
        try {
            pm.choice = com.skinnova.app.ml.PhotoModels.Choice.FULL; assertSame(c.big, pm.active); assertTrue("screens are told about the choice", pm.changes.value > tick)
            pm.choice = com.skinnova.app.ml.PhotoModels.Choice.PAIR; assertTrue(c.pair.available); assertSame(c.pair, pm.active)
            pm.choice = com.skinnova.app.ml.PhotoModels.Choice.COMPACT; assertNull(pm.active)
            // removing Max keeps the two DINOv2 files the pair needs; Max chosen without MedSigLIP falls back to the pair
            pm.choice = com.skinnova.app.ml.PhotoModels.Choice.FULL; pm.remove(com.skinnova.app.ml.PhotoModels.Choice.FULL)
            assertFalse(c.big.available); assertTrue(c.pair.available); pm.choice = com.skinnova.app.ml.PhotoModels.Choice.FULL; assertSame(c.pair, pm.active)
        } finally { pm.choice = before }
        c.big.remove(); assertFalse(c.big.available)
    }
}
