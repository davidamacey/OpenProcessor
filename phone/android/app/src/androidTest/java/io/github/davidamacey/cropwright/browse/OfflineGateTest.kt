package io.github.davidamacey.cropwright.browse

import android.graphics.BitmapFactory
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import io.github.davidamacey.cropwright.core.CancelToken
import io.github.davidamacey.cropwright.core.Core
import io.github.davidamacey.cropwright.core.CoreConfig
import io.github.davidamacey.cropwright.core.PhoneException
import io.github.davidamacey.cropwright.core.PictureKind
import io.github.davidamacey.cropwright.core.StubScenario
import java.io.File
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import org.junit.runner.RunWith

/**
 * The offline rows of the phone gate (chapter 16 section 15, the Offline row, for Android): after a sync and the
 * opening of up to 100 photos, with the server gone, the timeline, the favourites and the albums read, the opened
 * previews open again, and a preview that was never opened fails with the core's offline sentence; and the picture
 * cache stays within its cap while 3,000 previews pass through it.
 *
 * With no arguments the test runs both halves in one process against the core's stub server (the second half with
 * the offline stub), which is the version `scripts/test.sh --device` runs. `scripts/gate_offline.sh` runs the live
 * version: `-e server <url> -e library <slug> -e key <device key> -e phase warm` while the gate stack is up, then
 * `-e phase offline` after it was stopped. Pending first Mac run (O4).
 */
@RunWith(AndroidJUnit4::class)
class OfflineGateTest {
  private val args = InstrumentationRegistry.getArguments()
  private val root = File(InstrumentationRegistry.getInstrumentation().targetContext.filesDir, "offline-gate")
  private val live = args.getString("server") != null
  private val phase = args.getString("phase") ?: "both"

  private fun open(offline: Boolean): Core {
    val data = File(root, "data").path
    val cache = File(root, "cache").path
    return if (live) {
      Core.open(
        CoreConfig(
          dataDir = data,
          cacheDir = cache,
          serverUrl = requireNotNull(args.getString("server")),
          library = requireNotNull(args.getString("library")) { "the live gate needs -e library" },
          deviceId = DEVICE,
          credential = args.getString("key"),
          cacheCapBytes = null,
          serverPin = null,
        ),
      )
    } else {
      Core.openStub(data, cache, DEVICE, if (offline) StubScenario.OFFLINE else StubScenario.FULL)
    }
  }

  /** Up to [limit] photo ids from the timeline, newest first. */
  private fun photoIds(
    core: Core,
    limit: Int,
  ): List<String> {
    val browse = core.browse()
    val ids = mutableListOf<String>()
    for (month in browse.months()) {
      var after: String? = null
      do {
        val page = browse.timelinePage(month.month, after, PAGE)
        ids += page.photos.map { it.imageId }
        after = page.next
      } while (after != null && ids.size < limit)
      if (ids.size >= limit) break
    }
    return ids.take(limit)
  }

  private fun previews(
    core: Core,
    ids: List<String>,
  ) = runBlocking { ids.map { core.cache().picture(it, PictureKind.PREVIEW, CancelToken()) } }

  private fun warm() {
    root.deleteRecursively()
    root.mkdirs()
    open(offline = false).use { core ->
      runBlocking { core.syncEngine().sync(CancelToken()) }
      val cache = core.cache()
      val everything = photoIds(core, PASSING)
      assertTrue("the library holds no photos to open", everything.isNotEmpty())
      cache.setCapBytes(CAP_BYTES)
      previews(core, everything)
      assertTrue(
        "the cache holds ${cache.usedBytes()} bytes of a cap of ${cache.capBytes()}",
        cache.usedBytes() <= cache.capBytes(),
      )
      val opened = everything.takeLast(minOf(OPENED, everything.size))
      assertEquals(opened.size, previews(core, opened).count { BitmapFactory.decodeFile(it) != null })
      File(root, "opened.txt").writeText(opened.joinToString("\n"))
    }
  }

  private fun offline() {
    open(offline = true).use { core ->
      val browse = core.browse()
      assertTrue("the timeline does not read offline", browse.months().isNotEmpty())
      assertTrue("the timeline holds no photos offline", photoIds(core, OPENED).isNotEmpty())
      browse.favouritesPage(null, PAGE)
      browse.albumsPage(null, PAGE)
      val opened = File(root, "opened.txt").readLines()
      assertTrue("no photo was opened before", opened.isNotEmpty())
      val files = previews(core, opened)
      assertEquals(
        "an opened preview did not open offline",
        opened.size,
        files.count {
          BitmapFactory.decodeFile(it) !=
            null
        },
      )
      val sentence =
        try {
          previews(core, listOf("never-opened-before"))
          fail("a preview that was never opened came without the server")
          ""
        } catch (offline: PhoneException.Offline) {
          offline.detail
        }
      assertNotNull(sentence)
      assertTrue("the offline sentence is empty", sentence.isNotBlank())
    }
  }

  @Test
  fun theOpenedPhotosAndTheListsOpenWithTheServerGone() {
    if (phase == "warm" || phase == "both") warm()
    if (phase == "offline" || phase == "both") offline()
  }

  private companion object {
    const val DEVICE = "offline-gate"
    const val PAGE = 500u
    const val OPENED = 100
    const val PASSING = 3_000
    const val CAP_BYTES = 256_000_000uL
  }
}
