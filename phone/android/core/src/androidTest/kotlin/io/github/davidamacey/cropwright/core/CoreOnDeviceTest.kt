package io.github.davidamacey.cropwright.core

import android.content.Context
import androidx.test.core.app.ApplicationProvider
import androidx.test.ext.junit.runners.AndroidJUnit4
import java.io.File
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith

/**
 * The library on a device or emulator (run through scripts/dev/mac_build.sh phone/android/scripts/test.sh
 * --device): it loads through JNA, the core opens against the stub server, and the calls the Android
 * app makes (sync, hints, titles) answer with the contract's examples.
 */
@RunWith(AndroidJUnit4::class)
class CoreOnDeviceTest {
  private val context: Context = ApplicationProvider.getApplicationContext()
  private lateinit var root: File

  @Before
  fun setUp() {
    root = File(context.cacheDir, "core-test").apply { deleteRecursively() }
    PlatformVerifier.install(context)
  }

  @After
  fun tearDown() {
    root.deleteRecursively()
  }

  private fun stubCore(): Core =
    Core.openStub(
      File(root, "data").path,
      File(root, "caches").path,
      "6f1c2d3e-4a5b-4c6d-8e7f-9a0b1c2d3e4f",
      StubScenario.FULL,
    )

  @Test
  fun theLibraryLoadsAndSyncsTheStubLibrary() =
    runBlocking {
      stubCore().use { core ->
        assertEquals(0UL, core.photoCount())
        val summary = core.syncEngine().sync(CancelToken())
        assertEquals("7330300", summary.horizon)
        assertEquals(1UL, core.photoCount())
      }
    }

  @Test
  fun installingTheVerifierTwiceChangesNothing() {
    // smoke: a second install of the verifier does not throw
    PlatformVerifier.install(context)
    PlatformVerifier.install(context)
  }

  @Test
  fun readingsAreQueuedValidatedAndSent() =
    runBlocking {
      stubCore().use { core ->
        val hints = core.hints()
        val reading =
          HintReading(
            "p1",
            HintKind.LABELS,
            "ML Kit, Android 16",
            HintPayload.Labels(listOf(LabelScore("beach", 0.9))),
          )
        assertEquals(1u, hints.enqueue(listOf(reading)))
        assertEquals(1UL, hints.pending())
        val flush = hints.flush(CancelToken())
        assertEquals(1u, flush.sent)
        assertEquals(0UL, flush.remaining)
        val bad = reading.copy(payload = HintPayload.Score("overallScore", 0.5))
        val refused = runCatching { hints.enqueue(listOf(bad)) }.exceptionOrNull()
        assertTrue(refused is PhoneException.Failed)
      }
    }

  @Test
  fun aTitleRequestComesBackWithItsFacts() =
    runBlocking {
      stubCore().use { core ->
        val requests = core.titles().requests(CancelToken())
        assertTrue(requests.isNotEmpty())
        assertTrue(
          requests
            .first()
            .facts.places
            .isNotEmpty(),
        )
      }
    }
}
