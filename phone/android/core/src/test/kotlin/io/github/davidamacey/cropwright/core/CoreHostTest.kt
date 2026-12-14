package io.github.davidamacey.cropwright.core

import java.io.File
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

/**
 * The generated bindings against the Linux build of the core (JVM unit test, no emulator):
 * `phone/android/scripts/build_core.sh --host` builds the library into core/generated/host, and
 * Gradle points JNA at it. `scripts/test.sh` builds it first; a run without it fails with the command to run.
 */
class CoreHostTest {
  @get:Rule val folder = TemporaryFolder()

  @Before
  fun hostLibraryIsBuilt() {
    val dir = System.getProperty("jna.library.path").orEmpty()
    // The library of this machine: .so on Linux, .dylib on the Mac build host.
    check(listOf("libop_phone_ffi.so", "libop_phone_ffi.dylib").any { File(dir, it).isFile }) {
      "no host core library in '$dir': run phone/android/scripts/build_core.sh --host --debug"
    }
  }

  private fun stubCore(scenario: StubScenario = StubScenario.FULL): Core =
    Core.openStub(
      folder.newFolder("data").path,
      folder.newFolder("caches").path,
      "6f1c2d3e-4a5b-4c6d-8e7f-9a0b1c2d3e4f",
      scenario,
    )

  @Test
  fun theBindingsCallTheCoreAndSyncTheStubLibrary() =
    runTest {
      stubCore().use { core ->
        assertEquals(0UL, core.photoCount())
        val summary = core.syncEngine().sync(CancelToken())
        assertEquals("7330300", summary.horizon)
        assertEquals(1UL, core.photoCount())
      }
    }

  @Test
  fun aRefusingServerIsAServedSentenceNotATransportError() =
    runTest {
      stubCore(StubScenario.REFUSING).use { core ->
        val error = runCatching { core.serverConfig(CancelToken()) }.exceptionOrNull()
        assertTrue("$error", error is PhoneException.Refused)
        assertTrue((error as PhoneException.Refused).detail.isNotEmpty())
      }
    }

  @Test
  fun theLibraryRecordHasItsKotlinName() {
    val library = ServerLibrary(slug = "family-photos", displayName = "Family photos")
    assertEquals("family-photos", library.slug)
  }

  @Test
  fun aReadingTheServerWouldRefuseIsRefusedInTheCore() {
    stubCore().use { core ->
      val bad =
        HintReading(
          "p1",
          HintKind.QUALITY,
          "Vision, iOS 26.1",
          HintPayload.Score("overallScore", 7.0),
        )
      val error = runCatching { core.hints().enqueue(listOf(bad)) }.exceptionOrNull()
      assertTrue("$error", error is PhoneException.Failed)
      assertEquals(0UL, core.hints().pending())
    }
  }
}
