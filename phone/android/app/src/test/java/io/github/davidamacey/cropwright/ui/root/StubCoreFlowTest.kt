package io.github.davidamacey.cropwright.ui.root

import io.github.davidamacey.cropwright.core.CancelToken
import io.github.davidamacey.cropwright.core.Core
import io.github.davidamacey.cropwright.core.CoreInterface
import io.github.davidamacey.cropwright.core.Directory
import io.github.davidamacey.cropwright.core.DirectoryInterface
import io.github.davidamacey.cropwright.core.StubScenario
import io.github.davidamacey.cropwright.support.DeviceFacts
import io.github.davidamacey.cropwright.support.DeviceSettings
import io.github.davidamacey.cropwright.support.SignInStarter
import io.github.davidamacey.cropwright.support.UiText
import java.io.File
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test

/**
 * The model against the real core (the Linux build, through JNA) and its stub server: the sentences are the ones
 * the core serves, and every call crosses the real FFI. Needs `scripts/build_core.sh --host` (test.sh runs it).
 */
class StubCoreFlowTest {
  private val scope = CoroutineScope(Dispatchers.Default + SupervisorJob())
  private lateinit var folder: File
  private val secrets = FakeSecrets()
  private val plain = FakePlain()

  @Before
  fun setUp() {
    folder =
      File.createTempFile("stubcore", "").apply {
        delete()
        mkdirs()
      }
  }

  @After
  fun tearDown() {
    scope.cancel()
    folder.deleteRecursively()
  }

  private fun model(
    status: StubScenario,
    libraries: StubScenario = status,
    core: StubScenario = StubScenario.FULL,
  ): AppModel {
    val directory =
      object : DirectoryInterface by Directory.openStub(StubScenario.FULL) {
        override suspend fun authStatus(cancel: CancelToken) = Directory.openStub(status).authStatus(cancel)

        override suspend fun listLibraries(cancel: CancelToken) = Directory.openStub(libraries).listLibraries(cancel)
      }
    val environment =
      AppEnvironment(
        secrets = secrets,
        cancelQueuedBackups = {},
        stored = plain,
        settings = DeviceSettings(InMemoryPreferences()),
        paths = FakePaths(folder),
        device = DeviceFacts("Pixel", "16", "0.1.0"),
        directory = { _, _, _ -> directory },
        openCore = { config ->
          Core.openStub(config.dataDir, config.cacheDir, config.deviceId, core) as CoreInterface
        },
        newCancel = { CancelToken() },
        signIn =
          SignInStarter { request ->
            "io.github.davidamacey.cropwright://connect?code=stub-code&state=${request.state}"
          },
      )
    return AppModel(environment, scope).also {
      it.start()
      it.setAddress("photos.example.org")
    }
  }

  private suspend fun AppModel.until(what: (AppState) -> Boolean): AppState =
    withTimeout(TIMEOUT_MS) { state.first { what(it) } }

  @Test
  fun theFullStubServerLeadsToTheTabs() =
    runBlocking {
      val model = model(StubScenario.FULL)
      model.checkServer()
      val offered = model.until { it.connect is ConnectState.Offered }.connect as ConnectState.Offered
      assertTrue(offered.lines.toString(), offered.lines.any { it.startsWith("Passkey: ") })

      model.signIn()
      val libraries = model.until { it.libraries is LibrariesState.Loaded }.libraries as LibrariesState.Loaded
      assertEquals(listOf("family-photos"), libraries.libraries.map { it.slug })
      assertTrue(secrets.held["device-key"]!!.isNotEmpty())

      model.choose(libraries.libraries.single())
      val ready = model.until { it.phase == Phase.Ready }
      assertEquals("Family photos", ready.libraryName)
    }

  @Test
  fun theRefusingStubServerIsShownWithItsServedSentence() =
    runBlocking {
      val model = model(StubScenario.REFUSING)
      model.checkServer()
      val failed = model.until { it.connect is ConnectState.Failed }.connect as ConnectState.Failed
      assertTrue((failed.sentence as UiText.Served).text.isNotBlank())
    }

  @Test
  fun theOfflineStubServerSaysSo() =
    runBlocking {
      val model = model(StubScenario.OFFLINE)
      model.checkServer()
      val failed = model.until { it.connect is ConnectState.Failed }.connect as ConnectState.Failed
      assertTrue((failed.sentence as UiText.Served).text.contains("offline", ignoreCase = true))
    }

  @Test
  fun aServerWithNoOwnerYetSaysWhatToRunOnIt() =
    runBlocking {
      val model = model(StubScenario.EMPTY)
      model.checkServer()
      val failed = model.until { it.connect is ConnectState.Failed }.connect as ConnectState.Failed
      assertTrue((failed.sentence as UiText.Served).text.contains("setup command"))
    }

  @Test
  fun aPersonWithNoLibraryIsToldToCreateOne() =
    runBlocking {
      val model = model(StubScenario.FULL, libraries = StubScenario.EMPTY)
      model.checkServer()
      model.until { it.connect is ConnectState.Offered }
      model.signIn()
      val libraries = model.until { it.libraries is LibrariesState.Loaded }.libraries as LibrariesState.Loaded
      assertTrue(libraries.libraries.isEmpty())
    }

  private companion object {
    const val TIMEOUT_MS = 60_000L
  }
}
