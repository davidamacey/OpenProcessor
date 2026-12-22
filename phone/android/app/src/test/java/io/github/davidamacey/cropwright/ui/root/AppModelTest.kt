package io.github.davidamacey.cropwright.ui.root

import io.github.davidamacey.cropwright.R
import io.github.davidamacey.cropwright.core.AuthMethod
import io.github.davidamacey.cropwright.core.PhoneException
import io.github.davidamacey.cropwright.core.SettingValue
import io.github.davidamacey.cropwright.support.Pkce
import io.github.davidamacey.cropwright.support.UiText
import io.mockk.coEvery
import io.mockk.every
import io.mockk.mockk
import io.mockk.verify
import java.io.File
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.UnconfinedTestDispatcher
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test

/** The base64 SHA-256 of a certificate key, as a scanned code carries it. */
private const val PIN = "BwcHBwcHBwcHBwcHBwcHBwcHBwcHBwcHBwcHBwcHBwc="

@OptIn(ExperimentalCoroutinesApi::class)
class AppModelTest {
  private lateinit var folder: File
  private lateinit var rig: ModelRig

  @Before
  fun setUp() {
    folder =
      File.createTempFile("model", "").apply {
        delete()
        mkdirs()
      }
  }

  @After
  fun tearDown() {
    folder.deleteRecursively()
  }

  private fun TestScope.model(configure: ModelRig.() -> Unit = {}): AppModel {
    rig = ModelRig(testScheduler, folder).apply(configure)
    return AppModel(rig.environment(), this).also {
      it.start()
      advanceUntilIdle()
    }
  }

  private fun TestScope.signedIn(model: AppModel) {
    model.setAddress("photos.example.org")
    model.checkServer()
    advanceUntilIdle()
    model.signIn()
    advanceUntilIdle()
  }

  @Test
  fun signInLibraryChoiceAndRegistrationReachTheTabs() =
    runTest {
      val model = model()
      model.setAddress("photos.example.org")
      model.checkServer()
      advanceUntilIdle()
      assertEquals(ConnectState.Offered(listOf("Password")), model.state.value.connect)

      model.signIn()
      advanceUntilIdle()
      assertEquals(Phase.ChooseLibrary, model.state.value.phase)
      assertEquals(LibrariesState.Loaded(listOf(FakeDirectory.FAMILY)), model.state.value.libraries)
      assertEquals("op_secret", rig.secrets.held["device-key"])

      model.choose(FakeDirectory.FAMILY)
      advanceUntilIdle()
      assertEquals(Phase.Ready, model.state.value.phase)
      assertEquals("family", rig.plain.held["library_slug"])
      assertEquals("Family photos", model.state.value.libraryName)
      assertEquals(1, rig.reports.size)
      assertEquals("Pixel", rig.reports.single().name)
    }

  @Test
  fun theCodeIsTradedWithTheVerifierThatMatchesTheChallengeTheBrowserGot() =
    runTest {
      val model = model()
      signedIn(model)
      val request = rig.requests.single()
      assertEquals(Pkce.challengeFor(rig.verifiers.single()), request.challenge)
      assertEquals("https://photos.example.org", request.server)
    }

  @Test
  fun badAddressIsRefusedBeforeAnyCall() =
    runTest {
      val model = model()
      model.setAddress("not an address")
      model.checkServer()
      advanceUntilIdle()
      assertEquals(ConnectState.Failed(UiText.Res(R.string.error_enter_address)), model.state.value.connect)
      assertTrue(rig.directoriesOpened.isEmpty())
    }

  @Test
  fun servedRefusalIsShownAsServed() =
    runTest {
      val model = model { directory.status = Result.failure(refused(403, "Served.")) }
      model.setAddress("photos.example.org")
      model.checkServer()
      advanceUntilIdle()
      assertEquals(ConnectState.Failed(UiText.Served("Served.")), model.state.value.connect)
    }

  @Test
  fun serverThatOffersNoSignInSaysWhy() =
    runTest {
      val model =
        model {
          directory.status =
            Result.success(FakeDirectory.offered(AuthMethod("Passkey", "passkey", false, "Needs HTTPS")))
        }
      model.setAddress("photos.example.org")
      model.checkServer()
      advanceUntilIdle()
      assertEquals(ConnectState.Failed(UiText.Served("Passkey: Needs HTTPS")), model.state.value.connect)
    }

  @Test
  fun serverNotSetUpSaysWhatToRunOnIt() =
    runTest {
      val model =
        model {
          directory.status =
            Result.success(
              io.github.davidamacey.cropwright.core
                .AuthStatus(true, "Run the setup command.", emptyList()),
            )
        }
      model.setAddress("photos.example.org")
      model.checkServer()
      advanceUntilIdle()
      assertEquals(ConnectState.Failed(UiText.Served("Run the setup command.")), model.state.value.connect)
    }

  @Test
  fun serverThatCannotBeReachedSaysSo() =
    runTest {
      val model = model { directory.status = Result.failure(PhoneException.Offline("No route to host.")) }
      model.setAddress("photos.example.org")
      model.checkServer()
      advanceUntilIdle()
      assertEquals(ConnectState.Failed(UiText.Served("No route to host.")), model.state.value.connect)
    }

  @Test
  fun libraryListThatFailsCanBeAskedAgain() =
    runTest {
      val model = model { directory.libraries = Result.failure(PhoneException.Offline("No route to host.")) }
      signedIn(model)
      assertEquals(LibrariesState.Failed(UiText.Served("No route to host.")), model.state.value.libraries)
      rig.directory.libraries = Result.success(listOf(FakeDirectory.FAMILY))
      model.loadLibraries()
      advanceUntilIdle()
      assertEquals(LibrariesState.Loaded(listOf(FakeDirectory.FAMILY)), model.state.value.libraries)
    }

  @Test
  fun redirectWithAnotherStateIsRefusedAndNothingIsStored() =
    runTest {
      val model = model { browser = { null } }
      model.setAddress("photos.example.org")
      model.checkServer()
      advanceUntilIdle()
      model.signIn()
      advanceUntilIdle()
      assertEquals(ConnectState.SigningIn, model.state.value.connect)

      model.onRedirect("io.github.davidamacey.cropwright://connect?code=c&state=another")
      advanceUntilIdle()
      assertEquals(ConnectState.Failed(UiText.Res(R.string.error_signin_mismatch)), model.state.value.connect)
      assertNull(rig.secrets.held["device-key"])
      assertTrue(rig.verifiers.isEmpty())
    }

  @Test
  fun redirectWithNoSignInUnderWayIsIgnored() =
    runTest {
      val model = model()
      model.onRedirect("io.github.davidamacey.cropwright://connect?code=c&state=s")
      advanceUntilIdle()
      assertEquals(Phase.Connect, model.state.value.phase)
      assertTrue(rig.verifiers.isEmpty())
    }

  @Test
  fun redirectThatArrivesAfterTheProcessWasKilledStillCompletesTheSignIn() =
    runTest {
      val first = model { browser = { null } }
      first.setAddress("photos.example.org")
      first.checkServer()
      advanceUntilIdle()
      first.signIn()
      advanceUntilIdle()

      // a new process: a new model over the same stores
      val second = AppModel(rig.environment(), this)
      second.start()
      second.onRedirect("io.github.davidamacey.cropwright://connect?code=c&state=${rig.requests.single().state}")
      advanceUntilIdle()
      assertEquals(Phase.ChooseLibrary, second.state.value.phase)
      assertEquals("op_secret", rig.secrets.held["device-key"])
    }

  @Test
  fun cancellingTheBrowserStepReturnsToTheReadyServer() =
    runTest {
      val model = model { browser = { null } }
      model.setAddress("photos.example.org")
      model.checkServer()
      advanceUntilIdle()
      model.signIn()
      advanceUntilIdle()
      model.cancelSignIn()
      advanceUntilIdle()
      assertEquals(ConnectState.Offered(listOf("Password")), model.state.value.connect)
      // the cancelled request's redirect finds nothing waiting for it
      model.onRedirect("io.github.davidamacey.cropwright://connect?code=c&state=${rig.requests.single().state}")
      advanceUntilIdle()
      assertTrue(rig.verifiers.isEmpty())
    }

  @Test
  fun scannedCodeNamesTheServerAndTheLibraryAndChoosesItWhenListed() =
    runTest {
      val model = model()
      model.useScanned("""{"server_url": "https://photos.example.org", "library": "family"}""")
      advanceUntilIdle()
      assertEquals("https://photos.example.org", model.state.value.address)
      assertEquals(ConnectState.Offered(listOf("Password")), model.state.value.connect)
      model.signIn()
      advanceUntilIdle()
      assertEquals(Phase.Ready, model.state.value.phase)
      assertEquals("family", rig.requests.single().library)
    }

  @Test
  fun scannedKeyIsUsedForTheStatusTheSignInAndTheOpenedCoresAndKeptForTheNextRun() =
    runTest {
      val model = model()
      model.useScanned("""{"server_url": "https://10.0.0.5:5185", "library": "family", "pin": "$PIN"}""")
      advanceUntilIdle()
      model.signIn()
      advanceUntilIdle()
      assertEquals(Phase.Ready, model.state.value.phase)
      assertEquals(listOf(PIN), rig.pinsUsed.distinct().filterNotNull())
      assertEquals(setOf(PIN), rig.opens.map { it.serverPin }.toSet())
      assertEquals(PIN, rig.plain.held["server_pin"])
    }

  @Test
  fun anAddressTypedByHandUsesTheSystemsTrust() =
    runTest {
      val model = model()
      model.useScanned("""{"server_url": "https://10.0.0.5:5185", "pin": "$PIN"}""")
      advanceUntilIdle()
      model.setAddress("https://photos.example.org")
      model.checkServer()
      advanceUntilIdle()
      assertEquals(null, rig.pinsUsed.last())
    }

  @Test
  fun aPhoneSignedInWithAKeyOpensItsCoreWithThatKey() =
    runTest {
      val model =
        model {
          signedInBefore(library = "family")
          plain.held["server_pin"] = PIN
        }
      assertEquals(Phase.Ready, model.state.value.phase)
      assertEquals(PIN, rig.opens.single().serverPin)
    }

  @Test
  fun scannedCodeThatIsNotAServersIsRefused() =
    runTest {
      val model = model()
      model.useScanned("hello")
      advanceUntilIdle()
      assertEquals(ConnectState.Failed(UiText.Res(R.string.error_not_server_code)), model.state.value.connect)
    }

  @Test
  fun registrationThatFailsShowsTheServedSentenceAndCanBeTriedAgain() =
    runTest {
      val model =
        model {
          coEvery { opened.serverConfig(any()) } throws refused(401, "The key was revoked.")
        }
      signedIn(model)
      model.choose(FakeDirectory.FAMILY)
      advanceUntilIdle()
      assertEquals(Phase.Registering, model.state.value.phase)
      assertEquals(RegistrationState.Failed(UiText.Served("The key was revoked.")), model.state.value.registration)

      coEvery { rig.opened.serverConfig(any()) } returns mockk(relaxed = true)
      model.register()
      advanceUntilIdle()
      assertEquals(Phase.Ready, model.state.value.phase)
    }

  @Test
  fun aPhoneSignedInBeforeResumesInTheTabs() =
    runTest {
      val model = model { signedInBefore(library = "family") }
      assertEquals(Phase.Ready, model.state.value.phase)
      assertEquals("Family photos", model.state.value.libraryName)
      assertEquals("family", rig.opens.single().library)
      assertEquals("op_secret", rig.opens.single().credential)
    }

  @Test
  fun aPhoneSignedInWithoutALibraryResumesAtTheLibraryChoice() =
    runTest {
      val model = model { signedInBefore() }
      assertEquals(Phase.ChooseLibrary, model.state.value.phase)
      assertEquals(LibrariesState.Loaded(listOf(FakeDirectory.FAMILY)), model.state.value.libraries)
    }

  @Test
  fun signOutForgetsTheDeviceAndTheKey() =
    runTest {
      val model = model()
      signedIn(model)
      model.choose(FakeDirectory.FAMILY)
      advanceUntilIdle()
      model.signOut()
      advanceUntilIdle()
      assertEquals(1, rig.directory.forgotten.size)
      assertEquals(
        "family",
        rig.directory.forgotten
          .single()
          .first,
      )
      assertEquals("sign-out ends the key", listOf(false), rig.directory.kept)
      assertEquals(Phase.Connect, model.state.value.phase)
      assertNull(rig.secrets.held["device-key"])
      assertNull(rig.plain.held["library_slug"])
    }

  @Test
  fun signOutAcceptsTheServerHavingForgottenTheDeviceAlready() =
    runTest {
      for (status in listOf(401, 404)) {
        val model = model()
        signedIn(model)
        model.choose(FakeDirectory.FAMILY)
        advanceUntilIdle()
        rig.directory.forget = Result.failure(refused(status, "gone"))
        model.signOut()
        advanceUntilIdle()
        assertEquals("status $status", Phase.Connect, model.state.value.phase)
      }
    }

  @Test
  fun signOutThatCannotReachTheServerKeepsTheDeviceUntilForced() =
    runTest {
      val model = model()
      signedIn(model)
      model.choose(FakeDirectory.FAMILY)
      advanceUntilIdle()
      rig.directory.forget = Result.failure(PhoneException.Offline("No route to host."))
      model.signOut()
      advanceUntilIdle()
      assertEquals(Phase.Ready, model.state.value.phase)
      assertEquals(UiText.Served("No route to host."), model.state.value.signOutIssue)
      assertEquals("op_secret", rig.secrets.held["device-key"])

      model.signOut(force = true)
      advanceUntilIdle()
      assertEquals(Phase.Connect, model.state.value.phase)
      assertNull(rig.secrets.held["device-key"])
      assertNull(model.state.value.signOutIssue)
    }

  @Test
  fun signingOutAtTheLibraryChoiceEndsTheKey() =
    runTest {
      val model = model { signedInBefore() }
      model.signOut()
      advanceUntilIdle()
      assertEquals("no library, so no device to forget", 0, rig.directory.forgotten.size)
      assertEquals(1, rig.directory.revokes)
      assertEquals(Phase.Connect, model.state.value.phase)
      assertNull(rig.secrets.held["device-key"])
    }

  @Test
  fun signingOutAfterLeavingALibraryEndsTheKeptKey() =
    runTest {
      val model = model()
      signedIn(model)
      model.choose(FakeDirectory.FAMILY)
      advanceUntilIdle()
      model.changeLibrary()
      advanceUntilIdle()
      assertEquals("leaving keeps the key", false, rig.directory.keyEnded)
      model.signOut()
      advanceUntilIdle()
      assertEquals(true, rig.directory.keyEnded)
      assertEquals(Phase.Connect, model.state.value.phase)
    }

  @Test
  fun signingOutWithNoDeviceRowStillEndsTheKey() =
    runTest {
      val model = model()
      signedIn(model)
      model.choose(FakeDirectory.FAMILY)
      advanceUntilIdle()
      rig.directory.forget = Result.failure(refused(404, "No such device."))
      model.signOut()
      advanceUntilIdle()
      assertEquals(1, rig.directory.revokes)
      assertEquals(Phase.Connect, model.state.value.phase)
    }

  @Test
  fun signingOutOfALibraryThatRefusesTheForgetStillEndsTheKey() =
    runTest {
      for (status in listOf(403, 409)) {
        val model = model()
        signedIn(model)
        model.choose(FakeDirectory.FAMILY)
        advanceUntilIdle()
        rig.directory.forget = Result.failure(refused(status, "This library is archived."))
        model.signOut()
        advanceUntilIdle()
        assertEquals("status $status", 1, rig.directory.revokes)
        assertEquals("status $status", Phase.Connect, model.state.value.phase)
      }
    }

  @Test
  fun signOutAtTheLibraryChoiceThatCannotEndTheKeyStaysAndSaysWhy() =
    runTest {
      val model = model { signedInBefore() }
      rig.directory.revoke = Result.failure(PhoneException.Offline("No route to host."))
      model.signOut()
      advanceUntilIdle()
      assertEquals(Phase.ChooseLibrary, model.state.value.phase)
      assertEquals(UiText.Served("No route to host."), model.state.value.signOutIssue)
      assertEquals("op_secret", rig.secrets.held["device-key"])

      rig.directory.revoke = Result.failure(refused(401, "The key is revoked."))
      model.signOut()
      advanceUntilIdle()
      assertEquals("a key that ended already is done", Phase.Connect, model.state.value.phase)
    }

  @Test
  fun changingTheLibraryKeepsTheKeyForgetsThisPhoneInTheOldLibraryAndClearsItsQueue() =
    runTest {
      val model = model()
      signedIn(model)
      model.choose(FakeDirectory.FAMILY)
      advanceUntilIdle()
      val old = File(folder, "app/data/family").also { it.mkdirs() }

      model.changeLibrary()
      advanceUntilIdle()

      val forgotten = rig.directory.forgotten.single()
      assertEquals("family", forgotten.first)
      assertEquals(listOf(true), rig.directory.kept)
      assertEquals("op_secret", rig.secrets.held["device-key"])
      assertEquals(Phase.ChooseLibrary, model.state.value.phase)
      assertNull(model.state.value.librarySlug)
      assertNull(rig.plain.held["library_slug"])
      assertFalse(old.exists())
      assertEquals(LibrariesState.Loaded(listOf(FakeDirectory.FAMILY)), model.state.value.libraries)
    }

  @Test
  fun aLibraryThatRefusesTheForgetCanStillBeLeft() =
    runTest {
      val model = model()
      signedIn(model)
      model.choose(FakeDirectory.FAMILY)
      advanceUntilIdle()
      val old = File(folder, "app/data/family").also { it.mkdirs() }
      rig.directory.forget = Result.failure(refused(409, "This library is archived."))

      model.changeLibrary()
      advanceUntilIdle()

      assertEquals(Phase.ChooseLibrary, model.state.value.phase)
      assertNull(model.state.value.librarySlug)
      assertNull(model.state.value.changeLibraryIssue)
      assertFalse(old.exists())
      assertEquals("the sign-in stays", "op_secret", rig.secrets.held["device-key"])
      assertEquals(0, rig.directory.revokes)
    }

  @Test
  fun changingTheLibraryEndsTheBackupRunsBeforeThisPhoneIsForgottenThere() =
    runTest {
      val model = model()
      signedIn(model)
      model.choose(FakeDirectory.FAMILY)
      advanceUntilIdle()
      val order = mutableListOf<String>()
      var startedWhileLeaving: String? = "not tried"
      val run =
        launch {
          rig.backups.run<Unit> {
            try {
              awaitCancellation()
            } finally {
              order += "run ended"
            }
          }
        }
      runCurrent()
      rig.directory.onForget = {
        order += "forgotten"
        startedWhileLeaving = rig.backups.run { "ran" }
      }

      model.changeLibrary()
      advanceUntilIdle()

      try {
        assertEquals(listOf("run ended", "forgotten"), order)
        assertNull(startedWhileLeaving)
      } finally {
        run.cancel()
      }
    }

  @Test
  fun signingOutEndsTheBackupRunsBeforeThisPhoneIsForgotten() =
    runTest {
      val model = model()
      signedIn(model)
      model.choose(FakeDirectory.FAMILY)
      advanceUntilIdle()
      val order = mutableListOf<String>()
      var startedWhileLeaving: String? = "not tried"
      val run =
        launch {
          rig.backups.run<Unit> {
            try {
              awaitCancellation()
            } finally {
              order += "run ended"
            }
          }
        }
      runCurrent()
      rig.directory.onForget = {
        order += "forgotten"
        startedWhileLeaving = rig.backups.run { "ran" }
      }

      model.signOut()
      advanceUntilIdle()

      try {
        assertEquals(listOf("run ended", "forgotten"), order)
        assertNull(startedWhileLeaving)
      } finally {
        run.cancel()
      }
    }

  @Test
  fun signingOutAnywayEndsTheBackupRunsWhileTheKeyIsStillHeld() =
    runTest {
      val model = model()
      signedIn(model)
      model.choose(FakeDirectory.FAMILY)
      advanceUntilIdle()
      var keyWhenTheRunEnded: String? = "the run did not end"
      val run =
        launch {
          rig.backups.run<Unit> {
            try {
              awaitCancellation()
            } finally {
              keyWhenTheRunEnded = rig.secrets.held["device-key"]
            }
          }
        }
      runCurrent()

      model.signOut(force = true)
      advanceUntilIdle()

      try {
        assertEquals("op_secret", keyWhenTheRunEnded)
        assertNull(rig.secrets.held["device-key"])
      } finally {
        run.cancel()
      }
    }

  @Test
  fun changingTheLibraryEndsAQueuedBackupBeforeAnotherCanStart() =
    runTest {
      val model = model()
      signedIn(model)
      model.choose(FakeDirectory.FAMILY)
      advanceUntilIdle()
      val order = mutableListOf<String>()
      rig.directory.onForget = { order += "forgotten" }
      rig.onQueuedBackupsCancelled = { order += "queued backup ended" }

      model.changeLibrary()
      advanceUntilIdle()

      assertEquals(listOf("forgotten", "queued backup ended"), order)
    }

  @Test
  fun changingTheLibraryRemovesTheUploadCopiesKeptForIt() =
    runTest {
      val model = model()
      signedIn(model)
      model.choose(FakeDirectory.FAMILY)
      advanceUntilIdle()
      val copy = File(folder, "app/cache/family/exports/ref-image")
      copy.parentFile?.mkdirs()
      copy.writeText("bytes")

      model.changeLibrary()
      advanceUntilIdle()

      assertFalse(copy.exists())
    }

  @Test
  fun aChangeOfLibraryThatDidNotHappenKeepsTheQueuedBackup() =
    runTest {
      val model = model()
      signedIn(model)
      model.choose(FakeDirectory.FAMILY)
      advanceUntilIdle()
      var cancelled = 0
      rig.onQueuedBackupsCancelled = { cancelled++ }
      rig.directory.forget = Result.failure(PhoneException.Offline("No route to host."))

      model.changeLibrary()
      advanceUntilIdle()

      assertEquals(0, cancelled)
    }

  @Test
  fun changingTheLibraryWithTheServerOutOfReachChangesNothingAndSaysWhy() =
    runTest {
      val model = model()
      signedIn(model)
      model.choose(FakeDirectory.FAMILY)
      advanceUntilIdle()
      rig.directory.forget = Result.failure(PhoneException.Offline("No route to host."))

      model.changeLibrary()
      advanceUntilIdle()

      assertEquals(Phase.Ready, model.state.value.phase)
      assertEquals("family", model.state.value.librarySlug)
      assertEquals(UiText.Served("No route to host."), model.state.value.changeLibraryIssue)
      assertEquals("backup runs again after a change that did not happen", "ran", rig.backups.run { "ran" })
    }

  @Test
  fun changingTheCacheSizeResizesTheCoresCache() =
    runTest {
      val model = model { signedInBefore(library = "family") }
      model.changeSettings { it.copy(cacheGb = 5) }
      advanceUntilIdle()
      verify { rig.cache.setCapBytes(5_000_000_000UL) }
      assertNull(model.state.value.cacheIssue)
    }

  @Test
  fun aSwitchThatIsNotTheCacheSizeLeavesTheCacheAlone() =
    runTest {
      val model = model { signedInBefore(library = "family") }
      model.changeSettings { it.copy(wifiOnly = false) }
      advanceUntilIdle()
      verify(exactly = 0) { rig.cache.setCapBytes(any()) }
      assertEquals(false, rig.settings.current().wifiOnly)
    }

  @Test
  fun aCacheThatCannotBeResizedSaysWhy() =
    runTest {
      val model =
        model {
          signedInBefore(library = "family")
          every { cache.setCapBytes(any()) } throws PhoneException.Failed("The cache folder is not writable.")
        }
      model.changeSettings { it.copy(cacheGb = 10) }
      advanceUntilIdle()
      assertEquals(UiText.Served("The cache folder is not writable."), model.state.value.cacheIssue)
      model.changeSettings { it.copy(cacheGb = 1) }
      advanceUntilIdle()
    }

  @Test
  fun theSwitchesAreReportedWithTheRegistration() =
    runTest {
      val model = model()
      model.changeSettings { it.copy(wifiOnly = false, cacheGb = 5) }
      advanceUntilIdle()
      signedIn(model)
      model.choose(FakeDirectory.FAMILY)
      advanceUntilIdle()
      val reported = rig.reports.single().settings
      assertEquals(SettingValue.Flag(false), reported["wifi_only"])
      assertEquals(SettingValue.Number(5), reported["cache_gb"])
    }

  @Test
  fun signingOutReturnsTheSwitchesToTheirDefaults() =
    runTest {
      val model = model { signedInBefore(library = "family") }
      model.changeSettings { it.copy(wifiOnly = false) }
      advanceUntilIdle()
      model.signOut(force = true)
      advanceUntilIdle()
      assertEquals(true, rig.settings.current().wifiOnly)
    }

  @Test
  fun aLibraryPickedWhileSigningOutIsNotRegistered() =
    runTest {
      val model = model { signedInBefore() }
      val ending = CompletableDeferred<Unit>()
      rig.directory.onRevoke = { ending.await() }
      model.signOut()
      advanceUntilIdle()

      // The list is still on screen while the server answers the sign-out.
      model.choose(FakeDirectory.FAMILY)
      advanceUntilIdle()
      val reportedWhileLeaving = rig.reports.size
      ending.complete(Unit)
      advanceUntilIdle()

      assertEquals(0, reportedWhileLeaving)
      assertEquals(Phase.Connect, model.state.value.phase)
      assertNull(rig.plain.held["library_slug"])
    }

  @Test
  fun aSignOutIsShownAsUnderWayUntilTheServerAnswers() =
    runTest {
      val model = model { signedInBefore() }
      val ending = CompletableDeferred<Unit>()
      rig.directory.onRevoke = { ending.await() }
      rig.directory.revoke = Result.failure(PhoneException.Offline("unreachable"))

      model.signOut()
      advanceUntilIdle()
      assertTrue(model.state.value.signingOut)

      ending.complete(Unit)
      advanceUntilIdle()
      assertFalse(model.state.value.signingOut)
      assertNotNull(model.state.value.signOutIssue)
    }

  @Test
  fun aTapOnALibraryWhileSigningOutNeverShowsRegistering() =
    runTest {
      val model = model { signedInBefore() }
      val ending = CompletableDeferred<Unit>()
      rig.directory.onRevoke = { ending.await() }
      model.signOut()
      advanceUntilIdle()
      val seen = mutableListOf<Phase>()
      val watching = launch(UnconfinedTestDispatcher(testScheduler)) { model.state.collect { seen += it.phase } }

      model.choose(FakeDirectory.FAMILY)
      advanceUntilIdle()
      ending.complete(Unit)
      advanceUntilIdle()
      watching.cancel()

      assertFalse("$seen", Phase.Registering in seen)
    }

  @Test
  fun aSignOutThatFailsAfterALibraryWasPickedShowsTheListAndSaysWhy() =
    runTest {
      val model = model { signedInBefore() }
      val ending = CompletableDeferred<Unit>()
      rig.directory.onRevoke = { ending.await() }
      rig.directory.revoke = Result.failure(PhoneException.Offline("unreachable"))
      model.signOut()
      advanceUntilIdle()
      model.choose(FakeDirectory.FAMILY)
      advanceUntilIdle()

      ending.complete(Unit)
      advanceUntilIdle()

      assertEquals(Phase.ChooseLibrary, model.state.value.phase)
      assertNotNull(model.state.value.signOutIssue)
    }
}
