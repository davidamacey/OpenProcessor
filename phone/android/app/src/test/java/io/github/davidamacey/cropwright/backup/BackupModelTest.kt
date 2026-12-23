package io.github.davidamacey.cropwright.backup

import androidx.datastore.preferences.core.PreferenceDataStoreFactory
import io.github.davidamacey.cropwright.R
import io.github.davidamacey.cropwright.core.BackupFailure
import io.github.davidamacey.cropwright.core.BackupInterface
import io.github.davidamacey.cropwright.core.BackupStatus
import io.github.davidamacey.cropwright.core.FailurePage
import io.github.davidamacey.cropwright.core.FailureStage
import io.github.davidamacey.cropwright.core.PhoneException
import io.github.davidamacey.cropwright.core.ResourceKind
import io.github.davidamacey.cropwright.core.WaitingItem
import io.github.davidamacey.cropwright.core.WaitingPage
import io.github.davidamacey.cropwright.core.WaitingTotals
import io.github.davidamacey.cropwright.support.DeviceSettingsValues
import io.github.davidamacey.cropwright.support.UiText
import io.mockk.every
import io.mockk.mockk
import io.mockk.verify
import java.io.File
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

@OptIn(ExperimentalCoroutinesApi::class)
class BackupModelTest {
  @get:Rule val tmp = TemporaryFolder()

  private var storeScope: CoroutineScope? = null
  private val core: BackupInterface = mockk(relaxed = true)
  private val library = FakeLibrary()
  private val running = MutableStateFlow(false)
  private var access = BackupAccess(MediaAccess.Full, originals = true)
  private var accepted = true
  private var started = 0
  private var resolved = emptyMap<String, MediaItem>()
  private val pause = FakePause()
  private val network =
    MutableStateFlow<NetworkFacts?>(
      NetworkFacts(validated = true, metered = false, roaming = false),
    )
  private var settings = DeviceSettingsValues()
  private val ended = MutableStateFlow(0L)

  @After
  fun tearDown() {
    storeScope?.cancel()
  }

  private fun failure(
    code: String,
    sentence: String? = null,
    stage: FailureStage = FailureStage.UPLOAD,
  ) = BackupFailure("ref-$code", ResourceKind.PHOTO, stage, code, sentence, 2u, 1_700_000_100L)

  private fun status(
    backedUp: ULong = 10UL,
    onServer: ULong = 0UL,
    waiting: ULong = 2UL,
    failed: ULong = 0UL,
  ) {
    every { core.status() } returns BackupStatus(backedUp, onServer, waiting, failed)
    every { core.waitingTotals() } returns WaitingTotals(waiting, waiting * 1_000UL, 0UL)
  }

  // The preferences file is read and written on the test's scheduler too, so the test can drive all of the work.
  private fun model(scope: TestScope) =
    BackupModel(
      core = core,
      folders =
        BackupFolders(
          PreferenceDataStoreFactory.create(
            scope =
              CoroutineScope(StandardTestDispatcher(scope.testScheduler) + SupervisorJob()).also { storeScope = it },
          ) { File(tmp.root, "backup.preferences_pb") },
        ),
      library = library,
      runLog = RunLog(File(tmp.root, "run_log.json")),
      access = { access },
      running = running,
      ended = ended,
      start = {
        started++
        accepted
      },
      resolve = { resolved },
      pause = pause,
      networkChanges = network,
      settings = { settings },
      scope = scope.backgroundScope,
      io = StandardTestDispatcher(scope.testScheduler),
    )

  @Test
  fun theCountsAreTheCoresAndAreShownAfterARefresh() =
    runTest {
      status(backedUp = 1284UL, waiting = 12UL, failed = 3UL)
      every { core.failures(any(), any()) } returns FailurePage(emptyList(), null)
      val model = model(this)

      model.refresh()
      runCurrent()

      val state = model.state.value
      assertEquals(1284L, state.backedUp)
      assertEquals(12L, state.waiting)
      assertEquals(3L, state.failed)
    }

  @Test
  fun theCountsAreReadAgainWhenALookAtWhatTheServerWasWorkingOnEnded() =
    runTest {
      status(backedUp = 0UL, onServer = 46UL, waiting = 0UL)
      every { core.failures(any(), any()) } returns FailurePage(emptyList(), null)
      val model = model(this)
      model.refresh()
      runCurrent()
      assertEquals(46L, model.state.value.onServer)

      status(backedUp = 46UL, waiting = 0UL)
      ended.value++
      runCurrent()

      assertEquals(46L to 0L, model.state.value.backedUp to model.state.value.onServer)
    }

  @Test
  fun aFailureShowsTheServedSentenceOrTheAppsWordsForItsCode() =
    runTest {
      status(failed = 3UL)
      every { core.failures(any(), any()) } returns
        FailurePage(
          listOf(
            failure("quota_exceeded", "The library is full."),
            failure("no_space", stage = FailureStage.EXPORT),
            failure("offline"),
          ),
          null,
        )
      val model = model(this)

      model.refresh()
      runCurrent()

      assertEquals(
        listOf<UiText>(
          UiText.Served("The library is full."),
          UiText.Res(R.string.backup_failure_no_space),
          UiText.Res(R.string.backup_failure_offline),
        ),
        model.state.value.failures
          .map { it.sentence },
      )
    }

  @Test
  fun aCoreThatCannotBeReadIsShownWithItsOwnSentence() =
    runTest {
      every { core.status() } throws PhoneException.Failed("the store is locked")
      val model = model(this)

      model.refresh()
      runCurrent()

      assertEquals(UiText.Served("the store is locked"), model.state.value.issue)
    }

  @Test
  fun theAccessIsAskedOfTheSystemOnEveryRefreshNeverKept() =
    runTest {
      status()
      every { core.failures(any(), any()) } returns FailurePage(emptyList(), null)
      val model = model(this)
      model.refresh()
      runCurrent()
      assertEquals(MediaAccess.Full, model.state.value.access.media)

      access = BackupAccess(MediaAccess.Partial, originals = true)
      model.refresh()
      runCurrent()

      assertEquals(MediaAccess.Partial, model.state.value.access.media)
    }

  @Test
  fun whenARunEndsTheCountsAreReadAgain() =
    runTest {
      status(waiting = 50UL)
      every { core.failures(any(), any()) } returns FailurePage(emptyList(), null)
      val model = model(this)
      running.value = true
      runCurrent()
      assertTrue(model.state.value.running)

      status(waiting = 0UL)
      running.value = false
      runCurrent()

      assertFalse(model.state.value.running)
      assertEquals(0L, model.state.value.waiting)
    }

  @Test
  fun theFoldersOfEveryVolumeAreOfferedWithTheirCounts() =
    runTest {
      library.volumes["external_primary"] =
        FakeLibrary.Volume(
          "v1",
          5,
          mutableListOf(
            FakeRow(photo(1), 1),
            FakeRow(photo(2), 2),
            FakeRow(video(3), 3),
            FakeRow(photo(4, folder = "Pictures/Screenshots/"), 4),
          ),
        )

      val choices = model(this).folderChoices()

      assertEquals(
        listOf(FolderChoice("DCIM/Camera/", 3), FolderChoice("Pictures/Screenshots/", 1)),
        choices,
      )
    }

  private fun cameraAndScreenshots(vararg extra: FakeRow) {
    library.volumes["external_primary"] =
      FakeLibrary.Volume(
        "v1",
        5,
        mutableListOf(
          FakeRow(photo(1), 1),
          FakeRow(video(3), 3),
          FakeRow(photo(4, folder = "Pictures/Screenshots/"), 4),
          *extra,
        ),
      )
  }

  @Test
  fun aNewChoiceOfFoldersAsksWithItsCountAndSizeAndChangesNothing() =
    runTest {
      status()
      every { core.failures(any(), any()) } returns FailurePage(emptyList(), null)
      cameraAndScreenshots()
      val model = model(this)

      model.reviewFolders(setOf("DCIM/Camera/"))
      runCurrent()

      assertEquals(
        ScopeReview(setOf("DCIM/Camera/"), Measure(2, photo(1).size + video(3).size), wifiOnly = true),
        model.state.value.review,
      )
      assertEquals(FolderScope(), model.state.value.scope)
      assertEquals("nothing starts before Start backup", 0, started)
    }

  @Test
  fun anItemWithNoSizeIsCountedAndNotGuessed() =
    runTest {
      status()
      cameraAndScreenshots(FakeRow(photo(2).copy(size = 0), 2))
      val model = model(this)

      model.reviewFolders(setOf("DCIM/Camera/"))
      runCurrent()

      assertEquals(
        Measure(3, photo(1).size + video(3).size, unsized = 1),
        model.state.value.review
          ?.estimate,
      )
    }

  @Test
  fun startBackupKeepsTheReviewedChoiceAndStartsARun() =
    runTest {
      status()
      every { core.failures(any(), any()) } returns FailurePage(emptyList(), null)
      cameraAndScreenshots()
      val model = model(this)
      model.reviewFolders(setOf("DCIM/Camera/"))
      runCurrent()

      model.startReview()
      runCurrent()

      assertEquals(FolderScope(setOf("DCIM/Camera/")), model.state.value.scope)
      assertNull(model.state.value.review)
      assertEquals(1, started)
    }

  @Test
  fun cancelKeepsTheChoiceThatWasInForce() =
    runTest {
      status()
      every { core.failures(any(), any()) } returns FailurePage(emptyList(), null)
      cameraAndScreenshots()
      val model = model(this)
      model.reviewFolders(setOf("DCIM/Camera/"))

      model.cancelReview()
      runCurrent()
      model.startReview()
      model.refresh()
      runCurrent()

      assertNull(model.state.value.review)
      assertEquals(FolderScope(), model.state.value.scope)
      assertEquals(0, started)
    }

  @Test
  fun aChoiceConfirmedWhileBackupIsPausedIsKeptAndSendsNothing() =
    runTest {
      status()
      every { core.failures(any(), any()) } returns FailurePage(emptyList(), null)
      cameraAndScreenshots()
      pause.paused = true
      val model = model(this)
      model.reviewFolders(setOf("DCIM/Camera/"))
      runCurrent()

      model.startReview()
      runCurrent()

      assertEquals(FolderScope(setOf("DCIM/Camera/")), model.state.value.scope)
      assertEquals(0, started)
    }

  @Test
  fun theChosenFoldersAreKeptAndShown() =
    runTest {
      status()
      every { core.failures(any(), any()) } returns FailurePage(emptyList(), null)
      val model = model(this)

      model.reviewFolders(setOf("DCIM/Camera/"))
      runCurrent()
      model.startReview()
      runCurrent()

      assertEquals(FolderScope(setOf("DCIM/Camera/")), model.state.value.scope)
    }

  @Test
  fun aBackUpNowTheSystemDidNotTakeIsSaidInPlainWords() =
    runTest {
      status(backedUp = 0UL, waiting = 0UL)
      accepted = false
      val model = model(this)

      model.backUpNow()
      runCurrent()

      assertEquals(UiText.Res(R.string.backup_not_started), model.state.value.issue)
    }

  @Test
  fun aBackUpNowTheSystemTookLeavesNoIssue() =
    runTest {
      status(backedUp = 0UL, waiting = 0UL)
      val model = model(this)

      model.backUpNow()
      runCurrent()

      assertNull(model.state.value.issue)
    }

  private fun photos(count: Int) {
    library.volumes["external_primary"] =
      FakeLibrary.Volume("v1", 5, (1..count).map { FakeRow(photo(it.toLong()), it.toLong()) }.toMutableList())
  }

  @Test
  fun pausingStopsTheWorkPutsInFlightUploadsBackInTheQueueAndShowsPaused() =
    runTest {
      status()
      every { core.failures(any(), any()) } returns FailurePage(emptyList(), null)
      val model = model(this)

      model.pause()
      runCurrent()

      assertEquals(1, pause.pauses)
      verify { core.resetStaleUploads(emptyList()) }
      assertTrue(model.state.value.paused)
      assertEquals(BackupReason.Paused, model.state.value.reason)
    }

  @Test
  fun resumingStartsARunFromTheQueue() =
    runTest {
      status()
      every { core.failures(any(), any()) } returns FailurePage(emptyList(), null)
      pause.paused = true
      val model = model(this)

      model.resume()
      runCurrent()

      assertEquals(1, pause.resumes)
      assertEquals(1, started)
      assertFalse(model.state.value.paused)
    }

  @Test
  fun aPausedBackUpNowStartsNothing() =
    runTest {
      pause.paused = true
      val model = model(this)

      model.backUpNow()
      runCurrent()

      assertEquals(0, started)
    }

  @Test
  fun aSmallBackUpNowStartsAtOnce() =
    runTest {
      status(backedUp = 0UL, waiting = 0UL)
      photos(5)
      val model = model(this)

      model.backUpNow()
      runCurrent()

      assertEquals(1, started)
      assertNull(model.state.value.confirm)
    }

  @Test
  fun aLargeBackUpNowAsksFirstWithTheCountAndStartsOnlyWhenConfirmed() =
    runTest {
      status(backedUp = 0UL, waiting = 0UL)
      photos(150)
      val model = model(this)

      model.backUpNow()
      runCurrent()

      assertEquals(0, started)
      val confirm = model.state.value.confirm
      assertEquals(150, confirm?.count)
      assertEquals(150 * 2_000_000L + (1..150).sum(), confirm?.bytes)

      model.confirmBackUpNow()
      runCurrent()
      assertEquals(1, started)
      assertNull(model.state.value.confirm)
    }

  @Test
  fun decliningTheQuestionStartsNothing() =
    runTest {
      status(backedUp = 0UL, waiting = 0UL)
      photos(150)
      val model = model(this)
      model.backUpNow()
      runCurrent()

      model.dismissBackUpNow()
      runCurrent()

      assertEquals(0, started)
      assertNull(model.state.value.confirm)
    }

  @Test
  fun whatIsLeftAndItsSizeComeFromTheLocalQueueWithNoServer() =
    runTest {
      every { core.status() } returns BackupStatus(5UL, 0UL, 40UL, 1UL)
      every { core.waitingTotals() } returns WaitingTotals(40UL, 18_400_000_000UL, 3UL)
      every { core.failures(any(), any()) } returns FailurePage(emptyList(), null)
      val model = model(this)

      model.refresh()
      runCurrent()

      assertEquals(LeftToBackUp(count = 40, bytes = 18_400_000_000, unsized = 3), model.state.value.left)
    }

  @Test
  fun photosThatWereNotListedYetAreNotCalledBackedUp() =
    runTest {
      status(backedUp = 0UL, waiting = 0UL)
      every { core.failures(any(), any()) } returns FailurePage(emptyList(), null)
      val model = model(this)

      model.refresh()
      runCurrent()
      assertNull(model.state.value.left)

      status(backedUp = 7UL, waiting = 0UL)
      model.refresh()
      runCurrent()
      assertEquals(LeftToBackUp(count = 0, bytes = 0, unsized = 0), model.state.value.left)
    }

  @Test
  fun anEmptyQueueSaysBackedUpOnlyAfterTheFirstListing() {
    assertEquals(R.string.backup_left_nothing, emptyQueueWords(null, onServer = 0))
    assertEquals(R.string.backup_left_none, emptyQueueWords(LeftToBackUp(0, 0, 0), onServer = 0))
  }

  @Test
  fun anEmptyQueueIsNotCalledBackedUpWhileTheServerIsStillProcessing() {
    assertEquals(R.string.backup_left_processing, emptyQueueWords(LeftToBackUp(0, 0, 0), onServer = 3))
  }

  @Test
  fun theFilesLeftArePagedWithTheirDateSizeAndPhoto() =
    runTest {
      val item = photo(7)
      resolved = mapOf("ref-7" to item)
      every { core.waiting(null, any()) } returns
        WaitingPage(listOf(WaitingItem("ref-7", ResourceKind.PHOTO, 1_700_000_000_000L, 2_000UL)), "cursor")
      every { core.waiting("cursor", any()) } returns WaitingPage(emptyList(), null)
      val model = model(this)

      val first = model.leftPage(null)
      val second = model.leftPage(first.next)

      assertEquals("cursor", first.next)
      assertEquals(listOf(LeftRow("ref-7", ResourceKind.PHOTO, 1_700_000_000_000L, 2_000L, item)), first.rows)
      assertEquals(emptyList<LeftRow>(), second.rows)
      assertNull(second.next)
    }

  @Test
  fun photosTheServerHoldsAndIsStillProcessingAreCountedApartFromWaiting() =
    runTest {
      status(backedUp = 10UL, onServer = 4UL, waiting = 2UL)
      every { core.failures(any(), any()) } returns FailurePage(emptyList(), null)
      val model = model(this)

      model.refresh()
      runCurrent()

      assertEquals(4L, model.state.value.onServer)
      assertEquals(2L, model.state.value.waiting)
    }

  @Test
  fun theEstimateCountsWhatWaitsAndWhatIsNotListedYet() {
    assertEquals(
      200L,
      BackupEstimate.pending(assets = 300, backedUp = 90UL, onServer = 0UL, waiting = 40UL, failed = 10UL),
    )
    assertEquals(
      40L,
      BackupEstimate.pending(assets = 100, backedUp = 90UL, onServer = 0UL, waiting = 40UL, failed = 10UL),
    )
    // Photos the server holds and is still processing are listed: they are not asked about again.
    assertEquals(
      40L + 160L,
      BackupEstimate.pending(assets = 300, backedUp = 60UL, onServer = 30UL, waiting = 40UL, failed = 10UL),
    )
    assertTrue(BackupEstimate.needsConfirmation(BackupEstimate.CONFIRM_ABOVE.toLong()))
    assertFalse(BackupEstimate.needsConfirmation(BackupEstimate.CONFIRM_ABOVE - 1L))
  }

  @Test
  fun theReasonFollowsTheNetworkAndTheSwitchesAndWorksOffline() =
    runTest {
      status(waiting = 5UL)
      every { core.failures(any(), any()) } returns FailurePage(emptyList(), null)
      val model = model(this)
      model.refresh()
      runCurrent()
      assertEquals(BackupReason.WaitingForSystem, model.state.value.reason)

      network.value = NetworkFacts(validated = true, metered = true, roaming = false)
      runCurrent()
      assertEquals(BackupReason.WaitingForWifi, model.state.value.reason)

      network.value = null
      runCurrent()
      assertEquals(BackupReason.NoNetwork, model.state.value.reason)
    }
}

class FakePause : PauseControl {
  var paused = false
  var pauses = 0
  var resumes = 0

  override suspend fun isPaused() = paused

  override suspend fun pause() {
    paused = true
    pauses++
  }

  override suspend fun resume() {
    paused = false
    resumes++
  }
}
