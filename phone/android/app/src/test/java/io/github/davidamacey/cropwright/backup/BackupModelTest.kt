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
import io.github.davidamacey.cropwright.support.UiText
import io.mockk.every
import io.mockk.mockk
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
    waiting: ULong = 2UL,
    failed: ULong = 0UL,
  ) {
    every { core.status() } returns BackupStatus(backedUp, waiting, failed)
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
      start = { accepted },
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

  @Test
  fun theChosenFoldersAreKeptAndShown() =
    runTest {
      status()
      every { core.failures(any(), any()) } returns FailurePage(emptyList(), null)
      val model = model(this)

      model.chooseFolders(setOf("DCIM/Camera/"))
      runCurrent()

      assertEquals(FolderScope(setOf("DCIM/Camera/")), model.state.value.scope)
    }

  @Test
  fun aBackUpNowTheSystemDidNotTakeIsSaidInPlainWords() =
    runTest {
      accepted = false
      val model = model(this)

      model.backUpNow()
      runCurrent()

      assertEquals(UiText.Res(R.string.backup_not_started), model.state.value.issue)
    }

  @Test
  fun aBackUpNowTheSystemTookLeavesNoIssue() =
    runTest {
      val model = model(this)

      model.backUpNow()
      runCurrent()

      assertNull(model.state.value.issue)
    }
}
