package io.github.davidamacey.cropwright.space

import io.github.davidamacey.cropwright.backup.AssetRef
import io.github.davidamacey.cropwright.backup.BackupAccess
import io.github.davidamacey.cropwright.backup.MediaAccess
import io.github.davidamacey.cropwright.backup.photo
import io.github.davidamacey.cropwright.core.BackupInterface
import io.github.davidamacey.cropwright.core.CancelToken
import io.github.davidamacey.cropwright.core.DeletionVerdict
import io.github.davidamacey.cropwright.core.HeldAsset
import io.github.davidamacey.cropwright.core.HeldPage
import io.github.davidamacey.cropwright.core.PhoneException
import io.github.davidamacey.cropwright.support.DeviceSettingsValues
import io.github.davidamacey.cropwright.support.MemoryStore
import io.mockk.coEvery
import io.mockk.coVerify
import io.mockk.every
import io.mockk.mockk
import io.mockk.verify
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

private const val NOW = 1_800_000_000_000L
private const val DAY = 86_400_000L

@OptIn(ExperimentalCoroutinesApi::class)
class SpaceModelTest {
  private val core: BackupInterface = mockk(relaxed = true)
  private val token: CancelToken = mockk(relaxed = true)
  private val items = (1L..6L).map { photo(it) }
  private val refs = items.map { AssetRef.of(it) }
  private val deleter = RecordingDeleter()
  private var access = BackupAccess(MediaAccess.Full, originals = true)
  private var days = 30

  private fun held(vararg indexes: Int) = indexes.map { HeldAsset(refs[it], 1_000UL * (it + 1).toULong(), 0L) }

  private fun TestScope.model(
    keepRefs: Map<String, Set<String>> = emptyMap(),
    store: SpaceStore =
      SpaceStore(MemoryStore()),
  ): SpaceModel {
    val assets = FakeAssets(items, keepRefs)
    val dispatcher = StandardTestDispatcher(testScheduler)
    return SpaceModel(
      core = core,
      assets = assets,
      phone = PhoneDeleter(assets, deleter),
      store = store,
      settings = { DeviceSettingsValues(freeUpDays = days) },
      access = { access },
      newCancel = { token },
      clock = { NOW },
      scope = this,
      io = dispatcher,
    )
  }

  @Test
  fun onlyWhatTheServerProvedIsOfferedAndTheRestIsCountedNotProven() =
    runTest {
      every { core.freeUpCandidates(any(), any(), any()) } returns HeldPage(held(0, 1, 2, 3), null)
      coEvery { core.verifyForDeletion(any(), any()) } returns DeletionVerdict(held(0, 2), 2u, 1u)
      val model = model()

      model.check()
      advanceUntilIdle()

      val offer = (model.state.value.phase as SpacePhase.Ready).offer
      assertEquals(listOf(refs[0], refs[2]), offer.refs)
      assertEquals(2, offer.notProven)
      assertEquals(4_000L, offer.bytes)
    }

  @Test
  fun noneIsOfferedWhenTheServerRefusesAll() =
    runTest {
      every { core.freeUpCandidates(any(), any(), any()) } returns HeldPage(held(0), null)
      coEvery { core.verifyForDeletion(any(), any()) } returns DeletionVerdict(emptyList(), 1u, 0u)
      val model = model()

      model.check()
      advanceUntilIdle()

      assertEquals(SpacePhase.NothingToFree(1), model.state.value.phase)
    }

  @Test
  fun withTheSettingOnNeverNeitherTheCoreNorTheServerIsAsked() =
    runTest {
      days = 0
      every { core.freeUpCandidates(any(), any(), any()) } returns HeldPage(held(0), null)
      coEvery { core.verifyForDeletion(any(), any()) } returns DeletionVerdict(held(0), 0u, 0u)
      val model = model()

      model.check()
      advanceUntilIdle()

      verify(exactly = 0) { core.freeUpCandidates(any(), any(), any()) }
      coVerify(exactly = 0) { core.verifyForDeletion(any(), any()) }
      assertEquals(SpacePhase.Off, model.state.value.phase)
    }

  @Test
  fun theCutoffIsTheSettingsDaysBeforeNow() =
    runTest {
      every { core.freeUpCandidates(any(), any(), any()) } returns HeldPage(emptyList(), null)
      val model = model()

      model.check()
      advanceUntilIdle()

      verify { core.freeUpCandidates(NOW - 30 * DAY, null, 500u) }
    }

  @Test
  fun aPhotoInAKeepFolderIsNeverSentToTheProofNorOffered() =
    runTest {
      every { core.freeUpCandidates(any(), any(), any()) } returns HeldPage(held(0, 1, 2), null)
      val asked = mutableListOf<List<String>>()
      coEvery { core.verifyForDeletion(capture(asked), any()) } answers
        { DeletionVerdict(held(1, 2), 0u, 0u) }
      val store =
        SpaceStore(MemoryStore())
      store.chooseKept(setOf("DCIM/Camera/"))
      val model = model(keepRefs = mapOf("DCIM/Camera/" to setOf(refs[0])), store = store)

      model.check()
      advanceUntilIdle()

      assertEquals(listOf(listOf(refs[1], refs[2])), asked)
      val offer = (model.state.value.phase as SpacePhase.Ready).offer
      assertEquals(1, offer.keptByFolder)
      assertTrue(refs[0] !in offer.refs)
    }

  @Test
  fun everyPageOfTheCandidatesIsChecked() =
    runTest {
      every { core.freeUpCandidates(any(), null, any()) } returns HeldPage(held(0, 1), "page2")
      every { core.freeUpCandidates(any(), "page2", any()) } returns HeldPage(held(2), null)
      coEvery { core.verifyForDeletion(any(), any()) } answers
        { DeletionVerdict(firstArg<List<String>>().map { r -> HeldAsset(r, 10UL, 0L) }, 0u, 0u) }
      val model = model()

      model.check()
      advanceUntilIdle()

      assertEquals(3, (model.state.value.phase as SpacePhase.Ready).offer.refs.size)
    }

  @Test
  fun withOnlySelectedPhotosNothingIsAskedOfTheServerOrTheCore() =
    runTest {
      access = BackupAccess(MediaAccess.Partial, originals = true)
      val model = model()

      model.check()
      advanceUntilIdle()

      assertEquals(SpacePhase.NeedsAccess, model.state.value.phase)
      verify(exactly = 0) { core.freeUpCandidates(any(), any(), any()) }
    }

  @Test
  fun aFailedProofShowsTheServedSentenceAndOffersNothing() =
    runTest {
      every { core.freeUpCandidates(any(), any(), any()) } returns HeldPage(held(0), null)
      coEvery { core.verifyForDeletion(any(), any()) } throws PhoneException.Offline("no route")
      val model = model()

      model.check()
      advanceUntilIdle()

      assertTrue(model.state.value.phase is SpacePhase.Failed)
    }

  @Test
  fun deletingTrashesTheOfferInBatchesTellsTheCoreAndCountsTheBytes() =
    runTest {
      every { core.freeUpCandidates(any(), any(), any()) } returns HeldPage(held(0, 1, 2), null)
      coEvery { core.verifyForDeletion(any(), any()) } returns DeletionVerdict(held(0, 1, 2), 0u, 0u)
      val store =
        SpaceStore(MemoryStore())
      val model = model(store = store)
      model.check()
      advanceUntilIdle()

      model.deleteOffered()
      advanceUntilIdle()

      assertEquals(setOf(items[0], items[1], items[2]), deleter.calls.flatten().toSet())
      verify { core.forget(listOf(refs[0], refs[1], refs[2])) }
      assertEquals(SpacePhase.Done(3, 6_000L, declined = false), model.state.value.phase)
      assertEquals(FreedLog(3, 6_000L, NOW), store.freed())
    }

  @Test
  fun aNoToTheSystemQuestionDeletesAndForgetsNothing() =
    runTest {
      every { core.freeUpCandidates(any(), any(), any()) } returns HeldPage(held(0), null)
      coEvery { core.verifyForDeletion(any(), any()) } returns DeletionVerdict(held(0), 0u, 0u)
      val declining = RecordingDeleter { null }
      val assets = FakeAssets(items)
      val dispatcher = StandardTestDispatcher(testScheduler)
      val store =
        SpaceStore(MemoryStore())
      val model =
        SpaceModel(core, assets, PhoneDeleter(assets, declining), store, {
          DeviceSettingsValues()
        }, { access }, { token }, { NOW }, this, dispatcher)
      model.check()
      advanceUntilIdle()

      model.deleteOffered()
      advanceUntilIdle()

      assertEquals(SpacePhase.Done(0, 0L, declined = true), model.state.value.phase)
      verify(exactly = 0) { core.forget(any()) }
      assertEquals(FreedLog(), store.freed())
    }
}
