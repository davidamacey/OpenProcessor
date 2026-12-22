package io.github.davidamacey.cropwright.space

import io.github.davidamacey.cropwright.backup.AssetRef
import io.github.davidamacey.cropwright.backup.BackupAccess
import io.github.davidamacey.cropwright.backup.MediaAccess
import io.github.davidamacey.cropwright.backup.photo
import io.github.davidamacey.cropwright.backup.toLocalResource
import io.github.davidamacey.cropwright.core.BackupInterface
import io.github.davidamacey.cropwright.core.CancelToken
import io.github.davidamacey.cropwright.core.DeletionVerdict
import io.github.davidamacey.cropwright.core.HeldAsset
import io.github.davidamacey.cropwright.core.HeldPage
import io.github.davidamacey.cropwright.core.LocalResource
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
  private lateinit var assets: FakeAssets
  private var access = BackupAccess(MediaAccess.Full, originals = true)
  private var days = 30

  private fun held(vararg indexes: Int) = indexes.map { HeldAsset(refs[it], 1_000UL * (it + 1).toULong(), 0L) }

  private fun TestScope.model(
    keepRefs: Map<String, Set<String>> = emptyMap(),
    store: SpaceStore =
      SpaceStore(MemoryStore()),
  ): SpaceModel {
    assets = FakeAssets(items, keepRefs)
    val dispatcher = StandardTestDispatcher(testScheduler)
    return SpaceModel(
      core = core,
      assets = assets,
      phone = PhoneDeleter(core, assets, deleter, { token }, dispatcher),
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
      coEvery { core.verifyForDeletion(any(), any(), any()) } returns DeletionVerdict(held(0, 2), 2u, 1u)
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
      coEvery { core.verifyForDeletion(any(), any(), any()) } returns DeletionVerdict(emptyList(), 1u, 0u)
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
      coEvery { core.verifyForDeletion(any(), any(), any()) } returns DeletionVerdict(held(0), 0u, 0u)
      val model = model()

      model.check()
      advanceUntilIdle()

      verify(exactly = 0) { core.freeUpCandidates(any(), any(), any()) }
      coVerify(exactly = 0) { core.verifyForDeletion(any(), any(), any()) }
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
      coEvery { core.verifyForDeletion(capture(asked), any(), any()) } answers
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
      coEvery { core.verifyForDeletion(any(), any(), any()) } answers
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
      coEvery { core.verifyForDeletion(any(), any(), any()) } throws PhoneException.Offline("no route")
      val model = model()

      model.check()
      advanceUntilIdle()

      assertTrue(model.state.value.phase is SpacePhase.Failed)
    }

  @Test
  fun deletingTrashesTheOfferInBatchesTellsTheCoreAndCountsTheBytes() =
    runTest {
      every { core.freeUpCandidates(any(), any(), any()) } returns HeldPage(held(0, 1, 2), null)
      coEvery { core.verifyForDeletion(any(), any(), any()) } returns DeletionVerdict(held(0, 1, 2), 0u, 0u)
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
      coEvery { core.verifyForDeletion(any(), any(), any()) } returns DeletionVerdict(held(0), 0u, 0u)
      val declining = RecordingDeleter { null }
      val assets = FakeAssets(items)
      val dispatcher = StandardTestDispatcher(testScheduler)
      val store =
        SpaceStore(MemoryStore())
      val model =
        SpaceModel(core, assets, PhoneDeleter(core, assets, declining, { token }, dispatcher), store, {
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

  /** The server holds the photos as they were listed when they were made: an edited one is refused. */
  private fun provesUnedited() {
    every { core.freeUpCandidates(any(), any(), any()) } returns HeldPage(held(0, 1), null)
    val original = items.associate { AssetRef.of(it) to it.toLocalResource() }
    coEvery { core.verifyForDeletion(any(), any(), any()) } answers {
      val asked = firstArg<List<String>>()
      val now = secondArg<List<LocalResource>>().associateBy { it.localRef }
      val offered = asked.filter { now[it] == original[it] }
      DeletionVerdict(offered.map { HeldAsset(it, 10UL, 0L) }, (asked.size - offered.size).toUInt(), 0u)
    }
  }

  @Test
  fun aPhotoEditedAfterTheOfferStaysAndTheOthersGo() =
    runTest {
      provesUnedited()
      val model = model()
      model.check()
      advanceUntilIdle()
      assertEquals(2, (model.state.value.phase as SpacePhase.Ready).offer.refs.size)
      assets.edit(refs[1])

      model.deleteOffered()
      advanceUntilIdle()

      assertEquals(listOf(listOf(items[0])), deleter.calls)
      assertEquals(SpacePhase.Done(1, 10L, declined = false, notProven = 1), model.state.value.phase)
      verify(exactly = 0) { core.forget(match { refs[1] in it }) }
    }

  @Test
  fun whenEveryOfferedPhotoWasEditedTheSystemIsNotAsked() =
    runTest {
      provesUnedited()
      val model = model()
      model.check()
      advanceUntilIdle()
      refs.take(2).forEach(assets::edit)

      model.deleteOffered()
      advanceUntilIdle()

      assertTrue(deleter.calls.isEmpty())
      assertEquals(SpacePhase.NothingToFree(2), model.state.value.phase)
    }

  @Test
  fun comingBackToTheAppDropsTheOfferAndMakesItAgain() =
    runTest {
      provesUnedited()
      val model = model()
      model.resumed()
      assertEquals("nothing was offered yet", SpacePhase.Idle, model.state.value.phase)
      model.check()
      advanceUntilIdle()
      assets.edit(refs[1])

      model.resumed()
      assertEquals(SpacePhase.Idle, model.state.value.phase)
      advanceUntilIdle()

      assertEquals(listOf(refs[0]), (model.state.value.phase as SpacePhase.Ready).offer.refs)
    }

  @Test
  fun aPhotoThePersonDeletedSinceTheLastRunIsNeitherOfferedNorCounted() =
    runTest {
      provesUnedited()
      val model = model()
      assets.held.remove(refs[1])

      model.check()
      advanceUntilIdle()

      val offer = (model.state.value.phase as SpacePhase.Ready).offer
      assertEquals(listOf(refs[0]), offer.refs)
      assertEquals(0, offer.notProven)
    }

  @Test
  fun aBatchThatFailsLeavesTheEarlierOnesForgottenAndLogged() =
    runTest {
      val many = (1L..501L).map { photo(it) }
      val named = many.map { AssetRef.of(it) }
      every { core.freeUpCandidates(any(), any(), any()) } returns HeldPage(named.map { HeldAsset(it, 10UL, 0L) }, null)
      coEvery { core.verifyForDeletion(any(), any(), any()) } answers
        { DeletionVerdict(firstArg<List<String>>().map { HeldAsset(it, 10UL, 0L) }, 0u, 0u) }
      var asked = 0
      val failing =
        RecordingDeleter { batch ->
          if (asked++ > 0) throw PhoneException.Failed("the media store failed")
          batch.map { AssetRef.of(it) }.toSet()
        }
      val dispatcher = StandardTestDispatcher(testScheduler)
      val library = FakeAssets(many)
      val store = SpaceStore(MemoryStore())
      val model =
        SpaceModel(core, library, PhoneDeleter(core, library, failing, { token }, dispatcher), store, {
          DeviceSettingsValues()
        }, { access }, { token }, { NOW }, this, dispatcher)
      model.check()
      advanceUntilIdle()

      model.deleteOffered()
      advanceUntilIdle()

      assertTrue(model.state.value.phase is SpacePhase.Failed)
      verify { core.forget(named.take(500)) }
      assertEquals(FreedLog(500, 5_000L, NOW), store.freed())
    }
}
