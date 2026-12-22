package io.github.davidamacey.cropwright.space

import io.github.davidamacey.cropwright.backup.AssetRef
import io.github.davidamacey.cropwright.backup.BackupAccess
import io.github.davidamacey.cropwright.backup.MediaAccess
import io.github.davidamacey.cropwright.backup.photo
import io.github.davidamacey.cropwright.core.BackupInterface
import io.github.davidamacey.cropwright.core.CancelToken
import io.github.davidamacey.cropwright.core.DeletedAsset
import io.github.davidamacey.cropwright.core.DeletedPage
import io.github.davidamacey.cropwright.core.HeldAsset
import io.github.davidamacey.cropwright.core.HeldPage
import io.github.davidamacey.cropwright.core.PhoneException
import io.github.davidamacey.cropwright.support.DeviceSettingsValues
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

@OptIn(ExperimentalCoroutinesApi::class)
class DeleteSyncModelTest {
  private val core: BackupInterface = mockk(relaxed = true)
  private val token: CancelToken = mockk(relaxed = true)
  private var items = (1L..4L).map { photo(it) }
  private val refs get() = items.map { AssetRef.of(it) }
  private var deleter = RecordingDeleter()
  private var settings = DeviceSettingsValues()
  private var access = BackupAccess(MediaAccess.Full, originals = true)

  private fun TestScope.model(): DeleteSyncModel {
    val assets = FakeAssets(items)
    return DeleteSyncModel(
      core = core,
      phone = PhoneDeleter(core, assets, deleter, { token }, StandardTestDispatcher(testScheduler)),
      settings = { settings },
      setSwitch = { change -> settings = change(settings) },
      access = { access },
      newCancel = { token },
      clock = { 42L },
      scope = this,
      io = StandardTestDispatcher(testScheduler),
    )
  }

  private fun deletedHere(vararg index: Int) = index.map { DeletedAsset(refs[it], "id$it", 1L, true) }

  private fun deletedThere(vararg index: Int) = index.map { HeldAsset(refs[it], 2_000UL, 0L) }

  @Test
  fun withBothSwitchesOffNothingIsReadAndNothingIsOffered() =
    runTest {
      val model = model()

      model.refresh()
      advanceUntilIdle()

      assertTrue(
        model.state.value.deletedHere
          .isEmpty() &&
          model.state.value.deletedThere
            .isEmpty(),
      )
      verify(exactly = 0) { core.deletedOnPhone(any(), any()) }
      verify(exactly = 0) { core.deletedOnServer(any(), any()) }
    }

  @Test
  fun eachListIsReadOnlyWhileItsSwitchIsOn() =
    runTest {
      settings = DeviceSettingsValues(deleteSyncUp = true)
      every { core.deletedOnPhone(any(), any()) } returns DeletedPage(deletedHere(0), null)
      val model = model()

      model.refresh()
      advanceUntilIdle()

      assertEquals(1, model.state.value.deletedHere.size)
      verify(exactly = 0) { core.deletedOnServer(any(), any()) }
    }

  @Test
  fun switchingOnReadsEveryPageOfTheList() =
    runTest {
      every { core.deletedOnServer(null, any()) } returns HeldPage(deletedThere(0, 1), "next")
      every { core.deletedOnServer("next", any()) } returns HeldPage(deletedThere(2), null)
      val model = model()

      model.switchDown(true)
      advanceUntilIdle()

      assertEquals(3, model.state.value.deletedThere.size)
      assertEquals(6_000L, model.state.value.bytesThere)
      assertTrue(settings.deleteSyncDown)
    }

  @Test
  fun trashingMovesTheNamedPhotosAndOffersUndoWithTheServersIds() =
    runTest {
      settings = DeviceSettingsValues(deleteSyncUp = true)
      every { core.deletedOnPhone(any(), any()) } returns DeletedPage(deletedHere(0, 1), null)
      coEvery { core.trashDeleted(any(), any()) } returns listOf("img-a", "img-b")
      coEvery { core.restoreOnServer(any(), any()) } returns 2u
      val model = model()
      model.refresh()
      advanceUntilIdle()

      model.trashOnServer()
      advanceUntilIdle()

      coVerify { core.trashDeleted(listOf(refs[0], refs[1]), token) }
      assertEquals(
        listOf("img-a", "img-b"),
        model.state.value.done
          ?.undoIds,
      )
      assertTrue(
        model.state.value.deletedHere
          .isEmpty(),
      )

      model.undoTrash()
      advanceUntilIdle()

      coVerify { core.restoreOnServer(listOf("img-a", "img-b"), token) }
      assertTrue(
        model.state.value.done
          ?.undoIds
          ?.isEmpty() == true,
      )
    }

  @Test
  fun aServerThatChangedAnotherNumberOfPhotosShowsAFailureAndForgetsNothing() =
    runTest {
      settings = DeviceSettingsValues(deleteSyncUp = true)
      every { core.deletedOnPhone(any(), any()) } returns DeletedPage(deletedHere(0), null)
      coEvery { core.trashDeleted(any(), any()) } throws PhoneException.Failed("the server changed 2 photos, not 1")
      val model = model()
      model.refresh()
      advanceUntilIdle()

      model.trashOnServer()
      advanceUntilIdle()

      assertTrue(model.state.value.load is DeleteSyncLoad.Failed)
      assertEquals(null, model.state.value.done)
      verify(exactly = 0) { core.forget(any()) }
    }

  @Test
  fun keepingThemInTheLibraryForgetsThemWithoutTouchingTheServer() =
    runTest {
      settings = DeviceSettingsValues(deleteSyncUp = true)
      every { core.deletedOnPhone(any(), any()) } returns DeletedPage(deletedHere(0, 1), null)
      val model = model()
      model.refresh()
      advanceUntilIdle()

      model.keepInLibrary()
      advanceUntilIdle()

      verify { core.forget(listOf(refs[0], refs[1])) }
      coVerify(exactly = 0) { core.trashDeleted(any(), any()) }
    }

  @Test
  fun deletingHereTrashesOnlyTheListedPhotosAndTellsTheCore() =
    runTest {
      settings = DeviceSettingsValues(deleteSyncDown = true)
      every { core.deletedOnServer(any(), any()) } returns HeldPage(deletedThere(2, 3), null)
      val model = model()
      model.refresh()
      advanceUntilIdle()

      model.deleteHere()
      advanceUntilIdle()

      assertEquals(setOf(items[2], items[3]), deleter.calls.flatten().toSet())
      verify { core.phoneDeleted(listOf(refs[2], refs[3]), 42L) }
      assertTrue(
        model.state.value.deletedThere
          .isEmpty(),
      )
    }

  @Test
  fun deletingHereNeedsAccessToAllPhotosAndAsksNothingWithout() =
    runTest {
      settings = DeviceSettingsValues(deleteSyncDown = true)
      access = BackupAccess(MediaAccess.Partial, originals = true)
      every { core.deletedOnServer(any(), any()) } returns HeldPage(deletedThere(2), null)
      val model = model()
      model.refresh()
      advanceUntilIdle()

      model.deleteHere()
      advanceUntilIdle()

      assertTrue(model.state.value.needsAccess)
      assertTrue(deleter.calls.isEmpty())
      verify(exactly = 0) { core.phoneDeleted(any(), any()) }
    }

  @Test
  fun keepingThemOnThePhoneRequeuesThemAndChecksThemAtOnce() =
    runTest {
      settings = DeviceSettingsValues(deleteSyncDown = true)
      every { core.deletedOnServer(any(), any()) } returns HeldPage(deletedThere(2, 3), null)
      val model = model()
      model.refresh()
      advanceUntilIdle()

      model.backUpAgain()
      advanceUntilIdle()

      verify { core.backUpAgain(listOf(refs[2], refs[3])) }
      coVerify { core.check(token) }
      assertTrue(deleter.calls.isEmpty())
    }

  @Test
  fun aBatchThatFailsLeavesTheEarlierOnesToldToTheCoreAndOffTheList() =
    runTest {
      items = (1L..501L).map { photo(it) }
      settings = DeviceSettingsValues(deleteSyncDown = true)
      every { core.deletedOnServer(any(), any()) } returns HeldPage(deletedThere(*IntArray(501) { it }), null)
      var asked = 0
      deleter =
        RecordingDeleter { batch ->
          if (asked++ > 0) throw PhoneException.Failed("the media store failed")
          batch.map { AssetRef.of(it) }.toSet()
        }
      val model = model()
      model.refresh()
      advanceUntilIdle()

      model.deleteHere()
      advanceUntilIdle()

      verify { core.phoneDeleted(refs.take(500), 42L) }
      assertTrue(model.state.value.load is DeleteSyncLoad.Failed)
      assertEquals(
        listOf(refs[500]),
        model.state.value.deletedThere
          .map { it.localRef },
      )
    }
}
