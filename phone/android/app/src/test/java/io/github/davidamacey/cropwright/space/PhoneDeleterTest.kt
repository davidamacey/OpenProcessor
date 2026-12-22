package io.github.davidamacey.cropwright.space

import io.github.davidamacey.cropwright.backup.AssetRef
import io.github.davidamacey.cropwright.backup.photo
import io.github.davidamacey.cropwright.backup.toLocalResource
import io.github.davidamacey.cropwright.core.BackupInterface
import io.github.davidamacey.cropwright.core.DeletionVerdict
import io.github.davidamacey.cropwright.core.HeldAsset
import io.github.davidamacey.cropwright.core.LocalResource
import io.mockk.coEvery
import io.mockk.every
import io.mockk.mockk
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

@OptIn(ExperimentalCoroutinesApi::class)
class PhoneDeleterTest {
  private val items = (1L..1201L).map { photo(it) }
  private val refs = items.map { AssetRef.of(it) }
  private val core: BackupInterface = mockk(relaxed = true)
  private val batches = mutableListOf<PhoneDeletion>()

  private suspend fun TestScope.delete(
    assets: PhoneAssets,
    deleter: LibraryDeleter,
    refs: List<String>,
    proving: Boolean = false,
  ) = PhoneDeleter(core, assets, deleter, { mockk(relaxed = true) }, StandardTestDispatcher(testScheduler))
    .delete(refs, proving) { batches += it }

  /** The server proves every photo it is asked about. */
  private fun provesAll() {
    coEvery { core.verifyForDeletion(any(), any(), any()) } answers
      { DeletionVerdict(firstArg<List<String>>().map { HeldAsset(it, 10UL, 0L) }, 0u, 0u) }
  }

  @Test
  fun aCallNamesOnlyItemsOfTheBatchInBatchesOfFiveHundred() =
    runTest {
      val other = photo(9_999) // another asset of the library, not asked for
      val deleter = RecordingDeleter()
      val result = delete(FakeAssets(items + other), deleter, refs)

      assertEquals(listOf(500, 500, 201), deleter.calls.map { it.size })
      assertEquals(items.toSet(), deleter.calls.flatten().toSet())
      assertTrue(other !in deleter.calls.flatten())
      assertEquals(refs.toSet(), result.deleted.toSet())
    }

  @Test
  fun anAssetThatIsNoLongerOnThePhoneIsNeverAskedAboutAndIsReportedMissing() =
    runTest {
      val gone = photo(77)
      val deleter = RecordingDeleter()
      val result = delete(FakeAssets(items.take(3)), deleter, refs.take(3) + AssetRef.of(gone))

      assertEquals(listOf(AssetRef.of(gone)), result.missing)
      assertEquals(3, deleter.calls.single().size)
    }

  @Test
  fun anAssetTheSystemLeftInPlaceIsKeptNotDeleted() =
    runTest {
      val first = AssetRef.of(items[0])
      val deleter = RecordingDeleter { batch -> batch.map { AssetRef.of(it) }.toSet() - first }
      val result = delete(FakeAssets(items.take(3)), deleter, refs.take(3))

      assertEquals(listOf(first), result.kept)
      assertEquals(2, result.deleted.size)
    }

  @Test
  fun saysNoToTheSystemQuestionStopsTheLaterBatches() =
    runTest {
      var asked = 0
      val deleter = RecordingDeleter { batch -> if (asked++ == 0) batch.map { AssetRef.of(it) }.toSet() else null }
      val result = delete(FakeAssets(items), deleter, refs)

      assertEquals(2, deleter.calls.size)
      assertTrue(result.declined)
      assertEquals(500, result.deleted.size)
      assertEquals(701, result.kept.size)
    }

  @Test
  fun aBatchIsRecordedBeforeTheNextIsAskedForSoAFailureLosesNothing() =
    runTest {
      var asked = 0
      val deleter =
        RecordingDeleter { batch ->
          check(asked++ == 0) { "the media store failed" }
          batch.map { AssetRef.of(it) }.toSet()
        }

      val failure = runCatching { delete(FakeAssets(items), deleter, refs) }

      assertTrue(failure.isFailure)
      assertEquals(refs.take(500), batches.flatMap { it.deleted })
    }

  @Test
  fun theCoreKeepsTheBatchTheSystemIsAskedForAndLetsItGoAtTheEnd() =
    runTest {
      var kept = emptyList<String>()
      every { core.setFreeing(any()) } answers { kept = firstArg() }
      val keptAtEachCall = mutableListOf<List<String>>()
      val deleter =
        RecordingDeleter { batch ->
          keptAtEachCall += kept
          batch.map { AssetRef.of(it) }.toSet()
        }

      delete(FakeAssets(items), deleter, refs)

      assertEquals(listOf(refs.subList(0, 500), refs.subList(500, 1000), refs.subList(1000, 1201)), keptAtEachCall)
      assertEquals(emptyList<String>(), kept)
    }

  @Test
  fun aPhotoEditedWhileTheServerIsAskedStays() =
    runTest {
      val assets = FakeAssets(items.take(2))
      coEvery { core.verifyForDeletion(any(), any(), any()) } answers {
        assets.edit(refs[0])
        DeletionVerdict(refs.take(2).map { HeldAsset(it, 10UL, 0L) }, 0u, 0u)
      }
      val deleter = RecordingDeleter()

      val result = delete(assets, deleter, refs.take(2), proving = true)

      assertEquals(listOf(listOf(items[1])), deleter.calls)
      assertEquals(listOf(refs[0]), result.unproven)
    }

  @Test
  fun eachBatchIsProvedWithTheListingOfNowRightBeforeItIsAskedFor() =
    runTest {
      val assets = FakeAssets(items)
      provesAll()
      coEvery { core.verifyForDeletion(match { refs[600] in it }, any(), any()) } answers {
        // The core compares the listing with what it hashed: the edit made during the first question is in it.
        val changed = secondArg<List<LocalResource>>().single { it.localRef == refs[600] }
        assertEquals(items[600].toLocalResource().modifiedMs + 60_000, changed.modifiedMs)
        DeletionVerdict((firstArg<List<String>>() - refs[600]).map { HeldAsset(it, 10UL, 0L) }, 1u, 0u)
      }
      val deleter =
        RecordingDeleter { batch ->
          if (items[0] in batch) assets.edit(refs[600])
          batch.map { AssetRef.of(it) }.toSet()
        }

      val result = delete(assets, deleter, refs, proving = true)

      assertEquals(listOf(500, 499, 201), deleter.calls.map { it.size })
      assertEquals(listOf(refs[600]), result.unproven)
    }

  @Test
  fun withNothingProvedTheSystemIsNotAsked() =
    runTest {
      coEvery { core.verifyForDeletion(any(), any(), any()) } returns DeletionVerdict(emptyList(), 2u, 0u)
      val deleter = RecordingDeleter()
      val result = delete(FakeAssets(items), deleter, refs.take(2), proving = true)
      assertTrue(deleter.calls.isEmpty())
      assertEquals(refs.take(2), result.unproven)
    }
}
