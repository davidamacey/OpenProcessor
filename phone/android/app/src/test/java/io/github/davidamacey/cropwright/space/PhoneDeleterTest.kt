package io.github.davidamacey.cropwright.space

import io.github.davidamacey.cropwright.backup.AssetRef
import io.github.davidamacey.cropwright.backup.photo
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class PhoneDeleterTest {
  private val items = (1L..1201L).map { photo(it) }
  private val refs = items.map { AssetRef.of(it) }

  @Test
  fun aCallNamesOnlyItemsOfTheBatchInBatchesOfFiveHundred() =
    runTest {
      val other = photo(9_999) // another asset of the library, not asked for
      val deleter = RecordingDeleter()
      val result = PhoneDeleter(FakeAssets(items + other), deleter).delete(refs)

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
      val result = PhoneDeleter(FakeAssets(items.take(3)), deleter).delete(refs.take(3) + AssetRef.of(gone))

      assertEquals(listOf(AssetRef.of(gone)), result.missing)
      assertEquals(3, deleter.calls.single().size)
    }

  @Test
  fun anAssetTheSystemLeftInPlaceIsKeptNotDeleted() =
    runTest {
      val first = AssetRef.of(items[0])
      val deleter = RecordingDeleter { batch -> batch.map { AssetRef.of(it) }.toSet() - first }
      val result = PhoneDeleter(FakeAssets(items.take(3)), deleter).delete(refs.take(3))

      assertEquals(listOf(first), result.kept)
      assertEquals(2, result.deleted.size)
    }

  @Test
  fun saysNoToTheSystemQuestionStopsTheLaterBatches() =
    runTest {
      var asked = 0
      val deleter = RecordingDeleter { batch -> if (asked++ == 0) batch.map { AssetRef.of(it) }.toSet() else null }
      val result = PhoneDeleter(FakeAssets(items), deleter).delete(refs)

      assertEquals(2, deleter.calls.size)
      assertTrue(result.declined)
      assertEquals(500, result.deleted.size)
      assertEquals(701, result.kept.size)
    }
}
