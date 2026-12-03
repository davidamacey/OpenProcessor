package io.github.davidamacey.cropwright.browse

import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

@OptIn(ExperimentalCoroutinesApi::class)
class GridModelTest {
  private val session = FakeSession()
  private var photosInStore = 0
  private var reads = 0

  private fun spec(count: Int) =
    SectionSpec(key = "m", title = null, total = null) { _, _ ->
      page(*Array(count) { "p$it" })
    }

  private fun TestScope.model(): GridModel =
    GridModel(
      session = session,
      scope = backgroundScope,
      io = StandardTestDispatcher(testScheduler),
      read = {
        reads += 1
        if (photosInStore == 0) emptyList() else listOf(spec(photosInStore))
      },
    )

  @Test
  fun aStoreWithPhotosShowsThemAtOnceAndSyncsBehindThem() =
    runTest {
      photosInStore = 3
      val model = model()
      model.start()
      runCurrent()
      assertEquals(BrowseState.Content, model.state.value)
      advanceUntilIdle()
      assertEquals(1, session.syncs)
      assertEquals(3, model.sequence.size)
    }

  @Test
  fun anEmptyStoreIsLoadingUntilTheFirstSyncAnswers() =
    runTest {
      val model = model()
      model.start()
      assertEquals(BrowseState.Loading, model.state.value)
      advanceUntilIdle()
      assertEquals(BrowseState.Empty, model.state.value)
    }

  @Test
  fun aSyncThatFillsTheStoreShowsTheContent() =
    runTest {
      session.onSync = { photosInStore = 2 }
      val model = model()
      model.start()
      advanceUntilIdle()
      assertEquals(BrowseState.Content, model.state.value)
      assertEquals(2, model.sequence.size)
    }

  @Test
  fun aFailedFirstSyncWithNothingToShowIsAFailureWithTheServedSentence() =
    runTest {
      session.syncResult = SyncResult.Failed(served("The server cannot be reached."))
      val model = model()
      model.start()
      advanceUntilIdle()
      assertEquals(BrowseState.Failed(served("The server cannot be reached.")), model.state.value)
    }

  @Test
  fun aFailedSyncBehindPhotosAlreadyShownIsABannerNotAFailure() =
    runTest {
      photosInStore = 2
      session.syncResult = SyncResult.Failed(served("The server cannot be reached."))
      val model = model()
      model.start()
      advanceUntilIdle()
      assertEquals(BrowseState.Content, model.state.value)
      assertEquals(served("The server cannot be reached."), model.banner.value)
    }

  @Test
  fun aLaterSuccessfulSyncClearsTheBanner() =
    runTest {
      photosInStore = 2
      session.syncResult = SyncResult.Failed(served("offline"))
      val model = model()
      model.start()
      advanceUntilIdle()
      session.syncResult = SyncResult.Synced
      model.refresh()
      advanceUntilIdle()
      assertNull(model.banner.value)
    }

  @Test
  fun aChangeInTheStoreReadsItAgain() =
    runTest {
      photosInStore = 2
      val model = model()
      model.start()
      advanceUntilIdle()
      val before = reads
      photosInStore = 1
      session.changes.value = 5uL
      advanceUntilIdle()
      assertEquals(before + 1, reads)
      assertEquals(1, model.sequence.size)
    }

  @Test
  fun whenEveryPhotoIsWithdrawnTheScreenSaysItIsEmpty() =
    runTest {
      photosInStore = 2
      val model = model()
      model.start()
      advanceUntilIdle()
      photosInStore = 0
      session.changes.value = 9uL
      advanceUntilIdle()
      assertEquals(BrowseState.Empty, model.state.value)
    }
}
