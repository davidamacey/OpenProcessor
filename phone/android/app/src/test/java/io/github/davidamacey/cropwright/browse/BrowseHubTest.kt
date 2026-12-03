package io.github.davidamacey.cropwright.browse

import io.github.davidamacey.cropwright.core.BrowseInterface
import io.github.davidamacey.cropwright.core.CacheInterface
import io.github.davidamacey.cropwright.core.CancelToken
import io.github.davidamacey.cropwright.core.PhoneException
import io.github.davidamacey.cropwright.core.StoreChange
import io.github.davidamacey.cropwright.core.StoreObserver
import io.github.davidamacey.cropwright.core.SyncEngineInterface
import io.github.davidamacey.cropwright.core.SyncSummary
import io.mockk.coEvery
import io.mockk.every
import io.mockk.just
import io.mockk.mockk
import io.mockk.runs
import io.mockk.slot
import io.mockk.verify
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Test

@OptIn(ExperimentalCoroutinesApi::class)
class BrowseHubTest {
  private val browse = mockk<BrowseInterface>()
  private val engine = mockk<SyncEngineInterface>()
  private val observer = slot<StoreObserver?>()

  private fun TestScope.hub(): BrowseHub {
    every { browse.version() } returns 4uL
    every { browse.setObserver(captureNullable(observer)) } just runs
    return BrowseHub(
      browse = browse,
      cache = mockk<CacheInterface>(),
      engine = engine,
      newCancel = { mockk<CancelToken>(relaxed = true) },
      io = StandardTestDispatcher(testScheduler),
    )
  }

  private fun change(
    version: ULong,
    withdrawn: List<String> = emptyList(),
  ) = StoreChange(version = version, photos = true, albums = false, reset = false, withdrawn = withdrawn)

  @Test
  fun theHubListensToTheStoreAndCountsWhatItHears() =
    runTest {
      val hub = hub()
      assertEquals(4uL, hub.changes.value)
      observer.captured!!.storeChanged(change(6uL))
      assertEquals(6uL, hub.changes.value)
      observer.captured!!.storeChanged(change(5uL))
      assertEquals(6uL, hub.changes.value)
    }

  @Test
  fun closingTheHubRemovesTheObserverSoTheCoreHoldsNoDeadScreen() =
    runTest {
      val hub = hub()
      hub.close()
      verify { browse.setObserver(null) }
    }

  @Test
  fun aSyncThatWorksIsSynced() =
    runTest {
      val hub = hub()
      coEvery { engine.sync(any()) } returns mockk<SyncSummary>(relaxed = true)
      assertEquals(SyncResult.Synced, hub.sync())
    }

  @Test
  fun aSyncThatFailsCarriesTheSentenceTheCoreServed() =
    runTest {
      val hub = hub()
      coEvery { engine.sync(any()) } throws PhoneException.Offline("The server cannot be reached.")
      assertEquals(SyncResult.Failed(served("The server cannot be reached.")), hub.sync())
    }

  @Test
  fun cancellingTheCallerStopsTheCoreCallToo() =
    runTest {
      val token = mockk<CancelToken>(relaxed = true)
      every { browse.version() } returns 0uL
      every { browse.setObserver(any()) } just runs
      val hub = BrowseHub(browse, mockk<CacheInterface>(), engine, { token }, StandardTestDispatcher(testScheduler))
      val hanging = CompletableDeferred<SyncSummary>()
      coEvery { engine.sync(any()) } coAnswers { hanging.await() }
      val job = launch { hub.sync() }
      runCurrent()
      job.cancelAndJoin()
      verify { token.cancel() }
    }
}
