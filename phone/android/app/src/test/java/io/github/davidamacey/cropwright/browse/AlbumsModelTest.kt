package io.github.davidamacey.cropwright.browse

import io.github.davidamacey.cropwright.core.AlbumPage
import io.github.davidamacey.cropwright.core.BrowseInterface
import io.github.davidamacey.cropwright.core.CacheInterface
import io.github.davidamacey.cropwright.core.CancelToken
import io.github.davidamacey.cropwright.core.SharedAlbumPage
import io.github.davidamacey.cropwright.core.SharedAlbumsInterface
import io.github.davidamacey.cropwright.core.SyncEngineInterface
import io.mockk.every
import io.mockk.just
import io.mockk.mockk
import io.mockk.runs
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Test

@OptIn(ExperimentalCoroutinesApi::class)
class AlbumsModelTest {
  private val browse = mockk<BrowseInterface>()
  private val shared =
    mockk<SharedAlbumsInterface> { every { albumsPage(null, any()) } returns SharedAlbumPage(emptyList(), null) }

  private fun TestScope.model(): AlbumsModel {
    every { browse.version() } returns 0uL
    every { browse.setObserver(any()) } just runs
    val hub =
      BrowseHub(
        browse = browse,
        cache = mockk<CacheInterface>(),
        engine = mockk<SyncEngineInterface>(relaxed = true),
        newCancel = { mockk<CancelToken>(relaxed = true) },
        io = StandardTestDispatcher(testScheduler),
      )
    return AlbumsModel(hub, shared, backgroundScope)
  }

  @Test
  fun theAlbumsComeInThePagesAndOrderTheCoreServed() =
    runTest {
      every { browse.albumsPage(null, any()) } returns
        AlbumPage(albums = listOf(album("b", "Beach"), album("t", "Trip")), next = null)
      val model = model()
      model.start()
      runCurrent()
      assertEquals(BrowseState.Content, model.state.value)
      assertEquals(listOf("Beach", "Trip"), model.albums.items.map { it.name })
    }

  @Test
  fun aLibraryWithoutAlbumsIsEmptyAfterTheFirstSync() =
    runTest {
      every { browse.albumsPage(null, any()) } returns AlbumPage(albums = emptyList(), next = null)
      val model = model()
      model.start()
      runCurrent()
      assertEquals(BrowseState.Empty, model.state.value)
    }
}
