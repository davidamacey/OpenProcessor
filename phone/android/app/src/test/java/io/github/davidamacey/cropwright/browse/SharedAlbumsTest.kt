package io.github.davidamacey.cropwright.browse

import io.github.davidamacey.cropwright.core.AlbumPage
import io.github.davidamacey.cropwright.core.BrowseInterface
import io.github.davidamacey.cropwright.core.CacheInterface
import io.github.davidamacey.cropwright.core.CancelToken
import io.github.davidamacey.cropwright.core.PhoneException
import io.github.davidamacey.cropwright.core.PictureKind
import io.github.davidamacey.cropwright.core.ShareDetails
import io.github.davidamacey.cropwright.core.SharedAlbum
import io.github.davidamacey.cropwright.core.SharedAlbumPage
import io.github.davidamacey.cropwright.core.SharedAlbumsInterface
import io.github.davidamacey.cropwright.core.SharedPhoto
import io.github.davidamacey.cropwright.core.SharedPhotoPage
import io.github.davidamacey.cropwright.core.SyncEngineInterface
import io.mockk.coEvery
import io.mockk.coVerify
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
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

private fun sharedAlbum(
  id: String,
  share: String = "s1",
  name: String = "Album $id",
) = SharedAlbum(
  shareId = share,
  albumId = id,
  name = name,
  coverImageId = null,
  count = 2L,
  sort = "position",
  sharedBy = "Sam",
  details = ShareDetails.KEEP,
  allowDownload = false,
  updated = "2026-11-02T10:00:00Z",
)

private fun sharedPhoto(
  id: String,
  share: String = "s1",
) = SharedPhoto(
  shareId = share,
  albumId = "a1",
  imageId = id,
  position = 1.0,
  aspect = 1.5,
  thumbhash = null,
  takenLocal = null,
  takenUtc = null,
  place = null,
  fileName = null,
  alt = "Shared $id",
)

@OptIn(ExperimentalCoroutinesApi::class)
class SharedAlbumsTest {
  private val browse = mockk<BrowseInterface>()
  private val shared = mockk<SharedAlbumsInterface>()

  private fun TestScope.hub(): BrowseHub {
    every { browse.version() } returns 0uL
    every { browse.setObserver(any()) } just runs
    return BrowseHub(
      browse = browse,
      cache = mockk<CacheInterface>(),
      engine = mockk<SyncEngineInterface>(relaxed = true),
      newCancel = { mockk<CancelToken>(relaxed = true) },
      io = StandardTestDispatcher(testScheduler),
    )
  }

  @Test
  fun theSharedAlbumsComeInThePagesAndOrderTheCoreServedAndCountAsContent() =
    runTest {
      every { browse.albumsPage(null, any()) } returns AlbumPage(albums = emptyList(), next = null)
      every { shared.albumsPage(null, any()) } returns
        SharedAlbumPage(albums = listOf(sharedAlbum("b", name = "Beach"), sharedAlbum("t", name = "Trip")), next = null)
      val model = AlbumsModel(hub(), shared, backgroundScope)
      model.start()
      runCurrent()
      // The person has no album of their own, yet the screen is not empty: others share two with them.
      assertEquals(BrowseState.Content, model.state.value)
      assertEquals(listOf("Beach", "Trip"), model.sharedAlbums.items.map { it.name })
      assertEquals(emptyList<String>(), model.albums.items.map { it.name })
    }

  @Test
  fun aSharedAlbumIsNamedByItsShareToo() {
    assertEquals("s1/a1", sharedAlbum("a1").rowId)
    assertFalse(sharedAlbum("a1", share = "s1").rowId == sharedAlbum("a1", share = "s2").rowId)
  }

  @Test
  fun thePhotosOfASharedAlbumComeInTheAlbumsOwnOrder() =
    runTest {
      val album = sharedAlbum("a1")
      every { shared.album("s1", "a1") } returns album
      every { shared.albumPage("s1", "a1", null, any()) } returns
        SharedPhotoPage(photos = listOf(sharedPhoto("p2"), sharedPhoto("p1")), next = null)
      val model = SharedAlbumModel(hub(), shared, album, backgroundScope)
      model.start()
      runCurrent()
      assertEquals(BrowseState.Content, model.state.value)
      assertEquals(listOf("p2", "p1"), model.photos.items.map { it.imageId })
      assertFalse(model.gone)
    }

  @Test
  fun anAlbumItsOwnerStoppedSharingMakesTheScreenLeave() =
    runTest {
      val album = sharedAlbum("a1")
      every { shared.album("s1", "a1") } returns null
      val model = SharedAlbumModel(hub(), shared, album, backgroundScope)
      model.start()
      runCurrent()
      assertTrue(model.gone)
      assertEquals(BrowseState.Empty, model.state.value)
    }

  @Test
  fun aReadThatFailsIsNotTakenAsTheAlbumBeingGone() =
    runTest {
      val album = sharedAlbum("a1")
      every { shared.album("s1", "a1") } throws PhoneException.Offline("The store cannot be read.")
      every { shared.albumPage("s1", "a1", null, any()) } returns
        SharedPhotoPage(photos = listOf(sharedPhoto("p1")), next = null)
      val model = SharedAlbumModel(hub(), shared, album, backgroundScope)
      model.start()
      runCurrent()
      assertFalse(model.gone)
      assertEquals(BrowseState.Content, model.state.value)
    }

  @Test
  fun aSharedPictureIsAskedForThroughItsShareAndANoPhotoIsHeldInTheLibrary() =
    runTest {
      coEvery { shared.picture("s1", "p1", PictureKind.THUMBNAIL, any()) } returns "/cache/p1.jpg"
      val loader =
        ImageLoader<String>(
          files = SharedPictureFiles(shared, "s1") { mockk<CancelToken>(relaxed = true) },
          io = StandardTestDispatcher(testScheduler),
          decode = { path, _ -> "image:$path" },
          weigh = { it.length },
          maxBytes = 1_000,
          placeholder = { null },
        )
      assertEquals(Picture.Ready("image:/cache/p1.jpg"), loader.load("p1", PictureKind.THUMBNAIL))
      coVerify(exactly = 1) { shared.picture("s1", "p1", PictureKind.THUMBNAIL, any()) }
      // The library's own store is never read for a shared photo.
      coVerify(exactly = 0) { browse.photo(any()) }
    }

  @Test
  fun aPhotoTheOwnerWithdrewIsWithdrawnAndLeavesMemory() =
    runTest {
      coEvery { shared.picture("s1", "p1", any(), any()) } returns "/cache/p1.jpg"
      val loader =
        ImageLoader<String>(
          files = SharedPictureFiles(shared, "s1") { mockk<CancelToken>(relaxed = true) },
          io = StandardTestDispatcher(testScheduler),
          decode = { path, _ -> "image:$path" },
          weigh = { it.length },
          maxBytes = 1_000,
          placeholder = { null },
        )
      loader.load("p1", PictureKind.PREVIEW)
      coEvery { shared.picture("s1", "p1", PictureKind.THUMBNAIL, any()) } throws
        PhoneException.Refused(410u, "photo_withheld", "The owner removed this photo.")
      assertEquals(Picture.Withdrawn, loader.load("p1", PictureKind.THUMBNAIL))
    }
}
