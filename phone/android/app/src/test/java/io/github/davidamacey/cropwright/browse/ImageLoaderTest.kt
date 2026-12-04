package io.github.davidamacey.cropwright.browse

import io.github.davidamacey.cropwright.core.BrowseInterface
import io.github.davidamacey.cropwright.core.CacheInterface
import io.github.davidamacey.cropwright.core.CancelToken
import io.github.davidamacey.cropwright.core.PhoneException
import io.github.davidamacey.cropwright.core.PictureKind
import io.mockk.coEvery
import io.mockk.coVerify
import io.mockk.every
import io.mockk.mockk
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

@OptIn(ExperimentalCoroutinesApi::class)
class ImageLoaderTest {
  private val browse = mockk<BrowseInterface>()
  private val cache = mockk<CacheInterface>()
  private val decoded = mutableListOf<String>()

  private fun TestScope.loader(maxBytes: Int = 1_000) =
    ImageLoader<String>(
      browse = browse,
      cache = cache,
      newCancel = { mockk<CancelToken>(relaxed = true) },
      io = StandardTestDispatcher(testScheduler),
      decode = { path, _ ->
        decoded += path
        "image:$path"
      },
      weigh = { it.length },
      maxBytes = maxBytes,
      placeholder = { null },
    )

  @Test
  fun aPhotoTheStoreNoLongerHoldsIsNeverAskedFor() =
    runTest {
      every { browse.photo("gone") } returns null
      val result = loader().load("gone", PictureKind.THUMBNAIL)
      assertEquals(Picture.Withdrawn, result)
      coVerify(exactly = 0) { cache.picture(any(), any(), any()) }
    }

  @Test
  fun aPhotoInTheStoreIsFetchedThroughTheCoreOnceAndDecoded() =
    runTest {
      every { browse.photo("a") } returns photo("a")
      coEvery { cache.picture("a", PictureKind.THUMBNAIL, any()) } returns "/cache/a.jpg"
      val loader = loader()
      assertEquals(Picture.Ready("image:/cache/a.jpg"), loader.load("a", PictureKind.THUMBNAIL))
      assertEquals(Picture.Ready("image:/cache/a.jpg"), loader.load("a", PictureKind.THUMBNAIL))
      coVerify(exactly = 1) { cache.picture("a", PictureKind.THUMBNAIL, any()) }
      assertEquals(listOf("/cache/a.jpg"), decoded)
    }

  @Test
  fun theCoreSayingTheServerWithholdsAPhotoDropsItFromMemoryToo() =
    runTest {
      every { browse.photo("a") } returns photo("a")
      coEvery { cache.picture("a", PictureKind.THUMBNAIL, any()) } returns "/cache/a.jpg"
      val loader = loader()
      loader.load("a", PictureKind.THUMBNAIL)
      loader.forget(listOf("a"))
      assertNull(loader.cached("a", PictureKind.THUMBNAIL))
      coEvery { cache.picture("a", PictureKind.THUMBNAIL, any()) } throws PhoneException.Gone("a")
      assertEquals(Picture.Withdrawn, loader.load("a", PictureKind.THUMBNAIL))
    }

  @Test
  fun aWithheldRefusalIsAWithdrawalAndAnyOtherRefusalKeepsItsSentence() =
    runTest {
      every { browse.photo("a") } returns photo("a")
      coEvery { cache.picture("a", any(), any()) } throws PhoneException.Refused(410u, "photo_withheld", "gone")
      assertEquals(Picture.Withdrawn, loader().load("a", PictureKind.PREVIEW))
      coEvery { cache.picture("a", any(), any()) } throws PhoneException.Offline("The server cannot be reached.")
      assertEquals(Picture.Failed(served("The server cannot be reached.")), loader().load("a", PictureKind.PREVIEW))
    }

  @Test
  fun theMemoryHoldsNoMoreThanItsBudgetAndDropsTheOldestFirst() =
    runTest {
      every { browse.photo(any()) } answers { photo(firstArg()) }
      coEvery { cache.picture(any(), any(), any()) } coAnswers { "/c/${firstArg<String>()}.jpg" }
      val loader = loader(maxBytes = 100)
      repeat(60) { loader.load("p$it", PictureKind.THUMBNAIL) }
      assertNull(loader.cached("p0", PictureKind.THUMBNAIL))
      assertEquals("image:/c/p59.jpg", loader.cached("p59", PictureKind.THUMBNAIL))
    }
}
