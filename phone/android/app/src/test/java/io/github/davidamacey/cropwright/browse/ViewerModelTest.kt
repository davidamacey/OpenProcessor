package io.github.davidamacey.cropwright.browse

import io.github.davidamacey.cropwright.R
import io.github.davidamacey.cropwright.core.BrowseInterface
import io.github.davidamacey.cropwright.core.CancelToken
import io.github.davidamacey.cropwright.core.MediaPart
import io.github.davidamacey.cropwright.core.OriginalFile
import io.github.davidamacey.cropwright.core.PhoneException
import io.github.davidamacey.cropwright.core.PhotoHdr
import io.github.davidamacey.cropwright.core.PhotoInfo
import io.github.davidamacey.cropwright.core.TransferListener
import io.github.davidamacey.cropwright.support.UiText
import io.mockk.coEvery
import io.mockk.coVerify
import io.mockk.every
import io.mockk.mockk
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

@OptIn(ExperimentalCoroutinesApi::class)
class ViewerModelTest {
  private val browse = mockk<BrowseInterface>()
  private val session = FakeSession()
  private var unmetered = true

  private fun TestScope.model(sdk: Int = API_34): ViewerModel =
    ViewerModel(
      browse = browse,
      session = session,
      connectivity = { unmetered },
      newCancel = { mockk<CancelToken>(relaxed = true) },
      scope = backgroundScope,
      io = StandardTestDispatcher(testScheduler),
      sdk = sdk,
    )

  private fun stored(vararg photos: io.github.davidamacey.cropwright.core.Photo) {
    photos.forEach { p -> every { browse.photo(p.imageId) } returns p }
  }

  private fun original(path: String = "/o/a.jpg") =
    OriginalFile(path = path, sizeBytes = 5_000uL, contentType = "image/jpeg")

  @Test
  fun aPhotoTheStoreWithdrawsWhileItIsOpenClosesTheViewer() =
    runTest {
      stored(photo("a"))
      val model = model()
      model.show(photo("a"))
      advanceUntilIdle()
      assertFalse(model.state.value.closed)
      every { browse.photo("a") } returns null
      session.changes.value = 3uL
      advanceUntilIdle()
      assertTrue(model.state.value.closed)
    }

  @Test
  fun aChangeThatKeepsThePhotoRefreshesWhatTheViewerShows() =
    runTest {
      stored(photo("a"))
      val model = model()
      model.show(photo("a"))
      advanceUntilIdle()
      stored(photo("a", favourite = true))
      session.changes.value = 3uL
      advanceUntilIdle()
      assertFalse(model.state.value.closed)
      assertTrue(
        model.state.value.photo!!
          .favourite,
      )
    }

  @Test
  fun theFavouriteActGoesThroughTheCoreAndShowsTheRowItAnswered() =
    runTest {
      stored(photo("a"))
      coEvery { browse.setFavourite("a", true, any()) } returns photo("a", favourite = true)
      val model = model()
      model.show(photo("a"))
      model.toggleFavourite()
      advanceUntilIdle()
      assertTrue(
        model.state.value.photo!!
          .favourite,
      )
      assertNull(model.state.value.issue)
    }

  @Test
  fun aRefusedFavouriteActKeepsThePhotoAndSaysWhy() =
    runTest {
      stored(photo("a"))
      coEvery { browse.setFavourite(any(), any(), any()) } throws
        PhoneException.Offline("The server cannot be reached.")
      val model = model()
      model.show(photo("a"))
      model.toggleFavourite()
      advanceUntilIdle()
      assertFalse(
        model.state.value.photo!!
          .favourite,
      )
      assertEquals(served("The server cannot be reached."), model.state.value.issue)
    }

  @Test
  fun anHdrPhotoOnAnUnmeteredNetworkOpensItsOriginalAtOnce() =
    runTest {
      stored(photo("a", hdr = PhotoHdr.GAIN_MAP))
      coEvery { browse.original("a", MediaPart.ORIGINAL, any(), any()) } returns original()
      val model = model()
      model.show(photo("a", hdr = PhotoHdr.GAIN_MAP))
      advanceUntilIdle()
      assertEquals(OriginalState.Ready("/o/a.jpg", 5_000uL), model.state.value.original)
      assertTrue(model.state.value.hdrWindow)
    }

  @Test
  fun anHdrPhotoOnAMeteredNetworkWaitsForThePerson() =
    runTest {
      unmetered = false
      stored(photo("a", hdr = PhotoHdr.PQ))
      val model = model()
      model.show(photo("a", hdr = PhotoHdr.PQ))
      advanceUntilIdle()
      assertEquals(OriginalState.Idle, model.state.value.original)
      coVerify(exactly = 0) { browse.original(any(), any(), any(), any()) }
    }

  @Test
  fun anSdrPhotoNeverOpensItsOriginalByItselfAndNeverAsksForHdr() =
    runTest {
      stored(photo("a", hdr = PhotoHdr.SDR))
      coEvery { browse.original("a", MediaPart.ORIGINAL, any(), any()) } returns original()
      val model = model()
      model.show(photo("a", hdr = PhotoHdr.SDR))
      advanceUntilIdle()
      coVerify(exactly = 0) { browse.original(any(), any(), any(), any()) }
      model.showOriginal()
      advanceUntilIdle()
      assertTrue(model.state.value.original is OriginalState.Ready)
      assertFalse(model.state.value.hdrWindow)
    }

  @Test
  fun theHdrWindowIsNotAskedForBeforeAndroid14() =
    runTest {
      stored(photo("a", hdr = PhotoHdr.GAIN_MAP))
      coEvery { browse.original("a", MediaPart.ORIGINAL, any(), any()) } returns original()
      val model = model(sdk = API_34 - 1)
      model.show(photo("a", hdr = PhotoHdr.GAIN_MAP))
      advanceUntilIdle()
      assertFalse(model.state.value.hdrWindow)
    }

  @Test
  fun theDownloadsProgressReachesTheState() =
    runTest {
      stored(photo("a"))
      val listener = io.mockk.slot<TransferListener?>()
      coEvery { browse.original("a", MediaPart.ORIGINAL, captureNullable(listener), any()) } coAnswers {
        listener.captured!!.progress(10uL, 100uL)
        throw PhoneException.Offline("cut")
      }
      val model = model()
      model.show(photo("a"))
      model.showOriginal()
      advanceUntilIdle()
      assertEquals(OriginalState.Failed(served("cut")), model.state.value.original)
    }

  @Test
  fun movingToAnotherPhotoLeavesTheOriginalBehind() =
    runTest {
      stored(photo("a"), photo("b"))
      coEvery { browse.original("a", MediaPart.ORIGINAL, any(), any()) } returns original()
      val model = model()
      model.show(photo("a"))
      model.showOriginal()
      advanceUntilIdle()
      model.show(photo("b"))
      advanceUntilIdle()
      assertEquals(OriginalState.Idle, model.state.value.original)
      assertFalse(model.state.value.hdrWindow)
    }

  @Test
  fun theInfoSheetShowsWhatTheCoreServedOrWhyItCould() =
    runTest {
      stored(photo("a"))
      val info = mockk<PhotoInfo>(relaxed = true)
      coEvery { browse.detail("a", any()) } returns info
      val model = model()
      model.show(photo("a"))
      model.openInfo()
      advanceUntilIdle()
      assertEquals(InfoState.Loaded(info), model.state.value.info)
      model.closeInfo()
      assertEquals(InfoState.Hidden, model.state.value.info)
      coEvery { browse.detail("a", any()) } throws PhoneException.Gone("a")
      model.openInfo()
      advanceUntilIdle()
      assertEquals(InfoState.Failed(UiText.Res(R.string.error_photo_gone)), model.state.value.info)
    }

  private companion object {
    const val API_34 = 34
  }
}
