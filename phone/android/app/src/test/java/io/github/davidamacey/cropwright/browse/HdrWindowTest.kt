package io.github.davidamacey.cropwright.browse

import io.github.davidamacey.cropwright.core.PhotoHdr
import org.junit.Assert.assertEquals
import org.junit.Test

class HdrWindowTest {
  @Test
  fun theWindowWantsHdrOnlyForAnHdrOriginalOnAndroid14OrLater() {
    val cases =
      listOf(
        Triple(PhotoHdr.GAIN_MAP, true, 34) to true,
        Triple(PhotoHdr.PQ, true, 36) to true,
        Triple(PhotoHdr.HLG, true, 34) to true,
        Triple(PhotoHdr.SDR, true, 34) to false,
        Triple(null, true, 34) to false,
        Triple(PhotoHdr.GAIN_MAP, false, 34) to false,
        Triple(PhotoHdr.GAIN_MAP, true, 33) to false,
      )
    cases.forEach { (input, expected) ->
      val (kind, shown, sdk) = input
      assertEquals("$input", expected, HdrWindow.wanted(kind, shown, sdk))
    }
  }

  @Test
  fun anHdrPhotoIsOpenedByItselfOnlyOnAnUnmeteredNetwork() {
    assertEquals(true, HdrWindow.opensOriginalByItself(PhotoHdr.GAIN_MAP, unmetered = true))
    assertEquals(false, HdrWindow.opensOriginalByItself(PhotoHdr.GAIN_MAP, unmetered = false))
    assertEquals(false, HdrWindow.opensOriginalByItself(PhotoHdr.SDR, unmetered = true))
    assertEquals(false, HdrWindow.opensOriginalByItself(null, unmetered = true))
  }
}
