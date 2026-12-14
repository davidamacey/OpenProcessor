package io.github.davidamacey.cropwright.browse

import io.github.davidamacey.cropwright.core.CoverBox
import io.github.davidamacey.cropwright.core.CoverKind
import io.github.davidamacey.cropwright.core.CoverStyle
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class PhotoCoverTest {
  private fun box(
    x1: Double,
    y1: Double,
    x2: Double,
    y2: Double,
    style: CoverStyle = CoverStyle.COVER,
  ) = CoverBox(CoverKind.FACE, style, x1, y1, x2, y2)

  @Test
  fun aPictureNobodyHasDescribedIsCoveredWholeAndWithholdsItsClips() {
    assertTrue(PhotoCover.Unknown.coversWhole)
    assertTrue(PhotoCover.Unknown.coversAnything)
  }

  @Test
  fun aPendingAnalysisCoversTheWholePictureEvenWithBoxes() {
    val pending = PhotoCover.Served(listOf(box(0.1, 0.1, 0.2, 0.2)), pending = true)
    assertTrue(pending.coversWhole)
    assertTrue(pending.coversAnything)
  }

  @Test
  fun aSettledPictureWithBoxesIsDrawnOverButShown() {
    val served = PhotoCover.Served(listOf(box(0.1, 0.1, 0.2, 0.2)), pending = false)
    assertFalse(served.coversWhole)
    assertTrue(served.coversAnything)
  }

  @Test
  fun aSettledPictureWithNoBoxesIsAPlainPicture() {
    val plain = PhotoCover.Served(emptyList(), pending = false)
    assertFalse(plain.coversWhole)
    assertFalse(plain.coversAnything)
  }

  @Test
  fun aWidePictureInATallFrameIsLetterboxedAndTheBoxFollowsThePicture() {
    // A 2:1 picture in a 100 x 200 frame is 100 x 50 and sits 75 down.
    val rects = coverRects(listOf(box(0.5, 0.0, 1.0, 1.0)), aspect = 2.0, frameWidth = 100f, frameHeight = 200f)
    assertEquals(listOf(CoverRect(left = 50f, top = 75f, width = 50f, height = 50f, blur = false)), rects)
  }

  @Test
  fun aTallPictureInAWideFrameIsPillarboxed() {
    // A 1:2 picture in a 200 x 100 frame is 50 x 100 and sits 75 across.
    val rects = coverRects(listOf(box(0.0, 0.5, 1.0, 1.0)), aspect = 0.5, frameWidth = 200f, frameHeight = 100f)
    assertEquals(listOf(CoverRect(left = 75f, top = 50f, width = 50f, height = 50f, blur = false)), rects)
  }

  @Test
  fun theBlurStyleIsBlurAndEveryOtherStyleIsOpaque() {
    val rects =
      coverRects(
        listOf(box(0.0, 0.0, 0.5, 0.5, CoverStyle.BLUR), box(0.5, 0.5, 1.0, 1.0, CoverStyle.COVER)),
        aspect = 1.0,
        frameWidth = 100f,
        frameHeight = 100f,
      )
    assertEquals(listOf(true, false), rects.map { it.blur })
  }

  @Test
  fun aBoxOutsideTheFrameIsClippedToThePicture() {
    val rects = coverRects(listOf(box(-0.5, 0.5, 0.5, 1.5)), aspect = 1.0, frameWidth = 100f, frameHeight = 100f)
    assertEquals(listOf(CoverRect(left = 0f, top = 50f, width = 50f, height = 50f, blur = false)), rects)
  }

  @Test
  fun aPictureOfNoKnownShapeIsCoveredWholeOpaque() {
    for (aspect in listOf(0.0, -1.0, Double.NaN, Double.POSITIVE_INFINITY)) {
      val rects = coverRects(listOf(box(0.1, 0.1, 0.2, 0.2)), aspect, frameWidth = 100f, frameHeight = 80f)
      assertEquals(listOf(CoverRect(0f, 0f, 100f, 80f, blur = false)), rects)
    }
  }

  @Test
  fun aBoxThatEnclosesNothingIsCoveredWholeBecauseItCannotBePlaced() {
    val rects = coverRects(listOf(box(0.5, 0.5, 0.5, 0.9)), aspect = 1.0, frameWidth = 100f, frameHeight = 100f)
    assertEquals(listOf(CoverRect(0f, 0f, 100f, 100f, blur = false)), rects)
  }

  @Test
  fun aWidePictureFillingASquareTileIsCroppedAtTheSidesAndTheBoxFollowsTheCrop() {
    // A 2:1 picture filling a 100 x 100 tile is 200 x 100 and starts 50 to the left of the tile.
    val rects =
      coverRects(listOf(box(0.25, 0.0, 0.75, 1.0)), aspect = 2.0, frameWidth = 100f, frameHeight = 100f, fill = true)
    assertEquals(listOf(CoverRect(left = 0f, top = 0f, width = 100f, height = 100f, blur = false)), rects)
  }

  @Test
  fun aBoxInTheCroppedAwayPartOfATileLiesOutsideTheTile() {
    val rects =
      coverRects(listOf(box(0.0, 0.0, 0.25, 1.0)), aspect = 2.0, frameWidth = 100f, frameHeight = 100f, fill = true)
    assertEquals(listOf(CoverRect(left = -50f, top = 0f, width = 50f, height = 100f, blur = false)), rects)
  }

  @Test
  fun aTallPictureFillingASquareTileIsCroppedAtTheTopAndBottom() {
    // A 1:2 picture filling a 100 x 100 tile is 100 x 200 and starts 50 above the tile.
    val rects =
      coverRects(listOf(box(0.0, 0.25, 1.0, 0.75)), aspect = 0.5, frameWidth = 100f, frameHeight = 100f, fill = true)
    assertEquals(listOf(CoverRect(left = 0f, top = 0f, width = 100f, height = 100f, blur = false)), rects)
  }
}
