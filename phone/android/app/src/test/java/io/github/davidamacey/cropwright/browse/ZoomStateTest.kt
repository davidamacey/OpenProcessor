package io.github.davidamacey.cropwright.browse

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ZoomStateTest {
  private fun state() =
    ZoomState().apply {
      width = 1000f
      height = 800f
    }

  @Test
  fun aPictureThatIsNotZoomedCannotBeMoved() {
    val zoom = state()
    zoom.transform(zoom = 1f, centroidX = 0f, centroidY = 0f, panX = 300f, panY = -200f)
    assertFalse(zoom.zoomed)
    assertEquals(0f, zoom.offsetX, 0f)
    assertEquals(0f, zoom.offsetY, 0f)
  }

  @Test
  fun pinchingMagnifiesUpToTheLimitAndNeverBelowTheWholePicture() {
    val zoom = state()
    zoom.transform(zoom = 100f, centroidX = 0f, centroidY = 0f, panX = 0f, panY = 0f)
    assertEquals(ZoomState.MAX_SCALE, zoom.scale, 0f)
    zoom.transform(zoom = 0.0001f, centroidX = 0f, centroidY = 0f, panX = 0f, panY = 0f)
    assertEquals(1f, zoom.scale, 0f)
    assertFalse(zoom.zoomed)
  }

  @Test
  fun theEdgeOfAZoomedPictureStopsAtTheEdgeOfTheView() {
    val zoom = state()
    zoom.transform(zoom = 2f, centroidX = 0f, centroidY = 0f, panX = 0f, panY = 0f)
    zoom.transform(zoom = 1f, centroidX = 0f, centroidY = 0f, panX = 9_999f, panY = -9_999f)
    // At 2x the picture is as wide as two views: it may move half a view either way.
    assertEquals(500f, zoom.offsetX, 0f)
    assertEquals(-400f, zoom.offsetY, 0f)
  }

  @Test
  fun thePointUnderTheFingersStaysUnderThemWhileZooming() {
    val zoom = state()
    // Fingers 200 px right of the centre: the picture grows about that point.
    zoom.transform(zoom = 2f, centroidX = 200f, centroidY = 0f, panX = 0f, panY = 0f)
    assertEquals(-200f, zoom.offsetX, 0.001f)
    assertEquals(0f, zoom.offsetY, 0.001f)
  }

  @Test
  fun zoomingBackOutPullsTheOffsetInsideTheNewLimit() {
    val zoom = state()
    zoom.transform(zoom = 4f, centroidX = 0f, centroidY = 0f, panX = 0f, panY = 0f)
    zoom.transform(zoom = 1f, centroidX = 0f, centroidY = 0f, panX = 9_999f, panY = 0f)
    zoom.transform(zoom = 0.5f, centroidX = 0f, centroidY = 0f, panX = 0f, panY = 0f)
    assertEquals(2f, zoom.scale, 0f)
    assertTrue(kotlin.math.abs(zoom.offsetX) <= ZoomState.limit(2f, 1000f))
  }

  @Test
  fun aDoubleTapMagnifiesAboutTheTapAndTheNextOneResets() {
    val zoom = state()
    zoom.toggle(centroidX = 100f, centroidY = 50f)
    assertEquals(ZoomState.DOUBLE_TAP_SCALE, zoom.scale, 0f)
    assertTrue(zoom.zoomed)
    zoom.toggle(centroidX = 0f, centroidY = 0f)
    assertEquals(1f, zoom.scale, 0f)
    assertEquals(0f, zoom.offsetX, 0f)
    assertEquals(0f, zoom.offsetY, 0f)
  }
}
