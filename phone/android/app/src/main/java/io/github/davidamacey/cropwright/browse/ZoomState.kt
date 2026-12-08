package io.github.davidamacey.cropwright.browse

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.setValue
import kotlin.math.abs

/**
 * The pinch zoom of one picture: how much it is magnified and where it was moved. The picture is centred in a
 * view of [width] by [height]; at scale 1 it fills the view and cannot be moved, and a magnified picture can be
 * moved only until its edge meets the view's edge, so it never leaves the screen.
 */
class ZoomState(
  private val maxScale: Float = MAX_SCALE,
) {
  var scale by mutableFloatStateOf(1f)
    private set
  var offsetX by mutableFloatStateOf(0f)
    private set
  var offsetY by mutableFloatStateOf(0f)
    private set

  /** The view's size in pixels, set when it is measured. */
  var width = 0f
  var height = 0f

  val zoomed: Boolean get() = scale > 1f + EPSILON

  /**
   * One step of a pinch or drag: [zoom] is the factor since the last step, [centroidX] and [centroidY] where the
   * fingers are measured from the view's centre, [panX] and [panY] how far they moved. The point under the
   * fingers stays under them while the scale changes.
   */
  fun transform(
    zoom: Float,
    centroidX: Float,
    centroidY: Float,
    panX: Float,
    panY: Float,
  ) {
    val next = (scale * zoom).coerceIn(1f, maxScale)
    val ratio = next / scale
    offsetX = clampOffset((offsetX - centroidX) * ratio + centroidX + panX, next, width)
    offsetY = clampOffset((offsetY - centroidY) * ratio + centroidY + panY, next, height)
    scale = next
  }

  /** A double tap: magnify about the tapped point, or go back to the whole picture when it is magnified. */
  fun toggle(
    centroidX: Float,
    centroidY: Float,
  ) {
    if (zoomed) {
      reset()
    } else {
      transform(DOUBLE_TAP_SCALE, centroidX, centroidY, 0f, 0f)
    }
  }

  fun reset() {
    scale = 1f
    offsetX = 0f
    offsetY = 0f
  }

  companion object {
    const val MAX_SCALE = 5f
    const val DOUBLE_TAP_SCALE = 2.5f
    private const val EPSILON = 0.001f

    /** The furthest the picture may be moved, either way, at [scale] in a view [extent] pixels across. */
    fun limit(
      scale: Float,
      extent: Float,
    ): Float = abs(extent * (scale - 1f)) / 2f

    fun clampOffset(
      offset: Float,
      scale: Float,
      extent: Float,
    ): Float = offset.coerceIn(-limit(scale, extent), limit(scale, extent))
  }
}
