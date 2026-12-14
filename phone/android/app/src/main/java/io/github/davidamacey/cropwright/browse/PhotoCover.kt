package io.github.davidamacey.cropwright.browse

import io.github.davidamacey.cropwright.core.CoverBox
import io.github.davidamacey.cropwright.core.CoverStyle

/** What the server said to draw over one photo's picture: unknown until its detail has been read. */
sealed interface PhotoCover {
  /** Not read yet, or the read failed: nothing says what the picture shows, so it is covered whole. */
  data object Unknown : PhotoCover

  /** The boxes of the detail and whether the analysis that finds them has settled. */
  data class Served(
    val boxes: List<CoverBox>,
    val pending: Boolean,
  ) : PhotoCover
}

/** The whole picture is replaced by a placeholder: the boxes are not all known. */
val PhotoCover.coversWhole: Boolean
  get() = this !is PhotoCover.Served || pending

/**
 * Something of the picture is, or may be, covered: a clip of the photo (a video, a Live Photo) is not played, because
 * the clip has no boxes of its own here.
 */
val PhotoCover.coversAnything: Boolean
  get() = this !is PhotoCover.Served || pending || boxes.isNotEmpty()

/** One rectangle of the picture to draw over, in pixels of the frame the picture is shown in. */
data class CoverRect(
  val left: Float,
  val top: Float,
  val width: Float,
  val height: Float,
  val blur: Boolean,
)

/**
 * The rectangles for [boxes] of a picture of [aspect] (width over height) shown centred in a frame of [frameWidth] by
 * [frameHeight]: fitted whole, or with [fill] filling the frame and cropped (a grid tile), where the rectangles may
 * reach outside the frame. A picture whose shape is unknown is covered whole.
 */
fun coverRects(
  boxes: List<CoverBox>,
  aspect: Double,
  frameWidth: Float,
  frameHeight: Float,
  fill: Boolean = false,
): List<CoverRect> {
  val whole = listOf(CoverRect(0f, 0f, frameWidth, frameHeight, blur = false))
  if (!aspect.isFinite() || aspect <= 0.0 || frameWidth <= 0f || frameHeight <= 0f) return whole
  val frameAspect = frameWidth.toDouble() / frameHeight
  val heightBound = (frameAspect > aspect) != fill
  val pictureWidth = if (heightBound) frameHeight * aspect else frameWidth.toDouble()
  val pictureHeight = if (heightBound) frameHeight.toDouble() else frameWidth / aspect
  val originX = (frameWidth - pictureWidth) / 2
  val originY = (frameHeight - pictureHeight) / 2
  return boxes.map { box ->
    val left = box.x1.coerceAtLeast(0.0)
    val top = box.y1.coerceAtLeast(0.0)
    val right = box.x2.coerceAtMost(1.0)
    val bottom = box.y2.coerceAtMost(1.0)
    // A box that encloses nothing (or is not a number) cannot be placed: the picture is covered whole.
    if (!(right > left && bottom > top)) return whole
    CoverRect(
      left = (originX + left * pictureWidth).toFloat(),
      top = (originY + top * pictureHeight).toFloat(),
      width = ((right - left) * pictureWidth).toFloat(),
      height = ((bottom - top) * pictureHeight).toFloat(),
      blur = box.style == CoverStyle.BLUR,
    )
  }
}
