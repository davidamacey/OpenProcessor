package io.github.davidamacey.cropwright.browse

import android.os.Build
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.requiredSize
import androidx.compose.foundation.layout.size
import androidx.compose.material3.Icon
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.blur
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import io.github.davidamacey.cropwright.R
import kotlin.math.min
import kotlin.math.roundToInt

private val CoverFill = Color(0xFF2C2C30)
private const val BLUR_MIN_DP = 16
private const val BLUR_BOX_DIVISOR = 3f

/**
 * A picture of [aspect] (width over height) shown fitted in this composable's frame, with the served blur and cover
 * drawn over it: [content] is the picture itself. While [cover] says the boxes are not all known, the picture is not
 * drawn at all, only a placeholder. It draws what is served and decides nothing; the stored bytes are untouched. A
 * blur needs Android 12; on an older system it is drawn as an opaque cover. With [fill] the picture is shown filling
 * the frame and cropped (a grid tile), and the boxes follow the crop.
 */
@Composable
fun CoveredPicture(
  cover: PhotoCover,
  aspect: Double,
  modifier: Modifier = Modifier,
  fill: Boolean = false,
  content: @Composable () -> Unit,
) {
  BoxWithConstraints(modifier.clipToBounds()) {
    val boxes = (cover as? PhotoCover.Served)?.boxes
    if (cover.coversWhole || boxes == null) {
      CoverPlaceholder(Modifier.fillMaxSize())
    } else {
      content()
      val density = LocalDensity.current
      val frameWidth = maxWidth
      val frameHeight = maxHeight
      val frame = Size(constraints.maxWidth.toFloat(), constraints.maxHeight.toFloat())
      coverRects(boxes, aspect, frame.width, frame.height, fill).forEach { rect ->
        val place = Modifier.offset { IntOffset(rect.left.roundToInt(), rect.top.roundToInt()) }
        val size = with(density) { Modifier.size(rect.width.toDp(), rect.height.toDp()) }
        if (rect.blur && Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
          val radius = with(density) { (min(rect.width, rect.height) / BLUR_BOX_DIVISOR).toDp() }
          Box(place.then(size).clipToBounds()) {
            Box(
              Modifier
                .requiredSize(frameWidth, frameHeight)
                .offset { IntOffset(-rect.left.roundToInt(), -rect.top.roundToInt()) }
                .blur(maxOf(radius, BLUR_MIN_DP.dp)),
            ) { content() }
          }
        } else {
          Box(place.then(size).background(CoverFill).testTag("viewer.cover.box"))
        }
      }
    }
  }
}

/** What stands where a picture may not be shown: the boxes are unknown or not all found yet. */
@Composable
fun CoverPlaceholder(modifier: Modifier = Modifier) {
  Box(modifier.background(CoverFill).testTag("viewer.covered"), contentAlignment = Alignment.Center) {
    Icon(
      painterResource(R.drawable.ic_no_photography),
      contentDescription = stringResource(R.string.picture_covered),
      tint = Color.White.copy(alpha = 0.6f),
    )
  }
}
