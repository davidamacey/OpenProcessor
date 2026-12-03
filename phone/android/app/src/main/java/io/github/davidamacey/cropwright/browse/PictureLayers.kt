package io.github.davidamacey.cropwright.browse

import android.graphics.Bitmap
import androidx.compose.foundation.Image
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import io.github.davidamacey.cropwright.core.PictureKind

/**
 * A photo's picture in layers: what is already known (a smaller picture in memory, else the ThumbHash), then the
 * picture itself when the core has it. A failed fetch leaves the first layer in place; [showFailure] adds the
 * sentence the core served.
 */
@Composable
fun PictureLayers(
  imageId: String,
  thumbhash: String?,
  kind: PictureKind,
  loader: PictureLoader,
  contentScale: ContentScale,
  modifier: Modifier = Modifier,
  fallback: PictureKind? = null,
  showFailure: Boolean = false,
) {
  val placeholder = remember(thumbhash) { thumbhash?.let { loader.placeholderFor(it) } }
  val picture by produceState<Picture<Bitmap>?>(
    initialValue = loader.cached(imageId, kind)?.let { Picture.Ready(it) },
    imageId,
    kind,
  ) {
    value = loader.load(imageId, kind)
  }
  Box(modifier) {
    val behind = fallback?.let { loader.cached(imageId, it) } ?: placeholder
    behind?.let {
      Image(
        it.asImageBitmap(),
        contentDescription = null,
        modifier = Modifier.fillMaxSize(),
        contentScale = contentScale,
      )
    }
    when (val loaded = picture) {
      is Picture.Ready -> {
        Image(
          loaded.image.asImageBitmap(),
          contentDescription = null,
          modifier = Modifier.fillMaxSize(),
          contentScale = contentScale,
        )
      }

      is Picture.Failed -> {
        if (showFailure) OfflineBanner(loaded.sentence, Modifier.align(Alignment.BottomCenter))
      }

      Picture.Withdrawn, null -> {
        Unit
      }
    }
  }
}
