package io.github.davidamacey.cropwright.browse

import android.text.format.DateUtils
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.GridItemSpan
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import io.github.davidamacey.cropwright.R
import io.github.davidamacey.cropwright.core.Photo
import io.github.davidamacey.cropwright.core.PhotoMedia
import io.github.davidamacey.cropwright.core.PictureKind

private const val TILE_MIN_DP = 96
private const val TILE_GAP_DP = 2
private const val SCRIM_ALPHA = 0.55f
private const val ICON_DP = 16

/**
 * The photos of a screen in runs, each run under its heading. A tile is drawn for every photo the core counted;
 * the photo itself is read when its tile first shows, a page at a time, so a library of any size opens at once.
 */
@Composable
fun PhotoGrid(
  sections: List<GridSection>,
  onOpen: (flatIndex: Int) -> Unit,
  tile: @Composable (photo: Photo?, onClick: () -> Unit) -> Unit,
  modifier: Modifier = Modifier,
) {
  LazyVerticalGrid(
    columns = GridCells.Adaptive(TILE_MIN_DP.dp),
    modifier = modifier.fillMaxSize().testTag("timeline.grid"),
    contentPadding = PaddingValues(bottom = 8.dp),
    horizontalArrangement = Arrangement.spacedBy(TILE_GAP_DP.dp),
    verticalArrangement = Arrangement.spacedBy(TILE_GAP_DP.dp),
  ) {
    sections.forEach { section ->
      section.title?.let { title ->
        item(key = "h:${section.key}", span = { GridItemSpan(maxLineSpan) }, contentType = "header") {
          Text(
            text = title.resolve(),
            style = MaterialTheme.typography.titleMedium,
            modifier = Modifier.padding(horizontal = 12.dp, vertical = 12.dp).semantics { heading() },
          )
        }
      }
      items(count = section.pages.size, key = { "${section.key}#$it" }, contentType = { "tile" }) { index ->
        val photo = section.pages.itemAt(index)
        val last = section.pages.total == null && index == section.pages.size - 1
        if (photo == null || last) {
          LaunchedEffect(section, index) { section.pages.ensure(if (last) index + 1 else index) }
        }
        tile(photo) { onOpen(section.offset + index) }
      }
    }
  }
}

/**
 * One photo as a square: its ThumbHash at once, its thumbnail when the core has it, a badge for a video. What the
 * server said to cover is drawn over the picture (the whole tile while it is unknown or pending); the badges stay.
 */
@Composable
fun PhotoTile(
  photo: Photo?,
  loader: PictureLoader,
  cover: PhotoCover,
  onClick: () -> Unit,
  modifier: Modifier = Modifier,
) {
  val base = modifier.aspectRatio(1f).background(MaterialTheme.colorScheme.surfaceVariant)
  if (photo == null) {
    Box(base)
    return
  }
  val description = photo.alt.ifEmpty { stringResource(R.string.photo_fallback_description) }
  Box(
    base
      .testTag("timeline.tile")
      .clickable(onClickLabel = stringResource(R.string.tile_open), onClick = onClick)
      .semantics { contentDescription = description },
  ) {
    CoveredPicture(cover, photo.aspect, Modifier.fillMaxSize(), fill = true) {
      PictureLayers(
        photo.imageId,
        photo.thumbhash,
        PictureKind.THUMBNAIL,
        loader,
        ContentScale.Crop,
        Modifier.fillMaxSize(),
      )
    }
    if (photo.media == PhotoMedia.VIDEO) {
      VideoBadge(photo.durationS, Modifier.align(Alignment.BottomEnd))
    }
    if (photo.favourite) {
      Icon(
        painter = painterResource(R.drawable.ic_favorite),
        contentDescription = stringResource(R.string.favourite_badge),
        tint = Color.White,
        modifier = Modifier.align(Alignment.BottomStart).padding(4.dp).size(ICON_DP.dp),
      )
    }
  }
}

@Composable
private fun VideoBadge(
  durationSeconds: Double?,
  modifier: Modifier = Modifier,
) {
  Row(
    modifier =
      modifier
        .padding(
          4.dp,
        ).clip(MaterialTheme.shapes.small)
        .background(Color.Black.copy(alpha = SCRIM_ALPHA))
        .padding(horizontal = 4.dp),
    verticalAlignment = Alignment.CenterVertically,
  ) {
    Icon(
      painterResource(R.drawable.ic_play_arrow),
      contentDescription = stringResource(R.string.video_badge),
      tint = Color.White,
      modifier = Modifier.size(ICON_DP.dp),
    )
    durationSeconds?.let {
      Text(DateUtils.formatElapsedTime(it.toLong()), style = MaterialTheme.typography.labelSmall, color = Color.White)
    }
  }
}
