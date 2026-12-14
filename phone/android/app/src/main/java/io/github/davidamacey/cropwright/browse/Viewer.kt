package io.github.davidamacey.cropwright.browse

import android.graphics.Bitmap
import android.text.format.Formatter
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.pager.HorizontalPager
import androidx.compose.foundation.pager.rememberPagerState
import androidx.compose.material3.Button
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.snapshotFlow
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import io.github.davidamacey.cropwright.R
import io.github.davidamacey.cropwright.core.Photo
import io.github.davidamacey.cropwright.core.PhotoMedia
import io.github.davidamacey.cropwright.core.PictureKind

private const val NEIGHBOURS_READ_AHEAD = 3
private const val SCRIM_ALPHA = 0.55f

/**
 * Swipe between photos. Each page shows its preview (its ThumbHash or thumbnail first); the stored original is
 * shown when the person asks, or at once for an HDR photo on an unmetered network, and then the window goes to
 * HDR colour mode. A pinch or a double tap zooms the picture; a zoomed picture takes the drag, an unzoomed one
 * leaves it to the pager. A photo the store withdraws closes the viewer.
 */
@Composable
fun Viewer(
  model: ViewerModel,
  sequence: () -> PhotoSequence,
  start: Int,
  loader: PictureLoader,
  onClose: () -> Unit,
  modifier: Modifier = Modifier,
) {
  val state by model.state.collectAsStateWithLifecycle()
  val pager = rememberPagerState(initialPage = start) { sequence().size }
  LaunchedEffect(pager) {
    snapshotFlow { pager.settledPage }.collect { page ->
      sequence().ensure(page + NEIGHBOURS_READ_AHEAD)
      sequence().photoAt(page)?.let(model::show)
    }
  }
  LaunchedEffect(state.closed) { if (state.closed) onClose() }
  HdrWindowEffect(state.hdrWindow)
  Box(modifier.fillMaxSize().background(Color.Black).testTag("viewer")) {
    HorizontalPager(state = pager, modifier = Modifier.fillMaxSize(), key = { page ->
      sequence().photoAt(page)?.imageId
        ?: page
    }) { page ->
      sequence().photoAt(page)?.let { photo -> ViewerPage(photo, state, loader, onNeedCover = model::ensureCover) }
    }
    ViewerChrome(
      state = state,
      onClose = onClose,
      onFavourite = model::toggleFavourite,
      onInfo = model::openInfo,
      onShowOriginal = model::showOriginal,
      onPlayMotion = model::playMotion,
      modifier = Modifier.fillMaxSize(),
    )
    if (state.info != InfoState.Hidden) {
      InfoSheet(state.info, onDismiss = model::closeInfo, onRetry = model::openInfo)
    }
  }
}

@Composable
private fun ViewerPage(
  photo: Photo,
  state: ViewerState,
  loader: PictureLoader,
  onNeedCover: (String) -> Unit,
) {
  LaunchedEffect(photo.imageId) { onNeedCover(photo.imageId) }
  val cover = state.coverOf(photo.imageId)
  val onThisPhoto = state.photo?.imageId == photo.imageId
  val original = (state.original as? OriginalState.Ready)?.takeIf { onThisPhoto }
  val motion = (state.motion as? OriginalState.Ready)?.takeIf { onThisPhoto }
  val zoom = remember(photo.imageId) { ZoomState() }
  Box(Modifier.fillMaxSize().zoomable(zoom).testTag("viewer.page")) {
    // A video's original is played, never decoded as a picture; a Live Photo plays its motion clip over its still.
    // A clip has no boxes of its own here, so it is played only while nothing of the photo is covered.
    val clip = (if (photo.media == PhotoMedia.VIDEO) original else motion)?.takeIf { !cover.coversAnything }
    CoveredPicture(cover, photo.aspect, Modifier.fillMaxSize()) {
      PhotoStill(photo, original?.takeIf { clip == null && photo.media != PhotoMedia.VIDEO }, loader)
    }
    if (clip != null) VideoPlayer(clip.path, Modifier.fillMaxSize().testTag("viewer.player"))
  }
}

/** A photo's picture: its preview, and over it the stored original once that has been fetched. */
@Composable
private fun PhotoStill(
  photo: Photo,
  original: OriginalState.Ready?,
  loader: PictureLoader,
) {
  Box(Modifier.fillMaxSize()) {
    PictureLayers(
      imageId = photo.imageId,
      thumbhash = photo.thumbhash,
      kind = PictureKind.PREVIEW,
      loader = loader,
      contentScale = ContentScale.Fit,
      modifier = Modifier.fillMaxSize(),
      fallback = PictureKind.THUMBNAIL,
      showFailure = true,
    )
    if (original != null) {
      val bitmap by produceState<Bitmap?>(null, original.path) { value = loader.open(original.path) }
      bitmap?.let {
        Image(
          bitmap = it.asImageBitmap(),
          contentDescription = photo.alt,
          modifier = Modifier.fillMaxSize().testTag("viewer.original.image"),
          contentScale = ContentScale.Fit,
        )
      }
    }
  }
}

/** The bars over the photo: close, favourite and info above; the original's button or progress below. */
@Composable
fun ViewerChrome(
  state: ViewerState,
  onClose: () -> Unit,
  onFavourite: () -> Unit,
  onInfo: () -> Unit,
  onShowOriginal: () -> Unit,
  onPlayMotion: () -> Unit,
  modifier: Modifier = Modifier,
) {
  Column(modifier.windowInsetsPadding(WindowInsets.safeDrawing), verticalArrangement = Arrangement.SpaceBetween) {
    Row(
      Modifier.fillMaxWidth().background(Color.Black.copy(alpha = SCRIM_ALPHA)),
      verticalAlignment = Alignment.CenterVertically,
    ) {
      IconButton(onClick = onClose, modifier = Modifier.testTag("viewer.close")) {
        Icon(
          painterResource(R.drawable.ic_arrow_back),
          contentDescription = stringResource(R.string.viewer_close),
          tint = Color.White,
        )
      }
      Box(Modifier.weight(1f))
      val favourite = state.photo?.favourite == true
      IconButton(onClick = onFavourite, modifier = Modifier.testTag("viewer.favourite")) {
        Icon(
          painterResource(if (favourite) R.drawable.ic_favorite else R.drawable.ic_favorite_border),
          contentDescription =
            stringResource(
              if (favourite) R.string.viewer_favourite_remove else R.string.viewer_favourite_add,
            ),
          tint = Color.White,
        )
      }
      IconButton(onClick = onInfo, modifier = Modifier.testTag("viewer.info")) {
        Icon(
          painterResource(R.drawable.ic_info),
          contentDescription = stringResource(R.string.viewer_info),
          tint = Color.White,
        )
      }
    }
    OriginalBar(state, onShowOriginal, onPlayMotion)
  }
}

@Composable
private fun OriginalBar(
  state: ViewerState,
  onShowOriginal: () -> Unit,
  onPlayMotion: () -> Unit,
) {
  val context = LocalContext.current
  Column(
    Modifier.fillMaxWidth().background(Color.Black.copy(alpha = SCRIM_ALPHA)).padding(12.dp),
    verticalArrangement = Arrangement.spacedBy(8.dp),
  ) {
    state.issue?.let { Text(it.resolve(), color = Color.White, modifier = Modifier.testTag("viewer.issue")) }
    val clipsWithheld = state.photo?.let { state.coverOf(it.imageId).coversAnything } == true
    when (val original = state.original) {
      OriginalState.Idle -> {
        val info = state.info as? InfoState.Loaded
        if (state.photo?.media == PhotoMedia.VIDEO && clipsWithheld) {
          ClipsWithheld()
        } else if (state.photo?.media == PhotoMedia.VIDEO) {
          Button(onClick = onShowOriginal, modifier = Modifier.testTag("viewer.play")) {
            Icon(painterResource(R.drawable.ic_play_arrow), contentDescription = null)
            Text(stringResource(R.string.viewer_play_video), Modifier.padding(start = 8.dp))
          }
        } else {
          Button(onClick = onShowOriginal, modifier = Modifier.testTag("viewer.original")) {
            Icon(painterResource(R.drawable.ic_download), contentDescription = null)
            Text(
              text =
                info?.let {
                  stringResource(
                    R.string.viewer_show_original_size,
                    Formatter.formatFileSize(context, it.info.fileSizeBytes.toLong()),
                  )
                }
                  ?: stringResource(R.string.viewer_show_original),
              modifier = Modifier.padding(start = 8.dp),
            )
          }
        }
      }

      is OriginalState.Loading -> {
        val total = original.totalBytes
        Text(
          text =
            if (total == null) {
              stringResource(
                R.string.viewer_original_loading,
                Formatter.formatFileSize(context, original.doneBytes.toLong()),
              )
            } else {
              stringResource(
                R.string.viewer_original_loading_of,
                Formatter.formatFileSize(context, original.doneBytes.toLong()),
                Formatter.formatFileSize(context, total.toLong()),
              )
            },
          color = Color.White,
          modifier = Modifier.testTag("viewer.original.loading"),
        )
        if (total == null || total == 0uL) {
          LinearProgressIndicator(Modifier.fillMaxWidth())
        } else {
          LinearProgressIndicator(progress = {
            original.doneBytes.toFloat() / total.toFloat()
          }, modifier = Modifier.fillMaxWidth())
        }
      }

      is OriginalState.Ready -> {
        Text(
          stringResource(
            R.string.viewer_original_shown,
            Formatter.formatFileSize(context, original.sizeBytes.toLong()),
          ),
          color = Color.White,
          style = MaterialTheme.typography.labelLarge,
          modifier = Modifier.testTag("viewer.original.shown"),
        )
      }

      is OriginalState.Failed -> {
        Surface(color = MaterialTheme.colorScheme.errorContainer) {
          Text(original.sentence.resolve(), modifier = Modifier.padding(8.dp).testTag("viewer.original.failed"))
        }
        Button(onClick = onShowOriginal) { Text(stringResource(R.string.try_again)) }
      }
    }
    if (state.photo?.media == PhotoMedia.LIVE) {
      if (clipsWithheld) ClipsWithheld() else MotionBar(state.motion, onPlayMotion)
    }
  }
}

/** Why there is no play button: the clip has no boxes of its own, so it is not played while something is covered. */
@Composable
private fun ClipsWithheld() {
  Text(
    stringResource(R.string.viewer_clips_withheld),
    color = Color.White,
    modifier = Modifier.testTag("viewer.clips.withheld"),
  )
}

/** A Live Photo's motion clip: the button that fetches and plays it, its progress, or why it did not come. */
@Composable
private fun MotionBar(
  motion: OriginalState,
  onPlayMotion: () -> Unit,
) {
  when (motion) {
    OriginalState.Idle -> {
      Button(onClick = onPlayMotion, modifier = Modifier.testTag("viewer.motion")) {
        Icon(painterResource(R.drawable.ic_play_arrow), contentDescription = null)
        Text(stringResource(R.string.viewer_play_live), Modifier.padding(start = 8.dp))
      }
    }

    is OriginalState.Loading -> {
      Text(
        stringResource(R.string.viewer_motion_loading),
        color = Color.White,
        modifier = Modifier.testTag("viewer.motion.loading"),
      )
      LinearProgressIndicator(Modifier.fillMaxWidth())
    }

    is OriginalState.Ready -> {}

    is OriginalState.Failed -> {
      Surface(color = MaterialTheme.colorScheme.errorContainer) {
        Text(motion.sentence.resolve(), modifier = Modifier.padding(8.dp).testTag("viewer.motion.failed"))
      }
      Button(onClick = onPlayMotion) { Text(stringResource(R.string.try_again)) }
    }
  }
}
