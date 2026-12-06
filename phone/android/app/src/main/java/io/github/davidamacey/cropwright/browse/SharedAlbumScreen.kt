package io.github.davidamacey.cropwright.browse

import android.graphics.Bitmap
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.GridItemSpan
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.pager.HorizontalPager
import androidx.compose.foundation.pager.rememberPagerState
import androidx.compose.material3.CenterAlignedTopAppBar
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.pulltorefresh.PullToRefreshBox
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshotFlow
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import io.github.davidamacey.cropwright.R
import io.github.davidamacey.cropwright.core.PictureKind
import io.github.davidamacey.cropwright.core.SharedAlbum
import io.github.davidamacey.cropwright.core.SharedPhoto

private val SHARED_ALBUM_EMPTY = EmptyText(R.string.album_empty_title, R.string.shared_album_empty_help)
private const val TILE_MIN_DP = 96
private const val TILE_GAP_DP = 2
private const val READ_AHEAD = 3
private const val SCRIM_ALPHA = 0.55f

/**
 * The photos of one album another person shares, in the album's own order, with the fields the share lets out.
 * Read only: nothing here marks, moves or deletes a photo. When the owner stops sharing the album the screen
 * leaves; a photo the owner withdrew leaves the open viewer.
 */
@Composable
fun SharedAlbumScreen(
  browse: BrowseEnvironment,
  shareId: String,
  albumId: String,
  name: String,
  onBack: () -> Unit,
  modifier: Modifier = Modifier,
) {
  val scope = rememberCoroutineScope()
  val model =
    remember(shareId, albumId) {
      browse.sharedAlbum(shareId, albumId, scope)?.also { it.start() }
    }
  if (model == null) {
    LaunchedEffect(Unit) { onBack() }
    return
  }
  if (model.gone) LaunchedEffect(Unit) { onBack() }
  val state by model.state.collectAsStateWithLifecycle()
  val banner by model.banner.collectAsStateWithLifecycle()
  val refreshing by model.refreshing.collectAsStateWithLifecycle()
  var viewing by rememberSaveable { mutableStateOf<Int?>(null) }
  val source = remember(shareId) { browse.sharedPictures(shareId) }
  SharedAlbumContent(
    title = name,
    state = state,
    banner = banner,
    refreshing = refreshing,
    photos = model.photos,
    sharedBy = model.album.sharedBy,
    onRefresh = model::refresh,
    onOpen = { viewing = it },
    onBack = onBack,
    tile = { photo, onClick -> SharedTile(photo, source, onClick) },
    modifier = modifier,
  )
  viewing?.let { start ->
    SharedViewerDialog(photos = { model.photos }, start = start, source = source, onClose = { viewing = null })
  }
}

/** What [SharedAlbumScreen] draws, with nothing behind it. */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun SharedAlbumContent(
  title: String,
  state: BrowseState,
  banner: io.github.davidamacey.cropwright.support.UiText?,
  refreshing: Boolean,
  photos: PagedList<SharedPhoto>,
  sharedBy: String?,
  onRefresh: () -> Unit,
  onOpen: (index: Int) -> Unit,
  onBack: () -> Unit,
  tile: @Composable (photo: SharedPhoto?, onClick: () -> Unit) -> Unit,
  modifier: Modifier = Modifier,
) {
  Scaffold(
    modifier = modifier,
    topBar = {
      CenterAlignedTopAppBar(
        title = { Text(title) },
        navigationIcon = {
          IconButton(onClick = onBack, modifier = Modifier.testTag("browse.back")) {
            Icon(painterResource(R.drawable.ic_arrow_back), contentDescription = stringResource(R.string.browse_back))
          }
        },
      )
    },
  ) { padding ->
    Box(Modifier.padding(padding)) {
      BrowseStateContent(state = state, empty = SHARED_ALBUM_EMPTY, onRetry = onRefresh) {
        PullToRefreshBox(isRefreshing = refreshing, onRefresh = onRefresh) {
          Column {
            banner?.let { OfflineBanner(it) }
            SharedPhotoGrid(photos, sharedBy, onOpen, tile)
          }
        }
      }
    }
  }
}

@Composable
private fun SharedPhotoGrid(
  photos: PagedList<SharedPhoto>,
  sharedBy: String?,
  onOpen: (index: Int) -> Unit,
  tile: @Composable (photo: SharedPhoto?, onClick: () -> Unit) -> Unit,
) {
  LazyVerticalGrid(
    columns = GridCells.Adaptive(TILE_MIN_DP.dp),
    modifier = Modifier.fillMaxSize().testTag("shared.grid"),
    contentPadding = PaddingValues(bottom = 8.dp),
    horizontalArrangement = Arrangement.spacedBy(TILE_GAP_DP.dp),
    verticalArrangement = Arrangement.spacedBy(TILE_GAP_DP.dp),
  ) {
    items(count = photos.size, key = { photos.itemAt(it)?.imageId ?: "#$it" }) { index ->
      val photo = photos.itemAt(index)
      if (photo == null || index == photos.size - 1) {
        LaunchedEffect(photos, index) { photos.ensure(index + 1) }
      }
      tile(photo) { onOpen(index) }
    }
    if (!sharedBy.isNullOrEmpty()) {
      item(span = { GridItemSpan(maxLineSpan) }) {
        Text(
          text = stringResource(R.string.shared_by, sharedBy),
          style = MaterialTheme.typography.bodyMedium,
          modifier = Modifier.padding(16.dp),
        )
      }
    }
  }
}

/** One shared photo as a square: its ThumbHash at once, its thumbnail when the core has it. */
@Composable
private fun SharedTile(
  photo: SharedPhoto?,
  source: PictureLoader,
  onClick: () -> Unit,
) {
  val base = Modifier.aspectRatio(1f).background(MaterialTheme.colorScheme.surfaceVariant)
  if (photo == null) {
    Box(base)
    return
  }
  val description = photo.alt.ifEmpty { stringResource(R.string.photo_fallback_description) }
  Box(
    base
      .testTag("shared.tile")
      .clickable(onClickLabel = stringResource(R.string.tile_open), onClick = onClick)
      .semantics { contentDescription = description },
  ) {
    PictureLayers(
      photo.imageId,
      photo.thumbhash,
      PictureKind.THUMBNAIL,
      source,
      ContentScale.Crop,
      Modifier.fillMaxSize(),
    )
  }
}

/** Swipe between a shared album's photos: each page is the preview, which can be zoomed. */
@Composable
fun SharedViewerDialog(
  photos: () -> PagedList<SharedPhoto>,
  start: Int,
  source: PictureLoader,
  onClose: () -> Unit,
) {
  Dialog(
    onDismissRequest = onClose,
    properties = DialogProperties(usePlatformDefaultWidth = false, decorFitsSystemWindows = false),
  ) {
    SharedViewer(photos, start, source, onClose)
  }
}

@Composable
private fun SharedViewer(
  photos: () -> PagedList<SharedPhoto>,
  start: Int,
  source: PictureLoader,
  onClose: () -> Unit,
) {
  val pager = rememberPagerState(initialPage = start) { photos().size }
  LaunchedEffect(pager) {
    snapshotFlow { pager.settledPage }.collect { photos().ensure(it + READ_AHEAD) }
  }
  Box(Modifier.fillMaxSize().background(Color.Black).testTag("shared.viewer")) {
    HorizontalPager(
      state = pager,
      modifier = Modifier.fillMaxSize(),
      key = { page -> photos().itemAt(page)?.imageId ?: page },
    ) { page ->
      photos().itemAt(page)?.let { photo ->
        val zoom = remember(photo.imageId) { ZoomState() }
        Box(Modifier.fillMaxSize().zoomable(zoom)) {
          PictureLayers(
            imageId = photo.imageId,
            thumbhash = photo.thumbhash,
            kind = PictureKind.PREVIEW,
            loader = source,
            contentScale = ContentScale.Fit,
            modifier = Modifier.fillMaxSize(),
            fallback = PictureKind.THUMBNAIL,
            showFailure = true,
          )
        }
      }
    }
    Column(
      Modifier.fillMaxSize().windowInsetsPadding(WindowInsets.safeDrawing),
      verticalArrangement = Arrangement.SpaceBetween,
    ) {
      IconButton(
        onClick = onClose,
        modifier = Modifier.background(Color.Black.copy(alpha = SCRIM_ALPHA)).testTag("shared.viewer.close"),
      ) {
        Icon(
          painterResource(R.drawable.ic_arrow_back),
          contentDescription = stringResource(R.string.viewer_close),
          tint = Color.White,
        )
      }
      photos().itemAt(pager.currentPage)?.let { SharedCaption(it) }
    }
  }
}

/** What the share lets out of the photo on screen: its alt text, its place and its date. */
@Composable
private fun SharedCaption(photo: SharedPhoto) {
  val lines = listOfNotNull(photo.alt.takeIf { it.isNotEmpty() }, photo.place, photo.takenLocal?.take(DATE_LENGTH))
  if (lines.isEmpty()) return
  Column(
    Modifier
      .fillMaxWidth()
      .background(
        Color.Black.copy(alpha = SCRIM_ALPHA),
      ).padding(12.dp)
      .clip(MaterialTheme.shapes.small),
  ) {
    lines.forEach { Text(it, color = Color.White, style = MaterialTheme.typography.bodyMedium) }
  }
}

private const val DATE_LENGTH = 10
