package io.github.davidamacey.cropwright.browse

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.material3.CenterAlignedTopAppBar
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.ListItem
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.pulltorefresh.PullToRefreshBox
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.pluralStringResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import io.github.davidamacey.cropwright.R
import io.github.davidamacey.cropwright.core.Album
import io.github.davidamacey.cropwright.core.PictureKind
import io.github.davidamacey.cropwright.core.SharedAlbum
import io.github.davidamacey.cropwright.core.SharedAlbumsInterface
import io.github.davidamacey.cropwright.support.UiText
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.withContext

private val ALBUMS_EMPTY = EmptyText(R.string.albums_empty_title, R.string.albums_empty_help)
private val COVER_SIZE = 56.dp

/**
 * The albums by name, read a page at a time, and below them the albums other people share with the person (read
 * only). Both come from the one sync, so the screen is empty only when neither has anything.
 */
class AlbumsModel(
  private val hub: BrowseHub,
  private val shared: SharedAlbumsInterface,
  scope: CoroutineScope,
) : BrowseModel(hub, scope) {
  var albums: PagedList<Album> by mutableStateOf(PagedList({ _, _ -> emptyList<Album>() to null }, hub.io))
    private set

  var sharedAlbums: PagedList<SharedAlbum> by mutableStateOf(
    PagedList({ _, _ -> emptyList<SharedAlbum>() to null }, hub.io),
  )
    private set

  override suspend fun load(): Int {
    val own = PagedList({ after, limit -> hub.browse.albumsPage(after, limit).let { it.albums to it.next } }, hub.io)
    val others =
      PagedList({ after, limit -> shared.albumsPage(after, limit).let { it.albums to it.next } }, hub.io)
    own.ensure(0)
    others.ensure(0)
    albums = own
    sharedAlbums = others
    return own.size + others.size
  }
}

/**
 * The Albums tab: the favourites first, then the albums, then one of them opened. Back goes up one level before it
 * leaves the tab (predictive back).
 */
@Composable
fun AlbumsScreen(
  browse: BrowseEnvironment,
  modifier: Modifier = Modifier,
) {
  var favourites by rememberSaveable { mutableStateOf(false) }
  var openId by rememberSaveable { mutableStateOf<String?>(null) }
  var openName by rememberSaveable { mutableStateOf("") }
  var openShare by rememberSaveable { mutableStateOf<String?>(null) }
  val id = openId
  BackHandler(enabled = favourites || id != null) {
    favourites = false
    openId = null
    openShare = null
  }
  when {
    favourites -> {
      FavouritesScreen(browse, onBack = { favourites = false }, modifier = modifier)
    }

    id != null -> {
      val share = openShare
      if (share == null) {
        AlbumScreen(browse, id, openName, onBack = { openId = null }, modifier = modifier)
      } else {
        SharedAlbumScreen(browse, share, id, openName, onBack = { openId = null }, modifier = modifier)
      }
    }

    else -> {
      AlbumList(
        browse = browse,
        onFavourites = { favourites = true },
        onAlbum = {
          openId = it.albumId
          openName = it.name
          openShare = null
        },
        onSharedAlbum = {
          openId = it.albumId
          openName = it.name
          openShare = it.shareId
        },
        modifier = modifier,
      )
    }
  }
}

@Composable
private fun AlbumList(
  browse: BrowseEnvironment,
  onFavourites: () -> Unit,
  onAlbum: (Album) -> Unit,
  onSharedAlbum: (SharedAlbum) -> Unit,
  modifier: Modifier = Modifier,
) {
  val model = browse.albums
  val state by model.state.collectAsStateWithLifecycle()
  val banner by model.banner.collectAsStateWithLifecycle()
  val refreshing by model.refreshing.collectAsStateWithLifecycle()
  AlbumsContent(
    state = state,
    banner = banner,
    refreshing = refreshing,
    albums = model.albums,
    sharedAlbums = model.sharedAlbums,
    onRefresh = model::refresh,
    onFavourites = onFavourites,
    onAlbum = onAlbum,
    onSharedAlbum = onSharedAlbum,
    cover = { id -> CoveredAlbumCover(browse, id) },
    sharedCover = { share, id ->
      PictureLayers(
        id,
        null,
        PictureKind.THUMBNAIL,
        browse.sharedPictures(share),
        ContentScale.Crop,
        Modifier.size(COVER_SIZE),
      )
    },
    modifier = modifier,
  )
}

/** An album's cover: the cover photo's thumbnail with the server's covers drawn over it, as in every grid. */
@Composable
private fun CoveredAlbumCover(
  browse: BrowseEnvironment,
  imageId: String,
) {
  val cover by browse.covers.coverFor(imageId)
  val aspect by produceState(0.0, imageId) {
    value =
      withContext(browse.hub.io) {
        browse.hub.browse
          .photo(imageId)
          ?.aspect ?: 0.0
      }
  }
  CoveredPicture(cover, aspect, Modifier.size(COVER_SIZE), fill = true) {
    PictureLayers(imageId, null, PictureKind.THUMBNAIL, browse.loader, ContentScale.Crop, Modifier.fillMaxSize())
  }
}

/** What the Albums tab draws, with nothing behind it: the screenshots use it too. */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun AlbumsContent(
  state: BrowseState,
  banner: UiText?,
  refreshing: Boolean,
  albums: PagedList<Album>,
  sharedAlbums: PagedList<SharedAlbum>,
  onRefresh: () -> Unit,
  onFavourites: () -> Unit,
  onAlbum: (Album) -> Unit,
  onSharedAlbum: (SharedAlbum) -> Unit,
  cover: @Composable (coverImageId: String) -> Unit,
  sharedCover: @Composable (shareId: String, coverImageId: String) -> Unit,
  modifier: Modifier = Modifier,
) {
  Scaffold(
    modifier = modifier,
    topBar = { CenterAlignedTopAppBar(title = { Text(stringResource(R.string.tab_albums)) }) },
  ) { padding ->
    Box(Modifier.padding(padding)) {
      // No albums is still a screen with the favourites on it: only a failure or the first read replaces it.
      val shown = if (state is BrowseState.Empty) BrowseState.Content else state
      BrowseStateContent(state = shown, empty = ALBUMS_EMPTY, onRetry = onRefresh) {
        PullToRefreshBox(isRefreshing = refreshing, onRefresh = onRefresh) {
          Column {
            banner?.let { OfflineBanner(it) }
            AlbumRows(
              albums,
              sharedAlbums,
              cover,
              sharedCover,
              onFavourites,
              onAlbum,
              onSharedAlbum,
              empty = state is BrowseState.Empty,
            )
          }
        }
      }
    }
  }
}

@Composable
private fun AlbumRows(
  albums: PagedList<Album>,
  sharedAlbums: PagedList<SharedAlbum>,
  cover: @Composable (coverImageId: String) -> Unit,
  sharedCover: @Composable (shareId: String, coverImageId: String) -> Unit,
  onFavourites: () -> Unit,
  onAlbum: (Album) -> Unit,
  onSharedAlbum: (SharedAlbum) -> Unit,
  empty: Boolean,
) {
  LazyColumn(Modifier.testTag("albums.list")) {
    item(key = "favourites") {
      ListItem(
        leadingContent = {
          Icon(
            painter = painterResource(R.drawable.ic_favorite),
            contentDescription = null,
            modifier = Modifier.size(COVER_SIZE).padding(16.dp),
          )
        },
        modifier = Modifier.clickable(onClick = onFavourites).testTag("albums.favourites"),
      ) { Text(stringResource(R.string.favourites_title)) }
    }
    if (empty) {
      item(key = "empty") {
        Column(Modifier.padding(16.dp).testTag("albums.empty")) {
          Text(stringResource(R.string.albums_empty_title), style = MaterialTheme.typography.titleMedium)
          Text(stringResource(R.string.albums_empty_help), style = MaterialTheme.typography.bodyLarge)
        }
      }
    }
    items(count = albums.size, key = { albums.itemAt(it)?.albumId ?: "#$it" }) { index ->
      val album = albums.itemAt(index)
      if (index == albums.size - 1) LaunchedEffect(albums, index) { albums.ensure(index + 1) }
      if (album != null) AlbumRow(album, cover, onClick = { onAlbum(album) })
    }
    if (sharedAlbums.size > 0) {
      item(key = "shared-header") {
        Text(
          text = stringResource(R.string.shared_albums_header),
          style = MaterialTheme.typography.titleMedium,
          modifier =
            Modifier
              .padding(horizontal = 16.dp, vertical = 12.dp)
              .semantics { heading() }
              .testTag("shared.header"),
        )
      }
      items(count = sharedAlbums.size, key = { sharedAlbums.itemAt(it)?.rowId ?: "#shared$it" }) { index ->
        val album = sharedAlbums.itemAt(index)
        if (index == sharedAlbums.size - 1) LaunchedEffect(sharedAlbums, index) { sharedAlbums.ensure(index + 1) }
        if (album != null) SharedAlbumRow(album, sharedCover, onClick = { onSharedAlbum(album) })
      }
    }
  }
}

/** One album another person shares: its cover, its name, how many photos, and who shares it. Opens read-only. */
@Composable
private fun SharedAlbumRow(
  album: SharedAlbum,
  cover: @Composable (shareId: String, coverImageId: String) -> Unit,
  onClick: () -> Unit,
) {
  val photos = album.count.coerceIn(0L, Int.MAX_VALUE.toLong()).toInt()
  ListItem(
    supportingContent = {
      Column {
        Text(pluralStringResource(R.plurals.album_photo_count, photos, photos))
        album.sharedBy?.takeIf { it.isNotEmpty() }?.let { Text(stringResource(R.string.shared_by, it)) }
      }
    },
    leadingContent = {
      Box(
        Modifier
          .size(COVER_SIZE)
          .clip(MaterialTheme.shapes.small)
          .background(MaterialTheme.colorScheme.surfaceVariant),
      ) {
        album.coverImageId?.let { cover(album.shareId, it) }
      }
    },
    modifier = Modifier.clickable(onClick = onClick).testTag("shared.row"),
  ) { Text(album.name) }
}

@Composable
private fun AlbumRow(
  album: Album,
  cover: @Composable (coverImageId: String) -> Unit,
  onClick: () -> Unit,
) {
  val photos = album.count.coerceIn(0L, Int.MAX_VALUE.toLong()).toInt()
  ListItem(
    supportingContent = {
      Text(pluralStringResource(R.plurals.album_photo_count, photos, photos))
    },
    leadingContent = {
      Box(
        Modifier
          .size(COVER_SIZE)
          .clip(MaterialTheme.shapes.small)
          .background(MaterialTheme.colorScheme.surfaceVariant),
      ) {
        album.coverImageId?.let { cover(it) }
      }
    },
    modifier = Modifier.clickable(onClick = onClick).testTag("albums.row"),
  ) { Text(album.name) }
}
