package io.github.davidamacey.cropwright.browse

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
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
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.pluralStringResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import io.github.davidamacey.cropwright.R
import io.github.davidamacey.cropwright.core.Album
import io.github.davidamacey.cropwright.core.PictureKind
import io.github.davidamacey.cropwright.support.UiText
import kotlinx.coroutines.CoroutineScope

private val ALBUMS_EMPTY = EmptyText(R.string.albums_empty_title, R.string.albums_empty_help)
private val COVER_SIZE = 56.dp

/** The albums by name, read a page at a time. */
class AlbumsModel(
  private val hub: BrowseHub,
  scope: CoroutineScope,
) : BrowseModel(hub, scope) {
  var albums: PagedList<Album> by mutableStateOf(PagedList({ _, _ -> emptyList<Album>() to null }, hub.io))
    private set

  override suspend fun load(): Int {
    val fresh = PagedList({ after, limit -> hub.browse.albumsPage(after, limit).let { it.albums to it.next } }, hub.io)
    fresh.ensure(0)
    albums = fresh
    return fresh.size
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
  val id = openId
  BackHandler(enabled = favourites || id != null) {
    favourites = false
    openId = null
  }
  when {
    favourites -> {
      FavouritesScreen(browse, onBack = { favourites = false }, modifier = modifier)
    }

    id != null -> {
      AlbumScreen(browse, id, openName, onBack = { openId = null }, modifier = modifier)
    }

    else -> {
      AlbumList(
        browse = browse,
        onFavourites = { favourites = true },
        onAlbum = {
          openId = it.albumId
          openName = it.name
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
    onRefresh = model::refresh,
    onFavourites = onFavourites,
    onAlbum = onAlbum,
    cover = { id ->
      PictureLayers(id, null, PictureKind.THUMBNAIL, browse.loader, ContentScale.Crop, Modifier.size(COVER_SIZE))
    },
    modifier = modifier,
  )
}

/** What the Albums tab draws, with nothing behind it: the screenshots use it too. */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun AlbumsContent(
  state: BrowseState,
  banner: UiText?,
  refreshing: Boolean,
  albums: PagedList<Album>,
  onRefresh: () -> Unit,
  onFavourites: () -> Unit,
  onAlbum: (Album) -> Unit,
  cover: @Composable (coverImageId: String) -> Unit,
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
            AlbumRows(albums, cover, onFavourites, onAlbum, empty = state is BrowseState.Empty)
          }
        }
      }
    }
  }
}

@Composable
private fun AlbumRows(
  albums: PagedList<Album>,
  cover: @Composable (coverImageId: String) -> Unit,
  onFavourites: () -> Unit,
  onAlbum: (Album) -> Unit,
  empty: Boolean,
) {
  LazyColumn(Modifier.testTag("albums.list")) {
    item(key = "favourites") {
      ListItem(
        headlineContent = { Text(stringResource(R.string.favourites_title)) },
        leadingContent = {
          Icon(
            painter = painterResource(R.drawable.ic_favorite),
            contentDescription = null,
            modifier = Modifier.size(COVER_SIZE).padding(16.dp),
          )
        },
        modifier = Modifier.clickable(onClick = onFavourites).testTag("albums.favourites"),
      )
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
  }
}

@Composable
private fun AlbumRow(
  album: Album,
  cover: @Composable (coverImageId: String) -> Unit,
  onClick: () -> Unit,
) {
  val photos = album.count.coerceIn(0L, Int.MAX_VALUE.toLong()).toInt()
  ListItem(
    headlineContent = { Text(album.name) },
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
  )
}
