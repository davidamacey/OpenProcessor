package io.github.davidamacey.cropwright.browse

import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.ui.Modifier
import io.github.davidamacey.cropwright.R

private val ALBUM_EMPTY = EmptyText(R.string.album_empty_title, R.string.album_empty_help)

/** One album's photos in the order the server serves them. */
@Composable
fun AlbumScreen(
  browse: BrowseEnvironment,
  albumId: String,
  name: String,
  onBack: () -> Unit,
  modifier: Modifier = Modifier,
) {
  val scope = rememberCoroutineScope()
  val model = remember(albumId) { browse.albumGrid(albumId, scope).also { it.start() } }
  GridScreen(title = name, model = model, browse = browse, empty = ALBUM_EMPTY, modifier = modifier, onBack = onBack)
}
