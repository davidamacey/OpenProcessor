package io.github.davidamacey.cropwright.browse

import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.stringResource
import io.github.davidamacey.cropwright.R

private val FAVOURITES_EMPTY = EmptyText(R.string.favourites_empty_title, R.string.favourites_empty_help)

/** The photos the person marked, newest first. */
@Composable
fun FavouritesScreen(
  browse: BrowseEnvironment,
  onBack: () -> Unit,
  modifier: Modifier = Modifier,
) {
  GridScreen(
    title = stringResource(R.string.favourites_title),
    model = browse.favourites,
    browse = browse,
    empty = FAVOURITES_EMPTY,
    modifier = modifier,
    onBack = onBack,
  )
}
