package io.github.davidamacey.cropwright.browse

import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.CenterAlignedTopAppBar
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.pulltorefresh.PullToRefreshBox
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import io.github.davidamacey.cropwright.R
import io.github.davidamacey.cropwright.core.Photo
import io.github.davidamacey.cropwright.support.UiText

private val TIMELINE_EMPTY = EmptyText(R.string.timeline_empty_title, R.string.timeline_empty_help)

/** The Photos tab: the whole library by month, newest first. */
@Composable
fun TimelineScreen(
  browse: BrowseEnvironment,
  modifier: Modifier = Modifier,
) {
  GridScreen(
    title = stringResource(R.string.tab_photos),
    model = browse.timeline,
    browse = browse,
    empty = TIMELINE_EMPTY,
    modifier = modifier,
  )
}

/**
 * A screen of photos with its four states, pull to refresh, the offline banner and the viewer: the timeline, the
 * favourites and an album are this screen over different runs.
 */
@Composable
fun GridScreen(
  title: String,
  model: GridModel,
  browse: BrowseEnvironment,
  empty: EmptyText,
  modifier: Modifier = Modifier,
  onBack: (() -> Unit)? = null,
) {
  val state by model.state.collectAsStateWithLifecycle()
  val banner by model.banner.collectAsStateWithLifecycle()
  val refreshing by model.refreshing.collectAsStateWithLifecycle()
  var viewing by rememberSaveable { mutableStateOf<Int?>(null) }
  GridContent(
    title = title,
    state = state,
    banner = banner,
    refreshing = refreshing,
    empty = empty,
    sections = model.sections,
    onRefresh = model::refresh,
    onOpen = { viewing = it },
    tile = { photo, onClick ->
      val cover by browse.covers.coverFor(photo?.imageId)
      PhotoTile(photo, browse.loader, cover, onClick)
    },
    modifier = modifier,
    onBack = onBack,
  )
  viewing?.let { start ->
    ViewerDialog(browse = browse, sequence = { model.sequence }, start = start, onClose = { viewing = null })
  }
}

/** What [GridScreen] draws, with nothing behind it: the screenshots and the tests of the four states use it too. */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun GridContent(
  title: String,
  state: BrowseState,
  banner: UiText?,
  refreshing: Boolean,
  empty: EmptyText,
  sections: List<GridSection>,
  onRefresh: () -> Unit,
  onOpen: (flatIndex: Int) -> Unit,
  tile: @Composable (photo: Photo?, onClick: () -> Unit) -> Unit,
  modifier: Modifier = Modifier,
  onBack: (() -> Unit)? = null,
) {
  Scaffold(
    modifier = modifier,
    topBar = {
      CenterAlignedTopAppBar(
        title = { Text(title) },
        navigationIcon = {
          onBack?.let { back ->
            IconButton(onClick = back, modifier = Modifier.testTag("browse.back")) {
              Icon(painterResource(R.drawable.ic_arrow_back), contentDescription = stringResource(R.string.browse_back))
            }
          }
        },
      )
    },
  ) { padding ->
    Box(Modifier.padding(padding)) {
      BrowseStateContent(state = state, empty = empty, onRetry = onRefresh) {
        PullToRefreshBox(isRefreshing = refreshing, onRefresh = onRefresh) {
          Column {
            banner?.let { OfflineBanner(it) }
            PhotoGrid(sections = sections, onOpen = onOpen, tile = tile)
          }
        }
      }
    }
  }
}
