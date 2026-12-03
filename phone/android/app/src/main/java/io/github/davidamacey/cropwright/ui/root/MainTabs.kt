package io.github.davidamacey.cropwright.ui.root

import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.material3.adaptive.navigationsuite.NavigationSuiteScaffold
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.Density
import androidx.navigation.NavDestination.Companion.hasRoute
import androidx.navigation.NavGraph.Companion.findStartDestination
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.currentBackStackEntryAsState
import androidx.navigation.compose.rememberNavController
import io.github.davidamacey.cropwright.R

/**
 * The navigation every later lane fills: Photos, Albums, Backup and Settings. A bottom bar on a phone and a
 * rail on a wider window (`NavigationSuiteScaffold`); each tab keeps its own back stack, and the system back
 * (predictive back included) returns to the first tab before it leaves the app.
 * https://developer.android.com/develop/ui/compose/components/navigation-bar
 */
@Composable
fun MainTabs(
  settings: @Composable () -> Unit,
  modifier: Modifier = Modifier,
  photos: @Composable () -> Unit = {
    PlaceholderScreen(R.string.tab_photos, R.drawable.ic_photo_library, R.string.photos_placeholder)
  },
  albums: @Composable () -> Unit = {
    PlaceholderScreen(R.string.tab_albums, R.drawable.ic_photo_album, R.string.albums_placeholder)
  },
) {
  val navController = rememberNavController()
  val entry = navController.currentBackStackEntryAsState().value
  NavigationSuiteScaffold(
    modifier = modifier,
    navigationSuiteItems = {
      MainDestination.entries.forEach { destination ->
        val selected =
          entry?.destination?.hasRoute(destination.route::class) ?: (destination == MainDestination.Photos)
        item(
          selected = selected,
          onClick = {
            navController.navigate(destination.route) {
              popUpTo(navController.graph.findStartDestination().id) { saveState = true }
              launchSingleTop = true
              restoreState = true
            }
          },
          icon = { Icon(painterResource(destination.icon), contentDescription = null) },
          label = { TabLabel(stringResource(destination.label)) },
        )
      }
    },
  ) {
    NavHost(navController = navController, startDestination = PhotosRoute) {
      composable<PhotosRoute> { photos() }
      composable<AlbumsRoute> { albums() }
      composable<BackupRoute> {
        PlaceholderScreen(R.string.tab_backup, R.drawable.ic_cloud_upload, R.string.backup_placeholder)
      }
      composable<SettingsRoute> { settings() }
    }
  }
}

/** The largest font scale a tab label grows to: at 200 percent four labels no longer fit a 360 dp bar in one line. */
private const val MAX_TAB_LABEL_FONT_SCALE = 1.3f

/**
 * A tab's label. The bar's four labels are capped in size (the rest of the app scales fully) so that a word is
 * never broken across lines; TalkBack still reads the full label.
 */
@Composable
private fun TabLabel(text: String) {
  val density = LocalDensity.current
  CompositionLocalProvider(
    LocalDensity provides Density(density.density, minOf(density.fontScale, MAX_TAB_LABEL_FONT_SCALE)),
  ) {
    Text(text, maxLines = 1, softWrap = false)
  }
}
