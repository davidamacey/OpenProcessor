package io.github.davidamacey.cropwright.ui.root

import androidx.annotation.DrawableRes
import androidx.annotation.StringRes
import io.github.davidamacey.cropwright.R
import kotlinx.serialization.Serializable

/** The routes of the four tabs; type-safe Navigation Compose routes (a later lane adds its screens below its tab). */
@Serializable object PhotosRoute

@Serializable object AlbumsRoute

@Serializable object BackupRoute

@Serializable object SettingsRoute

/** The tabs of the shell, in the order of the iPhone app. */
enum class MainDestination(
  val route: Any,
  @StringRes val label: Int,
  @DrawableRes val icon: Int,
) {
  Photos(PhotosRoute, R.string.tab_photos, R.drawable.ic_photo_library),
  Albums(AlbumsRoute, R.string.tab_albums, R.drawable.ic_photo_album),
  Backup(BackupRoute, R.string.tab_backup, R.drawable.ic_cloud_upload),
  Settings(SettingsRoute, R.string.tab_settings, R.drawable.ic_settings),
}
