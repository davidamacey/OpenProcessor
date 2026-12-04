package io.github.davidamacey.cropwright.backup

import android.Manifest
import android.annotation.SuppressLint
import android.os.Build

/**
 * What the person lets this app read of the photo library. It is asked of the system every time and never stored:
 * the grant changes with a permission reset, hibernation or the settings page
 * (https://developer.android.com/about/versions/14/changes/partial-photo-video-access#best-practices).
 */
enum class MediaAccess {
  /** Every photo and video. */
  Full,

  /** Android 14 "selected photos": only what the person picked, and that expires. */
  Partial,

  Denied,
}

/** The access and whether the original bytes (with their place tags) can be read. */
data class BackupAccess(
  val media: MediaAccess,
  val originals: Boolean,
) {
  /** A run reads the library only with some access, and only where the files come out unredacted. */
  val canBackUp: Boolean get() = media != MediaAccess.Denied && originals
}

object MediaPermissions {
  /**
   * The permissions to ask for in one dialog, for the Android version: the read permissions, the "selected photos"
   * permission from Android 14 and the place-tag permission together, so the person sees one system dialog
   * ("Request permissions in a single operation").
   */
  @SuppressLint("InlinedApi") // each constant is read only under its own `sdk` check, which a test drives
  fun toRequest(sdk: Int): Array<String> =
    when {
      sdk >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE -> {
        arrayOf(
          Manifest.permission.READ_MEDIA_IMAGES,
          Manifest.permission.READ_MEDIA_VIDEO,
          Manifest.permission.READ_MEDIA_VISUAL_USER_SELECTED,
          Manifest.permission.ACCESS_MEDIA_LOCATION,
        )
      }

      sdk >= Build.VERSION_CODES.TIRAMISU -> {
        arrayOf(
          Manifest.permission.READ_MEDIA_IMAGES,
          Manifest.permission.READ_MEDIA_VIDEO,
          Manifest.permission.ACCESS_MEDIA_LOCATION,
        )
      }

      else -> {
        arrayOf(Manifest.permission.READ_EXTERNAL_STORAGE, Manifest.permission.ACCESS_MEDIA_LOCATION)
      }
    }

  /** The state, from what the system says is granted. `granted` is `checkSelfPermission(...) == GRANTED`. */
  @SuppressLint("InlinedApi") // each constant is read only under its own `sdk` check, which a test drives
  fun access(
    sdk: Int,
    granted: (String) -> Boolean,
  ): BackupAccess {
    val media =
      when {
        sdk >= Build.VERSION_CODES.TIRAMISU &&
          (granted(Manifest.permission.READ_MEDIA_IMAGES) || granted(Manifest.permission.READ_MEDIA_VIDEO)) -> {
          MediaAccess.Full
        }

        sdk >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE && granted(Manifest.permission.READ_MEDIA_VISUAL_USER_SELECTED) -> {
          MediaAccess.Partial
        }

        sdk < Build.VERSION_CODES.TIRAMISU && granted(Manifest.permission.READ_EXTERNAL_STORAGE) -> {
          MediaAccess.Full
        }

        else -> {
          MediaAccess.Denied
        }
      }
    // Without the place-tag permission the system hands out files with their place tags removed, which would not
    // be the unchanged original (https://developer.android.com/training/data-storage/shared/media#location-info).
    return BackupAccess(media, originals = granted(Manifest.permission.ACCESS_MEDIA_LOCATION))
  }
}
