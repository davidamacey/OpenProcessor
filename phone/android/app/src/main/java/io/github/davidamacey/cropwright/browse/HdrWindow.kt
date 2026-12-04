package io.github.davidamacey.cropwright.browse

import android.app.Activity
import android.content.Context
import android.content.ContextWrapper
import android.content.pm.ActivityInfo
import android.os.Build
import android.view.View
import android.view.Window
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.window.DialogWindowProvider
import io.github.davidamacey.cropwright.core.PhotoHdr

/**
 * When the screen shows an HDR photo in HDR. Android 14 decodes an Ultra HDR file with its gain map, and the
 * gain map only shows as headroom while the window is in HDR colour mode.
 * https://developer.android.com/guide/topics/media/hdr-image-format
 */
object HdrWindow {
  private fun isHdr(kind: PhotoHdr?) = kind != null && kind != PhotoHdr.SDR

  /** The window goes to HDR colour mode only while an HDR original is shown, and only where Android can decode it. */
  fun wanted(
    hdrKind: PhotoHdr?,
    originalShown: Boolean,
    sdk: Int,
  ): Boolean = originalShown && isHdr(hdrKind) && sdk >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE

  /** An HDR photo's original is worth its bytes only where it can be seen: it opens by itself on an unmetered network. */
  fun opensOriginalByItself(
    hdrKind: PhotoHdr?,
    unmetered: Boolean,
  ): Boolean = unmetered && isHdr(hdrKind)
}

/** Puts the window of this composition in HDR colour mode while [active], and back to the default on leaving. */
@Composable
fun HdrWindowEffect(active: Boolean) {
  val view = LocalView.current
  DisposableEffect(view, active) {
    val window = windowOf(view)
    if (active && window != null) window.colorMode = ActivityInfo.COLOR_MODE_HDR
    onDispose {
      if (active && window != null) window.colorMode = ActivityInfo.COLOR_MODE_DEFAULT
    }
  }
}

/** The window the view is drawn in: a dialog's own, else the activity's. */
private fun windowOf(view: View): Window? {
  (view.parent as? DialogWindowProvider)?.let { return it.window }
  var context: Context = view.context
  while (context is ContextWrapper) {
    if (context is Activity) return context.window
    context = context.baseContext
  }
  return null
}
