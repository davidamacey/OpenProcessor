package io.github.davidamacey.cropwright.browse

import android.net.Uri
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.viewinterop.AndroidView
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.compose.LifecycleEventEffect
import androidx.media3.common.MediaItem
import androidx.media3.exoplayer.ExoPlayer
import androidx.media3.ui.PlayerView
import java.io.File

/**
 * Plays the file at [path] (a video's original or a Live Photo's motion clip, which the core already holds) with
 * Media3's ExoPlayer and its standard controls. The player is made for this file and released when the composable
 * leaves, so a page that scrolls away stops its sound, and paused when the app is stopped (the person pressed Home
 * or locked the phone), because nothing here is a background playback service.
 * https://developer.android.com/media/media3/exoplayer/hello-world
 */
@Composable
fun VideoPlayer(
  path: String,
  modifier: Modifier = Modifier,
  playWhenReady: Boolean = true,
) {
  val context = LocalContext.current
  val player = remember(path) { ExoPlayer.Builder(context).build() }
  DisposableEffect(player) {
    player.setMediaItem(MediaItem.fromUri(Uri.fromFile(File(path))))
    player.playWhenReady = playWhenReady
    player.prepare()
    onDispose { player.release() }
  }
  LifecycleEventEffect(Lifecycle.Event.ON_STOP) { player.pause() }
  AndroidView(
    factory = { PlayerView(it).apply { this.player = player } },
    update = { it.player = player },
    modifier = modifier,
  )
}
