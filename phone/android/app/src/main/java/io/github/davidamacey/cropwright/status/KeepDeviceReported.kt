package io.github.davidamacey.cropwright.status

import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.ui.platform.LocalContext
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.repeatOnLifecycle
import io.github.davidamacey.cropwright.ui.root.AppModel
import kotlinx.coroutines.delay

/**
 * While the app is open the server's Phones page is kept current: every few minutes the clock is looked at and a
 * report goes out when an hour has passed without one ([Heartbeat]). It stops with the screen, so it never runs in
 * the background; the periodic backup reports at the end of each run.
 */
@Composable
fun KeepDeviceReported(model: AppModel) {
  val context = LocalContext.current
  val core = model.core ?: return
  val library = model.state.value.librarySlug ?: return
  val owner = LocalLifecycleOwner.current
  LaunchedEffect(core, library) {
    val env = StatusServices.environment(context)
    val beat = StatusServices.heartbeat(context, env, core, library)
    owner.lifecycle.repeatOnLifecycle(Lifecycle.State.STARTED) {
      while (true) {
        env.backups.report { beat.beatIfDue() }
        delay(Heartbeat.LOOK_MS)
      }
    }
  }
}
