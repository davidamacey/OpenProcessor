package io.github.davidamacey.cropwright.status

import android.content.Context
import androidx.datastore.preferences.preferencesDataStore
import io.github.davidamacey.cropwright.CropwrightApp
import io.github.davidamacey.cropwright.backup.BackupNow
import io.github.davidamacey.cropwright.backup.RunLog
import io.github.davidamacey.cropwright.core.CoreInterface
import io.github.davidamacey.cropwright.space.SpaceServices
import io.github.davidamacey.cropwright.ui.root.AppEnvironment
import java.io.File
import kotlinx.coroutines.flow.first

// One DataStore per file for the whole process.
private val Context.statusStore by preferencesDataStore(name = "status")

/** Builds the status card's facts and the heartbeat from what the app already holds. */
object StatusServices {
  fun store(context: Context) = StatusStore(context.statusStore)

  /** What the server says of this phone and how much space freeing up gave back. */
  suspend fun card(context: Context): StatusCardState {
    val reported = store(context).reported()
    val freed = SpaceServices.store(context).freed()
    return StatusCardState(serverSays = reported.stateLabel, freedBytes = freed.bytes, freedCount = freed.count)
  }

  fun heartbeat(
    context: Context,
    env: AppEnvironment,
    core: CoreInterface,
    library: String,
  ) = Heartbeat(
    core = core.backup(),
    store = store(context),
    runLog = RunLog(File(env.paths.data(library), "run_log.json")),
    device = env.device,
    settings = { env.settings.current() },
    running = { BackupNow.running(context).first() },
    newCancel = env.newCancel,
    clock = System::currentTimeMillis,
    io = env.io,
  )

  /** The environment of the running app. */
  fun environment(context: Context): AppEnvironment = (context.applicationContext as CropwrightApp).live.environment
}
