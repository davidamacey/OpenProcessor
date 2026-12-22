package io.github.davidamacey.cropwright.backup

import android.content.Context
import io.github.davidamacey.cropwright.support.DeviceSettings

/** Pause backup: the person's switch and the work it stops or brings back. */
interface PauseControl {
  suspend fun isPaused(): Boolean

  /** Sets the switch and cancels the scheduled work and the one running. */
  suspend fun pause()

  /** Clears the switch and schedules the periodic work again; the caller starts a run. */
  suspend fun resume()
}

/**
 * The switch in the device settings (so it survives a restart) and the system's cancellation: the periodic work and
 * every "Back up now" are cancelled (their running coroutines end, the core's token ends the call in flight and the
 * upload stays queued); on Android 14 and later `JobScheduler.cancel` calls the job's `onStopJob`.
 * https://developer.android.com/develop/background-work/background-tasks/persistent/how-to/manage-work
 * https://developer.android.com/reference/android/app/job/JobScheduler#cancel(int)
 */
class WorkPauseControl(
  private val context: Context,
  private val settings: DeviceSettings,
) : PauseControl {
  override suspend fun isPaused() = settings.current().backupPaused

  override suspend fun pause() {
    settings.update { it.copy(backupPaused = true) }
    BackupSchedule.cancel(context)
    BackupNow.cancelAll(context)
  }

  override suspend fun resume() {
    settings.update { it.copy(backupPaused = false) }
    BackupSchedule.ensure(context, UploadNetwork.of(settings.current()))
  }
}
