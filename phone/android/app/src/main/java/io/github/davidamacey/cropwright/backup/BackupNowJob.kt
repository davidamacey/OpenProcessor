package io.github.davidamacey.cropwright.backup

import android.app.job.JobParameters
import android.app.job.JobService
import android.os.Build
import androidx.annotation.RequiresApi
import io.github.davidamacey.cropwright.CropwrightApp
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch

/**
 * "Back up now" on Android 14 and later: a user-initiated data transfer job. It starts at once while the app is
 * visible, must show a notification within seconds and may run for as long as the system allows; the same
 * [BackupController] as the periodic worker does the work. https://developer.android.com/develop/background-work/background-tasks/uidt
 *
 * A stop by the system calls `onStopJob`: the run is cancelled (the core keeps the upload queued) and the job is
 * rescheduled. A stop by the person in the Task Manager ends the process without a callback; the queue in the core's
 * store is the only state, and the next run continues from it.
 */
@RequiresApi(Build.VERSION_CODES.UPSIDE_DOWN_CAKE)
class BackupNowJob : JobService() {
  private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
  private var running: Job? = null

  override fun onStartJob(params: JobParameters): Boolean {
    setNotification(
      params,
      BackupNotifications.ID,
      BackupNotifications.notification(this, null),
      JOB_END_NOTIFICATION_POLICY_DETACH,
    )
    running =
      scope.launch {
        BackupRuns.run(application as CropwrightApp, Trigger.UserInitiated) { progress -> show(params, progress) }
        jobFinished(params, false)
      }
    return true
  }

  private var lastUpdate = 0L

  private fun show(
    params: JobParameters,
    progress: RunProgress,
  ) {
    val now = System.currentTimeMillis()
    // The notification is a status line, not a log: at most one update a second.
    if (now - lastUpdate < UPDATE_INTERVAL_MS) return
    lastUpdate = now
    setNotification(
      params,
      BackupNotifications.ID,
      BackupNotifications.notification(this, progress),
      JOB_END_NOTIFICATION_POLICY_DETACH,
    )
  }

  override fun onStopJob(params: JobParameters): Boolean {
    scope.cancel()
    return true
  }

  private companion object {
    const val UPDATE_INTERVAL_MS = 1000L
  }
}
