package io.github.davidamacey.cropwright.backup

import android.content.Context
import android.content.pm.ServiceInfo
import androidx.work.CoroutineWorker
import androidx.work.ForegroundInfo
import androidx.work.WorkerParameters
import io.github.davidamacey.cropwright.CropwrightApp

/**
 * One periodic run. A stop by the system (a constraint no longer holds, the 10 minute limit of background work,
 * the process ends) cancels this coroutine; the run ends its call in the core, the upload stays queued and the next
 * run continues it. https://developer.android.com/develop/background-work/background-tasks/persistent/getting-started/define-work
 */
class BackupWorker(
  context: Context,
  parameters: WorkerParameters,
) : CoroutineWorker(context, parameters) {
  override suspend fun doWork(): Result {
    val trigger = if (inputData.getString(TRIGGER) == USER) Trigger.UserInitiated else Trigger.Periodic
    val report = BackupRuns.run(applicationContext as CropwrightApp, trigger) ?: return Result.success()
    // Offline: try again with WorkManager's back-off. Everything else is the core's to retry per item.
    return if (report.offline) Result.retry() else Result.success()
  }

  /** Expedited work runs as a foreground service on Android 11 only, which needs this notification. */
  override suspend fun getForegroundInfo() =
    ForegroundInfo(
      BackupNotifications.ID,
      BackupNotifications.notification(applicationContext, null),
      ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC,
    )

  companion object {
    const val TRIGGER = "trigger"
    const val USER = "user"
  }
}
