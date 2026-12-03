package io.github.davidamacey.cropwright.backup

import android.content.Context
import androidx.work.CoroutineWorker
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
    val controller = BackupServices.controller(applicationContext as CropwrightApp) ?: return Result.success()
    val report = controller.run()
    // Offline: try again with WorkManager's back-off. Everything else is the core's to retry per item.
    return if (report.offline) Result.retry() else Result.success()
  }
}
