package io.github.davidamacey.cropwright.backup

import android.content.Context
import androidx.work.BackoffPolicy
import androidx.work.Constraints
import androidx.work.CoroutineWorker
import androidx.work.ExistingWorkPolicy
import androidx.work.NetworkType
import androidx.work.OneTimeWorkRequest
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.WorkManager
import androidx.work.WorkRequest
import androidx.work.WorkerParameters
import io.github.davidamacey.cropwright.CropwrightApp
import java.util.concurrent.TimeUnit

/**
 * The look at what the server was still working on when a run ended. A photo counts as backed up, and its favourite
 * flag and folder are sent, only once the server has stored it; waiting for the next run would leave that for hours.
 * WorkManager runs it after the wait the server named and again with a wait that doubles until nothing is left, with
 * the app open or closed. It uploads nothing, so any connection will do.
 * https://developer.android.com/develop/background-work/background-tasks/persistent/getting-started/define-work#retries_backoff
 */
object SettleWork {
  const val WORK_NAME = "backup-settle"

  fun request(afterS: Long): OneTimeWorkRequest =
    OneTimeWorkRequestBuilder<SettleWorker>()
      .setInitialDelay(afterS, TimeUnit.SECONDS)
      .setConstraints(Constraints.Builder().setRequiredNetworkType(NetworkType.CONNECTED).build())
      .setBackoffCriteria(BackoffPolicy.EXPONENTIAL, WorkRequest.MIN_BACKOFF_MILLIS, TimeUnit.MILLISECONDS)
      .build()

  /** Looks after [afterS] seconds, in place of a look planned earlier. */
  fun start(
    context: Context,
    afterS: Long,
  ) {
    WorkManager.getInstance(context).enqueueUniqueWork(WORK_NAME, ExistingWorkPolicy.REPLACE, request(afterS))
  }

  fun cancel(context: Context) {
    WorkManager.getInstance(context).cancelUniqueWork(WORK_NAME)
  }
}

class SettleWorker(
  context: Context,
  parameters: WorkerParameters,
) : CoroutineWorker(context, parameters) {
  override suspend fun doWork(): Result =
    if (BackupRuns.settle(applicationContext as CropwrightApp)) Result.retry() else Result.success()
}
