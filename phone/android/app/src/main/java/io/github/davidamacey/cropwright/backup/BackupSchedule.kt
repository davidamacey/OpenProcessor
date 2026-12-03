package io.github.davidamacey.cropwright.backup

import android.content.Context
import androidx.work.Constraints
import androidx.work.ExistingPeriodicWorkPolicy
import androidx.work.NetworkType
import androidx.work.PeriodicWorkRequestBuilder
import androidx.work.WorkManager
import java.util.concurrent.TimeUnit

/**
 * The periodic backup: WorkManager runs [BackupWorker] about every 6 hours when its constraints hold. Android
 * decides when: the interval is a minimum, Doze and the standby bucket can delay it, and a run stops when a
 * constraint stops holding. https://developer.android.com/develop/background-work/background-tasks/persistent
 */
object BackupSchedule {
  const val WORK_NAME = "backup-periodic"
  const val INTERVAL_HOURS = 6L

  fun networkType(network: UploadNetwork) = if (network.cellular) NetworkType.NOT_ROAMING else NetworkType.UNMETERED

  /** The person's switches as WorkManager constraints; the run checks them again itself before it uploads. */
  fun constraints(network: UploadNetwork): Constraints =
    Constraints
      .Builder()
      .setRequiredNetworkType(networkType(network))
      .setRequiresBatteryNotLow(true)
      .setRequiresStorageNotLow(true)
      .build()

  /** Start the periodic work, or change its constraints without moving its next run (`UPDATE`). */
  fun ensure(
    context: Context,
    network: UploadNetwork,
  ) {
    val request =
      PeriodicWorkRequestBuilder<BackupWorker>(INTERVAL_HOURS, TimeUnit.HOURS)
        .setConstraints(constraints(network))
        .build()
    WorkManager
      .getInstance(context)
      .enqueueUniquePeriodicWork(WORK_NAME, ExistingPeriodicWorkPolicy.UPDATE, request)
  }

  /** Signing out ends the periodic work. */
  fun cancel(context: Context) {
    WorkManager.getInstance(context).cancelUniqueWork(WORK_NAME)
  }
}
