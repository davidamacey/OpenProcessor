package io.github.davidamacey.cropwright.backup

import android.app.job.JobInfo
import android.app.job.JobScheduler
import android.content.ComponentName
import android.content.Context
import android.net.NetworkCapabilities
import android.net.NetworkRequest
import android.os.Build
import androidx.annotation.RequiresApi
import androidx.work.Constraints
import androidx.work.ExistingWorkPolicy
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.OutOfQuotaPolicy
import androidx.work.WorkManager
import androidx.work.workDataOf
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.map

/**
 * The "Back up now" button. From Android 14 it is a user-initiated data transfer job, which the system starts at once
 * while the app is visible; on Android 11 to 13 it is WorkManager's expedited work (a foreground service only on
 * Android 11, which is why [BackupWorker] has foreground information). Both fall back to ordinary work when the
 * system's quota for expedited work is used.
 * https://developer.android.com/develop/background-work/background-tasks/data-transfer-options
 */
object BackupNow {
  const val JOB_ID = 1701
  const val WORK_NAME = "backup-now"
  private const val POLL_MS = 3000L
  private const val UNKNOWN_BYTES = JobInfo.NETWORK_BYTES_UNKNOWN.toLong()

  /** Ends a "Back up now" that is waiting or running, however the system was asked for it. */
  fun cancelAll(
    context: Context,
    sdk: Int = Build.VERSION.SDK_INT,
  ) {
    WorkManager.getInstance(context).cancelUniqueWork(WORK_NAME)
    // The job exists from Android 14; below that the id could be one of WorkManager's own jobs.
    if (sdk >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
      context.getSystemService(JobScheduler::class.java).cancel(JOB_ID)
    }
  }

  /** Whether the system took the request. False when the app is not in a state that lets the job start. */
  fun start(
    context: Context,
    network: UploadNetwork,
  ): Boolean =
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
      schedule(context, network)
    } else {
      expedite(context, network)
      true
    }

  /**
   * Whether a "Back up now" run is scheduled or running. A job has no listener, so on Android 14 and later this asks the
   * scheduler every few seconds for as long as the Backup screen collects it; on 11 to 13 WorkManager reports it.
   */
  fun running(context: Context): Flow<Boolean> =
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
      flow {
        val scheduler = context.getSystemService(JobScheduler::class.java)
        while (true) {
          emit(scheduler.getPendingJob(JOB_ID) != null)
          delay(POLL_MS)
        }
      }
    } else {
      WorkManager
        .getInstance(context)
        .getWorkInfosForUniqueWorkFlow(WORK_NAME)
        .map { infos -> infos.any { !it.state.isFinished } }
    }

  @RequiresApi(Build.VERSION_CODES.UPSIDE_DOWN_CAKE)
  private fun schedule(
    context: Context,
    network: UploadNetwork,
  ): Boolean {
    val request =
      NetworkRequest
        .Builder()
        .addCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET)
        .addCapability(required(network))
        .build()
    val job =
      JobInfo
        .Builder(JOB_ID, ComponentName(context, BackupNowJob::class.java))
        .setUserInitiated(true)
        .setRequiredNetwork(request)
        // The size is not known before the core's plan is: the system is told it is unknown.
        .setEstimatedNetworkBytes(UNKNOWN_BYTES, UNKNOWN_BYTES)
        .build()
    val scheduler = context.getSystemService(JobScheduler::class.java)
    return scheduler.schedule(job) == JobScheduler.RESULT_SUCCESS
  }

  /** Wi-Fi only wants an unmetered network; cellular wants one that is not roaming. */
  private fun required(network: UploadNetwork) =
    if (network.cellular) {
      NetworkCapabilities.NET_CAPABILITY_NOT_ROAMING
    } else {
      NetworkCapabilities.NET_CAPABILITY_NOT_METERED
    }

  private fun expedite(
    context: Context,
    network: UploadNetwork,
  ) {
    // Expedited work takes a network constraint; the run re-checks the person's switches itself.
    val request =
      OneTimeWorkRequestBuilder<BackupWorker>()
        .setConstraints(Constraints.Builder().setRequiredNetworkType(BackupSchedule.networkType(network)).build())
        .setInputData(workDataOf(BackupWorker.TRIGGER to BackupWorker.USER))
        .setExpedited(OutOfQuotaPolicy.RUN_AS_NON_EXPEDITED_WORK_REQUEST)
        .build()
    WorkManager.getInstance(context).enqueueUniqueWork(WORK_NAME, ExistingWorkPolicy.KEEP, request)
  }
}
