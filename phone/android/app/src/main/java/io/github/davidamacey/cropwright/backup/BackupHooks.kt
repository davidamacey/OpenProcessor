package io.github.davidamacey.cropwright.backup

import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.ui.platform.LocalContext
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import io.github.davidamacey.cropwright.space.SpaceServices
import io.github.davidamacey.cropwright.status.StatusServices
import io.github.davidamacey.cropwright.support.DeviceSettingsValues
import io.github.davidamacey.cropwright.ui.root.AppModel

/**
 * While a library is connected the periodic backup is scheduled, and its constraints follow the person's Wi-Fi and
 * cellular switches whichever tab they are changed from. WorkManager keeps the schedule across restarts and reboots;
 * `UPDATE` changes the constraints without moving the next run.
 */
@Composable
fun KeepBackupScheduled(model: AppModel) {
  val context = LocalContext.current
  val settings by model.settings.collectAsStateWithLifecycle(initialValue = DeviceSettingsValues())
  val network = UploadNetwork.of(settings)
  // A paused backup schedules nothing; Resume schedules it again (the setting changes and this runs).
  LaunchedEffect(network, settings.backupPaused) {
    if (settings.backupPaused) BackupSchedule.cancel(context) else BackupSchedule.ensure(context, network)
  }
}

/** A phone that is signed out backs up nothing and keeps no folder choice. */
@Composable
fun StopBackupWhenSignedOut() {
  val context = LocalContext.current
  LaunchedEffect(Unit) {
    BackupSchedule.cancel(context)
    BackupNow.cancelAll(context)
    BackupServices.folders(context).forget()
    SpaceServices.store(context).forget()
    StatusServices.store(context).forget()
  }
}
