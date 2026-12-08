package io.github.davidamacey.cropwright.backup

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.Context
import android.content.Intent
import io.github.davidamacey.cropwright.MainActivity
import io.github.davidamacey.cropwright.R

/** The notification of "Back up now": the system requires one while the transfer runs. */
object BackupNotifications {
  const val ID = 1701
  private const val CHANNEL = "backup"

  fun notification(
    context: Context,
    progress: RunProgress?,
  ): Notification {
    val manager = context.getSystemService(NotificationManager::class.java)
    manager.createNotificationChannel(
      NotificationChannel(CHANNEL, context.getString(R.string.backup_channel_name), NotificationManager.IMPORTANCE_LOW),
    )
    val open =
      PendingIntent.getActivity(
        context,
        0,
        Intent(context, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP),
        PendingIntent.FLAG_IMMUTABLE,
      )
    val builder =
      Notification
        .Builder(context, CHANNEL)
        .setSmallIcon(R.drawable.ic_cloud_upload)
        .setContentTitle(context.getString(R.string.backup_notification_title))
        .setContentIntent(open)
        .setOngoing(true)
        .setOnlyAlertOnce(true)
    if (progress != null) {
      builder.setContentText(context.getString(stageWords(progress.stage)))
      if (progress.total > 0) {
        builder.setProgress(progress.total, progress.done, false)
        builder.setSubText(context.getString(R.string.backup_progress, progress.done, progress.total))
      } else {
        builder.setProgress(0, 0, true)
      }
    } else {
      builder.setProgress(0, 0, true)
    }
    return builder.build()
  }

  private fun stageWords(stage: Stage) =
    when (stage) {
      Stage.Scanning -> R.string.backup_stage_scanning
      Stage.Reading -> R.string.backup_stage_reading
      Stage.Checking -> R.string.backup_stage_checking
      Stage.Uploading -> R.string.backup_stage_uploading
      Stage.Finishing -> R.string.backup_stage_finishing
    }
}
