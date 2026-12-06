package io.github.davidamacey.cropwright.backup

import android.app.Activity
import android.content.Context
import android.content.ContextWrapper
import io.github.davidamacey.cropwright.R
import io.github.davidamacey.cropwright.core.FailureStage
import io.github.davidamacey.cropwright.core.ResourceKind
import io.github.davidamacey.cropwright.support.UiText

/**
 * Stub mode of the Backup tab (debug builds only, like the connect flow's): the intent extra `stub_backup` shows one of
 * the four states without a phone library or a server.
 *
 *     adb shell am start -n io.github.davidamacey.cropwright/.MainActivity --es stub full --es stub_start tabs \
 *         --es stub_backup idle|running|access|failed
 */
fun stubBackupState(context: Context): BackupUiState? {
  var holder: Context? = context
  while (holder is ContextWrapper && holder !is Activity) holder = holder.baseContext
  val word = (holder as? Activity)?.intent?.getStringExtra("stub_backup") ?: return null
  return stubBackup(word)
}

fun stubBackup(word: String): BackupUiState? {
  val full = BackupAccess(MediaAccess.Full, originals = true)
  val base = BackupUiState(access = full, backedUp = 1284, waiting = 12, lastRunAt = "2026-12-03T08:00:00Z")
  return when (word) {
    "idle" -> {
      base
    }

    "running" -> {
      base.copy(running = true, waiting = 96)
    }

    "paused" -> {
      base.copy(paused = true, reason = BackupReason.Paused)
    }

    "offline" -> {
      base.copy(reason = BackupReason.NoNetwork)
    }

    "confirm" -> {
      base.copy(confirm = BackupConfirm(count = 1240, bytes = 18_400_000_000))
    }

    "access" -> {
      BackupUiState(access = BackupAccess(MediaAccess.Denied, originals = false))
    }

    "failed" -> {
      base.copy(
        failed = 2,
        failures =
          listOf(
            FailureRow(ResourceKind.PHOTO, FailureStage.UPLOAD, UiText.Served("The library is full."), 3),
            FailureRow(ResourceKind.VIDEO, FailureStage.EXPORT, UiText.Res(R.string.backup_failure_no_space), 1),
          ),
      )
    }

    else -> {
      null
    }
  }
}
