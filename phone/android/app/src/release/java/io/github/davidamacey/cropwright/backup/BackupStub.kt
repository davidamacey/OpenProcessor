package io.github.davidamacey.cropwright.backup

import android.content.Context

/** A release build has no stub mode (see the debug source set): nothing an intent carries changes the tab. */
@Suppress("UNUSED_PARAMETER")
fun stubBackupState(context: Context): BackupUiState? = null
