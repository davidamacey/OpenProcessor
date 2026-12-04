package io.github.davidamacey.cropwright

import androidx.compose.runtime.Composable
import com.android.tools.screenshot.PreviewTest
import io.github.davidamacey.cropwright.backup.BackupAccess
import io.github.davidamacey.cropwright.backup.BackupActions
import io.github.davidamacey.cropwright.backup.BackupContent
import io.github.davidamacey.cropwright.backup.BackupUiState
import io.github.davidamacey.cropwright.backup.FailureRow
import io.github.davidamacey.cropwright.backup.FolderChoice
import io.github.davidamacey.cropwright.backup.FolderPicker
import io.github.davidamacey.cropwright.backup.FolderScope
import io.github.davidamacey.cropwright.backup.MediaAccess
import io.github.davidamacey.cropwright.core.FailureStage
import io.github.davidamacey.cropwright.core.ResourceKind
import io.github.davidamacey.cropwright.support.UiText
import io.github.davidamacey.cropwright.ui.theme.CropwrightTheme

private val Nothing = BackupActions({}, {}, {}, {})
private val Full = BackupAccess(MediaAccess.Full, originals = true)
private val Idle = BackupUiState(access = Full, backedUp = 1284, waiting = 12, lastRunAt = "2026-12-03T08:00:00Z")

@Composable
private fun Backup(state: BackupUiState) {
    CropwrightTheme { BackupContent(state, Nothing) }
}

/** The four states: all well, a run in progress, no access, and failures with their sentences. */
@PreviewTest
@TallScreenMatrix
@Composable
fun BackupIdle() = Backup(Idle)

@PreviewTest
@TallScreenMatrix
@Composable
fun BackupRunning() = Backup(Idle.copy(running = true, waiting = 96))

@PreviewTest
@TallScreenMatrix
@Composable
fun BackupNoAccess() = Backup(BackupUiState(access = BackupAccess(MediaAccess.Denied, originals = false)))

@PreviewTest
@TallScreenMatrix
@Composable
fun BackupFailed() =
    Backup(
        Idle.copy(
            failed = 61,
            failures =
                listOf(
                    FailureRow(ResourceKind.PHOTO, FailureStage.UPLOAD, UiText.Served("The library is full."), 3),
                    FailureRow(ResourceKind.VIDEO, FailureStage.EXPORT, UiText.Res(R.string.backup_failure_no_space), 1),
                ),
        ),
    )

@PreviewTest
@TallScreenMatrix
@Composable
fun BackupSelectedPhotosOnly() = Backup(Idle.copy(access = BackupAccess(MediaAccess.Partial, originals = true)))

@PreviewTest
@TallScreenMatrix
@Composable
fun BackupNoPlaceTags() = Backup(Idle.copy(access = BackupAccess(MediaAccess.Full, originals = false)))

@PreviewTest
@TallScreenMatrix
@Composable
fun BackupFoldersChosen() = Backup(Idle.copy(scope = FolderScope(setOf("DCIM/Camera/", "Pictures/Screenshots/"))))

@PreviewTest
@ScreenMatrix
@Composable
fun BackupFolderPicker() {
    CropwrightTheme {
        FolderPicker(
            choices = listOf(FolderChoice("DCIM/Camera/", 1100), FolderChoice("Pictures/Screenshots/", 150), FolderChoice("Download/", 34)),
            chosen = setOf("DCIM/Camera/"),
            onDone = {},
            onDismiss = {},
        )
    }
}
