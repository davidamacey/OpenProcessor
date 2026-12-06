package io.github.davidamacey.cropwright

import androidx.compose.runtime.Composable
import com.android.tools.screenshot.PreviewTest
import io.github.davidamacey.cropwright.backup.BackupAccess
import io.github.davidamacey.cropwright.backup.BackupActions
import io.github.davidamacey.cropwright.backup.BackupContent
import io.github.davidamacey.cropwright.backup.BackupUiState
import io.github.davidamacey.cropwright.backup.MediaAccess
import io.github.davidamacey.cropwright.space.DeleteSyncActions
import io.github.davidamacey.cropwright.space.DeleteSyncContent
import io.github.davidamacey.cropwright.space.FreeUpSpaceContent
import io.github.davidamacey.cropwright.space.SpaceActions
import io.github.davidamacey.cropwright.space.stubDeleting
import io.github.davidamacey.cropwright.space.stubSpace
import io.github.davidamacey.cropwright.status.StatusCardState
import io.github.davidamacey.cropwright.ui.theme.CropwrightTheme

@Composable
private fun FreeUp(word: String) {
    CropwrightTheme {
        FreeUpSpaceContent(checkNotNull(stubSpace(word)), SpaceActions({}, {}, {}, {}))
    }
}

@Composable
private fun Deleting(word: String) {
    CropwrightTheme {
        DeleteSyncContent(checkNotNull(stubDeleting(word)), DeleteSyncActions({}, {}, {}, {}, {}, {}, {}, {}, {}))
    }
}

/** Free up space in its states: checking, nothing to free, ready, deleting, done, stopped, failed and no access. */
@PreviewTest
@TallScreenMatrix
@Composable
fun SpaceChecking() = FreeUp("checking")

@PreviewTest
@TallScreenMatrix
@Composable
fun SpaceNothing() = FreeUp("nothing")

@PreviewTest
@TallScreenMatrix
@Composable
fun SpaceReady() = FreeUp("ready")

@PreviewTest
@TallScreenMatrix
@Composable
fun SpaceDeleting() = FreeUp("deleting")

@PreviewTest
@TallScreenMatrix
@Composable
fun SpaceDone() = FreeUp("done")

@PreviewTest
@TallScreenMatrix
@Composable
fun SpaceStopped() = FreeUp("declined")

@PreviewTest
@TallScreenMatrix
@Composable
fun SpaceFailed() = FreeUp("failed")

@PreviewTest
@TallScreenMatrix
@Composable
fun SpaceNoAccess() = FreeUp("access")

/** Deleting, both ways: loading, switches off, nothing to review, both lists, a result with undo, failed. */
@PreviewTest
@TallScreenMatrix
@Composable
fun DeletingLoading() = Deleting("loading")

@PreviewTest
@TallScreenMatrix
@Composable
fun DeletingSwitchesOff() = Deleting("off")

@PreviewTest
@TallScreenMatrix
@Composable
fun DeletingNothingToReview() = Deleting("empty")

@PreviewTest
@TallScreenMatrix
@Composable
fun DeletingBothLists() = Deleting("both")

@PreviewTest
@TallScreenMatrix
@Composable
fun DeletingDoneWithUndo() = Deleting("done")

@PreviewTest
@TallScreenMatrix
@Composable
fun DeletingFailed() = Deleting("failed")

/** The Backup tab with its status card (what the server says, the last error, space freed) and the two links. */
@PreviewTest
@TallScreenMatrix
@Composable
fun BackupStatusCard() {
    CropwrightTheme {
        BackupContent(
            BackupUiState(
                access = BackupAccess(MediaAccess.Full, originals = true),
                backedUp = 1284,
                waiting = 12,
                lastRunAt = "2026-12-03T08:00:00Z",
                status =
                    StatusCardState(
                        serverSays = "Backed up, last seen a minute ago",
                        lastError = "The library is full.",
                        freedBytes = 4_200_000_000,
                        freedCount = 812,
                    ),
            ),
            BackupActions({}, {}, {}, {}),
        )
    }
}
