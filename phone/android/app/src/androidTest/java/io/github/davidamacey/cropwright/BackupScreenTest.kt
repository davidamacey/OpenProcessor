package io.github.davidamacey.cropwright

import androidx.compose.ui.test.assertIsEnabled
import androidx.compose.ui.test.assertIsNotEnabled
import androidx.compose.ui.test.junit4.v2.createComposeRule
import androidx.compose.ui.test.onAllNodesWithTag
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performClick
import androidx.test.ext.junit.runners.AndroidJUnit4
import io.github.davidamacey.cropwright.backup.BackupAccess
import io.github.davidamacey.cropwright.backup.BackupActions
import io.github.davidamacey.cropwright.backup.BackupContent
import io.github.davidamacey.cropwright.backup.BackupUiState
import io.github.davidamacey.cropwright.backup.MediaAccess
import io.github.davidamacey.cropwright.backup.stubBackup
import io.github.davidamacey.cropwright.ui.theme.CropwrightTheme
import org.junit.Assert.assertEquals
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith

/** The Backup tab in its four states (stub mode: the same states `stub_backup` shows), on an emulator. */
@RunWith(AndroidJUnit4::class)
class BackupScreenTest {
  @get:Rule val compose = createComposeRule()

  private val taps = mutableListOf<String>()
  private val actions =
    BackupActions(
      onAllow = { taps += "allow" },
      onOpenSettings = { taps += "settings" },
      onBackUpNow = { taps += "now" },
      onChooseFolders = { taps += "folders" },
    )

  private fun show(state: BackupUiState) {
    compose.setContent { CropwrightTheme { BackupContent(state, actions) } }
  }

  @Test
  fun allWellShowsTheCountsAndAnEnabledBackUpNow() {
    show(checkNotNull(stubBackup("idle")))

    compose.onNodeWithTag("backup.count.backedup").assertExists()
    compose.onNodeWithTag("backup.now").assertIsEnabled().performClick()
    assertEquals(listOf("now"), taps)
    compose.onNodeWithTag("backup.decides").assertExists()
  }

  @Test
  fun aRunInProgressDisablesBackUpNowAndShowsProgress() {
    show(checkNotNull(stubBackup("running")))

    compose.onNodeWithTag("backup.now").assertIsNotEnabled()
    compose.onNodeWithTag("backup.progress").assertExists()
  }

  @Test
  fun withoutAccessTheScreenAsksAndBackUpNowIsDisabled() {
    show(checkNotNull(stubBackup("access")))

    compose.onNodeWithTag("backup.access").assertExists()
    compose.onNodeWithTag("backup.now").assertIsNotEnabled()
    compose.onNodeWithTag("backup.allow").performClick()
    compose.onNodeWithTag("backup.settings").performClick()
    assertEquals(listOf("allow", "settings"), taps)
  }

  @Test
  fun failuresAreListedWithTheirSentences() {
    show(checkNotNull(stubBackup("failed")))

    assertEquals(2, compose.onAllNodesWithTag("backup.failure").fetchSemanticsNodes().size)
  }

  @Test
  fun selectedPhotosAccessIsExplainedButStillBacksUp() {
    show(BackupUiState(access = BackupAccess(MediaAccess.Partial, originals = true)))

    compose.onNodeWithTag("backup.access").assertExists()
    compose.onNodeWithTag("backup.now").assertIsEnabled()
  }

  @Test
  fun theFoldersRowOpensThePicker() {
    show(checkNotNull(stubBackup("idle")))

    compose.onNodeWithTag("backup.folders").performClick()
    assertEquals(listOf("folders"), taps)
  }
}
