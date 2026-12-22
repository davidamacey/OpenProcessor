package io.github.davidamacey.cropwright

import androidx.compose.ui.test.assertIsEnabled
import androidx.compose.ui.test.assertIsNotEnabled
import androidx.compose.ui.test.junit4.v2.createComposeRule
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performClick
import androidx.test.ext.junit.runners.AndroidJUnit4
import io.github.davidamacey.cropwright.backup.FolderChoice
import io.github.davidamacey.cropwright.backup.FolderPicker
import io.github.davidamacey.cropwright.backup.Measure
import io.github.davidamacey.cropwright.backup.ReviewFolders
import io.github.davidamacey.cropwright.backup.ScopeReview
import io.github.davidamacey.cropwright.ui.theme.CropwrightTheme
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith

/** "Review and start" for the folders to back up, on an emulator. */
@RunWith(AndroidJUnit4::class)
class ReviewFoldersTest {
  @get:Rule val compose = createComposeRule()

  @Test
  fun reviewAndStartNeedsAChangedChoice() {
    compose.setContent {
      CropwrightTheme {
        FolderPicker(
          choices = listOf(FolderChoice("DCIM/Camera/", 3)),
          chosen = emptySet(),
          onDone = {},
          onDismiss = {},
        )
      }
    }
    compose.onNodeWithTag("folders.done").assertIsNotEnabled()
    compose.onNodeWithTag("folders.DCIM/Camera/").performClick()
    compose.onNodeWithTag("folders.done").assertIsEnabled()
  }

  @Test
  fun startBackupWaitsForTheCount() {
    compose.setContent {
      CropwrightTheme { ReviewFolders(ScopeReview(emptySet(), null, wifiOnly = true), onStart = {}, onCancel = {}) }
    }
    compose.onNodeWithTag("folders.review.counting").assertExists()
    compose.onNodeWithTag("folders.review.start").assertIsNotEnabled()
  }

  @Test
  fun aCountedChoiceCanStart() {
    compose.setContent {
      CropwrightTheme {
        ReviewFolders(ScopeReview(emptySet(), Measure(43, 1_200_000_000), wifiOnly = true), onStart = {}, onCancel = {})
      }
    }
    compose.onNodeWithTag("folders.review.summary").assertExists()
    compose.onNodeWithTag("folders.review.start").assertIsEnabled()
  }
}
