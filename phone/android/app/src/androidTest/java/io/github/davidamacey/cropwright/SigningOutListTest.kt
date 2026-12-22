package io.github.davidamacey.cropwright

import androidx.compose.ui.test.assertIsNotEnabled
import androidx.compose.ui.test.junit4.v2.createComposeRule
import androidx.compose.ui.test.onNodeWithTag
import androidx.test.ext.junit.runners.AndroidJUnit4
import io.github.davidamacey.cropwright.ui.connect.LibraryChoiceContent
import io.github.davidamacey.cropwright.ui.root.LibrariesState
import io.github.davidamacey.cropwright.ui.theme.CropwrightTheme
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith

/** The library list while a sign-out is under way, on an emulator. */
@RunWith(AndroidJUnit4::class)
class SigningOutListTest {
  @get:Rule val compose = createComposeRule()

  @Test
  fun theLibraryListSaysItIsSigningOutAndTakesNoChoice() {
    compose.setContent {
      CropwrightTheme {
        LibraryChoiceContent(
          libraries = LibrariesState.Loaded(emptyList()),
          onChoose = {},
          onRetry = {},
          onSignOut = {},
          signingOut = true,
        )
      }
    }
    compose.onNodeWithTag("library.signingout").assertExists()
    compose.onNodeWithTag("library.signout").assertIsNotEnabled()
    compose.onNodeWithTag("library.retry").assertDoesNotExist()
  }
}
