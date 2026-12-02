package io.github.davidamacey.cropwright

import androidx.compose.runtime.Composable
import com.android.tools.screenshot.PreviewTest
import io.github.davidamacey.cropwright.core.ServerLibrary
import io.github.davidamacey.cropwright.support.UiText
import io.github.davidamacey.cropwright.ui.connect.LibraryChoiceContent
import io.github.davidamacey.cropwright.ui.connect.RegisteringContent
import io.github.davidamacey.cropwright.ui.root.LibrariesState
import io.github.davidamacey.cropwright.ui.root.RegistrationState
import io.github.davidamacey.cropwright.ui.theme.CropwrightTheme

@Composable
private fun Libraries(state: LibrariesState) {
    CropwrightTheme { LibraryChoiceContent(libraries = state, onChoose = {}, onRetry = {}, onSignOut = {}) }
}

@PreviewTest
@ScreenMatrix
@Composable
fun LibraryLoading() = Libraries(LibrariesState.Loading)

@PreviewTest
@ScreenMatrix
@Composable
fun LibraryEmpty() = Libraries(LibrariesState.Loaded(emptyList()))

@PreviewTest
@ScreenMatrix
@Composable
fun LibraryFailed() = Libraries(LibrariesState.Failed(UiText.Served("The key was revoked. Sign in again.")))

@PreviewTest
@ScreenMatrix
@Composable
fun LibraryFull() =
    Libraries(
        LibrariesState.Loaded(
            listOf(ServerLibrary("family-photos", "Family photos"), ServerLibrary("travel", "Travel")),
        ),
    )

@PreviewTest
@ScreenMatrix
@Composable
fun RegisterWorking() {
    CropwrightTheme { RegisteringContent(RegistrationState.Working, onRetry = {}, onChooseAnother = {}) }
}

@PreviewTest
@ScreenMatrix
@Composable
fun RegisterFailed() {
    CropwrightTheme {
        RegisteringContent(
            RegistrationState.Failed(UiText.Served("The server cannot be reached: No route to host.")),
            onRetry = {},
            onChooseAnother = {},
        )
    }
}
