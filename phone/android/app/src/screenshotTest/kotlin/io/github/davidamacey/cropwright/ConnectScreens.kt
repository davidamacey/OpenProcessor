package io.github.davidamacey.cropwright

import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.material3.Surface
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import com.android.tools.screenshot.PreviewTest
import io.github.davidamacey.cropwright.support.UiText
import io.github.davidamacey.cropwright.ui.connect.ConnectContent
import io.github.davidamacey.cropwright.ui.connect.ScannerUnavailable
import io.github.davidamacey.cropwright.ui.root.ConnectState
import io.github.davidamacey.cropwright.ui.theme.CropwrightTheme

@Composable
private fun Connect(connect: ConnectState, address: String = "photos.example.org") {
    CropwrightTheme {
        ConnectContent(
            address = address,
            connect = connect,
            onAddressChange = {},
            onScan = {},
            onCheck = {},
            onSignIn = {},
            onCancelSignIn = {},
            onJoin = {},
            onSignInInstead = {},
            onCancelPairing = {},
        )
    }
}

@PreviewTest
@ScreenMatrix
@Composable
fun ConnectEmpty() = Connect(ConnectState.Empty, address = "")

@PreviewTest
@ScreenMatrix
@Composable
fun ConnectChecking() = Connect(ConnectState.Checking)

@PreviewTest
@ScreenMatrix
@Composable
fun ConnectFailedOffline() = Connect(ConnectState.Failed(UiText.Served("The server cannot be reached: No route to host.")))

@PreviewTest
@ScreenMatrix
@Composable
fun ConnectFailedBadAddress() =
    Connect(ConnectState.Failed(UiText.Res(R.string.error_enter_address)), address = "not an address")

@PreviewTest
@ScreenMatrix
@Composable
fun ConnectReady() =
    Connect(ConnectState.Offered(listOf("Email and password", "Passkey: Passkeys need the server's address set over HTTPS.")))

@PreviewTest
@ScreenMatrix
@Composable
fun ConnectSigningIn() = Connect(ConnectState.SigningIn)

@PreviewTest
@ScreenMatrix
@Composable
fun ScannerNoCamera() {
    CropwrightTheme {
        Surface { ScannerUnavailable(R.string.scan_no_camera, R.string.scan_no_camera_help, Modifier.fillMaxSize()) }
    }
}

@PreviewTest
@ScreenMatrix
@Composable
fun ScannerDenied() {
    CropwrightTheme {
        Surface { ScannerUnavailable(R.string.scan_denied, R.string.scan_denied_help, Modifier.fillMaxSize()) }
    }
}

@PreviewTest
@ScreenMatrix
@Composable
fun ConnectConfirmPairing() = Connect(ConnectState.Confirm(library = "Family photos", account = "Anna"))

@PreviewTest
@ScreenMatrix
@Composable
fun ConnectAwaitingApproval() = Connect(ConnectState.AwaitingApproval(library = "Family photos"))
