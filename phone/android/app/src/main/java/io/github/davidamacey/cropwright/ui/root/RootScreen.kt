package io.github.davidamacey.cropwright.ui.root

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import io.github.davidamacey.cropwright.backup.BackupTab
import io.github.davidamacey.cropwright.backup.KeepBackupScheduled
import io.github.davidamacey.cropwright.backup.SettleBackupOnOpen
import io.github.davidamacey.cropwright.backup.StopBackupWhenSignedOut
import io.github.davidamacey.cropwright.browse.AlbumsScreen
import io.github.davidamacey.cropwright.browse.BrowseHost
import io.github.davidamacey.cropwright.browse.TimelineScreen
import io.github.davidamacey.cropwright.status.KeepDeviceReported
import io.github.davidamacey.cropwright.ui.connect.ConnectContent
import io.github.davidamacey.cropwright.ui.connect.LibraryChoiceContent
import io.github.davidamacey.cropwright.ui.connect.QrScannerScreen
import io.github.davidamacey.cropwright.ui.connect.RegisteringContent
import io.github.davidamacey.cropwright.ui.settings.SettingsScreen

/** The first screen is the phase of the connect flow; once a library is chosen, the four tabs. */
@Composable
fun RootScreen(model: AppModel) {
  val state by model.state.collectAsStateWithLifecycle()
  when (state.phase) {
    Phase.Starting -> {
      Box(Modifier.fillMaxSize().background(MaterialTheme.colorScheme.background))
    }

    Phase.Connect -> {
      StopBackupWhenSignedOut()
      ConnectScreen(model, state)
    }

    Phase.ChooseLibrary -> {
      LibraryChoiceContent(
        libraries = state.libraries,
        onChoose = model::choose,
        onRetry = model::loadLibraries,
        onSignOut = { model.signOut() },
        signingOut = state.signingOut,
      )
      state.signOutIssue?.let { issue ->
        SignOutIssueDialog(
          issue,
          onSignOutAnyway = { model.signOut(force = true) },
          onStay = model::dismissSignOutIssue,
        )
      }
    }

    Phase.Registering -> {
      RegisteringContent(
        registration = state.registration,
        onRetry = model::register,
        onChooseAnother = model::chooseAnotherLibrary,
      )
    }

    Phase.Ready -> {
      KeepBackupScheduled(model)
      KeepDeviceReported(model)
      SettleBackupOnOpen(model)
      model.core?.let { core ->
        BrowseHost(core) { browse ->
          MainTabs(
            backup = { BackupTab(model) },
            settings = { SettingsScreen(model) },
            photos = { TimelineScreen(browse) },
            albums = { AlbumsScreen(browse) },
          )
        }
      }
    }
  }
}

@Composable
private fun ConnectScreen(
  model: AppModel,
  state: AppState,
) {
  var scanning by rememberSaveable { mutableStateOf(false) }
  if (scanning) {
    BackHandler { scanning = false }
    QrScannerScreen(
      onCode = {
        scanning = false
        model.useScanned(it)
      },
      onClose = { scanning = false },
    )
  } else {
    ConnectContent(
      address = state.address,
      connect = state.connect,
      onAddressChange = model::setAddress,
      onScan = { scanning = true },
      onCheck = model::checkServer,
      onSignIn = model::signIn,
      onCancelSignIn = model::cancelSignIn,
      onJoin = model::joinPairing,
      onSignInInstead = model::signInInstead,
      onCancelPairing = model::cancelPairing,
    )
  }
}
