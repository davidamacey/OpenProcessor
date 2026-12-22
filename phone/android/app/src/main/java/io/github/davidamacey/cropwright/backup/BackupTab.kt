package io.github.davidamacey.cropwright.backup

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.provider.Settings
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LifecycleResumeEffect
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import io.github.davidamacey.cropwright.CropwrightApp
import io.github.davidamacey.cropwright.space.BackupPage
import io.github.davidamacey.cropwright.space.SpacePage
import io.github.davidamacey.cropwright.space.StubSpaceScreen
import io.github.davidamacey.cropwright.space.stubSpacePage
import io.github.davidamacey.cropwright.ui.root.AppModel

/**
 * The Backup tab with the system around it: the permission dialog, the phone's settings page and the notification
 * permission of "Back up now". Debug builds can show any state from an intent (`stubBackupState`).
 */
@Composable
fun BackupTab(
  model: AppModel,
  modifier: Modifier = Modifier,
) {
  val context = LocalContext.current
  val stubbed = remember { stubBackupState(context) }
  val stubbedPage = remember { stubSpacePage(context) }
  var page by rememberSaveable { mutableStateOf(BackupPage.Main) }
  if (stubbedPage != null) {
    var open by rememberSaveable { mutableStateOf(true) }
    if (open) {
      StubSpaceScreen(stubbedPage, onBack = { open = false }, modifier = modifier)
    } else {
      BackupContent(stubBackup("idle") ?: BackupUiState(), BackupActions({}, {}, {}, {}), modifier)
    }
    return
  }
  if (stubbed != null) {
    BackupContent(stubbed, BackupActions({}, {}, {}, {}), modifier)
    return
  }
  val app = context.applicationContext as CropwrightApp
  val appState by model.state.collectAsStateWithLifecycle()
  val core = model.core
  val library = appState.librarySlug
  if (core == null || library == null) return
  val scope = rememberCoroutineScope()
  val backup = remember(core, library) { BackupServices.model(context, app.live.environment, core, library, scope) }
  if (page == BackupPage.Left) {
    LeftToBackUpScreen(backup, onBack = { page = BackupPage.Main }, modifier = modifier)
    return
  }
  if (page != BackupPage.Main) {
    SpacePage(page, core, library, onBack = { page = BackupPage.Main }, modifier = modifier)
    return
  }
  val state by backup.state.collectAsStateWithLifecycle()
  // The grant can change in the phone's settings while the app is away: read it again on every resume.
  LifecycleResumeEffect(backup) {
    backup.refresh()
    onPauseOrDispose {}
  }

  val permissions =
    rememberLauncherForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { backup.refresh() }
  // The job runs without it; the notification just may not be shown.
  val notifications =
    rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { backup.backUpNow() }
  var picking by rememberSaveable { mutableStateOf(false) }
  var choices by remember { mutableStateOf<List<FolderChoice>?>(null) }
  LaunchedEffect(picking) { if (picking) choices = backup.folderChoices() }

  BackupContent(
    state = state,
    actions =
      BackupActions(
        onAllow = { permissions.launch(MediaPermissions.toRequest(Build.VERSION.SDK_INT)) },
        onOpenSettings = {
          context.startActivity(
            Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.fromParts("package", context.packageName, null)),
          )
        },
        onBackUpNow = {
          val asked =
            Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
              ContextCompat.checkSelfPermission(context, Manifest.permission.POST_NOTIFICATIONS) !=
              PackageManager.PERMISSION_GRANTED
          if (asked) notifications.launch(Manifest.permission.POST_NOTIFICATIONS) else backup.backUpNow()
        },
        onChooseFolders = { picking = true },
        onPause = backup::pause,
        onResume = backup::resume,
        onConfirmBackUpNow = backup::confirmBackUpNow,
        onDismissBackUpNow = backup::dismissBackUpNow,
        onLeft = { page = BackupPage.Left },
        onFreeUp = { page = BackupPage.FreeUp },
        onDeleting = { page = BackupPage.Deleting },
      ),
    modifier = modifier,
  )
  state.review?.let { ReviewFolders(it, onStart = backup::startReview, onCancel = backup::cancelReview) }
  if (picking) {
    FolderPicker(
      choices = choices,
      chosen = state.scope.folders,
      onDone = {
        backup.reviewFolders(it)
        picking = false
        choices = null
      },
      onDismiss = {
        picking = false
        choices = null
      },
    )
  }
}
