package io.github.davidamacey.cropwright.space

import android.app.Activity
import android.app.Application
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.IntentSenderRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.compose.LifecycleEventEffect
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import io.github.davidamacey.cropwright.CropwrightApp
import io.github.davidamacey.cropwright.R
import io.github.davidamacey.cropwright.backup.FolderChoice
import io.github.davidamacey.cropwright.backup.FolderPicker
import io.github.davidamacey.cropwright.backup.MediaStoreLibrary
import io.github.davidamacey.cropwright.backup.folderChoices
import io.github.davidamacey.cropwright.core.CoreInterface

/** The screens the Backup tab leads to. */
enum class BackupPage { Main, FreeUp, Deleting, Left }

/**
 * Attaches this screen's launcher for the system's question to the bridge. The launcher is registered under a key that
 * survives recreation (`rememberLauncherForActivityResult`), so a result that arrives after the activity was recreated
 * reaches the new screen and resumes the waiting deletion.
 */
@Composable
fun ConfirmAttach(bridge: ConfirmBridge) {
  val launcher =
    rememberLauncherForActivityResult(ActivityResultContracts.StartIntentSenderForResult()) { result ->
      bridge.deliver(result.resultCode == Activity.RESULT_OK)
    }
  DisposableEffect(launcher, bridge) {
    bridge.attach { launcher.launch(IntentSenderRequest.Builder(it).build()) }
    onDispose { bridge.detach() }
  }
}

/** The Deleting screen, or Free up space for any other page, over the open core; back returns to the tab. */
@Composable
fun SpacePage(
  page: BackupPage,
  core: CoreInterface,
  library: String,
  onBack: () -> Unit,
  modifier: Modifier = Modifier,
) {
  val context = LocalContext.current
  val env = (context.applicationContext as CropwrightApp).live.environment
  // The ViewModel outlives a recreated activity, so a deletion waiting for the system's answer is still there.
  val host =
    viewModel<SpaceHost>(key = "space-$library") {
      SpaceHost(context.applicationContext as Application, env, core, library)
    }
  ConfirmAttach(host.bridge)
  if (page == BackupPage.Deleting) {
    BackHandler(onBack = onBack)
    Deleting(host.deleteSync, onBack, modifier)
  } else {
    val leave = {
      host.space.stop()
      onBack()
    }
    BackHandler(onBack = leave)
    FreeUp(host.space, { MediaStoreLibrary(context).folderChoices(env.io) }, leave, modifier)
  }
}

@Composable
private fun FreeUp(
  model: SpaceModel,
  folders: suspend () -> List<FolderChoice>,
  onBack: () -> Unit,
  modifier: Modifier,
) {
  val state by model.state.collectAsStateWithLifecycle()
  var picking by rememberSaveable { mutableStateOf(false) }
  var choices by remember { mutableStateOf<List<FolderChoice>?>(null) }
  // A recreated screen finds the model where it was, but for an offer (below): only a first visit, a check that was cut off, or a setting
  // that was Never (it may not be any more) starts one.
  LaunchedEffect(Unit) {
    model.load()
    if (state.phase is SpacePhase.Idle || state.phase is SpacePhase.Checking || state.phase is SpacePhase.Off) {
      model.check()
    }
  }
  LifecycleEventEffect(Lifecycle.Event.ON_RESUME) { model.resumed() }
  LaunchedEffect(picking) { if (picking) choices = folders() }
  FreeUpSpaceContent(
    state = state,
    actions =
      SpaceActions(
        onBack = onBack,
        onCheck = model::check,
        onDelete = model::deleteOffered,
        onPickKept = { picking = true },
      ),
    modifier = modifier,
  )
  if (picking) {
    FolderPicker(
      choices = choices,
      chosen = state.keep,
      onDone = {
        model.chooseKept(it)
        picking = false
        choices = null
      },
      onDismiss = {
        picking = false
        choices = null
      },
      title = R.string.space_keep_title,
      help = R.string.space_keep_help,
      confirm = R.string.backup_folders_done,
      confirmUnchanged = true,
    )
  }
}

@Composable
private fun Deleting(
  model: DeleteSyncModel,
  onBack: () -> Unit,
  modifier: Modifier,
) {
  val state by model.state.collectAsStateWithLifecycle()
  LaunchedEffect(Unit) { model.refresh() }
  DeleteSyncContent(
    state = state,
    actions =
      DeleteSyncActions(
        onBack = onBack,
        onRefresh = model::refresh,
        onSwitchUp = model::switchUp,
        onSwitchDown = model::switchDown,
        onTrash = model::trashOnServer,
        onKeepInLibrary = model::keepInLibrary,
        onDeleteHere = model::deleteHere,
        onBackUpAgain = model::backUpAgain,
        onUndo = model::undoTrash,
      ),
    modifier = modifier,
  )
}

/** A stubbed screen (debug builds): the state fixed, every act a no-op. */
@Composable
fun StubSpaceScreen(
  page: StubSpacePage,
  onBack: () -> Unit,
  modifier: Modifier = Modifier,
) {
  BackHandler(onBack = onBack)
  when (page) {
    is StubSpacePage.FreeUp -> {
      FreeUpSpaceContent(page.state, SpaceActions(onBack, {}, {}, {}), modifier)
    }

    is StubSpacePage.Deleting -> {
      DeleteSyncContent(page.state, DeleteSyncActions(onBack, {}, {}, {}, {}, {}, {}, {}, {}), modifier)
    }
  }
}
