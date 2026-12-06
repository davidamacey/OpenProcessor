package io.github.davidamacey.cropwright.space

import android.app.Activity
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
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import io.github.davidamacey.cropwright.CropwrightApp
import io.github.davidamacey.cropwright.R
import io.github.davidamacey.cropwright.backup.FolderChoice
import io.github.davidamacey.cropwright.backup.FolderPicker
import io.github.davidamacey.cropwright.backup.MediaStoreLibrary
import io.github.davidamacey.cropwright.backup.folderChoices
import io.github.davidamacey.cropwright.core.CoreInterface
import kotlinx.coroutines.CompletableDeferred

/** The screens the Backup tab leads to. */
enum class BackupPage { Main, FreeUp, Deleting }

/**
 * The system's own question as a suspending call: the launcher shows the media store's trash dialog, and the
 * person's answer resumes the deletion. Without an answer nothing is deleted.
 * https://developer.android.com/reference/androidx/activity/result/contract/ActivityResultContracts.StartIntentSenderForResult
 */
@Composable
private fun rememberSystemConfirm(): SystemConfirm {
  val waiting = remember { arrayOfNulls<CompletableDeferred<Boolean>>(1) }
  val launcher =
    rememberLauncherForActivityResult(ActivityResultContracts.StartIntentSenderForResult()) { result ->
      waiting[0]?.complete(result.resultCode == Activity.RESULT_OK)
    }
  return remember(launcher) {
    SystemConfirm { request ->
      val answer = CompletableDeferred<Boolean>()
      waiting[0] = answer
      launcher.launch(IntentSenderRequest.Builder(request).build())
      answer.await()
    }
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
  BackHandler(onBack = onBack)
  val context = LocalContext.current
  val env = (context.applicationContext as CropwrightApp).live.environment
  val scope = rememberCoroutineScope()
  val confirm = rememberSystemConfirm()
  if (page == BackupPage.Deleting) {
    val model = remember(core, library) { SpaceServices.deleteSync(context, env, core, library, confirm, scope) }
    Deleting(model, onBack, modifier)
  } else {
    val model = remember(core, library) { SpaceServices.space(context, env, core, library, confirm, scope) }
    FreeUp(model, { MediaStoreLibrary(context).folderChoices(env.io) }, onBack, modifier)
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
  LaunchedEffect(Unit) {
    model.load()
    model.check()
  }
  DisposableEffect(model) { onDispose { model.stop() } }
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
