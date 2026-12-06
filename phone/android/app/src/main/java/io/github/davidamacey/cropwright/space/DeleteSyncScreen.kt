package io.github.davidamacey.cropwright.space

import android.text.format.Formatter
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.selection.toggleable
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.ListItem
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.pluralStringResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.unit.dp
import io.github.davidamacey.cropwright.R
import io.github.davidamacey.cropwright.ui.connect.ButtonIcon

/** What the Deleting screen asks for. */
data class DeleteSyncActions(
  val onBack: () -> Unit,
  val onRefresh: () -> Unit,
  val onSwitchUp: (Boolean) -> Unit,
  val onSwitchDown: (Boolean) -> Unit,
  val onTrash: () -> Unit,
  val onKeepInLibrary: () -> Unit,
  val onDeleteHere: () -> Unit,
  val onBackUpAgain: () -> Unit,
  val onUndo: () -> Unit,
)

/**
 * The review of what the person deleted on one side that the other side still holds. Both switches are off until the
 * person turns them on; every act asks first, and the library's trash can be undone.
 */
@Composable
fun DeleteSyncContent(
  state: DeleteSyncUiState,
  actions: DeleteSyncActions,
  modifier: Modifier = Modifier,
) {
  SubScreen(R.string.deleting_title, actions.onBack, modifier) {
    when (val load = state.load) {
      DeleteSyncLoad.Loading -> {
        Busy(stringResource(R.string.deleting_loading), "deleting.loading")
      }

      is DeleteSyncLoad.Failed -> {
        Message(R.string.deleting_failed_title, "deleting.error", load.sentence.resolve()) {
          Button(onClick = actions.onRefresh, modifier = Modifier.testTag("deleting.again")) {
            Text(stringResource(R.string.space_try_again))
          }
        }
      }

      DeleteSyncLoad.Loaded -> {
        Lists(state, actions)
      }
    }
  }
}

@Composable
private fun Lists(
  state: DeleteSyncUiState,
  actions: DeleteSyncActions,
) {
  SwitchRow(R.string.settings_delete_up, state.up, "deleting.switch.up", actions.onSwitchUp)
  SwitchRow(R.string.settings_delete_down, state.down, "deleting.switch.down", actions.onSwitchDown)
  Text(
    stringResource(R.string.deleting_footer),
    style = MaterialTheme.typography.bodySmall,
    color = MaterialTheme.colorScheme.onSurfaceVariant,
    modifier = Modifier.padding(horizontal = 16.dp, vertical = 4.dp),
  )
  HorizontalDivider()
  state.done?.let { done ->
    Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
      Text(done.sentence.resolve(), modifier = Modifier.testTag("deleting.done"))
      if (done.undoIds.isNotEmpty()) {
        OutlinedButton(
          onClick = actions.onUndo,
          enabled = !state.working,
          modifier = Modifier.testTag("deleting.undo"),
        ) {
          Text(stringResource(R.string.deleting_undo))
        }
      }
    }
  }
  if (state.deletedHere.isNotEmpty()) DeletedHere(state, actions)
  if (state.deletedThere.isNotEmpty()) DeletedThere(state, actions)
  if (state.deletedHere.isEmpty() && state.deletedThere.isEmpty() && state.done == null) {
    Text(
      stringResource(if (state.up || state.down) R.string.deleting_empty_on else R.string.deleting_empty_off),
      modifier = Modifier.padding(16.dp).testTag("deleting.empty"),
    )
  }
}

@Composable
private fun SwitchRow(
  label: Int,
  on: Boolean,
  tag: String,
  onChange: (Boolean) -> Unit,
) {
  ListItem(
    trailingContent = { Switch(checked = on, onCheckedChange = null) },
    modifier = Modifier.toggleable(value = on, role = Role.Switch, onValueChange = onChange).testTag(tag),
  ) { Text(stringResource(label)) }
}

@Composable
private fun DeletedHere(
  state: DeleteSyncUiState,
  actions: DeleteSyncActions,
) {
  var confirming by rememberSaveable { mutableStateOf(false) }
  val count = state.deletedHere.size
  Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
    Text(stringResource(R.string.deleting_here_header), style = MaterialTheme.typography.titleSmall)
    Text(
      pluralStringResource(R.plurals.deleting_here_footer, count, count),
      style = MaterialTheme.typography.bodyMedium,
    )
    Button(
      onClick = { confirming = true },
      enabled = !state.working,
      colors = ButtonDefaults.buttonColors(containerColor = MaterialTheme.colorScheme.error),
      modifier = Modifier.testTag("deleting.trash"),
    ) {
      ButtonIcon(R.drawable.ic_delete)
      Text(pluralStringResource(R.plurals.deleting_trash_button, count, count))
    }
    OutlinedButton(
      onClick = actions.onKeepInLibrary,
      enabled = !state.working,
      modifier = Modifier.testTag("deleting.keepLibrary"),
    ) { Text(stringResource(R.string.deleting_keep_library)) }
  }
  if (confirming) {
    AlertDialog(
      onDismissRequest = { confirming = false },
      title = { Text(pluralStringResource(R.plurals.deleting_trash_confirm_title, count, count)) },
      text = { Text(stringResource(R.string.deleting_trash_confirm_message)) },
      confirmButton = {
        TextButton(
          onClick = {
            confirming = false
            actions.onTrash()
          },
          modifier = Modifier.testTag("deleting.trash.confirm"),
        ) {
          Text(
            pluralStringResource(R.plurals.deleting_trash_button, count, count),
            color = MaterialTheme.colorScheme.error,
          )
        }
      },
      dismissButton = { TextButton(onClick = { confirming = false }) { Text(stringResource(R.string.cancel)) } },
    )
  }
  HorizontalDivider()
}

@Composable
private fun DeletedThere(
  state: DeleteSyncUiState,
  actions: DeleteSyncActions,
) {
  var confirming by rememberSaveable { mutableStateOf(false) }
  val count = state.deletedThere.size
  val size = Formatter.formatFileSize(LocalContext.current, state.bytesThere)
  Column(Modifier.fillMaxWidth().padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
    Text(stringResource(R.string.deleting_there_header), style = MaterialTheme.typography.titleSmall)
    Text(
      pluralStringResource(R.plurals.deleting_there_footer, count, count, size),
      style = MaterialTheme.typography.bodyMedium,
    )
    if (state.needsAccess) {
      Text(
        stringResource(R.string.space_access_body),
        color = MaterialTheme.colorScheme.error,
        modifier = Modifier.testTag("deleting.access"),
      )
    }
    Button(
      onClick = { confirming = true },
      enabled = !state.working && !state.needsAccess,
      colors = ButtonDefaults.buttonColors(containerColor = MaterialTheme.colorScheme.error),
      modifier = Modifier.testTag("deleting.delete"),
    ) {
      ButtonIcon(R.drawable.ic_delete)
      Text(pluralStringResource(R.plurals.deleting_delete_button, count, count))
    }
    OutlinedButton(
      onClick = actions.onBackUpAgain,
      enabled = !state.working,
      modifier = Modifier.testTag("deleting.keepPhone"),
    ) { Text(stringResource(R.string.deleting_keep_phone)) }
  }
  if (confirming) {
    AlertDialog(
      onDismissRequest = { confirming = false },
      title = { Text(pluralStringResource(R.plurals.space_confirm_title, count, count)) },
      text = { Text(stringResource(R.string.deleting_delete_confirm_message, size)) },
      confirmButton = {
        TextButton(
          onClick = {
            confirming = false
            actions.onDeleteHere()
          },
          modifier = Modifier.testTag("deleting.delete.confirm"),
        ) {
          Text(
            pluralStringResource(R.plurals.space_confirm_action, count, count),
            color = MaterialTheme.colorScheme.error,
          )
        }
      },
      dismissButton = { TextButton(onClick = { confirming = false }) { Text(stringResource(R.string.cancel)) } },
    )
  }
}
