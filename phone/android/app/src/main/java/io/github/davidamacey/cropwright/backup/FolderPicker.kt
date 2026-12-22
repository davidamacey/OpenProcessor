package io.github.davidamacey.cropwright.backup

import androidx.annotation.StringRes
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.selection.toggleable
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Checkbox
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ListItem
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.unit.dp
import io.github.davidamacey.cropwright.R

/**
 * The folders of the phone with their photo and video counts; ticking none means every folder. `choices` is `null`
 * while the library is read.
 */
@Composable
fun FolderPicker(
  choices: List<FolderChoice>?,
  chosen: Set<String>,
  onDone: (Set<String>) -> Unit,
  onDismiss: () -> Unit,
  @StringRes title: Int = R.string.backup_folders_title,
  @StringRes help: Int = R.string.backup_folders_help,
  @StringRes confirm: Int = R.string.backup_folders_review,
  /** Whether confirming the choice as it was is allowed: a review of no change has nothing to ask. */
  confirmUnchanged: Boolean = false,
) {
  var selection by rememberSaveable { mutableStateOf(chosen.toList()) }
  AlertDialog(
    onDismissRequest = onDismiss,
    title = { Text(stringResource(title)) },
    text = {
      Column {
        Text(
          stringResource(help),
          style = MaterialTheme.typography.bodyMedium,
          color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        when {
          choices == null -> {
            CircularProgressIndicator(Modifier.padding(16.dp).testTag("folders.loading"))
          }

          choices.isEmpty() -> {
            Text(stringResource(R.string.backup_folders_none), Modifier.padding(vertical = 16.dp))
          }

          else -> {
            LazyColumn(Modifier.fillMaxWidth().testTag("folders.list")) {
              items(choices, key = { it.path }) { folder ->
                val on = folder.path in selection
                ListItem(
                  leadingContent = { Checkbox(checked = on, onCheckedChange = null) },
                  trailingContent = { Text(stringResource(R.string.backup_folders_count, folder.count)) },
                  modifier =
                    Modifier
                      .toggleable(
                        value = on,
                        role = Role.Checkbox,
                        onValueChange = { selection = if (it) selection + folder.path else selection - folder.path },
                      ).testTag("folders.${folder.path}"),
                ) { Text(folder.path.trimEnd('/')) }
              }
            }
          }
        }
      }
    },
    confirmButton = {
      TextButton(
        onClick = { onDone(selection.toSet()) },
        enabled = confirmUnchanged || selection.toSet() != chosen,
        modifier = Modifier.testTag("folders.done"),
      ) {
        Text(stringResource(confirm))
      }
    },
    dismissButton = {
      TextButton(onClick = { selection = emptyList() }, modifier = Modifier.testTag("folders.clear")) {
        Text(stringResource(R.string.backup_folders_clear))
      }
    },
  )
}
