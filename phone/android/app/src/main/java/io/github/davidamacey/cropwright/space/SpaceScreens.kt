package io.github.davidamacey.cropwright.space

import android.text.format.Formatter
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CenterAlignedTopAppBar
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.ListItem
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.pluralStringResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.unit.dp
import io.github.davidamacey.cropwright.R
import io.github.davidamacey.cropwright.ui.connect.ButtonIcon

/** What the Free up space screen asks for. */
data class SpaceActions(
  val onBack: () -> Unit,
  val onCheck: () -> Unit,
  val onDelete: () -> Unit,
  val onPickKept: () -> Unit,
)

/** The two ways into the space and deleting screens, from the Backup tab. */
@Composable
fun SpaceLinks(
  onFreeUp: () -> Unit,
  onDeleting: () -> Unit,
) {
  Column {
    ListItem(
      leadingContent = { Icon(painterResource(R.drawable.ic_smartphone), contentDescription = null) },
      modifier = Modifier.clickable(role = Role.Button, onClick = onFreeUp).testTag("space.link"),
    ) { Text(stringResource(R.string.space_link)) }
    ListItem(
      leadingContent = { Icon(painterResource(R.drawable.ic_delete), contentDescription = null) },
      modifier = Modifier.clickable(role = Role.Button, onClick = onDeleting).testTag("deleting.link"),
    ) { Text(stringResource(R.string.space_link_deleting)) }
  }
}

/** A screen of the Backup tab with its title and a way back. */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
internal fun SubScreen(
  title: Int,
  onBack: () -> Unit,
  modifier: Modifier = Modifier,
  content: @Composable () -> Unit,
) {
  Scaffold(
    modifier = modifier,
    topBar = {
      CenterAlignedTopAppBar(
        title = { Text(stringResource(title)) },
        navigationIcon = {
          IconButton(onClick = onBack, modifier = Modifier.testTag("subscreen.back")) {
            Icon(painterResource(R.drawable.ic_arrow_back), contentDescription = stringResource(R.string.browse_back))
          }
        },
      )
    },
  ) { padding ->
    Column(Modifier.fillMaxSize().padding(padding).verticalScroll(rememberScrollState())) { content() }
  }
}

/**
 * Free up space: the photos the server holds byte for byte, older than the setting and outside the folders kept on
 * this phone, offered with their count and size and trashed only after the person confirms here and in the
 * system's own question. Its states: off, checking, nothing to free, ready, deleting, done, failed, and no access.
 */
@Composable
fun FreeUpSpaceContent(
  state: SpaceUiState,
  actions: SpaceActions,
  modifier: Modifier = Modifier,
) {
  SubScreen(R.string.space_title, actions.onBack, modifier) {
    when (val phase = state.phase) {
      SpacePhase.Idle -> {
        Busy(stringResource(R.string.space_checking), "space.loading")
      }

      SpacePhase.Off -> {
        Message(R.string.space_off_title, "space.off", stringResource(R.string.space_off_body))
      }

      is SpacePhase.Checking -> {
        Busy(checkingWords(phase.checked), "space.loading")
      }

      SpacePhase.NeedsAccess -> {
        Message(
          R.string.space_access_title,
          "space.access",
          stringResource(R.string.space_access_body),
        )
      }

      is SpacePhase.NothingToFree -> {
        NothingFound(state.days, phase.notProven, actions.onCheck)
      }

      is SpacePhase.Ready -> {
        Offer(state, phase.offer, actions)
      }

      SpacePhase.Deleting -> {
        Busy(stringResource(R.string.space_deleting), "space.deleting")
      }

      is SpacePhase.Done -> {
        Done(phase, actions.onCheck)
      }

      is SpacePhase.Failed -> {
        Message(R.string.space_failed_title, "space.error", phase.sentence.resolve()) {
          Button(onClick = actions.onCheck, modifier = Modifier.testTag("space.again")) {
            Text(stringResource(R.string.space_try_again))
          }
        }
      }
    }
  }
}

@Composable
private fun checkingWords(checked: Int) =
  if (checked > 0) {
    pluralStringResource(R.plurals.space_checked, checked, checked)
  } else {
    stringResource(R.string.space_checking)
  }

@Composable
internal fun Busy(
  words: String,
  tag: String,
) {
  Column(
    Modifier.fillMaxWidth().padding(32.dp).testTag(tag),
    horizontalAlignment = Alignment.CenterHorizontally,
    verticalArrangement = Arrangement.spacedBy(12.dp),
  ) {
    CircularProgressIndicator()
    Text(words, style = MaterialTheme.typography.bodyMedium)
  }
}

@Composable
internal fun Message(
  title: Int,
  tag: String,
  body: String,
  action: @Composable () -> Unit = {},
) {
  Column(Modifier.fillMaxWidth().padding(24.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
    Text(stringResource(title), style = MaterialTheme.typography.titleMedium)
    Text(body, style = MaterialTheme.typography.bodyMedium, modifier = Modifier.testTag(tag))
    action()
  }
}

@Composable
private fun NothingFound(
  days: Int,
  notProven: Int,
  onCheck: () -> Unit,
) {
  Message(
    R.string.space_nothing_title,
    "space.empty",
    buildString {
      append(pluralStringResource(R.plurals.space_nothing_help, days, days))
      append(notProvenWords(notProven))
    },
  ) {
    OutlinedButton(onClick = onCheck, modifier = Modifier.testTag("space.again")) {
      Text(stringResource(R.string.space_again))
    }
  }
}

/** The sentence about the photos that stay because the server does not prove them, after a space; nothing for none. */
@Composable
private fun notProvenWords(count: Int): String =
  if (count > 0) " " + pluralStringResource(R.plurals.space_not_proven, count, count) else ""

@Composable
private fun Done(
  done: SpacePhase.Done,
  onCheck: () -> Unit,
) {
  val size = Formatter.formatFileSize(LocalContext.current, done.bytes)
  Message(
    if (done.declined) R.string.space_stopped_title else R.string.space_done_title,
    "space.done",
    buildString {
      append(stringResource(R.string.space_done_body, done.deleted, size))
      append(' ').append(stringResource(R.string.space_done_trash))
      if (done.declined) append(' ').append(stringResource(R.string.space_declined))
      append(notProvenWords(done.notProven))
    },
  ) {
    OutlinedButton(onClick = onCheck, modifier = Modifier.testTag("space.again")) {
      Text(stringResource(R.string.space_again))
    }
  }
}

@Composable
private fun Offer(
  state: SpaceUiState,
  offer: SpaceOffer,
  actions: SpaceActions,
) {
  var confirming by rememberSaveable { mutableStateOf(false) }
  val size = Formatter.formatFileSize(LocalContext.current, offer.bytes)
  Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
    Text(stringResource(R.string.space_offer_header), style = MaterialTheme.typography.titleSmall)
    Fact(R.string.space_count_label, offer.refs.size.toString(), "space.count")
    Fact(R.string.space_bytes_label, size, "space.bytes")
    Text(
      pluralStringResource(R.plurals.space_offer_footer, state.days, state.days),
      style = MaterialTheme.typography.bodySmall,
      color = MaterialTheme.colorScheme.onSurfaceVariant,
    )
  }
  HorizontalDivider()
  ListItem(
    trailingContent = {
      Text(
        if (state.keep.isEmpty()) {
          stringResource(R.string.space_keep_none)
        } else {
          pluralStringResource(R.plurals.space_keep_chosen, state.keep.size, state.keep.size)
        },
        color = MaterialTheme.colorScheme.primary,
      )
    },
    modifier = Modifier.clickable(role = Role.Button, onClick = actions.onPickKept).testTag("space.keep"),
  ) { Text(stringResource(R.string.space_keep)) }
  if (offer.keptByFolder > 0) {
    Text(
      pluralStringResource(R.plurals.space_kept_by_folders, offer.keptByFolder, offer.keptByFolder),
      style = MaterialTheme.typography.bodySmall,
      color = MaterialTheme.colorScheme.onSurfaceVariant,
      modifier = Modifier.padding(horizontal = 16.dp),
    )
  }
  Button(
    onClick = { confirming = true },
    colors = ButtonDefaults.buttonColors(containerColor = MaterialTheme.colorScheme.error),
    modifier = Modifier.padding(16.dp).testTag("space.free"),
  ) {
    ButtonIcon(R.drawable.ic_delete)
    Text(stringResource(R.string.space_free_button, size))
  }
  if (confirming) {
    AlertDialog(
      onDismissRequest = { confirming = false },
      title = { Text(pluralStringResource(R.plurals.space_confirm_title, offer.refs.size, offer.refs.size)) },
      text = { Text(stringResource(R.string.space_confirm_message, size)) },
      confirmButton = {
        TextButton(
          onClick = {
            confirming = false
            actions.onDelete()
          },
          modifier = Modifier.testTag("space.confirm"),
        ) {
          Text(
            pluralStringResource(R.plurals.space_confirm_action, offer.refs.size, offer.refs.size),
            color = MaterialTheme.colorScheme.error,
          )
        }
      },
      dismissButton = { TextButton(onClick = { confirming = false }) { Text(stringResource(R.string.cancel)) } },
    )
  }
}

@Composable
internal fun Fact(
  label: Int,
  value: String,
  tag: String,
) {
  ListItem(
    trailingContent = { Text(value) },
    modifier = Modifier.testTag(tag),
  ) { Text(stringResource(label)) }
}
