package io.github.davidamacey.cropwright.backup

import android.text.format.DateUtils
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.CenterAlignedTopAppBar
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.ListItem
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.pluralStringResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.unit.dp
import io.github.davidamacey.cropwright.R
import io.github.davidamacey.cropwright.core.ResourceKind
import io.github.davidamacey.cropwright.space.SpaceLinks
import io.github.davidamacey.cropwright.status.StatusCard
import io.github.davidamacey.cropwright.ui.connect.ButtonIcon
import java.time.Instant

/** What the screen can ask for; the tab wires each to the system or the model. */
data class BackupActions(
  val onAllow: () -> Unit,
  val onOpenSettings: () -> Unit,
  val onBackUpNow: () -> Unit,
  val onChooseFolders: () -> Unit,
  val onFreeUp: () -> Unit = {},
  val onDeleting: () -> Unit = {},
)

/** The Backup tab: the counts, why backup cannot run, the folders, "Back up now" and what failed. */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun BackupContent(
  state: BackupUiState,
  actions: BackupActions,
  modifier: Modifier = Modifier,
) {
  Scaffold(
    modifier = modifier,
    topBar = { CenterAlignedTopAppBar(title = { Text(stringResource(R.string.backup_title)) }) },
  ) { padding ->
    Column(Modifier.fillMaxSize().padding(padding).verticalScroll(rememberScrollState())) {
      Counts(state)
      StatusCard(state.status)
      AccessNotice(state.access, actions)
      state.issue?.let {
        Text(
          it.resolve(),
          color = MaterialTheme.colorScheme.error,
          style = MaterialTheme.typography.bodyMedium,
          modifier = Modifier.padding(horizontal = 16.dp, vertical = 8.dp).testTag("backup.issue"),
        )
      }
      BackUpNow(state, actions)
      HorizontalDivider()
      FoldersRow(state.scope, actions.onChooseFolders)
      HorizontalDivider()
      SpaceLinks(actions.onFreeUp, actions.onDeleting)
      HorizontalDivider()
      Failures(state)
      Text(
        stringResource(R.string.backup_decides),
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
        modifier = Modifier.padding(horizontal = 16.dp, vertical = 8.dp).testTag("backup.decides"),
      )
      Text(
        stringResource(R.string.backup_network_note),
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
        modifier = Modifier.padding(horizontal = 16.dp, vertical = 4.dp),
      )
    }
  }
}

@Composable
private fun Counts(state: BackupUiState) {
  Column(Modifier.fillMaxWidth().padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
      Count(R.string.backup_count_backed_up, state.backedUp, "backup.count.backedup")
      Count(R.string.backup_count_waiting, state.waiting, "backup.count.waiting")
      Count(R.string.backup_count_failed, state.failed, "backup.count.failed", error = state.failed > 0)
    }
    val last = state.lastRunAt?.let { runCatching { Instant.parse(it).toEpochMilli() }.getOrNull() }
    Text(
      if (last == null) {
        stringResource(R.string.backup_never_run)
      } else {
        stringResource(R.string.backup_last_run, DateUtils.getRelativeTimeSpanString(last).toString())
      },
      style = MaterialTheme.typography.bodyMedium,
      color = MaterialTheme.colorScheme.onSurfaceVariant,
      modifier = Modifier.testTag("backup.last"),
    )
  }
}

@Composable
private fun Count(
  label: Int,
  value: Long,
  tag: String,
  error: Boolean = false,
) {
  Column(Modifier.testTag(tag)) {
    Text(
      value.toString(),
      style = MaterialTheme.typography.headlineMedium,
      color = if (error) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.onSurface,
    )
    Text(stringResource(label), style = MaterialTheme.typography.bodyMedium)
  }
}

@Composable
private fun AccessNotice(
  access: BackupAccess,
  actions: BackupActions,
) {
  val (title, body) =
    when {
      access.media == MediaAccess.Denied -> R.string.backup_access_denied_title to R.string.backup_access_denied_body
      !access.originals -> R.string.backup_access_place_title to R.string.backup_access_place_body
      access.media == MediaAccess.Partial -> R.string.backup_access_partial_title to R.string.backup_access_partial_body
      else -> return
    }
  Column(
    Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 8.dp).testTag("backup.access"),
    verticalArrangement = Arrangement.spacedBy(8.dp),
  ) {
    Text(stringResource(title), style = MaterialTheme.typography.titleMedium)
    Text(stringResource(body), style = MaterialTheme.typography.bodyMedium)
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
      Button(onClick = actions.onAllow, modifier = Modifier.testTag("backup.allow")) {
        Text(
          stringResource(
            if (access.media ==
              MediaAccess.Partial
            ) {
              R.string.backup_allow_more
            } else {
              R.string.backup_allow
            },
          ),
        )
      }
    }
    OutlinedButton(onClick = actions.onOpenSettings, modifier = Modifier.testTag("backup.settings")) {
      Text(stringResource(R.string.backup_open_settings))
    }
  }
}

@Composable
private fun BackUpNow(
  state: BackupUiState,
  actions: BackupActions,
) {
  Column(Modifier.fillMaxWidth().padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
    Button(
      onClick = actions.onBackUpNow,
      enabled = state.access.canBackUp && !state.running,
      modifier = Modifier.testTag("backup.now"),
    ) {
      ButtonIcon(R.drawable.ic_cloud_upload)
      Text(stringResource(R.string.backup_now))
    }
    if (state.running) {
      LinearProgressIndicator(Modifier.fillMaxWidth().testTag("backup.progress"))
      Text(stringResource(R.string.backup_running), style = MaterialTheme.typography.bodyMedium)
    }
  }
}

@Composable
private fun FoldersRow(
  scope: FolderScope,
  onClick: () -> Unit,
) {
  ListItem(
    trailingContent = {
      Text(
        if (scope.folders.isEmpty()) {
          stringResource(R.string.backup_folders_all)
        } else {
          pluralStringResource(R.plurals.backup_folders_chosen, scope.folders.size, scope.folders.size)
        },
        color = MaterialTheme.colorScheme.primary,
      )
    },
    modifier = Modifier.clickable(role = Role.Button, onClick = onClick).testTag("backup.folders"),
  ) { Text(stringResource(R.string.backup_folders)) }
}

@Composable
private fun Failures(state: BackupUiState) {
  if (state.failures.isEmpty()) return
  Column(Modifier.fillMaxWidth().testTag("backup.failures")) {
    Text(
      stringResource(R.string.backup_failed_title),
      style = MaterialTheme.typography.titleSmall,
      color = MaterialTheme.colorScheme.error,
      modifier = Modifier.padding(horizontal = 16.dp, vertical = 8.dp),
    )
    state.failures.forEach { failure ->
      ListItem(
        supportingContent = { Text(failure.sentence.resolve()) },
        trailingContent = {
          Text(pluralStringResource(R.plurals.backup_failed_attempts, failure.attempts, failure.attempts))
        },
        modifier = Modifier.testTag("backup.failure"),
      ) {
        Text(
          stringResource(
            when (failure.kind) {
              ResourceKind.PHOTO -> R.string.backup_kind_photo
              ResourceKind.VIDEO -> R.string.backup_kind_video
              else -> R.string.backup_kind_other
            },
          ),
        )
      }
    }
    if (state.failed > state.failures.size) {
      Text(
        stringResource(R.string.backup_failed_more, state.failures.size),
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
        modifier = Modifier.padding(horizontal = 16.dp, vertical = 8.dp),
      )
    }
    HorizontalDivider()
  }
}
