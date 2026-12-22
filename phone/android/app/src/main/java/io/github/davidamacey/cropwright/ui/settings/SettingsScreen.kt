package io.github.davidamacey.cropwright.ui.settings

import androidx.annotation.StringRes
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.toggleable
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CenterAlignedTopAppBar
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.ListItem
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.pluralStringResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import io.github.davidamacey.cropwright.R
import io.github.davidamacey.cropwright.backup.BackupServices
import io.github.davidamacey.cropwright.support.DeviceSettings
import io.github.davidamacey.cropwright.support.DeviceSettingsValues
import io.github.davidamacey.cropwright.support.UiText
import io.github.davidamacey.cropwright.ui.connect.ButtonIcon
import io.github.davidamacey.cropwright.ui.root.AppModel
import kotlinx.coroutines.launch

/** What the person sets for this phone, the way out, and what this app is. */
@Composable
fun SettingsScreen(
  model: AppModel,
  modifier: Modifier = Modifier,
) {
  val values by model.settings.collectAsStateWithLifecycle(initialValue = DeviceSettingsValues())
  val state by model.state.collectAsStateWithLifecycle()
  var confirming by rememberSaveable { mutableStateOf(false) }
  var changing by rememberSaveable { mutableStateOf(false) }
  val context = LocalContext.current
  val scope = rememberCoroutineScope()

  SettingsContent(
    values = values,
    about =
      AboutFacts(
        model.appVersion,
        state.server,
        state.libraryName.orEmpty(),
        state.deviceId.take(DEVICE_ID_SHOWN),
      ),
    cacheIssue = state.cacheIssue,
    onChange = model::changeSettings,
    onSignOut = { confirming = true },
    onChangeLibrary = { changing = true },
    modifier = modifier,
    onPause = { paused -> scope.launch { BackupServices.setPaused(context, paused) } },
  )
  if (confirming) {
    AlertDialog(
      onDismissRequest = { confirming = false },
      title = { Text(stringResource(R.string.sign_out_ask)) },
      text = { Text(stringResource(R.string.sign_out_message)) },
      confirmButton = {
        TextButton(
          onClick = {
            confirming = false
            model.signOut()
          },
          modifier = Modifier.testTag("settings.signout.confirm"),
        ) { Text(stringResource(R.string.sign_out), color = MaterialTheme.colorScheme.error) }
      },
      dismissButton = {
        TextButton(onClick = { confirming = false }) { Text(stringResource(R.string.cancel)) }
      },
    )
  }
  if (changing) {
    AlertDialog(
      onDismissRequest = { changing = false },
      title = { Text(stringResource(R.string.change_library_ask)) },
      text = { Text(stringResource(R.string.change_library_message)) },
      confirmButton = {
        TextButton(
          onClick = {
            changing = false
            model.changeLibrary()
          },
          modifier = Modifier.testTag("settings.changelibrary.confirm"),
        ) { Text(stringResource(R.string.change_library)) }
      },
      dismissButton = {
        TextButton(onClick = { changing = false }) { Text(stringResource(R.string.cancel)) }
      },
    )
  }
  state.changeLibraryIssue?.let { issue ->
    AlertDialog(
      onDismissRequest = model::dismissChangeLibraryIssue,
      title = { Text(stringResource(R.string.change_library_failed_title)) },
      text = { Text(issue.resolve()) },
      confirmButton = {
        TextButton(onClick = model::dismissChangeLibraryIssue) { Text(stringResource(R.string.ok)) }
      },
    )
  }
  state.signOutIssue?.let { issue ->
    AlertDialog(
      onDismissRequest = model::dismissSignOutIssue,
      title = { Text(stringResource(R.string.sign_out_failed_title)) },
      text = { Text(issue.resolve()) },
      confirmButton = {
        TextButton(onClick = { model.signOut(force = true) }) {
          Text(stringResource(R.string.sign_out_anyway), color = MaterialTheme.colorScheme.error)
        }
      },
      dismissButton = {
        TextButton(onClick = model::dismissSignOutIssue) { Text(stringResource(R.string.stay_signed_in)) }
      },
    )
  }
}

/** The About rows: facts about this app and this phone. */
data class AboutFacts(
  val version: String,
  val server: String,
  val library: String,
  val device: String,
)

private const val DEVICE_ID_SHOWN = 8

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun SettingsContent(
  values: DeviceSettingsValues,
  about: AboutFacts,
  cacheIssue: UiText?,
  onChange: ((DeviceSettingsValues) -> DeviceSettingsValues) -> Unit,
  onSignOut: () -> Unit,
  modifier: Modifier = Modifier,
  onPause: (Boolean) -> Unit = {},
  onChangeLibrary: () -> Unit = {},
) {
  Scaffold(
    modifier = modifier,
    topBar = { CenterAlignedTopAppBar(title = { Text(stringResource(R.string.settings_title)) }) },
  ) { padding ->
    Column(Modifier.fillMaxSize().padding(padding).verticalScroll(rememberScrollState())) {
      Section(R.string.settings_section_backup, R.string.settings_backup_footer) {
        SwitchRow(
          R.string.settings_wifi_only,
          values.wifiOnly,
          "settings.wifi",
        ) { on -> onChange { it.copy(wifiOnly = on) } }
        SwitchRow(R.string.settings_cellular, values.cellular, "settings.cellular", enabled = !values.wifiOnly) { on ->
          onChange { it.copy(cellular = on) }
        }
        SwitchRow(R.string.settings_pause, values.backupPaused, "settings.pause", onChange = onPause)
      }
      Section(R.string.settings_section_storage, R.string.settings_storage_footer) {
        ChoiceRow(
          title = R.string.settings_cache,
          valueText = stringResource(R.string.settings_cache_value, values.cacheGb),
          options = DeviceSettings.CACHE_CHOICES.map { it to stringResource(R.string.settings_cache_value, it) },
          tag = "settings.cache",
        ) { chosen -> onChange { it.copy(cacheGb = chosen) } }
        ChoiceRow(
          title = R.string.settings_free_up,
          valueText = freeUpWords(values.freeUpDays),
          options = DeviceSettings.FREE_UP_CHOICES.map { it to freeUpWords(it) },
          tag = "settings.freeup",
        ) { chosen -> onChange { it.copy(freeUpDays = chosen) } }
        cacheIssue?.let {
          Text(
            it.resolve(),
            color = MaterialTheme.colorScheme.error,
            style = MaterialTheme.typography.bodyMedium,
            modifier = Modifier.padding(horizontal = 16.dp, vertical = 8.dp).testTag("settings.cache.error"),
          )
        }
      }
      Section(R.string.settings_section_deleting, R.string.settings_deleting_footer) {
        SwitchRow(R.string.settings_delete_up, values.deleteSyncUp, "settings.deleteup") { on ->
          onChange { it.copy(deleteSyncUp = on) }
        }
        SwitchRow(R.string.settings_delete_down, values.deleteSyncDown, "settings.deletedown") { on ->
          onChange { it.copy(deleteSyncDown = on) }
        }
      }
      OutlinedButton(
        onClick = onChangeLibrary,
        modifier = Modifier.padding(horizontal = 16.dp, vertical = 8.dp).testTag("settings.changelibrary"),
      ) {
        ButtonIcon(R.drawable.ic_photo_library)
        Text(stringResource(R.string.change_library))
      }
      OutlinedButton(
        onClick = onSignOut,
        colors = ButtonDefaults.outlinedButtonColors(contentColor = MaterialTheme.colorScheme.error),
        modifier = Modifier.padding(horizontal = 16.dp, vertical = 8.dp).testTag("settings.signout"),
      ) {
        ButtonIcon(R.drawable.ic_logout)
        Text(stringResource(R.string.sign_out))
      }
      Section(R.string.settings_section_about, null) {
        FactRow(R.string.settings_version, about.version)
        FactRow(R.string.settings_server, about.server)
        FactRow(R.string.settings_library, about.library)
        FactRow(R.string.settings_this_phone, about.device)
      }
    }
  }
}

@Composable
private fun Section(
  @StringRes title: Int,
  @StringRes footer: Int?,
  content: @Composable () -> Unit,
) {
  Column(Modifier.fillMaxWidth().padding(top = 16.dp), verticalArrangement = Arrangement.spacedBy(0.dp)) {
    Text(
      stringResource(title),
      style = MaterialTheme.typography.titleSmall,
      color = MaterialTheme.colorScheme.primary,
      modifier = Modifier.padding(horizontal = 16.dp, vertical = 8.dp),
    )
    content()
    footer?.let {
      Text(
        stringResource(it),
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
        modifier = Modifier.padding(horizontal = 16.dp, vertical = 8.dp),
      )
    }
    HorizontalDivider()
  }
}

@Composable
private fun SwitchRow(
  @StringRes title: Int,
  checked: Boolean,
  tag: String,
  enabled: Boolean = true,
  onChange: (Boolean) -> Unit,
) {
  // The whole row is the control (one target of 48 dp or more, one TalkBack node); the switch only shows the state.
  ListItem(
    trailingContent = { Switch(checked = checked, onCheckedChange = null, enabled = enabled) },
    modifier =
      Modifier
        .toggleable(value = checked, enabled = enabled, role = Role.Switch, onValueChange = onChange)
        .testTag(tag),
  ) { Text(stringResource(title)) }
}

@Composable
private fun ChoiceRow(
  @StringRes title: Int,
  valueText: String,
  options: List<Pair<Int, String>>,
  tag: String,
  onSelect: (Int) -> Unit,
) {
  var open by remember { mutableStateOf(false) }
  Box {
    ListItem(
      trailingContent = {
        Text(valueText, color = MaterialTheme.colorScheme.primary, style = MaterialTheme.typography.bodyLarge)
      },
      modifier = Modifier.clickable(role = Role.DropdownList) { open = true }.testTag(tag),
    ) { Text(stringResource(title)) }
    DropdownMenu(expanded = open, onDismissRequest = { open = false }) {
      options.forEach { (value, text) ->
        DropdownMenuItem(
          text = { Text(text) },
          onClick = {
            open = false
            onSelect(value)
          },
          modifier = Modifier.testTag("$tag.$value"),
        )
      }
    }
  }
}

@Composable
private fun freeUpWords(days: Int): String =
  if (days == DeviceSettings.FREE_UP_NEVER) {
    stringResource(R.string.settings_free_up_never)
  } else {
    pluralStringResource(R.plurals.settings_free_up_value, days, days)
  }

@Composable
private fun FactRow(
  @StringRes title: Int,
  value: String,
) {
  // The value sits under its name: a server address is too long to share a line at 200 percent text size.
  ListItem(supportingContent = { Text(value) }) { Text(stringResource(title)) }
}
