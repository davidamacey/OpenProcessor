package io.github.davidamacey.cropwright.ui.connect

import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.CenterAlignedTopAppBar
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.ListItem
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import io.github.davidamacey.cropwright.R
import io.github.davidamacey.cropwright.core.ServerLibrary
import io.github.davidamacey.cropwright.ui.root.LibrariesState
import io.github.davidamacey.cropwright.ui.root.RegistrationState

/** Which of the person's libraries this phone backs up into. */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun LibraryChoiceContent(
  libraries: LibrariesState,
  onChoose: (ServerLibrary) -> Unit,
  onRetry: () -> Unit,
  onSignOut: () -> Unit,
  modifier: Modifier = Modifier,
  signingOut: Boolean = false,
) {
  Scaffold(
    modifier = modifier,
    topBar = {
      CenterAlignedTopAppBar(
        title = { Text(stringResource(R.string.library_title)) },
        actions = {
          TextButton(onClick = onSignOut, enabled = !signingOut, modifier = Modifier.testTag("library.signout")) {
            Text(stringResource(R.string.sign_out), color = MaterialTheme.colorScheme.error)
          }
        },
      )
    },
  ) { padding ->
    val live = Modifier.semantics { liveRegion = LiveRegionMode.Polite }
    if (signingOut) {
      Column(Modifier.fillMaxSize().padding(padding).padding(16.dp)) {
        WorkingRow(R.string.library_signing_out, "library.signingout", live)
      }
      return@Scaffold
    }
    when (libraries) {
      LibrariesState.Loading -> {
        Column(Modifier.fillMaxSize().padding(padding).padding(16.dp)) {
          WorkingRow(R.string.library_loading, "library.loading", live)
        }
      }

      is LibrariesState.Failed -> {
        Column(Modifier.fillMaxSize().padding(padding).padding(16.dp)) {
          FailureBlock(libraries.sentence.resolve(), "library.error", onRetry, "library.retry", live)
        }
      }

      is LibrariesState.Loaded -> {
        if (libraries.libraries.isEmpty()) {
          Column(
            Modifier
              .fillMaxSize()
              .padding(padding)
              .verticalScroll(rememberScrollState())
              .padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(16.dp),
          ) {
            NoteRow(R.drawable.ic_info, R.string.library_none, "library.empty")
            OutlinedButton(onClick = onRetry, modifier = Modifier.testTag("library.retry")) {
              ButtonIcon(R.drawable.ic_refresh)
              Text(stringResource(R.string.library_check_again))
            }
            Text(
              stringResource(R.string.library_none_help),
              style = MaterialTheme.typography.bodySmall,
              color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
          }
        } else {
          LazyColumn(Modifier.fillMaxSize().padding(padding)) {
            item {
              Text(
                stringResource(R.string.library_back_up_into),
                style = MaterialTheme.typography.titleSmall,
                color = MaterialTheme.colorScheme.primary,
                modifier = Modifier.padding(horizontal = 16.dp, vertical = 8.dp),
              )
            }
            items(libraries.libraries, key = { it.slug }) { library ->
              ListItem(
                supportingContent = { Text(library.slug) },
                modifier =
                  Modifier
                    .clickable { onChoose(library) }
                    .testTag("library.row.${library.slug}"),
              ) { Text(library.displayName) }
            }
          }
        }
      }
    }
  }
}

/** Telling the server about this phone, after the library is chosen. */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun RegisteringContent(
  registration: RegistrationState,
  onRetry: () -> Unit,
  onChooseAnother: () -> Unit,
  modifier: Modifier = Modifier,
) {
  Scaffold(
    modifier = modifier,
    topBar = { CenterAlignedTopAppBar(title = { Text(stringResource(R.string.register_title)) }) },
  ) { padding ->
    val live = Modifier.semantics { liveRegion = LiveRegionMode.Polite }
    Column(
      Modifier
        .fillMaxSize()
        .padding(padding)
        .verticalScroll(rememberScrollState())
        .padding(16.dp),
      verticalArrangement = Arrangement.spacedBy(16.dp),
    ) {
      when (registration) {
        RegistrationState.Working -> {
          WorkingRow(R.string.register_working, "register.working", live)
        }

        is RegistrationState.Failed -> {
          FailureBlock(registration.sentence.resolve(), "register.error", onRetry, "register.retry", live)
          OutlinedButton(onClick = onChooseAnother, modifier = Modifier.testTag("register.other")) {
            ButtonIcon(R.drawable.ic_list)
            Text(stringResource(R.string.register_other))
          }
        }
      }
    }
  }
}
