package io.github.davidamacey.cropwright.ui.connect

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.CenterAlignedTopAppBar
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardCapitalization
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import io.github.davidamacey.cropwright.R
import io.github.davidamacey.cropwright.ui.root.ConnectState

/** Server address (typed or scanned), then the server's own sign-in page in the system browser. */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ConnectContent(
  address: String,
  connect: ConnectState,
  onAddressChange: (String) -> Unit,
  onScan: () -> Unit,
  onCheck: () -> Unit,
  onSignIn: () -> Unit,
  onCancelSignIn: () -> Unit,
  modifier: Modifier = Modifier,
) {
  Scaffold(
    modifier = modifier,
    topBar = { CenterAlignedTopAppBar(title = { Text(stringResource(R.string.connect_title)) }) },
  ) { padding ->
    Column(
      modifier =
        Modifier
          .fillMaxSize()
          .padding(padding)
          .verticalScroll(rememberScrollState())
          .padding(horizontal = 16.dp, vertical = 8.dp),
      verticalArrangement = Arrangement.spacedBy(16.dp),
    ) {
      Text(
        text = stringResource(R.string.connect_section_server),
        style = MaterialTheme.typography.titleSmall,
        color = MaterialTheme.colorScheme.primary,
      )
      OutlinedTextField(
        value = address,
        onValueChange = onAddressChange,
        modifier = Modifier.fillMaxWidth().testTag("connect.address"),
        label = { Text(stringResource(R.string.connect_address_label)) },
        singleLine = true,
        keyboardOptions =
          KeyboardOptions(
            capitalization = KeyboardCapitalization.None,
            autoCorrectEnabled = false,
            keyboardType = KeyboardType.Uri,
            imeAction = ImeAction.Go,
          ),
        keyboardActions = KeyboardActions(onGo = { onCheck() }),
      )
      OutlinedButton(onClick = onScan, modifier = Modifier.testTag("connect.scan")) {
        ButtonIcon(R.drawable.ic_qr_code_scanner)
        Text(stringResource(R.string.connect_scan))
      }
      Text(
        text = stringResource(R.string.connect_address_footer),
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
      )
      StatusRows(connect, onCheck, onSignIn, onCancelSignIn)
      // a failure has its own "Try again"; the check button is for the first time
      if (connect is ConnectState.Empty) {
        Button(onClick = onCheck, modifier = Modifier.testTag("connect.check")) {
          ButtonIcon(R.drawable.ic_lan)
          Text(stringResource(R.string.connect_check))
        }
      }
    }
  }
}

@Composable
private fun StatusRows(
  connect: ConnectState,
  onRetry: () -> Unit,
  onSignIn: () -> Unit,
  onCancel: () -> Unit,
) {
  val live = Modifier.semantics { liveRegion = LiveRegionMode.Polite }
  when (connect) {
    ConnectState.Empty -> {
      NoteRow(R.drawable.ic_info, R.string.connect_empty, "connect.empty")
    }

    ConnectState.Checking -> {
      WorkingRow(R.string.connect_checking, "connect.checking", live)
    }

    is ConnectState.Failed -> {
      FailureBlock(connect.sentence.resolve(), "connect.error", onRetry, "connect.retry", live)
    }

    is ConnectState.Offered -> {
      Column(verticalArrangement = Arrangement.spacedBy(8.dp), modifier = live) {
        NoteRow(R.drawable.ic_check_circle, R.string.connect_ready, "connect.ready")
        connect.lines.forEach { line ->
          Text(
            line,
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
          )
        }
      }
      Button(onClick = onSignIn, modifier = Modifier.testTag("connect.signin")) {
        ButtonIcon(R.drawable.ic_key)
        Text(stringResource(R.string.connect_sign_in))
      }
    }

    ConnectState.SigningIn -> {
      WorkingRow(R.string.connect_signing_in, "connect.signingin", live)
      // a browser tab that is closed sends nothing back, so the way out is here
      Row(verticalAlignment = Alignment.CenterVertically) {
        TextButton(onClick = onCancel, modifier = Modifier.testTag("connect.cancel")) {
          Text(stringResource(R.string.cancel))
        }
      }
    }
  }
}
