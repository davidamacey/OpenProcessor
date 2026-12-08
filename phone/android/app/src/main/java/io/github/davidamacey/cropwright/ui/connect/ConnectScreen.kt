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
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardCapitalization
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import io.github.davidamacey.cropwright.R
import io.github.davidamacey.cropwright.ui.root.ConnectState

/**
 * Server address (typed or scanned), then the server's own sign-in page in the system browser, or, for a code made on
 * a signed-in computer, a confirm step and the wait for that computer's approval.
 */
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
  onJoin: () -> Unit,
  onSignInInstead: () -> Unit,
  onCancelPairing: () -> Unit,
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
      StatusRows(connect, ConnectActions(onCheck, onSignIn, onCancelSignIn, onJoin, onSignInInstead, onCancelPairing))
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

/** What the person can do on the connect screen, by state. */
private class ConnectActions(
  val onRetry: () -> Unit,
  val onSignIn: () -> Unit,
  val onCancelSignIn: () -> Unit,
  val onJoin: () -> Unit,
  val onSignInInstead: () -> Unit,
  val onCancelPairing: () -> Unit,
)

@Composable
private fun StatusRows(
  connect: ConnectState,
  actions: ConnectActions,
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
      FailureBlock(connect.sentence.resolve(), "connect.error", actions.onRetry, "connect.retry", live)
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
      Button(onClick = actions.onSignIn, modifier = Modifier.testTag("connect.signin")) {
        ButtonIcon(R.drawable.ic_key)
        Text(stringResource(R.string.connect_sign_in))
      }
    }

    ConnectState.SigningIn -> {
      WorkingRow(R.string.connect_signing_in, "connect.signingin", live)
      // a browser tab that is closed sends nothing back, so the way out is here
      Row(verticalAlignment = Alignment.CenterVertically) {
        TextButton(onClick = actions.onCancelSignIn, modifier = Modifier.testTag("connect.cancel")) {
          Text(stringResource(R.string.cancel))
        }
      }
    }

    is ConnectState.Confirm -> {
      ConfirmRows(connect, actions, live)
    }

    is ConnectState.AwaitingApproval -> {
      WorkingRow(R.string.connect_awaiting, "connect.awaiting", live)
      Text(
        stringResource(R.string.connect_awaiting_body, connect.library),
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
      )
      TextButton(onClick = actions.onCancelPairing, modifier = Modifier.testTag("connect.awaiting.cancel")) {
        Text(stringResource(R.string.cancel))
      }
    }
  }
}

@Composable
private fun ConfirmRows(
  confirm: ConnectState.Confirm,
  actions: ConnectActions,
  modifier: Modifier,
) {
  Column(verticalArrangement = Arrangement.spacedBy(8.dp), modifier = modifier) {
    Text(
      stringResource(R.string.connect_confirm_title, confirm.library, confirm.account),
      style = MaterialTheme.typography.titleMedium,
      modifier = Modifier.testTag("connect.confirm").semantics { heading() },
    )
    Text(
      stringResource(R.string.connect_confirm_body),
      style = MaterialTheme.typography.bodySmall,
      color = MaterialTheme.colorScheme.onSurfaceVariant,
    )
  }
  Button(onClick = actions.onJoin, modifier = Modifier.testTag("connect.join")) {
    ButtonIcon(R.drawable.ic_check_circle)
    Text(stringResource(R.string.connect_join))
  }
  OutlinedButton(onClick = actions.onSignInInstead, modifier = Modifier.testTag("connect.signin.instead")) {
    ButtonIcon(R.drawable.ic_key)
    Text(stringResource(R.string.connect_sign_in_instead))
  }
  TextButton(onClick = actions.onCancelPairing, modifier = Modifier.testTag("connect.cancel")) {
    Text(stringResource(R.string.cancel))
  }
}
