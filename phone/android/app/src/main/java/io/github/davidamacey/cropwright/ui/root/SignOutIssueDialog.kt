package io.github.davidamacey.cropwright.ui.root

import androidx.compose.material3.AlertDialog
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.ui.res.stringResource
import io.github.davidamacey.cropwright.R
import io.github.davidamacey.cropwright.support.UiText

/** A sign-out the server did not confirm: stay signed in, or sign this phone out anyway. */
@Composable
fun SignOutIssueDialog(
  issue: UiText,
  onSignOutAnyway: () -> Unit,
  onStay: () -> Unit,
) {
  AlertDialog(
    onDismissRequest = onStay,
    title = { Text(stringResource(R.string.sign_out_failed_title)) },
    text = { Text(issue.resolve() + "\n\n" + stringResource(R.string.sign_out_anyway_key)) },
    confirmButton = {
      TextButton(onClick = onSignOutAnyway) {
        Text(stringResource(R.string.sign_out_anyway), color = MaterialTheme.colorScheme.error)
      }
    },
    dismissButton = {
      TextButton(onClick = onStay) { Text(stringResource(R.string.stay_signed_in)) }
    },
  )
}
