package io.github.davidamacey.cropwright.ui.connect

import androidx.annotation.DrawableRes
import androidx.annotation.StringRes
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.size
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.unit.dp
import io.github.davidamacey.cropwright.R

/** A symbol beside a word: decorative, because the word says what the symbol does. */
@Composable
internal fun ButtonIcon(
  @DrawableRes icon: Int,
) {
  Icon(
    painter = painterResource(icon),
    contentDescription = null,
    modifier = Modifier.size(ButtonDefaults.IconSize),
  )
  Spacer(Modifier.size(ButtonDefaults.IconSpacing))
}

@Composable
internal fun NoteRow(
  @DrawableRes icon: Int,
  @StringRes text: Int,
  tag: String,
) {
  Row(
    verticalAlignment = Alignment.CenterVertically,
    horizontalArrangement = Arrangement.spacedBy(12.dp),
    modifier = Modifier.testTag(tag),
  ) {
    Icon(painter = painterResource(icon), contentDescription = null, tint = MaterialTheme.colorScheme.primary)
    Text(stringResource(text), style = MaterialTheme.typography.bodyLarge)
  }
}

@Composable
internal fun WorkingRow(
  @StringRes text: Int,
  tag: String,
  modifier: Modifier = Modifier,
) {
  Row(
    verticalAlignment = Alignment.CenterVertically,
    horizontalArrangement = Arrangement.spacedBy(12.dp),
    modifier = modifier.testTag(tag),
  ) {
    CircularProgressIndicator(modifier = Modifier.size(24.dp).clearAndSetSemantics { })
    Text(stringResource(text), style = MaterialTheme.typography.bodyLarge)
  }
}

/** A served refusal in the error colour, with the one act that retries. */
@Composable
internal fun FailureBlock(
  sentence: String,
  errorTag: String,
  onRetry: () -> Unit,
  retryTag: String,
  modifier: Modifier = Modifier,
) {
  Column(verticalArrangement = Arrangement.spacedBy(8.dp), modifier = modifier) {
    Text(
      text = sentence,
      color = MaterialTheme.colorScheme.error,
      style = MaterialTheme.typography.bodyLarge,
      modifier = Modifier.testTag(errorTag),
    )
    OutlinedButton(onClick = onRetry, modifier = Modifier.testTag(retryTag)) {
      ButtonIcon(R.drawable.ic_refresh)
      Text(stringResource(R.string.try_again))
    }
  }
}
