package io.github.davidamacey.cropwright.browse

import androidx.annotation.StringRes
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import io.github.davidamacey.cropwright.R
import io.github.davidamacey.cropwright.support.UiText

/** The words of an empty screen: what it is, and the one next step. */
data class EmptyText(
  @StringRes val title: Int,
  @StringRes val help: Int,
)

/**
 * The four states of a browse screen (chapter 17 INTERFACE section 13, rule 5): reading, empty with one next step,
 * failed with the sentence the core served, and the content itself.
 */
@Composable
fun BrowseStateContent(
  state: BrowseState,
  empty: EmptyText,
  onRetry: () -> Unit,
  modifier: Modifier = Modifier,
  content: @Composable () -> Unit,
) {
  when (state) {
    BrowseState.Content -> {
      content()
    }

    BrowseState.Loading -> {
      Centered(modifier.testTag("browse.loading")) {
        CircularProgressIndicator()
        Text(stringResource(R.string.browse_loading), style = MaterialTheme.typography.bodyLarge)
      }
    }

    BrowseState.Empty -> {
      Centered(modifier.testTag("browse.empty")) {
        Text(stringResource(empty.title), style = MaterialTheme.typography.titleMedium, textAlign = TextAlign.Center)
        Text(stringResource(empty.help), style = MaterialTheme.typography.bodyLarge, textAlign = TextAlign.Center)
        Button(onClick = onRetry, modifier = Modifier.testTag("browse.retry")) {
          Text(stringResource(R.string.browse_check_again))
        }
      }
    }

    is BrowseState.Failed -> {
      Centered(modifier.testTag("browse.failed")) {
        Icon(
          painterResource(R.drawable.ic_cloud_off),
          contentDescription = null,
          tint = MaterialTheme.colorScheme.primary,
        )
        Text(
          text = state.sentence.resolve(),
          style = MaterialTheme.typography.bodyLarge,
          textAlign = TextAlign.Center,
          modifier = Modifier.testTag("browse.failed.sentence"),
        )
        Button(onClick = onRetry, modifier = Modifier.testTag("browse.retry")) {
          Text(stringResource(R.string.try_again))
        }
      }
    }
  }
}

@Composable
private fun Centered(
  modifier: Modifier,
  content: @Composable () -> Unit,
) {
  Column(
    modifier = modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(32.dp),
    horizontalAlignment = Alignment.CenterHorizontally,
    verticalArrangement = Arrangement.spacedBy(16.dp, Alignment.CenterVertically),
  ) {
    content()
  }
}

/** Shown above photos that are already on the screen when the last sync could not reach the server. */
@Composable
fun OfflineBanner(
  sentence: UiText,
  modifier: Modifier = Modifier,
) {
  Surface(
    color = MaterialTheme.colorScheme.secondaryContainer,
    modifier = modifier.fillMaxWidth().testTag("browse.banner"),
  ) {
    Row(
      modifier = Modifier.padding(horizontal = 16.dp, vertical = 8.dp),
      verticalAlignment = Alignment.CenterVertically,
      horizontalArrangement = Arrangement.spacedBy(12.dp),
    ) {
      Icon(painterResource(R.drawable.ic_cloud_off), contentDescription = null)
      Text(sentence.resolve(), style = MaterialTheme.typography.bodyMedium)
    }
  }
}
