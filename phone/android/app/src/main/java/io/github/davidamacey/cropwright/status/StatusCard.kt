package io.github.davidamacey.cropwright.status

import android.text.format.Formatter
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import io.github.davidamacey.cropwright.R

/**
 * What the status card shows beyond the Backup tab's counts and last run: what the server says of this phone (its own
 * words), the last error of a run as it was served, and how much space freeing up has given back.
 */
data class StatusCardState(
  val serverSays: String? = null,
  val lastError: String? = null,
  val freedBytes: Long = 0,
  val freedCount: Int = 0,
) {
  val isEmpty: Boolean get() = serverSays == null && lastError == null && freedCount == 0
}

@Composable
fun StatusCard(
  state: StatusCardState,
  modifier: Modifier = Modifier,
) {
  if (state.isEmpty) return
  Column(
    modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 8.dp),
    verticalArrangement = Arrangement.spacedBy(4.dp),
  ) {
    state.serverSays?.let { Fact(R.string.status_server_says, it, "status.server") }
    if (state.freedCount > 0) {
      Fact(R.string.status_freed, Formatter.formatFileSize(LocalContext.current, state.freedBytes), "status.freed")
    }
    state.lastError?.let {
      Text(
        stringResource(R.string.status_last_error, it),
        color = MaterialTheme.colorScheme.error,
        style = MaterialTheme.typography.bodyMedium,
        modifier = Modifier.testTag("status.error"),
      )
    }
  }
}

@Composable
private fun Fact(
  label: Int,
  value: String,
  tag: String,
) {
  Text(
    stringResource(R.string.status_fact, stringResource(label), value),
    style = MaterialTheme.typography.bodyMedium,
    modifier = Modifier.testTag(tag),
  )
}
