package io.github.davidamacey.cropwright.backup

import android.text.format.Formatter
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.pluralStringResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import io.github.davidamacey.cropwright.R

/** The question before a backup of a new folder choice starts: how many and how big, then Start backup or Cancel. */
@Composable
fun ReviewFolders(
  review: ScopeReview,
  onStart: () -> Unit,
  onCancel: () -> Unit,
) {
  val estimate = review.estimate
  AlertDialog(
    onDismissRequest = onCancel,
    title = { Text(stringResource(R.string.backup_review_title)) },
    text = {
      Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
        if (estimate == null) {
          CircularProgressIndicator(Modifier.testTag("folders.review.counting"))
        } else {
          Text(
            reviewWords(estimate),
            style = MaterialTheme.typography.titleMedium,
            modifier = Modifier.testTag("folders.review.summary"),
          )
        }
        Text(
          stringResource(
            if (review.wifiOnly) R.string.backup_review_wifi else R.string.backup_review_networks,
          ),
          style = MaterialTheme.typography.bodySmall,
          color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
      }
    },
    confirmButton = {
      TextButton(
        onClick = onStart,
        enabled = estimate != null && estimate.count > 0,
        modifier = Modifier.testTag("folders.review.start"),
      ) {
        Text(stringResource(R.string.backup_review_start))
      }
    },
    dismissButton = {
      TextButton(onClick = onCancel, modifier = Modifier.testTag("folders.review.cancel")) {
        Text(stringResource(R.string.cancel))
      }
    },
  )
}

/** "43 items · about 1.2 GB", "43 items · at least 1.2 GB, size unknown for some", "43 items · size unknown". */
@Composable
private fun reviewWords(estimate: Measure): String {
  if (estimate.count == 0) return stringResource(R.string.backup_review_nothing)
  val items = pluralStringResource(R.plurals.backup_review_items, estimate.count, estimate.count)
  val size = Formatter.formatFileSize(LocalContext.current, estimate.bytes)
  val part =
    when {
      estimate.bytes == 0L -> stringResource(R.string.backup_review_size_unknown)
      estimate.unsized == 0 -> stringResource(R.string.backup_review_size_about, size)
      else -> stringResource(R.string.backup_review_size_at_least, size)
    }
  return stringResource(R.string.backup_review_summary, items, part)
}
