package io.github.davidamacey.cropwright.browse

import android.text.format.Formatter
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import io.github.davidamacey.cropwright.R
import io.github.davidamacey.cropwright.core.PhotoInfo

/** The photo's information, as a sheet over the viewer. */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun InfoSheet(
  state: InfoState,
  onDismiss: () -> Unit,
  onRetry: () -> Unit,
  modifier: Modifier = Modifier,
) {
  ModalBottomSheet(onDismissRequest = onDismiss, modifier = modifier.testTag("info.sheet")) {
    InfoBody(state, onRetry)
  }
}

/** The sheet's content in its four states: reading, failed with the served sentence, and the information. */
@Composable
fun InfoBody(
  state: InfoState,
  onRetry: () -> Unit,
  modifier: Modifier = Modifier,
) {
  Column(
    modifier.fillMaxWidth().verticalScroll(rememberScrollState()).padding(16.dp),
    verticalArrangement = Arrangement.spacedBy(12.dp),
  ) {
    Text(
      stringResource(R.string.info_title),
      style = MaterialTheme.typography.titleLarge,
      modifier = Modifier.semantics { heading() },
    )
    when (state) {
      InfoState.Hidden -> {
        Unit
      }

      InfoState.Loading -> {
        Row(
          horizontalArrangement = Arrangement.spacedBy(12.dp),
          verticalAlignment = Alignment.CenterVertically,
          modifier = Modifier.testTag("info.loading"),
        ) {
          CircularProgressIndicator()
          Text(stringResource(R.string.info_loading))
        }
      }

      is InfoState.Failed -> {
        Text(state.sentence.resolve(), modifier = Modifier.testTag("info.failed"))
        Button(onClick = onRetry) { Text(stringResource(R.string.try_again)) }
      }

      is InfoState.Loaded -> {
        InfoContent(state.info)
      }
    }
  }
}

@Composable
fun InfoContent(
  info: PhotoInfo,
  modifier: Modifier = Modifier,
) {
  val context = LocalContext.current
  val locale = LocalConfiguration.current.locales[0]
  val rows =
    buildList {
      info.title?.let { add(stringResource(R.string.info_label_title) to it) }
      info.caption?.let { add(stringResource(R.string.info_label_caption) to it) }
      add(stringResource(R.string.info_label_name) to info.fileName)
      add(stringResource(R.string.info_label_size) to Formatter.formatFileSize(context, info.fileSizeBytes.toLong()))
      add(stringResource(R.string.info_label_format) to info.fileFormat)
      add(
        stringResource(R.string.info_label_dimensions) to
          stringResource(R.string.info_dimensions, info.width.toInt(), info.height.toInt()),
      )
      info.hdrLabel?.let { add(stringResource(R.string.info_label_range) to it) }
      info.panorama?.let { add(stringResource(R.string.info_label_panorama) to it) }
      info.motionNote?.let { add(stringResource(R.string.info_label_motion) to it) }
      info.takenLocal?.let { add(stringResource(R.string.info_label_taken) to InfoFormat.taken(it, locale)) }
      listOfNotNull(info.cameraMake, info.cameraModel).takeIf { it.isNotEmpty() }?.let {
        add(stringResource(R.string.info_label_camera) to it.joinToString(" "))
      }
      info.lensModel?.let { add(stringResource(R.string.info_label_lens) to it) }
      info.focalLengthMm?.let {
        add(stringResource(R.string.info_label_focal) to stringResource(R.string.info_focal_value, it))
      }
      info.placeLabel?.let { add(stringResource(R.string.info_label_place) to it) }
      info.albums.takeIf { it.isNotEmpty() }?.let {
        add(stringResource(R.string.info_label_albums) to it.joinToString(", ") { album -> album.title })
      }
      info.people.mapNotNull { it.name }.takeIf { it.isNotEmpty() }?.let {
        add(stringResource(R.string.info_label_people) to it.joinToString(", "))
      }
      info.objects.takeIf { it.isNotEmpty() }?.let {
        add(
          stringResource(R.string.info_label_objects) to
            it.joinToString(", ") { found -> "${found.displayName} (${found.count})" },
        )
      }
      info.keywords.takeIf { it.isNotEmpty() }?.let {
        add(stringResource(R.string.info_label_keywords) to it.joinToString(", "))
      }
      info.files.takeIf { it.isNotEmpty() }?.let {
        add(
          stringResource(R.string.info_label_files) to
            it.joinToString(
              "\n",
            ) { file ->
              "${file.displayName} (${file.format}, ${Formatter.formatFileSize(
                context,
                file.sizeBytes.toLong(),
              )})"
            },
        )
      }
      info.textOcr?.takeIf { it.isNotBlank() }?.let { add(stringResource(R.string.info_label_text) to it) }
      info.phoneHints.takeIf { it.isNotEmpty() }?.let {
        add(
          stringResource(R.string.info_label_hints) to
            it.joinToString("\n") { hint -> listOfNotNull(hint.label, hint.device, hint.model).joinToString(" · ") },
        )
      }
    }
  Column(modifier, verticalArrangement = Arrangement.spacedBy(12.dp)) {
    rows.forEach { (label, value) ->
      Column {
        Text(label, style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Text(value, style = MaterialTheme.typography.bodyLarge)
      }
    }
  }
}
