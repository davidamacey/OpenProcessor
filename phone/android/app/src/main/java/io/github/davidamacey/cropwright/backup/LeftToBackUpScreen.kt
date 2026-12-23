package io.github.davidamacey.cropwright.backup

import android.content.ContentUris
import android.graphics.Bitmap
import android.text.format.DateUtils
import android.text.format.Formatter
import android.util.Size
import androidx.activity.compose.BackHandler
import androidx.compose.foundation.Image
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.CenterAlignedTopAppBar
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.ListItem
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import io.github.davidamacey.cropwright.R
import io.github.davidamacey.cropwright.core.ResourceKind
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/**
 * The files still to back up, from the core's local queue (no server): a thumbnail, the date and the size of each,
 * a page at a time as the list is scrolled to its end.
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun LeftToBackUpScreen(
  model: BackupModel,
  onBack: () -> Unit,
  modifier: Modifier = Modifier,
) {
  BackHandler(onBack = onBack)
  val state by model.state.collectAsStateWithLifecycle()
  val rows = remember { mutableStateListOf<LeftRow>() }
  var next by remember { mutableStateOf<String?>(null) }
  var loaded by remember { mutableStateOf(false) }

  suspend fun more() {
    val page = model.leftPage(next)
    rows += page.rows
    next = page.next
    loaded = true
  }
  LaunchedEffect(Unit) { more() }
  Scaffold(
    modifier = modifier,
    topBar = {
      CenterAlignedTopAppBar(
        title = { Text(stringResource(R.string.backup_left_title)) },
        navigationIcon = {
          IconButton(onClick = onBack, modifier = Modifier.testTag("backup.left.back")) {
            Icon(painterResource(R.drawable.ic_arrow_back), contentDescription = stringResource(R.string.backup_back))
          }
        },
      )
    },
  ) { padding ->
    if (loaded && rows.isEmpty()) {
      Box(Modifier.fillMaxSize().padding(padding)) {
        Text(
          stringResource(emptyQueueWords(state.left, state.onServer)),
          modifier = Modifier.padding(16.dp).testTag("backup.left.empty"),
        )
      }
    } else {
      LazyColumn(Modifier.fillMaxSize().padding(padding)) {
        items(rows, key = { it.ref + it.kind }) { row ->
          LeftRowItem(row)
          if (row == rows.last() && next != null) LaunchedEffect(next) { more() }
        }
      }
    }
  }
}

@Composable
private fun LeftRowItem(row: LeftRow) {
  val context = LocalContext.current
  ListItem(
    leadingContent = { Thumbnail(row.item) },
    supportingContent = {
      Text(DateUtils.formatDateTime(context, row.createdMs, DateUtils.FORMAT_SHOW_DATE or DateUtils.FORMAT_SHOW_TIME))
    },
    trailingContent = {
      Text(
        row.size?.let { Formatter.formatFileSize(context, it) } ?: stringResource(R.string.backup_left_size_unknown),
        style = MaterialTheme.typography.bodySmall,
      )
    },
    modifier = Modifier.testTag("backup.left.row"),
  ) {
    val kind = if (row.kind == ResourceKind.VIDEO) R.string.backup_left_kind_video else R.string.backup_left_kind_photo
    Text(stringResource(kind))
  }
}

/**
 * A small picture of the file from the media store; nothing while it loads or when the file is gone.
 * https://developer.android.com/reference/android/content/ContentResolver#loadThumbnail(android.net.Uri,android.util.Size,android.os.CancellationSignal)
 */
@Composable
private fun Thumbnail(item: MediaItem?) {
  val context = LocalContext.current
  val bitmap by
    produceState<Bitmap?>(null, item) {
      value =
        item?.let {
          withContext(Dispatchers.IO) {
            runCatching {
              context.contentResolver.loadThumbnail(
                ContentUris.withAppendedId(collection(it.volume, it.kind), it.id),
                Size(THUMB_PX, THUMB_PX),
                null,
              )
            }.getOrNull()
          }
        }
    }
  Box(Modifier.size(THUMB_DP.dp).clip(RoundedCornerShape(6.dp))) {
    bitmap?.let { Image(it.asImageBitmap(), contentDescription = null, contentScale = ContentScale.Crop) }
  }
}

private const val THUMB_PX = 132
private const val THUMB_DP = 44
