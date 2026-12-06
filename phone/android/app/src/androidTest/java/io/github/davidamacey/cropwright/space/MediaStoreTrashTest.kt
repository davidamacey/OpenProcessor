package io.github.davidamacey.cropwright.space

import android.net.Uri
import io.github.davidamacey.cropwright.backup.MediaItem
import io.github.davidamacey.cropwright.backup.MediaKind
import org.junit.Assert.assertEquals
import org.junit.Test

/** The trash request names exactly the items of its batch, on their own volume and kind. */
class MediaStoreTrashTest {
  private fun item(
    id: Long,
    kind: MediaKind,
  ) = MediaItem("external_primary", kind, id, 1, 1, 1, 1, "DCIM/Camera/", false)

  @Test
  fun theUrisAreExactlyTheBatchItems() {
    val batch = listOf(item(7, MediaKind.Image), item(9, MediaKind.Video))

    val uris: List<Uri> = MediaStoreTrash.uris(batch)

    assertEquals(
      listOf(
        "content://media/external_primary/images/media/7",
        "content://media/external_primary/video/media/9",
      ),
      uris.map { it.toString() },
    )
  }
}
