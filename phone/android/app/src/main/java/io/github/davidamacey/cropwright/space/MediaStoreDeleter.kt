package io.github.davidamacey.cropwright.space

import android.content.ContentResolver
import android.content.ContentUris
import android.content.IntentSender
import android.net.Uri
import android.provider.MediaStore
import io.github.davidamacey.cropwright.backup.AssetRef
import io.github.davidamacey.cropwright.backup.MediaItem
import io.github.davidamacey.cropwright.backup.collection
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.withContext

/** The system's question, asked of the person: the answer is whether they agreed. */
fun interface SystemConfirm {
  suspend fun ask(request: IntentSender): Boolean
}

/** The two things the media store does for a trash call, apart from the person's answer. */
interface TrashRequests {
  /** The system's question for moving exactly these items to the trash. */
  fun request(items: List<MediaItem>): IntentSender

  /** The references among `items` that are still in the library (not trashed, not deleted). */
  fun remaining(items: List<MediaItem>): Set<String>
}

/**
 * The media store's trash request: `MediaStore.createTrashRequest` makes a `PendingIntent` for the system's own
 * confirmation ("move N items to the trash"); on approval the system sets `IS_TRASHED` on those items, which it
 * keeps for 30 days before it erases them. Each URI is built from an item of the batch (its volume, kind and id) and
 * nothing else, so the question names exactly the batch.
 * https://developer.android.com/reference/android/provider/MediaStore#createTrashRequest(android.content.ContentResolver,%20java.util.Collection%3Candroid.net.Uri%3E,%20boolean)
 */
class MediaStoreTrash(
  private val resolver: ContentResolver,
) : TrashRequests {
  override fun request(items: List<MediaItem>): IntentSender =
    MediaStore.createTrashRequest(resolver, uris(items), true).intentSender

  override fun remaining(items: List<MediaItem>): Set<String> {
    val left = HashSet<String>()
    items.groupBy { it.volume to it.kind }.forEach { (key, group) ->
      val (volume, kind) = key
      val ids = group.map { it.id }.toSet()
      // Trashed rows are left out of a query unless it asks for them: what is found is still in the library.
      resolver
        .query(
          collection(volume, kind),
          arrayOf(MediaStore.MediaColumns._ID),
          "${MediaStore.MediaColumns._ID} IN (${ids.joinToString(",")})",
          null,
          null,
        )?.use { cursor ->
          while (cursor.moveToNext()) left += AssetRef.of(volume, cursor.getLong(0))
        }
    }
    return left
  }

  companion object {
    /** The URIs of exactly these items. */
    fun uris(items: List<MediaItem>): List<Uri> =
      items.map { ContentUris.withAppendedId(collection(it.volume, it.kind), it.id) }
  }
}

/** Trashes through the system's question: the person confirms every batch; a no ends the deletion. */
class MediaStoreDeleter(
  private val requests: TrashRequests,
  private val confirm: SystemConfirm,
  private val io: CoroutineDispatcher,
) : LibraryDeleter {
  override suspend fun trash(items: List<MediaItem>): Set<String> {
    if (items.isEmpty()) return emptySet()
    if (!confirm.ask(requests.request(items))) throw DeletionDeclined()
    val left = withContext(io) { requests.remaining(items) }
    return items.map { AssetRef.of(it) }.toSet() - left
  }
}
