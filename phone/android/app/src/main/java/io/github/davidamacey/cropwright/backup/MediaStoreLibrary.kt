package io.github.davidamacey.cropwright.backup

import android.content.ContentResolver
import android.content.ContentUris
import android.content.Context
import android.database.Cursor
import android.net.Uri
import android.os.Bundle
import android.os.ParcelFileDescriptor
import android.provider.MediaStore
import java.io.FileNotFoundException
import java.io.InputStream

/**
 * The real media store: `MediaStore.Images` and `MediaStore.Video` of every external volume.
 * https://developer.android.com/training/data-storage/shared/media
 */
class MediaStoreLibrary(
  private val context: Context,
) : MediaLibrary {
  private val resolver: ContentResolver get() = context.contentResolver

  override fun volumes(): List<String> = MediaStore.getExternalVolumeNames(context).sorted()

  override fun version(volume: String): String? = MediaStore.getVersion(context, volume)

  override fun generation(volume: String): Long = MediaStore.getGeneration(context, volume)

  override fun items(
    volume: String,
    kind: MediaKind,
    fromGeneration: Long?,
  ): MediaCursor {
    val conditions =
      mutableListOf(
        "${MediaStore.MediaColumns.IS_PENDING} = 0",
        "${MediaStore.MediaColumns.IS_TRASHED} = 0",
      )
    val arguments = mutableListOf<String>()
    if (fromGeneration != null) {
      conditions += "${MediaStore.MediaColumns.GENERATION_MODIFIED} >= ?"
      arguments += fromGeneration.toString()
    }
    val query =
      Bundle().apply {
        putString(ContentResolver.QUERY_ARG_SQL_SELECTION, conditions.joinToString(" AND "))
        putStringArray(ContentResolver.QUERY_ARG_SQL_SELECTION_ARGS, arguments.toTypedArray())
        putString(ContentResolver.QUERY_ARG_SQL_SORT_ORDER, "${MediaStore.MediaColumns._ID} ASC")
      }
    val cursor = resolver.query(collection(volume, kind), PROJECTION, query, null)
    return StoreCursor(volume, kind, cursor ?: throw FileNotFoundException("the media store answered no cursor"))
  }

  private class StoreCursor(
    private val volume: String,
    private val kind: MediaKind,
    private val cursor: Cursor,
  ) : MediaCursor {
    private val id = cursor.getColumnIndexOrThrow(MediaStore.MediaColumns._ID)
    private val size = cursor.getColumnIndexOrThrow(MediaStore.MediaColumns.SIZE)
    private val modified = cursor.getColumnIndexOrThrow(MediaStore.MediaColumns.DATE_MODIFIED)
    private val taken = cursor.getColumnIndexOrThrow(MediaStore.MediaColumns.DATE_TAKEN)
    private val added = cursor.getColumnIndexOrThrow(MediaStore.MediaColumns.DATE_ADDED)
    private val path = cursor.getColumnIndexOrThrow(MediaStore.MediaColumns.RELATIVE_PATH)
    private val favourite = cursor.getColumnIndexOrThrow(MediaStore.MediaColumns.IS_FAVORITE)

    override fun next(limit: Int): List<MediaItem> {
      val rows = ArrayList<MediaItem>(limit)
      while (rows.size < limit && cursor.moveToNext()) {
        rows +=
          MediaItem(
            volume = volume,
            kind = kind,
            id = cursor.getLong(id),
            size = cursor.getLong(size),
            modifiedSeconds = cursor.getLong(modified),
            takenMillis = cursor.getLong(taken),
            addedSeconds = cursor.getLong(added),
            relativePath = cursor.getString(path).orEmpty(),
            favourite = cursor.getInt(favourite) != 0,
          )
      }
      return rows
    }

    override fun close() = cursor.close()
  }

  private companion object {
    val PROJECTION =
      arrayOf(
        MediaStore.MediaColumns._ID,
        MediaStore.MediaColumns.SIZE,
        MediaStore.MediaColumns.DATE_MODIFIED,
        MediaStore.MediaColumns.DATE_TAKEN,
        MediaStore.MediaColumns.DATE_ADDED,
        MediaStore.MediaColumns.RELATIVE_PATH,
        MediaStore.MediaColumns.IS_FAVORITE,
      )
  }
}

internal fun collection(
  volume: String,
  kind: MediaKind,
): Uri =
  when (kind) {
    MediaKind.Image -> MediaStore.Images.Media.getContentUri(volume)
    MediaKind.Video -> MediaStore.Video.Media.getContentUri(volume)
  }

/** The bytes of one item as stored, place tags included. */
fun interface OriginalOpener {
  fun open(item: MediaItem): InputStream
}

/**
 * Opens the original: `setRequireOriginal` asks the media store for the file without its redacted metadata, which
 * needs the place-tag permission, then the file descriptor is read as a stream.
 * https://developer.android.com/reference/android/provider/MediaStore#setRequireOriginal(android.net.Uri)
 */
class MediaStoreOpener(
  private val resolver: ContentResolver,
) : OriginalOpener {
  override fun open(item: MediaItem): InputStream {
    val uri = MediaStore.setRequireOriginal(ContentUris.withAppendedId(collection(item.volume, item.kind), item.id))
    val descriptor =
      resolver.openFileDescriptor(uri, "r") ?: throw FileNotFoundException("the item ${item.id} cannot be opened")
    return ParcelFileDescriptor.AutoCloseInputStream(descriptor)
  }
}
