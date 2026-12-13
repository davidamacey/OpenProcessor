package io.github.davidamacey.cropwright.backup

import java.io.Closeable
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.withContext
import kotlinx.serialization.Serializable

@Serializable enum class MediaKind { Image, Video }

/** One photo or video of the phone's media store, with the columns the backup reads. */
@Serializable
data class MediaItem(
  val volume: String,
  val kind: MediaKind,
  val id: Long,
  val size: Long,
  val modifiedSeconds: Long,
  val takenMillis: Long,
  val addedSeconds: Long,
  /** The folder, as MediaStore names it, for example `DCIM/Camera/`. */
  val relativePath: String,
  val favourite: Boolean,
)

/** Rows of one query, read a chunk at a time so a library of 100,000 never sits in memory. */
interface MediaCursor : Closeable {
  /** The next rows, at most `limit`; empty at the end. */
  fun next(limit: Int): List<MediaItem>
}

/**
 * The phone's media store, as far as the backup needs it. The real one is [MediaStoreLibrary]; the tests use a
 * fake with the same rules. Calls block: callers run them off the main thread.
 */
interface MediaLibrary {
  /** The volumes that are mounted now (`MediaStore.getExternalVolumeNames`). */
  fun volumes(): List<String>

  /** The volume's version, or `null` when it is not mounted; a change means generations were reset. */
  fun version(volume: String): String?

  /** The latest generation of the volume. */
  fun generation(volume: String): Long

  /** Items of one kind: all of them, or only those modified at or after `fromGeneration`. */
  fun items(
    volume: String,
    kind: MediaKind,
    fromGeneration: Long?,
  ): MediaCursor
}

/** A folder of the phone that holds photos or videos. */
data class FolderChoice(
  val path: String,
  val count: Int,
)

/** Every folder of every volume that holds a photo or a video, with how many, by name. */
suspend fun MediaLibrary.folderChoices(io: CoroutineDispatcher): List<FolderChoice> =
  withContext(io) {
    val counts = HashMap<String, Int>()
    for (volume in volumes()) {
      for (kind in MediaKind.entries) {
        items(volume, kind, null).use { rows ->
          while (true) {
            val chunk = rows.next(FOLDER_CHUNK)
            if (chunk.isEmpty()) break
            chunk.forEach { counts.merge(it.relativePath, 1, Int::plus) }
          }
        }
      }
    }
    counts.map { FolderChoice(it.key, it.value) }.sortedBy { it.path.lowercase() }
  }

private const val FOLDER_CHUNK = 1000
