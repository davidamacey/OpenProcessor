package io.github.davidamacey.cropwright.backup

import java.io.Closeable

enum class MediaKind { Image, Video }

/** One photo or video of the phone's media store, with the columns the backup reads. */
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
