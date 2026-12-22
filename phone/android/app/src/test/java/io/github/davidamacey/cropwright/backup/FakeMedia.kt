package io.github.davidamacey.cropwright.backup

import io.github.davidamacey.cropwright.core.BackupInterface
import io.github.davidamacey.cropwright.core.BackupStatus
import io.github.davidamacey.cropwright.core.ListSummary
import io.github.davidamacey.cropwright.core.LocalResource
import io.mockk.every
import io.mockk.mockk

/** An item of the fake media store with the generation it was last modified at. */
data class FakeRow(
  val item: MediaItem,
  val generation: Long,
)

/**
 * A media store the tests drive: volumes with a version, a generation and rows. `items` answers the way the real
 * query does: every row, or the rows whose generation is at or after the one asked for.
 */
class FakeLibrary : MediaLibrary {
  class Volume(
    var version: String?,
    var generation: Long,
    val rows: MutableList<FakeRow> = mutableListOf(),
  )

  val volumes = mutableMapOf<String, Volume>()

  /** Told of every read of a cursor, so a test can change the phone while it is being read. */
  var onRead: (volume: String, rows: List<MediaItem>) -> Unit = { _, _ -> }
  val queries = mutableListOf<Triple<String, MediaKind, Long?>>()

  override fun volumes() = volumes.filterValues { it.version != null }.keys.toList()

  override fun version(volume: String) = volumes.getValue(volume).version

  override fun generation(volume: String) = volumes.getValue(volume).generation

  override fun items(
    volume: String,
    kind: MediaKind,
    fromGeneration: Long?,
  ): MediaCursor {
    queries += Triple(volume, kind, fromGeneration)
    val rows =
      volumes
        .getValue(volume)
        .rows
        .filter { it.item.kind == kind && (fromGeneration == null || it.generation >= fromGeneration) }
        .map { it.item }
    var next = 0
    return object : MediaCursor {
      override fun next(limit: Int): List<MediaItem> =
        rows.drop(next).take(limit).also {
          next += it.size
          onRead(volume, it)
        }

      override fun close() = Unit
    }
  }
}

fun photo(
  id: Long,
  folder: String = "DCIM/Camera/",
  volume: String = "external_primary",
) = MediaItem(
  volume = volume,
  kind = MediaKind.Image,
  id = id,
  size = 2_000_000 + id,
  modifiedSeconds = 1_700_000_000 + id,
  takenMillis = 1_699_000_000_000 + id,
  addedSeconds = 1_700_000_000,
  relativePath = folder,
  favourite = false,
)

fun video(
  id: Long,
  folder: String = "DCIM/Camera/",
) = photo(id, folder).copy(kind = MediaKind.Video, size = 40_000_000 + id)

/** The core's backup object with `list` recording what it was given. */
class RecordingCore {
  val listed = mutableListOf<List<LocalResource>>()
  val core: BackupInterface = mockk(relaxed = true)

  /** The assets the store holds; a new or emptied store holds none. */
  val known = mutableSetOf<String>()

  init {
    every { core.list(capture(listed)) } answers
      {
        known += listed.last().map { it.localRef }
        ListSummary(added = listed.last().size.toULong(), changed = 0UL, unchanged = 0UL)
      }
    every { core.status() } answers { BackupStatus(0UL, 0UL, known.size.toULong(), 0UL) }
  }

  val refs: List<String> get() = listed.flatten().map { it.localRef }
}
