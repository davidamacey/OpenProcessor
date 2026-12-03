package io.github.davidamacey.cropwright.backup

import io.github.davidamacey.cropwright.core.BackupInterface
import io.github.davidamacey.cropwright.core.LocalResource
import io.github.davidamacey.cropwright.core.ResourceKind
import java.security.MessageDigest
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext

/** The folders the person chose to back up (`DCIM/Camera/`, ...); none chosen means every folder. */
data class FolderScope(
  val folders: Set<String> = emptySet(),
) {
  fun contains(item: MediaItem): Boolean = folders.isEmpty() || item.relativePath in folders

  fun fingerprint(): String = folders.sorted().joinToString("|")
}

/** The reference the core and the server know an item by: the SHA-256 of its volume and id, never the id itself. */
object AssetRef {
  fun of(item: MediaItem): String = of(item.volume, item.id)

  fun of(
    volume: String,
    id: Long,
  ): String =
    MessageDigest
      .getInstance("SHA-256")
      .digest("$volume:$id".toByteArray())
      .joinToString("") { "%02x".format(it) }
}

/** What one scan did. */
data class ScanReport(
  val full: Boolean,
  val listed: Long,
  val added: ULong,
  val changed: ULong,
)

/**
 * Lists the photos and videos of the chosen folders into the core's local asset list. The core remembers what it has
 * hashed, so listing is cheap: this class only decides how much of the media store to read (all of it, or what
 * changed since the last scan) and never decides what to upload.
 */
class MediaScanner(
  private val library: MediaLibrary,
  private val generations: Generations,
  private val core: BackupInterface,
  private val io: CoroutineDispatcher,
) {
  suspend fun scan(scope: FolderScope): ScanReport =
    withContext(io) {
      var report = ScanReport(full = false, listed = 0, added = 0UL, changed = 0UL)
      for (volume in library.volumes()) {
        val version = library.version(volume) ?: continue
        // Read before the query: a change made while it runs is seen again by the next scan.
        val generation = library.generation(volume)
        val last = generations.mark(volume)
        val full = last == null || last.version != version || last.scope != scope.fingerprint()
        val from = if (full) null else last?.generation
        report = report.copy(full = report.full || full)
        for (kind in MediaKind.entries) {
          library.items(volume, kind, from).use { rows ->
            while (true) {
              currentCoroutineContext().ensureActive()
              val rowsRead = rows.next(CHUNK)
              if (rowsRead.isEmpty()) break
              val chunk = rowsRead.filter(scope::contains)
              if (chunk.isEmpty()) continue
              val summary = core.list(chunk.map { resource(it) })
              report =
                report.copy(
                  listed = report.listed + chunk.size,
                  added = report.added + summary.added,
                  changed = report.changed + summary.changed,
                )
            }
          }
        }
        generations.record(volume, VolumeMark(version, generation, scope.fingerprint()))
      }
      report
    }

  private fun resource(item: MediaItem) =
    LocalResource(
      localRef = AssetRef.of(item),
      kind = if (item.kind == MediaKind.Image) ResourceKind.PHOTO else ResourceKind.VIDEO,
      modifiedMs = item.modifiedSeconds * MILLIS,
      size = item.size.coerceAtLeast(0).toULong(),
      createdMs = if (item.takenMillis > 0) item.takenMillis else item.addedSeconds * MILLIS,
    )

  private companion object {
    const val CHUNK = 1000
    const val MILLIS = 1000L
  }
}
