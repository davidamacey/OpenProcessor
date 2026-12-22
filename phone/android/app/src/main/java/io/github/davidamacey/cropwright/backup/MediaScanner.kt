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

private const val MILLIS_PER_SECOND = 1000L

/** The item as the core lists it; the core tells an edit by the date and the size. */
fun MediaItem.toLocalResource() =
  LocalResource(
    localRef = AssetRef.of(this),
    kind = if (kind == MediaKind.Image) ResourceKind.PHOTO else ResourceKind.VIDEO,
    modifiedMs = modifiedSeconds * MILLIS_PER_SECOND,
    size = size.coerceAtLeast(0).toULong(),
    createdMs = if (takenMillis > 0) takenMillis else addedSeconds * MILLIS_PER_SECOND,
  )

/** What one scan did. */
data class ScanReport(
  val full: Boolean,
  val listed: Long,
  val added: ULong,
  val changed: ULong,
  /** The items listed in this run, so the run can describe them once they are on the server. */
  val items: List<MediaItem> = emptyList(),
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
  /** [keep] gets everything found so far before a volume is marked as read, since no later scan lists it again. */
  suspend fun scan(
    scope: FolderScope,
    access: MediaAccess,
    keep: (List<MediaItem>) -> Unit = {},
  ): ScanReport =
    withContext(io) {
      // A store that knows nothing is a new one (signed in again): a mark left for another store would hide photos.
      val known = core.status()
      if (known.backedUp + known.onServer + known.waiting + known.failed == 0UL) generations.forget()
      var report = ScanReport(full = false, listed = 0, added = 0UL, changed = 0UL)
      val seen = ArrayList<MediaItem>()
      for (volume in library.volumes()) {
        val version = library.version(volume) ?: continue
        // Read before the query: a change made while it runs is seen again by the next scan.
        val generation = library.generation(volume)
        val last = generations.mark(volume)
        // Under "selected photos" the person can pick an older photo at any time, which changes no row either.
        val full =
          access == MediaAccess.Partial ||
            last == null ||
            last.version != version ||
            last.scope != scope.fingerprint() ||
            last.access != access
        val from = if (full) null else last.generation
        report = report.copy(full = report.full || full)
        for (kind in MediaKind.entries) {
          library.items(volume, kind, from).use { rows ->
            while (true) {
              currentCoroutineContext().ensureActive()
              val rowsRead = rows.next(CHUNK)
              // A read can block past a cancel; nothing is written after it.
              currentCoroutineContext().ensureActive()
              if (rowsRead.isEmpty()) break
              val chunk = rowsRead.filter(scope::contains)
              if (chunk.isEmpty()) continue
              val summary = core.list(chunk.map { it.toLocalResource() })
              seen += chunk
              report =
                report.copy(
                  listed = report.listed + chunk.size,
                  added = report.added + summary.added,
                  changed = report.changed + summary.changed,
                )
            }
          }
        }
        if (seen.isNotEmpty()) keep(seen)
        generations.record(volume, VolumeMark(version, generation, scope.fingerprint(), access))
      }
      report.copy(items = seen)
    }

  /**
   * Tells the core which assets are gone from the phone, and which wait outside the chosen folders. MediaStore never
   * lists deletions, so this reads the whole library (every folder, not only the chosen ones: an unchosen folder is
   * not a deleted one) and gives the core every reference; the core marks what it knows that is not among them. With a
   * narrowed choice the core also drops what waits for upload outside it. Returns how many resources were marked.
   *
   * It does nothing when the answer could be wrong: a volume that was scanned before is not mounted (an SD card
   * taken out), a volume came, went or changed while it was read, or the library answered nothing at all. The caller
   * calls it only with full access: under "selected photos" an unseen asset is neither deleted nor out of scope.
   */
  suspend fun reconcile(
    scope: FolderScope,
    nowMs: Long,
  ): ULong =
    withContext(io) {
      val mounted = mountedVersions()
      if (!mounted.keys.containsAll(generations.volumes())) return@withContext 0UL
      val present = HashSet<String>()
      val chosen = ArrayList<String>()
      for (volume in mounted.keys) {
        for (kind in MediaKind.entries) {
          library.items(volume, kind, null).use { rows ->
            while (true) {
              currentCoroutineContext().ensureActive()
              val chunk = rows.next(CHUNK)
              if (chunk.isEmpty()) break
              for (item in chunk) {
                val ref = AssetRef.of(item)
                present += ref
                if (scope.contains(item)) chosen += ref
              }
            }
          }
        }
      }
      // A card pulled out while it was read answers with fewer rows, not with an error.
      if (mountedVersions() != mounted) return@withContext 0UL
      currentCoroutineContext().ensureActive()
      if (present.isEmpty()) return@withContext 0UL
      if (scope.folders.isNotEmpty() && chosen.isNotEmpty()) core.dropOutsideScope(chosen)
      core.reconcilePresent(present.toList(), nowMs)
    }

  private fun mountedVersions(): Map<String, String?> = library.volumes().associateWith(library::version)

  private companion object {
    const val CHUNK = 1000
  }
}
