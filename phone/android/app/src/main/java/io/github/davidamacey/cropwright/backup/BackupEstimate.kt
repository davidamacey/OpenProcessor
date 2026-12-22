package io.github.davidamacey.cropwright.backup

import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext

/** How much a "Back up now" would send, so a large one is asked about first. */
data class BackupConfirm(
  val count: Int,
  val bytes: Long,
)

/** The photos and videos of the chosen folders and their size. */
data class Measure(
  val count: Int,
  val bytes: Long,
  /** Items the media store gives no size for: counted, never guessed. */
  val unsized: Int = 0,
)

object BackupEstimate {
  /** From this many photos and videos, "Back up now" asks before it starts. */
  const val CONFIRM_ABOVE = 100

  /** What waits in the core plus the library's items the core has not listed yet. */
  fun pending(
    assets: Int,
    backedUp: ULong,
    onServer: ULong,
    waiting: ULong,
    failed: ULong,
  ): Long = waiting.toLong() + maxOf(0L, assets - (backedUp + onServer + waiting + failed).toLong())

  fun needsConfirmation(pending: Long): Boolean = pending >= CONFIRM_ABOVE
}

/** How many items and bytes the chosen folders hold, read a chunk at a time like the folder picker's count. */
suspend fun MediaLibrary.measure(
  io: CoroutineDispatcher,
  scope: FolderScope,
): Measure =
  withContext(io) {
    var count = 0
    var bytes = 0L
    var unsized = 0
    for (volume in volumes()) {
      for (kind in MediaKind.entries) {
        items(volume, kind, null).use { rows ->
          while (true) {
            currentCoroutineContext().ensureActive()
            val read = rows.next(MEASURE_CHUNK)
            if (read.isEmpty()) break
            val chunk = read.filter(scope::contains)
            count += chunk.size
            bytes += chunk.sumOf { it.size.coerceAtLeast(0) }
            unsized += chunk.count { it.size <= 0 }
          }
        }
      }
    }
    Measure(count, bytes, unsized)
  }

private const val MEASURE_CHUNK = 1000
