package io.github.davidamacey.cropwright.backup

import android.annotation.SuppressLint
import java.io.File
import java.io.IOException
import kotlin.coroutines.coroutineContext
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.runInterruptible
import kotlinx.coroutines.withContext

/** Why an original could not be copied; the code is what the core keeps and the Backup screen words. */
enum class ExportProblem(
  val code: String,
) {
  NoSpace("no_space"),
  Unreadable("unreadable"),
  NoAccess("no_access"),
  Gone("gone"),
  Changed("changed"),
}

/** An original that could not be copied out of the media store. */
class ExportFailed(
  val problem: ExportProblem,
  message: String,
  cause: Throwable? = null,
) : IOException(message, cause)

/**
 * Copies one item's original into the app's cache folder, where the core reads it (SHA-256 and imohash in one pass)
 * and uploads it. The core needs a real file: its tus client keeps the upload's address in a `.tus` file beside the
 * one it sends, which a media store stream or `/proc/self/fd` cannot offer, and that file is what lets a stopped
 * upload continue from the server's offset.
 *
 * The file name is the item's reference and kind, so the same item always lands in the same place: a copy that is
 * still there with the right size is reused, and an interrupted upload finds its `.tus` file again.
 */
class ResourceReader(
  private val library: MediaLibrary,
  private val opener: OriginalOpener,
  private val folder: File,
  private val io: CoroutineDispatcher,
) {
  /** The items the references name, found by listing the library once; a reference with no item is not returned. */
  suspend fun resolve(refs: Set<String>): Map<String, MediaItem> =
    withContext(io) {
      val found = HashMap<String, MediaItem>()
      for (volume in library.volumes()) {
        for (kind in MediaKind.entries) {
          library.items(volume, kind, null).use { rows ->
            while (found.size < refs.size) {
              coroutineContext.ensureActive()
              val chunk = rows.next(CHUNK)
              if (chunk.isEmpty()) break
              chunk.forEach { item -> AssetRef.of(item).takeIf { it in refs }?.let { found[it] = item } }
            }
          }
        }
      }
      found
    }

  /**
   * The copy of `item`, made now or kept from an earlier run. Throws [ExportFailed]. The free-space check is on the
   * app's own export folder; the clearable cache of other apps is not space this app may count on.
   */
  @SuppressLint("UsableSpace")
  suspend fun export(item: MediaItem): File =
    withContext(io) {
      val target = fileOf(item)
      val stamp = item.modifiedSeconds * MILLIS
      if (target.isFile && target.length() == item.size && target.lastModified() == stamp) {
        return@withContext target
      }
      folder.mkdirs()
      if (folder.usableSpace < item.size + FREE_MARGIN_BYTES) {
        throw ExportFailed(ExportProblem.NoSpace, "not enough free space on the phone to copy ${item.size} bytes")
      }
      val part = File(folder, "${target.name}.part")
      try {
        copy(item, part)
        if (!part.renameTo(
            target,
          )
        ) {
          throw ExportFailed(ExportProblem.Unreadable, "the copy of item ${item.id} could not be put in place")
        }
        target.setLastModified(stamp)
      } catch (error: IOException) {
        // A read cut off by the cancel is no failure of the file.
        currentCoroutineContext().ensureActive()
        throw error as? ExportFailed
          ?: ExportFailed(ExportProblem.Unreadable, "item ${item.id} cannot be read: ${error.message}", error)
      } catch (error: SecurityException) {
        // Access to a picked photo expires; a revoked grant reads as a refusal, not as a missing file.
        throw ExportFailed(ExportProblem.NoAccess, "the phone no longer lets the app read item ${item.id}", error)
      } finally {
        part.delete()
      }
      target
    }

  /**
   * The blocking copy, in [runInterruptible]: a cancel interrupts the thread, which ends a read that heeds it and is
   * seen after one that does not.
   */
  private suspend fun copy(
    item: MediaItem,
    part: File,
  ) = runInterruptible(io) {
    opener.open(item).use { input ->
      part.outputStream().use { output ->
        val buffer = ByteArray(BUFFER_BYTES)
        while (true) {
          val read = input.read(buffer)
          if (Thread.interrupted()) throw InterruptedException()
          if (read < 0) break
          output.write(buffer, 0, read)
        }
      }
    }
  }

  /** Removes a copy and the upload address kept beside it (the file is finished with, or was only needed to read). */
  fun discard(item: MediaItem) {
    fileOf(item).delete()
    addressOf(item).delete()
  }

  /** Whether an upload of the item was started: the core keeps its address beside the copy. */
  fun resumable(item: MediaItem): Boolean = addressOf(item).isFile

  private fun addressOf(item: MediaItem) = File(folder, "${fileOf(item).name}.tus")

  /** The references that have a file in the export folder. */
  fun kept(): Set<String> = folder.list().orEmpty().mapTo(HashSet()) { refOf(it) }

  /**
   * Removes the half copies, and every file of a reference that is not in `queued`. Only the run that holds the gate
   * writes here, so nothing is in use when a run starts.
   */
  fun prune(queued: Set<String>) {
    folder
      .listFiles()
      .orEmpty()
      .filter { it.name.endsWith(".part") || refOf(it.name) !in queued }
      .forEach { it.delete() }
  }

  private fun refOf(name: String) = name.substringBefore('-')

  /** Where the copy of an item lives. */
  fun fileOf(item: MediaItem) = File(folder, "${AssetRef.of(item)}-${item.kind.name.lowercase()}")

  private companion object {
    const val CHUNK = 1000
    const val MILLIS = 1000L
    const val BUFFER_BYTES = 1 shl 20
    const val FREE_MARGIN_BYTES = 256L * 1024 * 1024
  }
}
