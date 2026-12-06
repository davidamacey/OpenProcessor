package io.github.davidamacey.cropwright.space

import io.github.davidamacey.cropwright.backup.MediaItem

/** The person said no to the system's own question. */
class DeletionDeclined : Exception("the person declined the system's question")

/**
 * Moves assets of the phone's library to the system trash. The system asks the person to confirm every call before
 * anything moves, so a call can never move more than it names.
 */
interface LibraryDeleter {
  /** Moves exactly `items` to the trash and answers the references that are gone afterwards. Throws [DeletionDeclined]. */
  suspend fun trash(items: List<MediaItem>): Set<String>
}

/** What the phone's library holds, as far as freeing up space and the delete syncs ask. */
interface PhoneAssets {
  /** The items the references name; a reference with no item is not returned. */
  suspend fun resolve(refs: Set<String>): Map<String, MediaItem>

  /** The references of every asset in these folders (`DCIM/Camera/`, ...). */
  suspend fun refsIn(folders: Set<String>): Set<String>
}

/** What a deletion from the phone did, by asset reference. */
data class PhoneDeletion(
  /** Gone from the phone now. */
  val deleted: List<String> = emptyList(),
  /** Not on the phone any more (the person deleted them already). */
  val missing: List<String> = emptyList(),
  /** Named but still there. */
  val kept: List<String> = emptyList(),
  /** The person said no to the system's question; the batches after it were not asked. */
  val declined: Boolean = false,
)

/** Deletes assets of the phone by their references, a batch of at most [BATCH] per system call. */
class PhoneDeleter(
  private val assets: PhoneAssets,
  private val deleter: LibraryDeleter,
) {
  suspend fun delete(refs: List<String>): PhoneDeletion {
    val items = assets.resolve(refs.toSet())
    val named = refs.filter { it in items }
    val missing = refs.filter { it !in items }
    val deleted = ArrayList<String>()
    val kept = ArrayList<String>()
    for (start in named.indices step BATCH) {
      val chunk = named.subList(start, minOf(start + BATCH, named.size))
      try {
        val gone = deleter.trash(chunk.map { items.getValue(it) })
        chunk.forEach { if (it in gone) deleted += it else kept += it }
      } catch (_: DeletionDeclined) {
        kept += named.subList(start, named.size)
        return PhoneDeletion(deleted, missing, kept, declined = true)
      }
    }
    return PhoneDeletion(deleted, missing, kept)
  }

  companion object {
    /** The most assets one system call names (one batch of the free-up list). */
    const val BATCH = 500
  }
}
