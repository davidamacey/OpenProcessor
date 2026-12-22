package io.github.davidamacey.cropwright.space

import io.github.davidamacey.cropwright.backup.MediaItem
import io.github.davidamacey.cropwright.backup.toLocalResource
import io.github.davidamacey.cropwright.core.BackupInterface
import io.github.davidamacey.cropwright.core.CancelToken
import io.github.davidamacey.cropwright.core.LocalResource
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.withContext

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
  /** Not named to the system: edited since it was offered, or the server no longer proves that it holds it. */
  val unproven: List<String> = emptyList(),
  /** The person said no to the system's question; the batches after it were not asked. */
  val declined: Boolean = false,
) {
  val gone: List<String> get() = deleted + missing

  operator fun plus(batch: PhoneDeletion) =
    PhoneDeletion(
      deleted + batch.deleted,
      missing + batch.missing,
      kept + batch.kept,
      unproven + batch.unproven,
      declined || batch.declined,
    )
}

/** Deletes assets of the phone by their references, a batch of at most [BATCH] per system call. */
class PhoneDeleter(
  private val core: BackupInterface,
  private val assets: PhoneAssets,
  private val deleter: LibraryDeleter,
  private val newCancel: () -> CancelToken,
  private val io: CoroutineDispatcher,
) {
  /**
   * With `proving`, each batch is proved by the server again right before the system is asked for it, and what was
   * edited since stays. `recorded` hears what each batch did before the next one is asked for: a later batch can fail
   * and the app can be killed at any time, and a photo that is gone but not recorded would be taken for one the person
   * deleted. The core keeps the batch the system is asked for (`startFreeing`), so that holds too for an app that is
   * killed before `recorded` is called; the next deletion settles what such an app left.
   */
  suspend fun delete(
    refs: List<String>,
    proving: Boolean,
    recorded: suspend (PhoneDeletion) -> Unit,
  ): PhoneDeletion {
    settleLeftovers()
    val items = assets.resolve(refs.toSet())
    val named = refs.filter { it in items }
    var outcome = PhoneDeletion(missing = refs.filter { it !in items })
    if (outcome.missing.isNotEmpty()) recorded(outcome)
    for (start in named.indices step BATCH) {
      val end = minOf(start + BATCH, named.size)
      val done = deleteBatch(named.subList(start, end), items, proving)
      recorded(done)
      outcome += done
      if (done.declined) {
        outcome += PhoneDeletion(kept = named.subList(end, named.size))
        break
      }
    }
    withContext(io) { core.settleFreeing(outcome.kept) }
    return outcome
  }

  private suspend fun deleteBatch(
    batch: List<String>,
    items: Map<String, MediaItem>,
    proving: Boolean,
  ): PhoneDeletion {
    val going = if (proving) stillProved(batch) else batch
    val unproven = batch - going.toSet()
    if (going.isEmpty()) return PhoneDeletion(unproven = unproven)
    withContext(io) { core.startFreeing(going) }
    return try {
      val gone = deleter.trash(going.map { items.getValue(it) })
      val (deleted, kept) = going.partition { it in gone }
      PhoneDeletion(deleted = deleted, kept = kept, unproven = unproven)
    } catch (_: DeletionDeclined) {
      PhoneDeletion(kept = going, unproven = unproven, declined = true)
    }
  }

  /** What an app that was killed in a deletion left on the core's list: only what is still on the phone stays known. */
  private suspend fun settleLeftovers() {
    val leftovers = withContext(io) { core.freeing() }
    if (leftovers.isEmpty()) return
    val stillHere = assets.resolve(leftovers.toSet()).keys.toList()
    withContext(io) { core.settleFreeing(stillHere) }
  }

  /**
   * The assets of the batch that the server proves now and that the media store lists the same before and after it was
   * asked. The core compares the listing before with what it hashed; an edit made during the question shows after it.
   */
  private suspend fun stillProved(batch: List<String>): List<String> {
    val before = listing(batch)
    val verdict = core.verifyForDeletion(batch, before.values.toList(), newCancel())
    val after = listing(batch)
    val proved = verdict.offered.mapTo(HashSet()) { it.localRef }
    return batch.filter { it in proved && before[it] == after[it] }
  }

  private suspend fun listing(refs: List<String>): Map<String, LocalResource> =
    assets.resolve(refs.toSet()).mapValues { it.value.toLocalResource() }

  companion object {
    /** The most assets one system call names (one batch of the free-up list). */
    const val BATCH = 500
  }
}
