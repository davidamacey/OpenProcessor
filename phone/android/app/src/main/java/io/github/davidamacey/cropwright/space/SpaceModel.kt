package io.github.davidamacey.cropwright.space

import io.github.davidamacey.cropwright.backup.BackupAccess
import io.github.davidamacey.cropwright.backup.BackupModel
import io.github.davidamacey.cropwright.backup.MediaAccess
import io.github.davidamacey.cropwright.backup.toLocalResource
import io.github.davidamacey.cropwright.core.BackupInterface
import io.github.davidamacey.cropwright.core.CancelToken
import io.github.davidamacey.cropwright.core.PhoneException
import io.github.davidamacey.cropwright.support.DeviceSettings
import io.github.davidamacey.cropwright.support.DeviceSettingsValues
import io.github.davidamacey.cropwright.support.UiText
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/** What the screen says about an offer of space: counts and sizes come from the core's proof. */
data class SpaceOffer(
  /** The assets that may go, by reference, oldest first. */
  val refs: List<String>,
  /** Bytes on the phone, by reference. */
  val sizes: Map<String, Long>,
  /** Assets kept back because they are in a keep-on-phone folder. */
  val keptByFolder: Int,
  /** Assets the server could not prove (queued again or declined). */
  val notProven: Int,
) {
  val bytes: Long get() = sizes.values.sum()

  fun bytesOf(refs: List<String>): Long = refs.sumOf { sizes[it] ?: 0L }
}

/** Where freeing up space is: checking, nothing to free, ready, deleting, done, failed. */
sealed interface SpacePhase {
  data object Idle : SpacePhase

  /** The setting is Never: nothing is offered and nobody is asked. */
  data object Off : SpacePhase

  /** Asking the server; `checked` photos so far. */
  data class Checking(
    val checked: Int,
  ) : SpacePhase

  /** Freeing up reads and deletes the whole library, which needs access to all of it. */
  data object NeedsAccess : SpacePhase

  data class NothingToFree(
    val notProven: Int,
  ) : SpacePhase

  data class Ready(
    val offer: SpaceOffer,
  ) : SpacePhase

  data object Deleting : SpacePhase

  data class Done(
    val deleted: Int,
    val bytes: Long,
    val declined: Boolean,
    /** Photos of the offer that stayed: edited since, or no longer proved by the server. */
    val notProven: Int = 0,
  ) : SpacePhase

  data class Failed(
    val sentence: UiText,
  ) : SpacePhase
}

data class SpaceUiState(
  val phase: SpacePhase = SpacePhase.Idle,
  /** The age the setting asks for. */
  val days: Int = DeviceSettingsValues().freeUpDays,
  /** The folders kept on this phone. */
  val keep: Set<String> = emptySet(),
)

/**
 * Free up space: the backed-up photos older than the setting and outside the keep folders, each proved by the server
 * byte for byte right before it is offered and again right before it is trashed, in batches the person confirmed. An
 * offer stands only while the person looks at it: it is dropped when they come back to the app. The core decides what
 * may be offered (`freeUpCandidates`, `verifyForDeletion`); this class pages through its answers, asks the media store
 * to trash and tells the core what went.
 */
class SpaceModel(
  private val core: BackupInterface,
  private val assets: PhoneAssets,
  private val phone: PhoneDeleter,
  private val store: SpaceStore,
  private val settings: suspend () -> DeviceSettingsValues,
  private val access: () -> BackupAccess,
  private val newCancel: () -> CancelToken,
  private val clock: () -> Long,
  private val scope: CoroutineScope,
  private val io: CoroutineDispatcher,
) {
  private val mutable = MutableStateFlow(SpaceUiState())
  val state: StateFlow<SpaceUiState> = mutable
  private var cancel: CancelToken? = null
  private var checkJob: Job? = null

  /** Reads the settings and the keep folders. */
  fun load() {
    scope.launch {
      val days = settings().freeUpDays
      val keep = store.keep()
      mutable.update { it.copy(days = days, keep = keep) }
    }
  }

  fun chooseKept(folders: Set<String>) {
    scope.launch {
      store.chooseKept(folders)
      mutable.update { it.copy(keep = folders, phase = SpacePhase.Idle) }
    }
  }

  /** Ends a check in flight; a deletion waiting for the person's answer is not stopped by leaving the screen. */
  fun stop() {
    cancel?.cancel()
    checkJob?.cancel()
  }

  /**
   * The person came back to the app: in between a photo may have been edited or deleted, so the offer goes and is made
   * again from the library as it is now. The system's own question pauses the app too, so a deletion under way goes on.
   */
  fun resumed() {
    if (mutable.value.phase !is SpacePhase.Ready) return
    mutable.update { it.copy(phase = SpacePhase.Idle) }
    check()
  }

  /** Counts what can go; nothing is deleted here. */
  fun check() {
    if (mutable.value.phase == SpacePhase.Deleting) return
    checkJob?.cancel()
    checkJob = scope.launch { checkNow() }
  }

  private suspend fun checkNow() {
    val days = settings().freeUpDays
    if (days == DeviceSettings.FREE_UP_NEVER) {
      mutable.update { it.copy(days = days, phase = SpacePhase.Off) }
      return
    }
    if (access().media != MediaAccess.Full) {
      mutable.update { it.copy(phase = SpacePhase.NeedsAccess) }
      return
    }
    val token = newCancel()
    cancel = token
    mutable.update { it.copy(phase = SpacePhase.Checking(0)) }
    try {
      val keep = store.keep()
      mutable.update { it.copy(days = days, keep = keep) }
      val keptRefs = if (keep.isEmpty()) emptySet() else assets.refsIn(keep)
      val cutoff = clock() - days * MS_PER_DAY
      val found = collect(cutoff, keptRefs, token)
      mutable.update { it.copy(phase = found) }
    } catch (_: PhoneException.Cancelled) {
      mutable.update { it.copy(phase = SpacePhase.Idle) }
    } catch (error: PhoneException) {
      mutable.update { it.copy(phase = SpacePhase.Failed(BackupModel.failureWords(error))) }
    }
  }

  private suspend fun collect(
    cutoff: Long,
    keptRefs: Set<String>,
    token: CancelToken,
  ): SpacePhase {
    val refs = ArrayList<String>()
    val sizes = LinkedHashMap<String, Long>()
    var keptByFolder = 0
    var notProven = 0
    var checked = 0
    var after: String? = null
    do {
      val page = withContext(io) { core.freeUpCandidates(cutoff, after, PhoneDeleter.BATCH.toUInt()) }
      val free = page.items.map { it.localRef }.filter { it !in keptRefs }
      keptByFolder += page.items.size - free.size
      val current = if (free.isEmpty()) emptyMap() else assets.resolve(free.toSet())
      // What the person deleted since the last run is neither offered nor counted as not proved.
      val wanted = free.filter { it in current }
      if (wanted.isNotEmpty()) {
        val verdict = core.verifyForDeletion(wanted, current.values.map { it.toLocalResource() }, token)
        verdict.offered.forEach {
          refs += it.localRef
          sizes[it.localRef] = it.sizeBytes.toLong()
        }
        notProven += verdict.refused.toInt()
      }
      checked += page.items.size
      mutable.update { it.copy(phase = SpacePhase.Checking(checked)) }
      after = page.next
    } while (after != null)
    return if (refs.isEmpty()) {
      SpacePhase.NothingToFree(
        notProven,
      )
    } else {
      SpacePhase.Ready(SpaceOffer(refs, sizes, keptByFolder, notProven))
    }
  }

  /**
   * Trashes the offer from the phone, one system call per batch of 500, each batch proved once more first; the system
   * asks the person each time. What went is forgotten by the core and added to the log batch by batch.
   */
  fun deleteOffered() {
    val found = (mutable.value.phase as? SpacePhase.Ready)?.offer ?: return
    mutable.update { it.copy(phase = SpacePhase.Deleting) }
    scope.launch {
      try {
        val result =
          phone.delete(found.refs, proving = true) { batch ->
            if (batch.gone.isNotEmpty()) withContext(io) { core.forget(batch.gone) }
            if (batch.deleted.isNotEmpty()) store.record(batch.deleted.size, found.bytesOf(batch.deleted), clock())
          }
        mutable.update { it.copy(phase = outcome(found, result)) }
      } catch (error: PhoneException) {
        mutable.update { it.copy(phase = SpacePhase.Failed(BackupModel.failureWords(error))) }
      }
    }
  }

  private fun outcome(
    offer: SpaceOffer,
    result: PhoneDeletion,
  ): SpacePhase {
    val notProven = result.unproven.size
    return if (result.deleted.isEmpty() && notProven > 0 && !result.declined) {
      SpacePhase.NothingToFree(notProven)
    } else {
      SpacePhase.Done(result.deleted.size, offer.bytesOf(result.deleted), result.declined, notProven)
    }
  }

  private companion object {
    const val MS_PER_DAY = 86_400_000L
  }
}
