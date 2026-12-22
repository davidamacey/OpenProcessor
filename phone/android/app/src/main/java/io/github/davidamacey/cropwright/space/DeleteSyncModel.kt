package io.github.davidamacey.cropwright.space

import io.github.davidamacey.cropwright.R
import io.github.davidamacey.cropwright.backup.BackupAccess
import io.github.davidamacey.cropwright.backup.BackupModel
import io.github.davidamacey.cropwright.backup.MediaAccess
import io.github.davidamacey.cropwright.core.BackupInterface
import io.github.davidamacey.cropwright.core.CancelToken
import io.github.davidamacey.cropwright.core.DeletedAsset
import io.github.davidamacey.cropwright.core.HeldAsset
import io.github.davidamacey.cropwright.core.PhoneException
import io.github.davidamacey.cropwright.support.DeviceSettingsValues
import io.github.davidamacey.cropwright.support.UiText
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/** A result line the person can read; `undoIds` is set after a trash and clears at the next act. */
data class DeleteSyncDone(
  val sentence: UiText,
  val undoIds: List<String> = emptyList(),
)

sealed interface DeleteSyncLoad {
  data object Loading : DeleteSyncLoad

  data object Loaded : DeleteSyncLoad

  data class Failed(
    val sentence: UiText,
  ) : DeleteSyncLoad
}

data class DeleteSyncUiState(
  val load: DeleteSyncLoad = DeleteSyncLoad.Loading,
  val up: Boolean = false,
  val down: Boolean = false,
  /** Deleted on this phone, still in the library. */
  val deletedHere: List<DeletedAsset> = emptyList(),
  /** Deleted or trashed in the library, still on this phone. */
  val deletedThere: List<HeldAsset> = emptyList(),
  val done: DeleteSyncDone? = null,
  val working: Boolean = false,
  /** Deleting here needs access to all of the library. */
  val needsAccess: Boolean = false,
) {
  val bytesThere: Long get() = deletedThere.sumOf { it.sizeBytes.toLong() }
}

/**
 * Delete sync, both ways, always asking: the photos the person deleted on this phone that the library still holds
 * (offered for the library's trash), and the photos the library deleted or trashed that are still on this phone
 * (offered for deletion here). Each list is offered only while its switch is on, and every act waits for the
 * person's confirmation; the core decides what is on each list.
 */
class DeleteSyncModel(
  private val core: BackupInterface,
  private val phone: PhoneDeleter,
  private val settings: suspend () -> DeviceSettingsValues,
  private val setSwitch: suspend ((DeviceSettingsValues) -> DeviceSettingsValues) -> Unit,
  private val access: () -> BackupAccess,
  private val newCancel: () -> CancelToken,
  private val clock: () -> Long,
  private val scope: CoroutineScope,
  private val io: CoroutineDispatcher,
) {
  private val mutable = MutableStateFlow(DeleteSyncUiState())
  val state: StateFlow<DeleteSyncUiState> = mutable

  /** Reads the two lists from the core, each only while its switch is on. */
  fun refresh() {
    scope.launch { refreshNow() }
  }

  private suspend fun refreshNow() {
    mutable.update { it.copy(load = DeleteSyncLoad.Loading) }
    try {
      val values = settings()
      val up = if (values.deleteSyncUp) withContext(io) { all(::readDeletedHere) } else emptyList()
      val down = if (values.deleteSyncDown) withContext(io) { all(::readDeletedThere) } else emptyList()
      mutable.update {
        it.copy(
          load = DeleteSyncLoad.Loaded,
          up = values.deleteSyncUp,
          down = values.deleteSyncDown,
          deletedHere = up,
          deletedThere = down,
          needsAccess = access().media != MediaAccess.Full,
        )
      }
    } catch (error: PhoneException) {
      mutable.update { it.copy(load = DeleteSyncLoad.Failed(BackupModel.failureWords(error))) }
    }
  }

  fun switchUp(on: Boolean) = switch { it.copy(deleteSyncUp = on) }

  fun switchDown(on: Boolean) = switch { it.copy(deleteSyncDown = on) }

  private fun switch(change: (DeviceSettingsValues) -> DeviceSettingsValues) {
    scope.launch {
      setSwitch(change)
      refreshNow()
    }
  }

  /** Moves the originals the person deleted here to the library's trash. */
  fun trashOnServer() =
    act {
      val refs = mutable.value.deletedHere.map { it.localRef }
      val ids = core.trashDeleted(refs, newCancel())
      mutable.update { it.copy(deletedHere = emptyList(), done = DeleteSyncDone(movedWords(ids.size), ids)) }
    }

  /** The person keeps what they deleted here in the library: the core stops asking. */
  fun keepInLibrary() =
    act {
      withContext(io) { core.forget(mutable.value.deletedHere.map { it.localRef }) }
      mutable.update { it.copy(deletedHere = emptyList(), done = null) }
    }

  /** Takes the photos back out of the library's trash. */
  fun undoTrash() {
    val ids =
      mutable.value.done
        ?.undoIds
        ?.takeIf { it.isNotEmpty() } ?: return
    act {
      val restored = core.restoreOnServer(ids, newCancel()).toInt()
      mutable.update { it.copy(done = DeleteSyncDone(UiText.Plural(R.plurals.deleting_restored, restored))) }
    }
  }

  /**
   * Trashes what the library deleted from this phone (the system asks once more per batch); each batch is recorded and
   * leaves the list as soon as it is gone. Not proved first: the library erased its copy, which is why it asks.
   */
  fun deleteHere() =
    act {
      // Under "selected photos" an asset the app does not see is not a deleted one.
      if (access().media != MediaAccess.Full) return@act
      val refs = mutable.value.deletedThere.map { it.localRef }
      val result =
        phone.delete(refs, proving = false) { batch ->
          val gone = batch.gone.toSet()
          if (gone.isNotEmpty()) withContext(io) { core.phoneDeleted(batch.gone, clock()) }
          mutable.update { s -> s.copy(deletedThere = s.deletedThere.filter { it.localRef !in gone }) }
        }
      val words =
        if (result.declined) {
          UiText.Plural(R.plurals.deleting_deleted_declined, result.deleted.size)
        } else {
          UiText.Plural(R.plurals.deleting_deleted_here, result.deleted.size)
        }
      mutable.update { it.copy(done = DeleteSyncDone(words)) }
    }

  /** The person keeps these photos on this phone and wants them backed up again. */
  fun backUpAgain() =
    act {
      withContext(io) { core.backUpAgain(mutable.value.deletedThere.map { it.localRef }) }
      // A run checks only what it exports in the same run, so the requeued resources are asked about here.
      core.check(newCancel())
      mutable.update { it.copy(deletedThere = emptyList(), done = null) }
    }

  private fun movedWords(count: Int) = UiText.Plural(R.plurals.deleting_moved, count)

  private fun act(work: suspend () -> Unit) {
    if (mutable.value.working) return
    mutable.update { it.copy(working = true) }
    scope.launch {
      try {
        work()
      } catch (error: PhoneException) {
        mutable.update { it.copy(load = DeleteSyncLoad.Failed(BackupModel.failureWords(error))) }
      } finally {
        mutable.update { it.copy(working = false) }
      }
    }
  }

  private fun readDeletedHere(after: String?) = core.deletedOnPhone(after, PAGE).let { it.items to it.next }

  private fun readDeletedThere(after: String?) = core.deletedOnServer(after, PAGE).let { it.items to it.next }

  /** Every page of a list. */
  private fun <Item> all(read: (String?) -> Pair<List<Item>, String?>): List<Item> {
    val items = ArrayList<Item>()
    var after: String? = null
    do {
      val (page, next) = read(after)
      items += page
      after = next
    } while (after != null)
    return items
  }

  private companion object {
    const val PAGE = 500u
  }
}
