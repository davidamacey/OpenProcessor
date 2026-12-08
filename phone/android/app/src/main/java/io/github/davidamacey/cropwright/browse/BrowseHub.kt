package io.github.davidamacey.cropwright.browse

import io.github.davidamacey.cropwright.core.BrowseInterface
import io.github.davidamacey.cropwright.core.CacheInterface
import io.github.davidamacey.cropwright.core.CancelToken
import io.github.davidamacey.cropwright.core.PhoneException
import io.github.davidamacey.cropwright.core.StoreChange
import io.github.davidamacey.cropwright.core.StoreObserver
import io.github.davidamacey.cropwright.core.SyncEngineInterface
import io.github.davidamacey.cropwright.ui.root.AppModel
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext

/**
 * The core's browse object, its sync and its change signal, as the screens use them. The core calls
 * [storeChanged] from its own thread after every committed change (a sync, a favourite, a withdrawn photo); the
 * hub only counts, and every screen reads the store again when the count moves. One hub per open core: it holds
 * the core's single observer until [close].
 */
class BrowseHub(
  val browse: BrowseInterface,
  val cache: CacheInterface,
  private val engine: SyncEngineInterface,
  val newCancel: () -> CancelToken = { CancelToken() },
  val io: CoroutineDispatcher = Dispatchers.IO,
) : BrowseSession,
  StoreObserver,
  AutoCloseable {
  private val counter = MutableStateFlow(browse.version())
  override val changes: StateFlow<ULong> = counter
  private val oneSyncAtATime = Mutex()

  init {
    browse.setObserver(this)
  }

  override fun storeChanged(change: StoreChange) {
    counter.update { maxOf(it, change.version) }
  }

  override suspend fun sync(): SyncResult =
    oneSyncAtATime.withLock {
      try {
        withContext(io) { withCancelToken(newCancel) { engine.sync(it) } }
        SyncResult.Synced
      } catch (error: PhoneException) {
        SyncResult.Failed(AppModel.sentence(error))
      }
    }

  override fun close() {
    browse.setObserver(null)
  }
}

/**
 * Runs one core call with its own cancel token. UniFFI cannot cancel async code, so a cancelled caller stops the
 * call by cancelling the token the call holds.
 * https://mozilla.github.io/uniffi-rs/latest/futures.html
 */
internal suspend fun <T> withCancelToken(
  newCancel: () -> CancelToken,
  call: suspend (CancelToken) -> T,
): T {
  val token = newCancel()
  try {
    return call(token)
  } catch (cancelled: CancellationException) {
    token.cancel()
    throw cancelled
  }
}
