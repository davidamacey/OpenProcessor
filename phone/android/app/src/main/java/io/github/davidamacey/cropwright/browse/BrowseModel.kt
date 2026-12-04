package io.github.davidamacey.cropwright.browse

import io.github.davidamacey.cropwright.support.UiText
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.launch

/**
 * What every browse screen does with the core: show what the store holds at once, sync behind it, read again when
 * the store changes, and say plainly when there is nothing or the sync failed. A subclass reads its own part of
 * the store in [load].
 */
abstract class BrowseModel(
  private val session: BrowseSession,
  private val scope: CoroutineScope,
) {
  private val mutableState = MutableStateFlow<BrowseState>(BrowseState.Loading)
  val state: StateFlow<BrowseState> = mutableState

  private val mutableBanner = MutableStateFlow<UiText?>(null)

  /** Why the last sync failed, while there are photos to show anyway (served: the offline sentence). */
  val banner: StateFlow<UiText?> = mutableBanner

  private val mutableRefreshing = MutableStateFlow(false)
  val refreshing: StateFlow<Boolean> = mutableRefreshing

  /** Reads the store and answers how many things there are to show. */
  protected abstract suspend fun load(): Int

  fun start() {
    scope.launch {
      var seen = session.changes.value
      if (load() > 0) {
        mutableState.value = BrowseState.Content
        launch { settle(session.sync(), load()) }
      } else {
        settle(session.sync(), load())
      }
      session.changes.collect { version ->
        if (version != seen) {
          seen = version
          reload()
        }
      }
    }
  }

  /** Pull to refresh and the retry button: sync, then read. */
  fun refresh() {
    scope.launch {
      mutableRefreshing.value = true
      try {
        settle(session.sync(), load())
      } finally {
        mutableRefreshing.value = false
      }
    }
  }

  private suspend fun reload() {
    if (load() > 0) {
      mutableState.value = BrowseState.Content
    } else if (mutableState.value is BrowseState.Content) {
      mutableState.value = BrowseState.Empty
    }
  }

  private fun settle(
    result: SyncResult,
    shown: Int,
  ) {
    val failure = (result as? SyncResult.Failed)?.sentence
    mutableBanner.value = if (shown > 0) failure else null
    mutableState.value =
      when {
        shown > 0 -> BrowseState.Content
        failure != null -> BrowseState.Failed(failure)
        else -> BrowseState.Empty
      }
  }
}
