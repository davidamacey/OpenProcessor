package io.github.davidamacey.cropwright.browse

import io.github.davidamacey.cropwright.support.UiText
import kotlinx.coroutines.flow.StateFlow

/** The four states every browse screen has (chapter 17 INTERFACE section 13, rule 5). */
sealed interface BrowseState {
  data object Loading : BrowseState

  data object Empty : BrowseState

  data object Content : BrowseState

  /** Nothing to show and the core said why, in the server's or the core's own words. */
  data class Failed(
    val sentence: UiText,
  ) : BrowseState
}

sealed interface SyncResult {
  data object Synced : SyncResult

  data class Failed(
    val sentence: UiText,
  ) : SyncResult
}

/** What the screens' models need of the core's sync and its change signal; [BrowseHub] is the one real one. */
interface BrowseSession {
  /** The store's change counter, raised by the core after every committed change. */
  val changes: StateFlow<ULong>

  suspend fun sync(): SyncResult
}
