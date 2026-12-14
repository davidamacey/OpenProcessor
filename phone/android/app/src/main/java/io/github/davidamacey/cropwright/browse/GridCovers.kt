package io.github.davidamacey.cropwright.browse

import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.State
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.remember
import io.github.davidamacey.cropwright.core.BrowseInterface
import io.github.davidamacey.cropwright.core.CancelToken
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

private const val BATCH_WINDOW_MS = 50L
private const val PENDING_RETRY_MS = 4_000L

/**
 * What to draw over the thumbnails the grids show. The sync feed carries no boxes, so the cells on screen are asked
 * for as a batch (one call for all that appeared in the same moment); the core keeps what it was told and asks the
 * server again when the photo's row changes or the answer is old (`browse.covers`). A cell with no answer, an answer
 * that the call could not get, and a photo the server has not finished analysing are all covered whole: the picture is
 * replaced by a placeholder until a later answer says what to draw. Cells that are still covered whole are asked again
 * after a few seconds, and every cell on screen is asked again when the store changes (the core answers the ones it
 * kept without a call). It draws what is served and decides nothing.
 */
class GridCovers(
  private val browse: BrowseInterface,
  private val session: BrowseSession,
  private val newCancel: () -> CancelToken,
  private val scope: CoroutineScope,
  private val io: CoroutineDispatcher,
) {
  private val answers = MutableStateFlow<Map<String, PhotoCover>>(emptyMap())

  /** The last answer of each photo asked about, by image id. */
  val covers: StateFlow<Map<String, PhotoCover>> = answers

  // Main thread only: the cells on screen, counted (a photo may be in two grids at once).
  private val shown = mutableMapOf<String, Int>()
  private var round: Job? = null
  private var retry: Job? = null
  private var again = false
  private var everything = false

  init {
    scope.launch { session.changes.collect { ask(everything = true) } }
  }

  /** The cover of [imageId]: [PhotoCover.Unknown], which covers it whole, until an answer came. */
  fun coverOf(imageId: String): PhotoCover = answers.value[imageId] ?: PhotoCover.Unknown

  /** A cell for [imageId] is on screen. */
  fun show(imageId: String) {
    shown[imageId] = (shown[imageId] ?: 0) + 1
    ask(everything = false)
  }

  /** A cell for [imageId] left the screen. */
  fun hide(imageId: String) {
    val left = (shown[imageId] ?: return) - 1
    if (left > 0) shown[imageId] = left else shown.remove(imageId)
  }

  private fun ask(everything: Boolean) {
    this.everything = this.everything || everything
    if (round?.isActive == true) {
      again = true
      return
    }
    round =
      scope.launch {
        do {
          again = false
          delay(BATCH_WINDOW_MS)
          val refresh = this@GridCovers.everything
          this@GridCovers.everything = false
          val wanted = shown.keys.filter { refresh || coverOf(it).coversWhole }
          if (wanted.isNotEmpty()) read(wanted)
        } while (again)
        retryWhatIsStillCovered()
      }
  }

  private suspend fun read(imageIds: List<String>) {
    val got = withContext(io) { withCancelToken(newCancel) { browse.covers(imageIds, it) } }
    answers.update { held -> held + got.associate { it.imageId to PhotoCover.Served(it.redact, it.redactPending) } }
  }

  private fun retryWhatIsStillCovered() {
    retry?.cancel()
    if (shown.keys.none { coverOf(it).coversWhole }) return
    retry =
      scope.launch {
        delay(PENDING_RETRY_MS)
        ask(everything = false)
      }
  }
}

/**
 * The cover of the photo of a cell, asked for while the cell is on screen. A null [imageId] (a cell not read yet) is
 * covered whole.
 */
@Composable
fun GridCovers.coverFor(imageId: String?): State<PhotoCover> {
  DisposableEffect(imageId) {
    if (imageId != null) show(imageId)
    onDispose { if (imageId != null) hide(imageId) }
  }
  val flow =
    remember(imageId) {
      covers
        .map { held ->
          imageId?.let { held[it] } ?: PhotoCover.Unknown
        }.distinctUntilChanged()
    }
  return flow.collectAsState(initial = imageId?.let(::coverOf) ?: PhotoCover.Unknown)
}
