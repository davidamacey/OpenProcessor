package io.github.davidamacey.cropwright.browse

import android.os.Build
import io.github.davidamacey.cropwright.core.BrowseInterface
import io.github.davidamacey.cropwright.core.CancelToken
import io.github.davidamacey.cropwright.core.MediaPart
import io.github.davidamacey.cropwright.core.PhoneException
import io.github.davidamacey.cropwright.core.Photo
import io.github.davidamacey.cropwright.core.PhotoInfo
import io.github.davidamacey.cropwright.core.TransferListener
import io.github.davidamacey.cropwright.support.UiText
import io.github.davidamacey.cropwright.ui.root.AppModel
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

sealed interface OriginalState {
  /** Only the preview is shown. */
  data object Idle : OriginalState

  data class Loading(
    val doneBytes: ULong,
    val totalBytes: ULong?,
  ) : OriginalState

  data class Ready(
    val path: String,
    val sizeBytes: ULong,
  ) : OriginalState

  data class Failed(
    val sentence: UiText,
  ) : OriginalState
}

sealed interface InfoState {
  data object Hidden : InfoState

  data object Loading : InfoState

  data class Loaded(
    val info: PhotoInfo,
  ) : InfoState

  data class Failed(
    val sentence: UiText,
  ) : InfoState
}

data class ViewerState(
  /** The photo as the store holds it now. */
  val photo: Photo? = null,
  val original: OriginalState = OriginalState.Idle,
  val info: InfoState = InfoState.Hidden,
  /** Why the last favourite act did not happen. */
  val issue: UiText? = null,
  /** The store no longer holds the photo: the viewer leaves. */
  val closed: Boolean = false,
  /** The window should be in HDR colour mode (an HDR original is on screen). */
  val hdrWindow: Boolean = false,
)

/**
 * The photo the viewer is on: its original, its info and its favourite act, all through the core. It follows the
 * store: when the store no longer holds the photo (a delete line, a reset) the viewer closes at once.
 */
class ViewerModel(
  private val browse: BrowseInterface,
  session: BrowseSession,
  private val connectivity: Connectivity,
  private val newCancel: () -> CancelToken,
  private val scope: CoroutineScope,
  private val io: CoroutineDispatcher,
  private val sdk: Int = Build.VERSION.SDK_INT,
) {
  private val mutableState = MutableStateFlow(ViewerState())
  val state: StateFlow<ViewerState> = mutableState

  private var originalJob: Job? = null
  private var infoJob: Job? = null

  init {
    scope.launch { session.changes.collect { followTheStore() } }
  }

  private fun set(change: (ViewerState) -> ViewerState) {
    mutableState.update {
      val next = change(it)
      next.copy(hdrWindow = HdrWindow.wanted(next.photo?.hdrKind, next.original is OriginalState.Ready, sdk))
    }
  }

  private suspend fun followTheStore() {
    val shown = mutableState.value.photo ?: return
    val now = withContext(io) { browse.photo(shown.imageId) }
    if (now == null) {
      set { it.copy(closed = true) }
    } else if (now != shown) {
      set { it.copy(photo = now) }
    }
  }

  /** The pager settled on [photo]. */
  fun show(photo: Photo) {
    if (mutableState.value.photo?.imageId == photo.imageId) return
    originalJob?.cancel()
    infoJob?.cancel()
    set { ViewerState(photo = photo) }
    if (HdrWindow.opensOriginalByItself(photo.hdrKind, connectivity.isUnmetered())) showOriginal()
  }

  fun toggleFavourite() {
    val current = mutableState.value.photo ?: return
    scope.launch {
      try {
        val updated =
          withContext(
            io,
          ) { withCancelToken(newCancel) { browse.setFavourite(current.imageId, !current.favourite, it) } }
        set { if (it.photo?.imageId == updated.imageId) it.copy(photo = updated, issue = null) else it }
      } catch (error: PhoneException) {
        set { it.copy(issue = AppModel.sentence(error)) }
      }
    }
  }

  fun showOriginal() {
    val photo = mutableState.value.photo ?: return
    if (mutableState.value.original is OriginalState.Loading ||
      mutableState.value.original is OriginalState.Ready
    ) {
      return
    }
    originalJob?.cancel()
    originalJob =
      scope.launch {
        set { it.copy(original = OriginalState.Loading(0uL, null)) }
        try {
          val file =
            withContext(io) {
              withCancelToken(
                newCancel,
              ) { browse.original(photo.imageId, MediaPart.ORIGINAL, progress(photo.imageId), it) }
            }
          set {
            if (it.photo?.imageId ==
              photo.imageId
            ) {
              it.copy(original = OriginalState.Ready(file.path, file.sizeBytes))
            } else {
              it
            }
          }
        } catch (error: PhoneException) {
          set {
            if (it.photo?.imageId ==
              photo.imageId
            ) {
              it.copy(original = OriginalState.Failed(AppModel.sentence(error)))
            } else {
              it
            }
          }
        }
      }
  }

  private fun progress(imageId: String) =
    object : TransferListener {
      override fun progress(
        doneBytes: ULong,
        totalBytes: ULong?,
      ) {
        set {
          if (it.photo?.imageId == imageId &&
            it.original is OriginalState.Loading
          ) {
            it.copy(original = OriginalState.Loading(doneBytes, totalBytes))
          } else {
            it
          }
        }
      }
    }

  fun openInfo() {
    val photo = mutableState.value.photo ?: return
    infoJob?.cancel()
    set { it.copy(info = InfoState.Loading) }
    infoJob =
      scope.launch {
        try {
          val info = withContext(io) { withCancelToken(newCancel) { browse.detail(photo.imageId, it) } }
          set { it.copy(info = InfoState.Loaded(info)) }
        } catch (error: PhoneException) {
          set { it.copy(info = InfoState.Failed(AppModel.sentence(error))) }
        }
      }
  }

  fun closeInfo() {
    infoJob?.cancel()
    set { it.copy(info = InfoState.Hidden) }
  }
}
