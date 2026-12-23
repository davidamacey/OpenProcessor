package io.github.davidamacey.cropwright.backup

import androidx.annotation.StringRes
import io.github.davidamacey.cropwright.R
import io.github.davidamacey.cropwright.core.BackupFailure
import io.github.davidamacey.cropwright.core.BackupInterface
import io.github.davidamacey.cropwright.core.FailureStage
import io.github.davidamacey.cropwright.core.PhoneException
import io.github.davidamacey.cropwright.core.ResourceKind
import io.github.davidamacey.cropwright.status.StatusCardState
import io.github.davidamacey.cropwright.support.DeviceSettingsValues
import io.github.davidamacey.cropwright.support.UiText
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.drop
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/** One resource that keeps failing, with the words to show. */
data class FailureRow(
  val kind: ResourceKind,
  val stage: FailureStage,
  val sentence: UiText,
  val attempts: Int,
)

/** What is left to back up, from the core's local queue: how many, how many bytes are known, how many have no size. */
data class LeftToBackUp(
  val count: Long,
  val bytes: Long,
  val unsized: Long,
)

/**
 * The words of an empty queue: `left` is null until the phone's photos were listed; `onServer` is how many the server
 * holds and has not proved yet, which are sent and not backed up.
 */
@StringRes
fun emptyQueueWords(
  left: LeftToBackUp?,
  onServer: Long,
): Int =
  when {
    left == null -> R.string.backup_left_nothing
    onServer > 0 -> R.string.backup_left_processing
    else -> R.string.backup_left_none
  }

/** One file left to back up; `item` is its photo in the media store, for the thumbnail, when it is still there. */
data class LeftRow(
  val ref: String,
  val kind: ResourceKind,
  val createdMs: Long,
  val size: Long?,
  val item: MediaItem?,
)

data class LeftPage(
  val rows: List<LeftRow>,
  val next: String?,
)

/** A folder choice that waits for Start backup; `estimate` is `null` while the folders are counted. */
data class ScopeReview(
  val folders: Set<String>,
  val estimate: Measure?,
  val wifiOnly: Boolean,
)

data class BackupUiState(
  val access: BackupAccess = BackupAccess(MediaAccess.Denied, originals = false),
  val backedUp: Long = 0,
  /** Held by the server and not verified yet: it may still be analysing them. */
  val onServer: Long = 0,
  val waiting: Long = 0,
  val failed: Long = 0,
  /** The first page of the core's failures; `failed` can be larger. */
  val failures: List<FailureRow> = emptyList(),
  val running: Boolean = false,
  /** Null until the photos were listed: with nothing counted, "everything is backed up" would not be true. */
  val left: LeftToBackUp? = null,
  /** Pause backup is on. */
  val paused: Boolean = false,
  /** Why nothing is sent (paused, no network, ...), from the phone's own state. */
  val reason: BackupReason? = null,
  /** Set when "Back up now" would send a lot: the count to ask about. */
  val confirm: BackupConfirm? = null,
  val lastRunAt: String? = null,
  val scope: FolderScope = FolderScope(),
  /** What the server says of this phone, the last error of a run and the space freed so far. */
  val status: StatusCardState = StatusCardState(),
  /** Set while the person is asked about a new folder choice. */
  val review: ScopeReview? = null,
  /** Set when the system did not take "Back up now", or the core could not be read. */
  val issue: UiText? = null,
)

/**
 * What the Backup screen shows and does. Every count and every sentence about a resource comes from the core; the
 * model adds the access the system grants now (asked each time, never stored) and the person's folder choice.
 */
class BackupModel(
  private val core: BackupInterface,
  private val folders: BackupFolders,
  private val library: MediaLibrary,
  private val runLog: RunLog,
  private val access: () -> BackupAccess,
  running: Flow<Boolean>,
  /** Changes when a run or a look at what the server was working on ended: the counts are read again. */
  ended: Flow<Long>,
  private val start: suspend () -> Boolean,
  /** The media store items the references name, for the thumbnails of the list of what is left. */
  private val resolve: suspend (Set<String>) -> Map<String, MediaItem>,
  private val pause: PauseControl,
  networkChanges: Flow<NetworkFacts?>,
  private val settings: suspend () -> DeviceSettingsValues,
  private val scope: CoroutineScope,
  private val io: CoroutineDispatcher,
  /** What the server and the space log say; the run log adds the last error. */
  private val extras: suspend () -> StatusCardState = { StatusCardState() },
) {
  private val mutable = MutableStateFlow(BackupUiState())
  val state: StateFlow<BackupUiState> = mutable
  private var network: NetworkFacts? = null
  private var switches = DeviceSettingsValues()
  private var counting: Job? = null

  init {
    scope.launch {
      networkChanges.collect { facts ->
        this@BackupModel.network = facts
        mutable.update { it.withReason() }
      }
    }
    scope.launch { ended.drop(1).collect { refreshNow() } }
    scope.launch {
      var was = false
      running.distinctUntilChanged().collect { now ->
        mutable.update { it.copy(running = now).withReason() }
        // A run that just ended changed the counts.
        if (was && !now) refreshNow()
        was = now
      }
    }
  }

  /** Read everything again: on resume, after the permission dialog, after a run. */
  fun refresh() {
    scope.launch { refreshNow() }
  }

  private suspend fun refreshNow() {
    val current = access()
    val chosen = folders.current()
    val log = withContext(io) { runLog.read() }
    val extra = extras()
    switches = settings()
    val paused = pause.isPaused()
    try {
      val (counts, failures) =
        withContext(io) {
          val counts = core.status()
          counts to core.failures(null, FAILURES_SHOWN.toUInt()).items.map { row(it) }
        }
      val left = withContext(io) { core.waitingTotals() }
      mutable.update {
        val next =
          it.copy(
            access = current,
            backedUp = counts.backedUp.toLong(),
            onServer = counts.onServer.toLong(),
            waiting = counts.waiting.toLong(),
            failed = counts.failed.toLong(),
            left =
              LeftToBackUp(left.count.toLong(), left.bytes.toLong(), left.unsizedCount.toLong()).takeIf {
                counts.backedUp + counts.onServer + counts.waiting + counts.failed > 0UL
              },
            failures = failures,
            lastRunAt = log.lastRunAt,
            scope = chosen,
            status = extra.copy(lastError = log.lastError),
            paused = paused,
            issue = null,
          )
        next.withReason()
      }
    } catch (error: PhoneException) {
      mutable.update {
        val next =
          it.copy(
            access = current,
            scope = chosen,
            lastRunAt = log.lastRunAt,
            paused = paused,
            issue = failureWords(error),
          )
        next.withReason()
      }
    }
  }

  private fun BackupUiState.withReason(): BackupUiState {
    val reason = BackupReason.of(paused, running, waiting, switches, network)
    return copy(reason = reason)
  }

  /** Starts a run, after asking when it would send a lot (a stray tap must not upload a whole library). */
  fun backUpNow() {
    scope.launch {
      if (pause.isPaused()) return@launch
      val measure = library.measure(io, folders.current())
      val counts = withContext(io) { core.status() }
      val pending =
        BackupEstimate.pending(
          measure.count,
          counts.backedUp,
          counts.onServer,
          counts.waiting,
          counts.failed,
        )
      if (BackupEstimate.needsConfirmation(pending)) {
        mutable.update { it.copy(confirm = BackupConfirm(pending.toInt(), measure.bytes)) }
      } else {
        startRun()
      }
    }
  }

  /** The person said yes to the question of [backUpNow]. */
  fun confirmBackUpNow() {
    mutable.update { it.copy(confirm = null) }
    scope.launch { startRun() }
  }

  fun dismissBackUpNow() {
    mutable.update { it.copy(confirm = null) }
  }

  private suspend fun startRun() {
    val taken = start()
    mutable.update { it.copy(issue = if (taken) null else UiText.Res(R.string.backup_not_started)) }
  }

  /**
   * Pause backup: the work stops, and what the core held as in flight goes back to its queue (due at once, no failure)
   * so Resume continues from where it was.
   */
  fun pause() {
    scope.launch {
      pause.pause()
      withContext(io) { core.resetStaleUploads(emptyList()) }
      refreshNow()
    }
  }

  fun resume() {
    scope.launch {
      pause.resume()
      startRun()
      refreshNow()
    }
  }

  /** A page of the files left to back up, from the local queue (no server), with their photos for the thumbnails. */
  suspend fun leftPage(after: String?): LeftPage {
    val page = withContext(io) { core.waiting(after, LEFT_PAGE.toUInt()) }
    val items = resolve(page.items.map { it.localRef }.toSet())
    return LeftPage(
      page.items.map { LeftRow(it.localRef, it.kind, it.createdMs, it.size?.toLong(), items[it.localRef]) },
      page.next,
    )
  }

  /** The folders to offer: every folder of every volume that holds a photo or a video, with how many. */
  suspend fun folderChoices(): List<FolderChoice> = library.folderChoices(io)

  /**
   * The person changed the folders: ask first, with how many and how big. Nothing is kept or sent until
   * [startReview], so the scheduled backup goes on with the choice that is in force.
   */
  fun reviewFolders(paths: Set<String>) {
    counting?.cancel()
    mutable.update { it.copy(review = ScopeReview(paths, null, switches.wifiOnly)) }
    counting =
      scope.launch {
        val wifiOnly = settings().wifiOnly
        val estimate = library.measure(io, FolderScope(paths))
        mutable.update { it.copy(review = ScopeReview(paths, estimate, wifiOnly)) }
      }
  }

  /** "Start backup": keeps the reviewed choice and, unless backup is paused, starts a run. */
  fun startReview() {
    val review = mutable.value.review?.takeIf { it.estimate != null } ?: return
    mutable.update { it.copy(review = null) }
    scope.launch {
      folders.choose(review.folders)
      refreshNow()
      if (!pause.isPaused()) startRun()
    }
  }

  fun cancelReview() {
    counting?.cancel()
    mutable.update { it.copy(review = null) }
  }

  private fun row(failure: BackupFailure) =
    FailureRow(failure.kind, failure.stage, sentence(failure), failure.attempts.toInt())

  companion object {
    private const val FAILURES_SHOWN = 50
    private const val LEFT_PAGE = 50

    /** The core's served sentence when it has one, else the app's words for the code. */
    fun sentence(failure: BackupFailure): UiText =
      failure.sentence?.let { UiText.Served(it) }
        ?: UiText.Res(
          when (failure.code) {
            "offline" -> R.string.backup_failure_offline
            "server" -> R.string.backup_failure_server
            ExportProblem.NoSpace.code -> R.string.backup_failure_no_space
            ExportProblem.NoAccess.code -> R.string.backup_failure_no_access
            ExportProblem.Gone.code -> R.string.backup_failure_gone
            ExportProblem.Changed.code -> R.string.backup_failure_changed
            ExportProblem.Unreadable.code -> R.string.backup_failure_unreadable
            else -> R.string.backup_failure_other
          },
        )

    /** The words for a failed call of the core. */
    fun failureWords(error: PhoneException): UiText =
      when (error) {
        is PhoneException.Offline -> UiText.Served(error.detail)
        is PhoneException.Refused -> UiText.Served(error.detail)
        is PhoneException.Failed -> UiText.Served(error.detail)
        is PhoneException.Server -> UiText.Res(R.string.error_server_failed, listOf(error.status.toInt()))
        is PhoneException.Cancelled -> UiText.Res(R.string.cancelled)
        is PhoneException.Gone -> UiText.Res(R.string.error_photo_gone)
      }
  }
}
