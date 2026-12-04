package io.github.davidamacey.cropwright.backup

import io.github.davidamacey.cropwright.R
import io.github.davidamacey.cropwright.core.BackupFailure
import io.github.davidamacey.cropwright.core.BackupInterface
import io.github.davidamacey.cropwright.core.FailureStage
import io.github.davidamacey.cropwright.core.PhoneException
import io.github.davidamacey.cropwright.core.ResourceKind
import io.github.davidamacey.cropwright.support.UiText
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/** A folder of the phone that holds photos or videos. */
data class FolderChoice(
  val path: String,
  val count: Int,
)

/** One resource that keeps failing, with the words to show. */
data class FailureRow(
  val kind: ResourceKind,
  val stage: FailureStage,
  val sentence: UiText,
  val attempts: Int,
)

data class BackupUiState(
  val access: BackupAccess = BackupAccess(MediaAccess.Denied, originals = false),
  val backedUp: Long = 0,
  val waiting: Long = 0,
  val failed: Long = 0,
  /** The first page of the core's failures; `failed` can be larger. */
  val failures: List<FailureRow> = emptyList(),
  val running: Boolean = false,
  val lastRunAt: String? = null,
  val scope: FolderScope = FolderScope(),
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
  private val start: suspend () -> Boolean,
  private val scope: CoroutineScope,
  private val io: CoroutineDispatcher,
) {
  private val mutable = MutableStateFlow(BackupUiState())
  val state: StateFlow<BackupUiState> = mutable

  init {
    scope.launch {
      var was = false
      running.distinctUntilChanged().collect { now ->
        mutable.update { it.copy(running = now) }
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
    try {
      val (counts, failures) =
        withContext(io) {
          val counts = core.status()
          counts to core.failures(null, FAILURES_SHOWN.toUInt()).items.map { row(it) }
        }
      mutable.update {
        it.copy(
          access = current,
          backedUp = counts.backedUp.toLong(),
          waiting = counts.waiting.toLong(),
          failed = counts.failed.toLong(),
          failures = failures,
          lastRunAt = log.lastRunAt,
          scope = chosen,
          issue = null,
        )
      }
    } catch (error: PhoneException) {
      mutable.update {
        it.copy(access = current, scope = chosen, lastRunAt = log.lastRunAt, issue = failureWords(error))
      }
    }
  }

  fun backUpNow() {
    scope.launch {
      val taken = start()
      mutable.update { it.copy(issue = if (taken) null else UiText.Res(R.string.backup_not_started)) }
    }
  }

  /** The folders to offer: every folder of every volume that holds a photo or a video, with how many. */
  suspend fun folderChoices(): List<FolderChoice> =
    withContext(io) {
      val counts = HashMap<String, Int>()
      for (volume in library.volumes()) {
        for (kind in MediaKind.entries) {
          library.items(volume, kind, null).use { rows ->
            while (true) {
              val chunk = rows.next(CHUNK)
              if (chunk.isEmpty()) break
              chunk.forEach { counts.merge(it.relativePath, 1, Int::plus) }
            }
          }
        }
      }
      counts.map { FolderChoice(it.key, it.value) }.sortedBy { it.path.lowercase() }
    }

  fun chooseFolders(paths: Set<String>) {
    scope.launch {
      folders.choose(paths)
      refreshNow()
    }
  }

  private fun row(failure: BackupFailure) =
    FailureRow(failure.kind, failure.stage, sentence(failure), failure.attempts.toInt())

  companion object {
    private const val FAILURES_SHOWN = 50
    private const val CHUNK = 1000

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

    private fun failureWords(error: PhoneException): UiText =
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
