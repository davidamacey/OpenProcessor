package io.github.davidamacey.cropwright.backup

import io.github.davidamacey.cropwright.core.BackupInterface
import io.github.davidamacey.cropwright.core.CancelToken
import io.github.davidamacey.cropwright.core.PhoneException
import io.github.davidamacey.cropwright.core.ResourceKind
import io.github.davidamacey.cropwright.core.UploadPlan
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/** Why a run did not start: it fails closed rather than back up something other than the original. */
enum class Blocked {
  /** No access to the photo library. */
  NoAccess,

  /** Without the place-tag permission the system redacts the files, so they would not be the original. */
  NoPlaceTags,
}

enum class Stage { Scanning, Reading, Checking, Uploading }

/** Where a run is, for the notification of "Back up now" and the Backup screen. */
data class RunProgress(
  val stage: Stage,
  val done: Int,
  val total: Int,
)

/** What a run did. Statuses and sentences about the library come from the core; this is only this run's tally. */
data class RunReport(
  val blocked: Blocked? = null,
  val scanned: Long = 0,
  val hashed: Int = 0,
  val uploaded: Int = 0,
  val failed: Int = 0,
  /** The network or the person's switches did not allow uploads, or the connection was lost during the run. */
  val offline: Boolean = false,
  val lastError: String? = null,
)

/**
 * One backup run: list the library, have the core read what is new, ask the library what it already holds, upload
 * the rest. The core decides every step (what to hash, what is absent, what is due, the back-off after a failure);
 * this class only moves the bytes the core asks for. A run stops cleanly when the coroutine is cancelled (the
 * system stopped the work): the core's cancel token ends the call in flight, the upload stays queued and the next
 * run continues it from the server's offset.
 */
class BackupController(
  private val core: BackupInterface,
  private val scanner: MediaScanner,
  private val reader: ResourceReader,
  private val access: () -> BackupAccess,
  private val folders: suspend () -> FolderScope,
  private val network: suspend () -> UploadNetwork,
  private val probe: NetworkProbe,
  private val newCancel: () -> CancelToken,
  private val clock: () -> Long,
  private val io: CoroutineDispatcher,
) {
  suspend fun run(onProgress: (RunProgress) -> Unit = {}): RunReport =
    coroutineScope {
      val token = newCancel()
      val stop = launch { onCancel { token.cancel() } }
      try {
        Run(token, onProgress).execute()
      } finally {
        stop.cancel()
      }
    }

  private suspend fun onCancel(action: () -> Unit) {
    try {
      awaitCancellation()
    } finally {
      action()
    }
  }

  private inner class Run(
    private val token: CancelToken,
    private val onProgress: (RunProgress) -> Unit,
  ) {
    private var report = RunReport()
    private val unreadable = mutableSetOf<Pair<String, ResourceKind>>()

    suspend fun execute(): RunReport {
      val state = access()
      if (!state.canBackUp) {
        return RunReport(
          blocked =
            if (state.media ==
              MediaAccess.Denied
            ) {
              Blocked.NoAccess
            } else {
              Blocked.NoPlaceTags
            },
        )
      }
      onProgress(RunProgress(Stage.Scanning, 0, 0))
      report = report.copy(scanned = scanner.scan(folders()).listed)
      readNew()
      if (!uploadsAllowed()) return report.copy(offline = true)
      return try {
        onProgress(RunProgress(Stage.Checking, 0, 0))
        core.check(token)
        upload()
        report
      } catch (error: PhoneException) {
        failure(error)
        report.copy(offline = error is PhoneException.Offline)
      }
    }

    private suspend fun uploadsAllowed(): Boolean = network().allows(probe.current())

    private suspend fun readNew() {
      while (true) {
        currentCoroutineContext().ensureActive()
        val batch =
          withContext(io) { core.toExport((READ_BATCH + unreadable.size).toUInt()) }
            .filter { (it.localRef to it.kind) !in unreadable }
            .take(READ_BATCH)
        if (batch.isEmpty()) return
        val items = reader.resolve(batch.map { it.localRef }.toSet())
        for ((index, resource) in batch.withIndex()) {
          onProgress(RunProgress(Stage.Reading, index, batch.size))
          val key = resource.localRef to resource.kind
          val item = items[resource.localRef]
          if (item == null || toKind(item.kind) != resource.kind) {
            unreadable += key
            continue
          }
          try {
            val file = reader.export(item)
            core.hash(resource.localRef, resource.kind, file.path)
            report = report.copy(hashed = report.hashed + 1)
          } catch (error: ExportFailed) {
            unreadable += key
            fail(error.message.orEmpty())
          } catch (error: PhoneException) {
            unreadable += key
            failure(error)
          } finally {
            reader.discard(item)
          }
        }
      }
    }

    private suspend fun upload() {
      val skipped = mutableSetOf<Pair<String, ResourceKind>>()
      while (uploadsAllowed()) {
        currentCoroutineContext().ensureActive()
        val due =
          withContext(io) { core.dueUploads(clock(), (UPLOAD_BATCH + skipped.size).toUInt()) }
            .filter { (it.localRef to it.kind) !in skipped }
            .take(UPLOAD_BATCH)
        if (due.isEmpty()) return
        val items = reader.resolve(due.map { it.localRef }.toSet())
        for ((index, plan) in due.withIndex()) {
          onProgress(RunProgress(Stage.Uploading, index, due.size))
          if (!send(plan, items[plan.localRef])) skipped += plan.localRef to plan.kind
          if (report.offline) return
        }
      }
      report = report.copy(offline = true)
    }

    /** Sends one upload; false when it must not be tried again in this run. */
    private suspend fun send(
      plan: UploadPlan,
      item: MediaItem?,
    ): Boolean {
      if (item == null || toKind(item.kind) != plan.kind) return false
      val file =
        try {
          reader.export(item)
        } catch (error: ExportFailed) {
          fail(error.message.orEmpty())
          return false
        }
      return try {
        core.tusUpload(plan.localRef, plan.kind, file.path, clock(), token)
        report = report.copy(uploaded = report.uploaded + 1)
        reader.discard(item)
        true
      } catch (error: PhoneException.Offline) {
        // The copy and its upload address stay: the next run continues from the server's offset.
        report = report.copy(offline = true)
        failure(error)
        false
      } catch (error: PhoneException) {
        // The core has recorded the failure and its back-off; only a cancel by the system ends the run.
        failure(error)
        reader.discard(item)
        false
      }
    }

    private suspend fun failure(error: PhoneException) {
      if (error is PhoneException.Cancelled) {
        // The system stopped the work: leave through the coroutine's own cancellation.
        currentCoroutineContext().ensureActive()
      }
      fail(detail(error))
    }

    private fun fail(sentence: String) {
      report = report.copy(failed = report.failed + 1, lastError = sentence)
    }
  }

  private fun toKind(kind: MediaKind) = if (kind == MediaKind.Image) ResourceKind.PHOTO else ResourceKind.VIDEO

  private fun detail(error: PhoneException): String =
    when (error) {
      is PhoneException.Offline -> error.detail
      is PhoneException.Refused -> error.detail
      is PhoneException.Failed -> error.detail
      is PhoneException.Server -> "the server failed (${error.status})"
      is PhoneException.Cancelled -> "cancelled"
    }

  private companion object {
    const val READ_BATCH = 200
    const val UPLOAD_BATCH = 50
  }
}
