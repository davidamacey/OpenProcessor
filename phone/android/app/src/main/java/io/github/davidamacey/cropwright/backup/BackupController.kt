package io.github.davidamacey.cropwright.backup

import io.github.davidamacey.cropwright.core.AssetDescription
import io.github.davidamacey.cropwright.core.BackupInterface
import io.github.davidamacey.cropwright.core.CancelToken
import io.github.davidamacey.cropwright.core.DeviceStatus
import io.github.davidamacey.cropwright.core.PhoneException
import io.github.davidamacey.cropwright.core.ResourceKind
import io.github.davidamacey.cropwright.core.UploadPlan
import io.github.davidamacey.cropwright.status.DeviceReport
import io.github.davidamacey.cropwright.support.DeviceFacts
import io.github.davidamacey.cropwright.support.DeviceSettingsValues
import java.time.Instant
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

enum class Stage { Scanning, Reading, Checking, Uploading, Finishing }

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
  /** Bytes of the originals this run uploaded (what a second run with nothing new must leave at zero). */
  val uploadedBytes: Long = 0,
  val failed: Int = 0,
  /** Assets the core marked as deleted from the phone in this run. */
  val deleted: ULong = 0UL,
  /** Photos whose favourite flag and folder the server took (or already held). */
  val described: Int = 0,
  /** The network or the person's switches did not allow uploads, or the connection was lost during the run. */
  val offline: Boolean = false,
  val lastError: String? = null,
  /** Pause backup is on: the run started nothing. */
  val paused: Boolean = false,
  /** Seconds until the phone asks again about the files the server is still working on; `null` when there are none. */
  val recheckAfterS: Long? = null,
)

/**
 * One backup run: list the library, have the core read what is new, ask the library what it already holds, upload
 * the rest, verify, send what the phone knows of each photo, report the device. The core decides every step (what
 * to hash, what is absent, what is due, the back-off after a failure); this class only moves the bytes the core asks
 * for. A run stops cleanly when the coroutine is cancelled (the system stopped the work): the core's cancel token
 * ends the call in flight, the upload stays queued and the next run continues it from the server's offset.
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
  private val device: DeviceFacts,
  private val settings: suspend () -> DeviceSettingsValues,
  /** The uploaded photos whose description the server could not take yet; the next run sends them again. */
  private val backlog: DescribeBacklog,
  /** Told what the server says of this phone after each report (the status card keeps it). */
  private val onReported: suspend (DeviceStatus) -> Unit = {},
  /** Sends the run's report as a report of the gate, which leaving a library lets land before it goes on. */
  private val reporting: suspend (suspend () -> Unit) -> Unit = { it() },
) {
  suspend fun run(onProgress: (RunProgress) -> Unit = {}): RunReport = started(onProgress) { it.execute() }

  /**
   * Only the end of a run, for the files the server had not finished with: proves the ones it has stored since, sends
   * their favourite flag and folder and reports the device. `lastError` is the last run's, which the report repeats.
   */
  suspend fun settle(lastError: String?): RunReport = started({}) { it.settle(lastError) }

  private suspend fun started(
    onProgress: (RunProgress) -> Unit,
    work: suspend (Run) -> RunReport,
  ): RunReport =
    coroutineScope {
      val token = newCancel()
      val stop = launch { onCancel { token.cancel() } }
      try {
        work(Run(token, onProgress))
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
    private val describe = LinkedHashMap<String, MediaItem>()

    /** The refs this run uploaded or an earlier one left: only those wait in the backlog when skipped. */
    private val uploaded = HashSet<String>()
    private var described = false

    /** The folder choice the core's list was last made to match. */
    private var chosen = FolderScope()

    suspend fun execute(): RunReport {
      if (settings().backupPaused) return RunReport(paused = true)
      val state = access()
      if (!state.canBackUp) {
        return RunReport(blocked = if (state.media == MediaAccess.Denied) Blocked.NoAccess else Blocked.NoPlaceTags)
      }
      return keptForNext {
        // One run goes at a time, so a row still in flight belongs to a run that was killed. Queued again first
        // (no failure is counted), the choice of folders can drop it like any other.
        withContext(io) { core.resetStaleUploads(emptyList()) }
        scan(state)
        pruneCopies()
        readNew()
        if (!uploadsAllowed()) {
          report = report.copy(offline = true)
          return@keptForNext
        }
        onProgress(RunProgress(Stage.Checking, 0, 0))
        core.check(token)
        upload(state)
        if (!report.offline) finish()
      }
    }

    suspend fun settle(lastError: String?): RunReport {
      if (settings().backupPaused) return RunReport(paused = true)
      report = report.copy(lastError = lastError)
      return keptForNext { finish() }
    }

    /** Does [work] with the descriptions an earlier run left, and leaves the ones not sent yet for the next one. */
    private suspend fun keptForNext(work: suspend () -> Unit): RunReport {
      try {
        backlog.items().forEach {
          val ref = AssetRef.of(it)
          describe[ref] = it
          uploaded += ref
        }
        work()
      } catch (error: PhoneException) {
        failure(error)
        report = report.copy(offline = error is PhoneException.Offline)
      } finally {
        // A run that ended before it described (offline, cancelled) still keeps what it uploaded for the next one.
        // One left behind by leaving the library keeps nothing: its folder is gone.
        if (!described && !libraryLeft()) backlog.save(describe.filterKeys { it in uploaded }.values.toList())
      }
      return report
    }

    private suspend fun uploadsAllowed(): Boolean = network().allows(probe.current())

    private suspend fun scan(state: BackupAccess) {
      onProgress(RunProgress(Stage.Scanning, 0, 0))
      chosen = folders()
      // On disk before anything is sent: a killed process runs no cleanup, and the next scan lists none of it again.
      val scanned =
        scanner.scan(chosen, state.media) { found ->
          found.forEach { describe[AssetRef.of(it)] = it }
          backlog.save(describe.values.toList())
        }
      report = report.copy(scanned = scanned.listed)
      reconcile(state)
    }

    /** Deletions and the choice are only knowable from the whole library, and only with access to all of it. */
    private suspend fun reconcile(state: BackupAccess) {
      if (state.media != MediaAccess.Full) return
      report = report.copy(deleted = report.deleted + scanner.reconcile(chosen, clock() * MILLIS))
    }

    /** A copy kept for a later try is only taking room once its photo no longer waits (unticked, removed, sent). */
    private suspend fun pruneCopies() =
      withContext(io) {
        val kept = reader.kept()
        if (kept.isEmpty()) return@withContext
        val queued = HashSet<String>()
        var after: String? = null
        do {
          currentCoroutineContext().ensureActive()
          val page = core.waiting(after, WAITING_PAGE.toUInt())
          page.items.forEach { if (it.localRef in kept) queued += it.localRef }
          after = page.next
        } while (after != null && queued.size < kept.size)
        reader.prune(queued)
      }

    private suspend fun readNew() {
      while (true) {
        currentCoroutineContext().ensureActive()
        val batch = withContext(io) { core.toExport(clock(), READ_BATCH.toUInt()) }
        if (batch.isEmpty()) return
        val items = reader.resolve(batch.map { it.localRef }.toSet())
        for ((index, resource) in batch.withIndex()) {
          onProgress(RunProgress(Stage.Reading, index, batch.size))
          val item = items[resource.localRef]
          if (item == null || toKind(item.kind) != resource.kind) {
            exportFailed(resource.localRef, resource.kind, ExportProblem.Gone, "the original is no longer on the phone")
            continue
          }
          read(item, resource.kind)
        }
      }
    }

    private suspend fun read(
      item: MediaItem,
      kind: ResourceKind,
    ) {
      val ref = AssetRef.of(item)
      try {
        val file = reader.export(item)
        core.hash(ref, kind, file.path)
        report = report.copy(hashed = report.hashed + 1)
      } catch (error: ExportFailed) {
        exportFailed(ref, kind, error.problem, error.message.orEmpty())
      } catch (error: PhoneException) {
        failure(error)
        exportFailed(ref, kind, ExportProblem.Changed, detail(error))
      } finally {
        reader.discard(item)
      }
    }

    /** The core keeps the failure, its back-off and its code; `to_export` skips the resource until it is due. */
    private suspend fun exportFailed(
      ref: String,
      kind: ResourceKind,
      problem: ExportProblem,
      message: String,
    ) {
      withContext(io) { core.exportFailed(ref, kind, clock(), problem.code, null) }
      fail(message)
    }

    private suspend fun upload(state: BackupAccess) {
      while (uploadsAllowed()) {
        currentCoroutineContext().ensureActive()
        val due = withContext(io) { core.dueUploads(clock(), UPLOAD_BATCH.toUInt()) }
        if (due.isEmpty()) return
        val items = reader.resolve(due.map { it.localRef }.toSet())
        for ((index, plan) in due.withIndex()) {
          val now = folders()
          if (now != chosen) {
            // The person ticked or unticked a folder during the run: drop what left the choice, then ask again.
            chosen = now
            reconcile(state)
            break
          }
          onProgress(RunProgress(Stage.Uploading, index, due.size))
          send(plan, items[plan.localRef])
          if (report.offline) return
        }
      }
      report = report.copy(offline = true)
    }

    /** Sends one upload. Every way out but a cancel leaves the core with a recorded attempt and a back-off. */
    private suspend fun send(
      plan: UploadPlan,
      item: MediaItem?,
    ) {
      if (item == null || toKind(item.kind) != plan.kind) {
        uploadFailed(plan, "the original is no longer on the phone")
        return
      }
      val file =
        try {
          reader.export(item)
        } catch (error: ExportFailed) {
          uploadFailed(plan, error.message.orEmpty())
          return
        }
      try {
        core.tusUpload(plan.localRef, plan.kind, file.path, clock(), token)
        report = report.copy(uploaded = report.uploaded + 1, uploadedBytes = report.uploadedBytes + plan.size.toLong())
        describe[plan.localRef] = item
        uploaded += plan.localRef
        reader.discard(item)
      } catch (error: PhoneException.Offline) {
        // The copy and its upload address stay: the next run continues from the server's offset.
        report = report.copy(offline = true)
        failure(error)
      } catch (error: PhoneException.Server) {
        failure(error)
        // The server failed, not the file: a later try continues what it holds, from this copy and its address.
        // With no address nothing is held, and keeping the copy would only fill the phone.
        if (!reader.resumable(item)) reader.discard(item)
      } catch (error: PhoneException) {
        failure(error)
        reader.discard(item)
      }
    }

    private suspend fun uploadFailed(
      plan: UploadPlan,
      message: String,
    ) {
      withContext(io) { core.uploadFailed(plan.localRef, plan.kind, clock(), message) }
      fail(message)
    }

    /** After the uploads: prove the copies, tell the server what the phone knows of each photo, report the device. */
    private suspend fun finish() {
      onProgress(RunProgress(Stage.Finishing, 0, 0))
      val proof = core.verify(token)
      val recheck = if (proof.processing > 0UL) proof.recheckAfterS?.toLong() ?: RECHECK_S else null
      report = report.copy(recheckAfterS = recheck)
      val waiting = HashSet<String>()
      for (batch in describe.values.chunked(DESCRIBE_BATCH)) {
        currentCoroutineContext().ensureActive()
        val summary = core.describe(batch.map { description(it) }, token)
        // An original the server has not finished with is described by a later run, not dropped.
        waiting += summary.skipped
        val sent = (summary.written + summary.unchanged + summary.keptPersonChange).toInt()
        report = report.copy(described = report.described + sent)
        // The server's own sentence for a photo it refused is the last error shown.
        summary.refusals.firstOrNull()?.let { fail(it) }
      }
      currentCoroutineContext().ensureActive()
      backlog.save(describe.filterKeys { it in waiting && it in uploaded }.values.toList())
      described = true
      reporting { onReported(core.reportDevice(deviceInfo(), token)) }
    }

    private suspend fun deviceInfo() =
      DeviceReport.info(device, settings(), Instant.ofEpochSecond(clock()).toString(), report.lastError)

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

  /**
   * What the phone knows of a photo that is on the server and the file does not say: its favourite flag and its folder
   * as an album. The capture time and the place stay in the uploaded file, which the server reads: DATE_TAKEN guesses
   * the time zone when the file has no offset and would override the file's own time.
   */
  private fun description(item: MediaItem) =
    AssetDescription(
      localRef = AssetRef.of(item),
      takenLocal = null,
      offsetMinutes = null,
      takenUtc = null,
      latitude = null,
      longitude = null,
      altitudeM = null,
      favourite = item.favourite,
      albums =
        listOfNotNull(
          item.relativePath
            .trim('/')
            .substringAfterLast('/')
            .ifEmpty { null },
        ),
      caption = null,
    )

  private fun detail(error: PhoneException): String =
    when (error) {
      is PhoneException.Offline -> error.detail
      is PhoneException.Refused -> error.detail
      is PhoneException.Failed -> error.detail
      is PhoneException.Server -> "the server failed (${error.status})"
      is PhoneException.Cancelled -> "cancelled"
      is PhoneException.Gone -> "the photo is not in this phone's library"
    }

  private companion object {
    const val READ_BATCH = 200
    const val UPLOAD_BATCH = 50
    const val WAITING_PAGE = 500
    const val DESCRIBE_BATCH = 500

    /** The server always names the wait while files process; an answer that does not is still asked again. */
    const val RECHECK_S = 60L
    const val MILLIS = 1000L
  }
}
