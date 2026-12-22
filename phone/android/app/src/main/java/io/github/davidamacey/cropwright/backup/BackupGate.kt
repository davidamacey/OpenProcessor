package io.github.davidamacey.cropwright.backup

import kotlin.coroutines.AbstractCoroutineContextElement
import kotlin.coroutines.CoroutineContext
import kotlin.coroutines.cancellation.CancellationException
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Job
import kotlinx.coroutines.async
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.joinAll
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withTimeoutOrNull

/** Carried by everything admitted: whether its library was left while it went on. */
private class Standing : AbstractCoroutineContextElement(Key) {
  @Volatile var left = false

  companion object Key : CoroutineContext.Key<Standing>
}

/**
 * Whether the gate stopped this run because its library is being left: its folders are removed, so it writes no more
 * files. A run the system stopped answers `false` and still keeps what it did for the next one.
 */
suspend fun libraryLeft(): Boolean = currentCoroutineContext()[Standing]?.left == true

/**
 * The backup runs and reports going on in this process. One run goes at a time: two would requeue and delete each
 * other's files and read two different lists of the phone. A report only asks to be admitted, so it never waits for a
 * run that lasts hours. Leaving a library stops them all and lets none start until the phone has left: a report that
 * went out afterwards would register this phone in the old library again.
 */
class BackupGate {
  private val oneRun = Mutex()
  private val runs = mutableMapOf<Job, Standing>()
  private val reports = mutableMapOf<Job, Standing>()
  private var stops = 0
  private val ends = MutableStateFlow(0L)

  /** Counts the runs that ended, whatever started them: what a screen read before the last one may be old. */
  val ended: StateFlow<Long> = ends

  /**
   * Runs [block] when no other run goes, or answers `null` without running it, or after stopping it, while a library
   * is being left.
   */
  suspend fun <T> run(block: suspend () -> T): T? =
    admitted(runs) {
      oneRun.withLock {
        try {
          block()
        } finally {
          ends.update { it + 1 }
        }
      }
    }

  /** Sends a report, beside a run if one goes; `null` while a library is being left. */
  suspend fun <T> report(block: suspend () -> T): T? = admitted(reports, block)

  private suspend fun <T> admitted(
    among: MutableMap<Job, Standing>,
    block: suspend () -> T,
  ): T? =
    coroutineScope {
      val standing = Standing()
      val work = async(standing, start = CoroutineStart.LAZY) { block() }
      if (!admit(among, work, standing)) {
        work.cancel()
        return@coroutineScope null
      }
      try {
        work.await()
      } catch (_: CancellationException) {
        // Stopped by [stopped]; a caller that was cancelled itself leaves here instead.
        ensureActive()
        null
      } finally {
        release(among, work)
      }
    }

  /**
   * Lets the reports on their way end, stops every run, then does [block] while nothing new is admitted. Neither
   * wait is longer than [STOP_WAIT_MS]: a run blocked in a read that hears no cancel is left behind, and
   * [libraryLeft] tells it to write nothing when it comes back.
   */
  suspend fun <T> stopped(block: suspend () -> T): T {
    close()
    try {
      // A report already sent must land before the forget, or it registers this phone again.
      val pending = snapshot(reports)
      if (!ended(pending.keys)) pending.keys.forEach { it.cancel() }
      val stopping = snapshot(runs)
      stopping.forEach { (work, standing) ->
        standing.left = true
        work.cancel()
      }
      ended(stopping.keys)
      return block()
    } finally {
      reopen()
    }
  }

  private suspend fun ended(jobs: Collection<Job>): Boolean = withTimeoutOrNull(STOP_WAIT_MS) { jobs.joinAll() } != null

  @Synchronized
  private fun admit(
    among: MutableMap<Job, Standing>,
    work: Job,
    standing: Standing,
  ): Boolean {
    if (stops > 0) return false
    among[work] = standing
    return true
  }

  @Synchronized
  private fun release(
    among: MutableMap<Job, Standing>,
    work: Job,
  ) {
    among.remove(work)
  }

  @Synchronized
  private fun snapshot(among: Map<Job, Standing>): Map<Job, Standing> = among.toMap()

  @Synchronized
  private fun close() {
    stops++
  }

  @Synchronized
  private fun reopen() {
    stops--
  }

  private companion object {
    const val STOP_WAIT_MS = 10_000L
  }
}
