package io.github.davidamacey.cropwright.backup

import kotlin.coroutines.cancellation.CancellationException
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Job
import kotlinx.coroutines.async
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.joinAll

/**
 * The backup runs and reports going on in this process. Leaving a library stops them all and lets none start until
 * the phone has left: a report that went out afterwards would register this phone in the old library again.
 */
class BackupGate {
  private val running = mutableSetOf<Job>()
  private var stops = 0

  /** Runs [block], or answers `null` without running it, or after stopping it, while a library is being left. */
  suspend fun <T> run(block: suspend () -> T): T? =
    coroutineScope {
      val work = async(start = CoroutineStart.LAZY) { block() }
      if (!admit(work)) {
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
        release(work)
      }
    }

  /** Stops every run, waits until each has ended, then does [block] while no new run is admitted. */
  suspend fun <T> stopped(block: suspend () -> T): T {
    val stopping = close()
    try {
      stopping.forEach { it.cancel() }
      stopping.joinAll()
      return block()
    } finally {
      reopen()
    }
  }

  @Synchronized
  private fun admit(work: Job): Boolean {
    if (stops > 0) return false
    running += work
    return true
  }

  @Synchronized
  private fun release(work: Job) {
    running -= work
  }

  @Synchronized
  private fun close(): List<Job> {
    stops++
    return running.toList()
  }

  @Synchronized
  private fun reopen() {
    stops--
  }
}
