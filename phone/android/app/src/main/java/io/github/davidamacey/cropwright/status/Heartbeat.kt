package io.github.davidamacey.cropwright.status

import io.github.davidamacey.cropwright.backup.RunLog
import io.github.davidamacey.cropwright.core.BackupInterface
import io.github.davidamacey.cropwright.core.CancelToken
import io.github.davidamacey.cropwright.core.PhoneException
import io.github.davidamacey.cropwright.support.DeviceFacts
import io.github.davidamacey.cropwright.support.DeviceSettingsValues
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.withContext

/**
 * Keeps the server's Phones page current. A report goes out after every backup run (the run sends it); while the app
 * is open this adds one whenever an hour has passed without one, whether or not a run happened, so a quiet phone is
 * not shown as "not seen".
 */
class Heartbeat(
  private val core: BackupInterface,
  private val store: StatusStore,
  private val runLog: RunLog,
  private val device: DeviceFacts,
  private val settings: suspend () -> DeviceSettingsValues,
  private val running: suspend () -> Boolean,
  private val newCancel: () -> CancelToken,
  private val clock: () -> Long,
  private val io: CoroutineDispatcher,
) {
  private var lastTryMs: Long? = null

  /**
   * Sends a report when an hour has passed since the last report or the last try (a failed try waits the same hour)
   * and no run is going (a run reports when it ends). Answers whether it sent one.
   */
  suspend fun beatIfDue(): Boolean {
    if (running()) return false
    val now = clock()
    val last = listOfNotNull(store.reported().atMs, lastTryMs).maxOrNull()
    if (last != null && now - last < INTERVAL_MS) return false
    lastTryMs = now
    val log = withContext(io) { runLog.read() }
    try {
      val status = core.reportDevice(DeviceReport.info(device, settings(), log.lastRunAt, log.lastError), newCancel())
      store.record(now, status.stateLabel)
    } catch (_: PhoneException) {
      // The server is not reachable now; the next look is an hour on, and a run reports as well.
    }
    return true
  }

  companion object {
    /** The most often a report goes out when no run happened. */
    const val INTERVAL_MS = 3_600_000L

    /** How often an open app looks at the clock. */
    const val LOOK_MS = 300_000L
  }
}
