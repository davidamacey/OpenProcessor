package io.github.davidamacey.cropwright.status

import io.github.davidamacey.cropwright.backup.RunLog
import io.github.davidamacey.cropwright.core.BackupInterface
import io.github.davidamacey.cropwright.core.CancelToken
import io.github.davidamacey.cropwright.core.DeviceInfo
import io.github.davidamacey.cropwright.core.DevicePlatform
import io.github.davidamacey.cropwright.core.DeviceStatus
import io.github.davidamacey.cropwright.core.PhoneException
import io.github.davidamacey.cropwright.support.DeviceFacts
import io.github.davidamacey.cropwright.support.DeviceSettingsValues
import io.github.davidamacey.cropwright.support.MemoryStore
import io.mockk.coEvery
import io.mockk.coVerify
import io.mockk.mockk
import java.io.File
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

private const val HOUR = 3_600_000L

@OptIn(ExperimentalCoroutinesApi::class)
class HeartbeatTest {
  @get:Rule val folder = TemporaryFolder()

  private val core: BackupInterface = mockk(relaxed = true)
  private val token: CancelToken = mockk(relaxed = true)
  private var now = 10 * HOUR
  private var running = false
  private val sent = mutableListOf<DeviceInfo>()

  private lateinit var store: StatusStore

  private fun TestScope.heartbeat(): Heartbeat {
    store = StatusStore(MemoryStore())
    coEvery { core.reportDevice(capture(sent), any()) } returns DeviceStatus("backed_up", "All backed up", 5u, 0u, 0u)
    return Heartbeat(
      core = core,
      store = store,
      runLog = RunLog(File(folder.root, "run_log.json")),
      device = DeviceFacts("Pixel", "Android 16", "0.7.0"),
      settings = { DeviceSettingsValues() },
      running = { running },
      newCancel = { token },
      clock = { now },
      io = StandardTestDispatcher(testScheduler),
    )
  }

  @Test
  fun aPhoneThatNeverReportedReportsAtOnceAndKeepsTheServersWords() =
    runTest {
      val beat = heartbeat()

      assertTrue(beat.beatIfDue())

      assertEquals(DevicePlatform.ANDROID, sent.single().platform)
      assertEquals(ReportedStatus(now, "All backed up"), store.reported())
    }

  @Test
  fun noSecondReportWithinTheHourAndOneAfterIt() =
    runTest {
      val beat = heartbeat()
      beat.beatIfDue()

      now += HOUR - 1
      assertFalse(beat.beatIfDue())
      now += 1
      assertTrue(beat.beatIfDue())
      assertEquals(2, sent.size)
    }

  @Test
  fun noReportWhileARunIsGoingBecauseTheRunReportsWhenItEnds() =
    runTest {
      running = true
      val beat = heartbeat()

      assertFalse(beat.beatIfDue())
      coVerify(exactly = 0) { core.reportDevice(any(), any()) }
    }

  @Test
  fun aFailedTryWaitsTheSameHour() =
    runTest {
      val beat = heartbeat()
      coEvery { core.reportDevice(any(), any()) } throws PhoneException.Offline("no route")

      assertTrue(beat.beatIfDue())
      now += HOUR - 1
      assertFalse(beat.beatIfDue())
    }

  @Test
  fun theReportCarriesTheLastRunsTimeAndError() =
    runTest {
      File(
        folder.root,
        "run_log.json",
      ).writeText("""{"last_run_at":"2026-12-05T08:00:00Z","last_error":"the library is full"}""")
      val beat = heartbeat()

      beat.beatIfDue()

      assertEquals("2026-12-05T08:00:00Z", sent.single().lastBackupAt)
      assertEquals("the library is full", sent.single().lastError)
    }
}
