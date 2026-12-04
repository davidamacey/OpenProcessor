package io.github.davidamacey.cropwright.backup

import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class RunLogTest {
  @get:Rule val folder = TemporaryFolder()

  private val file get() = File(folder.root, "data/run_log.json")
  private val full = BackupAccess(MediaAccess.Full, originals = true)

  @Test
  fun aPhoneThatNeverRanHasNoRuns() {
    assertEquals(RunLogValues(), RunLog(file).read())
  }

  @Test
  fun eachTriggerIsCountedUnderItsOwnName() {
    val log = RunLog(file)
    log.record(Trigger.Periodic, full, RunReport(), "2026-12-03T10:00:00Z")
    log.record(Trigger.Periodic, full, RunReport(), "2026-12-03T16:00:00Z")
    log.record(Trigger.UserInitiated, full, RunReport(), "2026-12-03T17:00:00Z")

    val values = RunLog(file).read()
    assertEquals(2, values.periodicRuns)
    assertEquals(1, values.userInitiatedRuns)
    assertEquals("2026-12-03T17:00:00Z", values.lastRunAt)
  }

  @Test
  fun theAccessAndTheLastErrorOfTheLatestRunAreKept() {
    val log = RunLog(file)
    log.record(
      Trigger.Periodic,
      BackupAccess(MediaAccess.Partial, originals = true),
      RunReport(lastError = "offline"),
      "t",
    )

    val values = log.read()
    assertEquals("partial", values.mediaAccess)
    assertEquals("offline", values.lastError)
  }

  @Test
  fun theBytesOfTheLastRunAreKeptSoASecondRunWithNothingNewReadsZero() {
    val log = RunLog(file)
    log.record(Trigger.UserInitiated, full, RunReport(uploadedBytes = 5_000_000), "t1")
    assertEquals(5_000_000L, log.read().lastRunBytes)

    log.record(Trigger.UserInitiated, full, RunReport(), "t2")
    assertEquals(0L, log.read().lastRunBytes)
  }

  @Test
  fun theFileHasTheNamesTheEvaluationKitReads() {
    RunLog(file).record(Trigger.UserInitiated, full, RunReport(), "t")

    val text = file.readText()
    assertTrue(text, "\"periodic_runs\"" in text && "\"user_initiated_runs\"" in text && "\"media_access\"" in text)
  }

  @Test
  fun aFileThatCannotBeReadStartsTheCountAgain() {
    file.parentFile?.mkdirs()
    file.writeText("not json")

    assertEquals(RunLogValues(), RunLog(file).read())
  }
}
