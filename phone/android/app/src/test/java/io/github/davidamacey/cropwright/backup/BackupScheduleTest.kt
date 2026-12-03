package io.github.davidamacey.cropwright.backup

import androidx.work.NetworkType
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class BackupScheduleTest {
  @Test
  fun theConstraintsOfThePeriodicWorkFollowTheSwitches() {
    assertEquals(NetworkType.UNMETERED, BackupSchedule.constraints(UploadNetwork(cellular = false)).requiredNetworkType)
    assertEquals(
      NetworkType.NOT_ROAMING,
      BackupSchedule.constraints(UploadNetwork(cellular = true)).requiredNetworkType,
    )
  }

  @Test
  fun theWorkWaitsForAChargedBatteryAndFreeStorage() {
    val constraints = BackupSchedule.constraints(UploadNetwork(cellular = false))
    assertTrue(constraints.requiresBatteryNotLow())
    assertTrue(constraints.requiresStorageNotLow())
  }

  @Test
  fun theIntervalIsSixHours() {
    assertEquals(6L, BackupSchedule.INTERVAL_HOURS)
  }
}
