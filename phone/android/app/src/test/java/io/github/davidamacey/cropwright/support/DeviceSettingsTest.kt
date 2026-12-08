package io.github.davidamacey.cropwright.support

import androidx.datastore.preferences.core.PreferenceDataStoreFactory
import io.github.davidamacey.cropwright.core.SettingValue
import java.io.File
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.job
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Before
import org.junit.Test

class DeviceSettingsTest {
  private val scope = CoroutineScope(Dispatchers.IO + SupervisorJob())
  private lateinit var folder: File

  private fun open(): DeviceSettings =
    DeviceSettings(PreferenceDataStoreFactory.create(scope = scope) { File(folder, "settings.preferences_pb") })

  @Before
  fun setUp() {
    folder =
      File.createTempFile("settings", "").apply {
        delete()
        mkdirs()
      }
  }

  @After
  fun tearDown() {
    scope.cancel()
    folder.deleteRecursively()
  }

  @Test
  fun theDefaultsAreTheIPhoneAppsLessTheICloudSwitch() =
    runBlocking {
      assertEquals(
        DeviceSettingsValues(
          wifiOnly = true,
          cellular = false,
          cacheGb = 2,
          freeUpDays = 30,
          deleteSyncUp = false,
          deleteSyncDown = false,
        ),
        open().current(),
      )
    }

  @Test
  fun aChangeIsKept() =
    runBlocking {
      val settings = open()
      settings.update { it.copy(wifiOnly = false, cellular = true, cacheGb = 5, freeUpDays = 30) }
      assertEquals(false, settings.current().wifiOnly)
      assertEquals(5, settings.current().cacheGb)
    }

  @Test
  fun settingsSurviveAnotherOpeningOfTheFile() =
    runBlocking {
      open().update { it.copy(deleteSyncUp = true, cacheGb = 10) }
      // DataStore frees the file for another store when its scope's job completes, not when cancel() returns.
      scope.coroutineContext.job.cancelAndJoin()
      val reopened =
        DeviceSettings(
          PreferenceDataStoreFactory.create(scope = CoroutineScope(Dispatchers.IO + SupervisorJob())) {
            File(folder, "settings.preferences_pb")
          },
        )
      assertEquals(true, reopened.current().deleteSyncUp)
      assertEquals(10, reopened.current().cacheGb)
    }

  @Test
  fun theDeviceReportCarriesEveryStoredSwitchUnderItsStableName() =
    runBlocking {
      val settings = open()
      settings.update { it.copy(wifiOnly = false, cacheGb = 5) }
      assertEquals(
        mapOf(
          "wifi_only" to SettingValue.Flag(false),
          "cellular" to SettingValue.Flag(false),
          "cache_gb" to SettingValue.Number(5),
          "free_up_days" to SettingValue.Number(30),
          "delete_sync_up" to SettingValue.Flag(false),
          "delete_sync_down" to SettingValue.Flag(false),
        ),
        settings.current().reported(),
      )
    }

  @Test
  fun pausedIsOffByDefaultKeptUnderItsStableNameAndNotReported() =
    runBlocking {
      val settings = open()
      assertEquals(false, settings.current().backupPaused)
      settings.update { it.copy(backupPaused = true) }
      assertEquals(true, settings.current().backupPaused)
      assertEquals("backup_paused", DeviceSettings.BACKUP_PAUSED)
      assertEquals(false, settings.current().reported().containsKey("backup_paused"))
      settings.forget()
      assertEquals(false, settings.current().backupPaused)
    }

  @Test
  fun freeingUpOffersEveryChoiceTheIPhoneDoesDownToZeroDays() {
    assertEquals(listOf(0, 7, 30, 60, 90, 180), DeviceSettings.FREE_UP_CHOICES)
  }

  @Test
  fun theCacheCapIsInDecimalGigabytes() {
    assertEquals(5_000_000_000UL, DeviceSettingsValues(cacheGb = 5).capBytes)
  }

  @Test
  fun forgetReturnsEverySwitchToItsDefault() =
    runBlocking {
      val settings = open()
      settings.update { it.copy(wifiOnly = false, cacheGb = 10) }
      settings.forget()
      assertEquals(DeviceSettingsValues(), settings.current())
    }
}
