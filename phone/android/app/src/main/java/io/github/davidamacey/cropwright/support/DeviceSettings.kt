package io.github.davidamacey.cropwright.support

import androidx.datastore.core.DataStore
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.booleanPreferencesKey
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.intPreferencesKey
import io.github.davidamacey.cropwright.core.SettingValue
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.map

/**
 * The switches the person sets on this phone. The backup lanes and the device report read them here; the
 * server's Phones page shows what the report carries. The core has no settings store, so they live in a
 * Preferences DataStore under the same stable names the iPhone app uses.
 * https://developer.android.com/topic/libraries/architecture/datastore
 */
data class DeviceSettingsValues(
  val wifiOnly: Boolean = true,
  val cellular: Boolean = false,
  val cacheGb: Int = 2,
  val freeUpDays: Int = 30,
  val deleteSyncUp: Boolean = false,
  val deleteSyncDown: Boolean = false,
  /** Pause backup: the person's switch, kept across launches. Not a reported setting. */
  val backupPaused: Boolean = false,
) {
  val capBytes: ULong get() = cacheGb.toULong() * BYTES_PER_GB

  /** What the device report carries. */
  fun reported(): Map<String, SettingValue> =
    mapOf(
      DeviceSettings.WIFI_ONLY to SettingValue.Flag(wifiOnly),
      DeviceSettings.CELLULAR to SettingValue.Flag(cellular),
      DeviceSettings.CACHE_GB to SettingValue.Number(cacheGb.toLong()),
      DeviceSettings.FREE_UP_DAYS to SettingValue.Number(freeUpDays.toLong()),
      DeviceSettings.DELETE_SYNC_UP to SettingValue.Flag(deleteSyncUp),
      DeviceSettings.DELETE_SYNC_DOWN to SettingValue.Flag(deleteSyncDown),
    )

  private companion object {
    const val BYTES_PER_GB = 1_000_000_000UL
  }
}

class DeviceSettings(
  private val dataStore: DataStore<Preferences>,
) {
  val values: Flow<DeviceSettingsValues> = dataStore.data.map { read(it) }

  suspend fun current(): DeviceSettingsValues = values.first()

  suspend fun update(change: (DeviceSettingsValues) -> DeviceSettingsValues) {
    dataStore.edit { prefs ->
      val next = change(read(prefs))
      prefs[wifiOnly] = next.wifiOnly
      prefs[cellular] = next.cellular
      prefs[cacheGb] = next.cacheGb
      prefs[freeUpDays] = next.freeUpDays
      prefs[deleteSyncUp] = next.deleteSyncUp
      prefs[deleteSyncDown] = next.deleteSyncDown
      prefs[backupPaused] = next.backupPaused
    }
  }

  /** Every switch back to its default (signing out). */
  suspend fun forget() {
    dataStore.edit { it.clear() }
  }

  private fun read(prefs: Preferences): DeviceSettingsValues {
    val defaults = DeviceSettingsValues()
    return DeviceSettingsValues(
      wifiOnly = prefs[wifiOnly] ?: defaults.wifiOnly,
      cellular = prefs[cellular] ?: defaults.cellular,
      cacheGb = prefs[cacheGb] ?: defaults.cacheGb,
      freeUpDays = prefs[freeUpDays] ?: defaults.freeUpDays,
      deleteSyncUp = prefs[deleteSyncUp] ?: defaults.deleteSyncUp,
      deleteSyncDown = prefs[deleteSyncDown] ?: defaults.deleteSyncDown,
      backupPaused = prefs[backupPaused] ?: defaults.backupPaused,
    )
  }

  companion object {
    const val WIFI_ONLY = "wifi_only"
    const val CELLULAR = "cellular"
    const val CACHE_GB = "cache_gb"
    const val FREE_UP_DAYS = "free_up_days"
    const val DELETE_SYNC_UP = "delete_sync_up"
    const val DELETE_SYNC_DOWN = "delete_sync_down"
    const val BACKUP_PAUSED = "backup_paused"

    /** The choices the screen offers, in the iPhone app's order. */
    val CACHE_CHOICES = listOf(1, 2, 5, 10)

    /** The free-up setting that turns freeing up off; every other choice is an age in days. */
    const val FREE_UP_NEVER = 0
    val FREE_UP_CHOICES = listOf(FREE_UP_NEVER, 7, 30, 60, 90, 180)

    private val wifiOnly = booleanPreferencesKey(WIFI_ONLY)
    private val cellular = booleanPreferencesKey(CELLULAR)
    private val cacheGb = intPreferencesKey(CACHE_GB)
    private val freeUpDays = intPreferencesKey(FREE_UP_DAYS)
    private val deleteSyncUp = booleanPreferencesKey(DELETE_SYNC_UP)
    private val deleteSyncDown = booleanPreferencesKey(DELETE_SYNC_DOWN)
    private val backupPaused = booleanPreferencesKey(BACKUP_PAUSED)
  }
}
