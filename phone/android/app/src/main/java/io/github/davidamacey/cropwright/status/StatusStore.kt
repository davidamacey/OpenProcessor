package io.github.davidamacey.cropwright.status

import androidx.datastore.core.DataStore
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.longPreferencesKey
import androidx.datastore.preferences.core.stringPreferencesKey
import kotlinx.coroutines.flow.first

/** When the server last heard from this phone and the words it gave for this phone's state. */
data class ReportedStatus(
  val atMs: Long? = null,
  val stateLabel: String? = null,
)

/**
 * What the status card shows beyond the core's counts, kept across launches in a Preferences DataStore
 * (https://developer.android.com/topic/libraries/architecture/datastore).
 */
class StatusStore(
  private val store: DataStore<Preferences>,
) {
  suspend fun reported(): ReportedStatus {
    val prefs = store.data.first()
    return ReportedStatus(prefs[atKey], prefs[labelKey])
  }

  suspend fun record(
    atMs: Long,
    stateLabel: String,
  ) {
    store.edit {
      it[atKey] = atMs
      it[labelKey] = stateLabel
    }
  }

  suspend fun forget() {
    store.edit { it.clear() }
  }

  private companion object {
    val atKey = longPreferencesKey("reported_at")
    val labelKey = stringPreferencesKey("state_label")
  }
}
