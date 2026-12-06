package io.github.davidamacey.cropwright.space

import androidx.datastore.core.DataStore
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.intPreferencesKey
import androidx.datastore.preferences.core.longPreferencesKey
import androidx.datastore.preferences.core.stringSetPreferencesKey
import kotlinx.coroutines.flow.first

/** What freeing up space has done so far on this phone, for the status card. */
data class FreedLog(
  val count: Int = 0,
  val bytes: Long = 0,
  val lastMs: Long? = null,
)

/**
 * What the person chose and what freeing up has done, in a Preferences DataStore
 * (https://developer.android.com/topic/libraries/architecture/datastore): the folders kept on this phone (nothing in
 * them is ever offered for deletion) and the running total of what was freed.
 */
class SpaceStore(
  private val store: DataStore<Preferences>,
) {
  suspend fun keep(): Set<String> = store.data.first()[keepKey] ?: emptySet()

  suspend fun chooseKept(folders: Set<String>) {
    store.edit { it[keepKey] = folders }
  }

  suspend fun freed(): FreedLog {
    val prefs = store.data.first()
    return FreedLog(prefs[countKey] ?: 0, prefs[bytesKey] ?: 0, prefs[lastKey])
  }

  suspend fun record(
    count: Int,
    bytes: Long,
    atMs: Long,
  ) {
    store.edit {
      it[countKey] = (it[countKey] ?: 0) + count
      it[bytesKey] = (it[bytesKey] ?: 0) + bytes
      it[lastKey] = atMs
    }
  }

  suspend fun forget() {
    store.edit { it.clear() }
  }

  private companion object {
    val keepKey = stringSetPreferencesKey("keep_folders")
    val countKey = intPreferencesKey("freed_count")
    val bytesKey = longPreferencesKey("freed_bytes")
    val lastKey = longPreferencesKey("freed_last")
  }
}
