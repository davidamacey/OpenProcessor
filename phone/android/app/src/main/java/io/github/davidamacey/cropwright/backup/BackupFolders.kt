package io.github.davidamacey.cropwright.backup

import androidx.datastore.core.DataStore
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.stringSetPreferencesKey
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.map

/**
 * The folders the person chose to back up. None chosen means every folder. This is a choice of the person, kept
 * in a Preferences DataStore (https://developer.android.com/topic/libraries/architecture/datastore); the permission
 * state is never kept here.
 */
class BackupFolders(
  private val store: DataStore<Preferences>,
) {
  val chosen: Flow<FolderScope> = store.data.map { FolderScope(it[key] ?: emptySet()) }

  suspend fun current(): FolderScope = chosen.first()

  suspend fun choose(folders: Set<String>) {
    store.edit { it[key] = folders }
  }

  suspend fun forget() {
    store.edit { it.clear() }
  }

  private companion object {
    val key = stringSetPreferencesKey("folders")
  }
}
