package io.github.davidamacey.cropwright.support

import androidx.datastore.core.DataStore
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.emptyPreferences
import kotlinx.coroutines.flow.MutableStateFlow

/** A Preferences DataStore held in memory, so a test that runs on the test dispatcher never waits on a file thread. */
class MemoryStore : DataStore<Preferences> {
  private val state = MutableStateFlow(emptyPreferences())
  override val data = state

  override suspend fun updateData(transform: suspend (t: Preferences) -> Preferences): Preferences {
    val next = transform(state.value)
    state.value = next
    return next
  }
}
