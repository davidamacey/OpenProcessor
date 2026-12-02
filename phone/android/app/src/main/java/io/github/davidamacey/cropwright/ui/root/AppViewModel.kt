package io.github.davidamacey.cropwright.ui.root

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import io.github.davidamacey.cropwright.support.LiveEnvironment
import kotlinx.coroutines.flow.Flow

/** Holds the model across rotation: a sign-in in flight is not lost when the screen turns. */
class AppViewModel(
  live: LiveEnvironment,
) : ViewModel() {
  val model = AppModel(live.environment, viewModelScope).also { it.start() }
  val browserRequests: Flow<String> = live.browserRequests
}
