package io.github.davidamacey.cropwright.space

import android.app.Application
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import io.github.davidamacey.cropwright.core.CoreInterface
import io.github.davidamacey.cropwright.ui.root.AppEnvironment

/**
 * Holds the space and deleting models and the system question across configuration changes (rotation, a recreated
 * activity), so a deletion that is waiting for the person's answer is still there when the screen comes back.
 * https://developer.android.com/topic/libraries/architecture/viewmodel
 */
class SpaceHost(
  private val context: Application,
  private val env: AppEnvironment,
  private val core: CoreInterface,
  private val library: String,
) : ViewModel() {
  val bridge = ConfirmBridge()
  private val spaceModel = lazy { SpaceServices.space(context, env, core, library, bridge, viewModelScope) }
  private val deleteModel = lazy { SpaceServices.deleteSync(context, env, core, library, bridge, viewModelScope) }
  val space: SpaceModel get() = spaceModel.value
  val deleteSync: DeleteSyncModel get() = deleteModel.value

  override fun onCleared() {
    if (spaceModel.isInitialized()) space.stop()
  }
}
