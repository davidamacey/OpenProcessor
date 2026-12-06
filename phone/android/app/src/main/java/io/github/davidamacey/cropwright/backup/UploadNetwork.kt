package io.github.davidamacey.cropwright.backup

import android.content.Context
import android.net.ConnectivityManager
import android.net.Network
import android.net.NetworkCapabilities
import io.github.davidamacey.cropwright.support.DeviceSettingsValues
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.callbackFlow

/** What the active network is, as far as the person's two switches care. */
data class NetworkFacts(
  val validated: Boolean,
  val metered: Boolean,
  val roaming: Boolean,
)

/**
 * Where uploads may go: the person's "Wi-Fi only" and "Allow cellular data" switches (cellular is used only when
 * Wi-Fi only is off, as the settings page says). Without cellular, only an unmetered network qualifies; with it,
 * any working network that is not roaming.
 * https://developer.android.com/reference/android/net/NetworkCapabilities#NET_CAPABILITY_NOT_METERED
 */
data class UploadNetwork(
  val cellular: Boolean,
) {
  fun allows(network: NetworkFacts?): Boolean =
    network != null && network.validated && (if (cellular) !network.roaming else !network.metered)

  companion object {
    fun of(settings: DeviceSettingsValues) = UploadNetwork(cellular = !settings.wifiOnly && settings.cellular)
  }
}

/** The network the phone is on now. */
fun interface NetworkProbe {
  fun current(): NetworkFacts?
}

class ConnectivityProbe(
  context: Context,
) : NetworkProbe {
  private val manager = context.getSystemService(ConnectivityManager::class.java)

  /**
   * The network now and each time the default network or its capabilities change, so the status card can say why
   * nothing is sent while the phone is offline.
   * https://developer.android.com/reference/android/net/ConnectivityManager#registerDefaultNetworkCallback(android.net.ConnectivityManager.NetworkCallback)
   */
  val changes: Flow<NetworkFacts?> =
    callbackFlow {
      val callback =
        object : ConnectivityManager.NetworkCallback() {
          override fun onAvailable(network: Network) {
            trySend(current())
          }

          override fun onCapabilitiesChanged(
            network: Network,
            capabilities: NetworkCapabilities,
          ) {
            trySend(current())
          }

          override fun onLost(network: Network) {
            trySend(null)
          }
        }
      trySend(current())
      manager.registerDefaultNetworkCallback(callback)
      awaitClose { manager.unregisterNetworkCallback(callback) }
    }

  override fun current(): NetworkFacts? {
    val capabilities = manager.getNetworkCapabilities(manager.activeNetwork) ?: return null
    return NetworkFacts(
      validated =
        capabilities.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET) &&
          capabilities.hasCapability(NetworkCapabilities.NET_CAPABILITY_VALIDATED),
      metered = !capabilities.hasCapability(NetworkCapabilities.NET_CAPABILITY_NOT_METERED),
      roaming = !capabilities.hasCapability(NetworkCapabilities.NET_CAPABILITY_NOT_ROAMING),
    )
  }
}
