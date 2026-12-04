package io.github.davidamacey.cropwright.backup

import android.content.Context
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import io.github.davidamacey.cropwright.support.DeviceSettingsValues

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
