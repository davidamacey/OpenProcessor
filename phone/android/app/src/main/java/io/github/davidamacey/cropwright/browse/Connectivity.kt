package io.github.davidamacey.cropwright.browse

import android.content.Context
import android.net.ConnectivityManager
import android.net.NetworkCapabilities

/** Whether the phone is on a network that costs nothing to use, asked when a choice depends on it. */
fun interface Connectivity {
  fun isUnmetered(): Boolean
}

/**
 * Wi-Fi that the system does not mark as metered.
 * https://developer.android.com/reference/android/net/NetworkCapabilities#NET_CAPABILITY_NOT_METERED
 */
class AndroidConnectivity(
  context: Context,
) : Connectivity {
  private val manager = context.getSystemService(ConnectivityManager::class.java)

  override fun isUnmetered(): Boolean {
    val capabilities = manager.getNetworkCapabilities(manager.activeNetwork) ?: return false
    return capabilities.hasCapability(NetworkCapabilities.NET_CAPABILITY_NOT_METERED) &&
      capabilities.hasTransport(NetworkCapabilities.TRANSPORT_WIFI)
  }
}
