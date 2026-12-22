package io.github.davidamacey.cropwright.backup

import io.github.davidamacey.cropwright.support.DeviceSettingsValues

/**
 * Why a backup that has work left is not sending, as the status card says it. The network and the person's switches
 * are read on the phone, so it reads the same with no server in reach.
 */
enum class BackupReason {
  Paused,
  NoNetwork,
  WaitingForWifi,
  CellularOff,
  Roaming,
  WaitingForSystem,
  ;

  companion object {
    /**
     * `null` while a run sends, or when nothing waits. [running] is also true of a run the system holds until its
     * network is back, so the network is asked first.
     */
    fun of(
      paused: Boolean,
      running: Boolean,
      waiting: Long,
      settings: DeviceSettingsValues,
      network: NetworkFacts?,
    ): BackupReason? {
      if (paused) return Paused
      if (waiting <= 0) return null
      val cellular = UploadNetwork.of(settings).cellular
      return when {
        network == null || !network.validated -> NoNetwork
        network.metered && !cellular -> if (settings.wifiOnly) WaitingForWifi else CellularOff
        network.roaming && cellular -> Roaming
        running -> null
        else -> WaitingForSystem
      }
    }
  }
}
