package io.github.davidamacey.cropwright.backup

import io.github.davidamacey.cropwright.support.DeviceSettingsValues
import org.junit.Assert.assertEquals
import org.junit.Test

/** Why the status card says the backup is not sending, from the network and the switches alone. */
class BackupReasonTest {
  private val wifi = NetworkFacts(validated = true, metered = false, roaming = false)
  private val mobile = NetworkFacts(validated = true, metered = true, roaming = false)
  private val roaming = NetworkFacts(validated = true, metered = true, roaming = true)
  private val captive = NetworkFacts(validated = false, metered = false, roaming = false)

  private fun reason(
    network: NetworkFacts?,
    settings: DeviceSettingsValues = DeviceSettingsValues(),
    paused: Boolean = false,
    running: Boolean = false,
    waiting: Long = 5,
  ) = BackupReason.of(paused, running, waiting, settings, network)

  @Test
  fun pausedComesFirst() {
    assertEquals(BackupReason.Paused, reason(null, paused = true))
    assertEquals(BackupReason.Paused, reason(wifi, paused = true, waiting = 0))
  }

  @Test
  fun theNetworkSaysWhyNothingIsSent() {
    assertEquals(BackupReason.NoNetwork, reason(null))
    assertEquals(BackupReason.NoNetwork, reason(captive))
    assertEquals(BackupReason.WaitingForWifi, reason(mobile))
    assertEquals(
      BackupReason.CellularOff,
      reason(mobile, DeviceSettingsValues(wifiOnly = false, cellular = false)),
    )
    assertEquals(
      BackupReason.WaitingForSystem,
      reason(mobile, DeviceSettingsValues(wifiOnly = false, cellular = true)),
    )
    assertEquals(
      BackupReason.Roaming,
      reason(roaming, DeviceSettingsValues(wifiOnly = false, cellular = true)),
    )
    assertEquals(BackupReason.WaitingForSystem, reason(wifi))
  }

  /** Android stops a run whose network went and holds it until one is back; the held run is not backing up. */
  @Test
  fun aRunHeldForItsNetworkSaysSo() {
    assertEquals(BackupReason.NoNetwork, reason(null, running = true))
    assertEquals(BackupReason.WaitingForWifi, reason(mobile, running = true))
  }

  @Test
  fun nothingToSayWhileRunningOrWhenNothingWaits() {
    assertEquals(null, reason(wifi, running = true))
    assertEquals(null, reason(null, waiting = 0))
  }
}
