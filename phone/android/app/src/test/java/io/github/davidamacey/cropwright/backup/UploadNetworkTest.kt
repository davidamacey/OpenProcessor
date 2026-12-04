package io.github.davidamacey.cropwright.backup

import io.github.davidamacey.cropwright.support.DeviceSettingsValues
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class UploadNetworkTest {
  private val wifi = NetworkFacts(validated = true, metered = false, roaming = false)
  private val mobile = NetworkFacts(validated = true, metered = true, roaming = false)
  private val roaming = NetworkFacts(validated = true, metered = true, roaming = true)

  @Test
  fun wifiOnlyUploadsOnAnUnmeteredNetworkAndNowhereElse() {
    val rule = UploadNetwork.of(DeviceSettingsValues(wifiOnly = true, cellular = true))
    assertTrue(rule.allows(wifi))
    assertFalse(rule.allows(mobile))
    assertFalse(rule.allows(roaming))
  }

  @Test
  fun cellularUsesAnyWorkingNetworkThatIsNotRoaming() {
    val rule = UploadNetwork.of(DeviceSettingsValues(wifiOnly = false, cellular = true))
    assertTrue(rule.allows(wifi))
    assertTrue(rule.allows(mobile))
    assertFalse(rule.allows(roaming))
  }

  @Test
  fun withBothSwitchesOffOnlyWifiIsUsed() {
    val rule = UploadNetwork.of(DeviceSettingsValues(wifiOnly = false, cellular = false))
    assertTrue(rule.allows(wifi))
    assertFalse(rule.allows(mobile))
  }

  @Test
  fun noNetworkOrOneWithoutInternetUploadsNothing() {
    val rule = UploadNetwork(cellular = true)
    assertFalse(rule.allows(null))
    assertFalse(rule.allows(wifi.copy(validated = false)))
  }
}
